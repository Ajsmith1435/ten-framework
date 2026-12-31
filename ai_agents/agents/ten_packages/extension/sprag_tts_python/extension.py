#
# This file is part of TEN Framework, an open source project.
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for more information.
#
import asyncio
import os
import re
import time
from typing import Any

from ten_ai_base.const import LOG_CATEGORY_KEY_POINT, LOG_CATEGORY_VENDOR
from ten_ai_base.helper import PCMWriter
from ten_ai_base.message import (
    ModuleError,
    ModuleErrorCode,
    ModuleErrorVendorInfo,
    ModuleType,
    TTSAudioEndReason,
)
from ten_ai_base.struct import TTSTextInput
from ten_ai_base.tts2 import AsyncTTS2BaseExtension
from ten_runtime import AsyncTenEnv

from .config import SAMPLE_RATE, SpragTTSConfig
from .sprag_tts import SpragTTSClient, SpragTTSError

CONNECT_ATTEMPTS = 3
CONNECT_BACKOFF_SEC = 0.2
# A caller is waiting for speech, so a longer Retry-After is cut to this.
MAX_RETRY_AFTER_SEC = 2.0
_DROPPED = SpragTTSError("connection_closed", "Sprag TTS connection dropped")


class SpragTTSExtension(AsyncTTS2BaseExtension):
    """Sprag Chorus text to speech.

    Each TEN text chunk is spoken as one Sprag response, in order, on a
    session that is opened at startup and replaced after a flush or a drop.
    """

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.config: SpragTTSConfig | None = None
        self.client: SpragTTSClient | None = None
        self.current_request_id: str | None = None
        self._config_error: ModuleError | None = None
        # A refusal that retrying cannot clear. Nothing dials again after it.
        self._refusal: SpragTTSError | None = None
        self._connect_lock = asyncio.Lock()
        self._background: set[asyncio.Task] = set()
        # Set when a dropped session was reopened and has not spoken since,
        # so a server that keeps hanging up is not redialled in a loop.
        self._reopened = False
        self._stopped = False
        self._recorder: PCMWriter | None = None
        # State of the current request.
        self._audio_start_at: float | None = None
        self._ttfb_sent = False
        # PCM bytes that left as whole frames.
        self._audio_bytes = 0
        # The request's terminal event was sent.
        self._ended = False
        # The latest failure of a chunk whose text is missing from the audio.
        self._chunk_error: ModuleError | None = None

    def _reset_request(self) -> None:
        self._audio_start_at = None
        self._ttfb_sent = False
        self._audio_bytes = 0
        self._ended = False
        self._chunk_error = None

    # === Lifecycle ===
    async def on_init(self, ten_env: AsyncTenEnv) -> None:
        await super().on_init(ten_env)
        try:
            config_json, error = await ten_env.get_property_to_json("")
            if error:
                raise RuntimeError(f"failed to read properties: {error}")
            config = SpragTTSConfig.model_validate_json(config_json)
            config.update_params()
            self.config = config
            ten_env.log_info(
                f"config: {config.to_str(sensitive_handling=True)}",
                category=LOG_CATEGORY_KEY_POINT,
            )
        except Exception as error:
            self._config_error = self._module_error(
                SpragTTSError(
                    "invalid_config", _safe_message(error), fatal=True
                )
            )
            ten_env.log_error(
                f"invalid property: {_safe_message(error)}",
                category=LOG_CATEGORY_KEY_POINT,
            )
            await self.send_tts_error("", self._config_error)

    async def on_start(self, ten_env: AsyncTenEnv) -> None:
        await super().on_start(ten_env)
        self._connect_in_background()

    async def on_stop(self, ten_env: AsyncTenEnv) -> None:
        self._stopped = True
        task = self.current_task
        await self._cancel_current_task()
        pending = [*self._background, *([task] if task else [])]
        for background in self._background:
            background.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        await self._close_client()
        await self._close_recorder()
        await super().on_stop(ten_env)

    def vendor(self) -> str:
        return "sprag"

    def vendor_metadata(self) -> dict[str, Any]:
        if self.config is None:
            return {}
        return {
            "key": self.config.api_key,
            "url": self.config.safe_url(),
            "model": self.config.model,
            "voice": self.config.voice,
        }

    def synthesize_audio_sample_rate(self) -> int:
        return self.config.sample_rate if self.config else SAMPLE_RATE

    # === Connection ===
    async def _ensure_client(self) -> SpragTTSClient:
        """Return a ready session, opening one if there is none."""
        async with self._connect_lock:
            if self._refusal is not None:
                raise self._refusal
            if self.client is not None and self.client.is_ready:
                return self.client
            if self.client is not None:
                await self._close_client(_DROPPED)
            assert self.config is not None
            for attempt in range(1, CONNECT_ATTEMPTS + 1):
                client = SpragTTSClient(self.config)
                await self.on_connecting()
                started_at = time.monotonic()
                try:
                    await client.connect()
                    break
                except Exception as error:
                    failure = _as_sprag_error(error)
                    module_error = self._module_error(failure)
                    await self.on_disconnected(
                        code=module_error.code,
                        message=failure.message,
                        vendor_info=module_error.vendor_info,
                    )
                    if failure.fatal:
                        self._refusal = failure
                    if failure.fatal or attempt == CONNECT_ATTEMPTS:
                        raise failure from error
                    await asyncio.sleep(
                        max(
                            CONNECT_BACKOFF_SEC * 2 ** (attempt - 1),
                            min(failure.retry_after, MAX_RETRY_AFTER_SEC),
                        )
                    )
            self.client = client
            await self.on_connected()
            await self.metrics_connect_delay(
                int((time.monotonic() - started_at) * 1000),
                request_id=self._processing_request_id or "",
            )
            self._spawn(self._watch(client))
            return client

    def _connect_in_background(self) -> None:
        if self.config is None or self._refusal is not None:
            return
        if not self._stopped:
            self._spawn(self._preconnect())

    async def _preconnect(self) -> None:
        try:
            await self._ensure_client()
        except SpragTTSError as error:
            # The next request dials again and reports the failure as its own.
            self.ten_env.log_error(
                f"vendor_error: connect failed: [{error.code}] {error.message}",
                category=LOG_CATEGORY_VENDOR,
            )

    async def _watch(self, client: SpragTTSClient) -> None:
        """Reopen a session the server drops while nothing is being spoken."""
        await client.wait_closed()
        if self.client is not client or self.current_task is not None:
            return  # closed on purpose, or the active request handles it
        await self._close_client(_DROPPED)
        if not self._reopened:
            self._reopened = True
            self._connect_in_background()

    async def _close_client(self, cause: SpragTTSError | None = None) -> None:
        client, self.client = self.client, None
        if client is None:
            return
        try:
            await client.close()
        except Exception as error:
            self.ten_env.log_debug(f"closing Sprag TTS: {_safe_message(error)}")
        if cause is None:
            await self.on_disconnected(code=0, message="closed")
            return
        error = self._module_error(cause)
        await self.on_disconnected(
            code=error.code,
            message=error.message,
            vendor_info=error.vendor_info,
        )

    def _spawn(self, coroutine) -> None:
        task = asyncio.create_task(coroutine)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    # === Requests ===
    async def request_tts(self, text_input: TTSTextInput) -> None:
        # A flush cancels current_task, so the provider work runs in its own
        # task and the base's queue loop survives the cancellation.
        task = asyncio.create_task(self._request_tts(text_input))
        self.current_task = task
        try:
            await task
        finally:
            if self.current_task is task:
                self.current_task = None

    async def _request_tts(self, t: TTSTextInput) -> None:
        if self._stopped:
            return  # queued text must not end a cut-off request as complete
        if t.request_id != self.current_request_id:
            await self._begin_request(t.request_id)
        elif self._ended:
            self.ten_env.log_warn(
                f"ignoring text for finished request {t.request_id}"
            )
            # The base reopened the request for this text; release it.
            await self.finish_request(t.request_id)
            return

        if self._config_error is not None:
            await self._end_request(TTSAudioEndReason.ERROR, self._config_error)
            return

        try:
            # Whitespace has nothing to speak.
            if t.text.strip():
                await self._speak(t.text, t.request_id)
        except Exception as error:
            failure = _as_sprag_error(error)
            module_error = self._module_error(failure)
            await self._close_client(failure)
            if failure.fatal:
                await self._end_request(TTSAudioEndReason.ERROR, module_error)
                return
            if not t.text_input_end:
                # Later text can still be spoken; the request ends as an error
                # because this text is missing from its audio.
                self._chunk_error = module_error
                await self.send_tts_error(t.request_id, module_error)
                return
            await self._end_request(TTSAudioEndReason.ERROR, module_error)
            return

        if t.text_input_end:
            await self._end_request(
                TTSAudioEndReason.ERROR
                if self._chunk_error
                else TTSAudioEndReason.REQUEST_END
            )

    async def _speak(self, text: str, request_id: str) -> None:
        for attempt in (1, 2):
            client = await self._ensure_client()
            try:
                async for audio in client.synthesize(text):
                    await self._emit(audio.pcm, audio.ttfb_ms, request_id)
                self.metrics_add_output_characters(len(text))
                self._reopened = False
                return
            except SpragTTSError as error:
                # An idle session can die between texts. Text the server never
                # started is resent once; anything else would repeat audio.
                if not error.unsent or attempt == 2:
                    raise

    async def _emit(
        self, pcm: bytes, ttfb_ms: int | None, request_id: str
    ) -> None:
        if self._ended:
            # On Python 3.10 a cancelled wait_for can still return its result.
            raise asyncio.CancelledError()
        await self._start_audio(request_id)
        if ttfb_ms is not None and not self._ttfb_sent:
            self._ttfb_sent = True
            await self.send_tts_ttfb_metrics(
                request_id=request_id, ttfb_ms=ttfb_ms
            )
        self.metrics_add_recv_audio_chunks(pcm)
        # The base sends whole samples and holds a split one for next time.
        combined = self.leftover_bytes + pcm
        await self.send_tts_audio_data(pcm)
        sent = combined[: len(combined) - len(self.leftover_bytes)]
        self._audio_bytes += len(sent)
        if self._recorder is not None and sent:
            await self._recorder.write(sent)

    async def _start_audio(self, request_id: str) -> None:
        if self._audio_start_at is None:
            self._audio_start_at = time.monotonic()
            await self.send_tts_audio_start(request_id=request_id)

    async def _begin_request(self, request_id: str) -> None:
        await self._close_recorder()
        self.current_request_id = request_id
        self.leftover_bytes = b""
        self._reset_request()
        if self.config is not None and self.config.dump:
            os.makedirs(self.config.dump_path, exist_ok=True)
            safe_id = re.sub(r"[^\w-]", "_", request_id)
            self._recorder = PCMWriter(
                os.path.join(self.config.dump_path, f"sprag_tts_{safe_id}.pcm")
            )

    async def _end_request(
        self, reason: TTSAudioEndReason, error: ModuleError | None = None
    ) -> None:
        request_id = self.current_request_id
        assert request_id is not None
        if self._ended:
            return
        # A failure before any audio has no audio lifecycle to close. A
        # request with nothing to speak still completes one.
        if (
            reason != TTSAudioEndReason.ERROR
            or self._audio_start_at is not None
        ):
            await self._start_audio(request_id)
            await self._send_audio_end(request_id, reason)
            await self.send_usage_metrics(request_id)
        self._ended = True
        await self._close_recorder()
        await self.finish_request(request_id, reason=reason, error=error)

    async def _send_audio_end(
        self, request_id: str, reason: TTSAudioEndReason
    ) -> None:
        # Marked first: a flush that lands mid-send must not end it twice.
        self._ended = True
        interval_ms = (
            int((time.monotonic() - self._audio_start_at) * 1000)
            if self._audio_start_at is not None
            else 0
        )
        bytes_per_second = (
            self.synthesize_audio_sample_rate()
            * self.synthesize_audio_channels()
            * self.synthesize_audio_sample_width()
        )
        await self.send_tts_audio_end(
            request_id=request_id,
            request_event_interval_ms=interval_ms,
            request_total_audio_duration_ms=int(
                self._audio_bytes * 1000 / bytes_per_second
            ),
            reason=reason,
        )

    async def cancel_tts(self) -> None:
        # The base has cancelled current_task and clears the request itself.
        request_id = self._processing_request_id
        await self._close_client()
        if request_id is not None:
            if request_id != self.current_request_id:
                # Flushed before its first text was handled.
                await self._begin_request(request_id)
            if not self._ended:
                await self._send_audio_end(
                    request_id, TTSAudioEndReason.INTERRUPTED
                )
        await self._close_recorder()
        self._connect_in_background()

    async def _close_recorder(self) -> None:
        recorder, self._recorder = self._recorder, None
        if recorder is not None:
            await recorder.flush()

    def _module_error(self, error: SpragTTSError) -> ModuleError:
        code = (
            ModuleErrorCode.FATAL_ERROR
            if error.fatal
            else ModuleErrorCode.NON_FATAL_ERROR
        )
        return ModuleError(
            module=ModuleType.TTS,
            code=int(code.value),
            message=error.message,
            vendor_info=ModuleErrorVendorInfo(
                vendor=self.vendor(), code=error.code, message=error.message
            ),
        )


def _as_sprag_error(error: Exception) -> SpragTTSError:
    if isinstance(error, SpragTTSError):
        return error
    return SpragTTSError("connection_error", _safe_message(error))


def _safe_message(error: Exception) -> str:
    """Pydantic repeats rejected input, which can hold the API key."""
    if hasattr(error, "errors"):
        return "; ".join(
            f"{'.'.join(map(str, item['loc']))}: {item['msg']}"
            for item in error.errors(include_input=False, include_url=False)
        )
    return str(error) or type(error).__name__
