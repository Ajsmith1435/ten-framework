#
# This file is part of TEN Framework, an open source project.
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for more information.
#
from ten_ai_base.asr import AsyncASRBaseExtension
from ten_ai_base.const import LOG_CATEGORY_KEY_POINT
from ten_ai_base.message import (
    ModuleError,
    ModuleErrorCode,
    ModuleErrorVendorInfo,
    ModuleType,
)
from ten_runtime import AsyncTenEnv, AudioFrame
from typing_extensions import override

from .config import SAMPLE_RATE, SpragASRConfig


class SpragASRExtension(AsyncASRBaseExtension):
    """Sprag Rhythm 2.0 speech to text. SKELETON: it does not connect yet.

    The configuration and the message formats are in place. The connection,
    results, reconnects and the audio timeline wait for Rhythm 2.0.
    """

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.config: SpragASRConfig | None = None
        # The error was reported; nothing connects after it.
        self._failed = False

    @override
    def vendor(self) -> str:
        return "sprag"

    @override
    async def on_init(self, ten_env: AsyncTenEnv) -> None:
        await super().on_init(ten_env)
        try:
            config_json, error = await ten_env.get_property_to_json("")
            if error:
                raise RuntimeError(f"failed to read properties: {error}")
            config = SpragASRConfig.model_validate_json(config_json)
            config.update_params()
            self.config = config
            ten_env.log_info(
                f"config: {config.to_str()}", category=LOG_CATEGORY_KEY_POINT
            )
        except Exception as error:
            await self._fail("invalid_config", _safe_message(error))

    @override
    async def start_connection(self) -> None:
        if self._failed:
            return
        # TODO: connect, send protocol.session_update(), wait for Ready.
        message = "Rhythm 2.0 is not available yet"
        await self.on_disconnected(message=message)
        await self._fail("not_available", message)

    @override
    async def stop_connection(self) -> None:
        # TODO: close the socket and its tasks.
        return

    @override
    def is_connected(self) -> bool:
        return False

    @override
    async def send_audio(
        self, frame: AudioFrame, session_id: str | None
    ) -> bool:
        del frame, session_id
        # TODO: protocol.append_audio(), then audio_timeline.add_user_audio().
        return False

    @override
    async def finalize(self, session_id: str | None) -> None:
        del session_id
        # TODO: protocol.commit(), then answer after the final transcript or a
        # timeout. Until then nothing is pending, so answer at once.
        await self.send_asr_finalize_end()

    @override
    def input_audio_sample_rate(self) -> int:
        return SAMPLE_RATE

    async def _fail(self, code: str, message: str) -> None:
        self._failed = True
        self.ten_env.log_error(f"vendor_error: [{code}] {message}")
        await self.send_asr_error(
            ModuleError(
                module=ModuleType.ASR,
                code=int(ModuleErrorCode.FATAL_ERROR.value),
                message=message,
            ),
            ModuleErrorVendorInfo(
                vendor=self.vendor(), code=code, message=message
            ),
        )


def _safe_message(error: Exception) -> str:
    """Pydantic repeats rejected input, which can hold the API key."""
    if hasattr(error, "errors"):
        return "; ".join(
            f"{'.'.join(map(str, item['loc']))}: {item['msg']}"
            for item in error.errors(include_input=False, include_url=False)
        )
    return str(error) or type(error).__name__
