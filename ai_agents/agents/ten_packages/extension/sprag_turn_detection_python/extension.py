#
# This file is part of TEN Framework, an open source project.
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for more information.
#
import asyncio
import json
import uuid
from typing import Any

from pydantic import ValidationError
from ten_runtime import (
    AsyncExtension,
    AsyncTenEnv,
    AudioFrame,
    Cmd,
    CmdResult,
    Data,
    StatusCode,
)

from .config import SpragTurnDetectionConfig
from .turn_gate import Action, Finalize, Flush, Text, TurnGate
from .turns_client import SAMPLE_RATE, SpragTurnsClient


class SpragTurnDetectionExtension(AsyncExtension):
    """Decides when the caller's turn is over with Sprag's turn model.

    The model listens to the caller's audio. The transcript (`text_data`) is
    held until the model ends the turn, then sent on as one final text. If the
    model is unavailable, each final transcript is sent on by itself, so the
    agent keeps answering.
    """

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.config = SpragTurnDetectionConfig()
        self.client: SpragTurnsClient | None = None
        self.gate: TurnGate | None = None
        # Transcripts, turn events and timeouts are handled strictly in order.
        self._events: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        self._worker: asyncio.Task | None = None
        self._timer: asyncio.TimerHandle | None = None
        self._timer_id = 0
        self._metadata: dict[str, Any] = {}
        self._audio_checked = False

    async def on_start(self, ten_env: AsyncTenEnv) -> None:
        usable = await self._load_config(ten_env)
        self.gate = TurnGate(
            self.config.transcript_timeout_ms, self.config.fallback_timeout_ms
        )
        self._worker = asyncio.create_task(self._work(ten_env))
        if usable:
            self.client = SpragTurnsClient(
                self.config,
                on_event=lambda event: self._put("turn", event),
                on_available=lambda ok: self._put("available", ok),
                log_error=ten_env.log_error,
            )
            self.client.start()

    async def on_stop(self, _ten_env: AsyncTenEnv) -> None:
        if self.client is not None:
            await self.client.stop()
            self.client = None
        if self._timer is not None:
            self._timer.cancel()
        if self._worker is not None:
            self._worker.cancel()
            await asyncio.gather(self._worker, return_exceptions=True)

    async def _load_config(self, ten_env: AsyncTenEnv) -> bool:
        """Read the properties; False if the model cannot be used with them."""
        try:
            config_json, error = await ten_env.get_property_to_json("")
            if error:
                raise RuntimeError(f"failed to read properties: {error}")
            self.config = SpragTurnDetectionConfig.model_validate_json(
                config_json or "{}"
            )
        except ValidationError as error:
            # Leave out the rejected input, which can hold the API key.
            reasons = "; ".join(
                f"{'.'.join(map(str, item['loc']))}: {item['msg']}"
                for item in error.errors(include_input=False, include_url=False)
            )
            ten_env.log_error(f"config: invalid properties: {reasons}")
            return False
        except RuntimeError as error:
            ten_env.log_error(f"config: {error}")
            return False
        ten_env.log_info(f"config: {self.config.to_str()}")
        if not self.config.params.api_key.strip():
            ten_env.log_error("config: params.api_key is required")
            return False
        return True

    # === Inputs ===
    async def on_cmd(self, ten_env: AsyncTenEnv, cmd: Cmd) -> None:
        # The agent echoes `flush` to every node when it interrupts itself.
        await ten_env.return_result(CmdResult.create(StatusCode.OK, cmd))

    async def on_data(self, ten_env: AsyncTenEnv, data: Data) -> None:
        name = data.get_name()
        payload_json, error = data.get_property_to_json(None)
        if error:
            ten_env.log_warn(f"failed to read {name}: {error}")
            return
        payload = json.loads(payload_json or "{}")
        if name == "text_data":
            self._put("text", payload)
        elif name == "agent_text" and self.client is not None:
            await self.client.set_agent_text(str(payload.get("text", "")))

    async def on_audio_frame(
        self, ten_env: AsyncTenEnv, audio_frame: AudioFrame
    ) -> None:
        if self.client is None:
            return
        if not self._audio_checked:
            self._audio_checked = True
            audio_format = (
                audio_frame.get_sample_rate(),
                audio_frame.get_number_of_channels(),
                audio_frame.get_bytes_per_sample(),
            )
            if audio_format != (SAMPLE_RATE, 1, 2):
                ten_env.log_error(
                    "turn detection needs 16 kHz mono PCM16 audio, got "
                    f"(rate, channels, bytes) = {audio_format}; disabled"
                )
                client, self.client = self.client, None
                await client.stop()
                return
        self.client.push_audio(bytes(audio_frame.get_buf()))

    def _put(self, kind: str, value: Any) -> None:
        self._events.put_nowait((kind, value))

    # === Decisions ===
    async def _work(self, ten_env: AsyncTenEnv) -> None:
        while True:
            kind, value = await self._events.get()
            try:
                actions = self._decide(ten_env, kind, value)
                if actions is None:
                    continue
                self._arm_timer()
                for action in actions:
                    await self._act(ten_env, action)
            except Exception as error:
                ten_env.log_error(f"failed to handle {kind}: {error}")

    def _decide(
        self, ten_env: AsyncTenEnv, kind: str, value: Any
    ) -> list[Action] | None:
        """The actions for one input, or None if it does not matter here."""
        gate = self.gate
        assert gate is not None
        if kind == "text":
            self._metadata = value.get("metadata") or self._metadata
            return gate.on_text(
                str(value.get("text", "")), bool(value.get("is_final", False))
            )
        if kind == "timeout":
            return gate.on_timeout() if value == self._timer_id else None
        if kind == "available":
            ten_env.log_info(f"sprag turn detection available: {value}")
            return gate.on_available(value)

        event = value.get("type")
        if event == "turn.started":
            return gate.on_turn_started()
        if event == "turn.ended":
            ten_env.log_info(
                f"KEYPOINT turn ended: reason={value.get('reason')}, "
                f"probability={value.get('probability')}, "
                f"silence={value.get('silence')}"
            )
            return gate.on_turn_ended(float(value.get("silence") or 0.0))
        if event == "session.closed":
            ten_env.log_info(f"sprag turns usage: {value.get('usage')}")
        return None

    def _arm_timer(self) -> None:
        """Restart the wait the gate asks for; stale timeouts are ignored."""
        assert self.gate is not None
        self._timer_id += 1
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self.gate.wait_ms is not None:
            self._timer = asyncio.get_running_loop().call_later(
                self.gate.wait_ms / 1000, self._put, "timeout", self._timer_id
            )

    async def _act(self, ten_env: AsyncTenEnv, action: Action) -> None:
        if isinstance(action, Flush):
            await ten_env.send_cmd(Cmd.create("flush"))
        elif isinstance(action, Finalize):
            await self._send(
                ten_env, "asr_finalize", {"finalize_id": uuid.uuid4().hex}
            )
        elif isinstance(action, Text):
            await self._send(
                ten_env,
                "text_data",
                {"text": action.text, "is_final": action.is_final},
            )

    async def _send(
        self, ten_env: AsyncTenEnv, name: str, payload: dict[str, Any]
    ) -> None:
        data = Data.create(name)
        if self._metadata:
            payload["metadata"] = self._metadata
        data.set_property_from_json(None, json.dumps(payload))
        await ten_env.send_data(data)
