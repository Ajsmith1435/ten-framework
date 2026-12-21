#
# This file is part of TEN Framework, an open source project.
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for more information.
#
import asyncio
import json
from typing import Any

from pydantic import ValidationError
from ten_runtime import (
    AsyncExtension,
    AsyncTenEnv,
    AudioFrame,
    Cmd,
    CmdResult,
    StatusCode,
)

from .audio_buffer import SAMPLE_WIDTH, AudioBuffer
from .config import SpragSpevConfig
from .decisions import DecisionError, SpragDecisions, build_request


class SpragSpevExtension(AsyncExtension):
    """Answers typed questions about a conversation with Sprag SPEV."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.config = SpragSpevConfig()
        self.decisions: SpragDecisions | None = None
        self.audio = AudioBuffer(self.config.audio_buffer_ms)
        self.pending: dict[str, asyncio.Task] = {}
        self._audio_rejected = False

    async def on_start(self, ten_env: AsyncTenEnv) -> None:
        config_json, error = await ten_env.get_property_to_json("")
        if error:
            ten_env.log_error("config: failed to read properties")
            return
        try:
            self.config = SpragSpevConfig.model_validate_json(config_json)
        except ValidationError as invalid:
            # Leave out the rejected input, which can hold the API key.
            fields = [
                ".".join(map(str, item["loc"])) for item in invalid.errors()
            ]
            ten_env.log_error(f"config: invalid properties: {fields}")
            return
        ten_env.log_info(f"config: {self.config.to_str()}")
        self.audio = AudioBuffer(self.config.audio_buffer_ms)
        if not self.config.params.api_key.strip():
            ten_env.log_error("config: params.api_key is required")
            return
        self.decisions = SpragDecisions(self.config.params)

    async def on_stop(self, _ten_env: AsyncTenEnv) -> None:
        tasks = list(self.pending.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if self.decisions is not None:
            await self.decisions.close()
            self.decisions = None

    async def on_audio_frame(
        self, ten_env: AsyncTenEnv, audio_frame: AudioFrame
    ) -> None:
        if not self.config.audio_buffer_ms:
            return
        audio_format = (
            audio_frame.get_number_of_channels(),
            audio_frame.get_bytes_per_sample(),
        )
        if audio_format != (1, SAMPLE_WIDTH):
            if not self._audio_rejected:
                self._audio_rejected = True
                ten_env.log_error("audio must be mono PCM16; ignoring it")
            return
        self.audio.append(
            bytes(audio_frame.get_buf()), audio_frame.get_sample_rate()
        )

    async def on_cmd(self, ten_env: AsyncTenEnv, cmd: Cmd) -> None:
        request_id = ""
        status = StatusCode.ERROR
        result: dict[str, Any]
        try:
            payload_json, error = cmd.get_property_to_json(None)
            if error:
                raise DecisionError("invalid_request", "unreadable command")
            payload = json.loads(payload_json)
            request_id = payload.get("request_id")
            if not isinstance(request_id, str) or not request_id:
                request_id = ""
                raise DecisionError("invalid_request", "request_id is required")
            if cmd.get_name() == "decision_evaluate":
                result = await self._evaluate(request_id, payload)
            elif cmd.get_name() == "abort":
                task = self.pending.get(request_id)
                result = {"cancelled": bool(task and task.cancel())}
            else:
                raise DecisionError("unknown_command", cmd.get_name())
            status = StatusCode.OK
        except DecisionError as error:
            ten_env.log_warn(f"decision failed: {error.code}: {error}")
            result = {"error_code": error.code}
        except Exception as error:
            ten_env.log_error(f"decision failed: {type(error).__name__}")
            result = {"error_code": "internal_error"}

        if request_id:
            result["request_id"] = request_id
        cmd_result = CmdResult.create(status, cmd)
        cmd_result.set_property_from_json(None, json.dumps(result))
        await ten_env.return_result(cmd_result)

    async def _evaluate(
        self, request_id: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        if self.decisions is None:
            raise DecisionError("not_configured")
        if request_id in self.pending:
            raise DecisionError("duplicate_request_id")
        request = build_request(
            self.config.params.model,
            payload.get("state"),
            payload.get("questions"),
            self._input_audio(payload),
        )
        # In a task of its own, so that `abort` cancels only this request.
        task = asyncio.create_task(self.decisions.decide(request))
        self.pending[request_id] = task
        try:
            return await asyncio.wait_for(
                task, timeout=self.config.params.timeout_ms / 1000
            )
        except (asyncio.TimeoutError, TimeoutError) as error:
            raise DecisionError("timeout") from error
        except asyncio.CancelledError as error:
            raise DecisionError("cancelled") from error
        finally:
            self.pending.pop(request_id, None)

    def _input_audio(self, payload: dict[str, Any]) -> dict | None:
        """The clip to judge: the one given, or the caller's latest audio."""
        clip = payload.get("input_audio")
        if clip is not None:
            if not isinstance(clip, dict) or not clip.get("data"):
                raise DecisionError("invalid_request", "input_audio needs data")
            return clip
        last_ms = payload.get("audio_last_ms")
        if last_ms is None:
            return None
        if (
            not isinstance(last_ms, int)
            or isinstance(last_ms, bool)
            or last_ms <= 0
        ):
            raise DecisionError(
                "invalid_request", "audio_last_ms must be a positive integer"
            )
        clip = self.audio.last(last_ms)
        if clip is None:
            raise DecisionError("no_audio", "no caller audio received yet")
        return clip
