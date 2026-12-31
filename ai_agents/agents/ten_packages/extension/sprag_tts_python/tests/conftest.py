#
# This file is part of TEN Framework, an open source project.
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for more information.
#
"""Drives the extension on the real TTS2 base against a local Sprag socket."""

import asyncio
import base64
import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import websockets

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ten_ai_base.struct import TTSTextInput  # noqa: E402
from ten_runtime import Data  # noqa: E402

# 24 kHz mono PCM16 is 48 bytes per millisecond.
MS = 48


class RecordingTenEnv:
    """Records what the base class emits, in order."""

    def __init__(self, properties):
        self.events = []
        self.logs = []
        self.get_property_to_json = AsyncMock(
            return_value=(json.dumps(properties), None)
        )
        for level in ("debug", "info", "warn", "error"):
            log = MagicMock(
                side_effect=lambda message, **_: self.logs.append(str(message))
            )
            setattr(self, f"log_{level}", log)

    async def send_data(self, data):
        raw, _ = data.get_property_to_json("")
        self.events.append((data.get_name(), json.loads(raw)))

    async def send_audio_frame(self, frame):
        buffer = frame.lock_buf()
        pcm = bytes(buffer)
        frame.unlock_buf(buffer)
        self.events.append(("pcm", pcm))

    def named(self, name):
        return [payload for kind, payload in self.events if kind == name]

    def pcm(self):
        return b"".join(self.named("pcm"))

    def lifecycle(self):
        """Event names, with runs of audio collapsed and metrics left out."""
        names = []
        for kind, _ in self.events:
            if kind in ("tts_audio_start", "pcm", "tts_audio_end", "error"):
                if kind != "pcm" or names[-1:] != ["pcm"]:
                    names.append(kind)
        return names


class FakeSprag:
    """The server side of `/v1/audio/speech`.

    `script` maps a text to its steps: ("audio", bytes), ("sleep", seconds),
    ("hold",) to go silent, ("drop",) to hang up, ("fail", code) to end the
    response as failed, ("error", code) for an error event. A list of lists
    is used once per time the text is spoken. The default is 100 ms of audio.
    """

    def __init__(self):
        self.script = {}
        self.spoken = []
        self.sessions = []
        self.headers = []
        self.paths = []
        self.sockets = []
        self.refuse_session = None
        self.reject_statuses = []
        self.retry_after = None

    async def upgrade(self, connection, request):
        self.headers.append(request.headers)
        self.paths.append(request.path)
        if self.reject_statuses:
            status = self.reject_statuses.pop(0)
            response = connection.respond(
                status, json.dumps({"error": {"message": f"denied {status}"}})
            )
            if self.retry_after is not None:
                response.headers["Retry-After"] = self.retry_after
            return response
        return None

    async def serve(self, socket):
        self.sockets.append(socket)
        pending = ""
        async for raw in socket:
            event = json.loads(raw)
            if event["type"] == "session.update":
                self.sessions.append(event["session"])
                if self.refuse_session:
                    await self._error(socket, self.refuse_session)
                else:
                    await self._send(socket, {"type": "session.updated"})
            elif event["type"] == "conversation.item.create":
                pending = event["item"]["content"][0]["text"]
            elif event["type"] == "response.create":
                self.spoken.append(pending)
                if not await self._respond(socket, pending):
                    return

    async def _respond(self, socket, text):
        steps = self.script.get(text, [("audio", b"\x01\x00" * (50 * MS))])
        if steps and isinstance(steps[0], list):
            steps = steps.pop(0)
        if steps[:1] == [("drop",)]:
            await socket.close()
            return False
        await self._send(socket, {"type": "response.created", "response": {}})
        for step, *args in steps:
            if step == "audio":
                delta = base64.b64encode(args[0]).decode()
                await self._send(
                    socket,
                    {"type": "response.output_audio.delta", "delta": delta},
                )
            elif step == "sleep":
                await asyncio.sleep(args[0])
            elif step == "hold":
                await socket.wait_closed()
                return False
            elif step == "drop":
                await socket.close()
                return False
            elif step == "error":
                await self._error(socket, args[0])
                return True
            elif step == "fail":
                response = {
                    "status": "failed",
                    "status_details": {
                        "error": {"code": args[0], "message": "it failed"}
                    },
                }
                await self._send(
                    socket, {"type": "response.done", "response": response}
                )
                return True
        await self._send(
            socket,
            {"type": "response.done", "response": {"status": "completed"}},
        )
        return True

    async def _error(self, socket, code):
        await self._send(
            socket,
            {"type": "error", "error": {"code": code, "message": "refused"}},
        )

    @staticmethod
    async def _send(socket, event):
        await socket.send(json.dumps(event))


class Harness:
    def __init__(self, extension, ten_env, sprag):
        self.extension = extension
        self.ten_env = ten_env
        self.sprag = sprag

    async def say(self, text, end=True, request="r1"):
        data = Data.create("tts_text_input")
        message = TTSTextInput(
            request_id=request,
            text=text,
            text_input_end=end,
            metadata={"session_id": f"session-{request}"},
        )
        data.set_property_from_json(None, message.model_dump_json())
        await self.extension.on_data(self.ten_env, data)

    async def flush(self):
        data = Data.create("tts_flush")
        data.set_property_from_json(None, json.dumps({"flush_id": "f1"}))
        await self.extension.on_data(self.ten_env, data)

    async def until(self, condition, timeout=5):
        deadline = asyncio.get_running_loop().time() + timeout
        while not condition():
            assert asyncio.get_running_loop().time() < deadline, "timed out"
            await asyncio.sleep(0.002)

    async def ends(self, count=1):
        await self.until(
            lambda: len(self.ten_env.named("tts_audio_end")) >= count
            and self.extension._processing_request_id is None
        )
        return self.ten_env.named("tts_audio_end")


@asynccontextmanager
async def running(sprag=None, *, start=True, **properties):
    # The guarder loads this file too. Importing the extension at the top would
    # register it there a second time, under another module name.
    from sprag_tts_python.extension import SpragTTSExtension

    sprag = sprag or FakeSprag()
    async with websockets.serve(
        sprag.serve, "127.0.0.1", 0, process_request=sprag.upgrade
    ) as server:
        port = server.sockets[0].getsockname()[1]
        params = {
            "api_key": "secret-key-123456",
            "url": f"ws://127.0.0.1:{port}/v1/audio/speech",
            **properties.pop("params", {}),
        }
        ten_env = RecordingTenEnv({**properties, "params": params})
        extension = SpragTTSExtension("tts")
        await extension.on_init(ten_env)
        harness = Harness(extension, ten_env, sprag)
        if start:
            await extension.on_start(ten_env)
        try:
            yield harness
        finally:
            await extension.on_stop(ten_env)
