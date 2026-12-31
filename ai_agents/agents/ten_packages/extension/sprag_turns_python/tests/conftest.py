#
# This file is part of TEN Framework, an open source project.
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for more information.
#
"""Drives the extension against a local Sprag turns socket."""

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import websockets
from ten_runtime import AudioFrame, Data

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sprag_turns_python import turns_client  # noqa: E402
from sprag_turns_python.extension import (  # noqa: E402
    SpragTurnsExtension,
)


class RecordingTenEnv:
    def __init__(self, properties):
        self.sent = []
        self.logs = []
        self.return_result = AsyncMock()
        self.get_property_to_json = AsyncMock(
            return_value=(json.dumps(properties), None)
        )
        for level in ("debug", "info", "warn", "error"):
            log = MagicMock(side_effect=self.logs.append)
            setattr(self, f"log_{level}", log)

    async def send_cmd(self, cmd):
        self.sent.append((cmd.get_name(), {}))

    async def send_data(self, data):
        payload, _ = data.get_property_to_json(None)
        self.sent.append((data.get_name(), json.loads(payload)))

    def turns(self):
        return [
            payload["text"]
            for name, payload in self.sent
            if name == "text_data" and payload["is_final"]
        ]


class FakeSprag:
    """The server side of `/v1/turns`; tests push its events by hand."""

    def __init__(self):
        self.messages = []
        self.audio = b""
        self.requests = []
        self.socket = None
        self.reject_statuses = []
        self.retry_after = None
        self.settings_errors = []
        self.refuse_settings = False

    async def upgrade(self, connection, request):
        self.requests.append(request)
        if self.reject_statuses:
            status = self.reject_statuses.pop(0)
            response = connection.respond(
                status, json.dumps({"error": {"message": "denied"}})
            )
            if self.retry_after is not None:
                response.headers["Retry-After"] = self.retry_after
            return response
        return None

    async def serve(self, socket):
        async for raw in socket:
            if isinstance(raw, bytes):
                self.audio += raw
                continue
            message = json.loads(raw)
            self.messages.append(message)
            if message["type"] == "session.update":
                if self.settings_errors:
                    error = {"code": self.settings_errors.pop(0)}
                    await socket.send(
                        json.dumps({"type": "error", "error": error})
                    )
                    continue
                if self.refuse_settings:
                    error = {"message": "bad threshold"}
                    await socket.send(
                        json.dumps({"type": "error", "error": error})
                    )
                    continue
                self.socket = socket
                await self.event("session.updated")
            elif message["type"] == "session.close":
                await self.event("session.closed", usage={"invocations": 2})
                return

    async def event(self, kind, **fields):
        await self.socket.send(json.dumps({"type": kind, **fields}))

    def sent(self, kind):
        return [m for m in self.messages if m["type"] == kind]


class Harness:
    def __init__(self, extension, ten_env, sprag):
        self.extension = extension
        self.ten_env = ten_env
        self.sprag = sprag

    async def until(self, condition, timeout=5):
        deadline = asyncio.get_running_loop().time() + timeout
        while not condition():
            assert asyncio.get_running_loop().time() < deadline, "timed out"
            await asyncio.sleep(0.002)

    async def data(self, name, **payload):
        data = Data.create(name)
        data.set_property_from_json(None, json.dumps(payload))
        await self.extension.on_data(self.ten_env, data)

    async def hear(self, text, final):
        await self.data(
            "text_data",
            text=text,
            is_final=final,
            metadata={"session_id": "7"},
        )

    async def audio(self, pcm, rate=16000):
        frame = AudioFrame.create("pcm_frame")
        frame.set_sample_rate(rate)
        frame.set_number_of_channels(1)
        frame.set_bytes_per_sample(2)
        frame.alloc_buf(len(pcm))
        buffer = frame.lock_buf()
        buffer[:] = pcm
        frame.unlock_buf(buffer)
        await self.extension.on_audio_frame(self.ten_env, frame)

    async def detecting(self):
        await self.until(lambda: self.extension.gate._available)

    async def turn(self, kind, **fields):
        """Send a turn event and wait until the extension has handled it."""
        await self.sprag.event(kind, **fields)
        opened = kind == "turn.started"
        await self.until(lambda: self.extension.gate._turn_open == opened)


@asynccontextmanager
async def running(monkeypatch, sprag=None, params=None, **properties):
    monkeypatch.setattr(turns_client, "MIN_BACKOFF_SEC", 0.01)
    sprag = sprag or FakeSprag()
    async with websockets.serve(
        sprag.serve, "127.0.0.1", 0, process_request=sprag.upgrade
    ) as server:
        port = server.sockets[0].getsockname()[1]
        params = {
            "api_key": "secret-key-123456",
            "url": f"ws://127.0.0.1:{port}/v1/turns",
            **(params or {}),
        }
        ten_env = RecordingTenEnv({"params": params, **properties})
        extension = SpragTurnsExtension("turn_detection")
        await extension.on_start(ten_env)
        try:
            yield Harness(extension, ten_env, sprag)
        finally:
            await extension.on_stop(ten_env)
