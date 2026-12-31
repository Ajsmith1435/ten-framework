#
# This file is part of TEN Framework, an open source project.
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for more information.
#
"""Client for Sprag's turn detection socket (`/v1/turns`)."""

import asyncio
import json
import time
from collections import deque
from collections.abc import Callable
from typing import Any

import websockets
from websockets.asyncio.client import ClientConnection
from websockets.exceptions import ConnectionClosed, InvalidStatus

from .config import SpragTurnsConfig

SAMPLE_RATE = 16000
BYTES_PER_SECOND = SAMPLE_RATE * 2
# The model scores at most the last 8 seconds, so older audio is useless.
MAX_BUFFER_BYTES = 8 * BYTES_PER_SECOND
# Queued frames are sent together, up to 100 ms.
MAX_SEND_BYTES = BYTES_PER_SECOND // 10
CONNECT_TIMEOUT_SEC = 10.0
CLOSE_TIMEOUT_SEC = 1.0
MIN_BACKOFF_SEC = 0.5
MAX_BACKOFF_SEC = 30.0
# A session that lasted this long was healthy, so the backoff starts over.
HEALTHY_SESSION_SEC = 10.0
INTEGRATION_HEADER = {"X-Sprag-Integration": "ten-framework/0.1.0"}
# Handshake statuses a retry cannot clear: bad key, no credit, unknown model.
PERMANENT_STATUSES = {400, 401, 402, 403, 404, 422}
# Session errors that clear by themselves: no capacity, or too many sessions.
TRANSIENT_CODES = {
    "model_at_capacity",
    "model_not_running",
    "rate_limit_exceeded",
    "reading_failed",
}
# The longest agent text Sprag accepts; the end is what the caller answers.
MAX_AGENT_TEXT_CHARS = 20000


class SpragTurnsRejected(Exception):
    """Sprag refused the connection or its settings; retrying cannot help."""


class SpragTurnsBusy(Exception):
    """Sprag cannot take the session now; `retry_after` is in seconds."""

    def __init__(self, message: str, retry_after: float = 0.0) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class SpragTurnsClient:
    """Keeps one session open, streaming caller audio and reporting events.

    Callbacks run on the event loop and must not block. `on_available(True)`
    means turns are being detected; `on_available(False)` that they are not.
    """

    def __init__(
        self,
        config: SpragTurnsConfig,
        on_event: Callable[[dict[str, Any]], None],
        on_available: Callable[[bool], None],
        log_error: Callable[[str], None],
    ) -> None:
        self._config = config
        self._on_event = on_event
        self._on_available = on_available
        self._log_error = log_error
        self._ws: ClientConnection | None = None
        self._task: asyncio.Task | None = None
        self._stopping = False
        self._audio: deque[bytes] = deque()
        self._audio_bytes = 0
        self._audio_ready = asyncio.Event()
        self._agent_text = ""

    def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        """End the session, giving Sprag a moment to report its usage."""
        self._stopping = True
        if self._task is None:
            return
        if self._ws is not None:
            try:
                await self._ws.send(json.dumps({"type": "session.close"}))
                await asyncio.wait({self._task}, timeout=CLOSE_TIMEOUT_SEC)
            except ConnectionClosed:
                pass
        self._task.cancel()
        await asyncio.gather(self._task, return_exceptions=True)
        self._task = None

    def push_audio(self, pcm: bytes) -> None:
        """Queue 16 kHz mono PCM16, keeping the latest 8 seconds."""
        self._audio.append(pcm)
        self._audio_bytes += len(pcm)
        while self._audio_bytes > MAX_BUFFER_BYTES:
            self._audio_bytes -= len(self._audio.popleft())
        self._audio_ready.set()

    async def set_agent_text(self, text: str) -> None:
        """Set what the agent last said; the model reads it as context."""
        self._agent_text = text[-MAX_AGENT_TEXT_CHARS:]
        if self._ws is not None:
            try:
                await self._send_agent_text(self._ws)
            except ConnectionClosed:
                pass  # sent again on the next session

    async def _run(self) -> None:
        backoff = MIN_BACKOFF_SEC
        while not self._stopping:
            started_at = time.monotonic()
            retry_after = 0.0
            try:
                await self._session()
            except SpragTurnsRejected as error:
                self._log_error(
                    f"Sprag turns rejected the session, not retrying: {error}"
                )
                return
            except SpragTurnsBusy as error:
                retry_after = min(error.retry_after, MAX_BACKOFF_SEC)
                self._log_error(f"Sprag turns is busy: {error}")
            except Exception as error:
                self._log_error(
                    f"Sprag turns session failed: "
                    f"{error or type(error).__name__}"
                )
            if self._stopping:
                return
            if time.monotonic() - started_at >= HEALTHY_SESSION_SEC:
                backoff = MIN_BACKOFF_SEC
            await asyncio.sleep(max(backoff, retry_after))
            backoff = min(backoff * 2, MAX_BACKOFF_SEC)

    async def _session(self) -> None:
        try:
            websocket = await websockets.connect(
                self._config.session_url(),
                additional_headers={
                    "Authorization": f"Bearer {self._config.params.api_key}",
                    **INTEGRATION_HEADER,
                },
                open_timeout=CONNECT_TIMEOUT_SEC,
                close_timeout=CLOSE_TIMEOUT_SEC,
            )
        except InvalidStatus as error:
            if error.response.status_code in PERMANENT_STATUSES:
                raise SpragTurnsRejected(_rejection_reason(error)) from error
            raise SpragTurnsBusy(
                _rejection_reason(error), _retry_after(error)
            ) from error
        tasks: list[asyncio.Task] = []
        try:
            await asyncio.wait_for(
                self._configure(websocket), timeout=CONNECT_TIMEOUT_SEC
            )
            if self._agent_text:
                await self._send_agent_text(websocket)
            self._ws = websocket
            self._on_available(True)
            tasks = [
                asyncio.create_task(self._send_audio(websocket)),
                asyncio.create_task(self._receive(websocket)),
            ]
            done, _ = await asyncio.wait(
                tasks, return_when=asyncio.FIRST_COMPLETED
            )
            for task in done:
                task.result()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if self._ws is not None:
                self._ws = None
                self._on_available(False)
            await websocket.close()

    async def _configure(self, websocket: ClientConnection) -> None:
        settings = self._config.session_settings()
        await websocket.send(
            json.dumps({"type": "session.update", "session": settings})
        )
        while True:
            event = _decode(await websocket.recv())
            if event.get("type") == "session.updated":
                return
            if event.get("type") == "error":
                if _error_code(event) in TRANSIENT_CODES:
                    raise SpragTurnsBusy(_error_message(event))
                raise SpragTurnsRejected(_error_message(event))

    async def _send_audio(self, websocket: ClientConnection) -> None:
        while True:
            await self._audio_ready.wait()
            chunk = bytearray()
            while self._audio and len(chunk) < MAX_SEND_BYTES:
                chunk += self._audio.popleft()
            self._audio_bytes -= len(chunk)
            if not self._audio:
                self._audio_ready.clear()
            if chunk:
                await websocket.send(bytes(chunk))

    async def _receive(self, websocket: ClientConnection) -> None:
        while True:
            event = _decode(await websocket.recv())
            if event.get("type") == "error":
                self._log_error(f"Sprag turns error: {_error_message(event)}")
                continue
            self._on_event(event)
            if event.get("type") == "session.closed":
                return

    async def _send_agent_text(self, websocket: ClientConnection) -> None:
        await websocket.send(
            json.dumps(
                {"type": "context.update", "agent_text": self._agent_text}
            )
        )


def _decode(raw: str | bytes) -> dict[str, Any]:
    if isinstance(raw, bytes):
        return {}
    event = json.loads(raw)
    return event if isinstance(event, dict) else {}


def _error_message(event: dict[str, Any]) -> str:
    error = event.get("error")
    error = error if isinstance(error, dict) else {}
    return str(error.get("message") or error.get("code") or "unknown error")


def _error_code(event: dict[str, Any]) -> str:
    error = event.get("error")
    return str(error.get("code")) if isinstance(error, dict) else ""


def _retry_after(rejection: InvalidStatus) -> float:
    """The server's Retry-After in seconds, or 0 if it sent none we can use."""
    value = rejection.response.headers.get("Retry-After", "")
    return float(value) if value.isdecimal() else 0.0


def _rejection_reason(rejection: InvalidStatus) -> str:
    response = rejection.response
    try:
        event = json.loads(response.body or b"")
    except ValueError:
        event = None
    if isinstance(event, dict) and event.get("error"):
        return f"{_error_message(event)} (HTTP {response.status_code})"
    return f"HTTP {response.status_code}"
