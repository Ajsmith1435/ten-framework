#
# This file is part of TEN Framework, an open source project.
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for more information.
#
"""Client for Sprag's streaming speech socket (`/v1/audio/speech`)."""

import asyncio
import base64
import json
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import websockets
from websockets.asyncio.client import ClientConnection
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.protocol import State

from .config import SpragTTSConfig

INTEGRATION_HEADER = {"X-Sprag-Integration": "ten-framework/0.1.0"}
# Handshake statuses a retry cannot clear: bad key, no credit, unknown model.
PERMANENT_STATUSES = {400, 401, 402, 403, 404}


class SpragTTSError(Exception):
    """A provider failure, with Sprag's own code when it sent one."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        fatal: bool = False,
        unsent: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.fatal = fatal
        # The server never opened a response, so the text is safe to resend.
        self.unsent = unsent


@dataclass(frozen=True)
class SpragAudio:
    pcm: bytes
    # Set on the text's first audio only.
    ttfb_ms: int | None = None


class SpragTTSClient:
    """One configured speech session. It speaks one text at a time.

    The model and voice are fixed for the life of a session. A started
    response cannot be relied on to stop, so cancelling means closing the
    session and opening another.
    """

    def __init__(self, config: SpragTTSConfig) -> None:
        self.config = config
        self._ws: ClientConnection | None = None
        self._ready = False

    @property
    def is_ready(self) -> bool:
        return (
            self._ready
            and self._ws is not None
            and self._ws.state is State.OPEN
        )

    async def connect(self) -> None:
        """Open the socket and wait until the session is configured."""
        try:
            self._ws = await websockets.connect(
                self.config.session_url(),
                additional_headers={
                    "Authorization": f"Bearer {self.config.api_key}",
                    **INTEGRATION_HEADER,
                },
                open_timeout=self.config.connect_timeout_sec,
                close_timeout=1.0,
                max_size=None,
            )
            await asyncio.wait_for(
                self._configure(), timeout=self.config.connect_timeout_sec
            )
            self._ready = True
        except InvalidStatus as error:
            status = error.response.status_code
            raise SpragTTSError(
                str(status),
                _rejection_reason(error),
                fatal=status in PERMANENT_STATUSES,
            ) from error
        except (asyncio.TimeoutError, TimeoutError) as error:
            await self.close()
            raise SpragTTSError(
                "connect_timeout", "Timed out connecting to Sprag TTS"
            ) from error
        except ConnectionClosed as error:
            await self.close()
            raise SpragTTSError(
                "connection_closed",
                "Sprag TTS closed before the session was configured",
            ) from error
        except BaseException:
            await self.close()
            raise

    async def _configure(self) -> None:
        assert self._ws is not None
        await self._ws.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        **self.config.params,
                        "type": "realtime",
                        "audio": {
                            "output": {
                                "voice": self.config.voice,
                                "format": {
                                    "type": "audio/pcm",
                                    "rate": self.config.sample_rate,
                                },
                            }
                        },
                    },
                }
            )
        )
        while True:
            event = _decode(await self._ws.recv())
            if event.get("type") == "session.updated":
                return
            if event.get("type") == "error":
                # The server refused the settings, e.g. an unknown voice.
                raise _error_from(event.get("error"), fatal=True)

    async def synthesize(self, text: str) -> AsyncIterator[SpragAudio]:
        """Speak one text, yielding its audio until its response is done."""
        if not self.is_ready or self._ws is None:
            raise SpragTTSError(
                "not_connected", "Sprag TTS is not connected", unsent=True
            )
        websocket = self._ws
        item = json.dumps(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": text}],
                },
            }
        )
        create = json.dumps(
            {"type": "response.create", "event_id": f"evt_{uuid.uuid4().hex}"}
        )
        started = False
        first_audio = True
        try:
            sent_at = time.monotonic()
            await websocket.send(item)
            await websocket.send(create)
            while True:
                raw, received_at = await asyncio.wait_for(
                    _timed_recv(websocket),
                    timeout=self.config.receive_timeout_sec,
                )
                event = _decode(raw)
                kind = event.get("type")
                if kind == "response.created":
                    started = True
                elif kind == "response.output_audio.delta":
                    started = True
                    pcm = base64.b64decode(event.get("delta") or "")
                    if not pcm:
                        continue
                    ttfb_ms = None
                    if first_audio:
                        first_audio = False
                        ttfb_ms = round((received_at - sent_at) * 1000)
                    yield SpragAudio(pcm, ttfb_ms)
                elif kind == "response.done":
                    response = event.get("response") or {}
                    if response.get("status") != "completed":
                        details = response.get("status_details") or {}
                        raise _error_from(
                            details.get("error"),
                            default="Sprag TTS response ended as "
                            f"{response.get('status')}",
                        )
                    return
                elif kind == "error":
                    raise _error_from(event.get("error"))
        except (asyncio.TimeoutError, TimeoutError) as error:
            self._ready = False
            raise SpragTTSError(
                "receive_timeout", "Timed out waiting for Sprag TTS audio"
            ) from error
        except ConnectionClosed as error:
            self._ready = False
            raise SpragTTSError(
                "connection_closed",
                "Sprag TTS connection closed",
                unsent=not started,
            ) from error
        except BaseException:
            # Anything unread still belongs to this text.
            self._ready = False
            raise

    async def wait_closed(self) -> None:
        if self._ws is not None:
            await self._ws.wait_closed()

    async def close(self) -> None:
        self._ready = False
        websocket, self._ws = self._ws, None
        if websocket is not None:
            await websocket.close()


async def _timed_recv(websocket: ClientConnection) -> tuple[str | bytes, float]:
    # Stamp arrival before the caller is rescheduled or decodes the audio.
    raw = await websocket.recv()
    return raw, time.monotonic()


def _decode(raw: str | bytes) -> dict[str, Any]:
    if isinstance(raw, bytes):
        return {}
    try:
        event = json.loads(raw)
    except ValueError as error:
        raise SpragTTSError(
            "invalid_event", "Sprag TTS sent an event that is not JSON"
        ) from error
    return event if isinstance(event, dict) else {}


def _error_from(
    error: Any, *, default: str = "Sprag TTS error", fatal: bool = False
) -> SpragTTSError:
    error = error if isinstance(error, dict) else {}
    return SpragTTSError(
        str(error.get("code") or "provider_error"),
        str(error.get("message") or default),
        fatal=fatal,
    )


def _rejection_reason(rejection: InvalidStatus) -> str:
    response = rejection.response
    try:
        message = json.loads(response.body or b"")["error"]["message"]
    except (ValueError, KeyError, TypeError):
        message = None
    if isinstance(message, str) and message:
        return message
    return f"Sprag TTS rejected the connection ({response.status_code})"
