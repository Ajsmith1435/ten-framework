#
# This file is part of TEN Framework, an open source project.
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for more information.
#
"""Sprag's realtime transcription messages. PROVISIONAL.

These follow the socket that Rhythm uses today. Rhythm 2.0 is not live, so
check every message against its documentation before the client is written.
"""

import base64
import json
from dataclasses import dataclass
from typing import Any

from .config import SAMPLE_RATE, SpragASRConfig

_TRANSCRIPTION = "conversation.item.input_audio_transcription."


@dataclass(frozen=True)
class Partial:
    """A piece of the transcript, to be appended to the item's text so far."""

    item_id: str
    delta: str


@dataclass(frozen=True)
class Final:
    item_id: str
    text: str


@dataclass(frozen=True)
class SpeechEdge:
    """Speech started or stopped, in ms from the start of the session."""

    item_id: str
    started: bool
    at_ms: int


@dataclass(frozen=True)
class Ready:
    """The session accepted its settings and can take audio."""


@dataclass(frozen=True)
class Failure:
    code: str
    message: str
    # Set when one item failed; the session itself carries on.
    item_id: str = ""


Event = Partial | Final | SpeechEdge | Ready | Failure


def session_update(config: SpragASRConfig) -> str:
    """Settings; the server closes a session that has no model after 10 s."""
    transcription = {"model": config.model}
    if config.language:
        transcription["language"] = config.language
    audio_input = {
        "format": {"type": "audio/pcm", "rate": SAMPLE_RATE},
        "transcription": transcription,
        # TEN says when a turn is over, with `asr_finalize`.
        "turn_detection": None,
    }
    return json.dumps(
        {"type": "session.update", "session": {"audio": {"input": audio_input}}}
    )


def append_audio(pcm: bytes) -> str:
    audio = base64.b64encode(pcm).decode()
    return json.dumps({"type": "input_audio_buffer.append", "audio": audio})


def commit() -> str:
    """Close the turn. Sprag needs at least 100 ms of audio in it."""
    return json.dumps({"type": "input_audio_buffer.commit"})


def parse(raw: str) -> Event | None:
    """The event in a server message, or None if it does not matter here."""
    message: dict[str, Any] = json.loads(raw)
    kind = message.get("type", "")
    item_id = str(message.get("item_id") or "")
    if kind == "session.updated":
        return Ready()
    if kind == _TRANSCRIPTION + "delta":
        return Partial(item_id, message.get("delta") or "")
    if kind == _TRANSCRIPTION + "completed":
        return Final(item_id, message.get("transcript") or "")
    if kind == "input_audio_buffer.speech_started":
        return SpeechEdge(item_id, True, int(message["audio_start_ms"]))
    if kind == "input_audio_buffer.speech_stopped":
        return SpeechEdge(item_id, False, int(message["audio_end_ms"]))
    if kind in ("error", _TRANSCRIPTION + "failed"):
        error = message.get("error") or {}
        return Failure(
            str(error.get("code") or "provider_error"),
            str(error.get("message") or "Sprag ASR error"),
            item_id,
        )
    return None
