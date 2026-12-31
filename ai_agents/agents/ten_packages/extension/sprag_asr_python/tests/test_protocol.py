#
# This file is part of TEN Framework, an open source project.
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for more information.
#
import base64
import json

import pytest
from sprag_asr_python import protocol
from sprag_asr_python.config import SpragASRConfig

ITEM = "conversation.item.input_audio_transcription."


@pytest.mark.parametrize("language", ["", "es"])
def test_session_update(language):
    config = SpragASRConfig(model="rhythm", language=language)
    message = json.loads(protocol.session_update(config))
    assert message["type"] == "session.update"
    audio = message["session"]["audio"]["input"]
    assert audio["format"] == {"type": "audio/pcm", "rate": 16000}
    assert audio["turn_detection"] is None
    expected = {"model": "rhythm"}
    if language:
        expected["language"] = language
    assert audio["transcription"] == expected


def test_audio_is_base64():
    message = json.loads(protocol.append_audio(b"\x01\x02"))
    assert message["type"] == "input_audio_buffer.append"
    assert base64.b64decode(message["audio"]) == b"\x01\x02"


@pytest.mark.parametrize(
    "message,event",
    [
        ({"type": "session.updated"}, protocol.Ready()),
        (
            {"type": ITEM + "delta", "item_id": "a", "delta": " two"},
            protocol.Partial("a", " two"),
        ),
        (
            {"type": ITEM + "completed", "item_id": "a", "transcript": "One."},
            protocol.Final("a", "One."),
        ),
        (
            {
                "type": "input_audio_buffer.speech_started",
                "item_id": "a",
                "audio_start_ms": 1972,
            },
            protocol.SpeechEdge("a", True, 1972),
        ),
        (
            {
                "type": "input_audio_buffer.speech_stopped",
                "item_id": "a",
                "audio_end_ms": 5760,
            },
            protocol.SpeechEdge("a", False, 5760),
        ),
        (
            {"type": "error", "error": {"code": "x", "message": "y"}},
            protocol.Failure("x", "y"),
        ),
        (
            {"type": ITEM + "failed", "item_id": "a"},
            protocol.Failure("provider_error", "Sprag ASR error", "a"),
        ),
        ({"type": "input_audio_buffer.committed", "item_id": "a"}, None),
    ],
)
def test_parse(message, event):
    assert protocol.parse(json.dumps(message)) == event
