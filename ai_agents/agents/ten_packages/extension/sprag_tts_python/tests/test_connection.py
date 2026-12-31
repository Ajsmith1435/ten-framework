#
# This file is part of TEN Framework, an open source project.
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for more information.
#
import asyncio

import pytest
from ten_ai_base.message import ModuleErrorCode, TTSAudioEndReason

from conftest import MS, FakeSprag, running

FATAL = int(ModuleErrorCode.FATAL_ERROR.value)


def statuses(ten_env):
    return [e["current"] for e in ten_env.named("connection_status_changed")]


@pytest.mark.asyncio
async def test_session_is_configured_before_any_text():
    async with running(
        params={"voice": "marin", "model": "chorus", "speed": 1.1}
    ) as tts:
        await tts.until(lambda: tts.extension.is_connected())
        assert tts.sprag.sessions == [
            {
                "type": "realtime",
                "speed": 1.1,
                "audio": {
                    "output": {
                        "voice": "marin",
                        "format": {"type": "audio/pcm", "rate": 24000},
                    }
                },
            }
        ]
        assert tts.sprag.paths == ["/v1/audio/speech?model=chorus"]
        headers = tts.sprag.headers[0]
        assert headers["Authorization"] == "Bearer secret-key-123456"
        assert headers["X-Sprag-Integration"].startswith("ten-framework/")
        assert statuses(tts.ten_env) == ["connecting", "connected"]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 403, 404])
async def test_rejected_connection_is_fatal_and_not_retried(status):
    sprag = FakeSprag()
    sprag.reject_statuses = [status] * 2
    async with running(sprag, start=False) as tts:
        await tts.extension.on_start(tts.ten_env)
        await tts.until(lambda: len(tts.sprag.headers) == 1)
        await tts.say("Hello.")
        await tts.until(lambda: tts.ten_env.named("error"))
        (error,) = tts.ten_env.named("error")
        assert error["code"] == FATAL
        assert error["vendor_info"]["code"] == str(status)
        assert error["message"] == f"denied {status}"
        await tts.say("Again.", request="r2")
        await tts.until(lambda: len(tts.ten_env.named("error")) == 2)
        await tts.flush()
        await asyncio.sleep(0.05)
        # Not the requests, nor the flush, dial again after a refusal.
        assert len(tts.sprag.headers) == 1
        assert "secret-key-123456" not in str(tts.ten_env.events)
        assert "secret-key-123456" not in str(tts.ten_env.logs)


@pytest.mark.asyncio
async def test_refused_voice_is_fatal():
    sprag = FakeSprag()
    sprag.refuse_session = "unknown_voice"
    async with running(sprag, params={"voice": "nobody"}) as tts:
        await tts.say("Hello.")
        await tts.until(lambda: tts.ten_env.named("error"))
        (error,) = tts.ten_env.named("error")
        assert error["code"] == FATAL
        assert error["vendor_info"]["code"] == "unknown_voice"
        assert tts.ten_env.named("tts_audio_end") == []


@pytest.mark.asyncio
async def test_transient_rejection_is_retried():
    sprag = FakeSprag()
    sprag.reject_statuses = [503, 503]
    async with running(sprag) as tts:
        await tts.say("Hello.")
        (end,) = await tts.ends()
        assert end["reason"] == TTSAudioEndReason.REQUEST_END
        assert tts.ten_env.named("error") == []


@pytest.mark.asyncio
async def test_retry_waits_as_long_as_the_server_asks():
    sprag = FakeSprag()
    sprag.reject_statuses = [429]
    sprag.retry_after = "1"
    async with running(sprag) as tts:
        started = asyncio.get_running_loop().time()
        await tts.until(lambda: tts.extension.is_connected())
        assert asyncio.get_running_loop().time() - started >= 0.9


@pytest.mark.asyncio
async def test_no_capacity_during_setup_is_retried():
    sprag = FakeSprag()
    sprag.refuse_session = "model_at_capacity"
    async with running(sprag) as tts:
        await tts.until(lambda: len(sprag.sessions) == 1)
        sprag.refuse_session = None
        await tts.say("Hello.")
        (end,) = await tts.ends()
        assert end["reason"] == TTSAudioEndReason.REQUEST_END
        assert tts.ten_env.named("error") == []


@pytest.mark.asyncio
async def test_idle_drop_reopens_once_until_the_session_speaks():
    async with running() as tts:
        await tts.until(lambda: tts.extension.is_connected())
        await tts.sprag.sockets[0].close()
        await tts.until(
            lambda: len(tts.sprag.sessions) == 2
            and tts.extension.is_connected()
        )
        await tts.sprag.sockets[1].close()
        await tts.until(lambda: not tts.extension.is_connected())
        await asyncio.sleep(0.1)
        assert len(tts.sprag.sessions) == 2
        await tts.say("Hello.")
        await tts.ends()
        assert len(tts.sprag.sessions) == 3


@pytest.mark.asyncio
async def test_text_the_server_never_started_is_resent():
    sprag = FakeSprag()
    audio = b"\x01\x00" * (50 * MS)
    sprag.script["Hello."] = [[("drop",)], [("audio", audio)]]
    async with running(sprag) as tts:
        await tts.say("Hello.")
        (end,) = await tts.ends()
        assert end["reason"] == TTSAudioEndReason.REQUEST_END
        assert tts.ten_env.pcm() == audio
        assert tts.ten_env.named("error") == []


@pytest.mark.asyncio
async def test_partly_spoken_text_is_not_repeated_after_a_drop():
    sprag = FakeSprag()
    sprag.script["Hello."] = [("audio", b"\x01\x00" * (25 * MS)), ("drop",)]
    async with running(sprag) as tts:
        await tts.say("Hello.")
        (end,) = await tts.ends()
        assert end["reason"] == TTSAudioEndReason.ERROR
        assert end["request_total_audio_duration_ms"] == 50
        assert tts.sprag.spoken == ["Hello."]
        await tts.say("Again.", request="r2")
        ends = await tts.ends(2)
        assert ends[1]["reason"] == TTSAudioEndReason.REQUEST_END
