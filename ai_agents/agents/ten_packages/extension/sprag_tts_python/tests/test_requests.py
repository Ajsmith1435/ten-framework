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
NON_FATAL = int(ModuleErrorCode.NON_FATAL_ERROR.value)


def pcm(ms, value=1):
    return bytes([value, 0]) * (ms * MS // 2)


def ttfbs(ten_env):
    return [
        m["metrics"]["ttfb"]
        for m in ten_env.named("metrics")
        if "ttfb" in m["metrics"]
    ]


@pytest.mark.asyncio
async def test_request_emits_one_audio_lifecycle():
    sprag = FakeSprag()
    sprag.script["Hello."] = [
        ("audio", b""),
        ("audio", pcm(60)),
        ("audio", pcm(40)),
    ]
    async with running(sprag) as tts:
        await tts.say("Hello.")
        (end,) = await tts.ends()
        assert tts.ten_env.lifecycle() == [
            "tts_audio_start",
            "pcm",
            "tts_audio_end",
        ]
        assert tts.ten_env.pcm() == pcm(100)
        assert end["request_id"] == "r1"
        assert end["metadata"]["session_id"] == "session-r1"
        assert end["reason"] == TTSAudioEndReason.REQUEST_END
        assert end["request_total_audio_duration_ms"] == 100
        assert len(ttfbs(tts.ten_env)) == 1


@pytest.mark.asyncio
async def test_interval_runs_from_audio_start_and_ttfb_does_not_leak_in():
    sprag = FakeSprag()
    sprag.script["Hello."] = [
        ("audio", b""),
        ("sleep", 0.3),
        ("audio", pcm(500)),
        ("sleep", 0.1),
        ("audio", pcm(500)),
    ]
    async with running(sprag) as tts:
        await tts.say("Hello.")
        (end,) = await tts.ends()
        assert 90 <= end["request_event_interval_ms"] < 290
        assert end["request_total_audio_duration_ms"] == 1000
        assert ttfbs(tts.ten_env)[0] >= 290


@pytest.mark.asyncio
async def test_chunks_that_split_a_sample_are_counted_once_rejoined():
    audio = pcm(100)
    sprag = FakeSprag()
    sprag.script["Hello."] = [("audio", audio[:1001]), ("audio", audio[1001:])]
    async with running(sprag) as tts:
        await tts.say("Hello.")
        (end,) = await tts.ends()
        assert all(len(f) % 2 == 0 for f in tts.ten_env.named("pcm"))
        assert tts.ten_env.pcm() == audio
        assert end["request_total_audio_duration_ms"] == 100


@pytest.mark.asyncio
async def test_appended_text_is_one_request_on_one_session():
    async with running() as tts:
        await tts.say("One.", end=False)
        await tts.say("Two.", end=False)
        await tts.say("", end=True)
        (end,) = await tts.ends()
        assert tts.sprag.spoken == ["One.", "Two."]
        assert end["request_total_audio_duration_ms"] == 200
        assert len(tts.ten_env.named("tts_audio_start")) == 1
        assert len(ttfbs(tts.ten_env)) == 1
        assert len(tts.sprag.sessions) == 1


@pytest.mark.asyncio
async def test_interleaved_requests_keep_their_own_audio():
    sprag = FakeSprag()
    sprag.script.update(
        {"a": [("audio", pcm(10, 1))], "b": [("audio", pcm(30, 2))]}
    )
    async with running(sprag) as tts:
        await tts.say("a", end=False, request="r1")
        await tts.say("b", end=True, request="r2")
        await tts.say("a", end=True, request="r1")
        ends = await tts.ends(2)
        assert [
            (e["request_id"], e["request_total_audio_duration_ms"])
            for e in ends
        ] == [("r1", 20), ("r2", 30)]
        assert tts.ten_env.pcm() == pcm(20, 1) + pcm(30, 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["", "  \n"])
async def test_empty_request_completes_without_audio(text):
    async with running() as tts:
        await tts.say(text)
        (end,) = await tts.ends()
        assert end["request_total_audio_duration_ms"] == 0
        assert end["reason"] == TTSAudioEndReason.REQUEST_END
        assert tts.ten_env.pcm() == b""
        assert tts.sprag.spoken == []


@pytest.mark.asyncio
async def test_flush_interrupts_and_the_next_request_uses_a_new_session():
    sprag = FakeSprag()
    sprag.script["long"] = [("audio", pcm(50)), ("hold",)]
    async with running(sprag) as tts:
        await tts.say("long", end=False)
        await tts.say("never spoken")
        await tts.until(lambda: tts.ten_env.pcm())
        await tts.flush()
        (end,) = tts.ten_env.named("tts_audio_end")
        assert end["reason"] == TTSAudioEndReason.INTERRUPTED
        assert end["request_total_audio_duration_ms"] == 50
        kinds = [kind for kind, _ in tts.ten_env.events]
        assert kinds.index("tts_audio_end") < kinds.index("tts_flush_end")
        # The replacement session opens without waiting for text.
        await tts.until(lambda: tts.extension.is_connected())

        await tts.say("next", request="r2")
        ends = await tts.ends(2)
        assert ends[1]["request_id"] == "r2"
        assert ends[1]["reason"] == TTSAudioEndReason.REQUEST_END
        assert ends[1]["request_total_audio_duration_ms"] == 100
        assert tts.sprag.spoken == ["long", "next"]
        assert len(tts.sprag.sessions) == 2
        assert tts.ten_env.named("error") == []


@pytest.mark.asyncio
async def test_flush_before_the_first_audio():
    sprag = FakeSprag()
    sprag.script["slow"] = [("hold",)]
    async with running(sprag) as tts:
        await tts.say("slow")
        await tts.until(lambda: tts.sprag.spoken)
        await tts.flush()
        (end,) = tts.ten_env.named("tts_audio_end")
        assert end["reason"] == TTSAudioEndReason.INTERRUPTED
        assert end["request_event_interval_ms"] == 0
        assert end["request_total_audio_duration_ms"] == 0
        # Text of the flushed request that was still on its way is ignored
        # and does not block the next request.
        await tts.say("late")
        await tts.say("next", request="r2")
        ends = await tts.ends(2)
        assert [e["request_id"] for e in ends] == ["r1", "r2"]
        assert "late" not in tts.sprag.spoken


@pytest.mark.asyncio
async def test_flush_with_nothing_to_flush():
    async with running() as tts:
        await tts.say("Hello.")
        await tts.ends()
        await tts.flush()
        assert len(tts.ten_env.named("tts_audio_end")) == 1


@pytest.mark.asyncio
async def test_failure_after_audio_ends_the_request_as_error():
    sprag = FakeSprag()
    sprag.script["bad"] = [("audio", pcm(50)), ("fail", "server_error")]
    async with running(sprag) as tts:
        await tts.say("bad")
        await tts.say("good", request="r2")
        ends = await tts.ends(2)
        assert ends[0]["reason"] == TTSAudioEndReason.ERROR
        assert ends[0]["request_total_audio_duration_ms"] == 50
        assert ends[1]["reason"] == TTSAudioEndReason.REQUEST_END
        (error,) = tts.ten_env.named("error")
        assert error["id"] == "r1"
        assert error["code"] == NON_FATAL
        assert error["vendor_info"] == {
            "vendor": "sprag",
            "code": "server_error",
            "message": "it failed",
        }


@pytest.mark.asyncio
@pytest.mark.parametrize("steps", [[("error", "busy")], [("fail", "busy")]])
async def test_failure_before_audio_has_no_audio_lifecycle(steps):
    sprag = FakeSprag()
    sprag.script["bad"] = steps
    async with running(sprag) as tts:
        await tts.say("bad")
        await tts.say("good", request="r2")
        (end,) = await tts.ends(1)
        assert end["request_id"] == "r2"
        assert [e["id"] for e in tts.ten_env.named("error")] == ["r1"]


@pytest.mark.asyncio
async def test_failed_chunk_is_reported_once_and_later_text_still_speaks():
    sprag = FakeSprag()
    sprag.script["bad"] = [("fail", "busy")]
    async with running(sprag) as tts:
        await tts.say("bad", end=False)
        await tts.say("good", end=True)
        (end,) = await tts.ends()
        assert end["reason"] == TTSAudioEndReason.ERROR
        assert end["request_total_audio_duration_ms"] == 100
        assert len(tts.ten_env.named("error")) == 1


@pytest.mark.asyncio
async def test_silent_server_times_out():
    sprag = FakeSprag()
    sprag.script["slow"] = [("hold",)]
    async with running(sprag, params={"receive_timeout_sec": 0.05}) as tts:
        await tts.say("slow")
        await tts.say("good", request="r2")
        await tts.ends()
        (error,) = tts.ten_env.named("error")
        assert error["vendor_info"]["code"] == "receive_timeout"


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", ["completion", "flush", "error"])
async def test_dump_holds_exactly_the_emitted_pcm(tmp_path, terminal):
    tail = {"completion": [], "flush": [("hold",)], "error": [("fail", "x")]}
    sprag = FakeSprag()
    sprag.script["Hello."] = [("audio", pcm(100) + b"\x01"), *tail[terminal]]
    async with running(sprag, dump=True, dump_path=str(tmp_path)) as tts:
        await tts.say("Hello.", request="../r/1")
        await tts.until(lambda: tts.ten_env.pcm())
        if terminal == "flush":
            await tts.flush()
        await tts.ends()
        (dump,) = tmp_path.iterdir()
        assert dump.read_bytes() == tts.ten_env.pcm() == pcm(100)


@pytest.mark.asyncio
async def test_no_dump_by_default(tmp_path):
    async with running(dump_path=str(tmp_path)) as tts:
        await tts.say("Hello.")
        await tts.ends()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.asyncio
async def test_many_rapid_requests_all_complete_in_order():
    async with running() as tts:
        await asyncio.gather(
            *(tts.say(f"text {i}", request=f"r{i}") for i in range(20))
        )
        ends = await tts.ends(20)
        assert [e["request_id"] for e in ends] == [f"r{i}" for i in range(20)]
        assert {e["request_total_audio_duration_ms"] for e in ends} == {100}


@pytest.mark.asyncio
async def test_stop_while_speaking():
    sprag = FakeSprag()
    sprag.script["long"] = [("audio", pcm(50)), ("hold",)]
    async with running(sprag) as tts:
        await tts.say("long", end=False)
        await tts.say("", end=True)
        await tts.until(lambda: tts.ten_env.pcm())
    (end,) = tts.ten_env.named("tts_audio_end")
    assert end["reason"] == TTSAudioEndReason.INTERRUPTED
    assert tts.extension.client is None
    assert not tts.extension._background
