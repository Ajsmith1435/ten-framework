#
# This file is part of TEN Framework, an open source project.
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for more information.
#
import asyncio
import json
from pathlib import Path

import pytest
from ten_runtime import Cmd, StatusCode

from conftest import FakeSprag, running
from sprag_turns_python import turns_client

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.asyncio
async def test_turn_end_sends_the_whole_turn(monkeypatch):
    async with running(monkeypatch) as t:
        await t.detecting()
        await t.turn("turn.started")
        await t.hear("I need to", True)
        await t.hear("change it.", True)
        assert t.ten_env.turns() == []
        await t.turn("turn.ended", reason="model", probability=0.9, silence=0.2)
        await t.until(t.ten_env.turns)
        assert t.ten_env.sent == [
            ("flush", {}),
            *(
                (
                    "text_data",
                    {
                        "text": text,
                        "is_final": final,
                        "metadata": {"session_id": "7"},
                    },
                )
                for text, final in (
                    ("I need to", False),
                    ("I need to change it.", False),
                    ("I need to change it.", True),
                )
            ),
        ]


@pytest.mark.asyncio
async def test_unfinished_transcript_is_finalized_then_times_out(monkeypatch):
    async with running(monkeypatch, transcript_timeout_ms=50) as t:
        await t.detecting()
        await t.turn("turn.started")
        await t.hear("hello", False)
        await t.turn("turn.ended", reason="timeout", silence=3.0)
        await t.until(t.ten_env.turns)
        assert t.ten_env.turns() == ["hello"]
        ((_, finalize),) = [e for e in t.ten_env.sent if e[0] == "asr_finalize"]
        assert finalize["finalize_id"]


@pytest.mark.asyncio
async def test_model_readings_do_not_extend_the_wait(monkeypatch):
    async with running(monkeypatch, fallback_timeout_ms=100) as t:
        await t.detecting()
        await t.hear("Hello.", True)
        for _ in range(20):
            await t.sprag.event("turn.update", probability=0.1, silence=0.1)
            await asyncio.sleep(0.02)
        assert t.ten_env.turns() == ["Hello."]


@pytest.mark.asyncio
async def test_session_setup_audio_and_agent_text(monkeypatch):
    params = {"model": "sprag-turns-next", "eot_threshold": 0.7}
    async with running(monkeypatch, params=params) as t:
        # Audio and context from before the session opened are not lost.
        await t.audio(b"\x01\x00" * 160)
        await t.data("agent_text", text="How can I help?")
        await t.detecting()
        await t.audio(b"\x02\x00" * 160)
        await t.data("agent_text", text="Which size?")
        await t.until(lambda: len(t.sprag.audio) == 640)
        await t.until(lambda: len(t.sprag.sent("context.update")) == 2)
        assert t.sprag.audio == b"\x01\x00" * 160 + b"\x02\x00" * 160
        request = t.sprag.requests[0]
        assert request.path == "/v1/turns?model=sprag-turns-next"
        assert request.headers["Authorization"] == "Bearer secret-key-123456"
        assert t.sprag.messages[0] == {
            "type": "session.update",
            "session": {
                "eot_threshold": 0.7,
                "min_silence_ms": 200,
                "eot_timeout_ms": 3000,
            },
        }
        assert [m["agent_text"] for m in t.sprag.sent("context.update")] == [
            "How can I help?",
            "Which size?",
        ]
    assert t.sprag.sent("session.close")
    assert any("'invocations': 2" in line for line in t.ten_env.logs)
    assert "secret-key-123456" not in str(t.ten_env.logs)


@pytest.mark.asyncio
async def test_audio_buffer_keeps_the_latest_eight_seconds(monkeypatch):
    sprag = FakeSprag()
    sprag.reject_statuses = [503]
    second = turns_client.BYTES_PER_SECOND
    async with running(monkeypatch, sprag) as t:
        for i in range(10):
            await t.audio(bytes([i, 0]) * (second // 2))
        await t.until(lambda: len(t.sprag.audio) >= 8 * second)
        assert len(t.sprag.audio) == 8 * second
        assert t.sprag.audio[:1] == b"\x02"


@pytest.mark.asyncio
async def test_dropped_session_fails_open_and_reconnects(monkeypatch):
    async with running(monkeypatch) as t:
        await t.detecting()
        await t.data("agent_text", text="Hi.")
        await t.turn("turn.started")
        await t.hear("Hello.", True)
        await t.sprag.socket.close()
        await t.until(t.ten_env.turns)
        assert t.ten_env.turns() == ["Hello."]
        await t.until(lambda: len(t.sprag.requests) == 2)
        await t.detecting()
        assert len(t.sprag.sent("context.update")) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("cause", ["status", "settings", "key", "bounds"])
async def test_rejected_model_still_passes_transcripts_on(monkeypatch, cause):
    sprag, params = FakeSprag(), {}
    if cause == "status":
        sprag.reject_statuses = [401] * 9
    elif cause == "settings":
        sprag.refuse_settings = True
    elif cause == "key":
        params = {"api_key": ""}
    else:
        params = {"eot_threshold": 7}
    async with running(monkeypatch, sprag, params) as t:
        await t.until(lambda: t.ten_env.log_error.called)
        await t.hear("Hello.", True)
        await t.until(t.ten_env.turns)
        await asyncio.sleep(0.05)
        assert t.ten_env.turns() == ["Hello."]
        # A rejection is not retried, and a bad config never connects.
        assert len(sprag.requests) == (cause in ("status", "settings"))
        assert "secret-key-123456" not in str(t.ten_env.logs)


@pytest.mark.asyncio
async def test_busy_server_is_retried_after_the_time_it_asks(monkeypatch):
    sprag = FakeSprag()
    sprag.reject_statuses = [429]
    sprag.retry_after = "1"
    async with running(monkeypatch, sprag) as t:
        started = asyncio.get_running_loop().time()
        await t.until(lambda: len(sprag.requests) == 2)
        assert asyncio.get_running_loop().time() - started >= 0.9
        await t.detecting()


@pytest.mark.asyncio
async def test_stopping_does_not_wait_for_the_retry(monkeypatch):
    sprag = FakeSprag()
    sprag.reject_statuses = [503] * 9
    sprag.retry_after = "30"
    async with running(monkeypatch, sprag) as t:
        await t.until(lambda: t.ten_env.log_error.called)
        started = asyncio.get_running_loop().time()
    assert asyncio.get_running_loop().time() - started < 1


@pytest.mark.asyncio
async def test_no_capacity_during_setup_is_retried(monkeypatch):
    sprag = FakeSprag()
    sprag.settings_errors = ["model_at_capacity"]
    async with running(monkeypatch, sprag) as t:
        await t.detecting()
        assert len(sprag.requests) == 2


@pytest.mark.asyncio
async def test_long_agent_text_keeps_its_end(monkeypatch):
    async with running(monkeypatch) as t:
        await t.detecting()
        await t.data("agent_text", text="a" * 20000 + "Which size?")
        await t.until(lambda: t.sprag.sent("context.update"))
        (update,) = t.sprag.sent("context.update")
        assert len(update["agent_text"]) == 20000
        assert update["agent_text"].endswith("Which size?")


@pytest.mark.asyncio
async def test_unsupported_audio_disables_the_model(monkeypatch):
    async with running(monkeypatch) as t:
        await t.detecting()
        await t.audio(b"\x00\x00" * 480, rate=48000)
        await t.until(lambda: not t.extension.gate._available)
        await t.hear("Hello.", True)
        await t.until(t.ten_env.turns)
        assert t.sprag.audio == b""


@pytest.mark.asyncio
async def test_flush_command_is_acknowledged(monkeypatch):
    async with running(monkeypatch) as t:
        await t.extension.on_cmd(t.ten_env, Cmd.create("flush"))
        result = t.ten_env.return_result.call_args.args[0]
        assert result.get_status_code() == StatusCode.OK


def test_package_metadata_agrees():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    defaults = json.loads((ROOT / "property.json").read_text())
    assert manifest["name"] == ROOT.name
    assert f'"{ROOT.name}"' in (ROOT / "addon.py").read_text()
    version = manifest["version"]
    assert f'version = "{version}"' in (ROOT / "pyproject.toml").read_text()
    client = turns_client.INTEGRATION_HEADER["X-Sprag-Integration"]
    assert client == f"ten-framework/{version}"
    properties = manifest["api"]["property"]["properties"]
    assert set(defaults) <= set(properties)
    assert set(defaults["params"]) <= set(properties["params"]["properties"])
