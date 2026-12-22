#
# This file is part of TEN Framework, an open source project.
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for more information.
#
import asyncio
import base64
import io
import json
import wave
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from sprag_spev_python.config import SpragSpevParams
from sprag_spev_python.decisions import INTEGRATION_HEADER, SpragDecisions
from sprag_spev_python.extension import SpragSpevExtension
from ten_runtime import AudioFrame, Cmd, StatusCode

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = {
    "done": {"type": "predicate", "instructions": "Is the caller done?"},
    "size": {
        "type": "choice",
        "instructions": "Which size?",
        "choices": [{"value": "small"}, {"value": "large"}],
    },
}
ANSWERS = [
    {"name": "done", "type": "predicate", "probability": 0.9},
    {"name": "size", "type": "choice", "choice": "large", "confidence": 0.8},
]


def ok(_request):
    usage = {"input_tokens": 12}
    body = {"model": "spev", "answers": ANSWERS, "usage": usage}
    return httpx.Response(200, json=body)


class Spev:
    def __init__(self, extension, ten_env, requests):
        self.extension = extension
        self.ten_env = ten_env
        self.requests = requests

    async def send(self, name="decision_evaluate", **payload):
        cmd = Cmd.create(name)
        cmd.set_property_from_json(None, json.dumps(payload))
        await self.extension.on_cmd(self.ten_env, cmd)
        result = self.ten_env.return_result.call_args.args[0]
        return result.get_status_code(), json.loads(
            result.get_property_to_json(None)[0]
        )

    async def ask(self, request_id="t1", state="Hi", **payload):
        payload.setdefault("questions", QUESTIONS)
        return await self.send(request_id=request_id, state=state, **payload)

    async def hear(self, pcm, rate=16000, channels=1):
        frame = AudioFrame.create("pcm_frame")
        frame.set_sample_rate(rate)
        frame.set_number_of_channels(channels)
        frame.set_bytes_per_sample(2)
        frame.alloc_buf(len(pcm))
        buffer = frame.lock_buf()
        buffer[:] = pcm
        frame.unlock_buf(buffer)
        await self.extension.on_audio_frame(self.ten_env, frame)

    def body(self, index=-1):
        return json.loads(self.requests[index].content)


@asynccontextmanager
async def running(respond=ok, params=None, **properties):
    requests = []

    async def handle(request):
        requests.append(request)
        response = respond(request)
        return await response if asyncio.iscoroutine(response) else response

    params = {"api_key": "secret-key-123456", **(params or {})}
    ten_env = MagicMock()
    ten_env.return_result = AsyncMock()
    ten_env.get_property_to_json = AsyncMock(
        return_value=(json.dumps({"params": params, **properties}), None)
    )
    extension = SpragSpevExtension("spev")
    await extension.on_start(ten_env)
    if extension.decisions is not None:
        await extension.decisions.close()
        extension.decisions = SpragDecisions(
            extension.config.params, httpx.MockTransport(handle)
        )
    try:
        yield Spev(extension, ten_env, requests)
    finally:
        await extension.on_stop(ten_env)


def logs(ten_env):
    return str([c for c in ten_env.mock_calls if c[0].startswith("log_")])


@pytest.mark.asyncio
async def test_answers_are_keyed_by_question():
    async with running() as spev:
        status, result = await spev.ask(state={"text": "Größe L"})
        assert status == StatusCode.OK
        assert result.pop("latency_ms") >= 0
        assert result == {
            "request_id": "t1",
            "model": "spev",
            "answers": {"done": ANSWERS[0], "size": ANSWERS[1]},
            "usage": {"input_tokens": 12},
        }
        request = spev.requests[0]
        assert str(request.url) == "https://api.sprag.ai/v1/decisions"
        assert request.headers["Authorization"] == "Bearer secret-key-123456"
        assert spev.body() == {
            "model": "spev",
            "input": '{"text": "Größe L"}',
            "questions": [
                {**QUESTIONS["done"], "name": "done"},
                {**QUESTIONS["size"], "name": "size"},
            ],
        }


@pytest.mark.asyncio
async def test_question_about_the_callers_latest_audio():
    async with running(audio_buffer_ms=1000) as spev:
        assert (await spev.ask(audio_last_ms=500))[1]["error_code"] == (
            "no_audio"
        )
        # 3 s in 10 ms frames; each holds its own index.
        for i in range(300):
            await spev.hear(i.to_bytes(2, "little") * 160)
        assert len(spev.extension.audio._chunks) == 100
        for asked, expected in ((500, 50), (9000, 100)):
            status, _ = await spev.ask(audio_last_ms=asked)
            assert status == StatusCode.OK
            clip = spev.body()["input_audio"]
            assert clip["format"] == "wav"
            data = io.BytesIO(base64.b64decode(clip["data"]))
            with wave.open(data) as wav:
                assert wav.getparams()[:4] == (1, 2, 16000, expected * 160)
                pcm = wav.readframes(expected * 160)
            assert pcm[:2] == (300 - expected).to_bytes(2, "little")
            assert pcm[-2:] == (299).to_bytes(2, "little")


@pytest.mark.asyncio
async def test_unsupported_audio_is_ignored_with_one_error():
    async with running() as spev:
        await spev.hear(b"\x00" * 640, channels=2)
        await spev.hear(b"\x00" * 640, channels=2)
        assert spev.ten_env.log_error.call_count == 1
        _, result = await spev.ask(audio_last_ms=100)
        assert result["error_code"] == "no_audio"


@pytest.mark.asyncio
async def test_given_clip_is_sent_as_is():
    clip = {"data": "AAAA", "format": "mp3"}
    async with running() as spev:
        await spev.ask(input_audio=clip, audio_last_ms=100)
        assert spev.body()["input_audio"] == clip


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {"state": ""},
        {"state": 5},
        {"questions": {}},
        {"questions": [QUESTIONS["done"]]},
        {"questions": {"q": {"type": "predicate"}}},
        {"questions": {"q": {"instructions": "Sure?"}}},
        {"audio_last_ms": 0},
        {"audio_last_ms": "all"},
        {"audio_last_ms": True},
        {"input_audio": {"format": "wav"}},
        {"request_id": ""},
        {"request_id": 7},
    ],
)
async def test_invalid_requests_never_reach_sprag(payload):
    async with running() as spev:
        status, result = await spev.ask(**payload)
        assert status == StatusCode.ERROR
        assert result["error_code"] == "invalid_request"
        assert spev.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status_code,error_code",
    [
        (400, "invalid_request"),
        (401, "authentication_failed"),
        (429, "rate_limited"),
        (502, "provider_error"),
    ],
)
async def test_provider_errors_have_stable_codes(status_code, error_code):
    error = {"code": "model_limit_exceeded", "message": "private words"}

    def respond(_request):
        return httpx.Response(status_code, json={"error": error})

    async with running(respond) as spev:
        status, result = await spev.ask(state="private words")
        assert status == StatusCode.ERROR
        assert result == {"error_code": error_code, "request_id": "t1"}
        assert "model_limit_exceeded" in logs(spev.ten_env)
        assert "private words" not in logs(spev.ten_env)
        assert "secret-key-123456" not in logs(spev.ten_env)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body", [b"oops", b"{}", b'{"answers": []}', b'{"answers": [1, 2]}']
)
async def test_unexpected_responses(body):
    async with running(lambda _r: httpx.Response(200, content=body)) as spev:
        _, result = await spev.ask()
        assert result["error_code"] == "provider_error"


@pytest.mark.asyncio
async def test_network_failure():
    def respond(_request):
        raise httpx.ConnectError("refused")

    async with running(respond) as spev:
        _, result = await spev.ask()
        assert result["error_code"] == "provider_error"


@pytest.mark.asyncio
async def test_deadline_covers_the_whole_request():
    async with running(
        lambda _r: asyncio.sleep(5), params={"timeout_ms": 30}
    ) as spev:
        _, result = await spev.ask()
        assert result["error_code"] == "timeout"
        assert spev.extension.pending == {}


@pytest.mark.asyncio
async def test_abort_cancels_only_its_request():
    release = asyncio.Event()

    async def respond(request):
        await release.wait()
        return ok(request)

    async with running(respond) as spev:
        first = asyncio.create_task(spev.ask("one"))
        second = asyncio.create_task(spev.ask("two"))
        while len(spev.requests) < 2:
            await asyncio.sleep(0)
        assert (await spev.ask("two"))[1]["error_code"] == (
            "duplicate_request_id"
        )
        assert await spev.send("abort", request_id="one") == (
            StatusCode.OK,
            {"request_id": "one", "cancelled": True},
        )
        assert (await first)[1]["error_code"] == "cancelled"
        release.set()
        assert (await second)[0] == StatusCode.OK
        _, result = await spev.send("abort", request_id="one")
        assert result["cancelled"] is False


@pytest.mark.asyncio
async def test_unknown_command():
    async with running() as spev:
        _, result = await spev.send("dance", request_id="t1")
        assert result["error_code"] == "unknown_command"


@pytest.mark.asyncio
@pytest.mark.parametrize("params", [{"api_key": ""}, {"timeout_ms": "soon"}])
async def test_unusable_config_answers_with_an_error(params):
    async with running(params=params) as spev:
        _, result = await spev.ask()
        assert result["error_code"] == "not_configured"
        assert "secret-key-123456" not in logs(spev.ten_env)


def test_package_metadata_agrees():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    defaults = json.loads((ROOT / "property.json").read_text())
    version = manifest["version"]
    assert manifest["name"] == ROOT.name
    assert f'"{ROOT.name}"' in (ROOT / "addon.py").read_text()
    assert f'version = "{version}"' in (ROOT / "pyproject.toml").read_text()
    assert INTEGRATION_HEADER["X-Sprag-Integration"].endswith(f"/{version}")
    properties = manifest["api"]["property"]["properties"]
    assert set(defaults) == set(properties)
    assert set(defaults["params"]) == set(properties["params"]["properties"])
    assert set(defaults["params"]) == set(SpragSpevParams.model_fields)
