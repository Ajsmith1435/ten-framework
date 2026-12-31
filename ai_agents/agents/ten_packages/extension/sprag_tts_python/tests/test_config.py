#
# This file is part of TEN Framework, an open source project.
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for more information.
#
import json
from pathlib import Path

import pytest
from sprag_tts_python.config import DEFAULT_URL, SpragTTSConfig

from conftest import running

ROOT = Path(__file__).resolve().parents[1]


def config(top=None, **params):
    built = SpragTTSConfig(**(top or {}), params={"api_key": "k", **params})
    built.update_params()
    return built


def test_defaults():
    built = config()
    assert built.session_url() == f"{DEFAULT_URL}?model=chorus"
    assert (built.voice, built.sample_rate) == ("wade", 24000)
    assert built.dump is False


def test_endpoint_precedence_and_vendor_params():
    top = {"url": "ws://top/speech"}
    assert config(top, url="ws://nested/speech").url == "ws://top/speech"
    built = config(url="ws://nested/speech?region=us", style="calm")
    assert built.session_url() == "ws://nested/speech?region=us&model=chorus"
    assert built.params == {"style": "calm"}


@pytest.mark.parametrize("rate", [8000, 16000, 22050, 24000, 44100, 48000])
def test_supported_sample_rates(rate):
    assert config(sample_rate=rate).sample_rate == rate


@pytest.mark.parametrize(
    "params",
    [
        {"api_key": ""},
        {"api_key": " "},
        {"model": ""},
        {"voice": ""},
        {"url": "https://api.sprag.ai/v1/audio/speech"},
        {"sample_rate": 32000},
        {"receive_timeout_sec": 0},
        {"connect_timeout_sec": float("nan")},
    ],
)
def test_invalid_params(params):
    with pytest.raises(ValueError):
        config(**params)


def test_logged_config_hides_secrets():
    text = config(
        api_key="secret-key-123456", url="wss://user:pw@host/v1?token=t0ken"
    ).to_str()
    for secret in ("secret-key-123456", "user:pw", "t0ken"):
        assert secret not in text


@pytest.mark.asyncio
@pytest.mark.parametrize("params", [{"api_key": ""}, {"sample_rate": "loud"}])
async def test_bad_config_is_fatal_and_does_not_block_requests(params):
    async with running(params=params) as tts:
        (error,) = tts.ten_env.named("error")
        assert error["code"] == -1000
        await tts.say("one")
        await tts.say("two", request="r2")
        await tts.until(lambda: len(tts.ten_env.named("error")) == 3)
        assert [e["id"] for e in tts.ten_env.named("error")] == ["", "r1", "r2"]
        assert tts.sprag.headers == []


def test_package_metadata_agrees():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    assert manifest["name"] == ROOT.name
    assert f'"{ROOT.name}"' in (ROOT / "addon.py").read_text()
    assert (
        f'version = "{manifest["version"]}"'
        in (ROOT / "pyproject.toml").read_text()
    )
    client = (ROOT / "sprag_tts.py").read_text()
    assert f'ten-framework/{manifest["version"]}"' in client
    params = manifest["api"]["property"]["properties"]["params"]["properties"]
    for path in [ROOT / "property.json", *(ROOT / "tests/configs").iterdir()]:
        assert set(json.loads(path.read_text())["params"]) <= set(params)
