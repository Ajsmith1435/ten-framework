#
# This file is part of TEN Framework, an open source project.
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for more information.
#
import json
from pathlib import Path

import pytest
from sprag_asr_python.config import DEFAULT_URL, SpragASRConfig

ROOT = Path(__file__).resolve().parents[1]


def config(**params):
    built = SpragASRConfig(params={"api_key": "k", "model": "m", **params})
    built.update_params()
    return built


def test_defaults():
    built = config()
    assert (built.url, built.language) == (DEFAULT_URL, "")


@pytest.mark.parametrize(
    "params",
    [
        {"api_key": " "},
        {"model": ""},
        {"model": 2},
        {"url": "https://api.sprag.ai/v1/audio/transcriptions"},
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


def test_package_metadata_agrees():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    assert manifest["name"] == ROOT.name
    assert f'"{ROOT.name}"' in (ROOT / "addon.py").read_text()
    version = f'version = "{manifest["version"]}"'
    assert version in (ROOT / "pyproject.toml").read_text()
    params = manifest["api"]["property"]["properties"]["params"]["properties"]
    defaults = json.loads((ROOT / "property.json").read_text())["params"]
    assert set(defaults) <= set(params)
