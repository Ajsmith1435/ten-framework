#
# This file is part of TEN Framework, an open source project.
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for more information.
#
import copy
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, Field
from ten_ai_base import utils

DEFAULT_URL = "wss://api.sprag.ai/v1/audio/transcriptions"
SAMPLE_RATE = 16000


class SpragASRConfig(BaseModel):
    params: dict[str, Any] = Field(default_factory=dict)

    api_key: str = ""
    url: str = DEFAULT_URL
    # Rhythm 2.0 has no public model id yet, so there is no default.
    model: str = ""
    # ISO-639, e.g. "en". Empty lets the model detect it.
    language: str = ""

    def update_params(self) -> None:
        """Lift the documented `params` onto typed fields and validate them."""
        values = {
            name: self.params[name]
            for name in ("api_key", "url", "model", "language")
            if self.params.get(name) is not None
        }
        validated = SpragASRConfig.model_validate(values)
        for name in values:
            setattr(self, name, getattr(validated, name))
        for name in ("api_key", "model"):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} is required")
        parts = urlsplit(self.url)
        if parts.scheme not in ("ws", "wss") or not parts.hostname:
            raise ValueError("url must be a ws:// or wss:// URL")

    def to_str(self, sensitive_handling: bool = True) -> str:
        config = copy.deepcopy(self)
        if sensitive_handling:
            config.api_key = utils.encrypt(config.api_key)
            parts = urlsplit(config.url)
            host = parts.netloc.rsplit("@", 1)[-1]
            config.url = urlunsplit((parts.scheme, host, parts.path, "", ""))
            config.params = {}
        return f"{config}"
