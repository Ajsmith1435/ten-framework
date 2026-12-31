#
# This file is part of TEN Framework, an open source project.
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for more information.
#
import copy
from typing import Any
from urllib.parse import urlencode, urlsplit, urlunsplit

from pydantic import BaseModel, Field
from ten_ai_base import utils

DEFAULT_URL = "wss://api.sprag.ai/v1/audio/speech"
# Mono PCM16 output rates Sprag accepts; 24 kHz is its default.
SAMPLE_RATE = 24000
SAMPLE_RATES = (8000, 16000, 22050, 24000, 44100, 48000)


class SpragTTSConfig(BaseModel):
    dump: bool = False
    dump_path: str = "/tmp"
    params: dict[str, Any] = Field(default_factory=dict)

    api_key: str = ""
    url: str = DEFAULT_URL
    model: str = "chorus"
    voice: str = "wade"
    sample_rate: int = SAMPLE_RATE
    connect_timeout_sec: float = Field(default=10.0, gt=0, allow_inf_nan=False)
    receive_timeout_sec: float = Field(default=10.0, gt=0, allow_inf_nan=False)

    def update_params(self) -> None:
        """Lift the documented `params` onto typed fields and validate them."""
        values = {
            name: self.params[name]
            for name in PARAM_FIELDS
            if self.params.get(name) is not None
        }
        # A top-level url wins over params.url.
        if "url" in self.model_fields_set and self.url:
            values.pop("url", None)
        validated = SpragTTSConfig.model_validate(
            {**self.model_dump(exclude={"params"}), **values}
        )
        for name in PARAM_FIELDS:
            setattr(self, name, getattr(validated, name))
        # Anything else is a Sprag session field; the server validates it.
        self.params = {
            name: value
            for name, value in self.params.items()
            if name not in PARAM_FIELDS
        }
        self.url = self.url or DEFAULT_URL
        for name in ("api_key", "model", "voice"):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} is required")
        parsed = urlsplit(self.url)
        if parsed.scheme not in ("ws", "wss") or not parsed.hostname:
            raise ValueError("url must be a ws:// or wss:// URL")
        if self.sample_rate not in SAMPLE_RATES:
            raise ValueError(f"sample_rate must be one of {SAMPLE_RATES}")

    def session_url(self) -> str:
        """The speech socket, with the model it opens on."""
        parts = urlsplit(self.url)
        query = "&".join(
            part
            for part in (parts.query, urlencode({"model": self.model}))
            if part
        )
        return urlunsplit(parts._replace(query=query))

    def safe_url(self) -> str:
        """The endpoint without userinfo or query, for logs and metadata."""
        parts = urlsplit(self.url)
        return urlunsplit(
            (parts.scheme, parts.netloc.rsplit("@", 1)[-1], parts.path, "", "")
        )

    def to_str(self, sensitive_handling: bool = True) -> str:
        config = copy.deepcopy(self)
        if sensitive_handling:
            config.api_key = utils.encrypt(config.api_key)
            config.url = config.safe_url()
            config.params = utils.redact_json(config.params)
        return f"{config}"


PARAM_FIELDS = (
    "api_key",
    "url",
    "model",
    "voice",
    "sample_rate",
    "connect_timeout_sec",
    "receive_timeout_sec",
)
