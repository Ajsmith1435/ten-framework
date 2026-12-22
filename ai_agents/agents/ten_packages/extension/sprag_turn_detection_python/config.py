#
# This file is part of TEN Framework, an open source project.
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for more information.
#
from urllib.parse import urlencode, urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SpragTurnsParams(BaseModel):
    """The turn model's connection and thresholds, within Sprag's bounds."""

    model_config = ConfigDict(extra="forbid")

    api_key: str = ""
    url: str = "wss://api.sprag.ai/v1/turns"
    model: str = "sprag-eot"
    eot_threshold: float = Field(default=0.6, ge=0, le=1)
    min_silence_ms: int = Field(default=200, ge=0, le=10000)
    eot_timeout_ms: int = Field(default=3000, ge=100, le=60000)

    @model_validator(mode="after")
    def check_silence_order(self) -> "SpragTurnsParams":
        if self.min_silence_ms >= self.eot_timeout_ms:
            raise ValueError("min_silence_ms must be below eot_timeout_ms")
        return self


class SpragTurnDetectionConfig(BaseModel):
    params: SpragTurnsParams = Field(default_factory=SpragTurnsParams)
    # How long an ended turn waits for the rest of its transcript.
    transcript_timeout_ms: int = Field(default=800, gt=0)
    # How long a final transcript waits when the model has no turn open.
    fallback_timeout_ms: int = Field(default=1500, gt=0)

    def session_url(self) -> str:
        parts = urlsplit(self.params.url)
        model = urlencode({"model": self.params.model})
        query = "&".join(part for part in (parts.query, model) if part)
        return urlunsplit(parts._replace(query=query))

    def session_settings(self) -> dict:
        return self.params.model_dump(exclude={"api_key", "url", "model"})

    def to_str(self) -> str:
        """A loggable summary without the key or any URL credentials."""
        params = self.params
        return (
            f"model={params.model}, host={urlsplit(params.url).hostname}, "
            f"settings={self.session_settings()}, "
            f"transcript_timeout_ms={self.transcript_timeout_ms}, "
            f"fallback_timeout_ms={self.fallback_timeout_ms}, "
            f"api_key_configured={bool(params.api_key)}"
        )
