#
# This file is part of TEN Framework, an open source project.
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for more information.
#
from urllib.parse import urlsplit

from pydantic import BaseModel, Field


class SpragSpevParams(BaseModel):
    api_key: str = ""
    base_url: str = "https://api.sprag.ai/v1"
    model: str = "spev"
    timeout_ms: int = Field(default=2500, ge=1, le=30000)


class SpragSpevConfig(BaseModel):
    params: SpragSpevParams = Field(default_factory=SpragSpevParams)
    # How much of the caller's latest audio to keep for questions about it.
    audio_buffer_ms: int = Field(default=30000, ge=0, le=60000)

    def to_str(self) -> str:
        """A loggable summary without the key or any URL credentials."""
        return (
            f"model={self.params.model}, "
            f"host={urlsplit(self.params.base_url).hostname}, "
            f"timeout_ms={self.params.timeout_ms}, "
            f"audio_buffer_ms={self.audio_buffer_ms}, "
            f"api_key_configured={bool(self.params.api_key)}"
        )
