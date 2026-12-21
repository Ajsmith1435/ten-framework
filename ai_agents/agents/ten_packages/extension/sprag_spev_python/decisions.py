#
# This file is part of TEN Framework, an open source project.
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for more information.
#
"""Sprag's decisions API (`POST /v1/decisions`), independent of TEN."""

import json
import time
from typing import Any

import httpx

from .config import SpragSpevParams

INTEGRATION_HEADER = {"X-Sprag-Integration": "ten-framework/0.1.0"}
ERROR_CODES = {
    400: "invalid_request",
    401: "authentication_failed",
    403: "authentication_failed",
    404: "invalid_request",
    422: "invalid_request",
    429: "rate_limited",
}


class DecisionError(Exception):
    """A failure with a stable code that is safe to return and log."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(detail or code)
        self.code = code


def build_request(
    model: str, state: Any, questions: Any, input_audio: Any = None
) -> dict[str, Any]:
    """Build the API request. Sprag validates each question's own fields."""
    if not isinstance(state, (str, dict, list)) or not state:
        raise DecisionError("invalid_request", "state is required")
    if not isinstance(questions, dict) or not questions:
        raise DecisionError("invalid_request", "questions are required")
    named = []
    for name, question in questions.items():
        if (
            not name
            or not isinstance(question, dict)
            or not question.get("type")
            or not question.get("instructions")
        ):
            raise DecisionError(
                "invalid_request", "a question needs a type and instructions"
            )
        named.append({**question, "name": name})
    request = {
        "model": model,
        "input": (
            state
            if isinstance(state, str)
            else json.dumps(state, ensure_ascii=False)
        ),
        "questions": named,
    }
    if input_audio is not None:
        request["input_audio"] = input_audio
    return request


class SpragDecisions:
    def __init__(
        self,
        params: SpragSpevParams,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._url = f"{params.base_url.rstrip('/')}/decisions"
        self._http = httpx.AsyncClient(
            headers={
                "Authorization": f"Bearer {params.api_key}",
                **INTEGRATION_HEADER,
            },
            # The caller enforces one deadline over the whole request.
            timeout=None,
            transport=transport,
        )

    async def decide(self, request: dict[str, Any]) -> dict[str, Any]:
        """Ask once and return the answers, keyed by question name."""
        started = time.monotonic()
        try:
            response = await self._http.post(self._url, json=request)
        except httpx.HTTPError as error:
            raise DecisionError(
                "provider_error", type(error).__name__
            ) from error
        if response.status_code != 200:
            raise DecisionError(
                ERROR_CODES.get(response.status_code, "provider_error"),
                f"HTTP {response.status_code} {_error_code(response)}".strip(),
            )
        names = [question["name"] for question in request["questions"]]
        try:
            body = response.json()
            answers = body["answers"]
            if len(answers) != len(names):
                raise ValueError
            # Answers come back in question order.
            keyed = {name: dict(a) for name, a in zip(names, answers)}
        except (ValueError, KeyError, TypeError) as error:
            raise DecisionError(
                "provider_error", "unexpected response"
            ) from error
        return {
            "model": body.get("model") or request["model"],
            "answers": keyed,
            "usage": body.get("usage") or {},
            "latency_ms": round((time.monotonic() - started) * 1000),
        }

    async def close(self) -> None:
        await self._http.aclose()


def _error_code(response: httpx.Response) -> str:
    """Sprag's error code. Its message is left out: it can quote the input."""
    try:
        return str(response.json()["error"]["code"])
    except (ValueError, KeyError, TypeError):
        return ""
