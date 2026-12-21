#
# This file is part of TEN Framework, an open source project.
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for more information.
#
"""Keeps the caller's latest audio, so a decision can be made about it."""

import base64
import io
import wave
from collections import deque

SAMPLE_WIDTH = 2


class AudioBuffer:
    """The last `max_ms` of mono PCM16 audio."""

    def __init__(self, max_ms: int) -> None:
        self._max_ms = max_ms
        self._sample_rate = 0
        self._chunks: deque[bytes] = deque()
        self._size = 0

    def append(self, pcm: bytes, sample_rate: int) -> None:
        if sample_rate != self._sample_rate:
            self._chunks.clear()
            self._size = 0
            self._sample_rate = sample_rate
        self._chunks.append(pcm)
        self._size += len(pcm)
        limit = self._bytes(self._max_ms)
        while self._chunks and self._size - len(self._chunks[0]) >= limit:
            self._size -= len(self._chunks.popleft())

    def last(self, duration_ms: int) -> dict[str, str] | None:
        """The latest audio as a Sprag `input_audio` WAV, or None if empty."""
        size = self._bytes(min(duration_ms, self._max_ms))
        pcm = b"".join(self._chunks)[-size:] if size else b""
        if not pcm:
            return None
        output = io.BytesIO()
        with wave.Wave_write(output) as wav:
            wav.setnchannels(1)
            wav.setsampwidth(SAMPLE_WIDTH)
            wav.setframerate(self._sample_rate)
            wav.writeframes(pcm)
        data = base64.b64encode(output.getvalue()).decode()
        return {"data": data, "format": "wav"}

    def _bytes(self, duration_ms: int) -> int:
        return self._sample_rate * duration_ms // 1000 * SAMPLE_WIDTH
