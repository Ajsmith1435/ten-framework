#
# This file is part of TEN Framework, an open source project.
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for more information.
#
"""Holds the caller's transcript until the turn model says the turn is over.

Pure logic: each input returns the actions to take, and `wait_ms` says how
long to wait for more input before calling `on_timeout`.
"""

import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass

# How long a text committed before its final transcript can still be revised.
REVISION_WINDOW_SEC = 2.0


@dataclass(frozen=True)
class Flush:
    """The caller started a new turn: interrupt the agent."""


@dataclass(frozen=True)
class Finalize:
    """The turn ended with words still unconfirmed: ask the ASR for them."""


@dataclass(frozen=True)
class Text:
    text: str
    is_final: bool


Action = Flush | Finalize | Text


class TurnGate:
    def __init__(
        self,
        transcript_timeout_ms: int,
        fallback_timeout_ms: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._transcript_timeout_ms = transcript_timeout_ms
        self._fallback_timeout_ms = fallback_timeout_ms
        self._clock = clock
        # While the model is unavailable, every final transcript ends a turn.
        self._available = False
        self._turn_open = False
        self._flushed = False
        self._final = ""
        self._interim = ""
        self._last_text_at = 0.0
        # An interim text already sent as a turn, whose final may still come.
        self._committed = ""
        self._committed_at = 0.0
        # The turn has ended and its last final transcript is still due.
        self._awaiting_final = False
        self.wait_ms: int | None = None

    def on_text(self, text: str, is_final: bool) -> list[Action]:
        text = self._without_committed(text, is_final)
        if not text.strip():
            return []
        self._last_text_at = self._clock()
        if is_final:
            self._final = _join(self._final, text)
            self._interim = ""
        else:
            self._interim = text

        actions: list[Action] = []
        heard = _join(self._final, self._interim)
        if not self._flushed:
            # A single interim character is too little to interrupt for.
            if not is_final and len(heard.strip()) < 2:
                return []
            self._flushed = True
            actions.append(Flush())
        actions.append(Text(heard, False))

        if is_final and not self._turn_open:
            if not self._available or self._awaiting_final:
                return actions + self._commit()
            # The model heard no turn, or has not reported it yet.
            self.wait_ms = self._fallback_timeout_ms
        return actions

    def on_turn_started(self) -> list[Action]:
        # Text still held from the last turn becomes the start of this one.
        self._turn_open = True
        self._awaiting_final = False
        self.wait_ms = None
        return []

    def on_turn_ended(self, silence_sec: float) -> list[Action]:
        self._turn_open = False
        speech_ended_at = self._clock() - silence_sec
        if (
            self._final
            and not self._interim
            and self._last_text_at >= speech_ended_at
        ):
            return self._commit()
        # The last words are unconfirmed, or not transcribed at all yet.
        self._awaiting_final = True
        self.wait_ms = self._transcript_timeout_ms
        return [Finalize()]

    def on_timeout(self) -> list[Action]:
        return self._commit()

    def on_available(self, available: bool) -> list[Action]:
        self._available = available
        self._turn_open = False
        if not available and self._final:
            return self._commit()
        return []

    def _commit(self) -> list[Action]:
        text = _join(self._final, self._interim).strip()
        if self._interim:
            self._committed = self._interim
            self._committed_at = self._clock()
        self._final = self._interim = ""
        self._flushed = False
        self._awaiting_final = False
        self.wait_ms = None
        return [Text(text, True)] if text else []

    def _without_committed(self, text: str, is_final: bool) -> str:
        """Drop the part of a late transcript that was already sent."""
        if not self._committed:
            return text
        now = self._clock()
        rest = _after_prefix(text, self._committed)
        recent = now - self._committed_at <= REVISION_WINDOW_SEC
        if not recent or (rest is None and self._turn_open):
            self._committed = ""
            return text
        if is_final:
            self._committed = ""
        else:
            self._committed_at = now
        # Without a match this is a reworded version of what was sent.
        return rest or ""


def _join(first: str, second: str) -> str:
    if not first or not second:
        return first or second
    left, right = first[-1], second[0]
    spaced = left.isspace() or right.isspace() or _is_wide(left + right)
    return first + ("" if spaced else " ") + second


def _is_wide(text: str) -> bool:
    """Chinese and Japanese are written without spaces between words."""
    return any(unicodedata.east_asian_width(c) in "WF" for c in text)


def _after_prefix(text: str, prefix: str) -> str | None:
    """What follows `prefix` in `text`, ignoring case and punctuation."""
    wanted = [c for c in prefix.casefold() if c.isalnum()]
    matched = 0
    for index, char in enumerate(text):
        if not char.isalnum():
            continue
        if matched == len(wanted):
            return text[index:]
        if char.casefold() != wanted[matched]:
            return None
        matched += 1
    return "" if matched == len(wanted) else None
