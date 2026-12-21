#
# This file is part of TEN Framework, an open source project.
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for more information.
#
import pytest

from sprag_turn_detection_python.turn_gate import (
    Finalize,
    Flush,
    Text,
    TurnGate,
)


class Clock:
    now = 100.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def gate(clock):
    gate = TurnGate(800, 1500, clock)
    gate.on_available(True)
    return gate


def turn(text):
    return Text(text, True)


def test_pause_inside_a_turn_does_not_end_it(gate):
    gate.on_turn_started()
    assert gate.on_text("I need", False) == [Flush(), Text("I need", False)]
    assert gate.on_text("I need to", True) == [Text("I need to", False)]
    assert gate.wait_ms is None
    assert gate.on_text("change", False) == [Text("I need to change", False)]
    assert gate.on_text("change it.", True) == [
        Text("I need to change it.", False)
    ]
    assert gate.on_turn_ended(0.2) == [turn("I need to change it.")]


def test_next_turn_starts_clean_and_interrupts_again(gate):
    gate.on_turn_started()
    gate.on_text("Hello.", True)
    gate.on_turn_ended(0.2)
    gate.on_turn_started()
    assert gate.on_text("Bye.", True) == [Flush(), Text("Bye.", False)]
    assert gate.on_turn_ended(0.2) == [turn("Bye.")]


def test_unconfirmed_words_are_finalized_and_waited_for(gate):
    gate.on_turn_started()
    gate.on_text("a large piz", False)
    assert gate.on_turn_ended(0.2) == [Finalize()]
    assert gate.wait_ms == 800
    assert gate.on_text("A large pizza.", True)[-1] == turn("A large pizza.")
    assert gate.wait_ms is None


def test_words_spoken_after_the_last_transcript_are_waited_for(gate, clock):
    gate.on_turn_started()
    gate.on_text("I want", True)
    clock.now += 2.0
    # Speech went on until 0.5 s ago; the transcript is older than that.
    assert gate.on_turn_ended(0.5) == [Finalize()]
    assert gate.on_text("a pizza.", True)[-1] == turn("I want a pizza.")


def test_missing_final_falls_back_to_the_interim_text(gate):
    gate.on_turn_started()
    gate.on_text("hello there", False)
    gate.on_turn_ended(0.2)
    assert gate.on_timeout() == [turn("hello there")]


@pytest.mark.parametrize("late", ["Hello there.", "Hello, bear."])
def test_late_final_of_a_sent_turn_is_not_a_new_turn(gate, clock, late):
    gate.on_turn_started()
    gate.on_text("hello there", False)
    gate.on_turn_ended(0.2)
    gate.on_timeout()
    clock.now += 0.5
    assert gate.on_text("hello there", False) == []
    assert gate.on_text(late, True) == []
    assert gate.wait_ms is None


def test_late_final_keeps_only_the_new_words(gate, clock):
    gate.on_turn_started()
    gate.on_text("I want", False)
    gate.on_turn_ended(0.2)
    gate.on_timeout()
    gate.on_turn_started()
    clock.now += 1.0
    assert gate.on_text("I want, a pizza.", True) == [
        Flush(),
        Text("a pizza.", False),
    ]


def test_unrelated_text_is_never_dropped_for_long(gate, clock):
    gate.on_turn_started()
    gate.on_text("yes", False)
    gate.on_turn_ended(0.2)
    gate.on_timeout()
    clock.now += 10
    assert gate.on_text("Yes please.", True)[-1] == Text("Yes please.", False)


def test_noise_turn_without_words_sends_nothing(gate):
    gate.on_turn_started()
    assert gate.on_turn_ended(3.0) == [Finalize()]
    assert gate.on_timeout() == []


def test_final_without_a_model_turn_is_sent_after_the_fallback(gate):
    gate.on_text("Hello.", True)
    assert gate.wait_ms == 1500
    assert gate.on_timeout() == [turn("Hello.")]


def test_turn_that_opens_late_takes_over_the_held_text(gate):
    gate.on_text("Hello.", True)
    gate.on_turn_started()
    assert gate.wait_ms is None
    assert gate.on_turn_ended(0.1) == [turn("Hello.")]


def test_unavailable_model_passes_finals_through(clock):
    gate = TurnGate(800, 1500, clock)
    assert gate.on_text("Hel", False) == [Flush(), Text("Hel", False)]
    assert gate.on_text("Hello.", True)[-1] == turn("Hello.")
    assert gate.on_text("Bye.", True)[-1] == turn("Bye.")


def test_losing_the_model_releases_held_text(gate):
    gate.on_turn_started()
    gate.on_text("Hello.", True)
    assert gate.on_available(False) == [turn("Hello.")]


def test_turn_open_when_the_model_was_lost_does_not_hold_later_text(gate):
    gate.on_turn_started()
    gate.on_available(False)
    gate.on_available(True)
    gate.on_text("Hello.", True)
    assert gate.on_timeout() == [turn("Hello.")]
    assert gate.on_text("Bye.", True) and gate.wait_ms == 1500


def test_one_interim_character_does_not_interrupt(gate):
    assert gate.on_text("I", False) == []
    assert gate.on_text("I a", False)[0] == Flush()


@pytest.mark.parametrize(
    "parts,joined",
    [
        (["One.", "Two."], "One. Two."),
        (["Один", "два"], "Один два"),
        (["你好。", "再见。"], "你好。再见。"),
        (["One. ", "Two."], "One. Two."),
    ],
)
def test_segments_are_joined_as_the_language_is_written(gate, parts, joined):
    gate.on_turn_started()
    for part in parts:
        gate.on_text(part, True)
    assert gate.on_turn_ended(0.1) == [turn(joined)]
