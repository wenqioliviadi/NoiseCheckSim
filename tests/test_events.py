"""Events: parsing, error messages, and exact behaviour in small cases."""

import numpy as np
import pytest

from noisecheck import load, parse, simulate

BD = "-> A; k1\nA -> ; k2\nA = 100\nk1 = 10\nk2 = 0.1\n"


def test_events_parsed_and_named_in_order():
    m = load(BD + "at time > 20: A = 0\nat A > 150: k1 = 0, k2 = 0.5")
    assert [e.name for e in m.events] == ["E1", "E2"]
    assert m.events[0].is_time_event and m.events[0].threshold == 20
    assert m.events[1].trigger == "A" and m.events[1].assignments == [("k1", 0.0), ("k2", 0.5)]


def test_event_with_parentheses_and_name_on_right():
    m = load(BD + "at (time > 1): k1 = k1")
    assert m.events[0].assignments == [("k1", "k1")]


@pytest.mark.parametrize("line, words", [
    ("at time > 20 A = 0", "Could not read this event"),
    ("at time > 20: Z = 0", "not a species or rate constant"),
    ("at Z > 20: A = 0", "not a species"),
    ("at time > 20: A = 2.5", "whole numbers"),
    ("at time > 20: k1 = -1", "negative"),
    ("at time > 20: A = ", "Could not read the assignment"),
    ("at time > 20: A = Q", "not a species or rate constant"),
])
def test_event_errors(line, words):
    res = parse(BD + line)
    assert not res.ok
    assert any(words in e.message and e.line == 6 for e in res.errors), [str(e) for e in res.errors]


def test_fixed_time_event_fires_exactly_at_its_time():
    m = load(BD + "at time > 20: A = 0")
    tr = simulate(m, 40, seed=1)
    assert tr.events_fired == [("E1", 20.0)]
    assert 20.0 in tr.times and tr.value_at(20.0)[0] == 0
    assert tr.value_at(19.999)[0] > 50


def test_each_event_fires_once():
    m = load(BD + "at time > 5: A = 0\nat A > 50: A = 0")
    tr = simulate(m, 100, seed=3)
    assert [e for e, _ in tr.events_fired].count("E1") == 1
    assert [e for e, _ in tr.events_fired].count("E2") == 1   # A starts at 100: fires at t = 0


def test_state_event_stops_production_at_exact_count():
    # A is made one at a time; when it first exceeds 10 (A = 11) production stops.
    m = load("-> A; k\nA = 0\nk = 1\nat A > 10: k = 0")
    tr = simulate(m, 1000, seed=2)
    assert tr.counts[-1, 0] == 11 and tr.n_firings == 11
    assert tr.stop_reason == "no_reactions_possible"


def test_event_can_restart_a_stopped_system():
    m = load("A -> ; k\nA = 5\nk = 1\nat time > 50: A = 3")
    tr = simulate(m, 100, seed=4)
    assert tr.n_firings == 8 and ("E1", 50.0) in tr.events_fired
    assert tr.value_at(50)[0] == 3


def test_rate_change_stops_firing():
    m = load("-> A; k\nA = 0\nk = 1\nat time > 10: k = 0")
    tr = simulate(m, 100, seed=5)
    assert tr.times[-1] == 10.0 and np.all(tr.times[:-1] < 10)


def test_assignments_are_simultaneous():
    m = load("A -> B; k\nB -> A; k\nA = 7\nB = 2\nk = 0\nat time > 1: A = B, B = A")
    tr = simulate(m, 5, seed=1)
    assert list(tr.counts[-1]) == [2, 7]


def test_event_after_end_time_never_fires():
    m = load(BD + "at time > 500: A = 0")
    assert simulate(m, 100, seed=1).events_fired == []


def test_events_reproducible_with_seed():
    m = load(BD + "at time > 20: A = 0\nat A > 110: k1 = 5")
    a, b = simulate(m, 60, seed=9), simulate(m, 60, seed=9)
    assert np.array_equal(a.times, b.times) and np.array_equal(a.counts, b.counts)
