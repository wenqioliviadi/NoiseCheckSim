"""Simulator tests: compare against exact results we did not produce ourselves."""

import math
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from noisecheck import load, simulate, trajectory_csv

EXAMPLE = load((Path(__file__).parent.parent / "examples" / "assignment_example.txt").read_text())


def test_starts_at_initial_counts_with_one_row_per_firing():
    traj = simulate(EXAMPLE, 20, seed=3)
    assert traj.times[0] == 0
    assert (traj.counts[0] == EXAMPLE.initial_vector()).all()
    assert len(traj.times) == len(traj.counts) == traj.n_firings + 1
    assert np.all(np.diff(traj.times) > 0)
    assert traj.times[-1] <= 20


def test_each_row_differs_from_the_last_by_one_reaction():
    S = EXAMPLE.stoichiometry()
    columns = {tuple(S[:, j]) for j in range(S.shape[1])}
    traj = simulate(EXAMPLE, 30, seed=4)
    for step in np.diff(traj.counts, axis=0):
        assert tuple(step) in columns


def test_counts_never_negative_and_boundary_never_changes():
    ix = EXAMPLE.index("X")
    for seed in range(30):
        traj = simulate(EXAMPLE, 50, seed=seed)
        assert traj.counts.min() >= 0
        assert (traj.counts[:, ix] == 10).all()


def test_stops_when_nothing_can_fire():
    m = load("A -> ; k\nA = 5\nk = 1")
    traj = simulate(m, 1000, seed=1)
    assert traj.stop_reason == "no_reactions_possible"
    assert traj.n_firings == 5 and traj.counts[-1, 0] == 0


def test_zero_rate_reaction_never_fires():
    m = load("-> A; k1\n-> B; k2\nA = 0\nB = 0\nk1 = 1\nk2 = 0")
    traj = simulate(m, 200, seed=2)
    assert traj.column("B").max() == 0 and traj.n_firings > 100


def test_pure_decay_matches_exact_mean_and_variance():
    # A -> nothing with rate k: each molecule survives to time t with probability
    # p = exp(-k t), so A(t) is Binomial(A0, p): mean A0 p, variance A0 p (1 - p).
    m = load("A -> ; k\nA = 100\nk = 0.1")
    t, n_runs = 10.0, 3000
    finals = np.array([simulate(m, t, seed=s).value_at(t)[0] for s in range(n_runs)])
    p = math.exp(-0.1 * t)
    mean, var = 100 * p, 100 * p * (1 - p)
    assert abs(finals.mean() - mean) < 4 * math.sqrt(var / n_runs)
    assert abs(finals.var(ddof=1) / var - 1) < 4 * math.sqrt(2 / (n_runs - 1))


def test_waiting_times_are_exponential():
    # Constant propensity k = 2: the gaps between firings are Exponential(mean 1/2).
    m = load("-> A; k\nA = 0\nk = 2")
    traj = simulate(m, 5000, seed=11)
    gaps = np.diff(traj.times)
    assert abs(gaps.mean() - 0.5) < 4 * 0.5 / math.sqrt(len(gaps))
    assert stats.kstest(gaps, "expon", args=(0, 0.5)).pvalue > 0.001


def test_reaction_choice_proportional_to_propensity():
    # Two zero-order reactions with propensities 1 and 3: the second should be
    # chosen 3/4 of the time.
    m = load("-> A; k1\n-> B; k2\nA = 0\nB = 0\nk1 = 1\nk2 = 3")
    traj = simulate(m, 5000, seed=12)
    n_b, n = traj.counts[-1, 1], traj.n_firings
    assert abs(n_b / n - 0.75) < 4 * math.sqrt(0.75 * 0.25 / n)


def test_same_seed_same_run_different_seed_different_run():
    a = trajectory_csv(simulate(EXAMPLE, 50, seed=42))
    b = trajectory_csv(simulate(EXAMPLE, 50, seed=42))
    c = trajectory_csv(simulate(EXAMPLE, 50, seed=43))
    assert a == b and a != c


def test_no_seed_reports_the_seed_it_used():
    t1 = simulate(EXAMPLE, 20)
    t2 = simulate(EXAMPLE, 20, seed=t1.seed)
    assert np.array_equal(t1.times, t2.times) and np.array_equal(t1.counts, t2.counts)


def test_overrides_change_a_run_without_editing_the_model():
    traj = simulate(EXAMPLE, 50, seed=1, overrides={"k4": 0, "k6": 0, "A": 0})
    assert traj.counts[:, EXAMPLE.index("A")].max() == 0
    assert EXAMPLE.rates["k4"] == 2  # model unchanged


def test_bad_end_time():
    with pytest.raises(ValueError):
        simulate(EXAMPLE, 0)


def test_csv_header_and_rows():
    traj = simulate(EXAMPLE, 10, seed=5)
    lines = trajectory_csv(traj).strip().split("\n")
    assert lines[0] == "time,A,B,C,D,X"
    assert len(lines) == traj.n_firings + 2
    assert lines[1] == "0.0,100,50,0,0,10"
