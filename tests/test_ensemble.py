"""Grid and ensemble tests, including a trajectory gridded by hand."""

import math

import numpy as np
import pytest

from noisecheck import ensemble, ensemble_csv, load, make_grid, run_seed, sample_on_grid, simulate

BIRTH_DEATH = load("-> A; k1\nA -> ; k2\nA = 0\nk1 = 10\nk2 = 0.1")


def test_grid_points_are_multiples_and_include_end():
    g = make_grid(1.0, 0.1)
    assert len(g) == 11 and g[-1] == pytest.approx(1.0)
    assert g[3] == 3 * 0.1                     # multiplied, not accumulated
    assert len(make_grid(1.05, 0.1)) == 11     # last point within the end time
    with pytest.raises(ValueError):
        make_grid(1.0, 0)


def test_hand_worked_gridding():
    # Firings at 0 (start), 0.5, 1.0 (exactly on a grid point), 2.7
    times = np.array([0.0, 0.5, 1.0, 2.7])
    counts = np.array([[10], [11], [12], [13]])
    grid = make_grid(3.0, 1.0)                 # 0, 1, 2, 3
    got = sample_on_grid(times, counts, grid)[:, 0]
    #            t=0  t=1 (firing at 1.0 counts)  t=2  t=3
    assert list(got) == [10, 12, 12, 13]


def test_mean_and_sd_match_numpy_on_stored_table():
    res = ensemble(BIRTH_DEATH, 20, 200, 1.0, seed=7)
    table = res.gridded[:, :, 0]
    assert np.allclose(res.mean[:, 0], table.mean(axis=0))
    assert np.allclose(res.sd[:, 0], table.std(axis=0, ddof=1))


def test_sd_is_exactly_zero_at_time_zero():
    res = ensemble(BIRTH_DEATH, 10, 50, 0.5, seed=1)
    assert (res.sd[0] == 0).all()


def test_any_run_of_an_ensemble_can_be_repeated_alone():
    res = ensemble(BIRTH_DEATH, 20, 30, 1.0, seed=99)
    again = simulate(BIRTH_DEATH, 20, seed=run_seed(99, 17))
    assert np.array_equal(sample_on_grid(again.times, again.counts, res.grid), res.gridded[17])


def test_ensemble_same_seed_identical():
    a = ensemble_csv(ensemble(BIRTH_DEATH, 10, 20, 1.0, seed=5))
    b = ensemble_csv(ensemble(BIRTH_DEATH, 10, 20, 1.0, seed=5))
    c = ensemble_csv(ensemble(BIRTH_DEATH, 10, 20, 1.0, seed=6))
    assert a == b and a != c


def test_birth_death_mean_follows_ode():
    # Mean obeys dA/dt = k1 - k2 A exactly for this linear model:
    # A(t) = (k1/k2) (1 - exp(-k2 t)).
    res = ensemble(BIRTH_DEATH, 50, 1000, 5.0, seed=3)
    exact = 100 * (1 - np.exp(-0.1 * res.grid))
    se = res.sd[:, 0] / math.sqrt(res.n_runs)
    z = np.abs(res.mean[:, 0] - exact)[1:] / se[1:]
    assert z.max() < 4


def test_ensemble_csv_layout():
    text = ensemble_csv(ensemble(BIRTH_DEATH, 2, 5, 1.0, seed=1))
    lines = text.strip().split("\n")
    assert lines[0] == "time,A_mean,A_sd"
    assert len(lines) == 4


def test_needs_two_runs():
    with pytest.raises(ValueError):
        ensemble(BIRTH_DEATH, 10, 1, 1.0)
