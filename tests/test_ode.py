"""The deterministic (ODE) solver: rate laws, exact solutions, events, output."""

import math

import numpy as np
import pytest

from noisecheck import load, ode_csv, ode_equations, solve_ode, to_antimony
from noisecheck import validation as V
from noisecheck.ode import rate_law_ode

BD = "-> A; k1\nA -> ; k2\nA = 0\nk1 = 10\nk2 = 0.1\n"


def test_rate_laws_match_propensities_except_dimer():
    m = load(V.REFERENCE_MODEL_TEXT)
    laws = [rate_law_ode(m, j, times="*") for j in range(m.n_reactions)]
    assert laws == ["k1*A*B", "k2*C", "k3*A^2/2", "k4", "k5*D", "k6*X"]


def test_equations_text():
    eq = ode_equations(load(V.REFERENCE_MODEL_TEXT))
    assert eq[0] == "dA/dt = -k1·A·B + k2·C - 2·k3·A^2/2 + k4 + k6·X"
    assert eq[-1].startswith("dX/dt = 0")


def test_birth_death_exact():
    r = solve_ode(load(BD), 100)
    g = np.linspace(0, 100, 51)
    assert np.allclose(r.sample(g)[:, 0], 100 * (1 - np.exp(-0.1 * g)), rtol=1e-7, atol=1e-7)


def test_dimer_rate_law_is_A_squared_over_two():
    # dA/dt = -2 * (k A^2 / 2) = -k A^2  ->  A = A0 / (1 + k A0 t)
    r = solve_ode(load(V.DIMER_DECAY_TEXT), 20)
    g = np.linspace(0, 20, 21)
    assert np.allclose(r.sample(g)[:, 0], 100 / (1 + 0.01 * 100 * g), rtol=1e-7)
    # mass is conserved: A + 2 D = 100
    v = r.sample(g)
    assert np.allclose(v[:, 0] + 2 * v[:, 1], 100, rtol=1e-7)


def test_bimolecular_conservation():
    r = solve_ode(load("A + B -> C; k\nC -> A + B; k2\nA = 100\nB = 50\nC = 0\nk = 0.001\nk2 = 0.1"), 50)
    v = r.sample(np.linspace(0, 50, 11))
    assert np.allclose(v[:, 0] + v[:, 2], 100, rtol=1e-8)
    assert np.allclose(v[:, 1] + v[:, 2], 50, rtol=1e-8)


def test_boundary_species_stays_fixed():
    r = solve_ode(load(V.REFERENCE_MODEL_TEXT), 50)
    assert np.all(r.column("X") == 10)


def test_fixed_time_event_and_grid_convention():
    r = solve_ode(load(BD.replace("A = 0", "A = 100") + "at time > 20: A = 0"), 40)
    assert r.events_fired == [("E1", 20.0)]
    assert r.value_at(20.0)[0] == 0                       # value AFTER the event at the event time
    assert r.value_at(19.999)[0] == pytest.approx(100, rel=1e-6)
    assert r.value_at(30)[0] == pytest.approx(100 * (1 - math.exp(-1)), rel=1e-7)


def test_event_at_end_time_and_at_zero():
    r = solve_ode(load(BD + "at time > 0: A = 5\nat time > 10: A = 0"), 10)
    assert [n for n, _ in r.events_fired] == ["E1", "E2"]
    assert r.value_at(0)[0] == 5 and r.value_at(10)[0] == 0


def test_rate_change_event():
    r = solve_ode(load(BD + "at time > 50: k1 = 0"), 100)
    a50 = 100 * (1 - math.exp(-5))
    assert r.value_at(100)[0] == pytest.approx(a50 * math.exp(-5), rel=1e-6)


def test_state_event_fires_at_crossing_once():
    r = solve_ode(load("-> A; k\nA = 0\nk = 1\nat A > 10: k = 0"), 100)
    assert len(r.events_fired) == 1
    name, t = r.events_fired[0]
    assert t == pytest.approx(10, rel=1e-6)
    assert r.value_at(100)[0] == pytest.approx(10, rel=1e-6)


def test_state_event_true_at_start_fires_at_zero():
    r = solve_ode(load(BD.replace("A = 0", "A = 100") + "at A > 50: A = 0"), 10)
    assert r.events_fired == [("E1", 0.0)]


def test_cascading_state_events():
    r = solve_ode(load("-> A; k\nA = 0\nB = 0\nB -> ; d\nk = 1\nd = 0\n"
                       "at A > 5: B = 100\nat B > 50: k = 0"), 50)
    assert [n for n, _ in r.events_fired] == ["E1", "E2"]
    assert r.value_at(50)[0] == pytest.approx(5, rel=1e-5)


def test_overrides_and_bad_end_time():
    r = solve_ode(load(BD), 100, overrides={"k1": 20})
    assert r.value_at(100)[0] == pytest.approx(200 * (1 - math.exp(-10)), rel=1e-7)
    with pytest.raises(ValueError):
        solve_ode(load(BD), 0)


def test_csv_on_grid():
    from noisecheck import make_grid
    text = ode_csv(solve_ode(load(BD), 10), make_grid(10, 5))
    lines = text.strip().split("\n")
    assert lines[0] == "time,A" and len(lines) == 4 and lines[1] == "0.0,0.0"


def test_deterministic_antimony_export():
    m = load(V.REFERENCE_MODEL_TEXT)
    det, sto = to_antimony(m, deterministic=True), to_antimony(m)
    assert "k3*A^2/2" in det and "k3*A*(A-1)/2" in sto
    assert det.split("// Reactions")[1].replace("k3*A^2/2", "k3*A*(A-1)/2") == \
        sto.split("// Reactions")[1]


def test_linear_model_ode_equals_exact_stochastic_mean():
    # For birth-death the stochastic mean is exactly the ODE solution.
    from noisecheck import ensemble
    m = load(BD)
    res = ensemble(m, 50, 400, 5.0, seed=4, keep_runs=0)
    ode = solve_ode(m, 50).sample(res.grid)[:, 0]
    se = res.sd[1:, 0] / math.sqrt(400)
    assert np.all(np.abs(res.mean[1:, 0] - ode[1:]) < 4 * se)


def test_o1_exact_passes():
    assert V.run_o1_exact().passed


@pytest.mark.skipif(not V.roadrunner_available(), reason="libRoadRunner not installed")
def test_o1_roadrunner_passes():
    assert V.run_o1_roadrunner(n_points=201).passed


def test_o1_stored_result_loads():
    import json
    from pathlib import Path
    d = json.loads((Path(V.__file__).parent / "data" / "o1_stored.json").read_text())
    r = V.o1_from_json(d)
    assert r.passed and r.reference_kind == "libRoadRunner" and len(r.cases) == 3


def test_o2_small():
    r = V.run_o2(n_runs=400)
    assert r.linear.passed and r.nonlinear.passed
