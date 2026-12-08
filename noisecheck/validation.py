"""Validation tests V1-V5 (stochastic) and O1-O2 (ODE), runnable from the command line or the web page.

Pass criteria are fixed here in advance, as in the specification.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from scipy import stats

from .ensemble import ensemble, run_seed
from .gillespie import simulate
from .output import ensemble_csv, trajectory_csv
from .parser import load

BIRTH_DEATH_TEXT = """\
# Birth-death model for V1: steady state is Poisson with mean k1/k2 = 100
birth: -> A; k1
death: A -> ; k2
A = 0
k1 = 10
k2 = 0.1
"""


@dataclass
class V1SeedResult:
    seed: int
    mean: float
    variance: float
    fano: float            # variance / mean, should be 1 for a Poisson distribution
    chi2_p: float
    passed: bool
    finals: np.ndarray = field(repr=False)


@dataclass
class V1Result:
    seeds: List[V1SeedResult]
    expected_mean: float
    n_runs: int
    t_end: float
    passed: bool
    criteria: str


def _chi_square_poisson(values: np.ndarray, lam: float):
    """Goodness of fit of integer data to Poisson(lam).

    Bins are single values, merged from the left until each has an expected
    count of at least 5; the lowest bin also takes everything below it and the
    highest everything above, so expected counts add up to N.
    """
    n = len(values)
    lo, hi = int(stats.poisson.ppf(1e-9, lam)), int(stats.poisson.isf(1e-9, lam)) + 1
    ks = np.arange(lo, hi + 1)
    expected = n * stats.poisson.pmf(ks, lam)
    expected[0] = n * stats.poisson.cdf(lo, lam)
    expected[-1] = n * stats.poisson.sf(hi - 1, lam)
    observed = np.array([np.sum(values <= lo)] +
                        [np.sum(values == k) for k in ks[1:-1]] +
                        [np.sum(values >= hi)], dtype=float)
    bins_o, bins_e, acc_o, acc_e = [], [], 0.0, 0.0
    for o, e in zip(observed, expected):
        acc_o += o; acc_e += e
        if acc_e >= 5:
            bins_o.append(acc_o); bins_e.append(acc_e); acc_o = acc_e = 0.0
    if acc_e > 0:
        bins_o[-1] += acc_o; bins_e[-1] += acc_e
    bins_o, bins_e = np.array(bins_o), np.array(bins_e)
    bins_e *= bins_o.sum() / bins_e.sum()
    return stats.chisquare(bins_o, bins_e).pvalue


def run_v1(seeds=(1, 2, 3, 4, 5), n_runs: int = 1000, t_end: float = 100.0,
           progress=None) -> V1Result:
    """V1: the right amount of randomness.

    Birth-death model, 1000 runs to t = 100, final A collected.  Each seed
    passes if variance/mean is within 0.865-1.135 (three standard errors), the
    mean is within 1 of 100, and a chi-square test against the Poisson
    distribution gives p > 0.01.  V1 passes if at least 4 of 5 seeds pass.
    """
    model = load(BIRTH_DEATH_TEXT)
    k1, k2 = model.rates["k1"], model.rates["k2"]
    lam = k1 / k2 * (1 - math.exp(-k2 * t_end))   # exact Poisson mean at t_end
    results = []
    for s in seeds:
        res = ensemble(model, t_end, n_runs, t_end, seed=s, keep_runs=0)
        finals = res.final[:, 0].astype(float)
        mean, var = finals.mean(), finals.var(ddof=1)
        fano = var / mean
        p = _chi_square_poisson(finals, lam)
        ok = (0.865 <= fano <= 1.135) and abs(mean - k1 / k2) < 1 and p > 0.01
        results.append(V1SeedResult(s, mean, var, fano, p, ok, finals))
        if progress:
            progress(len(results), len(seeds))
    return V1Result(seeds=results, expected_mean=lam, n_runs=n_runs, t_end=t_end,
                    passed=sum(r.passed for r in results) >= 4,
                    criteria="variance/mean in [0.865, 1.135], |mean - 100| < 1, chi-square p > 0.01; "
                             "at least 4 of 5 seeds must pass")


REFERENCE_MODEL_TEXT = """\
# The six-reaction example model from Section 2 of the assignment
J1: A + B -> C; k1
J2: C -> A + B; k2
J3: 2 A -> D; k3
J4: -> A; k4
J5: D -> ; k5
$X -> A; k6
A = 100
B = 50
C = 0
D = 0
X = 10
k1 = 0.001
k2 = 0.1
k3 = 0.0005
k4 = 2
k5 = 0.05
k6 = 0.2
"""


@dataclass
class Comparison:
    """Two gridded ensembles side by side, and whether they agree."""
    name_1: str
    name_2: str
    species: List[str]
    grid: np.ndarray
    mean_1: np.ndarray
    sd_1: np.ndarray
    n_1: int
    mean_2: np.ndarray
    sd_2: np.ndarray
    n_2: int
    agreement: object
    passed: bool
    note: str = ""

    def to_json(self) -> dict:
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                for k, v in self.__dict__.items() if k != "agreement"}

    @classmethod
    def from_json(cls, d: dict) -> "Comparison":
        from .compare import compare
        arr = {k: np.array(d[k]) for k in ("grid", "mean_1", "sd_1", "mean_2", "sd_2")}
        ag = compare(d["species"], arr["mean_1"], arr["sd_1"], d["n_1"], arr["mean_2"], arr["sd_2"], d["n_2"])
        return cls(d["name_1"], d["name_2"], d["species"], arr["grid"], arr["mean_1"], arr["sd_1"], d["n_1"],
                   arr["mean_2"], arr["sd_2"], d["n_2"], ag, d["passed"], d.get("note", ""))


def tellurium_available() -> bool:
    try:
        import tellurium  # noqa: F401
        return True
    except Exception:
        return False


def tellurium_ensemble(antimony_text: str, species: List[str], t_end: float, n_runs: int, dt: float,
                       seed: int = 1, constant: Optional[Dict[str, int]] = None, progress=None):
    """Run Tellurium's own Gillespie solver n_runs times and grid with OUR gridding code."""
    import tellurium as te
    from .ensemble import make_grid, sample_on_grid
    r = te.loada(antimony_text)
    r.integrator = "gillespie"
    grid = make_grid(t_end, dt)
    table = np.empty((n_runs, len(grid), len(species)))
    for i in range(n_runs):
        r.resetToOrigin()
        r.integrator.seed = seed + i
        out = r.gillespie(0, t_end)
        cols = [c.strip("[]") for c in out.colnames]
        data = np.asarray(out)
        counts = np.empty((data.shape[0], len(species)))
        for n, s in enumerate(species):
            counts[:, n] = data[:, cols.index(s)] if s in cols else (constant or {})[s]
        table[i] = sample_on_grid(data[:, 0], counts, grid)
        if progress:
            progress(i + 1, n_runs)
    return grid, table.mean(axis=0), table.std(axis=0, ddof=1)


def run_v2(n_runs: int = 500, t_end: float = 100.0, dt: float = 1.0, seed: int = 1,
           progress=None) -> Dict[str, Comparison]:
    """V2: agreement with Tellurium, plus a negative control that must fail.

    The same model text is exported to Antimony with the mass-action rate laws
    written out; Tellurium runs it with its own Gillespie solver.  Both sets of
    runs go through the same gridding code and the rule in compare.py.  The
    negative control writes the 2 A -> D rate law as k3*A*A, a common mistake
    (the correct propensity is k3*A*(A-1)/2); this must be detected.
    """
    from .compare import compare
    from .export_antimony import to_antimony
    model = load(REFERENCE_MODEL_TEXT)
    ours = ensemble(model, t_end, n_runs, dt, seed=seed, keep_runs=0,
                    progress=(lambda i, n: progress(i, 3 * n)) if progress else None)
    const = {s: model.initial[s] for s, b in zip(model.species, model.boundary) if b}
    results = {}
    good = to_antimony(model)
    bad = good.replace("k3*A*(A-1)/2", "k3*A*A")
    assert bad != good
    for label, text, offset in (("Tellurium", good, 1), ("Tellurium, wrong rate law", bad, 2)):
        grid, m2, s2 = tellurium_ensemble(
            text, model.species, t_end, n_runs, dt, seed=seed * 100000, constant=const,
            progress=(lambda i, n, o=offset: progress(o * n + i, 3 * n)) if progress else None)
        ag = compare(model.species, ours.mean, ours.sd, n_runs, m2, s2, n_runs)
        results[label] = Comparison("NoiseCheck", label, model.species, grid, ours.mean, ours.sd, n_runs,
                                    m2, s2, n_runs, ag, ag.passed)
    results["passed"] = results["Tellurium"].passed and not results["Tellurium, wrong rate law"].passed
    return results


def null_event_lines(t_end: float, every: float = 1.0, name: str = "k1") -> str:
    n = int(np.floor(t_end / every + 1e-9))
    return "\n".join(f"at time > {_fmt_num(j * every)}: {name} = {name}" for j in range(1, n + 1)) + "\n"


def _fmt_num(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else repr(float(v))


def run_v4(n_runs: int = 1000, t_end: float = 100.0, dt: float = 1.0, seed: int = 1,
           progress=None) -> Comparison:
    """V4: an event every time unit that changes nothing (k1 = k1) must leave the
    ensemble mean and SD indistinguishable from the same model without events.

    Each such event throws away the pending reaction time and draws a new one,
    so this tests that discarding the pending reaction time is harmless."""
    from .compare import compare
    plain = load(REFERENCE_MODEL_TEXT)
    with_events = load(REFERENCE_MODEL_TEXT + null_event_lines(t_end))
    a = ensemble(plain, t_end, n_runs, dt, seed=seed, keep_runs=0,
                 progress=(lambda i, n: progress(i, 2 * n)) if progress else None)
    b = ensemble(with_events, t_end, n_runs, dt, seed=seed + 1, keep_runs=0,
                 progress=(lambda i, n: progress(n + i, 2 * n)) if progress else None)
    ag = compare(plain.species, a.mean, a.sd, n_runs, b.mean, b.sd, n_runs)
    return Comparison("No events", f"{len(with_events.events)} null events", plain.species, a.grid,
                      a.mean, a.sd, n_runs, b.mean, b.sd, n_runs, ag, ag.passed)


V5_MODEL_TEXT = """\
# Birth-death model starting at steady state; all A removed at t = 20
birth: -> A; k1
death: A -> ; k2
A = 100
k1 = 10
k2 = 0.1
at time > 20: A = 0
"""


@dataclass
class V5Result:
    grid: np.ndarray
    mean: np.ndarray
    sd: np.ndarray
    ode: np.ndarray
    n_runs: int
    all_zero_at_event: bool
    frac_within_3se: float
    passed: bool
    runs: list


def run_v5(n_runs: int = 1000, t_end: float = 60.0, dt: float = 0.5, seed: int = 1,
           progress=None) -> V5Result:
    """V5: after A is set to 0 at t = 20, the ensemble mean must follow the ODE
    restarted from zero,  A(t) = (k1/k2)(1 - exp(-k2 (t - 20))),  within three
    standard errors at 95 % or more of the grid points after t = 20, and every
    run must have A = 0 at t = 20."""
    model = load(V5_MODEL_TEXT)
    k1, k2 = model.rates["k1"], model.rates["k2"]
    res = ensemble(model, t_end, n_runs, dt, seed=seed, keep_runs=10, progress=progress)
    g = res.grid
    ode = np.where(g < 20, k1 / k2, k1 / k2 * (1 - np.exp(-k2 * (g - 20))))
    j20 = int(round(20 / dt))
    all_zero = bool(np.all(res.gridded[:, j20, 0] == 0))
    after = g > 20
    se = res.sd[after, 0] / math.sqrt(n_runs)
    frac = float(np.mean(np.abs(res.mean[after, 0] - ode[after]) < 3 * se))
    return V5Result(g, res.mean[:, 0], res.sd[:, 0], ode, n_runs, all_zero, frac,
                    all_zero and frac >= 0.95, res.runs)


@dataclass
class V3Result:
    checks: Dict[str, bool]
    passed: bool


def run_v3(model=None, t_end: float = 50.0) -> V3Result:
    """V3: the same seed gives identical output files; different seeds do not."""
    if model is None:
        model = load(BIRTH_DEATH_TEXT)
    single = lambda s: trajectory_csv(simulate(model, t_end, seed=s))
    ens = lambda s: ensemble_csv(ensemble(model, t_end, 50, 1.0, seed=s, keep_runs=0))
    r_ens = ensemble(model, t_end, 20, 1.0, seed=7)
    alone = simulate(model, t_end, seed=run_seed(7, 13))
    checks = {
        "single run: same seed gives an identical CSV": single(123) == single(123),
        "single run: different seeds give different CSVs": single(123) != single(124),
        "ensemble: same seed gives an identical CSV": ens(123) == ens(123),
        "ensemble: different seeds give different CSVs": ens(123) != ens(124),
        "ensemble: run 13 can be repeated on its own": trajectory_csv(alone) == trajectory_csv(r_ens.runs[13]),
    }
    return V3Result(checks=checks, passed=all(checks.values()))


# =========================================================================
# ODE tests O1-O2 (added with the deterministic solver)
# =========================================================================

DIMER_DECAY_TEXT = """\
# Pure dimerization: dA/dt = -k*A^2, so A(t) = A0 / (1 + k*A0*t)
bind: 2 A -> D; k
A = 100
D = 0
k = 0.01
"""


@dataclass
class O1Case:
    name: str
    grid: np.ndarray
    reference: np.ndarray      # (points,) exact or independent solution of one species
    ours: np.ndarray
    species: str
    max_rel_error: float
    passed: bool


@dataclass
class O1Result:
    cases: List[O1Case]
    tolerance: float
    passed: bool
    reference_kind: str        # "exact solution" or "libRoadRunner"


def _rel_err(ours: np.ndarray, ref: np.ndarray) -> float:
    return float(np.max(np.abs(ours - ref) / np.maximum(np.abs(ref), 1.0)))


def run_o1_exact(tolerance: float = 1e-6) -> O1Result:
    """O1a: the ODE solver against exact solutions.

    * Birth-death from 0:   A(t) = (k1/k2)(1 - exp(-k2 t))
    * Dimerization 2A -> D: A(t) = A0 / (1 + k A0 t)     (tests the A^2/2 rate law)
    * Birth-death with A set to 0 at t = 20 (tests a fixed-time event):
          A(t) = 100 for t < 20,  (k1/k2)(1 - exp(-k2 (t - 20))) after.
    Pass: maximum relative error below 1e-6 at every grid point, in every case.
    """
    from .ode import solve_ode
    cases = []

    m = load(BIRTH_DEATH_TEXT); k1, k2 = m.rates["k1"], m.rates["k2"]
    g = np.linspace(0, 100, 201)
    exact = k1 / k2 * (1 - np.exp(-k2 * g))
    ours = solve_ode(m, 100).sample(g)[:, 0]
    e = _rel_err(ours, exact)
    cases.append(O1Case("Birth–death from 0", g, exact, ours, "A", e, e < tolerance))

    m = load(DIMER_DECAY_TEXT); k, a0 = m.rates["k"], m.initial["A"]
    g = np.linspace(0, 50, 201)
    exact = a0 / (1 + k * a0 * g)
    ours = solve_ode(m, 50).sample(g)[:, 0]
    e = _rel_err(ours, exact)
    cases.append(O1Case("Dimerization 2A → D", g, exact, ours, "A", e, e < tolerance))

    m = load(V5_MODEL_TEXT); k1, k2 = m.rates["k1"], m.rates["k2"]
    g = np.linspace(0, 60, 241)
    exact = np.where(g < 20, k1 / k2, k1 / k2 * (1 - np.exp(-k2 * (g - 20))))
    ours = solve_ode(m, 60).sample(g)[:, 0]
    e = _rel_err(ours, exact)
    cases.append(O1Case("Event: A = 0 at t = 20", g, exact, ours, "A", e, e < tolerance))

    return O1Result(cases, tolerance, all(c.passed for c in cases), "exact solution")


def roadrunner_available() -> bool:
    try:
        import roadrunner  # noqa: F401
        import antimony    # noqa: F401
        return True
    except Exception:
        return False


def _roadrunner_solution(model, t_end: float, grid: np.ndarray) -> np.ndarray:
    """Integrate NoiseCheck's deterministic Antimony export with libRoadRunner (CVODE)."""
    import antimony
    import roadrunner
    from .export_antimony import to_antimony
    antimony.clearPreviousLoads()
    if antimony.loadAntimonyString(to_antimony(model, deterministic=True)) < 0:
        raise RuntimeError(antimony.getLastError())
    rr = roadrunner.RoadRunner(antimony.getSBMLString(antimony.getMainModuleName()))
    rr.integrator.relative_tolerance = 1e-10
    rr.integrator.absolute_tolerance = 1e-12
    rr.integrator.setValue("maximum_num_steps", 100000)
    rr.timeCourseSelections = ["time"] + list(model.species)
    out = np.asarray(rr.simulate(0, t_end, points=len(grid)))
    if not np.allclose(out[:, 0], grid, atol=1e-9 * max(1.0, t_end)):
        raise RuntimeError("libRoadRunner returned unexpected time points")
    return out[:, 1:]


def _o1_roadrunner_models():
    from .examples import DIMERIZATION, GENE_EXPRESSION   # imported here: examples imports this module
    return {
        "Six-reaction model": (REFERENCE_MODEL_TEXT, 100.0),
        "Gene expression, drug at t = 100": (GENE_EXPRESSION, 200.0),
        "Dimerization, switch at D > 40": (DIMERIZATION, 200.0),
    }


def run_o1_roadrunner(tolerance: float = 1e-5, n_points: int = 401) -> O1Result:
    """O1b: the ODE solver against an independent solver, libRoadRunner (CVODE),
    running NoiseCheck's deterministic Antimony export.  Covers a bimolecular
    and a dimer reaction, a boundary species, a fixed-time event and a state
    event.  Pass: maximum relative error below 1e-5 for every species, every model."""
    from .ode import solve_ode
    cases = []
    for name, (text, t_end) in _o1_roadrunner_models().items():
        model = load(text)
        grid = np.linspace(0, t_end, n_points)
        theirs = _roadrunner_solution(model, t_end, grid)
        sol = solve_ode(model, t_end)
        ours = sol.sample(grid)
        # At an event time the two solvers may put a grid point on different
        # sides of the jump, so compare away from event times (one grid point either side).
        mask = np.ones(len(grid), dtype=bool)
        for _, te in sol.events_fired:
            mask &= np.abs(grid - te) > 1.5 * (grid[1] - grid[0])
        worst, worst_sp = -1.0, model.species[0]
        for i, s in enumerate(model.species):
            e = _rel_err(ours[mask, i], theirs[mask, i])
            if e > worst:
                worst, worst_sp = e, s
        i = model.species.index(worst_sp)
        cases.append(O1Case(name, grid, theirs[:, i], ours[:, i], worst_sp, worst, worst < tolerance))
    return O1Result(cases, tolerance, all(c.passed for c in cases), "libRoadRunner")


O2_LINEAR_TEXT = """\
# Gene expression (all reactions zero- or first-order): the ODE is the exact mean
transcription: -> M; kt
translation: M -> M + P; kp
mRNA_decay: M -> ; dm
protein_decay: P -> ; dp
M = 0
P = 0
kt = 2
kp = 5
dm = 0.2
dp = 0.05
at time > 100: kt = 0
"""

O2_NONLINEAR_TEXT = """\
# A and B are made independently and destroy each other in pairs.
# The ODE predicts a steady state A = B = sqrt(k/kb) = 10; in the stochastic
# model the difference A - B wanders, so the mean of A keeps rising.
make_A: -> A; k
make_B: -> B; k
annihilate: A + B -> ; kb
A = 0
B = 0
k = 1
kb = 0.01
"""


@dataclass
class O2Case:
    name: str
    species: str
    grid: np.ndarray
    mean: np.ndarray
    sd: np.ndarray
    ode: np.ndarray
    n_runs: int
    frac_within_3se: float
    passed: bool
    rule: str


@dataclass
class O2Result:
    linear: O2Case
    nonlinear: O2Case
    passed: bool


def _o2_case(name, text, species, t_end, dt, n_runs, seed, must_agree, progress=None):
    from .ode import solve_ode
    model = load(text)
    res = ensemble(model, t_end, n_runs, dt, seed=seed, keep_runs=0, progress=progress)
    i = model.species.index(species)
    ode = solve_ode(model, t_end).sample(res.grid)[:, i]
    se = res.sd[1:, i] / math.sqrt(n_runs)
    diff = np.abs(res.mean[1:, i] - ode[1:])
    within = np.where(se > 0, diff < 3 * se, diff < 1e-9)
    frac = float(np.mean(within))
    if must_agree:
        ok, rule = frac >= 0.95, "agree: mean within 3 SE of the ODE at ≥ 95% of points"
    else:
        ok, rule = frac <= 0.50, "differ: mean more than 3 SE from the ODE at ≥ 50% of points"
    return O2Case(name, species, res.grid, res.mean[:, i], res.sd[:, i], ode, n_runs, frac, ok, rule)


def run_o2(n_runs: int = 1000, seed: int = 1, progress=None) -> O2Result:
    """O2: when does the ODE equal the stochastic mean?

    * Linear model (gene expression with a drug at t = 100): every reaction is
      zero- or first-order, so the ODE is exactly the mean.  Pass: the ensemble
      mean of protein P is within 3 SE of the ODE at >= 95% of grid points.
    * Nonlinear control (A + B annihilation at low counts): the ODE is NOT the
      mean.  Pass: the ensemble mean of A is more than 3 SE from the ODE at
      >= 50% of grid points, i.e. NoiseCheck shows the difference.
    O2 passes if both parts pass."""
    lin = _o2_case("Linear: gene expression", O2_LINEAR_TEXT, "P", 200.0, 2.0, n_runs, seed, True,
                   (lambda i, n: progress(i, 2 * n)) if progress else None)
    non = _o2_case("Nonlinear: A + B annihilation", O2_NONLINEAR_TEXT, "A", 300.0, 2.0, n_runs, seed, False,
                   (lambda i, n: progress(n + i, 2 * n)) if progress else None)
    return O2Result(lin, non, lin.passed and non.passed)


def o1_to_json(r: O1Result) -> dict:
    return {"passed": r.passed, "tolerance": r.tolerance, "reference_kind": r.reference_kind,
            "cases": [{"name": c.name, "species": c.species, "grid": c.grid.tolist(),
                       "reference": c.reference.tolist(), "ours": c.ours.tolist(),
                       "max_rel_error": c.max_rel_error, "passed": c.passed} for c in r.cases]}


def o1_from_json(d: dict) -> O1Result:
    cases = [O1Case(c["name"], np.array(c["grid"]), np.array(c["reference"]), np.array(c["ours"]),
                    c["species"], c["max_rel_error"], c["passed"]) for c in d["cases"]]
    return O1Result(cases, d["tolerance"], d["passed"], d["reference_kind"])
