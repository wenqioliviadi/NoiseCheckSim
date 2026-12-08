"""Deterministic simulation: the ODE (reaction-rate equation) version of a model.

The same reaction list that drives the Gillespie simulator is turned into
ordinary differential equations for the molecule counts x:

    dx/dt = S · v(x)

where S is the stoichiometry matrix and v_j(x) is the deterministic rate of
reaction j (in molecules per unit time):

    ->  ...        v = k
    A   -> ...     v = k*A
    A + B -> ...   v = k*A*B
    2 A -> ...     v = k*A^2/2

The first three are exactly the stochastic propensities.  The dimer rate is
the large-count limit of the stochastic propensity k*A*(A-1)/2: the ODE treats
A as a continuous amount, so it uses A^2/2.  For models whose reactions are all
zero- or first-order, the ODE solution equals the exact mean of the stochastic
model; for bimolecular or dimer reactions the two can differ, especially at low
counts.  Showing where they differ is the point of putting them side by side.

Events
------
Events use the same rules as the stochastic simulator:
* Fixed-time events (at time > T) fire at exactly T; integration stops there,
  the assignments are applied, and integration restarts from the new state.
* State events (at A > 150) fire when A crosses the threshold.  The integrator
  locates the crossing time (scipy's event detection), stops, applies the
  event, and restarts.  State events are also checked at time 0 and after any
  other event, so an event that makes another one's condition true triggers it.
* Every event fires at most once, and simultaneous events apply in the order
  they are written.

At a grid time that is exactly an event time, the reported value is the state
AFTER the event, the same convention as the stochastic grid.

The equations are integrated with scipy's LSODA, which switches automatically
between stiff and non-stiff methods.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.integrate import solve_ivp

from .model import BIMOLECULAR, DIMER, FIRST_ORDER, ZERO_ORDER, Model

DEFAULT_RTOL = 1e-8
DEFAULT_ATOL = 1e-10


def rate_law_ode(model: Model, j: int, times: str = "·") -> str:
    """Human-readable deterministic rate law of reaction j, e.g. 'k3·A^2/2'."""
    r = model.reactions[j]
    items = list(r.reactants.items())
    n_molecules = sum(n for _, n in items)
    if n_molecules == 0:
        return r.rate
    if n_molecules == 1:
        return f"{r.rate}{times}{items[0][0]}"
    if len(items) == 1:
        return f"{r.rate}{times}{items[0][0]}^2/2"
    return f"{r.rate}{times}{items[0][0]}{times}{items[1][0]}"


def ode_equations(model: Model) -> List[str]:
    """The differential equation of every species, as text, e.g. 'dA/dt = k4 - k1·A·B + ...'."""
    S = model.stoichiometry()
    lines = []
    for i, s in enumerate(model.species):
        if model.boundary[i]:
            lines.append(f"d{s}/dt = 0   (boundary species, fixed)")
            continue
        terms = []
        for j in range(model.n_reactions):
            c = int(S[i, j])
            if c == 0:
                continue
            law = rate_law_ode(model, j)
            mag = abs(c)
            term = law if mag == 1 else f"{mag}·{law}"
            terms.append(("+ " if c > 0 else "- ") + term)
        if not terms:
            lines.append(f"d{s}/dt = 0")
            continue
        text = " ".join(terms)
        text = text[2:] if text.startswith("+ ") else "-" + text[2:]
        lines.append(f"d{s}/dt = {text}")
    return lines


@dataclass
class _Segment:
    t0: float
    t1: float
    sol: object            # scipy OdeSolution, or None for a zero-length segment
    x0: np.ndarray         # state at t0 (after any event at t0)


@dataclass
class OdeResult:
    species: List[str]
    times: np.ndarray      # (n,) fine time points for plotting, event times included
    values: np.ndarray     # (n, n_species)
    t_end: float
    events_fired: List[Tuple[str, float]] = field(default_factory=list)
    message: str = ""
    _segments: List[_Segment] = field(default_factory=list, repr=False)

    def column(self, species: str) -> np.ndarray:
        return self.values[:, self.species.index(species)]

    def sample(self, grid: np.ndarray) -> np.ndarray:
        """Values at the given times, shape (len(grid), n_species).

        A grid time equal to an event time gets the value after the event."""
        out = np.empty((len(grid), len(self.species)))
        segs = self._segments
        starts = np.array([s.t0 for s in segs])
        for n, t in enumerate(np.asarray(grid, dtype=float)):
            k = int(np.searchsorted(starts, t, side="right")) - 1
            k = max(k, 0)
            seg = segs[k]
            if seg.sol is None or t <= seg.t0:
                out[n] = seg.x0
            else:
                out[n] = seg.sol(min(t, seg.t1))
        return np.clip(out, 0.0, None)

    def value_at(self, t: float) -> np.ndarray:
        return self.sample(np.array([t]))[0]


def solve_ode(model: Model, t_end: float, overrides: Optional[Dict[str, float]] = None,
              n_points: int = 1000, rtol: float = DEFAULT_RTOL, atol: float = DEFAULT_ATOL,
              method: str = "LSODA") -> OdeResult:
    """Integrate the reaction-rate equations from time 0 to t_end."""
    if not (t_end > 0) or not math.isfinite(t_end):
        raise ValueError("End time must be a number greater than 0.")
    m = model.with_overrides(overrides)

    kinds, idx1, idx2 = m.propensity_spec()
    rate_names = list(m.rates)
    rate_pos = {name: i for i, name in enumerate(rate_names)}
    rate_val = np.array([float(m.rates[name]) for name in rate_names])   # changed by events
    rxn_rate = np.array([rate_pos[r.rate] for r in m.reactions], dtype=np.int64)
    S = m.stoichiometry().astype(float)
    sp_pos = {s: i for i, s in enumerate(m.species)}
    n_sp = m.n_species

    zero = kinds == ZERO_ORDER
    first = kinds == FIRST_ORDER
    bi = kinds == BIMOLECULAR
    dim = kinds == DIMER
    i1 = np.where(idx1 >= 0, idx1, 0)
    i2 = np.where(idx2 >= 0, idx2, 0)

    def rates(x: np.ndarray) -> np.ndarray:
        x = np.maximum(x, 0.0)       # tiny negative round-off must not flip a rate's sign
        k = rate_val[rxn_rate]
        v = np.zeros(m.n_reactions)
        v[zero] = k[zero]
        v[first] = k[first] * x[i1[first]]
        v[bi] = k[bi] * x[i1[bi]] * x[i2[bi]]
        v[dim] = k[dim] * x[i1[dim]] ** 2 / 2.0
        return v

    def rhs(t, x):
        return S @ rates(x)

    def jac(t, x):
        xp = np.maximum(x, 0.0)
        k = rate_val[rxn_rate]
        dv = np.zeros((m.n_reactions, n_sp))      # d v_j / d x_i
        for j in range(m.n_reactions):
            if first[j]:
                dv[j, i1[j]] += k[j]
            elif bi[j]:
                dv[j, i1[j]] += k[j] * xp[i2[j]]
                dv[j, i2[j]] += k[j] * xp[i1[j]]
            elif dim[j]:
                dv[j, i1[j]] += k[j] * xp[i1[j]]
        return S @ dv

    x = m.initial_vector().astype(float)
    t = 0.0
    events_fired: List[Tuple[str, float]] = []
    segments: List[_Segment] = []
    pieces_t: List[np.ndarray] = [np.array([0.0])]
    pieces_x: List[np.ndarray] = [x[None, :].copy()]

    time_events = sorted((e for e in m.events if e.is_time_event), key=lambda e: max(e.threshold, 0.0))
    state_events = [e for e in m.events if not e.is_time_event]
    state_fired = [False] * len(state_events)
    next_te = 0

    def apply(ev):
        nonlocal x
        new = []
        for name, rhs_v in ev.assignments:
            if isinstance(rhs_v, str):
                rhs_v = x[sp_pos[rhs_v]] if rhs_v in sp_pos else rate_val[rate_pos[rhs_v]]
            new.append((name, float(rhs_v)))
        x = x.copy()
        for name, v in new:
            if name in sp_pos:
                if v < 0:
                    raise RuntimeError(f"Event {ev.name} would set {name} to {v}; amounts must be >= 0.")
                x[sp_pos[name]] = v
            else:
                rate_val[rate_pos[name]] = v
        events_fired.append((ev.name, t))
        pieces_t.append(np.array([t]))
        pieces_x.append(x[None, :].copy())

    def check_state_events():
        changed = True
        while changed:
            changed = False
            for n, ev in enumerate(state_events):
                if not state_fired[n] and x[sp_pos[ev.trigger]] > ev.threshold:
                    state_fired[n] = True
                    apply(ev)
                    changed = True

    def state_event_functions():
        funcs, which = [], []
        for n, ev in enumerate(state_events):
            if state_fired[n]:
                continue
            i, thr = sp_pos[ev.trigger], ev.threshold

            def g(tt, xx, i=i, thr=thr):
                return xx[i] - thr
            g.terminal = True
            g.direction = 1
            funcs.append(g)
            which.append(n)
        return funcs, which

    if state_events:
        check_state_events()

    message = "Integration finished."
    while True:
        # fixed-time events due now (including at t = 0)
        while next_te < len(time_events) and max(time_events[next_te].threshold, 0.0) <= t \
                and max(time_events[next_te].threshold, 0.0) <= t_end:
            apply(time_events[next_te]); next_te += 1
            if state_events:
                check_state_events()

        te = max(time_events[next_te].threshold, 0.0) if next_te < len(time_events) else math.inf
        t_stop = min(te, t_end)
        if t_stop <= t:
            segments.append(_Segment(t, t, None, x.copy()))
            if t >= t_end:
                break
            continue

        funcs, which = state_event_functions()
        sol = solve_ivp(rhs, (t, t_stop), x, method=method, rtol=rtol, atol=atol,
                        dense_output=True, events=funcs or None,
                        jac=jac if method in ("LSODA", "BDF", "Radau") else None)
        if not sol.success:
            raise RuntimeError(f"The ODE solver failed at t = {sol.t[-1]:.4g}: {sol.message}")
        t_reached = float(sol.t[-1])
        segments.append(_Segment(t, t_reached, sol.sol, x.copy()))
        n_fine = max(2, int(round(n_points * (t_reached - t) / t_end)) + 1)
        tt = np.linspace(t, t_reached, n_fine)
        pieces_t.append(tt[1:])
        pieces_x.append(sol.sol(tt[1:]).T)
        x = sol.y[:, -1].copy()
        t = t_reached

        if sol.status == 1:      # a state event stopped the integration
            for k, n in enumerate(which):
                if len(sol.t_events[k]) and not state_fired[n]:
                    state_fired[n] = True
                    apply(state_events[n])
            check_state_events()
            continue
        if t >= t_end and not (next_te < len(time_events) and te <= t_end and te <= t):
            break

    times = np.concatenate(pieces_t)
    values = np.clip(np.concatenate(pieces_x), 0.0, None)
    return OdeResult(species=list(m.species), times=times, values=values, t_end=float(t_end),
                     events_fired=events_fired, message=message, _segments=segments)
