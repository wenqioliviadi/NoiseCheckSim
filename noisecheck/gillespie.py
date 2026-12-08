"""Gillespie's direct method: one stochastic trajectory.

Each step uses two random numbers:

  r1  decides WHEN the next reaction happens.
      The waiting time is exponential with rate a0 (the total propensity):
          tau = ln(1 / r1) / a0
      r1 is taken as 1 - u with u uniform on [0, 1), so r1 is never 0.

  r2  decides WHICH reaction happens.
      We walk through the reactions adding up their propensities and pick the
      first one whose running sum passes r2 * a0.  Reaction j is therefore
      chosen with probability a_j / a0, and a reaction with propensity 0 can
      never be chosen.

The run stops when a0 is 0 (nothing can ever happen again) or when the next
reaction would happen after the end time.  The trajectory has one row for the
start (time 0) plus one row per reaction firing (and one per event).

Events
------
* Fixed-time events (at time > T): after drawing tau we check whether the next
  event time T comes before t + tau.  If so we move the clock to T, apply the
  event, record the state, and go back to step 1, throwing away tau and r2.
  This is exact, not an approximation: the exponential distribution has no
  memory.  Knowing that nothing fired between t and T, the time still to wait
  after T is again exponential with the same rate, whatever tau we had drawn.
  If the event changed the rates, a fresh draw with the new total a0 is exactly
  the right waiting time.  Which reaction fires does not depend on the wait,
  so r2 can be thrown away too.
* State events (at A > 150): checked at the start and after every reaction or
  event, the only moments the state can change.
* Every event fires at most once.

This file is deliberately written as a plain Python loop so it can be read
line by line.  No library does the simulation for us.
"""

from __future__ import annotations

import math
import secrets
from dataclasses import dataclass
from typing import Dict, List, Optional, Union

import numpy as np

from .model import BIMOLECULAR, DIMER, FIRST_ORDER, ZERO_ORDER, Model

SeedLike = Union[None, int, np.random.SeedSequence]

# Random numbers are drawn from the generator in blocks for speed.  They are
# still used strictly one after another (r1, r2, r1, r2, ...).
_RANDOM_BLOCK = 4096


@dataclass
class Trajectory:
    species: List[str]
    times: np.ndarray      # shape (n_rows,)  time of the start, of each firing and of each event
    counts: np.ndarray     # shape (n_rows, n_species)
    t_end: float
    seed: object           # the seed actually used, so the run can be repeated
    stop_reason: str       # "end_time" or "no_reactions_possible"
    n_firings: int = 0
    events_fired: Optional[List[tuple]] = None   # (event name, time)

    def column(self, species: str) -> np.ndarray:
        return self.counts[:, self.species.index(species)]

    def value_at(self, t: float) -> np.ndarray:
        """Counts at time t: the state after the last change at or before t."""
        i = int(np.searchsorted(self.times, t, side="right")) - 1
        return self.counts[i]


def new_seed() -> int:
    """A fresh random seed, reported back to the user so the run can be repeated."""
    return secrets.randbelow(2**31)


def make_rng(seed: SeedLike):
    if seed is None:
        seed = new_seed()
    return np.random.Generator(np.random.PCG64(seed)), seed


def simulate(model: Model, t_end: float, seed: SeedLike = None,
             overrides: Optional[Dict[str, float]] = None,
             max_rows: int = 5_000_000) -> Trajectory:
    """Run the Gillespie direct method once from time 0 to t_end."""
    if not (t_end > 0) or not math.isfinite(t_end):
        raise ValueError("End time must be a number greater than 0.")
    m = model.with_overrides(overrides)
    rng, seed_used = make_rng(seed)

    # --- set-up: turn the model into plain Python lists for a fast loop -----
    n_rxn = m.n_reactions
    kinds, idx1, idx2 = (list(map(int, a)) for a in m.propensity_spec())
    rate_names = list(m.rates)
    rate_pos = {name: i for i, name in enumerate(rate_names)}
    rate_val = [float(m.rates[name]) for name in rate_names]   # can be changed by events
    rxn_rate = [rate_pos[r.rate] for r in m.reactions]          # which rate constant each reaction uses
    S = m.stoichiometry()
    # For each reaction, the (species index, change) pairs that are non-zero.
    # Boundary species have all-zero rows, so reactions never change them.
    changes = [[(i, int(S[i, j])) for i in range(m.n_species) if S[i, j] != 0]
               for j in range(n_rxn)]
    sp_pos = {s: i for i, s in enumerate(m.species)}

    x = [int(v) for v in m.initial_vector()]   # current counts
    t = 0.0
    times = [0.0]
    rows = [tuple(x)]
    a = [0.0] * n_rxn
    n_firings = 0
    stop_reason = "end_time"
    events_fired = []

    # Events: fixed-time ones sorted by time, state ones checked after changes.
    time_events = sorted((e for e in m.events if e.is_time_event),
                         key=lambda e: max(e.threshold, 0.0))
    state_events = [e for e in m.events if not e.is_time_event]
    state_fired = [False] * len(state_events)
    next_te = 0                                    # index of the next fixed-time event

    def record():
        times.append(t)
        rows.append(tuple(x))
        if len(times) > max_rows:
            raise RuntimeError(
                f"Stopped after {max_rows:,} reactions at time {t:.4g} of {t_end}. "
                f"The model may be growing without limit; try a shorter end time.")

    def apply(ev):
        # Work out every right-hand side first, then assign, so that
        # 'A = B, B = A' swaps rather than copies.
        new = []
        for name, rhs in ev.assignments:
            if isinstance(rhs, str):
                rhs = x[sp_pos[rhs]] if rhs in sp_pos else rate_val[rate_pos[rhs]]
            new.append((name, rhs))
        for name, v in new:
            if name in sp_pos:
                if v < 0 or v != int(v):
                    raise RuntimeError(f"Event {ev.name} would set {name} to {v}; counts must be whole numbers >= 0.")
                x[sp_pos[name]] = int(v)
            else:
                rate_val[rate_pos[name]] = float(v)
        events_fired.append((ev.name, t))
        record()

    def check_state_events():
        # An event can make another one's condition true, so repeat until quiet.
        changed = True
        while changed:
            changed = False
            for n, ev in enumerate(state_events):
                if not state_fired[n] and x[sp_pos[ev.trigger]] > ev.threshold:
                    state_fired[n] = True
                    apply(ev)
                    changed = True

    if state_events:
        check_state_events()

    uniforms = rng.random(_RANDOM_BLOCK)
    pos = 0

    while True:
        # 1. propensity of every reaction, and their total a0
        a0 = 0.0
        for j in range(n_rxn):
            kind = kinds[j]
            k = rate_val[rxn_rate[j]]
            if kind == ZERO_ORDER:
                aj = k
            elif kind == FIRST_ORDER:
                aj = k * x[idx1[j]]
            elif kind == BIMOLECULAR:
                aj = k * x[idx1[j]] * x[idx2[j]]
            else:  # DIMER
                n = x[idx1[j]]
                aj = k * n * (n - 1) / 2.0
            a[j] = aj
            a0 += aj

        te = max(time_events[next_te].threshold, 0.0) if next_te < len(time_events) else math.inf

        # 2. nothing can happen any more ...
        if a0 <= 0.0:
            if te <= t_end:          # ... until a fixed-time event changes something
                t = max(t, te)
                apply(time_events[next_te]); next_te += 1
                if state_events:
                    check_state_events()
                continue
            stop_reason = "no_reactions_possible"
            break

        # 3. two random numbers
        if pos + 2 > _RANDOM_BLOCK:
            uniforms = rng.random(_RANDOM_BLOCK)
            pos = 0
        r1 = 1.0 - uniforms[pos]          # in (0, 1], so ln(1/r1) is finite
        r2 = uniforms[pos + 1]            # in [0, 1)
        pos += 2

        # 4. WHEN: exponential waiting time with rate a0
        tau = math.log(1.0 / r1) / a0

        # 4b. a fixed-time event comes first: do it, discard tau and r2, redraw
        if te < t + tau and te <= t_end:
            t = max(t, te)
            apply(time_events[next_te]); next_te += 1
            if state_events:
                check_state_events()
            continue

        if t + tau > t_end:
            break

        # 5. WHICH: first reaction whose running sum passes r2 * a0
        target = r2 * a0
        running = 0.0
        chosen = -1
        for j in range(n_rxn):
            running += a[j]
            if running > target:
                chosen = j
                break
        if chosen < 0:
            # Only possible through floating-point rounding when r2 is very
            # close to 1: pick the last reaction that can actually fire.
            chosen = max(j for j in range(n_rxn) if a[j] > 0)

        # 6. advance the clock, update counts, record the new state
        t += tau
        for i, d in changes[chosen]:
            x[i] += d
        n_firings += 1
        record()
        if state_events:
            check_state_events()

    return Trajectory(species=list(m.species), times=np.array(times),
                      counts=np.array(rows, dtype=np.int64).reshape(len(rows), m.n_species),
                      t_end=float(t_end), seed=seed_used, stop_reason=stop_reason,
                      n_firings=n_firings, events_fired=events_fired)
