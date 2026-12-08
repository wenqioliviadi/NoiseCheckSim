"""Run a model many times and compute the mean and standard deviation over time.

Every run fires at different times, so before averaging we put each run on a
shared regular time grid  t_j = j * dt,  j = 0, 1, ..., M,  where t_M is the
largest multiple of dt that is not past the end time.

The value of a species at grid time t_j is its value after the last firing at
or before t_j (the step function sampled at t_j).  A firing exactly on a grid
point counts.  Time 0 is always recorded, so every grid point has a value.

With N runs this gives an N x (M+1) table per species.  The mean is the column
average; the standard deviation is the sample SD (dividing by N - 1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from .gillespie import SeedLike, Trajectory, new_seed, simulate
from .model import Model

# Keep the full N x (M+1) x species table only while it stays below this many
# numbers (about 160 MB as 64-bit integers).  Means and SDs never need it.
_MAX_STORED_VALUES = 20_000_000


def make_grid(t_end: float, dt: float) -> np.ndarray:
    """Regular grid 0, dt, 2 dt, ... up to the end time.

    Points are computed as j * dt (multiplied, not added up step by step) so
    rounding errors do not accumulate.  A tolerance of one part in a billion
    makes e.g. t_end = 1.0, dt = 0.1 include the point 1.0.
    """
    if not (dt > 0):
        raise ValueError("Grid spacing must be greater than 0.")
    if not (t_end > 0):
        raise ValueError("End time must be greater than 0.")
    M = int(np.floor(t_end / dt + 1e-9))
    return np.arange(M + 1) * dt


def sample_on_grid(times: np.ndarray, counts: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Value of every species at every grid time, shape (len(grid), n_species).

    searchsorted(..., side='right') - 1 gives, for each grid time, the index of
    the last firing at or before it.
    """
    idx = np.searchsorted(times, grid, side="right") - 1
    return counts[idx]


def run_seed(seed: int, i: int) -> np.random.SeedSequence:
    """Seed of run i in an ensemble with master seed `seed`.

    Each run gets its own independent random stream, so any single run of an
    ensemble can be repeated on its own with simulate(model, t_end, run_seed(seed, i)).
    """
    return np.random.SeedSequence(seed, spawn_key=(i,))


@dataclass
class EnsembleResult:
    species: List[str]
    grid: np.ndarray            # (M+1,)
    mean: np.ndarray            # (M+1, n_species)
    sd: np.ndarray              # (M+1, n_species)
    n_runs: int
    seed: int
    final: np.ndarray           # (n_runs, n_species) value at the last grid point
    gridded: Optional[np.ndarray]  # (n_runs, M+1, n_species) or None if too large
    runs: List[Trajectory] = field(default_factory=list)  # first few raw runs, for overlays

    def mean_of(self, species: str) -> np.ndarray:
        return self.mean[:, self.species.index(species)]

    def sd_of(self, species: str) -> np.ndarray:
        return self.sd[:, self.species.index(species)]


def ensemble(model: Model, t_end: float, n_runs: int, dt: float, seed: SeedLike = None,
             overrides: Optional[Dict[str, float]] = None, keep_runs: int = 50,
             progress: Optional[Callable[[int, int], None]] = None) -> EnsembleResult:
    """Run the model n_runs times and return gridded means and SDs."""
    if n_runs < 2:
        raise ValueError("Use at least 2 runs to compute a standard deviation.")
    if seed is None:
        seed = new_seed()
    grid = make_grid(t_end, dt)
    S = model.n_species
    store = n_runs * len(grid) * S <= _MAX_STORED_VALUES
    gridded = np.empty((n_runs, len(grid), S), dtype=np.int64) if store else None

    # Running mean and sum of squared deviations (Welford's method): numerically
    # stable, and works without keeping every run in memory.
    mean = np.zeros((len(grid), S))
    m2 = np.zeros((len(grid), S))
    final = np.empty((n_runs, S), dtype=np.int64)
    runs: List[Trajectory] = []

    for i in range(n_runs):
        traj = simulate(model, t_end, seed=run_seed(seed, i), overrides=overrides)
        g = sample_on_grid(traj.times, traj.counts, grid)
        if store:
            gridded[i] = g
        final[i] = g[-1]
        if i < keep_runs:
            runs.append(traj)
        delta = g - mean
        mean += delta / (i + 1)
        m2 += delta * (g - mean)
        if progress is not None:
            progress(i + 1, n_runs)

    sd = np.sqrt(m2 / (n_runs - 1))
    return EnsembleResult(species=list(model.species), grid=grid, mean=mean, sd=sd,
                          n_runs=n_runs, seed=int(seed), final=final, gridded=gridded, runs=runs)
