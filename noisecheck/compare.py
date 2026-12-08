"""Decide whether two ensembles agree within sampling noise.

The rule, fixed in advance in the specification:

  At every grid point after time 0, compute for each species
      z_mean = (mean1 - mean2) / sqrt(sd1^2/n1 + sd2^2/n2)
      z_sd   = (sd1 - sd2)     / sqrt(se_sd1^2 + se_sd2^2),   se_sd = sd / sqrt(2 (n - 1))
  The ensembles agree if |z| < 2 at 90 % or more of the points and |z| never
  exceeds 4, for both means and SDs.

Points where both ensembles have zero spread and equal values count as z = 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


def _z(diff: np.ndarray, se: np.ndarray) -> np.ndarray:
    z = np.zeros_like(diff, dtype=float)
    ok = se > 0
    z[ok] = diff[ok] / se[ok]
    z[(~ok) & (diff != 0)] = np.inf
    return z


@dataclass
class Agreement:
    species: List[str]
    z_mean: np.ndarray     # (points, species), grid points after time 0
    z_sd: np.ndarray
    frac_within_2: Dict[str, float]
    max_abs_z: Dict[str, float]
    passed: bool

    def report(self) -> str:
        return ", ".join(f"{k}: {100 * self.frac_within_2[k]:.1f}% of points |z|<2, max |z| {self.max_abs_z[k]:.2f}"
                         for k in ("mean", "sd"))


def compare(species, mean1, sd1, n1, mean2, sd2, n2) -> Agreement:
    mean1, sd1, mean2, sd2 = (np.asarray(a, dtype=float)[1:] for a in (mean1, sd1, mean2, sd2))
    z_mean = _z(mean1 - mean2, np.sqrt(sd1**2 / n1 + sd2**2 / n2))
    z_sd = _z(sd1 - sd2, np.sqrt(sd1**2 / (2 * (n1 - 1)) + sd2**2 / (2 * (n2 - 1))))
    frac = {"mean": float(np.mean(np.abs(z_mean) < 2)), "sd": float(np.mean(np.abs(z_sd) < 2))}
    mx = {"mean": float(np.max(np.abs(z_mean))), "sd": float(np.max(np.abs(z_sd)))}
    passed = all(frac[k] >= 0.90 and mx[k] <= 4 for k in frac)
    return Agreement(list(species), z_mean, z_sd, frac, mx, passed)
