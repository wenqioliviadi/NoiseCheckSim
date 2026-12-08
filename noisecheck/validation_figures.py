"""Matplotlib figures for the validation tests (used by the web page and the report)."""

from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

BLUE, RED, GREEN, PURPLE, GREY = "#2a6fdb", "#e4572e", "#29a36a", "#a352cc", "#7a7a7a"


def _badge(ax, passed: bool):
    ax.text(0.99, 0.97, "PASS" if passed else "FAIL", transform=ax.transAxes, ha="right", va="top",
            fontsize=11, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.3", fc=GREEN if passed else RED, ec="none"))


def fig_v1(res):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    first = res.seeds[0]
    lo, hi = int(first.finals.min()) - 2, int(first.finals.max()) + 3
    ax.hist(first.finals, bins=np.arange(lo, hi) - 0.5, color="#9db9e8", edgecolor=BLUE,
            label=f"NoiseCheck, {res.n_runs} runs (seed {first.seed})")
    ks = np.arange(lo, hi)
    ax.plot(ks, res.n_runs * stats.poisson.pmf(ks, res.expected_mean), "o-", color=RED,
            ms=3, lw=1.2, label="Poisson, mean 100 (exact)")
    ax.set_xlabel(f"A at t = {res.t_end:g}"); ax.set_ylabel("Number of runs")
    ax.set_title("V1: final A in the birth–death model")
    ax.legend(frameon=False, loc="upper left")
    ax = axes[1]
    xs = [r.seed for r in res.seeds]
    ax.axhspan(0.865, 1.135, color=GREEN, alpha=0.15, label="pass band (±3 SE)")
    ax.axhline(1, color=GREEN, lw=1)
    ax.plot(xs, [r.fano for r in res.seeds], "o", color=BLUE, ms=7, label="variance / mean")
    ax.set_xticks(xs); ax.set_xlabel("Seed"); ax.set_ylim(0.8, 1.2)
    ax.set_title(f"Variance/mean per seed: {sum(r.passed for r in res.seeds)}/{len(res.seeds)} pass")
    ax.legend(frameon=False, loc="lower right")
    _badge(ax, res.passed)
    fig.tight_layout()
    return fig


def fig_v3(model, t_end=30.0):
    from .gillespie import simulate
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for seed, style, color, label in [(123, "-", BLUE, "seed 123, run 1"),
                                      (123, "--", RED, "seed 123, run 2 (identical)"),
                                      (124, "-", GREEN, "seed 124")]:
        tr = simulate(model, t_end, seed=seed)
        s = tr.species[0]
        ax.step(np.append(tr.times, t_end), np.append(tr.column(s), tr.column(s)[-1]),
                where="post", ls=style, color=color, lw=1.3, label=label)
    ax.set_xlabel("Time"); ax.set_ylabel(model.species[0])
    ax.set_title("V3: the same seed gives the same run")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def fig_comparison(cmp, title: str):
    """Mean ± SD of two ensembles for each species, and the z-scores over time."""
    idx = [i for i in range(len(cmp.species)) if np.any(cmp.sd_1[:, i] > 0) or np.any(cmp.sd_2[:, i] > 0)]
    n = len(idx)
    fig = plt.figure(figsize=(3.1 * n + 1, 6.4))
    gs = fig.add_gridspec(2, n, height_ratios=[1.25, 1])
    for p, i in enumerate(idx):
        ax = fig.add_subplot(gs[0, p])
        for mean, sd, color, label in ((cmp.mean_1, cmp.sd_1, BLUE, cmp.name_1),
                                       (cmp.mean_2, cmp.sd_2, RED, cmp.name_2)):
            ax.fill_between(cmp.grid, mean[:, i] - sd[:, i], mean[:, i] + sd[:, i], color=color, alpha=0.18, lw=0)
            ax.plot(cmp.grid, mean[:, i], color=color, lw=1.6, label=label)
        ax.set_title(cmp.species[i]); ax.set_xlabel("Time")
        if p == 0:
            ax.set_ylabel("Mean ± 1 SD")
            ax.legend(frameon=False, fontsize=8)
    ax = fig.add_subplot(gs[1, :])
    t = cmp.grid[1:]
    for i in idx:
        ax.plot(t, cmp.agreement.z_mean[:, i], lw=0.8, color=BLUE, alpha=0.7)
        ax.plot(t, cmp.agreement.z_sd[:, i], lw=0.8, color=PURPLE, alpha=0.7)
    ax.plot([], [], color=BLUE, label="z of means"); ax.plot([], [], color=PURPLE, label="z of SDs")
    for y, ls in ((2, "--"), (-2, "--"), (4, "-"), (-4, "-")):
        ax.axhline(y, color=GREY, ls=ls, lw=0.8)
    lim = max(5, min(12, np.nanmax(np.abs(np.r_[cmp.agreement.z_mean[np.isfinite(cmp.agreement.z_mean)],
                                                   cmp.agreement.z_sd[np.isfinite(cmp.agreement.z_sd)]])) + 0.5))
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("Time"); ax.set_ylabel("z (difference / SE)")
    ax.set_title(cmp.agreement.report(), fontsize=9)
    ax.legend(frameon=False, loc="lower right", ncol=2, fontsize=8)
    _badge(ax, cmp.passed)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return fig


def fig_v5(res):
    fig, ax = plt.subplots(figsize=(8.5, 4))
    for tr in res.runs[:5]:
        ax.step(np.append(tr.times, res.grid[-1]), np.append(tr.column("A"), tr.column("A")[-1]),
                where="post", color=BLUE, lw=0.5, alpha=0.3)
    ax.fill_between(res.grid, res.mean - res.sd, res.mean + res.sd, color=BLUE, alpha=0.15, lw=0,
                    label="NoiseCheck mean ± 1 SD")
    ax.plot(res.grid, res.mean, color=BLUE, lw=2, label=f"NoiseCheck mean ({res.n_runs} runs)")
    ax.plot(res.grid, res.ode, "--", color=RED, lw=1.6, label="ODE, restarted from 0 at t = 20")
    ax.axvline(20, color=GREY, lw=0.8, ls=":")
    ax.set_xlabel("Time"); ax.set_ylabel("A")
    ax.set_title(f"V5: event at t = 20 sets A = 0   (all runs 0 at t = 20: {res.all_zero_at_event}; "
                 f"{100 * res.frac_within_3se:.0f}% of points within 3 SE)", fontsize=10)
    ax.legend(frameon=False, loc="lower right")
    _badge(ax, res.passed)
    fig.tight_layout()
    return fig


def fig_o1(res, title=None):
    """One panel per case: reference solution (wide, light) and NoiseCheck's ODE (dashed)."""
    n = len(res.cases)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.8), squeeze=False)
    ref_label = "exact solution" if res.reference_kind == "exact solution" else res.reference_kind
    for ax, c in zip(axes[0], res.cases):
        ax.plot(c.grid, c.reference, color="#9db9e8", lw=5, label=ref_label)
        ax.plot(c.grid, c.ours, "--", color=RED, lw=1.5, label="NoiseCheck ODE")
        ax.set_title(f"{c.name}\nmax relative error {c.max_rel_error:.1e}", fontsize=9)
        ax.set_xlabel("Time"); ax.set_ylabel(c.species)
        ax.legend(frameon=False, fontsize=8)
    _badge(axes[0][-1], res.passed)
    fig.suptitle(title or f"O1: NoiseCheck's ODE solver vs {ref_label} (pass: error < {res.tolerance:g})",
                 fontsize=11)
    fig.tight_layout()
    return fig


def fig_o2(res):
    """Stochastic mean ± SD with the ODE on top: a linear model (they must agree)
    and a nonlinear model (they must differ)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, c in zip(axes, (res.linear, res.nonlinear)):
        ax.fill_between(c.grid, c.mean - c.sd, c.mean + c.sd, color=BLUE, alpha=0.15, lw=0,
                        label="stochastic mean ± 1 SD")
        ax.plot(c.grid, c.mean, color=BLUE, lw=2, label=f"stochastic mean ({c.n_runs} runs)")
        ax.plot(c.grid, c.ode, "--", color=RED, lw=1.8, label="ODE")
        ax.set_xlabel("Time"); ax.set_ylabel(c.species)
        ax.set_title(f"{c.name}\nmust {c.rule.split(':')[0]}; {100 * c.frac_within_3se:.0f}% of points "
                     f"within 3 SE", fontsize=9)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        _badge(ax, c.passed)
    fig.suptitle("O2: the ODE equals the stochastic mean for linear models, not for nonlinear ones", fontsize=11)
    fig.tight_layout()
    return fig
