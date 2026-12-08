"""Plots.  Stochastic trajectories are drawn as step functions: the count stays
constant between firings and then jumps ('hv' = horizontal, then vertical)."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import plotly.graph_objects as go

from .ensemble import EnsembleResult
from .gillespie import Trajectory
from .ode import OdeResult

COLORS = ["#2a6fdb", "#e4572e", "#29a36a", "#a352cc", "#f2a541", "#17a2b8", "#7a7a7a", "#c2185b"]


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def _extend_to_end(times: np.ndarray, values: np.ndarray, t_end: float):
    """Add a final point at t_end so the last step is drawn to the end time."""
    if times[-1] < t_end:
        return np.append(times, t_end), np.append(values, values[-1])
    return times, values


def plot_trajectory(traj: Trajectory, species: Optional[List[str]] = None,
                    title: str = "Single run") -> go.Figure:
    species = species or traj.species
    fig = go.Figure()
    for n, s in enumerate(species):
        t, y = _extend_to_end(traj.times, traj.column(s), traj.t_end)
        fig.add_trace(go.Scatter(x=t, y=y, mode="lines", line_shape="hv", name=s,
                                 line=dict(color=COLORS[n % len(COLORS)], width=1.5)))
    fig.update_layout(title=title, xaxis_title="Time", yaxis_title="Molecule count",
                      template="plotly_white", hovermode="x unified")
    return fig


def plot_ensemble(res: EnsembleResult, species: Optional[List[str]] = None,
                  overlay: int = 0, title: str = "Ensemble mean ± 1 SD",
                  ode: Optional[OdeResult] = None) -> go.Figure:
    """Mean with a shaded ±1 SD band; optionally overlay the first `overlay` runs
    and the deterministic ODE solution (dashed)."""
    species = species or res.species
    fig = go.Figure()
    t_end = res.grid[-1]
    for n, s in enumerate(species):
        color = COLORS[n % len(COLORS)]
        for traj in res.runs[:overlay]:
            t, y = _extend_to_end(traj.times, traj.column(s), traj.t_end)
            fig.add_trace(go.Scatter(x=t, y=y, mode="lines", line_shape="hv", showlegend=False,
                                     line=dict(color=_rgba(color, 0.25), width=0.8),
                                     hoverinfo="skip", legendgroup=s))
        m, sd = res.mean_of(s), res.sd_of(s)
        fig.add_trace(go.Scatter(x=np.concatenate([res.grid, res.grid[::-1]]),
                                 y=np.concatenate([m + sd, (m - sd)[::-1]]),
                                 fill="toself", fillcolor=_rgba(color, 0.2), line=dict(width=0),
                                 hoverinfo="skip", showlegend=False, legendgroup=s))
        fig.add_trace(go.Scatter(x=res.grid, y=m, mode="lines", name=f"{s} mean",
                                 line=dict(color=color, width=2), legendgroup=s))
        if ode is not None and s in ode.species:
            fig.add_trace(go.Scatter(x=ode.times, y=ode.column(s), mode="lines", name=f"{s} ODE",
                                     line=dict(color=color, width=2, dash="dash"), legendgroup=s))
    fig.update_layout(title=f"{title} ({res.n_runs} runs)", xaxis_title="Time",
                      yaxis_title="Molecule count", template="plotly_white",
                      xaxis_range=[0, t_end])
    return fig


def plot_ode(res: OdeResult, species: Optional[List[str]] = None,
             title: str = "Deterministic (ODE) solution") -> go.Figure:
    species = species or res.species
    fig = go.Figure()
    for n, s in enumerate(species):
        fig.add_trace(go.Scatter(x=res.times, y=res.column(s), mode="lines", name=s,
                                 line=dict(color=COLORS[n % len(COLORS)], width=2)))
    fig.update_layout(title=title, xaxis_title="Time", yaxis_title="Amount (molecules)",
                      template="plotly_white", hovermode="x unified", xaxis_range=[0, res.t_end])
    return fig
