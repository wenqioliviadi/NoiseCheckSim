"""Command-line use.

    python -m noisecheck check    model.txt
    python -m noisecheck run      model.txt --end 100 --seed 1 --csv run.csv --plot run.html
    python -m noisecheck ensemble model.txt --end 100 --runs 500 --dt 1 --seed 1 --csv ens.csv --plot ens.html
    python -m noisecheck ode      model.txt --end 100 --dt 1 --csv ode.csv --plot ode.html
    python -m noisecheck antimony model.txt
"""

from __future__ import annotations

import argparse
import sys

from .ensemble import ensemble
from .export_antimony import to_antimony
from .gillespie import simulate
from .output import ensemble_csv, trajectory_csv, write_text
from .parser import parse_file


def _load(path):
    res = parse_file(path)
    for w in res.warnings:
        print(f"Warning: {w}", file=sys.stderr)
    if not res.ok:
        for e in res.errors:
            print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    return res.model


def main(argv=None):
    p = argparse.ArgumentParser(prog="noisecheck")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check", help="read a model and report errors or a summary")
    c.add_argument("model")

    r = sub.add_parser("run", help="one stochastic run")
    r.add_argument("model"); r.add_argument("--end", type=float, required=True)
    r.add_argument("--seed", type=int); r.add_argument("--csv"); r.add_argument("--plot")

    e = sub.add_parser("ensemble", help="many runs: mean and SD on a grid")
    e.add_argument("model"); e.add_argument("--end", type=float, required=True)
    e.add_argument("--runs", type=int, default=100); e.add_argument("--dt", type=float, default=1.0)
    e.add_argument("--seed", type=int); e.add_argument("--csv"); e.add_argument("--plot")
    e.add_argument("--overlay", type=int, default=0)

    o = sub.add_parser("ode", help="deterministic (ODE) solution")
    o.add_argument("model"); o.add_argument("--end", type=float, required=True)
    o.add_argument("--dt", type=float, help="write the CSV on this time grid (default: fine plotting points)")
    o.add_argument("--csv"); o.add_argument("--plot")

    a = sub.add_parser("antimony", help="print the model as Antimony")
    a.add_argument("model")

    args = p.parse_args(argv)
    model = _load(args.model)

    if args.cmd == "check":
        print(model.summary())
    elif args.cmd == "run":
        traj = simulate(model, args.end, seed=args.seed)
        print(f"{traj.n_firings} reactions fired; seed = {traj.seed}")
        if args.csv:
            write_text(args.csv, trajectory_csv(traj)); print(f"Wrote {args.csv}")
        if args.plot:
            from .plotting import plot_trajectory
            plot_trajectory(traj).write_html(args.plot); print(f"Wrote {args.plot}")
    elif args.cmd == "ensemble":
        res = ensemble(model, args.end, args.runs, args.dt, seed=args.seed)
        print(f"{res.n_runs} runs on {len(res.grid)} grid points; seed = {res.seed}")
        if args.csv:
            write_text(args.csv, ensemble_csv(res)); print(f"Wrote {args.csv}")
        if args.plot:
            from .plotting import plot_ensemble
            plot_ensemble(res, overlay=args.overlay).write_html(args.plot); print(f"Wrote {args.plot}")
    elif args.cmd == "ode":
        from .ode import solve_ode
        from .output import ode_csv
        res = solve_ode(model, args.end)
        print("Final amounts: " + ", ".join(f"{s} = {v:.6g}" for s, v in zip(res.species, res.values[-1])))
        if res.events_fired:
            print("Events: " + ", ".join(f"{n} at t = {t:.6g}" for n, t in res.events_fired))
        if args.csv:
            from .ensemble import make_grid
            grid = make_grid(args.end, args.dt) if args.dt else None
            write_text(args.csv, ode_csv(res, grid)); print(f"Wrote {args.csv}")
        if args.plot:
            from .plotting import plot_ode
            plot_ode(res).write_html(args.plot); print(f"Wrote {args.plot}")
    elif args.cmd == "antimony":
        print(to_antimony(model), end="")


if __name__ == "__main__":
    main()
