"""NoiseCheck web page.

Run locally with:   streamlit run streamlit_app.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from noisecheck import (ensemble, ensemble_csv, make_grid, ode_csv, ode_equations, parse, simulate,
                        solve_ode, to_antimony, trajectory_csv)
from noisecheck.examples import EXAMPLES
from noisecheck.ode import rate_law_ode
from noisecheck.plotting import plot_ensemble, plot_ode, plot_trajectory
from noisecheck import validation as V
from noisecheck import validation_figures as F

st.set_page_config(page_title="NoiseCheck", layout="wide")

MAX_RUNS = 10_000

# ------------------------------------------------------------------ state
ss = st.session_state
if "model_text" not in ss:
    ss.model_text = EXAMPLES["Assignment example (6 reactions)"]
if "results" not in ss:
    ss.results = {}          # cache: (kind, model text, settings) -> result


def load_example():
    choice = ss.example_choice
    if choice in EXAMPLES:
        ss.model_text = EXAMPLES[choice]


def load_upload():
    f = ss.get("upload")
    if f is not None:
        ss.model_text = f.getvalue().decode("utf-8", errors="replace")


def parse_seed(text, where):
    text = (text or "").strip()
    if text == "":
        return None
    try:
        v = int(text)
        if v < 0:
            raise ValueError
        return v
    except ValueError:
        st.error(f"{where}: the seed must be a whole number of 0 or more, or left blank.")
        st.stop()


# ------------------------------------------------------------------ header
st.title("NoiseCheck")
st.caption("Stochastic simulation of biochemical reactions (Gillespie's method), side by side with the "
           "deterministic ODE model. "
           "Write or choose a model on the left, then pick a tab on the right.")

left, right = st.columns([2, 3], gap="large")

# ------------------------------------------------------------------ left: the model
with left:
    st.subheader("1. Model")
    c1, c2 = st.columns([3, 2])
    c1.selectbox("Start from an example", ["(choose an example)"] + list(EXAMPLES),
                 key="example_choice", on_change=load_example)
    c2.file_uploader("…or upload a model file", type=["txt", "ant", "md"], key="upload",
                     on_change=load_upload, label_visibility="visible")
    st.text_area("Model text (edit freely)", key="model_text", height=380,
                 help="One statement per line. See the Help tab for the full language.")

    parsed = parse(ss.model_text)
    model = parsed.model
    lines = ss.model_text.splitlines()

    if not parsed.ok:
        st.error(f"The model has {len(parsed.errors)} problem(s). Fix them and the tabs on the right will work.")
        for e in parsed.errors:
            snippet = lines[e.line - 1].strip() if 0 < e.line <= len(lines) else ""
            st.markdown(f"**Line {e.line}:** {e.message}" if e.line else f"**{e.message}**")
            if snippet:
                st.code(snippet, language=None)
    else:
        st.success(f"Model loaded: {model.n_species} species, {model.n_reactions} reactions"
                   + (f", {len(model.events)} event" + ("s" if len(model.events) > 1 else "")
                      if model.events else "") + ".")
    for w in parsed.warnings:
        st.warning(f"Line {w.line}: {w.message}")

    if parsed.ok:
        with st.expander("What NoiseCheck understood", expanded=False):
            st.markdown("**Reactions and their propensities** (how likely each is to fire)")
            st.dataframe(pd.DataFrame({
                "Reaction": [r.name for r in model.reactions],
                "Reactants": [" + ".join((f"{n} " if n > 1 else "") + s for s, n in r.reactants.items()) or "—"
                              for r in model.reactions],
                "Products": [" + ".join((f"{n} " if n > 1 else "") + s for s, n in r.products.items()) or "—"
                             for r in model.reactions],
                "Propensity (stochastic)": [model.propensity_formula(j) for j in range(model.n_reactions)],
                "Rate law (ODE)": [rate_law_ode(model, j) for j in range(model.n_reactions)],
            }), hide_index=True, width="stretch")
            st.markdown("**ODE model** (amounts treated as continuous)")
            st.code("\n".join(ode_equations(model)), language=None)
            st.markdown("**Stoichiometry**: how much one firing of each reaction changes each species")
            st.dataframe(pd.DataFrame(model.stoichiometry(), columns=[r.name for r in model.reactions],
                                      index=[("$" if b else "") + s for s, b in zip(model.species, model.boundary)]),
                         width="stretch")
            st.markdown("**Starting amounts**: " + ", ".join(f"{s} = {model.initial[s]}" for s in model.species))
            st.markdown("**Rate constants**: " + ", ".join(f"{k} = {v:g}" for k, v in model.rates.items()))
            if model.events:
                st.markdown("**Events** (each happens once)")
                for e in model.events:
                    st.markdown(f"- {e.name}: `{e.describe()}`")

# ------------------------------------------------------------------ right: tabs
with right:
    st.subheader("2. Simulate")
    tab_single, tab_ens, tab_ode, tab_export, tab_valid, tab_help = st.tabs(
        ["One run", "Many runs (mean ± SD)", "ODE (deterministic)", "Export", "Validation", "Help"])

    floating = [s for s, b in zip(model.species, model.boundary) if not b] if parsed.ok else []

    # ---------------------------------------------------------- one run
    with tab_single:
        if not parsed.ok:
            st.info("Fix the model on the left first.")
        else:
            c1, c2 = st.columns(2)
            t_end = c1.number_input("End time", min_value=0.001, value=100.0, step=10.0, key="s_tend")
            seed_txt = c2.text_input("Seed (blank = random)", value="", key="s_seed",
                                     help="The same seed always gives exactly the same run.")
            species = st.multiselect("Species to plot", model.species, default=floating or model.species,
                                     key="s_species")
            if st.button("Run once", type="primary", key="s_run"):
                seed = parse_seed(seed_txt, "One run")
                try:
                    with st.spinner("Simulating…"):
                        tr = simulate(model, t_end, seed=seed)
                    ss.results["single"] = (ss.model_text, tr)
                except (RuntimeError, ValueError) as e:
                    st.error(str(e))
            if "single" in ss.results:
                text, tr = ss.results["single"]
                if text != ss.model_text:
                    st.warning("The model has changed since this run. Press **Run once** to update.")
                st.plotly_chart(plot_trajectory(tr, [s for s in species if s in tr.species] or tr.species),
                                width="stretch")
                msg = f"{tr.n_firings:,} reactions fired. **Seed used: {tr.seed}** (enter it above to repeat this run)."
                if tr.stop_reason == "no_reactions_possible":
                    msg += f" The run stopped early at t = {tr.times[-1]:.4g} because no reaction could fire any more."
                if tr.events_fired:
                    msg += " Events: " + ", ".join(f"{n} at t = {t:.4g}" for n, t in tr.events_fired) + "."
                st.markdown(msg)
                st.download_button("Download this run as CSV", trajectory_csv(tr),
                                   file_name="noisecheck_run.csv", mime="text/csv")

    # ---------------------------------------------------------- many runs
    with tab_ens:
        if not parsed.ok:
            st.info("Fix the model on the left first.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            n_runs = c1.number_input("Number of runs", min_value=2, max_value=MAX_RUNS, value=200, step=100,
                                     key="e_n")
            e_tend = c2.number_input("End time", min_value=0.001, value=100.0, step=10.0, key="e_tend")
            dt = c3.number_input("Grid spacing", min_value=1e-6, value=1.0, step=0.5, format="%g", key="e_dt",
                                 help="Runs are compared at times 0, spacing, 2×spacing, … up to the end time.")
            e_seed_txt = c4.text_input("Seed (blank = random)", value="", key="e_seed")
            species_e = st.multiselect("Species to plot", model.species, default=floating or model.species,
                                       key="e_species")
            o1, o2 = st.columns([3, 2])
            overlay = o1.radio("Show individual runs on top", ["None", "Some (10)", "All kept (up to 50)"],
                               horizontal=True, key="e_overlay")
            show_ode = o2.checkbox("Show ODE solution (dashed)", value=True, key="e_ode",
                                   help="The deterministic model on top of the stochastic mean. They match for "
                                        "models with only zero- and first-order reactions; with A + B or 2 A "
                                        "reactions at low counts they can differ.")
            n_points = int(e_tend / dt) + 1 if dt > 0 else 0
            if n_points > 100_000:
                st.error(f"That grid has {n_points:,} points. Use a larger grid spacing.")
            elif st.button("Run ensemble", type="primary", key="e_run"):
                seed = parse_seed(e_seed_txt, "Many runs")
                bar = st.progress(0.0, text="Starting…")
                try:
                    res = ensemble(model, e_tend, int(n_runs), dt, seed=seed, keep_runs=50,
                                   progress=lambda i, n: bar.progress(i / n, text=f"Run {i:,} of {n:,}")
                                   if i % max(1, n // 100) == 0 or i == n else None)
                    ss.results["ensemble"] = (ss.model_text, res)
                except (RuntimeError, ValueError) as e:
                    st.error(str(e))
                bar.empty()
            if "ensemble" in ss.results:
                text, res = ss.results["ensemble"]
                if text != ss.model_text:
                    st.warning("The model has changed since these runs. Press **Run ensemble** to update.")
                k = {"None": 0, "Some (10)": 10}.get(overlay, 50)
                ode_res = None
                if show_ode:
                    try:
                        ode_res = solve_ode(parse(text).model, float(res.grid[-1]))
                    except (RuntimeError, ValueError) as e:
                        st.warning(f"ODE solution not shown: {e}")
                st.plotly_chart(plot_ensemble(res, [s for s in species_e if s in res.species] or res.species,
                                              overlay=k, ode=ode_res), width="stretch")
                st.markdown(f"{res.n_runs:,} runs on {len(res.grid):,} grid points. "
                            f"**Seed used: {res.seed}**. The line is the mean; the shaded band is ± 1 standard deviation.")
                st.download_button("Download means and SDs as CSV", ensemble_csv(res),
                                   file_name="noisecheck_ensemble.csv", mime="text/csv")

    # ---------------------------------------------------------- ODE
    with tab_ode:
        if not parsed.ok:
            st.info("Fix the model on the left first.")
        else:
            st.caption("The deterministic version of the same model: amounts change smoothly according to "
                       "the rate laws shown under 'What NoiseCheck understood'. No randomness, so every run "
                       "is the same. Events work the same way as in the stochastic simulator.")
            c1, c2 = st.columns(2)
            o_tend = c1.number_input("End time", min_value=0.001, value=100.0, step=10.0, key="o_tend")
            o_dt = c2.number_input("CSV time spacing", min_value=1e-6, value=1.0, step=0.5, format="%g",
                                   key="o_dt", help="Spacing of the rows in the downloaded CSV.")
            species_o = st.multiselect("Species to plot", model.species, default=floating or model.species,
                                       key="o_species")
            if st.button("Solve ODE", type="primary", key="o_run"):
                try:
                    with st.spinner("Integrating…"):
                        ss.results["ode"] = (ss.model_text, solve_ode(model, o_tend))
                except (RuntimeError, ValueError) as e:
                    st.error(str(e))
            if "ode" in ss.results:
                text, ores = ss.results["ode"]
                if text != ss.model_text:
                    st.warning("The model has changed since this solution. Press **Solve ODE** to update.")
                st.plotly_chart(plot_ode(ores, [s for s in species_o if s in ores.species] or ores.species),
                                width="stretch")
                st.markdown("**Final amounts**: " + ", ".join(f"{s} = {v:.4g}"
                                                              for s, v in zip(ores.species, ores.values[-1])))
                if ores.events_fired:
                    st.markdown("Events: " + ", ".join(f"{n} at t = {t:.4g}" for n, t in ores.events_fired) + ".")
                n_rows = int(ores.t_end / o_dt) + 1
                if n_rows > 1_000_000:
                    st.error("That CSV spacing gives too many rows. Use a larger spacing.")
                else:
                    st.download_button("Download ODE solution as CSV",
                                       ode_csv(ores, make_grid(ores.t_end, o_dt)),
                                       file_name="noisecheck_ode.csv", mime="text/csv")

    # ---------------------------------------------------------- export
    with tab_export:
        if not parsed.ok:
            st.info("Fix the model on the left first.")
        else:
            st.markdown("**Antimony** (opens in Tellurium with `te.loada`). Rate laws are written out in full.")
            ant = to_antimony(model)
            ant_ode = to_antimony(model, deterministic=True)
            a1, a2 = st.columns(2)
            a1.download_button("Download Antimony for stochastic runs (.ant)", ant,
                               file_name="noisecheck_model.ant",
                               help="Rate laws are the stochastic propensities, e.g. k·A·(A−1)/2 for 2 A → …")
            a2.download_button("Download Antimony for ODE runs (.ant)", ant_ode,
                               file_name="noisecheck_model_ode.ant",
                               help="Rate laws are the ODE rate laws, e.g. k·A²/2 for 2 A → …")
            with st.expander("Show Antimony text"):
                st.code(ant, language=None)
            if ant_ode != ant:
                st.caption("The two files differ only in the rate laws of 2 A → … reactions.")
            st.markdown("**SBML Level 3** (the standard exchange format, opens in most modelling tools).")
            try:
                from noisecheck.export_sbml import to_sbml, validate_sbml
                sbml = to_sbml(model)
                ok, messages = validate_sbml(sbml)
                st.download_button("Download SBML (.xml)", sbml, file_name="noisecheck_model.xml",
                                   mime="application/xml")
                if ok:
                    st.success("The SBML file passes the libsbml validator.")
                else:
                    st.error("The libsbml validator reported problems:")
                for msg in messages:
                    st.caption(msg)
            except ImportError as e:
                st.warning(str(e))

    # ---------------------------------------------------------- validation
    with tab_valid:
        st.markdown("These tests compare NoiseCheck with results it did not produce itself: exact "
                    "mathematics, an independent simulator (Tellurium), or itself under a change that "
                    "should make no difference. Each takes a few seconds.")

        def show(key, title, explain, runner):
            with st.container(border=True):
                st.markdown(f"**{title}**")
                st.caption(explain)
                if st.button("Run", key=f"v_{key}"):
                    with st.spinner("Running…"):
                        ss.results[f"v_{key}"] = runner()
                if f"v_{key}" in ss.results:
                    passed, figs = ss.results[f"v_{key}"]
                    (st.success if passed else st.error)("PASS" if passed else "FAIL")
                    for fig in figs:
                        st.pyplot(fig)

        def r1():
            r = V.run_v1()
            return r.passed, [F.fig_v1(r)]

        def r2():
            if V.tellurium_available():
                r = V.run_v2()
                c, bad = r["Tellurium"], r["Tellurium, wrong rate law"]
                passed = r["passed"]
            else:
                d = json.loads((Path(V.__file__).parent / "data" / "v2_stored.json").read_text())
                c = V.Comparison.from_json(d["Tellurium"])
                bad = V.Comparison.from_json(d["Tellurium, wrong rate law"])
                passed = d["passed"]
                st.info("Tellurium is not installed on this server, so this shows the stored result "
                        "of the last run on a computer with Tellurium.")
            return passed, [F.fig_comparison(c, "NoiseCheck vs Tellurium (500 runs each)"),
                            F.fig_comparison(bad, "Negative control: wrong rate law in Tellurium (must FAIL)")]

        def r3():
            r = V.run_v3()
            fig = F.fig_v3(V.load(V.BIRTH_DEATH_TEXT))
            for name, ok in r.checks.items():
                st.markdown(("✅ " if ok else "❌ ") + name)
            return r.passed, [fig]

        def r4():
            r = V.run_v4()
            return r.passed, [F.fig_comparison(r, "100 events that change nothing vs no events (1000 runs each)")]

        def r5():
            r = V.run_v5()
            return r.passed, [F.fig_v5(r)]

        def ro1():
            exact = V.run_o1_exact()
            if V.roadrunner_available():
                rr = V.run_o1_roadrunner()
            else:
                rr = V.o1_from_json(json.loads((Path(V.__file__).parent / "data" / "o1_stored.json").read_text()))
                st.info("libRoadRunner is not installed on this server, so the second figure shows the "
                        "stored result of the last run on a computer with libRoadRunner.")
            return exact.passed and rr.passed, [F.fig_o1(exact), F.fig_o1(rr)]

        def ro2():
            r = V.run_o2()
            return r.passed, [F.fig_o2(r)]

        show("1", "V1. The right amount of randomness",
             "Birth–death model, 1000 runs to t = 100, five seeds. At steady state A is Poisson with "
             "mean 100, so its variance should equal its mean. Pass: variance/mean within 0.865–1.135, "
             "mean within 1 of 100, chi-square p > 0.01, for at least 4 of 5 seeds.", r1)
        show("2", "V2. Agreement with Tellurium",
             "The assignment's six-reaction model, 500 runs in NoiseCheck and 500 in Tellurium. Pass: "
             "means and SDs agree within 2 standard errors at ≥ 90% of time points and never differ by "
             "more than 4. A deliberately wrong rate law must fail.", r2)
        show("3", "V3. Seeds",
             "The same seed gives identical output files; different seeds do not.", r3)
        show("4", "V4. Events that change nothing",
             "An event every time unit that sets k1 = k1. Each event discards the pending reaction time "
             "and draws a new one; the results must be indistinguishable from no events.", r4)
        show("5", "V5. Events work",
             "Birth–death model starting at 100; an event sets A = 0 at t = 20. Every run must be 0 at "
             "t = 20 and the mean afterwards must follow the ODE restarted from 0.", r5)
        st.markdown("**ODE tests**")
        show("o1", "O1. The ODE solver is accurate",
             "NoiseCheck's ODE solution against exact formulas (birth–death, dimerization, an event at "
             "t = 20) and against an independent solver, libRoadRunner, on three models with bimolecular "
             "and dimer reactions and both kinds of event. Pass: relative error below 10⁻⁶ (exact) and "
             "10⁻⁵ (libRoadRunner) at every time point.", ro1)
        show("o2", "O2. When the ODE equals the stochastic mean",
             "For a model with only zero- and first-order reactions the ODE is exactly the mean of the "
             "stochastic model; for nonlinear reactions at low counts it is not. Pass: in a linear gene-"
             "expression model the mean of 1000 runs is within 3 SE of the ODE at ≥ 95% of points, AND in "
             "a nonlinear A + B annihilation model it is more than 3 SE away at ≥ 50% of points. "
             "Takes about 15 seconds.", ro2)
        plt.close("all")

    # ---------------------------------------------------------- help
    with tab_help:
        st.markdown("""
**The model language** (one statement per line; `#` starts a comment)

| You write | Meaning |
|---|---|
| `J1: A + B -> C; k1` | Reaction named J1: one A and one B make one C, rate constant k1. The name is optional. |
| `2 A -> D; k3` | Two A make one D. At most two reactant molecules per reaction. |
| `-> A; k4` | A is made from nothing. |
| `D -> ; k5` | D is degraded. |
| `$X -> A; k6` | `$` marks a boundary species: its count never changes. |
| `A = 100` | Starting number of molecules (a whole number). |
| `k1 = 0.001` | Value of a rate constant. |
| `at time > 20: A = 0` | At t = 20, set A to 0. |
| `at A > 150: k1 = 0, B = 5` | The first time A exceeds 150, set k1 to 0 and B to 5. |

Every species and rate constant needs a value. Each event happens at most once.

**How fast reactions fire (mass action)**: `-> …` at rate k; `A -> …` at k·A; `A + B -> …` at k·A·B;
`2 A -> …` at k·A·(A−1)/2.

**The ODE model** (the "ODE (deterministic)" tab and the dashed lines in "Many runs")

The same reactions as differential equations, with amounts treated as continuous numbers. Rates are
the propensities above, except `2 A -> …`, which becomes k·A²/2 (the large-number limit of k·A·(A−1)/2).
For models with only `-> …` and `A -> …` reactions, the ODE is exactly the average of the stochastic runs.
With `A + B -> …` or `2 A -> …` reactions at low counts, noise can shift the average away from the ODE;
the Validation tab (test O2) shows an example. State events in the ODE fire when the amount crosses the
threshold.

**Tips**
- Leave the seed blank for a new random run each time; the seed used is shown so you can repeat it.
- More runs give a smoother mean but take longer. 200–1000 is usually plenty.
- The grid spacing only affects the averaged plot, not the simulation itself.
""")
