"""Run every validation test, save the figures and a results summary.

    python validation/run_all.py

V2 needs Tellurium (pip install tellurium) and O1's second part needs
libRoadRunner (pip install libroadrunner antimony).  Their results are also
stored inside the package (noisecheck/data/v2_stored.json, o1_stored.json) so
the web page can show them on a server where those are not installed.
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from noisecheck import load                                              # noqa: E402
from noisecheck import validation as V                                   # noqa: E402
from noisecheck import validation_figures as F                           # noqa: E402

OUT = ROOT / "validation" / "results"
OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "noisecheck" / "data"
DATA.mkdir(exist_ok=True)


def save(fig, name):
    fig.savefig(OUT / name, dpi=150)


def main():
    summary = {}

    t = time.time(); r = V.run_v1()
    save(F.fig_v1(r), "v1_poisson.png")
    summary["V1"] = {"passed": r.passed, "criteria": r.criteria,
                     "seeds": [{"seed": s.seed, "mean": s.mean, "variance": s.variance,
                                "var_over_mean": s.fano, "chi2_p": s.chi2_p, "passed": s.passed} for s in r.seeds]}
    print(f"V1 {'PASS' if r.passed else 'FAIL'} ({time.time() - t:.1f} s)")

    if V.tellurium_available():
        t = time.time(); r = V.run_v2()
        save(F.fig_comparison(r["Tellurium"], "V2: NoiseCheck vs Tellurium (500 runs each)"), "v2_tellurium.png")
        save(F.fig_comparison(r["Tellurium, wrong rate law"],
                              "V2 negative control: Tellurium with 2A rate law written as k3*A*A (must FAIL)"),
             "v2_negative_control.png")
        stored = {"passed": r["passed"], "Tellurium": r["Tellurium"].to_json(),
                  "Tellurium, wrong rate law": r["Tellurium, wrong rate law"].to_json()}
        (DATA / "v2_stored.json").write_text(json.dumps(stored))
        summary["V2"] = {"passed": r["passed"], "agreement": r["Tellurium"].agreement.report(),
                         "negative_control": r["Tellurium, wrong rate law"].agreement.report(),
                         "negative_control_failed_as_it_should": not r["Tellurium, wrong rate law"].passed}
        print(f"V2 {'PASS' if r['passed'] else 'FAIL'} ({time.time() - t:.1f} s)")
    else:
        print("V2 skipped: Tellurium is not installed")

    r = V.run_v3()
    save(F.fig_v3(load(V.BIRTH_DEATH_TEXT)), "v3_seeds.png")
    summary["V3"] = {"passed": r.passed, "checks": r.checks}
    print(f"V3 {'PASS' if r.passed else 'FAIL'}")

    t = time.time(); r = V.run_v4()
    save(F.fig_comparison(r, "V4: 100 null events (k1 = k1, every time unit) vs no events, 1000 runs each"),
         "v4_null_events.png")
    summary["V4"] = {"passed": r.passed, "agreement": r.agreement.report()}
    print(f"V4 {'PASS' if r.passed else 'FAIL'} ({time.time() - t:.1f} s)")

    t = time.time(); r = V.run_v5()
    save(F.fig_v5(r), "v5_event.png")
    summary["V5"] = {"passed": r.passed, "all_runs_zero_at_t20": r.all_zero_at_event,
                     "fraction_within_3_se": r.frac_within_3se}
    print(f"V5 {'PASS' if r.passed else 'FAIL'} ({time.time() - t:.1f} s)")

    t = time.time(); r = V.run_o1_exact()
    save(F.fig_o1(r), "o1_exact.png")
    summary["O1_exact"] = {"passed": r.passed, "tolerance": r.tolerance,
                           "cases": {c.name: c.max_rel_error for c in r.cases}}
    print(f"O1 (exact solutions) {'PASS' if r.passed else 'FAIL'} ({time.time() - t:.1f} s)")

    if V.roadrunner_available():
        t = time.time(); r = V.run_o1_roadrunner()
        save(F.fig_o1(r), "o1_roadrunner.png")
        (DATA / "o1_stored.json").write_text(json.dumps(V.o1_to_json(r)))
        summary["O1_roadrunner"] = {"passed": r.passed, "tolerance": r.tolerance,
                                    "cases": {c.name: c.max_rel_error for c in r.cases}}
        print(f"O1 (libRoadRunner) {'PASS' if r.passed else 'FAIL'} ({time.time() - t:.1f} s)")
    else:
        print("O1 libRoadRunner part skipped: libRoadRunner is not installed")

    t = time.time(); r = V.run_o2()
    save(F.fig_o2(r), "o2_ode_vs_mean.png")
    summary["O2"] = {"passed": r.passed,
                     "linear_fraction_within_3se": r.linear.frac_within_3se, "linear_passed": r.linear.passed,
                     "nonlinear_fraction_within_3se": r.nonlinear.frac_within_3se,
                     "nonlinear_passed": r.nonlinear.passed}
    print(f"O2 {'PASS' if r.passed else 'FAIL'} ({time.time() - t:.1f} s)")

    (OUT / "results.json").write_text(json.dumps(summary, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(f"Figures and results written to {OUT}")


if __name__ == "__main__":
    main()
