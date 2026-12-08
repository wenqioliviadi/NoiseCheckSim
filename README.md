# NoiseCheck

Stochastic (Gillespie) and deterministic (ODE) simulation of biochemical reaction models, in the
browser, with validation tests built in.
Developed by Wenqi Di, University of Washington. Started as a BIOE 437/537 project.

**Version 0.2** adds the ODE model: an "ODE (deterministic)" tab, the ODE drawn as dashed lines on
the ensemble plot, ODE CSV and Antimony export, and validation tests O1–O2.

## Install

```
pip install -e .            # or: pip install -e ".[dev]" for the tests
```

## Use the web page

```
streamlit run streamlit_app.py
```

It opens in your browser. Pick an example or type a model on the left; run one simulation, many
simulations, export the model, or run the validation tests from the tabs on the right.

## Deploy for free (Streamlit Community Cloud)

1. Push this repository to GitHub.
2. Go to https://share.streamlit.io, sign in with GitHub, choose **Create app**.
3. Pick this repository, branch `main`, main file `streamlit_app.py`, and press **Deploy**.

## Use from the command line

```
python -m noisecheck check    examples/assignment_example.txt
python -m noisecheck run      examples/assignment_example.txt --end 100 --seed 1 --csv run.csv --plot run.html
python -m noisecheck ensemble examples/birth_death.txt --end 100 --runs 500 --dt 1 --seed 1 --csv ens.csv --plot ens.html --overlay 10
python -m noisecheck ode      examples/assignment_example.txt --end 100 --dt 1 --csv ode.csv --plot ode.html
python -m noisecheck antimony examples/assignment_example.txt
```

## Model language

```
# comment
J1: A + B -> C; k1        # optional name, reactants -> products; rate constant
2 A -> D; k3              # whole-number stoichiometry
-> A; k4                  # made from nothing
D -> ; k5                 # degraded to nothing
$X -> A; k6               # $ = boundary species, count never changes
at time > 20: A = 0       # event at a fixed time (fires once)
at A > 150: k1 = 0        # event when A first exceeds 150 (fires once)
A = 100                   # initial molecule count (whole number)
k1 = 0.001                # rate constant
```

At most two reactant molecules per reaction. Propensities are mass action:
`k`, `k·A`, `k·A·B`, `k·A·(A−1)/2`.

## The ODE model

The same reactions become `dx/dt = S·v(x)`, with deterministic rate laws
`k`, `k·A`, `k·A·B` and `k·A²/2` (the large-count limit of the dimer propensity `k·A·(A−1)/2`).
The equations are integrated with SciPy's LSODA (relative tolerance 1e-8). Events follow the
stochastic rules: fixed-time events fire at exactly T, state events fire when the amount crosses the
threshold (located by the integrator), each event fires once. At a time point that is exactly an event
time the value after the event is reported, as in the stochastic grid.

For models whose reactions are all zero- or first-order the ODE solution is exactly the mean of the
stochastic model. With `A + B` or `2 A` reactions at low counts the two can differ; test O2 shows an
example.

## Code map

| File | What it does |
|---|---|
| `noisecheck/parser.py` | Reads model text, reports errors with line numbers |
| `noisecheck/model.py` | The model: species, reactions, stoichiometry matrix, propensities |
| `noisecheck/gillespie.py` | Gillespie direct method, one run |
| `noisecheck/ensemble.py` | Many runs, regular time grid, mean and SD |
| `noisecheck/ode.py` | ODE model: rate laws, equations, integration with events |
| `noisecheck/output.py` | CSV files |
| `noisecheck/export_antimony.py` | Antimony export with rate laws written out |
| `noisecheck/plotting.py` | Step plots and mean ± SD plots (Plotly) |
| `noisecheck/export_sbml.py` | SBML Level 3 export with libsbml, and validation |
| `noisecheck/compare.py` | The rule for deciding whether two ensembles agree |
| `noisecheck/validation.py` | Validation tests V1–V5 (stochastic) and O1–O2 (ODE) |
| `noisecheck/validation_figures.py` | Figures for the validation tests |
| `noisecheck/examples.py` | Example models for the web page |
| `streamlit_app.py` | The web page |

## Tests and validation

```
python -m pytest                    # unit tests
python validation/run_all.py        # V1-V5, O1-O2 and figures -> validation/results/
                                    # (V2 needs Tellurium; O1's second part needs libRoadRunner:
                                    #  pip install -e ".[validation]")
```

| Test | What is compared | Pass rule |
|---|---|---|
| V1 | Birth–death steady state vs Poisson(100) | var/mean in 0.865–1.135, \|mean − 100\| < 1, χ² p > 0.01, in ≥ 4 of 5 seeds |
| V2 | Six-reaction model vs Tellurium's Gillespie solver | \|z\| < 2 at ≥ 90% of points, never > 4; wrong rate law must fail |
| V3 | Seeds | same seed identical, different seeds differ |
| V4 | 100 null events vs none | same rule as V2 |
| V5 | Knockout at t = 20 vs ODE | all runs 0 at t = 20; mean within 3 SE at ≥ 95% of points |
| O1 | ODE solver vs exact solutions and vs libRoadRunner | max relative error < 1e-6 (exact), < 1e-5 (libRoadRunner) |
| O2 | Stochastic mean vs ODE | linear model: within 3 SE at ≥ 95% of points; nonlinear model: > 3 SE at ≥ 50% of points |

## License

MIT License. See `LICENSE`.
