"""Export a model as Antimony text with the mass-action rate laws written out.

Plain Antimony reads 'J1: A -> B; k1' as a reaction with the CONSTANT rate k1,
not k1*A.  So the export writes every rate law in full:

    ->  A        k
    A   ->       k*A
    A + B ->     k*A*B
    2 A ->       k*A*(A-1)/2     (not k*A^2, which would be a different propensity)

Species are declared 'substanceOnly' so Tellurium treats them as molecule
counts rather than concentrations.
"""

from __future__ import annotations

from .model import Model


def _fmt(v) -> str:
    if isinstance(v, str):
        return v
    return str(int(v)) if float(v).is_integer() else repr(float(v))


def _side(model: Model, side) -> str:
    parts = []
    for s, n in side.items():
        name = ("$" if model.is_boundary(s) else "") + s
        parts.append(f"{n} {name}" if n > 1 else name)
    return " + ".join(parts)


def rate_law(model: Model, j: int, deterministic: bool = False) -> str:
    if deterministic:
        from .ode import rate_law_ode
        return rate_law_ode(model, j, times="*")
    return model.propensity_formula(j, times="*")


def to_antimony(model: Model, name: str = "noisecheck_model", deterministic: bool = False) -> str:
    """Antimony text.  deterministic=False (default) writes the stochastic
    propensities (2 A -> ... as k*A*(A-1)/2), for Gillespie runs in Tellurium;
    deterministic=True writes the ODE rate laws NoiseCheck integrates
    (2 A -> ... as k*A^2/2), for ODE runs."""
    kind = "deterministic (ODE)" if deterministic else "stochastic (mass-action propensity)"
    out = [f"// Exported by NoiseCheck: {kind} rate laws written out in full",
           f"model {name}", ""]
    floating = [s for s, b in zip(model.species, model.boundary) if not b]
    boundary = [s for s, b in zip(model.species, model.boundary) if b]
    if floating:
        out.append("  substanceOnly species " + ", ".join(floating) + ";")
    if boundary:
        out.append("  substanceOnly species " + ", ".join("$" + s for s in boundary) + ";")
    out.append("")
    out.append("  // Reactions")
    for j, r in enumerate(model.reactions):
        out.append(f"  {r.name}: {_side(model, r.reactants)} -> {_side(model, r.products)}; {rate_law(model, j, deterministic)};")
    out.append("")
    out.append("  // Initial amounts (molecule counts)")
    for s in model.species:
        out.append(f"  {s} = {model.initial[s]};")
    out.append("")
    out.append("  // Rate constants")
    for k, v in model.rates.items():
        out.append(f"  {k} = {v!r};")
    if model.events:
        out.append("")
        out.append("  // Events: each fires at most once, guarded by a flag")
        for e in model.events:
            flag = f"{e.name}_fired"
            rhs = ", ".join(f"{n} = {_fmt(v)}" for n, v in e.assignments)
            out.append(f"  {flag} = 0;")
            out.append(f"  {e.name}: at ({e.trigger} > {_fmt(e.threshold)} && {flag} == 0), t0=false: "
                       f"{rhs}, {flag} = 1;")
    out.append("end")
    return "\n".join(out) + "\n"
