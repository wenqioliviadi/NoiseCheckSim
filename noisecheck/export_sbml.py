"""Export a model as an SBML Level 3 file, built with libsbml directly from our
internal model (not by going through Antimony or Tellurium).

* Species are molecule counts: hasOnlySubstanceUnits="true" and initialAmount.
* Boundary species ($X) get boundaryCondition="true".
* Rate laws are the mass-action propensities written out in full.
* Each event gets a parameter E<n>_fired, initially 0.  The trigger is
  (condition) && (E<n>_fired == 0) and the event also sets E<n>_fired = 1,
  so it fires at most once, as in our simulator.
"""

from __future__ import annotations

from typing import List, Tuple

from .model import Model


def _need_libsbml():
    try:
        import libsbml
    except ImportError as e:  # pragma: no cover
        raise ImportError("SBML export needs the python-libsbml package: pip install python-libsbml") from e
    return libsbml


def _check(code, what):
    libsbml = _need_libsbml()
    if code is not None and code != libsbml.LIBSBML_OPERATION_SUCCESS:
        raise RuntimeError(f"libsbml could not set {what}: {libsbml.OperationReturnValue_toString(code)}")


def _math(formula: str):
    libsbml = _need_libsbml()
    ast = libsbml.parseL3Formula(formula)
    if ast is None:
        raise RuntimeError(f"libsbml could not read the formula '{formula}': {libsbml.getLastParseL3Error()}")
    return ast


def _fmt(v) -> str:
    if isinstance(v, str):
        return v
    return str(int(v)) if float(v).is_integer() else repr(float(v))


def to_sbml(model: Model, model_id: str = "noisecheck_model") -> str:
    libsbml = _need_libsbml()
    doc = libsbml.SBMLDocument(3, 2)
    m = doc.createModel()
    _check(m.setId(model_id), "model id")
    _check(m.setSubstanceUnits("item"), "substance units")
    _check(m.setExtentUnits("item"), "extent units")
    _check(m.setTimeUnits("second"), "time units")

    c = m.createCompartment()
    _check(c.setId("cell"), "compartment id")
    _check(c.setSize(1.0), "compartment size")
    _check(c.setConstant(True), "compartment constant")
    _check(c.setSpatialDimensions(3), "compartment dimensions")

    event_targets = {name for e in model.events for name, _ in e.assignments}

    for s, boundary in zip(model.species, model.boundary):
        sp = m.createSpecies()
        _check(sp.setId(s), f"species {s}")
        _check(sp.setCompartment("cell"), f"compartment of {s}")
        _check(sp.setInitialAmount(float(model.initial[s])), f"initial amount of {s}")
        _check(sp.setHasOnlySubstanceUnits(True), f"hasOnlySubstanceUnits of {s}")
        _check(sp.setBoundaryCondition(bool(boundary)), f"boundaryCondition of {s}")
        _check(sp.setConstant(False), f"constant of {s}")

    for k, v in model.rates.items():
        p = m.createParameter()
        _check(p.setId(k), f"parameter {k}")
        _check(p.setValue(float(v)), f"value of {k}")
        _check(p.setConstant(k not in event_targets), f"constant of {k}")

    for j, r in enumerate(model.reactions):
        rx = m.createReaction()
        _check(rx.setId(r.name), f"reaction {r.name}")
        _check(rx.setReversible(False), f"reversible of {r.name}")
        for s, n in r.reactants.items():
            ref = rx.createReactant()
            _check(ref.setSpecies(s), f"reactant {s}")
            _check(ref.setStoichiometry(float(n)), f"stoichiometry of {s}")
            _check(ref.setConstant(True), f"constant of reactant {s}")
        for s, n in r.products.items():
            ref = rx.createProduct()
            _check(ref.setSpecies(s), f"product {s}")
            _check(ref.setStoichiometry(float(n)), f"stoichiometry of {s}")
            _check(ref.setConstant(True), f"constant of product {s}")
        kl = rx.createKineticLaw()
        _check(kl.setMath(_math(model.propensity_formula(j, times="*"))), f"rate law of {r.name}")

    for e in model.events:
        flag = f"{e.name}_fired"
        p = m.createParameter()
        _check(p.setId(flag), f"parameter {flag}")
        _check(p.setValue(0.0), f"value of {flag}")
        _check(p.setConstant(False), f"constant of {flag}")

        ev = m.createEvent()
        _check(ev.setId(e.name), f"event {e.name}")
        _check(ev.setUseValuesFromTriggerTime(True), f"useValuesFromTriggerTime of {e.name}")
        trig = ev.createTrigger()
        _check(trig.setInitialValue(False), f"trigger initialValue of {e.name}")
        _check(trig.setPersistent(True), f"trigger persistent of {e.name}")
        cond = f"({e.trigger} > {_fmt(e.threshold)}) && ({flag} == 0)"
        _check(trig.setMath(_math(cond)), f"trigger of {e.name}")
        for name, rhs in list(e.assignments) + [(flag, 1.0)]:
            ea = ev.createEventAssignment()
            _check(ea.setVariable(name), f"event assignment to {name}")
            _check(ea.setMath(_math(_fmt(rhs))), f"event assignment to {name}")

    return libsbml.writeSBMLToString(doc)


def validate_sbml(text: str) -> Tuple[bool, List[str]]:
    """Run the libsbml validator.  Returns (no errors?, list of messages).

    Unit warnings are reported but do not count as failures: the SBML
    specification makes units optional.
    """
    libsbml = _need_libsbml()
    doc = libsbml.readSBMLFromString(text)
    doc.checkConsistency()
    messages, ok = [], True
    for i in range(doc.getNumErrors()):
        err = doc.getError(i)
        severe = err.getSeverity() >= libsbml.LIBSBML_SEV_ERROR
        ok = ok and not severe
        messages.append(f"{err.getSeverityAsString()}: {err.getShortMessage()} (line {err.getLine()})")
    return ok, messages
