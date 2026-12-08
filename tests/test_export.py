"""Antimony export: rate laws written out, and (if Tellurium is installed) the
exported text loads in Tellurium with exactly our propensities."""

from pathlib import Path

import numpy as np
import pytest

from noisecheck import load, to_antimony

EXAMPLE = load((Path(__file__).parent.parent / "examples" / "assignment_example.txt").read_text())


def test_rate_laws_written_out():
    text = to_antimony(EXAMPLE)
    assert "J1: A + B -> C; k1*A*B;" in text
    assert "J3: 2 A -> D; k3*A*(A-1)/2;" in text
    assert "J4:  -> A; k4;" in text
    assert "J6: $X -> A; k6*X;" in text


def test_loads_in_tellurium_with_same_propensities():
    te = pytest.importorskip("tellurium")
    r = te.loada(to_antimony(EXAMPLE))
    assert r.getBoundarySpeciesIds() == ["X"]
    assert np.allclose(r.getReactionRates(), EXAMPLE.propensities(EXAMPLE.initial_vector()))


EVENT_MODEL_TEXT = ((Path(__file__).parent.parent / "examples" / "assignment_example.txt").read_text()
                    + "\nat time > 20: A = 0\nat C > 30: k1 = 0, B = 5\n")


def test_sbml_is_valid_and_declares_counts():
    from noisecheck.export_sbml import to_sbml, validate_sbml
    pytest.importorskip("libsbml")
    text = to_sbml(load(EVENT_MODEL_TEXT))
    ok, messages = validate_sbml(text)
    assert ok, messages
    assert 'hasOnlySubstanceUnits="true"' in text and 'initialAmount="100"' in text
    assert 'boundaryCondition="true"' in text and "E1_fired" in text


def test_sbml_loads_in_tellurium_with_same_propensities_and_events():
    from noisecheck.export_sbml import to_sbml
    te = pytest.importorskip("tellurium")
    m = load(EVENT_MODEL_TEXT)
    r = te.loadSBMLModel(to_sbml(m))
    assert np.allclose(r.getReactionRates(), m.propensities(m.initial_vector()))
    assert r.getNumEvents() == 2
    r.integrator = "gillespie"
    r.integrator.seed = 1
    out = r.gillespie(0, 40)
    assert out.shape[0] > 10


def test_antimony_with_events_loads_in_tellurium():
    te = pytest.importorskip("tellurium")
    r = te.loada(to_antimony(load(EVENT_MODEL_TEXT)))
    assert r.getNumEvents() == 2
