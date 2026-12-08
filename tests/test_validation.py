"""Quick versions of the validation tests, so a broken change is caught on every push.
The full-size runs are in validation/run_all.py."""

from noisecheck import validation as V


def test_v3_seeds():
    assert V.run_v3().passed


def test_v4_null_events_small():
    assert V.run_v4(n_runs=300, t_end=30).passed


def test_v5_event_small():
    r = V.run_v5(n_runs=300)
    assert r.all_zero_at_event and r.passed


def test_null_event_lines():
    assert V.null_event_lines(3) == "at time > 1: k1 = k1\nat time > 2: k1 = k1\nat time > 3: k1 = k1\n"
