import pytest
from vanthex_algorithm.evaluation import FusionEvaluationEngine, MetricSpec

def make_engine(**kwargs):
    return FusionEvaluationEngine([
        MetricSpec("latency", "server", 0.0, 1.0, "lower", 0.5),
        MetricSpec("accuracy", "perception", 0.0, 1.0, "higher", 0.5),
    ], **kwargs)

def test_cross_domain_metrics_normalize_and_fuse():
    engine = make_engine(max_age_seconds=None)
    engine.observe("model-a", "latency", value=0.2)
    engine.observe("model-a", "accuracy", value=0.8)
    report = engine.evaluate("model-a")
    assert report.status == "evaluated"
    assert report.score == pytest.approx(0.2)
    assert report.coverage == pytest.approx(1.0)
    assert report.observed_metrics == 2

def test_missing_metrics_reduce_coverage():
    engine = make_engine(max_age_seconds=None, min_coverage=0.75)
    engine.observe("service-a", "latency", value=0.1)
    report = engine.evaluate("service-a")
    assert report.score == pytest.approx(0.1)
    assert report.coverage == pytest.approx(0.5)
    assert report.status == "insufficient_data"

def test_no_observations_returns_no_score():
    report = make_engine().evaluate("unknown")
    assert report.score is None and report.coverage == 0.0
    assert report.status == "insufficient_data"

def test_ewma_smooths_metric_and_confidence():
    engine = make_engine(alpha=0.5, max_age_seconds=None)
    engine.observe("x", "latency", value=0.0, confidence=1.0)
    engine.observe("x", "latency", value=1.0, confidence=0.0)
    result = engine.evaluate("x").metrics[0]
    assert result.normalized_score == pytest.approx(0.5)
    assert result.confidence == pytest.approx(0.5)
    assert result.samples == 2

def test_stale_metrics_are_excluded():
    now = [10.0]
    engine = make_engine(max_age_seconds=2.0, clock=lambda: now[0])
    engine.observe("x", "latency", value=0.1)
    now[0] = 13.0
    report = engine.evaluate("x")
    assert report.score is None and report.coverage == 0.0

def test_explicit_weight_update_changes_contribution():
    engine = make_engine(max_age_seconds=None)
    engine.observe("x", "latency", value=0.0)
    engine.observe("x", "accuracy", value=0.0)
    engine.set_weights({"latency": 0.9, "accuracy": 0.1})
    assert engine.evaluate("x").score == pytest.approx(0.1)

def test_rejects_bad_inputs_and_unknown_metrics():
    engine = make_engine()
    with pytest.raises(KeyError):
        engine.observe("x", "unknown", value=0.1)
    with pytest.raises(ValueError):
        engine.observe("x", "latency", value=True)
    with pytest.raises(ValueError):
        engine.observe("x", "latency", value=0.1, confidence=1.1)
    with pytest.raises(ValueError):
        engine.set_weights({"latency": 0.0})

def test_reset_subject_and_global():
    engine = make_engine(max_age_seconds=None)
    engine.observe("a", "latency", value=0.2)
    engine.observe("b", "latency", value=0.3)
    engine.reset("a")
    assert engine.evaluate("a").score is None
    assert engine.evaluate("b").score is not None
    engine.reset()
    assert engine.evaluate("b").score is None
