import pytest

from vanthex_algorithm import FeatureSpec, MultiDomainFusion, Signal


def engine():
    return MultiDomainFusion([
        FeatureSpec("latency", "server", 0, 100, "lower"),
        FeatureSpec("visual_confidence", "vision", 0, 1, "higher"),
        FeatureSpec("localization_error", "spatial", 0, 10, "lower"),
    ])


def test_fuses_heterogeneous_features_and_ranks_candidates():
    results = engine().rank([
        Signal("node-a", "latency", 80),
        Signal("node-a", "visual_confidence", 0.2),
        Signal("node-b", "latency", 20),
        Signal("node-b", "visual_confidence", 0.9),
    ])
    assert results[0].candidate_id == "node-b"
    assert results[0].coverage == pytest.approx(2 / 3)
    assert results[0].observed_features == 2


def test_confidence_reduces_effective_feature_weight():
    full = engine().rank([
        Signal("a", "latency", 0, 1),
        Signal("a", "visual_confidence", 0, 1),
    ])[0]
    uncertain = engine().rank([
        Signal("a", "latency", 0, 0.1),
        Signal("a", "visual_confidence", 0, 1),
    ])[0]
    assert uncertain.coverage < full.coverage


def test_missing_features_are_reported_as_lower_coverage():
    result = engine().rank([Signal("a", "latency", 25)])[0]
    assert result.coverage == pytest.approx(1 / 3)
    assert result.observed_features == 1


def test_weight_adaptation_increases_pressured_dimension():
    model = engine()
    before = model.weights
    after = model.update_from_pressure({"latency": 3})
    assert after["latency"] > before["latency"]
    assert sum(after.values()) == pytest.approx(1.0)


def test_rejects_invalid_and_duplicate_signals():
    model = engine()
    with pytest.raises(ValueError):
        model.rank([Signal("a", "latency", 10, 1.2)])
    with pytest.raises(ValueError):
        model.rank([Signal("a", "latency", 10), Signal("a", "latency", 20)])
    with pytest.raises(ValueError):
        model.rank([Signal("a", "unknown", 10)])


def test_feature_direction_and_clamping():
    spec = FeatureSpec("quality", "audio", 0, 1, "higher")
    assert spec.normalize(0.8) == pytest.approx(0.2)
    assert spec.normalize(2) == pytest.approx(0.0)
