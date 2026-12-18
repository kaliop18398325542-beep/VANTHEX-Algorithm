import math

import pytest

from vanthex_algorithm.server.vxf import VXFBalancer


def test_vxf_selects_by_fused_latency_queue_and_error_feedback():
    balancer = VXFBalancer(
        ["fast_busy", "slower_idle"],
        weights=(0.2, 0.6, 0.2),
        exploration=0,
        max_error_rate=None,
    )
    for _ in range(8):
        balancer.record("fast_busy", latency=0.03, queue_depth=30, success=True)
        balancer.record("slower_idle", latency=0.08, queue_depth=0, success=True)
    assert balancer.select() == "slower_idle"


def test_sla_pressure_adapts_weights_and_normalizes():
    balancer = VXFBalancer(["a", "b"])
    before = balancer.weights
    after = balancer.update_sla_pressure(latency_pressure=3, queue_pressure=0, error_pressure=0)
    assert after[0] > before[0]
    assert sum(after) == pytest.approx(1.0)
    assert all(0 <= value <= 1 for value in after)


def test_switch_margin_prevents_small_route_churn():
    balancer = VXFBalancer(
        ["a", "b"], scales=(1, 1, 1), weights=(1, 0, 0),
        exploration=0, switch_margin=0.2, max_error_rate=None,
    )
    balancer.record("a", latency=1.0)
    balancer.record("b", latency=1.05)
    assert balancer.select() == "a"
    # Two updates make the improvement exceed the configured hysteresis margin.
    balancer.record("b", latency=0.1)
    assert balancer.select() == "a"
    balancer.record("b", latency=0.1)
    assert balancer.select() == "b"


def test_exploration_bonus_probes_under_observed_nodes():
    balancer = VXFBalancer(
        ["known", "unknown"], scales=(1, 1, 1), weights=(1, 0, 0),
        exploration=1.0, switch_margin=0, max_error_rate=None,
    )
    for _ in range(50):
        balancer.record("known", latency=0.5, queue_depth=0, success=True)
    assert balancer.select() == "unknown"


def test_ejection_and_fail_open_when_every_node_is_unhealthy():
    balancer = VXFBalancer(
        ["a", "b"], exploration=0, max_error_rate=0.5,
        min_samples_for_ejection=2,
    )
    for _ in range(4):
        balancer.record("a", latency=0.1, success=False)
        balancer.record("b", latency=0.2, success=True)
    assert balancer.select() == "b"

    all_bad = VXFBalancer(
        ["x", "y"], exploration=0, max_error_rate=0.1,
        min_samples_for_ejection=1,
    )
    all_bad.record("x", latency=0.1, success=False)
    all_bad.record("y", latency=0.2, success=False)
    assert all_bad.select() in {"x", "y"}


def test_vxf_rejects_invalid_configuration_and_samples():
    with pytest.raises(ValueError):
        VXFBalancer([])
    with pytest.raises(ValueError):
        VXFBalancer(["a", "a"])
    with pytest.raises(ValueError):
        VXFBalancer(["a"], weights=(0, 0, 0))
    with pytest.raises(ValueError):
        VXFBalancer(["a"], scales=(1, 0, 1))
    balancer = VXFBalancer(["a"])
    with pytest.raises(ValueError):
        balancer.record("a", latency=float("nan"))
    with pytest.raises(ValueError):
        balancer.record("a", latency=0.1, queue_depth=-1)
    with pytest.raises(ValueError):
        balancer.update_sla_pressure(latency_pressure=math.inf)


def test_zero_weight_objective_can_be_reactivated_by_sla_pressure():
    balancer = VXFBalancer(
        ["a"], weights=(1.0, 0.0, 0.0), exploration=0,
    )
    updated = balancer.update_sla_pressure(queue_pressure=2.0)
    assert updated[1] > 0
    assert sum(updated) == pytest.approx(1.0)
