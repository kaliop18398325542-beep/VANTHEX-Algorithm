import math

from vanthex_algorithm.server.vxf import VXFBalancer


def test_stale_latency_observation_decays_toward_neutral_prior():
    now = [0.0]
    balancer = VXFBalancer(
        ["node"], scales=(1.0, 1.0, 1.0), weights=(1.0, 0.0, 0.0),
        exploration=0.0, max_error_rate=None, observation_ttl=10.0,
        clock=lambda: now[0],
    )
    balancer.record("node", latency=0.1)
    assert balancer.score("node") == 0.1

    now[0] = 10.0
    expected_freshness = math.exp(-1.0)
    expected_score = expected_freshness * 0.1 + (1.0 - expected_freshness)
    assert balancer.score("node") == pytest.approx(expected_score)


def test_stale_error_observation_releases_soft_ejection_for_reprobe():
    now = [0.0]
    balancer = VXFBalancer(
        ["bad", "unknown"], scales=(1.0, 1.0, 1.0),
        weights=(1.0, 0.0, 0.0), exploration=0.0, switch_margin=0.0,
        max_error_rate=0.1, min_samples_for_ejection=1,
        observation_ttl=5.0, clock=lambda: now[0],
    )
    balancer.record("bad", latency=0.01, success=False)
    assert balancer.select() == "unknown"

    now[0] = 6.0
    # The stale health estimate is no longer grounds for permanent exclusion.
    assert balancer.select() == "bad"


def test_observation_ttl_must_be_positive_when_enabled():
    import pytest

    with pytest.raises(ValueError):
        VXFBalancer(["node"], observation_ttl=0.0)


import pytest
