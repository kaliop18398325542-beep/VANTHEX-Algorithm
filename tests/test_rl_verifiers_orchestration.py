import math
import pytest
from vanthex_algorithm.verifiers import ExactMatchVerifier, NumericVerifier
from vanthex_algorithm.rl import generalized_advantage_estimation, normalize_advantages, ppo_clipped_objective
from vanthex_algorithm.orchestration import Rollout, VersionedRolloutQueue

def test_exact_match_verifier_is_lexical():
    verifier = ExactMatchVerifier()
    assert verifier.verify(" 42 ", "42").correct
    result = verifier.verify("forty two", "42")
    assert not result.correct and result.reason == "mismatch"

def test_numeric_verifier_tolerance_and_invalid_values():
    verifier = NumericVerifier(absolute_tolerance="0.01")
    assert verifier.verify("1.005", "1").correct
    assert not verifier.verify("NaN", "1").correct
    assert not verifier.verify("x", "1").correct
    with pytest.raises(ValueError):
        NumericVerifier(absolute_tolerance=-1)

def test_gae_terminal_mask_and_returns():
    advantages, returns = generalized_advantage_estimation([1, 1], [0.5, 0.25],
        gamma=1, gae_lambda=1, bootstrap_value=10, terminals=[False, True])
    assert advantages == [1.5, 0.75]
    assert returns == [2.0, 1.0]

def test_gae_empty_and_length_validation():
    assert generalized_advantage_estimation([], []) == ([], [])
    with pytest.raises(ValueError):
        generalized_advantage_estimation([1], [])

def test_advantage_normalization_constant_and_finite():
    assert normalize_advantages([3, 3, 3]) == [0.0, 0.0, 0.0]
    assert sum(normalize_advantages([1, 2, 3])) == pytest.approx(0.0, abs=1e-7)
    with pytest.raises(ValueError):
        normalize_advantages([math.inf])

def test_ppo_clipping_positive_and_negative_advantage():
    assert ppo_clipped_objective([math.log(2)], [0], [1]) == pytest.approx(1.2)
    assert ppo_clipped_objective([math.log(2)], [0], [-1]) == pytest.approx(-2.0)

def test_ppo_empty_and_bad_shapes():
    assert ppo_clipped_objective([], [], []) == 0.0
    with pytest.raises(ValueError):
        ppo_clipped_objective([0], [], [1])

def test_rollout_queue_capacity_staleness_and_fifo():
    queue = VersionedRolloutQueue(capacity=2, max_staleness=1)
    assert queue.enqueue(Rollout("a", 4, "p1"))
    assert queue.enqueue(Rollout("b", 5, "p2"))
    assert not queue.enqueue(Rollout("c", 5, "p3"))
    assert queue.dequeue(current_policy_version=6).prompt_id == "p1"
    assert queue.dequeue(current_policy_version=6).prompt_id == "p2"
    assert queue.dequeue(current_policy_version=6) is None

def test_rollout_queue_discards_stale_and_future_versions():
    queue = VersionedRolloutQueue(capacity=4, max_staleness=0)
    queue.enqueue(Rollout("old", 1, "old"))
    queue.enqueue(Rollout("future", 3, "future"))
    queue.enqueue(Rollout("current", 2, "current"))
    assert queue.dequeue(current_policy_version=2).prompt_id == "current"
    assert queue.dropped_stale == 2
