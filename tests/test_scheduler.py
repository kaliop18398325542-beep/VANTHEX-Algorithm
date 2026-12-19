import pytest

from vanthex_algorithm.training.scheduler import ContinuousBatchScheduler


def test_scheduler_admits_fifo_and_batches_independent_positions():
    scheduler = ContinuousBatchScheduler(max_batch_size=2, max_waiting=4)
    scheduler.submit("a", 11, 3)
    scheduler.submit("b", 21, 8)
    scheduler.submit("c", 31, 1)
    batch = scheduler.next_batch()
    assert batch.request_ids == ("a", "b")
    assert batch.token_ids == (11, 21)
    assert batch.position_ids == (3, 8)
    scheduler.advance("a", 12)
    scheduler.finish("b")
    next_batch = scheduler.next_batch()
    assert next_batch.request_ids == ("a", "c")
    assert next_batch.token_ids == (12, 31)
    assert next_batch.position_ids == (4, 1)


def test_scheduler_cancel_and_waiting_queue_admission():
    scheduler = ContinuousBatchScheduler(max_batch_size=1, max_waiting=2)
    scheduler.submit("active", 1, 0)
    scheduler.submit("waiting", 2, 5)
    assert scheduler.next_batch().request_ids == ("active",)
    assert scheduler.cancel("active")
    assert scheduler.next_batch().request_ids == ("waiting",)
    assert scheduler.cancel("waiting")
    assert scheduler.next_batch() is None


def test_scheduler_enforces_capacity_and_rejects_duplicate_ids():
    scheduler = ContinuousBatchScheduler(max_batch_size=1, max_waiting=1)
    scheduler.submit("a", 1, 0)
    with pytest.raises(ValueError, match="already scheduled"):
        scheduler.submit("a", 2, 1)
    scheduler.submit("b", 2, 0)
    with pytest.raises(OverflowError, match="queue is full"):
        scheduler.submit("c", 3, 0)
    assert scheduler.next_batch().request_ids == ("a",)


def test_scheduler_validates_advances_and_unknown_requests():
    scheduler = ContinuousBatchScheduler()
    with pytest.raises(ValueError):
        scheduler.submit("a", -1, 0)
    scheduler.submit("a", 1, 0)
    scheduler.next_batch()
    with pytest.raises(ValueError):
        scheduler.advance("a", -1)
    with pytest.raises(KeyError):
        scheduler.advance("missing", 2)
    scheduler.advance("a", 4)
    assert scheduler.next_batch().position_ids == (1,)
    assert scheduler.cancel("a")
    assert not scheduler.cancel("a")
