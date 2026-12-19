import pytest

from vanthex_algorithm.vision import Detection, IoUTracker


def det(identifier, label, box, score=0.9):
    return Detection(identifier, label, *box, score)


def test_tracker_preserves_identity_across_small_motion():
    tracker = IoUTracker(iou_threshold=0.2)
    first = tracker.update([det("a", "person", (0, 0, 10, 10))])
    second = tracker.update([det("b", "person", (1, 0, 11, 10))])
    assert first[0].track_id == second[0].track_id
    assert second[0].hits == 2
    assert second[0].missed == 0


def test_tracker_uses_class_aware_association():
    tracker = IoUTracker(iou_threshold=0.1)
    first = tracker.update([det("a", "person", (0, 0, 10, 10))])
    second = tracker.update([det("b", "car", (0, 0, 10, 10))])
    assert second[0].track_id != first[0].track_id
    assert len(second) == 2


def test_tracker_predicts_and_expires_after_max_age():
    tracker = IoUTracker(iou_threshold=0.2, max_age=1)
    tracker.update([det("a", "person", (0, 0, 10, 10))])
    tracker.update([det("b", "person", (2, 0, 12, 10))])
    lost = tracker.update([])
    assert len(lost) == 1
    assert lost[0].missed == 1
    assert lost[0].box[0] == pytest.approx(4)
    assert tracker.update([]) == ()


def test_tracker_min_hits_and_reset():
    tracker = IoUTracker(min_hits=2)
    initial = tracker.update([det("a", "person", (0, 0, 10, 10))])
    assert initial[0].hits == 1
    assert tracker.confirmed_tracks() == ()
    tracker.update([det("b", "person", (0, 0, 10, 10))])
    assert len(tracker.confirmed_tracks()) == 1
    tracker.reset()
    assert tracker.update([det("c", "person", (0, 0, 10, 10))])[0].track_id == "track-000001"


def test_tracker_rejects_invalid_configuration():
    with pytest.raises(ValueError):
        IoUTracker(iou_threshold=1.1)
    with pytest.raises(ValueError):
        IoUTracker(max_age=-1)
    with pytest.raises(ValueError):
        IoUTracker(min_hits=0)
