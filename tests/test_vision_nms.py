import pytest

from vanthex_algorithm import FeatureSpec, MultiDomainFusion
from vanthex_algorithm.vision import (
    Detection, detection_signals, intersection_over_union, non_max_suppression,
)


def det(identifier, label, box, score):
    return Detection(identifier, label, *box, score)


def test_iou_geometry():
    a = det("a", "person", (0, 0, 2, 2), 0.9)
    b = det("b", "person", (1, 1, 3, 3), 0.8)
    assert intersection_over_union(a, b) == pytest.approx(1 / 7)
    assert intersection_over_union(a, det("c", "person", (2, 0, 4, 2), 0.7)) == 0


def test_nms_suppresses_overlapping_same_class_detections():
    detections = [
        det("low", "person", (0, 0, 10, 10), 0.7),
        det("high", "person", (1, 1, 11, 11), 0.9),
        det("other", "car", (1, 1, 11, 11), 0.8),
    ]
    kept = non_max_suppression(detections, iou_threshold=0.5)
    assert [item.detection_id for item in kept] == ["high", "other"]


def test_nms_can_be_class_agnostic_and_filters_low_scores():
    detections = [
        det("person", "person", (0, 0, 10, 10), 0.9),
        det("car", "car", (0, 0, 10, 10), 0.8),
        det("weak", "person", (20, 20, 30, 30), 0.1),
    ]
    kept = non_max_suppression(
        detections, iou_threshold=0.5, score_threshold=0.2, class_agnostic=True
    )
    assert [item.detection_id for item in kept] == ["person"]


def test_detection_adapter_feeds_fusion_core():
    detections = [
        det("d1", "person", (0, 0, 4, 4), 0.9),
        det("d2", "person", (8, 8, 12, 12), 0.4),
    ]
    model = MultiDomainFusion([FeatureSpec("detection_confidence", "vision", 0, 1, "higher")])
    ranked = model.rank(detection_signals(detections))
    assert ranked[0].candidate_id == "d1"


def test_nms_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        det("x", "person", (0, 0, 0, 2), 0.5)
    with pytest.raises(ValueError):
        det("x", "person", (0, 0, 2, 2), 1.1)
    with pytest.raises(ValueError):
        non_max_suppression([], iou_threshold=1.1)
