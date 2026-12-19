import math
import pytest

from vanthex_algorithm.spatial.scene import SpatialEntity, pairwise_spatial_relations


def entity(entity_id, position, **kwargs):
    return SpatialEntity(entity_id, position, (1, 1, 1), **kwargs)


def test_entity_predicts_position_from_velocity_and_time():
    obj = entity("robot", (1, 2, 3), velocity=(2, 0, -1), timestamp=4)
    predicted = obj.predict(6)
    assert predicted.position == (5.0, 2.0, 1.0)
    assert predicted.timestamp == 6


def test_entity_distance_overlap_and_relative_position():
    a = entity("a", (0, 0, 0))
    b = entity("b", (0.5, 0, 0))
    assert a.distance_to(b) == 0.5
    assert a.aabb_overlaps(b)
    assert a.relative_position(b) == (0.5, 0.0, 0.0)


def test_pairwise_relations_are_deterministic_and_multidimensional():
    relations = pairwise_spatial_relations([
        entity("z", (0, 0, 0)), entity("a", (0, 0, 2)), entity("m", (0, 0, 0.5))
    ], near_distance=1.0)
    assert [(r["source"], r["target"]) for r in relations] == [("a", "m"), ("a", "z"), ("m", "z")]
    assert relations[0]["near"] is False
    assert relations[2]["near"] is True


def test_entity_validates_quaternion_confidence_and_time():
    with pytest.raises(ValueError):
        entity("bad", (0, 0, 0), orientation=(0, 0, 0, 0))
    with pytest.raises(ValueError):
        entity("bad", (0, 0, 0), confidence=1.1)
    with pytest.raises(ValueError):
        entity("bad", (0, 0, 0), timestamp=math.inf)


def test_prediction_cannot_move_backwards_in_time():
    obj = entity("x", (0, 0, 0), timestamp=3)
    with pytest.raises(ValueError):
        obj.predict(2)
