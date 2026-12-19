import math
import pytest
from vanthex_algorithm.spatial import RigidTransform3D

def test_identity_and_point_transform():
    t = RigidTransform3D.identity("map")
    assert t.apply((1,-2,3)) == pytest.approx((1,-2,3))
    assert t.source_frame == t.target_frame == "map"

def test_rotation_translation_and_matrix_round_trip():
    t = RigidTransform3D(((0,-1,0),(1,0,0),(0,0,1)), (1,2,3), "camera", "world")
    assert t.apply((2,0,1)) == pytest.approx((1,4,4))
    restored = RigidTransform3D.from_matrix4(t.to_matrix4(),
                                             source_frame="camera", target_frame="world")
    assert restored.apply((2,0,1)) == pytest.approx((1,4,4))

def test_inverse_round_trip():
    t = RigidTransform3D(((1,0,0),(0,0,-1),(0,1,0)), (4,-2,7), "sensor", "map")
    point = (0.5,2,-1)
    assert t.inverse().apply(t.apply(point)) == pytest.approx(point)
    assert (t.inverse().source_frame, t.inverse().target_frame) == ("map","sensor")

def test_composition_order_and_frame_check():
    a = RigidTransform3D(((1,0,0),(0,1,0),(0,0,1)), (1,0,0), "sensor", "robot")
    b = RigidTransform3D(((1,0,0),(0,1,0),(0,0,1)), (0,2,0), "robot", "world")
    composed = b.compose(a)
    assert composed.apply((1,1,1)) == pytest.approx((2,3,1))
    assert (composed.source_frame, composed.target_frame) == ("sensor","world")
    with pytest.raises(ValueError, match="frame mismatch"):
        a.compose(b)

@pytest.mark.parametrize("rotation", [
    ((1,0,0),(0,1,0),(0,0,2)),
    ((1,0,0),(0,1,0),(0,0,-1)),
    ((float("nan"),0,0),(0,1,0),(0,0,1)),
])
def test_rejects_invalid_rotation(rotation):
    with pytest.raises(ValueError):
        RigidTransform3D(rotation, (0,0,0))

def test_rejects_invalid_points_and_homogeneous_matrix():
    with pytest.raises(ValueError):
        RigidTransform3D.identity().apply((0,math.inf,0))
    with pytest.raises(ValueError, match="bottom row"):
        RigidTransform3D.from_matrix4(((1,0,0,0),(0,1,0,0),(0,0,1,0),(1,0,0,1)))
