import pytest
from vanthex_algorithm.spatial.depth import depth_image_to_point_cloud, transform_point_cloud
from vanthex_algorithm.spatial.mesh import voxel_surface_mesh

def test_depth_back_projection_and_invalid_samples():
    points = depth_image_to_point_cloud([[1000, 0], [float("nan"), 2000]], fx=2, fy=2, cx=0, cy=0, depth_scale=1000)
    assert points == ((0.0, 0.0, 1.0), (1.0, 1.0, 2.0))

def test_depth_stride_and_range():
    points = depth_image_to_point_cloud([[1000, 2000], [3000, 4000]], fx=1, fy=1, cx=0, cy=0, min_depth=0.5, max_depth=2, stride=2)
    assert points == ((0.0, 0.0, 1.0),)

def test_depth_rejects_bad_intrinsics():
    with pytest.raises(ValueError):
        depth_image_to_point_cloud([[1]], fx=0, fy=1, cx=0, cy=0)

def test_transform_point_cloud_applies_camera_pose():
    result = transform_point_cloud([(1,2,3)], ((1,0,0,10),(0,1,0,20),(0,0,1,30),(0,0,0,1)))
    assert result == ((11.0,22.0,33.0),)

def test_voxel_mesh_single_voxel_and_obj():
    mesh = voxel_surface_mesh([(0,0,0)], voxel_size=1)
    assert len(mesh.vertices) == 8
    assert len(mesh.faces) == 6
    assert mesh.to_obj().count("\nv ") == 8
    assert mesh.to_obj().count("\nf ") == 6

def test_voxel_mesh_removes_internal_faces():
    mesh = voxel_surface_mesh([(0,0,0),(1,0,0)], voxel_size=1)
    assert len(mesh.faces) == 10

def test_voxel_mesh_rejects_bad_key():
    with pytest.raises(ValueError):
        voxel_surface_mesh([(0,1)], voxel_size=1)
