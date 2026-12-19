"""Spatial mapping algorithms and fusion adapters."""

from .occupancy import GridCell, OccupancyGrid2D
from .occupancy3d import OccupancyMap3D, VoxelCell
from .scene import SpatialEntity, pairwise_spatial_relations
from .pointcloud import Point3D, voxel_downsample
from .depth import depth_image_to_point_cloud, transform_point_cloud
from .mesh import TriangleMesh, voxel_surface_mesh
from .stereo import stereo_sad_disparity, disparity_to_depth
from .tsdf import TSDFVolume
from .kdtree import KDTree3D
from .registration import nearest_neighbor, icp_point_to_point
from .adapters import path_risk_signals
from .index import KDTree3D as MultiNeighborKDTree3D
from .mapping import OccupancyGrid3D
from .transforms import RigidTransform3D

__all__ = [
    "GridCell",
    "OccupancyMap3D",
    "VoxelCell",
    "SpatialEntity",
    "pairwise_spatial_relations",
    "OccupancyGrid2D",
    "Point3D",
    "depth_image_to_point_cloud",
    "transform_point_cloud",
    "TriangleMesh",
    "voxel_surface_mesh",
    "stereo_sad_disparity",
    "disparity_to_depth",
    "TSDFVolume",
    "path_risk_signals",
    "voxel_downsample",
    "nearest_neighbor",
    "icp_point_to_point",
    "KDTree3D",
    "MultiNeighborKDTree3D",
    "OccupancyGrid3D",
    "RigidTransform3D",
]
