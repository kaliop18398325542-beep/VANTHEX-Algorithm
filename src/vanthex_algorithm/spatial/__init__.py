"""Spatial mapping algorithms and fusion adapters."""

from .occupancy import GridCell, OccupancyGrid2D
from .occupancy3d import OccupancyMap3D, VoxelCell
from .scene import SpatialEntity, pairwise_spatial_relations
from .pointcloud import Point3D, voxel_downsample
from .kdtree import KDTree3D
from .registration import nearest_neighbor, icp_point_to_point
from .adapters import path_risk_signals

__all__ = [
    "GridCell",
    "OccupancyMap3D",
    "VoxelCell",
    "SpatialEntity",
    "pairwise_spatial_relations",
    "OccupancyGrid2D",
    "Point3D",
    "path_risk_signals",
    "voxel_downsample",
    "nearest_neighbor",
    "icp_point_to_point",
    "KDTree3D",
]
