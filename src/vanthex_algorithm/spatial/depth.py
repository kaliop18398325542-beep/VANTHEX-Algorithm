"""RGB-D depth-image back-projection and rigid point-cloud transforms."""
from __future__ import annotations
import math
from typing import Iterable, Sequence
from .pointcloud import Point3D, _point3d

def depth_image_to_point_cloud(depth_image: Sequence[Sequence[float]], *, fx: float, fy: float, cx: float, cy: float, depth_scale: float = 1000.0, min_depth: float = 0.05, max_depth: float = 20.0, stride: int = 1) -> tuple[Point3D, ...]:
    """Back-project a pinhole depth image into camera-frame XYZ points.

    depth_scale converts raw units to metres by division (1000 for mm, 1 for m).
    Invalid, zero, negative and out-of-range depth samples are skipped.
    """
    params = (fx, fy, cx, cy, depth_scale, min_depth, max_depth)
    if not all(math.isfinite(float(v)) for v in params):
        raise ValueError("camera parameters must be finite")
    if fx <= 0 or fy <= 0 or depth_scale <= 0 or min_depth < 0 or max_depth <= min_depth:
        raise ValueError("invalid focal length, depth scale, or depth interval")
    if not isinstance(stride, int) or stride < 1:
        raise ValueError("stride must be a positive integer")
    points = []
    for v in range(0, len(depth_image), stride):
        row = depth_image[v]
        for u in range(0, len(row), stride):
            raw = float(row[u])
            if not math.isfinite(raw) or raw <= 0:
                continue
            z = raw / depth_scale
            if min_depth <= z <= max_depth:
                points.append(((u-cx)*z/fx, (v-cy)*z/fy, z))
    return tuple(points)

def transform_point_cloud(points: Iterable[Sequence[float]], transform: Sequence[Sequence[float]]) -> tuple[Point3D, ...]:
    """Apply a row-major affine 4x4 homogeneous transform to XYZ points."""
    if len(transform) != 4 or any(len(row) != 4 for row in transform):
        raise ValueError("transform must be a 4x4 matrix")
    m = tuple(tuple(float(x) for x in row) for row in transform)
    if not all(math.isfinite(x) for row in m for x in row):
        raise ValueError("transform values must be finite")
    if any(abs(m[3][i]) > 1e-9 for i in range(3)) or abs(m[3][3]-1.0) > 1e-9:
        raise ValueError("transform must be affine")
    out = []
    for raw in points:
        x, y, z = _point3d(raw)
        out.append((m[0][0]*x+m[0][1]*y+m[0][2]*z+m[0][3], m[1][0]*x+m[1][1]*y+m[1][2]*z+m[1][3], m[2][0]*x+m[2][1]*y+m[2][2]*z+m[2][3]))
    return tuple(out)
