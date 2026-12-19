"""Voxel occupancy surface extraction and Wavefront OBJ serialization."""
from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Iterable, Sequence
from .pointcloud import VoxelKey, Point3D

@dataclass(frozen=True)
class TriangleMesh:
    """Indexed polygon mesh; faces are zero-based vertex-index tuples."""
    vertices: tuple[Point3D, ...]
    faces: tuple[tuple[int, ...], ...]

    def to_obj(self) -> str:
        """Serialize vertices and polygon faces as Wavefront OBJ."""
        lines = ["# VANTHEX voxel surface mesh"]
        lines.extend(f"v {x:.9g} {y:.9g} {z:.9g}" for x,y,z in self.vertices)
        lines.extend("f " + " ".join(str(i+1) for i in face) for face in self.faces)
        return "\n".join(lines) + "\n"

_FACE_DEFS = (
    ((-1,0,0), ((0,0,0),(0,0,1),(0,1,1),(0,1,0))),
    ((1,0,0), ((1,0,0),(1,1,0),(1,1,1),(1,0,1))),
    ((0,-1,0), ((0,0,0),(1,0,0),(1,0,1),(0,0,1))),
    ((0,1,0), ((0,1,0),(0,1,1),(1,1,1),(1,1,0))),
    ((0,0,-1), ((0,0,0),(0,1,0),(1,1,0),(1,0,0))),
    ((0,0,1), ((0,0,1),(1,0,1),(1,1,1),(0,1,1))),
)

def voxel_surface_mesh(occupied_keys: Iterable[Sequence[int]], *, voxel_size: float, origin: Sequence[float] = (0.0,0.0,0.0)) -> TriangleMesh:
    """Extract exposed quad faces from occupied voxel keys.

    Adjacent occupied voxels share no internal faces. This is a blocky voxel
    boundary, not smooth or photorealistic surface reconstruction.
    """
    size = float(voxel_size)
    base = tuple(float(v) for v in origin)
    if len(base) != 3 or not all(math.isfinite(v) for v in base):
        raise ValueError("origin must contain three finite coordinates")
    if not math.isfinite(size) or size <= 0:
        raise ValueError("voxel_size must be finite and positive")
    keys: set[VoxelKey] = set()
    for raw in occupied_keys:
        if len(raw) != 3:
            raise ValueError("each voxel key must contain three integers")
        key = tuple(int(v) for v in raw)
        if any(float(raw[i]) != key[i] for i in range(3)):
            raise ValueError("voxel keys must be integers")
        keys.add(key)
    vertices: list[Point3D] = []
    ids: dict[Point3D, int] = {}
    faces = []
    for key in sorted(keys):
        for offset, corners in _FACE_DEFS:
            if tuple(key[i]+offset[i] for i in range(3)) in keys:
                continue
            face = []
            for corner in corners:
                point = tuple(base[i]+(key[i]+corner[i])*size for i in range(3))
                if point not in ids:
                    ids[point] = len(vertices)
                    vertices.append(point)
                face.append(ids[point])
            faces.append(tuple(face))
    return TriangleMesh(tuple(vertices), tuple(faces))
