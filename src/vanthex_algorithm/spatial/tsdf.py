"""Sparse truncated signed-distance fusion for depth observations."""
from __future__ import annotations
import math
from typing import Iterable, Sequence
from .pointcloud import Point3D, VoxelKey, _point3d

class TSDFVolume:
    """Sparse TSDF grid in a world frame, integrated from posed depth points.

    Each input point is a measured surface return. For each ray, samples in a
    truncation band around the surface are fused with a running weighted mean.
    This is a compact projective-fusion baseline, not a complete RGB-D SLAM.
    """
    def __init__(self, voxel_size: float=0.05, truncation: float=0.15, *, origin: Sequence[float]=(0,0,0), max_weight: float=100.0):
        self.voxel_size=float(voxel_size); self.truncation=float(truncation); self.max_weight=float(max_weight)
        self.origin=_point3d(origin)
        if not all(math.isfinite(v) for v in (self.voxel_size,self.truncation,self.max_weight)) or self.voxel_size<=0 or self.truncation<self.voxel_size or self.max_weight<=0:
            raise ValueError("voxel_size and max_weight must be positive; truncation must be >= voxel_size")
        self._values: dict[VoxelKey, tuple[float,float]]={}

    def world_to_key(self,p: Sequence[float])->VoxelKey:
        q=_point3d(p)
        return tuple(math.floor((q[i]-self.origin[i])/self.voxel_size) for i in range(3))

    def integrate(self, sensor_origin: Sequence[float], points: Iterable[Sequence[float]]) -> None:
        start=_point3d(sensor_origin)
        for raw in points:
            end=_point3d(raw)
            vec=tuple(end[i]-start[i] for i in range(3))
            distance=math.sqrt(sum(v*v for v in vec))
            if distance<=1e-12: continue
            direction=tuple(v/distance for v in vec)
            begin=max(0.0,distance-self.truncation)
            finish=distance+self.truncation
            count=max(1,math.ceil((finish-begin)/(self.voxel_size*0.5)))
            visited=set()
            for n in range(count+1):
                t=begin+(finish-begin)*n/count
                p=tuple(start[i]+direction[i]*t for i in range(3))
                key=self.world_to_key(p)
                if key in visited: continue
                visited.add(key)
                sdf=max(-1.0,min(1.0,(distance-t)/self.truncation))
                old,weight=self._values.get(key,(0.0,0.0))
                added=min(1.0,self.max_weight-weight)
                if added<=0: continue
                total=weight+added
                self._values[key]=((old*weight+sdf*added)/total,total)

    def value(self, key: Sequence[int])->tuple[float,float]:
        if len(key)!=3: raise ValueError("voxel key must have three coordinates")
        return self._values.get(tuple(int(v) for v in key),(1.0,0.0))

    def surface_points(self, *, max_abs_distance: float=0.25)->tuple[Point3D,...]:
        """Return centres of observed voxels near the zero-distance surface."""
        if not 0<=max_abs_distance<=1: raise ValueError("max_abs_distance must be in [0,1]")
        result=[]
        for key,(sdf,weight) in sorted(self._values.items()):
            if weight>0 and abs(sdf)<=max_abs_distance:
                result.append(tuple(self.origin[i]+(key[i]+0.5)*self.voxel_size for i in range(3)))
        return tuple(result)

    def clear(self)->None:
        self._values.clear()

    def __len__(self)->int:
        return len(self._values)
