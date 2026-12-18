"""Rectified stereo block matching and disparity-to-depth conversion."""
from __future__ import annotations
import math
from typing import Sequence

def stereo_sad_disparity(left: Sequence[Sequence[float]], right: Sequence[Sequence[float]], *, min_disparity: int = 0, max_disparity: int = 64, block_radius: int = 2, uniqueness_ratio: float = 0.05) -> tuple[tuple[float, ...], ...]:
    """Compute a basic left-reference disparity map using block SAD matching.

    Inputs must be rectified, same-size grayscale images with comparable
    intensity scale. Zero denotes invalid/ambiguous disparity. This transparent
    baseline is CPU-heavy and is not a replacement for SGBM or learned stereo.
    """
    if len(left) != len(right) or not left:
        raise ValueError("stereo images must have the same non-zero height")
    width = len(left[0])
    if width == 0 or any(len(row) != width for row in left) or any(len(row) != width for row in right):
        raise ValueError("stereo images must be rectangular and equally sized")
    if min_disparity < 0 or max_disparity <= min_disparity or block_radius < 0:
        raise ValueError("invalid disparity interval or block radius")
    if not 0 <= uniqueness_ratio < 1:
        raise ValueError("uniqueness_ratio must be in [0, 1)")
    h = len(left)
    L = tuple(tuple(float(v) for v in row) for row in left)
    R = tuple(tuple(float(v) for v in row) for row in right)
    if not all(math.isfinite(v) for row in L+R for v in row):
        raise ValueError("image intensities must be finite")
    out = [[0.0]*width for _ in range(h)]
    r = block_radius
    for y in range(r, h-r):
        for x in range(r+max_disparity, width-r):
            costs = []
            for d in range(min_disparity, max_disparity+1):
                xr=x-d
                if xr-r < 0:
                    continue
                cost=0.0
                for dy in range(-r,r+1):
                    for dx in range(-r,r+1):
                        cost += abs(L[y+dy][x+dx]-R[y+dy][xr+dx])
                costs.append((cost,d))
            if not costs:
                continue
            costs.sort()
            best=costs[0][0]
            second=costs[1][0] if len(costs)>1 else math.inf
            if best == 0 and second == 0:
                continue
            if second < math.inf and second-best <= uniqueness_ratio*max(second,1e-12):
                continue
            out[y][x]=float(costs[0][1])
    return tuple(tuple(row) for row in out)

def disparity_to_depth(disparity: Sequence[Sequence[float]], *, fx: float, baseline: float, min_depth: float=0.05, max_depth: float=100.0) -> tuple[tuple[float, ...], ...]:
    """Convert rectified stereo disparity to metric depth: Z=fx*baseline/d."""
    if not math.isfinite(fx) or not math.isfinite(baseline) or fx<=0 or baseline<=0:
        raise ValueError("fx and baseline must be finite and positive")
    if not math.isfinite(min_depth) or not math.isfinite(max_depth) or min_depth<0 or max_depth<=min_depth:
        raise ValueError("invalid depth interval")
    rows=[]
    for row in disparity:
        values=[]
        for raw in row:
            d=float(raw)
            if not math.isfinite(d) or d<=0:
                values.append(0.0); continue
            z=fx*baseline/d
            values.append(z if min_depth<=z<=max_depth else 0.0)
        rows.append(tuple(values))
    return tuple(rows)
