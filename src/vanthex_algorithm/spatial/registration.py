"""Dependency-free nearest-neighbour search and point-to-point ICP.

All points must use the same Cartesian units. ICP estimates a rigid transform
that maps source points into the target frame; it does not estimate scale.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

from .pointcloud import Point3D, _point3d


def _cloud(points: Iterable[Sequence[float]], *, allow_empty: bool = False) -> tuple[Point3D, ...]:
    result = tuple(_point3d(point) for point in points)
    if not result and not allow_empty:
        raise ValueError("point cloud must not be empty")
    return result


def nearest_neighbor(
    query: Sequence[float], reference: Iterable[Sequence[float]]
) -> tuple[int, Point3D, float]:
    """Return (index, point, Euclidean distance); ties select the first point."""
    q = _point3d(query)
    cloud = _cloud(reference)
    best_index = 0
    best_point = cloud[0]
    best_sq = sum((q[i] - best_point[i]) ** 2 for i in range(3))
    for index, point in enumerate(cloud[1:], 1):
        distance_sq = sum((q[i] - point[i]) ** 2 for i in range(3))
        if distance_sq < best_sq:
            best_index, best_point, best_sq = index, point, distance_sq
    return best_index, best_point, math.sqrt(best_sq)


def _largest_eigenvector_symmetric4(matrix: list[list[float]]) -> tuple[float, ...]:
    """Jacobi eigensolver for a real symmetric 4x4 matrix."""
    a = [row[:] for row in matrix]
    v = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    for _ in range(80):
        p, q = max(((i, j) for i in range(4) for j in range(i + 1, 4)),
                   key=lambda ij: abs(a[ij[0]][ij[1]]))
        if abs(a[p][q]) < 1e-14:
            break
        tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q])
        t = (1.0 if tau >= 0 else -1.0) / (abs(tau) + math.sqrt(1.0 + tau * tau))
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c
        app, aqq, apq = a[p][p], a[q][q], a[p][q]
        a[p][p] = app - t * apq
        a[q][q] = aqq + t * apq
        a[p][q] = a[q][p] = 0.0
        for k in range(4):
            if k not in (p, q):
                akp, akq = a[k][p], a[k][q]
                a[k][p] = a[p][k] = c * akp - s * akq
                a[k][q] = a[q][k] = s * akp + c * akq
            vkp, vkq = v[k][p], v[k][q]
            v[k][p] = c * vkp - s * vkq
            v[k][q] = s * vkp + c * vkq
    column = max(range(4), key=lambda i: a[i][i])
    vector = [v[row][column] for row in range(4)]
    norm = math.sqrt(sum(x * x for x in vector))
    return tuple(x / norm for x in vector)


def _rigid_fit(source: tuple[Point3D, ...], target: tuple[Point3D, ...]
               ) -> tuple[tuple[tuple[float, float, float], ...], Point3D]:
    n = len(source)
    cs = tuple(sum(p[i] for p in source) / n for i in range(3))
    ct = tuple(sum(p[i] for p in target) / n for i in range(3))
    s = [[0.0] * 3 for _ in range(3)]
    for p, q in zip(source, target):
        x = [p[i] - cs[i] for i in range(3)]
        y = [q[i] - ct[i] for i in range(3)]
        for i in range(3):
            for j in range(3):
                s[i][j] += x[i] * y[j]
    sxx, sxy, sxz = s[0]
    syx, syy, syz = s[1]
    szx, szy, szz = s[2]
    trace = sxx + syy + szz
    nmat = [
        [trace, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ]
    w, x, y, z = _largest_eigenvector_symmetric4(nmat)
    rotation = (
        (1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)),
        (2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)),
        (2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)),
    )
    rotated_centroid = tuple(sum(rotation[i][j] * cs[j] for j in range(3)) for i in range(3))
    translation = tuple(ct[i] - rotated_centroid[i] for i in range(3))
    return rotation, translation


def _apply(point: Point3D, rotation: tuple[tuple[float, float, float], ...],
           translation: Point3D) -> Point3D:
    return tuple(sum(rotation[i][j] * point[j] for j in range(3)) + translation[i]
                 for i in range(3))  # type: ignore[return-value]


def icp_point_to_point(
    source: Iterable[Sequence[float]],
    target: Iterable[Sequence[float]],
    *,
    max_iterations: int = 50,
    tolerance: float = 1e-7,
    max_correspondence_distance: float = math.inf,
) -> dict[str, object]:
    """Align source to target using nearest-neighbour point-to-point ICP.

    Returns rotation, translation, transformed_points, rmse, fitness and
    iterations. Fitness is the fraction of source points with accepted matches.
    This local iterative method requires a reasonable initial alignment.
    """
    src, dst = _cloud(source), _cloud(target)
    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive")
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and non-negative")
    if max_correspondence_distance <= 0 or math.isnan(max_correspondence_distance):
        raise ValueError("max_correspondence_distance must be positive")
    identity = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    rotation, translation = identity, (0.0, 0.0, 0.0)
    transformed = src
    previous_rmse = math.inf
    rmse = math.inf
    fitness = 0.0
    iterations = 0
    for iteration in range(1, max_iterations + 1):
        pairs_src, pairs_dst, errors = [], [], []
        for point in transformed:
            _, match, distance = nearest_neighbor(point, dst)
            if distance <= max_correspondence_distance:
                pairs_src.append(point)
                pairs_dst.append(match)
                errors.append(distance * distance)
        fitness = len(pairs_src) / len(src)
        if len(pairs_src) < 3:
            break
        delta_r, delta_t = _rigid_fit(tuple(pairs_src), tuple(pairs_dst))
        transformed = tuple(_apply(p, delta_r, delta_t) for p in transformed)
        translation = tuple(sum(delta_r[i][j] * translation[j] for j in range(3)) + delta_t[i]
                            for i in range(3))
        rotation = tuple(tuple(sum(delta_r[i][k] * rotation[k][j] for k in range(3))
                               for j in range(3)) for i in range(3))
        rmse = math.sqrt(sum(errors) / len(errors))
        iterations = iteration
        if abs(previous_rmse - rmse) <= tolerance:
            break
        previous_rmse = rmse
    # Recompute residual after the final transform.
    final_errors = []
    for point in transformed:
        _, _, distance = nearest_neighbor(point, dst)
        if distance <= max_correspondence_distance:
            final_errors.append(distance * distance)
    fitness = len(final_errors) / len(src)
    rmse = math.sqrt(sum(final_errors) / len(final_errors)) if final_errors else math.inf
    return {
        "rotation": rotation,
        "translation": translation,
        "transformed_points": transformed,
        "rmse": rmse,
        "fitness": fitness,
        "iterations": iterations,
    }
