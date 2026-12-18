"""Time-aware 3-D scene entities and geometric relations."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .pointcloud import Point3D, _point3d


@dataclass(frozen=True)
class SpatialEntity:
    """A tracked 3-D entity state; values are supplied by perception systems.

    Orientation is a unit quaternion in (w, x, y, z) order. Dimensions are
    axis-aligned extents in the same world units as position.
    """
    entity_id: str
    position: Point3D
    dimensions: Point3D
    velocity: Point3D = (0.0, 0.0, 0.0)
    orientation: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    timestamp: float = 0.0
    confidence: float = 1.0
    label: str = "unknown"

    def __post_init__(self) -> None:
        if not self.entity_id:
            raise ValueError("entity_id must not be empty")
        object.__setattr__(self, "position", _point3d(self.position))
        object.__setattr__(self, "dimensions", _point3d(self.dimensions))
        object.__setattr__(self, "velocity", _point3d(self.velocity))
        if any(v < 0 for v in self.dimensions):
            raise ValueError("dimensions must be non-negative")
        if len(self.orientation) != 4 or not all(math.isfinite(float(v)) for v in self.orientation):
            raise ValueError("orientation must be a finite quaternion")
        norm = math.sqrt(sum(float(v) ** 2 for v in self.orientation))
        if norm <= 1e-12:
            raise ValueError("orientation quaternion must be non-zero")
        object.__setattr__(self, "orientation",
                           tuple(float(v) / norm for v in self.orientation))
        if not math.isfinite(self.timestamp):
            raise ValueError("timestamp must be finite")
        if not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be in [0, 1]")

    def predict(self, timestamp: float) -> "SpatialEntity":
        """Constant-velocity prediction; no acceleration or occlusion model."""
        t = float(timestamp)
        if not math.isfinite(t) or t < self.timestamp:
            raise ValueError("prediction timestamp must be finite and non-decreasing")
        dt = t - self.timestamp
        position = tuple(self.position[i] + self.velocity[i] * dt for i in range(3))
        return SpatialEntity(self.entity_id, position, self.dimensions, self.velocity,
                             self.orientation, t, self.confidence, self.label)

    def distance_to(self, other: "SpatialEntity") -> float:
        return math.sqrt(sum((self.position[i] - other.position[i]) ** 2 for i in range(3)))

    def aabb_overlaps(self, other: "SpatialEntity") -> bool:
        return all(abs(self.position[i] - other.position[i]) <=
                   (self.dimensions[i] + other.dimensions[i]) / 2 for i in range(3))

    def relative_position(self, other: "SpatialEntity") -> Point3D:
        return tuple(other.position[i] - self.position[i] for i in range(3))  # type: ignore[return-value]


def pairwise_spatial_relations(entities: Sequence[SpatialEntity],
                               near_distance: float = 1.0) -> tuple[dict[str, object], ...]:
    """Build deterministic pairwise distance, proximity and overlap relations."""
    threshold = float(near_distance)
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("near_distance must be finite and non-negative")
    ordered = sorted(entities, key=lambda entity: entity.entity_id)
    if len({entity.entity_id for entity in ordered}) != len(ordered):
        raise ValueError("entity_id values must be unique")
    relations = []
    for index, first in enumerate(ordered):
        for second in ordered[index + 1:]:
            distance = first.distance_to(second)
            relations.append({
                "source": first.entity_id,
                "target": second.entity_id,
                "distance": distance,
                "near": distance <= threshold,
                "overlap": first.aabb_overlaps(second),
                "relative_position": first.relative_position(second),
            })
    return tuple(relations)
