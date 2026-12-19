"""Rigid-body transforms for right-handed 3D coordinate frames.

Convention: column vectors, p_target = R_target_source @ p_source + t_target_source.
Composition self.compose(other) means apply other first, then self.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from collections.abc import Sequence

Matrix3 = tuple[tuple[float, float, float], ...]
Vector3 = tuple[float, float, float]

def _vector3(values: Sequence[float], name: str) -> Vector3:
    if len(values) != 3:
        raise ValueError(f"{name} must contain exactly three values")
    result = tuple(float(value) for value in values)
    if not all(math.isfinite(value) for value in result):
        raise ValueError(f"{name} values must be finite")
    return result  # type: ignore[return-value]

def _rotation3(values: Sequence[Sequence[float]], tolerance: float) -> Matrix3:
    if len(values) != 3 or any(len(row) != 3 for row in values):
        raise ValueError("rotation must be a 3x3 matrix")
    rows = tuple(tuple(float(value) for value in row) for row in values)
    if not all(math.isfinite(value) for row in rows for value in row):
        raise ValueError("rotation values must be finite")
    for i in range(3):
        for j in range(3):
            dot = math.fsum(rows[k][i] * rows[k][j] for k in range(3))
            if abs(dot - (1.0 if i == j else 0.0)) > tolerance:
                raise ValueError("rotation must be orthonormal")
    determinant = (
        rows[0][0] * (rows[1][1]*rows[2][2] - rows[1][2]*rows[2][1])
        - rows[0][1] * (rows[1][0]*rows[2][2] - rows[1][2]*rows[2][0])
        + rows[0][2] * (rows[1][0]*rows[2][1] - rows[1][1]*rows[2][0])
    )
    if abs(determinant - 1.0) > tolerance:
        raise ValueError("rotation must be proper (determinant +1)")
    return rows

def _matmul3(a: Matrix3, b: Matrix3) -> Matrix3:
    return tuple(tuple(math.fsum(a[i][k]*b[k][j] for k in range(3))
                       for j in range(3)) for i in range(3))

def _matvec3(matrix: Matrix3, vector: Vector3) -> Vector3:
    return tuple(math.fsum(matrix[i][j]*vector[j] for j in range(3))
                 for i in range(3))  # type: ignore[return-value]

@dataclass(frozen=True)
class RigidTransform3D:
    """Validated SE(3) transform with explicit source/target frame labels."""
    rotation: Matrix3
    translation: Vector3
    source_frame: str = "source"
    target_frame: str = "target"

    def __post_init__(self) -> None:
        object.__setattr__(self, "rotation", _rotation3(self.rotation, 1e-7))
        object.__setattr__(self, "translation", _vector3(self.translation, "translation"))
        if not isinstance(self.source_frame, str) or not self.source_frame:
            raise ValueError("source_frame must be a non-empty string")
        if not isinstance(self.target_frame, str) or not self.target_frame:
            raise ValueError("target_frame must be a non-empty string")

    @classmethod
    def identity(cls, frame: str = "world") -> "RigidTransform3D":
        return cls(((1.,0.,0.),(0.,1.,0.),(0.,0.,1.)), (0.,0.,0.), frame, frame)

    @classmethod
    def from_matrix4(cls, matrix: Sequence[Sequence[float]], *,
                     source_frame: str = "source", target_frame: str = "target",
                     tolerance: float = 1e-7) -> "RigidTransform3D":
        if len(matrix) != 4 or any(len(row) != 4 for row in matrix):
            raise ValueError("homogeneous transform must be 4x4")
        values = tuple(tuple(float(v) for v in row) for row in matrix)
        if not all(math.isfinite(v) for row in values for v in row):
            raise ValueError("matrix values must be finite")
        if any(abs(values[3][i]-v) > tolerance
               for i,v in enumerate((0.,0.,0.,1.))):
            raise ValueError("invalid homogeneous bottom row")
        return cls(tuple(row[:3] for row in values[:3]),
                   tuple(values[i][3] for i in range(3)),
                   source_frame, target_frame)  # type: ignore[arg-type]

    def to_matrix4(self) -> tuple[tuple[float, float, float, float], ...]:
        return tuple(self.rotation[i] + (self.translation[i],)
                     for i in range(3)) + ((0.,0.,0.,1.),)

    def apply(self, point: Sequence[float]) -> Vector3:
        rotated = _matvec3(self.rotation, _vector3(point, "point"))
        return tuple(rotated[i]+self.translation[i] for i in range(3))  # type: ignore[return-value]

    def apply_many(self, points: Sequence[Sequence[float]]) -> list[Vector3]:
        return [self.apply(point) for point in points]

    def inverse(self) -> "RigidTransform3D":
        rotation_t = tuple(tuple(self.rotation[j][i] for j in range(3))
                           for i in range(3))
        translation = _matvec3(rotation_t, tuple(-v for v in self.translation))
        return RigidTransform3D(rotation_t, translation,
                                self.target_frame, self.source_frame)

    def compose(self, other: "RigidTransform3D") -> "RigidTransform3D":
        """Return self @ other: apply other first; frames must connect."""
        if other.target_frame != self.source_frame:
            raise ValueError(f"frame mismatch: {other.target_frame!r} != {self.source_frame!r}")
        rotation = _matmul3(self.rotation, other.rotation)
        moved = _matvec3(self.rotation, other.translation)
        translation = tuple(moved[i]+self.translation[i] for i in range(3))
        return RigidTransform3D(rotation, translation,
                                other.source_frame, self.target_frame)
