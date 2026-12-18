import math
from collections.abc import Sequence

Matrix = Sequence[Sequence[float]]


def _as_finite_matrix(matrix: Matrix, name: str) -> list[list[float]]:
    if not matrix or not matrix[0]:
        raise ValueError(f"{name}矩阵不能为空")
    width = len(matrix[0])
    if any(len(row) != width for row in matrix):
        raise ValueError(f"{name}矩阵行长度不一致")
    try:
        result = [[float(value) for value in row] for row in matrix]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("矩阵元素必须为数值") from exc
    if not all(math.isfinite(value) for row in result for value in row):
        raise ValueError("矩阵元素必须为有限数")
    return result


def matrix_multiply(a: Matrix, b: Matrix) -> list[list[float]]:
    """Multiply rectangular matrices with an i-k-j loop order."""
    left = _as_finite_matrix(a, "左")
    right = _as_finite_matrix(b, "右")
    if len(left[0]) != len(right):
        raise ValueError("矩阵维度不匹配")
    rows, inner, cols = len(left), len(right), len(right[0])
    result = [[0.0] * cols for _ in range(rows)]
    for i in range(rows):
        for k in range(inner):
            value = left[i][k]
            for j in range(cols):
                result[i][j] += value * right[k][j]
                if not math.isfinite(result[i][j]):
                    raise ArithmeticError("矩阵乘法产生非有限结果")
    return result


def solve_linear_system(
    a: Matrix, b: Sequence[float], *, tolerance: float = 1e-12
) -> list[float]:
    """Solve Ax=b by Gaussian elimination with scaled partial pivoting.

    Pivot acceptance is relative to the selected row scale. This avoids
    rejecting a nonsingular diagonal system solely because its rows use
    different units or magnitudes. It is not a condition-number estimator.
    """
    matrix = _as_finite_matrix(a, "系数")
    n = len(matrix)
    if len(matrix[0]) != n or len(b) != n:
        raise ValueError("需要非空方阵，且 b 的长度必须匹配")
    if tolerance <= 0 or not math.isfinite(tolerance):
        raise ValueError("tolerance 必须为有限正数")
    try:
        rhs = [float(value) for value in b]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("右端向量必须为数值") from exc
    if not all(math.isfinite(value) for value in rhs):
        raise ValueError("右端向量必须为有限数")

    row_scales = [max(abs(value) for value in row) for row in matrix]
    if any(scale == 0 for scale in row_scales):
        raise ValueError("矩阵含全零行，系统奇异")
    aug = [row[:] + [value] for row, value in zip(matrix, rhs)]

    for col in range(n):
        pivot = max(
            range(col, n),
            key=lambda row: abs(aug[row][col]) / row_scales[row],
        )
        if abs(aug[pivot][col]) <= tolerance * row_scales[pivot]:
            raise ValueError("矩阵奇异或数值上接近奇异")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        row_scales[col], row_scales[pivot] = row_scales[pivot], row_scales[col]
        pivot_value = aug[col][col]
        for row in range(col + 1, n):
            factor = aug[row][col] / pivot_value
            aug[row][col] = 0.0
            for j in range(col + 1, n + 1):
                aug[row][j] -= factor * aug[col][j]
                if not math.isfinite(aug[row][j]):
                    raise ArithmeticError("高斯消元产生非有限中间结果")

    solution = [0.0] * n
    for row in range(n - 1, -1, -1):
        residual = aug[row][n] - sum(
            aug[row][j] * solution[j] for j in range(row + 1, n)
        )
        solution[row] = residual / aug[row][row]
    if not all(math.isfinite(value) for value in solution):
        raise ArithmeticError("线性方程求解产生非有限结果")
    return solution
