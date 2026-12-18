import math
from collections.abc import Sequence

Matrix = Sequence[Sequence[float]]

def matrix_multiply(a: Matrix, b: Matrix) -> list[list[float]]:
    """Multiply two rectangular matrices using the i-k-j loop order."""
    if not a or not b or not a[0] or not b[0]:
        raise ValueError("矩阵不能为空")
    if any(len(row) != len(a[0]) for row in a):
        raise ValueError("左矩阵行长度不一致")
    if any(len(row) != len(b[0]) for row in b):
        raise ValueError("右矩阵行长度不一致")
    if len(a[0]) != len(b):
        raise ValueError("矩阵维度不匹配")
    rows, inner, cols = len(a), len(b), len(b[0])
    result = [[0.0] * cols for _ in range(rows)]
    for i in range(rows):
        for k in range(inner):
            value = float(a[i][k])
            for j in range(cols):
                result[i][j] += value * float(b[k][j])
    return result

def solve_linear_system(a: Matrix, b: Sequence[float], *, tolerance: float = 1e-12) -> list[float]:
    """Solve Ax=b by Gaussian elimination with partial pivoting."""
    n = len(a)
    if n == 0 or len(b) != n or any(len(row) != n for row in a):
        raise ValueError("需要非空方阵，且 b 的长度必须匹配")
    if tolerance <= 0 or not math.isfinite(tolerance):
        raise ValueError("tolerance 必须为有限正数")
    aug = [[float(v) for v in row] + [float(rhs)] for row, rhs in zip(a, b)]
    if not all(math.isfinite(v) for row in aug for v in row):
        raise ValueError("输入必须为有限数")
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) <= tolerance:
            raise ValueError("矩阵奇异或数值上接近奇异")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        pivot_value = aug[col][col]
        for row in range(col + 1, n):
            factor = aug[row][col] / pivot_value
            aug[row][col] = 0.0
            for j in range(col + 1, n + 1):
                aug[row][j] -= factor * aug[col][j]
    solution = [0.0] * n
    for row in range(n - 1, -1, -1):
        residual = aug[row][n] - sum(aug[row][j] * solution[j] for j in range(row + 1, n))
        solution[row] = residual / aug[row][row]
    return solution
