# 线性代数算法审查

## 范围
矩阵乘法与高斯消元：`src/vanthex_algorithm/algorithms/linear_algebra.py`。

参考资料：
- SciPy Linear Algebra：https://docs.scipy.org/doc/scipy/reference/linalg.html
- LAPACK Users' Guide：https://www.netlib.org/lapack/lug/

## 矩阵乘法
- 目标：计算 A(m×k)B(k×n)。
- 复杂度：O(mkn)，输出空间 O(mn)。
- 当前实现：i-k-j 循环次序；纯 Python 实现，无 BLAS/GPU 加速。
- 风险：浮点舍入与中间结果溢出；不同维度和空矩阵约定需清晰。
- 本轮修正：输入数值/矩形结构检查，检测乘加结果非有限。
- 结论：**保留为基础参考实现**；性能优化需与 NumPy/BLAS 后端在相同矩阵、dtype、硬件上比较。

## 高斯消元
- 目标：解方阵系统 Ax=b。
- 复杂度：O(n^3)，辅助空间 O(n^2)。
- 当前方法：部分主元选取（本轮升级为 scaled partial pivoting）。
- 发现：先前用全矩阵最大系数乘 tolerance 作为统一阈值，会错误拒绝行尺度差异很大的非奇异系统。
- 本轮修正：按行尺度选择主元，并以所选行尺度判定相对主元阈值；检查非有限中间结果。
- 重要限制：scaled pivoting 不是条件数估计器，也不能保证对病态系统得到高精度解。应计算残差并在未来增加条件数估计/迭代改进。
- 待补：残差范数、随机可控矩阵、Hilbert 病态矩阵、行列缩放、近奇异矩阵、与 LAPACK/SciPy 对照。
- 结论：**保留作为教学/基线求解器**；不宣称达到 LAPACK 级数值鲁棒性。

## 后续候选
LU 分解、Cholesky（需对称正定）、QR、SVD、共轭梯度（需对称正定）、GMRES。每种算法必须明确矩阵结构假设。