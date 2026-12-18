# VANTHEX 算法收集总目录（审查分支）

> 状态：候选清单，不代表已经实现、验证或适合合并。算法集合持续扩展；不存在一次性穷尽全球所有算法的可靠方法。



## 扩展算法图谱

已新增跨领域候选算法清单，覆盖主流算法、小众算法、专业算法及参考项目：

- [全领域算法图谱（扩展收集批次）](EXPANDED_ALGORITHM_ATLAS.md)

该图谱中的候选项不等于已实现或已验证；后续按优先级逐项审查、独立实现和基准测试。

## 审查状态定义

- **待收集**：只记录算法名称/领域，尚未核对权威来源。
- **待审查**：已找到来源，尚未完成数学与实现审查。
- **审查中**：正在核对定义、复杂度、数值性质、许可证和实现。
- **可实现**：已明确规格，准备独立实现或适配。
- **已验证**：正确性、边界、随机复现及基准已完成。
- **暂缓/淘汰**：不符合目标、重复、证据不足或许可不合适。

## A. 数学与数值计算

| 算法族 | 候选算法 | 关键检查 | 状态 |
|---|---|---|---|
| 基础线性代数 | 向量运算、矩阵乘法、转置、范数、内积 | 维度、溢出、浮点误差 | 待审查 |
| 线性方程 | Gaussian elimination、LU、Cholesky、QR | 主元、条件数、残差、奇异性 | 待审查 |
| 矩阵分解 | SVD、特征值/特征向量、Schur | 收敛、稳定性、复杂度 | 待收集 |
| 迭代线性求解 | Jacobi、Gauss-Seidel、SOR、CG、GMRES、BiCGSTAB | 收敛条件、预条件器 | 待收集 |
| 非线性求根 | 二分、Newton、Secant、Brent、固定点迭代 | 区间保证、导数、收敛阶 | 待收集 |
| 数值积分 | 梯形、Simpson、Romberg、Gauss quadrature、Monte Carlo | 误差估计、积分维度 | 待收集 |
| 微分方程 | Euler、RK2/RK4、Dormand-Prince、BDF | 稳定域、刚性、局部误差 | 待收集 |
| 插值近似 | Lagrange、Newton、样条、Chebyshev、最小二乘 | Runge 现象、外推风险 | 待收集 |
| 变换与信号 | DFT、FFT、STFT、小波变换、卷积 | 归一化、边界、复杂度 | 待收集 |
| 特殊函数 | Gamma、Bessel、Airy、误差函数 | 精度区间、渐近展开 | 待收集 |

## B. 图论、搜索与组合算法

| 算法族 | 候选算法 | 关键检查 | 状态 |
|---|---|---|---|
| 图遍历 | BFS、DFS、迭代加深 | 有向/无向、多重边、自环 | 已有基线/待强化 |
| 最短路径 | Dijkstra、0-1 BFS、Bellman-Ford、Floyd-Warshall、Johnson | 负权、负环、溢出 | 已有部分基线 |
| 启发式搜索 | A*、IDA*、双向搜索、Beam Search | admissible/consistent heuristic | 已有 A* 基线 |
| 连通性 | Union-Find、Tarjan SCC、Kosaraju、桥与割点 | 动态图、递归深度 | 待收集 |
| 生成树 | Kruskal、Prim、Boruvka | 权重相同、断连图 | 待收集 |
| 流与匹配 | Ford-Fulkerson、Edmonds-Karp、Dinic、Hopcroft-Karp | 容量、残量图、复杂度 | 待收集 |
| 排序与选择 | QuickSort、MergeSort、HeapSort、Introsort、Quickselect | 稳定性、最坏情况 | 待收集 |
| 字符串 | KMP、Z、Boyer-Moore、Rabin-Karp、Aho-Corasick、Suffix Array | Unicode、哈希碰撞 | 待收集 |
| 组合搜索 | 回溯、分支限界、动态规划、Meet-in-the-middle | 状态空间、剪枝正确性 | 待收集 |
| 数据结构 | Heap、Trie、Segment Tree、Fenwick、B-tree、Bloom Filter | 不变量、并发、安全边界 | 待收集 |

## C. 优化算法

| 算法族 | 候选算法 | 关键检查 | 状态 |
|---|---|---|---|
| 一阶梯度 | SGD、Momentum、Nesterov、AdaGrad、RMSProp、Adam、AdamW | 步长、偏差修正、收敛假设 | 已有 GD 基线/待审查 |
| 二阶/近似二阶 | Newton、BFGS、L-BFGS、SR1、Trust Region | Hessian、正定性、线搜索 | 待收集 |
| 约束优化 | Projected Gradient、Penalty、Augmented Lagrangian、Interior Point | 可行性、KKT 条件 | 待收集 |
| 凸优化 | Gradient/Proximal、ADMM、Coordinate Descent | 凸性、停止条件 | 待收集 |
| 黑盒优化 | Nelder-Mead、Powell、CMA-ES、Bayesian Optimization | 评价预算、噪声、尺度 | 待收集 |
| 元启发式 | Simulated Annealing、Tabu、ILS、VNS、GRASP | 随机种子、邻域、停止条件 | 已有 SA 基线/待审查 |
| 多目标优化 | Pareto ranking、NSGA-II/III、SPEA2、MOEA/D | Pareto 正确性、多样性指标 | 已有 Pareto 基线/待审查 |
| 组合优化 | SAT/SMT、CP-SAT、MIP、VRP、Knapsack | 精确性、松弛界、可行解 | 待收集 |

## D. 进化与群体智能

遗传算法（GA）、遗传编程（GP）、差分进化（DE）、粒子群（PSO）、蚁群（ACO）、人工蜂群（ABC）、灰狼优化（GWO）、鲸鱼优化（WOA）、蝙蝠算法、萤火虫算法、CMA-ES、Memetic Algorithm、协方差自适应与混合搜索。

检查重点：原始论文定义、参数敏感性、边界处理、种群多样性、收敛曲线、跨基准函数统计。不能仅凭算法名称或单次最优结果判定优劣。

## E. 概率、统计与随机算法

- 随机数：PRNG、PCG、Xoshiro、Sobol、Halton。
- 概率分布：逆变换采样、拒绝采样、Alias Method、MCMC。
- 贝叶斯：Bayes Rule、Naive Bayes、Bayesian Updating、Gibbs、Metropolis-Hastings、HMC。
- 参数估计：MLE、MAP、EM、Bootstrap、Jackknife。
- 统计检验：t-test、Mann-Whitney、KS、Permutation Test、多重检验校正。
- 时序：AR、ARIMA、Kalman Filter、Particle Filter、HMM。
- 评估：置信区间、校准误差、偏差-方差、稳健统计。

检查重点：分布假设、随机源质量、采样偏差、收敛诊断、统计显著性与效应量。

## F. 机器学习基础算法

- 回归：线性、Ridge、Lasso、Elastic Net、Polynomial。
- 分类：Logistic Regression、Perceptron、SVM、Naive Bayes、Decision Tree。
- 集成：Random Forest、Extra Trees、AdaBoost、Gradient Boosting、XGBoost 类方法。
- 聚类：K-means、MiniBatch K-means、DBSCAN、OPTICS、Hierarchical、Gaussian Mixture。
- 降维：PCA、Kernel PCA、ICA、NMF、t-SNE、UMAP。
- 近邻：KNN、Ball Tree、KD-tree、LSH。
- 学习范式：Online Learning、Semi-supervised、Active Learning、Metric Learning。

检查重点：数据泄漏、训练/验证分离、类别不平衡、可解释性、复杂度和泛化误差。

## G. 信息论、编码、压缩与检索

- 信息论：Entropy、Cross Entropy、KL、JS、Mutual Information。
- 编码：Huffman、Arithmetic Coding、Range Coding、ANS/FSE。
- 压缩：LZ77/LZ78/LZW、DEFLATE、LZ4、Zstandard。
- 哈希：MurmurHash、xxHash、SipHash、SHA 系列（区分密码学哈希与非密码学哈希）。
- 检索：TF-IDF、BM25、倒排索引、向量近邻、Reranking。
- 相似度：Jaccard、MinHash、SimHash、编辑距离、余弦相似度。

检查重点：无损/有损边界、碰撞概率、抗攻击属性、压缩率/吞吐量/内存的三方权衡。

## H. 计算几何与空间算法

Convex Hull（Graham/Monotone Chain）、Closest Pair、Line Sweep、Voronoi、Delaunay、R-tree、KD-tree、R*-tree、空间哈希、射线求交、区间树。

检查重点：浮点几何谓词、共线/共圆退化输入、精确谓词与鲁棒性。

## I. 并行、分布式与流式算法

Parallel Reduction、Prefix Sum、MapReduce、Work Stealing、并行图遍历、并行排序、分布式一致性/共识相关基础算法、Reservoir Sampling、Count-Min Sketch、HyperLogLog、流式去重与窗口统计。

检查重点：确定性、竞争条件、通信成本、容错语义、内存上界和近似误差。

## J. 密码学与安全基础（独立隔离审查）

AES、ChaCha20、RSA、ECC、SHA-2/3、HMAC、HKDF、Argon2、PBKDF2、签名与密钥交换协议。

此类算法不自行发明生产密码协议。优先使用经过公开审计的成熟实现；研究实现必须标注非生产用途，重点审查侧信道、随机数、密钥管理和协议组合风险。

## 首批参考开源项目

| 项目 | 研究方向 | 初步用途 | 来源 |
|---|---|---|---|
| SciPy | 数值、积分、优化、插值、FFT、统计、图算法 | 数值方法总参考 | https://github.com/scipy/scipy |
| NumPy | 数组、矩阵、随机数、FFT | 数值数据结构与底层实现参考 | https://github.com/numpy/numpy |
| NetworkX | 图论、网络分析 | 图算法规格与边界参考 | https://github.com/networkx/networkx |
| rustworkx | Rust 实现的高性能图算法 | 性能后端参考 | https://github.com/Qiskit/rustworkx |
| scikit-learn | 分类、回归、聚类、降维 | ML 经典算法参考 | https://github.com/scikit-learn/scikit-learn |
| OR-Tools | 路由、流、整数规划、约束规划 | 组合优化参考 | https://github.com/google/or-tools |
| HiGHS | LP/MIP/QP 求解 | 数学规划参考 | https://github.com/ERGO-Code/HiGHS |
| CVXPY | 凸优化建模 | 凸优化建模与求解器接口参考 | https://github.com/cvxpy/cvxpy |
| MEALPY | 元启发式算法集合 | 群体智能候选收集 | https://github.com/thieu1995/mealpy |
| pymoo | NSGA、MOEA/D、GA、DE、CMA-ES、PSO | 多目标与进化算法 | https://github.com/anyoptimization/pymoo |
| moptipy | 元启发式与实验框架 | 可复现实验设计 | https://github.com/thomasWeise/moptipy |
| statsmodels | 统计模型、时序、检验 | 统计方法参考 | https://github.com/statsmodels/statsmodels |
| SymPy | 符号计算、代数算法 | 精确数学与符号算法参考 | https://github.com/sympy/sympy |
| zstd | 熵编码与压缩 | 压缩算法研究 | https://github.com/meta/zstd |
| lz4 | 快速无损压缩 | 压缩速度/比率权衡 | https://github.com/lz4/lz4 |

## 下一步执行顺序

1. 逐个参考项目核对仓库活跃度、许可证、论文/文档、依赖与适用边界。
2. 每一算法拆成独立审查卡：定义、伪代码、复杂度、数值稳定性、失败模式、测试向量、许可证、基准。
3. 先审查本仓库已存在的算法，建立基线；再选择最值得实现的候选。
4. 新实现只写入本分支；完成测试和基准后才提出合并建议。
5. 不从参考项目整库复制源码，不把依赖和算法本身混为一谈。

## 当前仓库已有算法

BFS、Dijkstra、A*、矩阵乘法、高斯消元、梯度下降、模拟退火、Pareto 前沿、拓扑排序、BM25、Min-Max、Softmax、加权排序、偏好权重更新。

以上“已有”只表示当前项目有实现；每个算法仍需按本目录标准逐项审查。


## 第一批源码审查状态（2026-12-18）

| 算法 | 当前决定 | 已完成 | 未完成 |
|---|---|---|---|
| BFS | 保留 | 第一轮复杂度/实现审查 | 随机图差分、边界测试 |
| Dijkstra | 保留 | 全图边权校验、溢出检查、路径审查 | 独立差分与基准 |
| A* | 保留 | 边权/启发值校验、溢出检查、契约说明 | 可采纳启发式差分测试 |
| 矩阵乘法 | 保留为纯 Python 基线 | 维度/有限值/溢出检查 | 与 BLAS 对照基准 |
| 高斯消元 | 保留为基础求解器 | scaled partial pivoting、数值边界审查 | 残差、病态矩阵与 LAPACK 对照 |
| Min-Max | 保留 | 极端范围缩放处理 | 次正规数/误差测试 |
| Softmax | 保留 | 先平移后温度缩放 | log-softmax 与极端温度测试 |
| BM25 | 保留 | 参数/ID 校验、可注入 tokenizer、倒排 postings | 中文分词、差分与大语料基准 |
| 拓扑排序 | 保留 | Kahn 算法复杂度与排序契约审查 | 重复依赖/全局字典序契约 |
| 加权排序 | 保留 | 有限数校验、唯一 ID、非校准 confidence 说明 | 大规模 top-k 基准 |
| 成对偏好更新 | 保留为轻量基线 | 溢出检查、稳定 sigmoid、确定性键序 | 多样本训练与泛化评估 |

**注意：**“保留”表示目前没有足够理由淘汰算法思想，不等于生产级验收通过。所有尚未完成的差分测试和基准均保持未验证状态。


## 第二批新增图算法（2026-12-18）

| 算法 | 实现文件 | 用途 | 验证状态 |
|---|---|---|---|
| DFS | `algorithms/graph.py` | 图遍历/找到一条路径 | 等待 CI |
| Bellman-Ford | `algorithms/graph.py` | 可处理负边权的单源最短路径 | 等待 CI |
| Floyd-Warshall | `algorithms/graph.py` | 全点对最短距离；小图差分参考 | 等待 CI |
| Union-Find | `algorithms/graph.py` | 不相交集合/连通性 | 等待 CI |

以上实现为独立编写的候选基线，不是从外部仓库复制来的完整代码。性能基准尚未完成。
