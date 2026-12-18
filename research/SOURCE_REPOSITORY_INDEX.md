# 开源算法来源仓库索引

> 这是第一轮 GitHub 仓库检索得到的研究来源清单，不代表已完整克隆源码、逐文件审查或验证其中全部算法。检索排序和结果会变化；本清单用于逐个建立审查记录。

## 算法总览与教学实现

| 仓库 | 研究用途 | 许可证核验状态 |
|---|---|---|
| https://github.com/krahets/hello-algo | 常见数据结构与算法分类、可视化和多语言实现 | 待核验；不复制代码 |
| https://github.com/keon/algorithms | Python 算法实现样本 | 待核验 |
| https://github.com/cp-algorithms/cp-algorithms | 图论、数论、字符串、数据结构、几何等算法文章与实现 | 待核验 |
| https://github.com/OmkarPathak/pygorithm | Python 算法实现集合 | 待核验 |
| https://github.com/itcharge/AlgoNote | 算法分类与讲解参考 | 待核验 |

## 数值计算、数学与科学计算

| 仓库 | 研究用途 | 许可证核验状态 |
|---|---|---|
| https://github.com/scipy/scipy | 线性代数、积分、优化、插值、FFT、统计 | 待核验 |
| https://github.com/numpy/numpy | 数组运算、数值计算、随机数与 FFT | 待核验 |
| https://github.com/sympy/sympy | 符号计算、代数与精确数学 | 待核验 |
| https://github.com/ssanderson/foundations-of-numerical-computing | 数值计算方法学习资料 | 待核验 |

## 图算法、图分析与网络算法

| 仓库 | 研究用途 | 许可证核验状态 |
|---|---|---|
| https://github.com/networkx/networkx | 图遍历、最短路径、连通性、网络分析 | 待核验 |
| https://github.com/Qiskit/rustworkx | Rust 图算法与高性能实现参考 | 待核验 |
| https://github.com/sknetwork-team/scikit-network | 图分析、聚类、排序与网络算法 | 待核验 |
| https://github.com/neo4j/graph-data-science | 图分析算法生产级实现与工程接口 | 待核验 |

## 优化、规划与运筹学

| 仓库 | 研究用途 | 许可证核验状态 |
|---|---|---|
| https://github.com/google/or-tools | 路由、约束规划、流与组合优化 | 已读取仓库 LICENSE，Apache-2.0 |
| https://github.com/ERGO-Code/HiGHS | 线性规划、混合整数规划、二次规划 | 待核验 |
| https://github.com/cvxpy/cvxpy | 凸优化建模与求解器接口 | 已读取仓库 LICENSE，Apache-2.0 |
| https://github.com/guofei9987/scikit-opt | 遗传、粒子群、模拟退火等优化算法 | 待核验 |
| https://github.com/stevengj/nlopt | 非线性优化算法集合 | 待核验 |
| https://github.com/thieu1995/mealpy | 元启发式、群体智能算法集合 | 已读取仓库 LICENSE，MIT |
| https://github.com/anyoptimization/pymoo | 多目标优化、进化算法、约束优化 | 待核验 |
| https://github.com/DEAP/deap | 进化计算框架 | 待核验 |

## 统计与机器学习

| 仓库 | 研究用途 | 许可证核验状态 |
|---|---|---|
| https://github.com/scikit-learn/scikit-learn | 分类、回归、聚类、降维、模型选择 | 待核验 |
| https://github.com/statsmodels/statsmodels | 统计模型、时序、假设检验 | 待核验 |
| https://github.com/microsoft/SynapseML | 分布式机器学习与算法工程 | 待核验 |
| https://github.com/rasbt/python-machine-learning-book | 机器学习算法讲解与实验 | 待核验 |

## 进化计算与群体智能

| 仓库 | 研究用途 | 许可证核验状态 |
|---|---|---|
| https://github.com/DEAP/deap | 遗传算法、遗传编程与进化计算 | 待核验 |
| https://github.com/geatpy-dev/geatpy | 进化算法与多目标优化 | 待核验 |
| https://github.com/MorvanZhou/Evolutionary-Algorithm | 进化算法示例与实验 | 待核验 |
| https://github.com/fcampelo/EC-Bestiary | 进化计算算法分类与资料 | 待核验 |

## 信息检索、压缩与数据结构

| 仓库 | 研究用途 | 许可证核验状态 |
|---|---|---|
| https://github.com/williamscott701/Information-Retrieval | 信息检索算法学习与实现 | 待核验 |
| https://github.com/mir-evaluation/mir_eval | 信息检索评估指标 | 待核验 |
| https://github.com/facebook/zstd | 无损压缩与熵编码工程实现 | 待核验 |
| https://github.com/google/zopfli | DEFLATE 压缩优化实现 | 待核验 |
| https://github.com/AllenDowney/ThinkDataStructures | 数据结构与算法参考 | 待核验 |

## 审查状态与复用规则

- “已读取 LICENSE”只表示读取了仓库根目录的 LICENSE 文件，不代表已完成依赖、子目录、第三方代码和专利条款审查。
- “待核验”的仓库不得直接复制源码；需要先核对默认分支对应版本的 LICENSE、版权声明和依赖许可证。
- 即使许可证允许复用，也优先借鉴数学思想并独立实现；如确需复用代码，必须保留许可证和版权声明。
- 研究仓库、教程仓库和生产级数值库的证据等级不同；教程代码不作为性能基线。
- 对每个实际候选算法建立 `research/reviews/<ALGORITHM>_REVIEW.md`，记录来源 URL、版本/commit、算法规格、测试、基准和结论。
