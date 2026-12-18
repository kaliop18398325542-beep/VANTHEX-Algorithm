# VANTHEX 算法唯一登记表

> 统计分支：`algorithm-harvest/research-2026-12`  
> 统计日期：2026-12-18  
> 本表区分“仓库已有实现”和“外部研究候选”。同一算法的不同名称、实现版本或应用场景不重复计数。

## 1. 当前可确认数量

| 口径 | 数量 | 说明 |
|---|---:|---|
| 仓库已有独立实现 | **18** | 下表 A-001 至 A-018；以当前源码树为准 |
| 完成专项源码审查的外部项目/方法 | **约 9 组** | 项目级审查不等于每个项目只含一个算法，也不等于已复现 |
| 外部候选算法 | **未做完全去重** | 分散在算法图谱、厂商和社区收集文档中，不发布虚假的精确总数 |
| 新增外部算法独立复现并通过专项基准 | **0 项可确认** | 当前没有证据支持将研究候选计入已验证实现 |

## 2. 唯一算法登记

| ID | 标准名称 | 中文/别名 | 所属模块/文件 | 当前状态 |
|---|---|---|---|---|
| A-001 | Breadth-First Search (BFS) | 广度优先搜索 | `algorithms/search.py` | 已实现；待补随机图差分与边界测试 |
| A-002 | Depth-First Search (DFS) | 深度优先搜索 | `algorithms/graph.py` | 已实现；待 CI/差分验证 |
| A-003 | Dijkstra | Dijkstra 单源最短路径 | `algorithms/search.py` | 已实现；已有输入校验，待独立差分与基准 |
| A-004 | A* Search | A* 启发式搜索 | `algorithms/search.py` | 已实现；待可采纳启发式差分测试 |
| A-005 | Bellman-Ford | Bellman-Ford 最短路径 | `algorithms/graph.py` | 已实现；待 CI/差分验证 |
| A-006 | Floyd-Warshall | Floyd-Warshall 全点对最短路径 | `algorithms/graph.py` | 已实现；待 CI/差分验证 |
| A-007 | Disjoint Set Union (DSU) | Union-Find / 并查集 | `algorithms/graph.py` | 已实现；待 CI/差分验证 |
| A-008 | Matrix Multiplication | 矩阵乘法 | `algorithms/linear_algebra.py` | 已实现；纯 Python 基线，待 BLAS 对照 |
| A-009 | Gaussian Elimination | 高斯消元（带主元策略） | `algorithms/linear_algebra.py` | 已实现；待残差/病态矩阵对照 |
| A-010 | Gradient Descent | 梯度下降 | `algorithms/optimization.py` | 已实现；待收敛与数值边界测试 |
| A-011 | Simulated Annealing | 模拟退火 | `algorithms/optimization.py` | 已实现；待固定种子、多实例基准 |
| A-012 | Pareto Frontier | Pareto 前沿筛选 | `algorithms/optimization.py` | 已实现；待多目标差分测试 |
| A-013 | Topological Sort (Kahn) | 拓扑排序 | `algorithms/planning.py` | 已实现；待重复依赖与字典序契约测试 |
| A-014 | BM25 | Okapi BM25 检索评分 | `algorithms/retrieval.py` | 已实现；待中文分词/大语料基准 |
| A-015 | Min-Max Scaling | 最小-最大归一化 | `algorithms/scoring.py` | 已实现；待极端浮点误差测试 |
| A-016 | Softmax | Softmax 归一化 | `algorithms/scoring.py` | 已实现；待 log-softmax/极端温度测试 |
| A-017 | Weighted Linear Ranking | 线性加权排序 | `algorithms/ranking.py` | 已实现；待大规模 top-k 基准 |
| A-018 | Pairwise Preference Weight Update | 成对偏好权重更新 | `algorithms/adaptation.py` | 已实现；轻量基线，待多样本泛化评估 |

## 3. 不计入 18 项的内容

以下内容必须单独登记，不能混入“已实现算法数”：

1. **算法家族或目录名称**：例如机器学习、图算法、进化算法，不是单一算法。
2. **框架与工程系统**：例如 vLLM、StepTronOSS、MLX、Faiss、DeepSpeed；它们可能包含多种算法、算子和调度机制。
3. **论文/方法候选**：仅发现论文或 README 时，状态为候选或文献审查。
4. **模型架构与权重**：例如 Mamba、RWKV、Grok-1、MoE；架构、模型实现和权重需分开登记。
5. **同一算法的别名**：例如 Union-Find 与 Disjoint Set Union 只计一次；Min-Max 与 Min-Max Scaling 只计一次。
6. **一个项目中的多种算法**：只有逐个确认数学定义和独立实现后，才分别建立 ID。

## 4. 外部研究状态枚举

| 状态 | 进入条件 |
|---|---|
| DISCOVERED | 找到公开来源，尚未审查 |
| DOC_REVIEWED | 已读论文/官方文档/README，尚未深入源码 |
| SOURCE_REVIEWED_PARTIAL | 固定 commit 并审查了指定文件，范围不完整 |
| SOURCE_REVIEWED | 核心实现与关键依赖已审查 |
| REPRODUCED | 独立实现或复现，测试可重复 |
| BENCHMARKED | 在明确硬件、数据、参数和基线下完成对照 |
| ADOPTED | 通过正确性、性能、许可和集成审查后正式采用 |
| REJECTED / DEFERRED | 证据不足、重复、性能不佳或许可/维护风险不可接受 |

## 5. 计数规则

- 以“一个可独立描述输入、输出和核心计算步骤的算法”为基本计数单位。
- 同一算法的 CPU/GPU 版本、不同语言实现、不同优化 kernel 不重复计数；可作为实现变体登记。
- 一个复合系统只有在内部子算法被单独识别、规格清晰时，才拆成多个条目。
- 只有源代码树中存在实现，才计入“仓库已有实现”；只有测试实际执行并通过，才计入“测试通过”。
- 文档中提到、引用或计划实现的算法，不计入已实现数。
- 后续新增算法必须分配新的 A-编号；淘汰条目保留编号，不复用。

## 6. 后续维护

每次新增/删除/重命名实现时，同步更新本表、`research/ALGORITHM_CATALOG.md` 和 `research/REVIEW_PROGRESS.md`。候选研究池另行维护，完成去重前不公布未经核验的总量。


## 7. 0.5.0 接入与服务器算法实现登记

> 本节对应实现分支 `algorithm-implementation/integration-server-2026-12`。代码已提交并配置 CI；在取得实际 Actions 结果前，不标记为测试通过或正式采用。

| ID | 标准名称 | 主要用途 | 实现路径 | 当前状态 |
|---|---|---|---|---|
| A-019 | Exponential Backoff with Jitter | 失败重试退避与抖动 | `src/vanthex_algorithm/integration/retry.py` | 已实现；CI 待确认 |
| A-020 | Token Bucket | 令牌桶限流 | `src/vanthex_algorithm/integration/rate_limit.py` | 已实现；CI 待确认 |
| A-021 | Generic Cell Rate Algorithm (GCRA) | 基于理论到达时间的限流 | `src/vanthex_algorithm/integration/rate_limit.py` | 已实现；CI 待确认 |
| A-022 | Round Robin | 轮询负载分配 | `src/vanthex_algorithm/server/load_balancing.py` | 已实现；CI 待确认 |
| A-023 | Smooth Weighted Round Robin | 平滑加权轮询 | `src/vanthex_algorithm/server/load_balancing.py` | 已实现；CI 待确认 |
| A-024 | Power of Two Choices | 双随机候选的低负载选择 | `src/vanthex_algorithm/server/load_balancing.py` | 已实现；CI 待确认 |
| A-025 | EWMA Latency Selection | 指数滑动平均延迟选路 | `src/vanthex_algorithm/server/load_balancing.py` | 已实现；CI 待确认 |
| A-026 | Consistent Hashing | 稳定键路由与分片 | `src/vanthex_algorithm/server/load_balancing.py` | 已实现；CI 待确认 |
| A-027 | LRU Cache | 最近最少使用缓存淘汰 | `src/vanthex_algorithm/server/cache.py` | 已实现；CI 待确认 |

### 工程机制（不额外计入算法总数）

- Retry Budget：重试预算，限制重试放大。
- Circuit Breaker：断路器状态机，保护故障依赖。
- IdempotencyStore：进程内幂等结果复用与并发请求合并；非持久化、非分布式实现。

**新口径：** 代码树包含 18 个原有算法与 9 个新增独立算法实现，即 27 个可登记算法；另有 3 个接入/可靠性工程机制。27 项是代码登记数，不等于 27 项已通过 CI、benchmark 或生产验收。


## 8. VXF 原生算法候选（0.6.0 实验分支）

| ID | 标准名称 | 主要机制 | 实现路径 | 当前状态 |
|---|---|---|---|---|
| A-028 | VANTHEX Adaptive Fusion (VXF) v0.1 | 多指标融合评分、SLA 乘法权重反馈、置信探索奖励、路由切换滞回 | `src/vanthex_algorithm/server/vxf.py` | 已实现原型；待 CI、差分和压力基准 |

**创新性口径：** VXF 是 VANTHEX 自主提出并实现的组合式算法候选。EWMA、乘法权重、探索奖励和滞回等组成机制均有既有研究基础；目前尚未完成系统文献查新，不能宣称全球首创或专利新颖性。只有在固定基线、相同工作负载和可复现测试下证明优势，才能升级为 BENCHMARKED；不能仅凭代码完成标记为 ADOPTED。


## 9. AI 训练与空间基础实现（AI Core M1）

> 以下算法已加入当前 AI Core 开发分支源码。此处的“已实现”不代表完整训练框架、GPU 后端或 SLAM 系统已经完成；CI 状态以对应 commit 的 Actions 结果为准。

| ID | 标准名称 | 主要用途 | 实现路径 | 当前状态 |
|---|---|---|---|---|
| A-029 | Mean Squared Error (MSE) | 回归损失 | `src/vanthex_algorithm/training/losses.py` | 已实现；CI 待确认 |
| A-030 | Multiclass Cross Entropy from Logits | 多分类交叉熵（稳定 log-sum-exp） | `src/vanthex_algorithm/training/losses.py` | 已实现；CI 待确认 |
| A-031 | Stochastic Gradient Descent (SGD) | 参数梯度更新，可选 L2 weight decay | `src/vanthex_algorithm/training/optimizers.py` | 已实现；CI 待确认 |
| A-032 | AdamW | 动量、自适应二阶矩、偏差修正与解耦权重衰减 | `src/vanthex_algorithm/training/optimizers.py` | 已实现；CI 待确认 |
| A-033 | KD-Tree (3D) | 三维精确近邻查询 | `src/vanthex_algorithm/spatial/index.py` | 已实现；随机点云暴力差分测试待 CI |
| A-034 | Voxel Grid Downsampling | 点云体素分组与质心降采样 | `src/vanthex_algorithm/spatial/pointcloud.py` | 已实现；边界测试待 CI |
| A-035 | Sparse Occupancy Grid (log-odds) | 稀疏三维占据概率融合 | `src/vanthex_algorithm/spatial/mapping.py` | 已实现；概率融合测试待 CI |

梯度裁剪是训练稳定性工程算子，本轮作为工具函数实现，不单独计入算法总数。训练算法仅提供后端无关的向量级数学原语；尚未提供自动微分、神经网络模型、数据集管线、GPU kernel 或端到端训练循环。

**当前分支登记口径：** 27 项既有通用/接入算法 + A-028 VXF + A-029 至 A-035 七项 AI 训练/空间基础算法 = 35 项已实现代码条目。这个数量不等于 35 项都已通过 CI、基准或生产验收；状态必须分别核对。


## 10. 自动微分算法（AI Core 后续增量）

| ID | 标准名称 | 主要用途 | 实现路径 | 当前状态 |
|---|---|---|---|---|
| A-036 | Reverse-mode Automatic Differentiation | 动态计算图、链式法则与反向梯度传播 | src/vanthex_algorithm/training/autograd.py | 已实现原型；新提交 CI 待确认 |

A-036 当前支持标量广播、逐元素运算、sum/mean、ReLU、exp/log 和二维矩阵乘法。它不是生产级张量框架，不支持 GPU、卷积、注意力、混合精度或分布式计算。数值梯度检查是验证工具，不单独计数。登记总数从 35 项增加到 36 项；测试状态以本次提交的 CI 为准。


## 11. 三维刚体变换（AI Core 空间增量）

| ID | 标准名称 | 主要用途 | 实现路径 | 当前状态 |
|---|---|---|---|---|
| A-037 | SO(3)/SE(3) Rigid Transform | 三维旋转、平移、坐标变换、逆变换与组合 | `src/vanthex_algorithm/spatial/transforms.py` | 已实现；CI 待确认 |

约定：右手三维坐标系、列向量、`p_target = R_target_source p_source + t_target_source`；`A.compose(B)` 表示先应用 B 再应用 A，并要求坐标帧标签衔接。平移单位由调用方统一管理，本实现不做单位推断。A-037 是几何基础，不代表 SLAM、定位或点云配准已实现。


## 12. 音频信号处理基础（AI Core 感知增量）

| ID | 标准名称 | 主要用途 | 实现路径 | 当前状态 |
|---|---|---|---|---|
| A-038 | Short-Time Fourier Transform (STFT) | 分帧加窗并生成单边复数频谱 | `src/vanthex_algorithm/audio/dsp.py` | 已实现；CI 待确认 |
| A-039 | HTK Mel Filterbank | 将线性频率 FFT bin 映射为 Mel 三角滤波带 | `src/vanthex_algorithm/audio/dsp.py` | 已实现；CI 待确认 |

当前 STFT 使用 radix-2 FFT，要求帧长为 2 的幂；支持 Hann/矩形窗、hop 和末帧零填充，不做居中与幅值归一化。Mel 滤波器采用 HTK 标度，输出不做 Slaney/面积归一化；过高 Mel 带数导致空滤波器时显式报错。两者是 DSP 前端，不等于语音识别或声音理解。
