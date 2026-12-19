# VANTHEX-Algorithm

**独立通用算法研发库**

本项目专注于算法研究、实现、复杂度分析、正确性验证、基准测试和迭代优化。它不是 AI Agent 或具体模型项目，不依赖某个语言模型。

## 0.8.0 算法范围

- **数值与线性代数**：矩阵乘法、高斯消元（部分主元选取、相对阈值）。
- **图与路径搜索**：BFS、DFS、Dijkstra、A*、Bellman-Ford、Floyd-Warshall、拓扑排序、并查集。
- **数值优化**：梯度下降、模拟退火、多目标 Pareto 前沿。
- **评分与概率**：加权排序、Min-Max 归一化、Softmax。
- **信息检索**：BM25 基线检索。
- **策略适配**：基于成对偏好反馈的线性权重更新。
- **可靠接入**：指数退避与抖动、重试预算、Token Bucket、GCRA、断路器、进程内幂等结果合并。
- **服务器调度**：轮询、平滑加权轮询、Power of Two Choices、EWMA 延迟选路、一致性哈希。
- **缓存**：线程安全 LRU 缓存。
- **实验性原创算法候选**：VXF 自适应反馈融合调度（延迟/队列/错误率融合、SLA 权重更新、探索奖励与切换滞回；尚待对照基准验证）。
- **学习算法基础**：GAE、PPO clipped surrogate 等无框架依赖的参考数学实现。
- **验证与调度基础**：显式奖励验证器、带策略版本与陈旧度约束的 rollout FIFO 队列。
- **多领域融合**：空间、音频、视觉/视频、训练和服务器特征的适配、融合与评价基础。

## 安装、测试与基准

```bash
python -m pip install -e ".[dev]"
pytest -q
python benchmarks/bench_algorithms.py --repeats 5 --size 40
```

要求 Python 3.10+。核心库不依赖第三方数值计算包。基准脚本仅使用 Python 标准库；耗时结果只适用于当前运行环境，不能直接作为跨设备性能结论。

## 设计规范

1. 每个算法提供明确输入、输出、前置条件和异常行为。
2. 尽可能提供确定性结果；随机算法支持显式种子。
3. 对边界条件、数值稳定性和非法输入进行测试。
4. 性能改进必须通过相同条件下可复现的基准数据验证。
5. 区分经典算法实现、工程优化和经过实验验证的新变体；不以改名冒充创新。
6. 研究开源实现时核对许可证；优先学习算法思想并独立实现，不无差别复制代码。

## 学习算法基础模块

- `verifiers/`：验证器接口、词法精确匹配和 Decimal 数值容差验证。精确匹配不代表语义等价。
- `rl/`：GAE、优势归一化、PPO clipped surrogate 的纯 Python 参考实现；不包含自动微分、优化器或模型训练循环。
- `orchestration/`：有界、线程安全、按策略版本过滤陈旧 rollout 的本地 FIFO 队列；不包含分布式执行、持久化、重试或模型服务。

这些模块是可测试的基础构件，不代表已复刻 StepTronOSS，也不代表完成了大模型 RLVR 训练系统。

## VXF v0.1 实验状态

VXF 将延迟、队列深度和错误率反馈融合为节点选择分数，并使用 SLA 压力调整目标权重、探索奖励和切换滞回。当前合成冒烟结果显示路由切换较少，但延迟未优于静态融合或 EWMA 基线；不能据此宣称整体性能更优。详细规格、参数和结果见 `docs/VXF_ADAPTIVE_FUSION_V0.1.md` 与 `benchmarks/results/VXF_SMOKE_2026-12-18.md`。

## AI Core M1

新增模型无关的算法契约与显式注册表、CPU 参考训练原语（损失、SGD/AdamW、反向自动微分、mini-batch、训练循环和检查点）、3D 空间索引/占据/SE(3) 变换，以及 STFT/Mel 音频 DSP。它们是可测试的算法基础，不是预训练模型、GPU 训练后端、完整 SLAM 或 ASR。

## 多领域融合与感知训练基础

已加入统一 DAG 引擎与特征级 MultiDomainFusion、FusionEvaluationEngine；空间模块包括二维/三维占据地图、KD-Tree、点云降采样、深度/立体几何、TSDF、网格和 ICP 点到点配准；音频提供短时能量 VAD，视觉/视频提供 NMS、IoU 关联与 Kalman 框滤波。训练层含 CPU 参考张量、自动微分、优化器和多模态特征级基础模型骨架。上述组件不等于完整 SLAM、原始媒体端到端理解或生产级模型训练。

## 开源算法调研

算法领域无法一次性穷尽。本项目维护持续更新的算法地图，按数学与数值、图与搜索、优化、概率统计、机器学习、信息、进化、几何和并行计算逐步研究。

详见 [开源算法调研与技术路线](docs/OPEN_SOURCE_ALGORITHM_REVIEW.md) 及 `research/` 下的来源审查记录。

## 目录

- `src/vanthex_algorithm/core/`：基础数据结构。
- `src/vanthex_algorithm/algorithms/`：通用算法实现。
- `src/vanthex_algorithm/integration/`：可靠调用、限流、故障隔离与幂等机制。
- `src/vanthex_algorithm/server/`：负载均衡、路由与缓存策略。
- `src/vanthex_algorithm/verifiers/`：奖励验证器。
- `src/vanthex_algorithm/rl/`：RL 数学参考实现。
- `src/vanthex_algorithm/orchestration/`：rollout 调度原语。
- `src/vanthex_algorithm/evaluation/`：算法质量评估。
- `tests/`：正确性和边界测试。
- `benchmarks/`：本机可复现基准脚本。
- `docs/`、`research/`：算法调研、来源审查与研发路线。

## 当前限制

当前为纯 Python 算法研究库。接入和服务器模块目前是单进程/进程内基础实现；幂等存储不是跨进程持久化方案，负载均衡器也不是可直接部署的网络代理。尚未提供 C/C++/Rust 高性能后端、GPU 内核、分布式计算或完整跨硬件基准套件。当前 benchmark 仅覆盖少量代表性算法，不构成全面性能评估。RL 模块仅提供可核验的数学参考函数；rollout 队列仅为单进程内存组件，不能作为生产训练编排系统。
