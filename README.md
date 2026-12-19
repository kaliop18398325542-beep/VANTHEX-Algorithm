# VANTHEX-Algorithm

**独立通用算法研发库**

本项目专注于通用算法研究，以及 AI 模型训练底层算法的 CPU 参考实现；提供数值、搜索、空间、多模态特征融合、训练与服务器算法组件。当前不是可直接部署的完整大模型或 AI Agent。

## 0.9.0 算法范围

- **数值与线性代数**：矩阵乘法、高斯消元（部分主元选取、相对阈值）。
- **图与路径搜索**：BFS、Dijkstra、A*、拓扑排序。
- **数值优化**：梯度下降、模拟退火、多目标 Pareto 前沿。
- **评分与概率**：加权排序、Min-Max 归一化、Softmax。
- **信息检索**：BM25 基线检索。
- **策略适配**：基于成对偏好反馈的线性权重更新。
- **可靠接入**：指数退避与抖动、重试预算、Token Bucket、GCRA、断路器、进程内幂等结果合并。
- **服务器调度**：轮询、平滑加权轮询、Power of Two Choices、EWMA 延迟选路、一致性哈希。
- **缓存**：线程安全 LRU 缓存。

## 多领域融合核心 v0.1（实验分支）

新增实验性 `MultiDomainFusion`：将空间、感知、音频、视频、AI/检索和服务器算法输出的**已校准特征**统一归一化，结合置信度进行候选排序，并报告证据覆盖率。它不直接处理原始图像、音频或点云；各领域算法需要通过适配器输出带置信度的特征。

设计与边界见 [多领域融合架构说明](docs/MULTIDOMAIN_FUSION_V0.1.md)。当前实现位于 `core/fusion.py`，仍属实验原型，未替代 VXF，也未宣称完成各领域第三方算法的复现或生产集成。

## 融合评价引擎 v1（实验分支）

新增独立的 `FusionEvaluationEngine`，用于评价服务器、AI 模型、空间、感知、音频和视频算法的**已校准指标**。支持指标方向归一化、置信度加权、EWMA 平滑、数据过期过滤、综合分数和覆盖率报告。它只负责评价，不执行服务器路由，也不自动学习 SLA 权重；VXF、EWMA 和 MultiDomainFusion 保留为独立对照基线。

设计、评分公式、API 和边界见 [Fusion Evaluation Engine v1](docs/FUSION_EVALUATION_ENGINE_V1.md)。本地基准入口：

```bash
python benchmarks/bench_fusion_evaluation.py --observations 30000
```

该基准尚需在目标运行环境执行，脚本存在不等于已经获得性能结果。

The spatial experiments also include an exact balanced 3-D KD-tree for reusable nearest-neighbour queries and a point-to-point ICP registration baseline that reuses the target index across iterations to estimate a rigid source-to-target transform. ICP is local and requires reasonable initial alignment; it is not a complete SLAM or global registration system.
实验分支同时加入二维占据栅格、稀疏三维概率占据地图（3D 射线空闲/命中更新）、带时间/速度/姿态/尺寸/置信度的三维场景实体与空间关系计算、路径风险适配器、三维点云体素降采样（按体素聚合质心），短时能量 VAD 音频基线，以及视频帧目标框 IoU/NMS 后处理、在线 IoU 目标关联、恒速度 Kalman 框滤波与跟踪器，以及检测分数适配器，详见 [多领域融合架构说明](docs/MULTIDOMAIN_FUSION_V0.1.md)。该模块是三维空间表征基础组件，不会从普通 RGB 图像直接推断深度，也不等于完整 SLAM；视频跟踪包含恒速框预测 + 贪心 IoU 基线，以及独立的 Kalman 框滤波/IoU 关联基线；均不是 ByteTrack/DeepSORT 的完整实现。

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

## 开源算法调研

算法领域无法一次性穷尽。本项目维护持续更新的算法地图，按数学与数值、图与搜索、优化、概率统计、机器学习、信息、进化、几何和并行计算逐步研究。

详见 [开源算法调研与技术路线](docs/OPEN_SOURCE_ALGORITHM_REVIEW.md)。

## 目录

- `core/`：基础数据结构。
- `algorithms/`：通用数学、搜索、优化算法。
- `integration/`：可靠调用、限流、故障隔离与幂等机制。
- `server/`：负载均衡、路由与缓存策略。
- `evaluation/`：跨领域算法与服务质量评价。
- `tests/`：正确性和边界测试。
- `benchmarks/`：本机可复现基准脚本。
- `docs/`：算法调研、复杂度与研发路线。


## VXF 自适应融合调度

VXF v0.1 已提供延迟、队列深度和错误率融合、SLA 权重反馈、探索奖励与切换滞回的可执行原型。它仍需在相同负载下与静态融合和 EWMA 基线持续对照；当前结果不支持宣称整体性能优于基线。

## RL、验证与 rollout 基础

仓库同时保留 GAE/PPO 数学参考函数、显式奖励验证器，以及带策略版本与陈旧度约束的进程内 rollout 队列。这些是可测试构件，不是完整 RLVR 训练系统。


## AI Core M1 算法基础

已整合模型无关的算法契约与显式注册表、CPU 参考反向自动微分、损失函数、SGD/AdamW、mini-batch 采样、训练循环与检查点，以及 3D KD-tree/稀疏占据栅格/SE(3) 变换和 STFT/Mel 音频 DSP。为兼容已有训练栈，轻量自动微分张量通过 `AutogradTensor` 单独导出，原有 `Tensor`、`SGD` 和多模态训练接口保持不变。

这些组件是算法基础，不是预训练模型、GPU 自研内核、完整 SLAM 或 ASR 系统。

## 当前限制

核心通用算法与多模态空间组件以 Python 参考实现为主；模型训练/推理另提供可选 PyTorch CPU/CUDA 后端，但尚无 VANTHEX 自研 C++/CUDA/Rust 算子、分布式并行或跨节点服务。接入和服务器模块仍是单进程/进程内基础实现；幂等存储不是跨进程持久化方案，负载均衡器也不是可直接部署的网络代理。当前 benchmark 仅覆盖部分代表性算法，不构成全面性能评估。


## Unified algorithm engine

VANTHEXEngine is the unified in-process orchestration entry point. Register domain algorithms as dependency-aware stages, execute selected pipelines through one engine, and optionally rank calibrated cross-domain signals with MultiDomainFusion. See docs/MULTIDOMAIN_FUSION_V0.1.md for execution semantics and limitations.


## 模型训练算法基座（实验实现）

新增独立的 `training/` 层，提供框架无关的训练数值原语：稳定 Softmax、基于 logits 的交叉熵、均方误差、L2 梯度范数裁剪、SGD（动量/权重衰减）、Adam（偏差修正/权重衰减）和线性预热 + 余弦衰减学习率调度。所有优化器以一维参数/梯度向量为输入，不绑定特定模型框架。

**重要边界：** 训练层同时包含纯 Python CPU 正确性参考实现，以及可选 PyTorch 后端：流式 Safetensors 权重加载、FP32 训练参数、SDPA 注意力、混合精度、token 加权梯度累积、验证集评估、断点恢复和增量 KV-cache 推理。学生 BPE tokenizer 与教师语料生成需要可选依赖。尚无自研 CUDA 内核、原始媒体编码器、分布式训练或已经训练完成的预训练权重；模型能否获得语言能力取决于真实数据训练和评估。 PyTorch 训练闭环与 epoch 边界恢复见 [训练后端说明](docs/TORCH_TRAINING_BACKEND_V1.md)，增量与批量 KV-cache 推理见 [推理后端说明](docs/TORCH_INFERENCE_BACKEND_V1.md)。


### 张量与自动微分基座（实验实现）

`training.tensor.Tensor` 提供纯 Python CPU 参考实现，支持标量/一维/二维张量、同形状逐元素加法与乘法、二维矩阵乘法、求和/均值、ReLU，以及反向模式自动微分和梯度累积。它可用于验证训练链路中的前向计算与链式求导。

当前边界：不支持广播、切片/索引算子、卷积、Attention、批量矩阵乘法、GPU、混合精度、并行执行或高性能内存管理。该实现用于正确性原型与后续扩展，不应直接用于大型模型训练。


### 模型权重与参数管理（实验实现）

`training.weights` 提供可复现的零/一、正态、均匀、Xavier 和 He 初始化，以及命名参数注册、冻结/解冻和严格形状校验的状态加载。`training.checkpoint` 提供版本化 JSON 权重保存/恢复与原子文件替换，不使用 pickle。当前检查点只包含模型参数和用户元数据，不包含完整优化器/调度器/RNG/数据游标状态；这不是预训练权重，也不代表模型已经学会某项能力。详见 [训练底层说明](docs/TRAINING_FOUNDATION.md)。


### 已提交的基础模型权重

`weights/vanthex_starter_v1.json` 保存了一套具体的 808 参数初始权重，架构为 16 输入特征 -> 32 维 ReLU 隐藏层 -> 8 维输出。可通过 `training.load_starter_model()` 加载，并用 `training.relu_model()` 执行前向计算。这是固定种子生成的初始化权重，不是预训练权重，不包含已经学到的语言、视觉、声音或空间知识。该小型结构仅作为训练链路的可运行起点，不能替代尚未定义的正式模型架构。


### 多模态基础模型 v1（实验骨架）

`training.load_multimodal_foundation()` 加载四路特征编码分支（vision/audio/spatial/video），每路 16 -> 16，拼接后经 64 -> 32 ReLU 融合层，最终输出 16 维共享表示。对应的 3,696 个初始参数已写入 `weights/vanthex_multimodal_v1.json`。输入必须是上游编码器提供的 `[batch, 16]` 特征，不是原始图像、音频波形、点云或视频帧；输出也不是语言 token。权重是确定性初始化值，不是训练成果或预训练知识。

## Runtime startup and inference serving

The lifecycle-managed pure-Python CPU reference service is documented in [`docs/VANTHEX_RUNTIME_V0.1.md`](docs/VANTHEX_RUNTIME_V0.1.md). The optional PyTorch model backend provides SDPA-based full-sequence forward and request-local incremental KV-cache generation; see [`docs/TORCH_INFERENCE_BACKEND_V1.md`](docs/TORCH_INFERENCE_BACKEND_V1.md). Neither path supplies pretrained knowledge: meaningful language generation requires an architecture-compatible trained checkpoint and matching tokenizer. The PyTorch path has no VANTHEX custom CUDA kernels or distributed serving.
