# 算法审查进度

最后更新：2026-12-18

## 本轮范围

第一轮逐项检查：
- 图搜索：BFS、Dijkstra、A*
- 数值：矩阵乘法、高斯消元
- 归一化：Min-Max、Softmax
- 信息检索：BM25
- 任务依赖：Kahn 拓扑排序
- 决策：加权排序、成对偏好权重更新

## 已提交的代码修正

- 最短路径：全图有限非负边权校验；路径/优先级溢出检测；路径重建复用。
- 高斯消元：改为 scaled partial pivoting；检测非有限中间值。
- 矩阵乘法：检查维度、数值和结果溢出。
- Min-Max：缩放后归一化，避免极端范围 high-low 溢出。
- Softmax：先减最大值再按温度缩放。
- BM25：参数/文档 ID 校验；可注入 tokenizer；倒排 postings；只返回命中文档。
- 加权排序：有限数校验、唯一 ID、分数溢出检查。
- 偏好更新：边际值和更新溢出检查、稳定 sigmoid、确定性键顺序。
- CI：增加 `algorithm-harvest/**` 分支 push 触发。

## 测试情况

- 测试文件当前定义 **40 个测试函数**。
- 第一轮 CI run #27（提交 `915eb3f`）发现 3 项测试失败：浮点断言精度过严，以及两项测试遗漏 `decide` 导入。已修正。
- CI run #32（测试代码提交 `20bb478`）：**completed / success**。
  - Python 3.10：**success**
  - Python 3.11：**success**
  - Python 3.12：**success**
- 该 run 包含 40 项测试；三个 Python 版本的测试步骤全部通过。

## 仍未完成的验证

1. BFS/Dijkstra/A*：除新增固定随机种子 Floyd-Warshall 差分测试外，仍需更多图形态和大规模基准。
2. 线性代数：需残差、条件数、病态矩阵及 LAPACK 对照。
3. BM25：已加入独立公式测试；仍需中文分词评估、不同语料规模基准及成熟实现差分。
4. Softmax/Min-Max：仍需极端温度、次正规数和误差边界测试。
5. 拓扑排序：明确重复依赖与输出顺序契约。
6. 排序/偏好更新：需更多数值边界、数据集验证和基准。

## 审查原则

“保留”只代表保留算法方向；“实现已修正”不等于“验证完成”；“测试通过”只针对明确记录的代码提交、Python 版本和测试范围。没有测量的数据不填写性能提升百分比。


## 第二批图算法

新增 DFS、Bellman-Ford、Floyd-Warshall、Union-Find，源码在 `src/vanthex_algorithm/algorithms/graph.py`，并加入 6 项测试（测试总数目前 46）。审查说明见 `research/reviews/GRAPH_ALGORITHMS_REVIEW.md`。

CI run #38（代码提交 `042aef7`）：**completed / success**。Python 3.10、3.11、3.12 三个版本的测试步骤全部成功。


## 全球开源社区候选收集（第三批）

新增专项文档：`research/COMMUNITY_AI_ALGORITHM_HARVEST_3.md`，本批新增 8 个候选：Lion、Sophia、DSIR、DataComp、StripedHyena、RWKV-FLA、CORL、Sample Factory。

**状态边界：** 本批仅完成公开来源发现、研究方向登记和审查任务定义；没有完成固定版本逐文件源码审查、完整许可证审查、独立复现、VANTHEX benchmark 或采用。不能把本批候选计入实现数量或测试通过数量。

**下一步优先顺序：**
1. Lion 与 Sophia：固定版本并核验公式、许可证，先写优化器单元测试。
2. DSIR：用合成语料验证 importance resampling、分布匹配与权重稳定性。
3. RWKV-FLA / StripedHyena：先审查算法公式和 kernel 正确性，再评估 GPU 环境需求。
4. CORL / Sample Factory：固定 RL 环境、数据和随机种子，区分算法效果与系统吞吐。
5. DataComp：先审查数据来源、图文版权与评测协议，不默认获取或再分发原始图片。

本批未改变现有算法实现代码与现有 CI 通过结论。


## 2026-12-18：Lion / Sophia-G / DSIR 源码级审查

新增：
- `research/reviews/LION_SOURCE_REVIEW.md`
- `research/reviews/SOPHIA_G_SOURCE_REVIEW.md`
- `research/reviews/DSIR_SOURCE_REVIEW.md`

### 审查固定点与状态
- Lion：`google/automl@6a54c8741e7c3265d4547c4f35f47a0391122dc5`；读取 PyTorch 实现、README、根 LICENSE。发现 Lion 只保存一份动量状态；更新用 beta1 混合、状态用 beta2 EMA；仓库已归档。状态：SOURCE_REVIEWED_PARTIAL。
- Sophia-G：`Liuhong99/Sophia@a7e157229b71d58cf995d32854f1be15c265b350`；读取 `sophia.py`、训练脚本、README、根 LICENSE。确认它用随机采样梯度平方 EMA 作为曲率代理，需训练循环低频调用 hessian 更新；不是精确 Hessian。状态：SOURCE_REVIEWED_PARTIAL。
- DSIR：`p-lambda/dsir@4802a1c71cdb1ae3c8367e20df64fe14da6d597d`；读取 `base.py`、`hashed_ngram_dsir.py`、README、根 LICENSE。识别抽样数量边界、缓存与输入顺序对齐、target_proportions 校验、分块内存和语言 tokenizer 等风险。状态：SOURCE_REVIEWED_PARTIAL。

### 当前结论
- 优先独立实现顺序：Lion → Sophia-G → DSIR 的小规模参考版本；DSIR 的 manifest/可复现缓存和边界处理需作为首版必需功能。
- 仅新增研究文档，未改动 `src/` 算法实现和既有测试；没有新增测试通过记录。
- 许可证初核：Lion Apache-2.0；Sophia MIT；DSIR MIT。依赖、子目录、训练数据、权重许可仍需逐项核验。
- 当前三项均未标记为 IMPLEMENTED、REPRODUCED、BENCHMARKED 或 ADOPTED。


## 2026-12-18：大模型厂商算法收集（第一批）

新增专项文档：`research/LLM_COMPANY_ALGORITHM_HARVEST_1.md`。

覆盖 DeepSeek、Moonshot/Kimi、Meta/FAIR、Microsoft、Mistral、Qwen/Alibaba、Anthropic，登记 DualPipe、Engram、FlashMLA、DeepEP、KDA/Kimi Linear、MoBA、AttnRes、xFormers、DeepSpeed、DeepNet、Trace、Circuit Tracing 等公开算法/系统候选。

**状态边界：** 本批为公开来源发现、方向分类和审查计划；不是完整组织仓库扫描，不代表源码已完整克隆或逐文件审查，也没有新增 VANTHEX 算法实现、测试、benchmark 或采用。DualPipe 和 Engram 的来源页面显示 MIT / Apache-2.0；其他许可需固定 commit 后逐项核验。DeepSeek Engram README 的独立 demo 明确属于演示版本；DeepSeek FlashMLA 需特别记录版本与硬件兼容变化。

**下一步优先审查：** Engram → KDA → DualPipe → MoBA；DeepSpeed/DeepEP/FlashMLA 等系统与 GPU 依赖项目先做源码和环境审查，再决定是否实现。

## 2026-12-18：大模型厂商/研究机构算法收集（第二批）

新增专项文档：`research/LLM_COMPANY_ALGORITHM_HARVEST_2.md`。

本批继续扩大公开来源覆盖，重点登记 DeepSeek kernel 体系、Qwen FlashQLA、THUDM 的 RL reasoning/tree search/IndexCache、InternLM OREAL/LMDeploy/XTuner、OpenBMB ParamMute/MiniCPM、BAAI BGE、ByteDance Axion、Tencent GradLoc、Baidu ERNIE/PaddleNLP、MiniMax M1/M2.1、NVIDIA Transformer Engine/TensorRT-LLM/Megatron 等。

**状态边界：** 本批部分项目已读取 README 并登记核心算法方向；不是全部官方组织仓库的分页穷尽扫描，也不是逐文件源码审查。尚未新增 VANTHEX 算法实现、测试、benchmark 或采用。特别区分模型、训练算法、kernel、系统框架、数据集与评测工具；分别核验代码、权重、数据许可。

**后续扫描目标：** 按组织分页枚举全部公开仓库，并继续补充 Cohere、AI21、IBM、xAI、Apple、Huawei、StepFun、Baichuan、01.AI、AWS 等入口。优先固定源码版本和核心实现文件，不能仅按 README 标题判断算法质量。

## 2026-12-18：大模型厂商与研究机构算法收集（第三批）

新增专项文档：`research/LLM_COMPANY_ALGORITHM_HARVEST_3.md`，并同步更新 `research/SOURCE_REPOSITORY_INDEX.md`。

### 本批覆盖
- Cohere Labs：Tiny Aya 技术报告、Aya CLI、多语言 LLM 评测清单。
- AI21 Labs：FACTOR、SenseBERT、In-Context RALM、Parallel Context Windows、PMI Masking。
- IBM Granite：Granite 4.2、Guardian、Embedding、TSFM、TinyTimeMixer、PatchTST、PatchTSMixer。
- xAI：Grok-1 JAX/Haiku MoE 参考实现。
- Apple：MLX 数组/计算框架、MLX Examples、MLX LM、Swift 生态。
- Huawei Noah：HEBO、MCBO、NAP、RDUCB、SparsePO、EM-LLM、PanGu-α、PMLM、TinyBERT、DynaBERT、CAME。
- StepFun：StepTronOSS、PaCoRe、音频/视频/代码模型与 GEBench。
- AWS Neuron：NeuronX Distributed、分布式训练/推理、NKI kernels。
- Baichuan：M3 的 SPAR / Fact-Aware RL、Baichuan-Audio 的 RVQ 与 flow-matching decoder。
- 01.AI：Yi、Yi-1.5、Yi-Coder 与 LLaVA 入口。

### 已完成的证据检查
- 通过 GitHub 仓库搜索取得 9 个组织的可见公开仓库结果；数量见专项文档。Cohere 旧组织已迁移，另检索 Cohere-Labs 的具体项目。
- 已读取 MLX、StepTronOSS、NeuronX Distributed 的 README 与根 LICENSE：分别为 MIT、Apache-2.0、MIT No Attribution。
- 已读取 Grok-1 README 与 LICENSE.txt：Apache-2.0；其 README 明确说明 MoE 代码主要用于验证正确性，不是高性能 kernel 实现。
- 已读取 Huawei Pretrained-Language-Model 与 HEBO 总览 README、IBM Granite TSFM/Granite 4.2 README、Baichuan-M3/Baichuan-Audio/Yi-Coder README。
- Huawei Pretrained-Language-Model 根 LICENSE 路径本轮未找到，记录为未核验；Baichuan-M3 README 的性能数字仍是上游自报数据。

### 状态边界
本批完成公开仓库发现和部分 README/根许可证初审；不是所有组织完整分页穷尽，不是全量源码审查。没有新增算法代码、测试、独立复现、统一 benchmark 或采用。模型权重、训练数据、数据集、子目录、依赖和专利许可分别核验。

### 下一步源码审查顺序
1. Huawei HEBO/MCBO：贝叶斯优化与混合变量优化组件。
2. Baichuan-M3：SPAR、Fact-Aware RL，先确认公开训练代码完整性。
3. StepTronOSS：RLVR 训练/rollout/奖励反馈闭环与配置校验。
4. Apple MLX：lazy graph、autodiff、unified-memory runtime；需 Apple Silicon 环境。
5. IBM TTM/PatchTST/PatchTSMixer：时序建模，统一数据切分与指标。
6. Cohere Aya：多语言数据策展与评测协议。
7. AWS Neuron / xAI Grok-1：硬件后端与 MoE 参考实现。


## 2026-12-18：HEBO/MCBO、StepTronOSS、Baichuan-M3 源码/证据审查

新增：
- `research/reviews/HEBO_MCBO_SOURCE_REVIEW.md`
- `research/reviews/STEPTRONOSS_RLVR_SOURCE_REVIEW.md`
- `research/reviews/BAICHUAN_M3_ALGORITHM_EVIDENCE_REVIEW.md`

### HEBO / MCBO
固定点：`huawei-noah/HEBO@77636146d2a2208d971e589062d4ec3d050029f0`。
- 已读取 MCBO README、MIT LICENSE、BoBuilder、ExactGPModel、MixtureKernel、EI、LCB、GA acquisition optimizer、BoBase 与 Casmopolitan 相关实现。
- 发现两个待最小测试确认的 P1 配置问题：`get_acq_optim` 将模块级默认参数字典原地 update，可能导致跨实例配置污染；`gp_ssk` 分支把 gap decay 配置键同时用于 gap_decay、match_decay 和 max_subsequence_length。
- 识别混合核、Exact GP、EI/LCB、混合候选优化器和双半径信赖域的可提取组件。
- 未运行上游测试，未实现、未 benchmark。

### StepTronOSS
固定点：`stepfun-ai/SteptronOss@5169489282b14e83efd581225540ad9f2ca2c5c9`。
- 已读取 README、RLVR math config、simple_trainable、PPOTrainer、RL data structures、FlowController、flow controller tests、AGENTS.md 与 LICENSE。
- 确认样例使用 boxed exact-match 0/1 outcome reward、终局 reward + GAE、PPO clipped actor loss、critic MSE；示例 prompt/ground truth 是固定玩具问题。
- SimpleFlowController/ FullyAsyncFlowController 的 weight version、staleness 和背压属于系统调度，不是新的 RL 数学算法。
- README 状态表仍将 RLVR implementation 标记为未完成；FullyAsync 文档/AGENTS 指出仍需模拟器和真实环境验证。
- 固定提交包含 advantage normalization 的 NaN/Inf guard 与 CPU 单测，但本次未运行测试或训练。
- 未移植、未 benchmark。

### Baichuan-M3
固定点：`baichuan-inc/Baichuan-M3-235B@ad50b76c555c24ad171bbe16f6a14b37254a76e0`。
- 已读取 README_en 与根 LICENSE。
- SPAR 公开描述为四阶段临床流程、阶段独立奖励与过程级奖励；Fact-Aware RL 描述在线事实核验、缓存与动态奖励聚合。
- 本次未确认 SPAR/Fact-Aware RL 可运行训练源码；不能将方法描述等同源码已公开。
- 医疗数据、事实库、权重和 benchmark 许可仍需单独核验。

### 当前状态
以上三项均为 SOURCE_REVIEWED_PARTIAL 或 PUBLIC_METHOD_DESCRIPTION_REVIEWED。没有新增 VANTHEX 实现代码、测试通过记录、benchmark 或采用结论。


## 2026-12-18：MCBO 两项配置问题最小复现

新增 research/reviews/HEBO_MCBO_ISSUE_REPRODUCTION.md。

- acquisition optimizer：固定源码使用模块级默认字典别名并原地 update。以相同 Python 语义运行最小复现，确认第一次传入的覆盖参数会污染后续默认构建。状态：REPRODUCED_MINIMAL_SEMANTICS；完整 MCBO 集成测试未运行。
- SSK：固定源码确认三个 kernel 参数共用 ssk_gap_decay 键；显式设置该键会同时覆盖 match decay 与 max subsequence length。状态：SOURCE_MAPPING_CONFIRMED；下游 kernel 构造和数值行为未运行。
- 建议修复：每个 acquisition optimizer 分支复制默认字典；SSK 三个参数分别读取独立键并做强类型/数值校验。
- 本轮只新增研究文档；没有改动上游仓库、VANTHEX 算法实现代码或既有 CI 测试，也没有标记为已采用。


## 2026-12-18：Huawei Noah NAP 源码级审查

新增 `research/reviews/NAP_SOURCE_REVIEW.md`。

- 算法结构：Transformer Neural Process 对历史 x/y 与 query x 编码，采用无位置编码和 query-independent mask；输出目标函数预测分布及 EI/UCB/MLP acquisition score，使用 PPO/meta-RL 和辅助预测损失联合训练。
- 许可边界：NAP/LICENSE 声明 MIT，但 `NAP/nap/environment/function_gym.py` 文件头明确声明 AGPL-3.0；不可把整个 NAP 子目录统一按 MIT 处理。核心模型与 function_gym_nap.py 文件头声明 MIT；仍需逐文件来源核验。
- 代码风险：top_k=0 时过滤函数返回未定义变量；fine_tune 分支包含 breakpoint 和参数生成器相加；HPO 环境使用 pickle.load；依赖版本较旧且 torch 未锁定；PPO gradient accumulation 尾部梯度需回归测试。
- 状态：SOURCE_REVIEWED_PARTIAL。未安装依赖、未运行训练/测试、未复现论文、未下载数据/权重、未实现或采用。
- 建议：VANTHEX 独立实现核心数学和 mask 机制；AGPL 文件及其派生实现保持隔离；先做历史顺序不变性、query independence、概率校准和固定预算 BO benchmark。


## 2026-12-18：StepTronOSS RLVR / PPO / Flow Controller 深度审查

新增 `research/reviews/STEPTRONOSS_RLVR_DEEP_SOURCE_REVIEW.md`。

- 固定上游 commit：`stepfun-ai/SteptronOss@5169489282b14e83efd581225540ad9f2ca2c5c9`；根许可证 Apache-2.0。
- 奖励闭环：SimpleTrainable 调用 vLLM，提取最后一个 `\\boxed{...}` 并与 GT 精确比较；截断奖励 0，正确奖励 1，否则 0。不是通用数学 verifier。
- PPO/GAE：response 最后 token 注入 outcome reward，GAE(lambda) 计算优势与 returns，actor 使用 clipped PPO surrogate，可选 KL 项，critic MSE。
- Flow：SimpleFlowController 的 on-policy/one-step-off；FullyAsyncFlowController 的 weight version、pre_gen/pre_train、backpressure、max_staleness、prompt_per_iter。
- 测试：审阅 simulator、scaffold、fake generator 测试；未运行测试。未启动真实 vLLM/Redis/GPU、多机训练。
- 上游 AGENTS.md 与 generator README 将 fully-async 标为 first pass，必须 simulator-first 并继续实测。
- 待验证风险：生成异常回调队列 ack/worker 生命周期；checkpoint 时 in-flight generation 恢复；reward hacking；stale rollout 对 PPO ratio/KL 的偏差；真实吞吐、公平 A/B、warmup/drain。
- VANTHEX 建议拆分 verifiers / rl / orchestration，先独立实现 verifier contract、PPO/GAE 数学测试、版本化 rollout 状态机与 simulator。
- 状态：SOURCE_REVIEWED_PARTIAL；无源代码复制、无 VANTHEX 实现、无采用结论、无测试通过声明。


## 2026-12-18：空间、感知、声音与视频算法收集

新增专项文档：`research/SPATIAL_PERCEPTION_AUDIO_VIDEO_HARVEST.md`。

本批按四个领域建立候选池：
- 空间：视觉/视觉惯性 SLAM、点云配准、因子图、TSDF、NeRF、3D Gaussian Splatting、多视图重建、空间索引、占据地图与路径规划。
- 感知：检测、开放词汇定位、图像/视频分割、深度、光流、点跟踪、多人跟踪、姿态估计和多传感器融合。
- 声音：ASR、VAD、说话人分离、声事件检测、源分离、语音增强、声源定位、波束形成与传统 DSP。
- 视频：视频自监督表征、动作识别、时序定位、目标跟踪、视频分割、视频深度、音视频同步和流式处理。

首轮优先队列包括 ORB-SLAM3、Open3D ICP/TSDF、Depth Anything V2、Grounding DINO + SAM 2、ByteTrack、SenseVoice/FunASR、pyannote.audio、DeepFilterNet、VideoMAE/MMAction2；VGGT/DUSt3R、AudioSep/BEATs、InternVideo、3DGS/NeRF 作为第二优先级。

**状态边界：** 本批完成公开来源初筛、分类和研究优先级；尚未逐个固定版本、审查全部源码/许可证、独立复现或运行统一 benchmark。未新增算法实现，不能计入已实现数量或已通过测试数量。

## 2026-12-18：接入与服务器算法收集

新增专项文档：`research/INTEGRATION_AND_SERVER_ALGORITHM_HARVEST.md`。

接入方向：API/协议适配、能力协商、schema 演进、超时预算、指数退避与抖动、重试预算、断路器、bulkhead、幂等键、去重、singleflight、outbox/inbox、Saga、事件溯源、CQRS、流处理、OAuth/OIDC、mTLS、RBAC/ABAC/ReBAC。

服务器方向：Round Robin/Weighted RR/Least Requests/Power of Two、Consistent/Rendezvous/Maglev Hash、EWMA、自适应并发、load shedding、epoll/io_uring、TCP/QUIC 拥塞控制、LRU/TinyLFU/ARC、GCRA、fair queueing/backpressure、Raft/Paxos、SWIM、Phi Accrual、Gossip、CRDT、eBPF/XDP、容量控制与可观测性。

首轮优先审查 15 项已列入专项文档。当前只完成分类、来源入口和研究优先级；没有克隆全部项目、逐版本源码/许可证审查、独立复现、测试或 benchmark。不得计入已实现算法数量。

## 2026-12-18：VANTHEX 0.5.0 接入与服务器算法首批实现

实现分支：`algorithm-implementation/integration-server-2026-12`。

### 新增算法实现
- 指数退避与抖动：`RetryPolicy` / `run_with_retry`。
- 限流：Token Bucket、GCRA。
- 负载均衡：Round Robin、Smooth Weighted Round Robin、Power of Two Choices、EWMA 延迟选择、一致性哈希。
- 缓存：线程安全 LRU。

### 新增工程机制
- RetryBudget：限制重试流量。
- CircuitBreaker：Closed/Open/Half-Open 状态机与半开探测并发上限。
- IdempotencyStore：进程内重复请求合并和结果重放；异常时释放 pending 项，允许后续重试。

### 测试与集成
- 新增 `tests/test_integration_server.py`，覆盖确定性退避、预算补充、限流突发/恢复、断路器恢复、幂等并发、负载均衡、哈希环节点变化和 LRU 淘汰等场景。
- 更新根包公开导出与版本至 0.5.0。
- CI push 分支规则新增 `algorithm-implementation/**`。
- 已建立 Draft PR #1： https://github.com/kaliop18398325542-beep/VANTHEX-Algorithm/pull/1
- 当前已检查 PR 元数据，但 Actions workflow runs / combined status 尚未返回测试结果；因此**测试状态为未确认**，不能宣称通过。

### 重要限制
- IdempotencyStore 只在单进程内有效，进程重启后状态丢失；多实例需要数据库唯一约束/事务或共享持久化存储。
- 负载均衡模块只提供策略选择，不负责健康检查、连接池、网络代理、服务发现或真实请求转发。
- LRU 为进程内缓存，不提供 TTL、持久化或多节点一致性。
- 未做压力测试、跨进程故障注入、真实服务流量 benchmark 或生产部署。
- 不合并 PR、不发布发行版、不部署。

下一批按已收集路线继续实现空间/几何基础算法和感知算法，再进入音频、视频与 AI 训练/推理算法。每批均独立测试、记录限制，避免把模型权重依赖和纯算法核心混在一起。


## 2026-12-18：VXF v0.1 自适应反馈融合算法原型

实现分支：`algorithm-research/vxf-adaptive-fusion-v0.1`。

### 算法定义
- 三维遥测状态：延迟 EWMA、队列深度 EWMA、失败指示量 EWMA。
- 融合评分：按 SLA 压力通过乘法权重更新 latency/queue/error 权重。
- 探索项：根据总样本数和单节点样本数计算置信探索奖励，降低长期未观测节点的评分。
- 路由稳定：切换候选必须超过 switch_margin 的收益门槛；错误率超过配置阈值且样本量足够时临时排除节点。
- 全节点均被排除时 fail-open 返回评分最低节点，调用层必须配合告警与熔断。

### 已写入仓库
- 实现：`src/vanthex_algorithm/server/vxf.py`，类 `VXFBalancer`。
- 测试：`tests/test_vxf.py`，覆盖多指标融合、SLA 权重调整、滞回切换、探索奖励、错误节点排除、全节点异常回退、非法输入。
- 数学与工程说明：`docs/VXF_ADAPTIVE_FUSION_V0.1.md`。
- 合成对照脚本：`benchmarks/bench_vxf.py`，对比 Round Robin、EWMA 探测选路和 VXF；结果明确标注为 synthetic，不代表生产性能。
- 已加入 server/root API 导出；包版本分支更新为 0.6.0。
- CI push 触发规则新增 `algorithm-research/**`。

### 研究状态
- A-028 已登记为 VXF v0.1 实验性原生算法候选。
- 这是对已有 EWMA、乘法权重、探索奖励与滞回机制的组合设计；尚未完成系统文献查新，不宣称全球首创或专利新颖性。
- 当前代码与测试已写入分支，但 Actions 结果尚待取得；未运行可复现压力基准，未证明优于基线。
- 尚未合并、发布、部署或用于真实流量。

### 下一步验收
1. Python 3.10/3.11/3.12 CI。
2. 检查所有边界测试和 API 导入。
3. 执行合成 benchmark，保留原始参数和输出，不挑选性报告结果。
4. 增加非平稳流量、反馈延迟、遥测缺失、节点加入/退出、错误率突变测试。
5. 与静态加权融合、EWMA、Power of Two Choices 做同随机种子多轮对照。


### VXF v0.1 首轮 CI 与合成基准结果（2026-12-18）

- GitHub Actions run #134，head commit `769bcef81a0bca32ecc1db7f2438db54052f7d9b`：Python 3.10、3.11、3.12 均成功；每个版本 **69 passed**；VXF benchmark smoke step 均成功。
- Benchmark 参数：`--repeats 1 --requests 100 --seed 7`。这是 100 次请求、单次重复的合成冒烟实验，不是统计充分的性能评测。
- 该轮结果（延迟单位 ms）：
  - Round Robin：mean 132.6870，P95 343.9332，failure 2%，switches 99。
  - Power of Two Choices：mean 85.0691，P95 115.5671，failure 2%，switches 46。
  - EWMA：mean 86.4267，P95 111.0553，failure 0%，switches 18。
  - Static Fusion：mean 75.9432，P95 95.6051，failure 0%，switches 48。
  - VXF：mean 88.2870，P95 121.5992，failure 1%，switches 1。
- 结论：VXF 在这组参数下把路由切换压到 1 次，但平均/P95 延迟不如静态融合，也未优于 EWMA；因此当前只能说观察到较强的路由稳定性，**没有证明整体性能优势**。
- 下一轮重点：扫描 switch_margin、exploration、EWMA alpha 和 SLA learning_rate；加入更多随机种子、更多重复、负载突变/节点故障/恢复场景，检查稳定性与延迟之间的 Pareto 权衡。
