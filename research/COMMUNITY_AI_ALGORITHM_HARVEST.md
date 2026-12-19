# 全球开源社区 AI 算法候选收集（第一批）

> 范围：五常国家资料库之外的跨国开源社区补充池。项目不按国籍或星标数筛选，而按算法贡献、可复现性、工程质量和许可情况审查。
>
> 状态声明：本文件是第一批候选登记，不表示已下载源码、逐文件审查、独立复现或完成 benchmark。候选项目先标记为 DISCOVERED；许可状态以仓库指定版本的 LICENSE/NOTICE 和依赖清单复核为准。

## 1. 第一批候选项目

| 项目 | 官方仓库 | 核心算法/技术 | 值得研究的原因 | 当前状态 |
|---|---|---|---|---|
| vLLM | https://github.com/vllm-project/vllm | PagedAttention、连续批处理、Prefix Caching、Chunked Prefill、Speculative Decoding | KV cache 管理与请求调度结合，适合研究吞吐、延迟和显存效率的权衡 | DISCOVERED；仓库 README 标示 Apache-2.0，待固定版本复核 |
| FlashAttention | https://github.com/Dao-AILab/flash-attention | IO-aware exact attention、FlashAttention-2、FlashAttention-3 | 通过分块和数据搬运优化减少 HBM↔SRAM 流量；不是近似注意力，需核对不同 GPU/精度下的数值与性能 | DISCOVERED；README 说明可使用和修改，需读取目标版本 LICENSE |
| FAISS | https://github.com/facebookresearch/faiss | IVF、PQ、OPQ、HNSW 等向量索引、GPU 相似度搜索、e-means | 同时覆盖近似最近邻、向量压缩、聚类与检索评测；适合建立召回率—延迟—内存曲线 | DISCOVERED；仓库 README 标示 MIT，待固定版本复核 |
| bitsandbytes | https://github.com/bitsandbytes-foundation/bitsandbytes | LLM.int8()、块级 8-bit optimizer、4-bit quantization/QLoRA 支持 | 研究量化误差、离群值处理、优化器状态压缩和显存收益 | DISCOVERED；仓库 README 标示 MIT，模型/数据许可需另查 |
| Mamba | https://github.com/state-spaces/mamba | Selective State Space Model、selective scan、硬件感知序列计算 | 提供与标准 Transformer 注意力不同的线性时间序列建模路径；需要比较长序列吞吐、质量和状态更新稳定性 | DISCOVERED；仓库标示 Apache-2.0，依赖与子模块待核验 |
| RWKV | https://github.com/BlinkDL/RWKV-LM | 线性时间递归/并行序列建模、time-mixing、channel-mixing | 以递归状态路径替代标准 KV cache 形式，适合研究训练并行性、推理内存和长上下文质量 | DISCOVERED；仓库页面标示 Apache-2.0，具体版本和权重条款待核验 |
| VMamba | https://github.com/MzeroMiko/VMamba | Visual State Space Model、二维扫描/selective scan | 将状态空间建模扩展到视觉特征，适合与 CNN、ViT、视觉 Transformer 在同数据集上对照 | DISCOVERED；仓库标示 MIT，基础 Mamba 代码及第三方依赖需分别核验 |

## 2. 候选算法的审查重点

### 2.1 PagedAttention / vLLM
- 数学/系统问题：将 KV cache 分配映射到非连续物理块，降低内存碎片并提高批处理可用性。
- 必查：块大小、块表管理、共享前缀、beam/search 分支、抢占与回收、长短请求混合。
- 基准：吞吐 tokens/s、首 token 延迟、每 token 延迟、峰值显存、并发数；比较同模型、同 GPU、同量化和同请求分布。
- 风险：不能把服务框架整体吞吐提升归因于单独 PagedAttention；需要消融实验。

### 2.2 FlashAttention
- 数学/系统问题：保持 exact attention 计算语义，通过 tiled/online softmax 降低中间矩阵的显存读写。
- 必查：数值稳定的 online softmax、前向/反向梯度、mask/causal 处理、不同 head dimension、序列长度和 dtype。
- 基准：与可信标准 attention 比较误差、速度、显存；按 GPU 架构分开报告。
- 风险：FlashAttention-3 面向特定硬件路径，不能把 H100/H800 上的结果外推到所有设备。

### 2.3 FAISS
- 数学/系统问题：在精确检索与近似检索之间权衡；索引结构包括倒排分桶、量化编码、图索引等。
- 必查：Recall@k、距离度量一致性、训练样本代表性、索引构建时间、增量添加/删除和持久化。
- 基准：精确 Flat 搜索作为质量基线；报告 Recall@k、QPS、P50/P95 延迟、索引内存和训练时间。
- 风险：近似搜索的召回损失必须显式报告；不同向量归一化和距离定义不可混用。

### 2.4 bitsandbytes
- 数学/系统问题：低比特量化和块级状态压缩，控制量化误差并降低内存带宽/存储开销。
- 必查：量化分组、缩放因子、离群值路径、反量化、梯度和优化器状态误差。
- 基准：同模型同数据下比较显存、速度、任务质量、数值误差；区分推理量化与训练量化。
- 风险：不能把“支持 4-bit/8-bit”理解为所有模型/硬件都无损或更快。

### 2.5 Mamba
- 数学/系统问题：输入依赖的选择性状态空间参数化及 selective scan 算法。
- 必查：离散化、状态更新、扫描并行实现、反向传播、数值精度和长序列稳定性。
- 基准：与 Transformer/其他 SSM 在匹配参数量、训练 token、上下文长度下比较。
- 风险：线性复杂度不自动意味着所有长度、batch 和硬件下都更快；模型质量需要独立评测。

### 2.6 RWKV
- 数学/系统问题：递归状态表达与可并行训练计算之间的等价/近似实现。
- 必查：不同代际版本的公式差异、数值稳定性、状态缓存、并行训练实现和模型权重条款。
- 基准：训练吞吐、单 token 推理成本、状态内存、长上下文质量与 Transformer 基线对照。
- 风险：RWKV 各代结构演进明显，不能把不同版本公式、代码和权重许可混为一谈。

### 2.7 VMamba
- 数学/系统问题：二维视觉特征上的扫描路径与状态空间传播。
- 必查：扫描方向、边界处理、分辨率变化、selective scan kernel、与基础 Mamba 的依赖关系。
- 基准：同数据增强、训练预算、输入分辨率和参数规模下比较分类/检测/分割质量与速度。
- 风险：视觉任务表现依赖训练配方；不能只凭单一分类结果推断通用视觉优势。

## 3. 社区扩展候选池（待逐项发现和核验）

以下类别继续检索，不提前宣称已收录其全部算法：
- 推理服务与调度：SGLang、TensorRT-LLM、llama.cpp、MLC-LLM、MLX。
- Attention / kernel：xFormers、FlashInfer、Triton、CUTLASS、ThunderKittens。
- 训练与并行：DeepSpeed、Megatron-LM、Colossal-AI、torchtitan。
- 参数高效微调：PEFT、LoRA/DoRA/AdaLoRA 实现、Unsloth。
- 优化器与训练技巧：Sophia、Muon、Adafactor、Lion 等算法的原始论文和官方实现。
- 检索与表示学习：hnswlib、Annoy、ScaNN、usearch、ColBERT、Jina 等。
- 生成模型：k-diffusion、ComfyUI 中可独立归因的采样器实现、Flow Matching 参考实现。
- 数据筛选：DataComp、datatrove、近重复检测、影响函数/数据价值估计工具。
- 强化学习：CleanRL、Acme、Tianshou、Sample Factory、TorchRL。
- 科学 AI：JAX/Equinox/Diffrax 生态、神经算子与物理信息学习实现。

## 4. 入库与复用门槛

每个项目依次经过：
1. DISCOVERED：只记录发现线索和官方地址。
2. SOURCE_VERIFIED：固定仓库、分支、tag/commit，确认源码确属发布方。
3. LICENSE_VERIFIED：读取 LICENSE、NOTICE、子目录声明、依赖和数据/权重许可。
4. SPEC_REVIEWED：提取公式、假设、复杂度、数值条件和失败模式。
5. TESTED：运行作者测试并补充独立边界/性质测试。
6. REPRODUCED：固定硬件、软件、数据、随机种子后复现实验。
7. BENCHMARKED：与成熟基线公平比较并公开误差、速度、内存和成本。
8. ADOPTED：证据支持后才决定独立实现或许可允许的代码适配。

不得仅因项目热门、星标多或 README 声称高性能就进入 ADOPTED。代码许可证、模型权重许可证、训练数据许可证必须分别处理。对不兼容或不明确许可的项目，只保留研究分析，不复制受保护代码或数据。

## 5. 第一批后续审查顺序

1. FlashAttention：先审 online softmax 和 tiled attention 的数学与测试。
2. FAISS：先做 Flat/IVF/PQ/HNSW 检索质量与内存基准。
3. bitsandbytes：审 LLM.int8 与块级量化优化器，独立验证误差。
4. Mamba：审 selective scan 的公式、kernel 和长序列稳定性。
5. vLLM：审 PagedAttention 与连续批处理，分离系统组件收益。
6. RWKV / VMamba：审版本差异和任务边界，再安排同预算比较。

本轮结论：已建立 7 个有明确算法研究价值的社区候选条目及逐项审查计划。当前均未标记为已复现、已 benchmark 或已采用。
