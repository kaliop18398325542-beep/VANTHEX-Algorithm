# 大模型厂商公开算法收集（第一批）

> 更新时间：2026-12-18  
> 状态定义：本文件记录公开来源发现与技术方向拆解。**DISCOVERED 不等于源码已完整审查、代码已移植、算法已复现、benchmark 已通过或已采用。** 只登记可公开访问的论文、技术报告、官方仓库与明确公开的实现；不推断或声称获得厂商未公开的内部算法、训练数据或生产系统。

## 收集范围

本批优先覆盖 DeepSeek、Moonshot/Kimi、Meta、Microsoft、Mistral、Qwen，以及 Anthropic 的公开可解释性研究。Google、OpenAI 和社区项目已有独立专项，不在此重复计数。

## A. DeepSeek

| 项目 / 算法 | 公开来源 | 算法方向 | 初步价值 | 当前状态 |
|---|---|---|---|---|
| DualPipe / DualPipeV | https://github.com/deepseek-ai/DualPipe | 双向流水线并行；重叠前向、反向与通信，减少 pipeline bubble | 大模型训练调度；适合抽象成可验证的调度器与成本模型 | DISCOVERED；仓库标示 MIT，固定 commit 与完整依赖仍待核 |
| Engram | https://github.com/deepseek-ai/Engram | 条件记忆；确定性 N-gram 寻址、静态记忆查表，与动态神经计算互补 | 记忆/检索模块；可能与稀疏 MoE 形成互补 | DISCOVERED；仓库标示 Apache-2.0；README 的 demo 明确为演示版，不能当作完整训练实现 |
| FlashMLA / DSA kernels | https://github.com/deepseek-ai/FlashMLA | 稀疏注意力 prefill/decode、FP8/FP4 KV cache、融合 Q-norm/RoPE/Attention kernel | 推理内核与 KV cache 优化，硬件依赖强 | DISCOVERED；版本兼容性变化频繁，必须固定 commit、GPU 架构与 CUDA 版本 |
| DeepEP | https://github.com/deepseek-ai/DeepEP | MoE Expert Parallel 通信、dispatch/combine 与 GPU 通信优化 | MoE 大规模分布式通信 | DISCOVERED；需逐文件核许可证、通信正确性和硬件要求 |
| DeepInfer | https://github.com/deepseek-ai/DeepInfer | 面向 DeepSeek 模型的大规模高性能推理框架 | 推理系统、请求调度、KV/专家执行路径 | DISCOVERED；系统框架，不应误记为单一算法 |
| DeepSeek-OCR / OCR-2 | https://github.com/deepseek-ai/DeepSeek-OCR ; https://github.com/deepseek-ai/DeepSeek-OCR-2 | 视觉 token 压缩、视觉-文本上下文压缩与文档理解 | 多模态压缩和高密度视觉输入 | DISCOVERED；模型权重、代码、数据许可分别审查 |

### DeepSeek 重点审查问题

- DualPipe：构造不同 stage 数、micro-batch 数、通信延迟与计算时长的模拟器；验证 bubble、峰值激活内存和调度合法性；再与 1F1B / zero-bubble 基线比较。
- Engram：审查哈希/寻址冲突、N-gram 边界、词表与 tokenizer 依赖、host-memory offload、缓存一致性；演示代码不可直接等同论文完整复现。
- FlashMLA：固定硬件与软件矩阵，验证稀疏索引、KV cache 格式、数值误差、prefill/decode 分别性能；不能把新版本结果套用到旧 GPU。
- DeepEP：检查 token dispatch/combine 的稳定性、负载不均、跨节点通信、专家路由与容错。
- OCR：分别评估视觉 token 压缩率、OCR 准确率、文档结构保真度和下游问答质量，不能只看压缩比。

## B. Moonshot AI / Kimi

| 项目 / 算法 | 公开来源 | 算法方向 | 初步价值 | 当前状态 |
|---|---|---|---|---|
| Kimi Delta Attention (KDA) / Kimi Linear | https://github.com/MoonshotAI/Kimi-Linear | Gated DeltaNet 改进；按 key channel 的细粒度遗忘门；线性注意力与全局 MLA 混合 | 长上下文、低 KV cache、线性/混合注意力 | DISCOVERED；论文、kernel 与 checkpoint 分开审查 |
| MoBA | https://github.com/MoonshotAI/MoBA | Mixture of Block Attention；按 query 对 KV block 做参数无关 top-k 选择 | 长上下文块稀疏注意力 | DISCOVERED；需要继续训练才能获得其报告的加速收益 |
| Attention Residuals (AttnRes) | https://github.com/MoonshotAI/Attention-Residuals | 以可学习/归一化的跨层注意力式聚合替代简单残差连接 | 深层网络信息流与训练稳定性 | DISCOVERED；报告指标尚未由 VANTHEX 独立复现 |
| FlashKDA | https://github.com/MoonshotAI/FlashKDA | 基于 CUTLASS 的高性能 KDA kernel | KDA 训练/推理内核优化 | DISCOVERED；要求较新 GPU 架构与 CUDA，非通用 CPU 算法 |
| Mooncake | https://github.com/kvcache-ai/Mooncake | KV-centric disaggregated serving；KV cache 与计算资源解耦 | 长上下文 serving、prefill/decode 分离与资源池化 | DISCOVERED；系统架构候选，需固定版本和集群环境 |

### Moonshot 重点审查问题

- KDA：推导状态更新公式，验证 recurrent 与 chunk-parallel 路径数值一致性、长序列误差和吞吐。
- MoBA：检查 block scoring/top-k、稀疏 mask 正确性、短序列退化、稀疏模式与全注意力输出差异。
- AttnRes：比较残差聚合的梯度流、归一化、参数/显存开销和深层训练稳定性。
- FlashKDA：检查 kernel 边界、精度、不同 head dimension 与序列长度的正确性。
- Mooncake：测量 KV 传输开销、网络拥塞、缓存命中率、尾延迟与资源利用率；不要将系统级吞吐改善归因于单个数学算法。

## C. Meta / FAIR

| 项目 / 算法 | 公开来源 | 算法方向 | 初步价值 | 当前状态 |
|---|---|---|---|---|
| xFormers | https://github.com/facebookresearch/xformers | memory-efficient exact attention、稀疏/块稀疏注意力、融合算子 | 注意力和 Transformer 算子研究 | DISCOVERED；需按具体 kernel 与依赖核许可证 |
| fairseq2 | https://github.com/facebookresearch/fairseq2 | 序列建模、分布式训练、采样/beam search、数据流 pipeline | 训练/生成算法实现参考 | DISCOVERED；框架级 |
| torchtune | https://github.com/meta-pytorch/torchtune | SFT、蒸馏、DPO、PPO、GRPO、量化感知训练 | 后训练算法参考 | DISCOVERED；上游说明已于 2025 年停止积极维护，作为历史实现审查 |
| fairseq | https://github.com/facebookresearch/fairseq | Beam Search、Diverse Beam Search、top-k/top-p sampling、约束解码 | 解码与序列生成算法 | DISCOVERED；需与 fairseq2 区分，核实维护状态 |

## D. Microsoft Research / Microsoft AI

| 项目 / 算法 | 公开来源 | 算法方向 | 初步价值 | 当前状态 |
|---|---|---|---|---|
| DeepSpeed | https://github.com/deepspeedai/DeepSpeed | ZeRO、参数/梯度/优化器状态分片、Ulysses 序列并行、offload | 大模型训练内存和并行算法 | DISCOVERED；算法、系统实现和硬件效果需分开审查 |
| TorchScale / DeepNet | https://github.com/microsoft/torchscale | DeepNet 深层 Transformer 缩放与稳定训练、Foundation Transformer/Magneto | 深层网络架构与初始化/缩放 | DISCOVERED；核对论文公式与当前代码实现 |
| UniLM / MiniLM / E5 | https://github.com/microsoft/unilm | 统一预训练、跨层知识蒸馏、紧凑 Transformer、文本嵌入 | 蒸馏、表征学习、检索 | DISCOVERED；按子项目独立固定版本 |
| Trace | https://github.com/microsoft/Trace | execution trace 传播与基于自然语言/奖励/错误反馈的生成式优化 | 非传统反向传播的程序/Agent 优化 | DISCOVERED；研究框架，需检查优化目标、反馈噪声与可复现性 |

## E. Mistral AI

| 项目 / 算法 | 公开来源 | 算法方向 | 初步价值 | 当前状态 |
|---|---|---|---|---|
| mistral-common | https://github.com/mistralai/mistral-common | tokenizer、消息/工具调用规范化、校验与版本兼容 | tokenizer 与对话协议基础设施 | DISCOVERED；偏基础设施，不是单一模型算法 |
| mistral-inference | https://github.com/mistralai/mistral-inference | Mistral 模型推理参考实现 | 解码和模型执行路径参考 | DISCOVERED；仓库已归档，不作为当前生产实现基线 |
| Mixtral / MoE 公开架构 | https://mistral.ai/news/mixtral-of-experts/ | 稀疏专家路由与 top-k 专家激活 | MoE 路由与负载均衡对照研究 | PAPER/REPORT DISCOVERED；需另找可复现的具体代码版本 |

## F. Qwen / Alibaba

| 项目 / 算法 | 公开来源 | 算法方向 | 初步价值 | 当前状态 |
|---|---|---|---|---|
| Qwen3.5 hybrid architecture | https://github.com/QwenLM/Qwen3.8 | Gated Delta Networks + sparse MoE 的混合架构 | 线性/门控状态空间与 MoE 结合 | DISCOVERED；先核对官方报告、实现仓库与模型许可 |
| Qwen 官方模型实现与训练配置 | https://github.com/QwenLM | 模型结构、训练 recipe、推理与多模态实现 | 作为算法来源索引入口 | DISCOVERED；组织级仓库需分页扫描，不宣称已穷尽 |
| DAPO / GRPO 生态实现 | https://github.com/verl-project/verl | 大规模 RL 后训练、异步 rollout、clip-higher、动态采样等相关训练配方 | 推理/训练后训练算法比较 | DISCOVERED；verl 是社区维护、由 ByteDance Seed 发起，不能归为 Qwen 官方代码 |

## G. Anthropic / 可解释性研究

| 项目 / 方法 | 公开来源 | 算法方向 | 初步价值 | 当前状态 |
|---|---|---|---|---|
| Circuit Tracing / Attribution Graphs | https://transformer-circuits.pub/2025/attribution-graphs/methods.html ; https://www.anthropic.com/research/open-source-circuit-tracing | cross-layer transcoder replacement model、归因图、计算路径追踪与干预 | 模型可解释性、因果验证、特征/神经元分析 | PAPER/METHOD DISCOVERED；官方开源工具链与依赖需要单独确认 |
| Sparse feature / SAE analysis | https://transformer-circuits.pub/ | 稀疏特征分解、特征归因与机制分析 | 研究模型内部表征 | PAPER/METHOD DISCOVERED；不等同于可直接复用的完整官方模型训练算法 |

## 第一轮优先级建议

### P0：优先做数学与源码级审查

1. DeepSeek Engram：结构清晰，能与现有 BM25/检索/记忆模块对照；但必须独立实现并加入输入、缓存和哈希边界测试。
2. Moonshot KDA：具有明确状态更新机制，值得与 Mamba/RWKV/线性注意力统一比较。
3. DeepSeek DualPipe：可先做纯 Python 调度模拟器，不依赖 GPU 即可验证调度合法性和理论 bubble。
4. Moonshot MoBA：可先用小张量实现稀疏 block mask 与 dense reference 差分测试。
5. Microsoft DeepSpeed Ulysses / ZeRO：优先拆解算法原理和内存/通信成本模型，再决定是否引入外部依赖。

### P1：后续专项

- AttnRes、FlashMLA、FlashKDA、DeepEP、DeepInfer：硬件/系统依赖强，先源码审查再决定是否建立 CUDA benchmark。
- xFormers、fairseq2、UniLM、MiniLM、E5：适合按子算法拆分，不能把整个框架当成一个算法。
- Circuit Tracing：适合建立解释性算法分支，评估归因图的忠实度与干预有效性。
- OCR 视觉压缩、Mistral tokenizer/common、Trace：按多模态、基础设施和程序优化方向单独审查。

## 许可证与证据边界

- 本批只对公开页面/README 做了初筛。除来源页面明确展示的 DualPipe MIT、Engram Apache-2.0 外，其余许可证统一标记为**待固定版本核验**；即便仓库根目录有许可证，也仍需检查子目录、NOTICE、第三方依赖、模型权重、数据集和专利声明。
- 模型架构论文公开，不代表训练数据、训练配方、模型权重或生产推理代码全部公开。
- 对仓库做目录登记不等于已经克隆或完整读取源码。
- 任何 benchmark 数字都必须记录硬件、软件、模型、数据、batch、序列长度、精度、warm-up、重复次数和原始日志；厂商宣传值不能写成 VANTHEX 实测。
- 未经许可证确认，不复制源码；优先独立实现算法思想并保留来源引用。

## 后续任务

1. 固定每个优先项目的 commit SHA、读取 README、LICENSE、NOTICE、核心算法文件与测试。
2. 为 Engram、KDA、DualPipe、MoBA 分别建立独立源码审查报告。
3. 设计与现有 VANTHEX 算法接口兼容的独立参考实现。
4. 对每个实现增加数学性质、边界条件、随机种子、数值稳定性与差分测试。
5. 只有测试通过后标记 IMPLEMENTED/TESTED；只有可复现基准完成后标记 BENCHMARKED；经比较后才可标记 ADOPTED。
