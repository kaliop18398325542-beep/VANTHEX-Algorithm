# 大模型厂商与研究机构公开算法收集（第三批）

> 更新时间：2026-12-18  
> 本批以组织仓库检索和固定文件读取为基础，补充 Cohere Labs、AI21、IBM Granite、xAI、Apple MLX、Huawei Noah's Ark Lab、StepFun、AWS Neuron、Baichuan、01.AI。此文档是公开候选索引，不等于完整算法全集。

## 1. Cohere / Cohere Labs

| 项目 | 来源 | 研究方向 | 当前证据状态 |
|---|---|---|---|
| Aya / Tiny Aya 技术报告 | https://github.com/Cohere-Labs/tiny-aya-tech-report | 多语言指令数据、跨语言泛化与多语言模型研究 | DISCOVERED；需进一步读论文、数据卡与训练脚本 |
| Aya CLI | https://github.com/Cohere-Labs/aya-cli | Aya 模型交互/实验工具 | TOOL，不计为算法 |
| Multilingual LLM Evaluation Checklist | https://github.com/Cohere-Labs/multilingual-llm-evaluation-checklist | 多语言 LLM 评估维度与检查清单 | EVALUATION，不计为训练算法 |

说明：旧组织 Cohere-For-AI 页面已声明研究组织迁移至 Cohere-Labs，旧组织页没有公开仓库；本批以 Cohere-Labs 当前组织为入口。尚未将模型 API 或闭源 Command 系列内部实现当作公开算法。

## 2. AI21 Labs

组织仓库检索可见约 30 个公开项目，研究价值较高的候选包括：

| 项目 | 来源 | 研究方向 | 当前证据状态 |
|---|---|---|---|
| FACTOR | https://github.com/AI21Labs/factor | FACTOR 论文代码与数据；需确认数据、模型及代码各自许可 | DISCOVERED；归档项目 |
| SenseBERT | https://github.com/AI21Labs/sense-bert | 结合词义/词汇知识的预训练表示学习 | DISCOVERED；归档项目 |
| In-Context RALM | https://github.com/AI21Labs/in-context-ralm | 检索增强语言模型的 in-context 检索机制 | DISCOVERED；归档项目 |
| Parallel Context Windows | https://github.com/AI21Labs/Parallel-Context-Windows | 并行上下文窗口/长上下文处理研究 | DISCOVERED；归档项目 |
| PMI Masking | https://github.com/AI21Labs/pmi-masking | 基于 PMI 的预训练掩码策略研究 | DISCOVERED；归档项目 |
| AI21 Tokenizer | https://github.com/AI21Labs/ai21-tokenizer | tokenizer 工具与模型文本预处理 | TOOL |
| DeepAgents | https://github.com/AI21Labs/deepagents | 基于 LangGraph 的 agent harness；该仓库为 fork，不能直接归为 AI21 原创算法 | FORK/TOOL |

## 3. IBM Granite / IBM Research

| 项目 | 来源 | 研究方向 | 当前证据状态 |
|---|---|---|---|
| Granite 4.2 Language Models | https://github.com/ibm-granite/granite-4.2-language-models | Granite dense LLM 家族、推理后训练与量化模型发布 | MODEL/RECIPE；README 已读取；模型权重页面声明 Apache-2.0，代码目录许可仍需核验 |
| Granite Time Series Foundation Models | https://github.com/ibm-granite/granite-tsfm | PatchTST、PatchTSMixer、TinyTimeMixer 等时序基础模型的训练、迁移学习和推理工具 | MODEL/TOOL；README 已读取 |
| TinyTimeMixer (TTM) | https://github.com/ibm-granite/granite-tsfm/tree/main/tsfm_public/models/tinytimemixer | 小参数量时序预测基础模型、zero-shot/few-shot forecasting | MODEL/ALGORITHM CANDIDATE；模型卡和论文需单独审查 |
| Granite Guardian | https://github.com/ibm-granite/granite-guardian | 输入/输出风险识别与安全评估模型 | MODEL/EVALUATION |
| Granite Embedding Models | https://github.com/ibm-granite/granite-embedding-models | 文本向量表示与检索 | MODEL |

注意：Granite 4.2 README 所述模型权重 Apache-2.0 不自动覆盖整个代码仓库、训练数据或依赖。TTM 的 README 声明其为小型预训练时序模型；具体模型权重、数据来源和再分发条件待核验。

## 4. xAI

| 项目 | 来源 | 研究方向 | 当前证据状态 |
|---|---|---|---|
| Grok-1 | https://github.com/xai-org/grok-1 | JAX/Haiku 的 314B、8-expert MoE 参考加载与推理实现；公开实现明确说明 MoE 层不是高效 kernel 实现，主要用于验证模型正确性 | SOURCE/WEIGHTS PUBLIC；README 与 LICENSE.txt 已读取；Apache-2.0 |

重要区分：Grok-1 仓库只提供加载/运行公开权重的参考代码，不能据此推断 Grok 线上服务的完整训练算法、推理系统或后续模型内部实现已公开。

## 5. Apple ML Research / MLX

| 项目 | 来源 | 研究方向 | 当前证据状态 |
|---|---|---|---|
| MLX | https://github.com/ml-explore/mlx | Apple Silicon 统一内存上的数组/机器学习框架；自动微分、自动向量化、计算图优化、lazy evaluation、动态计算图 | README 与根 LICENSE 已读取；MIT |
| MLX Examples | https://github.com/ml-explore/mlx-examples | Transformer 训练、LoRA/QLoRA、MoE、T5/BERT、扩散模型等参考实现 | EXAMPLES |
| MLX LM | https://github.com/ml-explore/mlx-lm | MLX 上的 LLM 推理、微调和量化工具 | TOOL/IMPLEMENTATION |
| MLX Swift / MLX Swift LM | https://github.com/ml-explore/mlx-swift ; https://github.com/ml-explore/mlx-swift-lm | Swift API 与 LLM/VLM 模型实现 | FRAMEWORK/IMPLEMENTATION |

MLX 是框架与计算运行时，不是单一神经网络算法。若移植到 VANTHEX，应把自动微分、图变换、内存语义和算子后端分别评估；Apple Silicon 的统一内存优势不能直接外推到 CUDA 或 CPU-only 环境。

## 6. Huawei Noah's Ark Lab / MindSpore

| 项目 | 来源 | 研究方向 | 当前证据状态 |
|---|---|---|---|
| HEBO | https://github.com/huawei-noah/HEBO | Heteroscedastic Evolutionary Bayesian Optimization；贝叶斯优化与异方差建模 | README 已读取；MCBO 子目录明确 MIT，其他子项目逐项核验 |
| MCBO | https://github.com/huawei-noah/HEBO/tree/master/MCBO | 混合变量/组合变量贝叶斯优化组件与 benchmark；包括 GP overlap/diffusion/random-tree kernels、GA/SA/local search、EI/LCB/Thompson Sampling、trust region | README 已读取；子项目声明 MIT |
| NAP | https://github.com/huawei-noah/HEBO/tree/master/NAP | Neural Acquisition Process；Transformer Neural Processes 元贝叶斯优化 | README 已读取；依赖与第三方 MetaBO 许可需单独核验 |
| RDUCB | https://github.com/huawei-noah/HEBO/tree/master/RDUCB | Random Decomposition UCB，高维贝叶斯优化 | DISCOVERED |
| SparsePO | https://github.com/huawei-noah/HEBO/tree/master/SparsePO | 通过 sparse token masks 控制 LLM 偏好对齐 | DISCOVERED |
| EM-LLM | https://github.com/huawei-noah/HEBO/tree/master/EM-LLM | 面向长上下文的 episodic memory 机制 | DISCOVERED |
| PanGu-α / PMLM / TinyBERT / DynaBERT / CAME | https://github.com/huawei-noah/Pretrained-Language-Model | 大规模中文预训练、概率掩码语言模型、知识蒸馏、动态宽度/深度、压缩量化与置信度引导内存优化器 | README 已读取；根 LICENSE 文件未在本次路径核验成功，禁止据此推断统一许可 |

Huawei Noah 的 HEBO 仓库聚合多个独立研究子项目。必须逐子目录审查 LICENSE、第三方依赖和论文协议，不能把仓库总览页中提到的所有算法视为一个统一许可证下的同一代码包。

## 7. StepFun

| 项目 | 来源 | 研究方向 | 当前证据状态 |
|---|---|---|---|
| StepTronOSS | https://github.com/stepfun-ai/SteptronOss | 模块化 SFT/RLVR/评测训练框架、实验配置验证、多任务编排、可替换算子优化 | README 与根 LICENSE 已读取；Apache-2.0 |
| PaCoRe | https://github.com/stepfun-ai/PaCoRe | 并行/协作式推理研究候选 | DISCOVERED；需核对论文与代码实现 |
| Step-3.5-Flash / Step-3.7-Flash / Step-5-Preview | https://github.com/stepfun-ai | 模型架构、模型权重与推理样例 | MODEL；不将模型发布仓库直接算作算法实现 |
| Step-Audio / Step-Audio2 / Step-Audio-R1 | https://github.com/stepfun-ai | 语音理解、生成与语音交互模型 | MODEL/RESEARCH CANDIDATE |
| Step-Video-T2V / Step1X-Edit / Step1X-3D | https://github.com/stepfun-ai | 视频生成、图像编辑、3D 生成 | MODEL/RESEARCH CANDIDATE |
| GEBench | https://github.com/stepfun-ai/GEBench | 评测基准 | EVALUATION |

StepTronOSS README 明确支持 SFT、RLVR 与评测工作流，并可通过算子替换接入 flash-attn、grouped GEMM 等加速组件。它是训练系统，不应把配置编排框架本身误称为新优化算法。

## 8. AWS Neuron

| 项目 | 来源 | 研究方向 | 当前证据状态 |
|---|---|---|---|
| NeuronX Distributed | https://github.com/aws-neuron/neuronx-distributed | Neuron/XLA 设备上的分布式训练与推理；Tensor Parallel 等模型切分技术 | README 与根 LICENSE 已读取；MIT No Attribution |
| NeuronX Distributed Training | https://github.com/aws-neuron/neuronx-distributed-training | 分布式训练组件与大模型并行训练 | DISCOVERED |
| NeuronX Distributed Inference | https://github.com/aws-neuron/neuronx-distributed-inference | 分布式推理与模型切分 | DISCOVERED |
| NKI Library / NKI Samples | https://github.com/aws-neuron/nki-library ; https://github.com/aws-neuron/nki-samples | Neuron Kernel Interface 自定义硬件算子与示例 | KERNEL/TOOL |
| NKI MoE | https://github.com/aws-neuron/nki-moe | MoE 专项 kernel/算子实现 | KERNEL CANDIDATE |
| TorchTitan Neuron | https://github.com/aws-neuron/torchtitan-neuron | TorchTitan 训练栈面向 Neuron 的适配 | SYSTEM/FORK/PORT |

NeuronX Distributed 根许可证 MIT No Attribution 已读取；不能据此覆盖其他 AWS Neuron 仓库。相关实现高度依赖 Neuron SDK、硬件和 XLA 版本，必须先记录可用设备和兼容矩阵。

## 9. Baichuan

| 项目 | 来源 | 研究方向 | 当前证据状态 |
|---|---|---|---|
| Baichuan-M3-235B | https://github.com/baichuan-inc/Baichuan-M3-235B | 医疗增强 LLM；SPAR 分段流水线强化学习、Fact-Aware RL、过程级奖励、事实验证缓存、Gated Eagle3 speculative decoding、W4 量化 | README 已读取；页面标示 Apache-2.0；技术报告/权重/数据分别核验 |
| Baichuan-Audio | https://github.com/baichuan-inc/Baichuan-Audio | 端到端语音交互；离散音频 tokenizer、8 层 RVQ、文本/音频 token 交错生成、flow-matching audio decoder | README 与根 LICENSE 已读取；Apache-2.0 |
| Baichuan-M1-14B / M2-32B / Omni-1.5 | https://github.com/baichuan-inc | 模型系列入口 | MODEL；需逐个审查 README、权重和许可 |
| Baichuan2 | https://github.com/baichuan-inc/Baichuan2 | 预训练模型、微调与推理部署 | MODEL/RECIPE；README 已发现，许可需逐项核验 |

Baichuan-M3 README 中的医疗性能比较和加速数字均属于上游自报结果，尚未由 VANTHEX 独立验证。SPAR 与 Fact-Aware RL 是本批高优先级源码审查候选；医疗数据和评测集不可因模型仓库公开而默认可再分发。

## 10. 01.AI

| 项目 | 来源 | 研究方向 | 当前证据状态 |
|---|---|---|---|
| Yi / Yi-1.5 | https://github.com/01-ai/Yi ; https://github.com/01-ai/Yi-1.5 | 开放权重语言模型、长上下文、指令与推理能力 | MODEL/RECIPE；模型卡声明 Apache-2.0，代码/权重/数据需分开审查 |
| Yi-Coder | https://github.com/01-ai/Yi-Coder | 小于 10B 参数代码模型，长上下文与多语言代码建模 | README 已读取；仓库根 LICENSE 路径未找到，模型权重许可需另核 |
| LLaVA | https://github.com/01-ai/LLaVA | 多模态视觉语言模型 | FORK/ECOSYSTEM；需追踪上游与实际改动，不能直接算作 01.AI 原创算法 |
| Descartes | https://github.com/01-ai/Descartes | 数学/形式化相关研究工具候选 | DISCOVERED；需进一步读 README 与代码 |

## 11. 本批组织仓库枚举边界

通过 GitHub 仓库搜索工具取得了以下组织的公开仓库结果页/搜索结果：AI21Labs（约 30 项）、ibm-granite（约 26 项）、xai-org（12 项）、huawei-noah（23 项）、stepfun-ai（约 33 项）、ml-explore（11 项）、aws-neuron（约 33 项）、01-ai（13 项）、baichuan-inc（10 项）。这些数字是本次搜索返回的可见条目数，不保证覆盖组织所有分页、隐藏仓库、子组织或后续新仓库。Cohere-For-AI 旧组织已迁移；Cohere-Labs 的本批检索确认了 tiny-aya-tech-report、aya-cli、multilingual-llm-evaluation-checklist 等公开项目。

## 12. 本批状态与下一步

### 已完成
- 完成以上组织的公开仓库发现与候选分类。
- 读取并检查了 MLX、StepTronOSS、NeuronX Distributed 的 README 与根 LICENSE。
- 读取 Grok-1 README 与 LICENSE.txt；读取 Huawei Pretrained-Language-Model 总览 README；读取 HEBO 总览 README；读取 IBM Granite TSFM 与 Granite 4.2 README；读取 Baichuan-M3、Baichuan-Audio、Yi-Coder README。
- 识别了若干需要避免误归类的项目：AI21Labs/deepagents 是 fork；01-ai/LLaVA 需检查上游关系；NeuronX/TorchTitan 是硬件适配系统；MLX 是框架；Grok-1 是公开权重参考实现。

### 尚未完成
- 尚未对本批所有候选固定 commit 并逐文件审查核心算法实现。
- 尚未完成所有项目根/子目录 LICENSE、NOTICE、依赖、专利、数据集与权重许可审计。
- 尚未下载/复现算法、尚未加入 VANTHEX 实现、尚未新增测试、尚未运行统一 benchmark、尚未采用任何本批候选。
- 不宣称已获取厂商私有模型、内部训练 recipe、闭源生产代码或非公开训练数据。

### 建议源码审查优先级
1. Huawei HEBO/MCBO：算法面广，适合抽取贝叶斯优化、混合变量优化与 acquisition primitives。
2. Baichuan-M3：SPAR 与 Fact-Aware RL，先检查公开训练代码是否完整，再决定可复现范围。
3. StepTronOSS：重点审查 RLVR 训练流程、配置验证、rollout/训练边界与可替换算子。
4. Apple MLX：拆解 lazy graph、autodiff、unified-memory runtime；仅在 Apple Silicon 测试环境评估性能。
5. IBM TTM/PatchTST/PatchTSMixer：拓展时序建模方向，使用统一时序数据切分与指标。
6. Cohere Aya：重点审查多语言数据策展与评测协议，不默认下载或再分发原始数据。
7. AWS Neuron / xAI Grok-1：作为硬件后端和 MoE 参考实现，先验证设备依赖与数学正确性。

## 13. 证据与许可证规则

- DISCOVERED：仅确认公开项目存在。
- README_REVIEWED：已读取 README，仍未等于源码审查。
- SOURCE_REVIEWED_PARTIAL：仅在指定固定版本、文件范围内完成部分源码审查。
- LICENSE_ROOT_READ：仅读取根许可证；不代表子目录、依赖、数据或权重许可证相同。
- IMPLEMENTED / TESTED / BENCHMARKED / ADOPTED：必须分别有代码提交、测试记录、可复现 benchmark 或明确采用记录支持。
- 任何上游报告的准确率、吞吐、延迟、显存节省和加速百分比，必须标记为上游报告值；不能写成 VANTHEX 的实测结论。
