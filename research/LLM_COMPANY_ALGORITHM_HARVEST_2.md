# 大模型厂商与研究机构公开算法收集（第二批）

> 更新时间：2026-12-18  
> 本批在第一批基础上继续扩大范围，纳入模型厂商、国家级/高校实验室和紧密相关开源研究团队。只登记公开论文、技术报告和公开仓库。DISCOVERED 不代表完整克隆、逐文件审查、复现、benchmark 或采用。

## 1. DeepSeek：补充算子与系统层

| 项目 | 来源 | 算法/系统方向 | 状态 |
|---|---|---|---|
| DeepGEMM | https://github.com/deepseek-ai/DeepGEMM | FP8/FP4/BF16 Tensor Core GEMM、grouped GEMM、MoE fused GEMM、索引器评分、JIT kernel | DISCOVERED；README 已读取；NVIDIA SM90/SM100 与 CUDA 版本约束强 |
| DeepSelect | https://github.com/deepseek-ai/DeepSelect | DSA lightning indexer 与 sampler 的 TopK 专用 kernel；按 dtype、batch、vocab、k 分层优化 | DISCOVERED；README 已读取；只覆盖明确列出的 workload，不可泛化成任意 TopK |
| TileKernels | https://github.com/deepseek-ai/TileKernels | MoE routing、Engram gating、FP8/FP4 cast/dequant、mHC/Sinkhorn、RoPE 等 TileLang kernels | DISCOVERED；README 已读取；仓库标示 MIT，含 NVIDIA/Ascend 后端，硬件与依赖需固定 |
| DeepJIT | https://github.com/deepseek-ai/DeepJIT | xPU kernel JIT 编译基础设施 | DISCOVERED；编译系统而非单个数学算法 |
| 3FS | https://github.com/deepseek-ai/3FS | 面向 AI 训练/推理的高性能分布式文件系统 | DISCOVERED；系统与数据路径候选，不计为模型算法 |

## 2. Qwen / Alibaba：线性注意力与训练内核

| 项目 | 来源 | 算法/系统方向 | 状态 |
|---|---|---|---|
| FlashQLA | https://github.com/QwenLM/FlashQLA | Gated DeltaNet / GDN Chunked Prefill 的融合前向/反向 kernel；自动 intra-card context parallel 与双层 Dual CP | DISCOVERED；README 已读取；仓库标示 MIT；要求 Hopper/Blackwell 等 GPU、CUDA 12.8+、PyTorch 2.8+ |
| Qwen4 / Qwen3.8 架构线 | https://github.com/QwenLM/Qwen4 ; https://github.com/QwenLM/Qwen3.8 | hybrid linear + sparse attention、N-gram embedding、sparse MoE、Muon 优化器 | PAPER/REPORT + MODEL REPO DISCOVERED；分别核对报告、源码、模型权重许可 |
| Qwen3 官方系列 | https://github.com/QwenLM/Qwen3 | thinking/non-thinking、MoE/dense、长上下文、量化与后训练 recipe | MODEL/RECIPE DISCOVERED；不是每个配置都对应新算法 |

注意：FlashQLA 的 README 给出厂商自己的性能测量与硬件配置；这些数字不能记作 VANTHEX 测量结果。其实现与基础 GDN 公式要分开审查。

## 3. THUDM / 清华系研究：推理强化学习与索引复用

| 项目 | 来源 | 算法方向 | 状态 |
|---|---|---|---|
| slime | https://github.com/THUDM/slime | Megatron 训练 + SGLang rollout 的 RL scaling；统一训练、rollout、数据生成、reward/verifier feedback 流 | DISCOVERED；训练系统候选 |
| ReST-MCTS* | https://github.com/THUDM/ReST-MCTS | 过程奖励引导的 MCTS*；从搜索轨迹估计逐步价值，筛选高质量 reasoning trace 并自训练 | DISCOVERED；README 已读取 |
| TreeRL / EPTree | https://github.com/THUDM/TreeRL | on-policy tree search；从高不确定性步骤分支探索推理空间 | DISCOVERED；README 已读取；需审查实现与论文协议是否一致 |
| IndexCache | https://github.com/THUDM/IndexCache | DSA 跨层 index reuse；用校准集贪心选择保留 indexer，或通过多层蒸馏训练共享 indexer | DISCOVERED；README 已读取；仓库标示 Apache-2.0；其加速数字仍属上游报告 |
| LongAlign / LongWriter / LongCite | https://github.com/THUDM/LongAlign ; https://github.com/THUDM/LongWriter ; https://github.com/THUDM/LongCite | 长上下文对齐、长文本生成、长文档引用/证据定位 | DISCOVERED；需按论文与实现拆分具体算法 |
| WebRL / ReST-RL | https://github.com/THUDM/WebRL ; https://github.com/THUDM/ReST-RL | Web agent 环境交互与强化学习、自训练 | DISCOVERED；环境、奖励、策略优化分别审查 |

## 4. InternLM / 上海人工智能实验室生态

| 项目 | 来源 | 算法方向 | 状态 |
|---|---|---|---|
| OREAL | https://github.com/InternLM/OREAL | Outcome-reward RL；best-of-N 正样本行为克隆、负样本奖励重塑、token-level reward 选择关键推理 token | DISCOVERED；README 已读取；需复核论文推导、采样偏差与训练稳定性 |
| LMDeploy / TurboMind | https://github.com/InternLM/lmdeploy | LLM serving、混合精度推理、KV cache、量化和并发调度 | DISCOVERED；README 已读取；系统候选 |
| XTuner V1 | https://github.com/InternLM/xtuner | 超大 MoE 训练引擎、RL 任务执行/agent loop、训练数据与分布式执行 | DISCOVERED；README 已读取 |
| InternLM-Math / SIM-CoT / ARM-Thinker | https://github.com/InternLM/InternLM-Math ; https://github.com/InternLM/SIM-CoT ; https://github.com/InternLM/ARM-Thinker | 数学推理、自一致性/推理搜索、推理训练 | DISCOVERED；分别查论文、代码和评测 |
| Lagent / Agent-FLAN | https://github.com/InternLM/lagent ; https://github.com/InternLM/Agent-FLAN | 工具调用、agent 规划、工具使用微调 | DISCOVERED；系统/训练方法，不混同基础模型结构 |

## 5. OpenBMB / MiniCPM

| 项目 | 来源 | 算法方向 | 状态 |
|---|---|---|---|
| MiniCPM 系列 | https://github.com/OpenBMB/MiniCPM | 小型高能力模型、稀疏 MoE、端侧推理、视觉/音频多模态 | DISCOVERED；README 已读取；模型卡、训练代码与权重许可分开审查 |
| ParamMute | https://github.com/OpenBMB/ParamMute | 识别并抑制对知识检索关键的 FFN 参数，提升 RAG 忠实性 | DISCOVERED；README 已读取；页面标示 MIT；需独立复现对知识遗忘/幻觉的影响 |
| UltraRAG / UltraEval-Audio | https://github.com/OpenBMB/UltraRAG ; https://github.com/OpenBMB/UltraEval-Audio | RAG pipeline 与音频评测 | DISCOVERED；框架/评测，不计为单一算法 |
| CPM.cu | https://github.com/OpenBMB/CPM.cu | CUDA 训练/推理算子与模型系统 | DISCOVERED；逐文件核验范围与硬件依赖 |

## 6. BAAI / FlagOpen：检索与嵌入算法

| 项目 | 来源 | 算法方向 | 状态 |
|---|---|---|---|
| FlagEmbedding / BGE | https://github.com/FlagOpen/FlagEmbedding | dense embedding、reranker、稀疏/混合检索、多模态向量检索、RAG 召回与重排 | DISCOVERED；README 已读取；仓库标示 MIT，但模型权重/训练数据逐项核验 |
| SciSage | https://github.com/FlagOpen/SciSage | 科学文献检索与领域表征 | DISCOVERED；需核对具体论文与数据许可 |
| BGE-VL / MegaPairs | https://github.com/FlagOpen/FlagEmbedding ; https://github.com/VectorSpaceLab/MegaPairs | 多模态图文嵌入与合成配对数据 | DISCOVERED；数据来源、再分发和图像版权单独审查 |

## 7. ByteDance / Seed 研究线索

| 项目 | 来源 | 算法方向 | 状态 |
|---|---|---|---|
| Axion 1.0 | https://github.com/bytedance/axion1_0 | 三阶段 SFT→SFT→RL 的 agent foundation model 训练路线；可验证推理与工具使用 | DISCOVERED；README 已读取；仓库标示 Apache-2.0，数据/模型许可另核 |
| verl | https://github.com/verl-project/verl | PPO/GRPO/RLVR 训练与 rollout 系统 | DISCOVERED；社区项目，不能误记为 ByteDance 专属源码 |
| Seed / RLVR 训练诊断相关工作 | https://github.com/Tencent-Hunyuan/GradLoc | 对 RLVR 训练 collapse 的梯度定位与诊断 | DISCOVERED；GradLoc 属 Tencent Hunyuan，不归 ByteDance；此处只作跨团队对照 |

## 8. Tencent Hunyuan

| 项目 | 来源 | 算法方向 | 状态 |
|---|---|---|---|
| GradLoc | https://github.com/Tencent-Hunyuan/GradLoc | 通过梯度/训练状态白盒诊断定位 RLVR training collapse | DISCOVERED；README 已读取；建立在固定 verl commit 上的 patch，需先固定基线 |
| Hunyuan-A13B | https://github.com/Tencent-Hunyuan/Hunyuan-A13B | 稀疏 MoE 与混合专家模型训练/推理实现 | DISCOVERED；模型实现与权重许可分别审查 |
| DiagSafe / RepoProbe | https://github.com/Tencent-Hunyuan/DiagSafe ; https://github.com/Tencent-Hunyuan/RepoProbe | 模型安全诊断、仓库级代码/工具评测 | DISCOVERED；安全评估与评测工具 |

## 9. Baidu / PaddlePaddle / ERNIE

| 项目 | 来源 | 算法方向 | 状态 |
|---|---|---|---|
| PaddleNLP | https://github.com/PaddlePaddle/PaddleNLP | 大模型训练、无损压缩、高性能推理、模型适配与多硬件支持 | DISCOVERED；README 已读取；仓库标示 Apache-2.0 |
| ERNIE / ERNIEKit | https://github.com/PaddlePaddle/ERNIE | SFT、函数调用训练、多模态训练、padding-free packing、分布式并行 | DISCOVERED；README 已读取；具体模型和数据许可另核 |
| FastDeploy | https://github.com/PaddlePaddle/FastDeploy | 推理部署、算子融合、量化与服务优化 | DISCOVERED；系统候选 |
| PaddleOCR | https://github.com/PaddlePaddle/PaddleOCR | OCR、文档结构理解、视觉文本解析 | DISCOVERED；多模态算法候选，按任务拆解 |

## 10. MiniMax

| 项目 | 来源 | 算法方向 | 状态 |
|---|---|---|---|
| MiniMax-M1 | https://github.com/MiniMax-AI/MiniMax-M1 | Lightning Attention 相关长上下文推理架构与大规模强化学习推理模型 | DISCOVERED；需固定论文、模型配置与实现文件 |
| MiniMax-M2.1 | https://github.com/MiniMax-AI/MiniMax-M2.1 | agentic coding、工具使用、长程规划和多语言软件开发能力 | MODEL/REPORT DISCOVERED；README 标示 Modified-MIT，须按模型许可条款核验 |
| Mini-Agent / OpenAgentCore | https://github.com/MiniMax-AI/Mini-Agent ; https://github.com/MiniMax-AI/OpenAgentCore | agent 执行框架、工具/任务协调 | DISCOVERED；系统方法，不视为基础模型算法 |

## 11. NVIDIA 与硬件厂商算法基础设施

| 项目 | 来源 | 算法方向 | 状态 |
|---|---|---|---|
| Transformer Engine | https://github.com/NVIDIA/TransformerEngine | Transformer FP8/FP4 混合精度、延迟缩放、融合算子与数值格式 | DISCOVERED；需固定仓库和许可证 |
| TensorRT-LLM | https://github.com/NVIDIA/TensorRT-LLM | XQA、KV cache、量化、融合 attention/GEMM、连续批处理与并行推理 | DISCOVERED；系统/内核组合 |
| Megatron-LM | https://github.com/NVIDIA/Megatron-LM | tensor/pipeline/context/expert parallelism、分布式训练调度 | DISCOVERED；系统级算法 |
| CUTLASS | https://github.com/NVIDIA/cutlass | GEMM、矩阵乘、卷积与 GPU tile/layout/warp specialization 算法基础 | DISCOVERED；底层内核基础设施 |
| NeMo / AutoModel | https://github.com/NVIDIA/NeMo ; https://github.com/NVIDIA/Automodel | 预训练、后训练、RL、分布式模型执行 | DISCOVERED；需逐组件拆分算法和许可 |

## 12. 其他厂商/生态的待深挖入口

下列为下一轮继续扫描的官方入口，不代表已完成算法提取：
- AI21 Labs： https://github.com/AI21Labs
- Cohere For AI： https://github.com/CohereForAI
- IBM Granite： https://github.com/ibm-granite
- xAI： https://github.com/xai-org
- Baichuan： https://github.com/baichuan-inc
- 01.AI： https://github.com/01-ai
- Zhipu/THUDM： https://github.com/THUDM
- BAAI： https://github.com/FlagOpen
- StepFun：官方公开仓库和技术报告需进一步定位
- Huawei Noah / Pangu：公开论文、MindSpore 与昇腾实现需单独追踪
- AWS / Amazon：SageMaker、Neuron、Bedrock 公开算法和推理优化资料需单独追踪
- Apple：MLX 与端侧模型算法需独立检索

## 13. 本批审查状态

本批读取了若干重点 README，具体包括 Qwen FlashQLA、DeepSeek TileKernels/DeepGEMM/DeepSelect、THUDM slime/ReST-MCTS/TreeRL/IndexCache、InternLM LMDeploy/XTuner/OREAL、OpenBMB MiniCPM/ParamMute、FlagEmbedding、MiniMax M1/M2.1、Tencent GradLoc、PaddleNLP/ERNIE、ByteDance Axion 1.0、OpenRLHF、Microsoft nnScaler、Meta PurpleLlama 等。

这只是 README 级初审，不是完整源码审查。固定 commit、核心实现文件、测试、根/子目录 LICENSE、NOTICE、依赖、模型权重、训练数据许可仍需逐项核验。特别注意：
- 上游报告的 speedup/accuracy 不是 VANTHEX 实测。
- 框架、kernel、模型架构、训练算法、评测集要分类型，不把整个仓库计成一个算法。
- ByteDance Axion、Tencent GradLoc、THUDM 项目分别归属，不因使用相同 RL 框架就混淆作者/组织。
- MiniMax M2.1 的 Modified-MIT 不是默认等同标准 MIT。
- 公开模型权重不代表训练数据公开，也不代表可任意再分发。
- 只在许可证确认后复制源码；优先独立实现公开数学思想。

## 14. 后续全量扫描流程

1. 逐个官方组织分页枚举全部 public repositories，按模型架构、训练、后训练/RL、推理 kernel、量化、检索、数据策展、评测分类。
2. 对每个候选固定 commit SHA，并读取 README、LICENSE、NOTICE、核心算法源码、测试与 benchmark。
3. 对论文方法抽取数学定义、伪代码、复杂度、假设和适用边界。
4. 建立最小独立参考实现，加入手算/差分/性质/数值稳定/边界测试。
5. 在可用硬件上复现，再按统一基准比较；没有硬件条件的先做 CPU/reference correctness，不虚构 GPU 性能。
6. 维护 DISCOVERED → SOURCE_REVIEWED → IMPLEMENTED → TESTED → BENCHMARKED → ADOPTED 状态流。
