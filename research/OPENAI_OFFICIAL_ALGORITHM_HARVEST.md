# OpenAI 官方公开算法专项收集

> 范围限定为 OpenAI 官方组织公开仓库、OpenAI 官方研究论文/技术报告及其明确公开的算法说明。
>
> 本文只记录可公开核验的材料。**OpenAI 未公开的模型内部算法、训练配方、权重、系统提示或服务端实现不在可获取范围内**；不能从产品表现反推内部算法。论文公开但没有完整代码的内容单独标记，不能写成“已获得源码”。

## 1. 主要官方代码来源与许可证初核

| 官方仓库 | 主要算法/技术 | 本轮根 LICENSE 状态 | 维护/复用注意 |
|---|---|---|---|
| [openai/baselines](https://github.com/openai/baselines) | DQN、PPO2、A2C、ACKTR、TRPO 等强化学习基线 | MIT | README 标记 Maintenance；依赖较旧，适合作为算法对照 |
| [openai/spinningup](https://github.com/openai/spinningup) | VPG、TRPO、PPO、DDPG、TD3、SAC；策略梯度与 Actor-Critic 教学实现 | MIT | 教学/研究资源；逐算法核对实现和实验设置 |
| [openai/gym](https://github.com/openai/gym) | 强化学习环境接口与基准环境，不是算法库本身 | 根 LICENSE 本轮未成功读取 | 仓库已归档；官方 README 指向 Gymnasium 作为后续维护替代 |
| [openai/procgen](https://github.com/openai/procgen) | 程序化生成环境、泛化与样本效率评测 | MIT | 环境/基准，不应误记为学习算法 |
| [openai/whisper](https://github.com/openai/whisper) | 多任务 Transformer seq2seq、语音识别、语音翻译、语言识别、VAD | MIT | 官方公开推理代码；训练数据和完整训练基础设施并非全部随仓库公开 |
| [openai/tiktoken](https://github.com/openai/tiktoken) | Byte-level BPE、快速 tokenization、编码/解码 | MIT | 有模型编码映射；不要将 tokenizer 等同于语义理解算法 |
| [openai/CLIP](https://github.com/openai/CLIP) | 图文对比学习、双编码器、零样本分类 | MIT | 模型代码公开；训练数据与训练全流程需要单独核验 |
| [openai/guided-diffusion](https://github.com/openai/guided-diffusion) | DDPM、classifier guidance、条件扩散采样 | MIT | 依赖 improved-diffusion 基础代码 |
| [openai/improved-diffusion](https://github.com/openai/improved-diffusion) | Improved DDPM、学习方差、余弦噪声日程、重要性采样 VLB | MIT | 论文与代码对照 |
| [openai/consistency_models](https://github.com/openai/consistency_models) | Consistency Training、Consistency Distillation、少步采样 | MIT | 仓库 README 说明基于 guided-diffusion |
| [openai/glide-text2im](https://github.com/openai/glide-text2im) | 文本条件扩散、Classifier-Free Guidance、图像修补 | MIT | 模型卡和权重用途限制需单独核对 |
| [openai/point-e](https://github.com/openai/point-e) | 文本/图像条件 3D 点云生成、点云到网格的 SDF 回归 | MIT | 生成算法与 P-FID/P-IS 评测可分开提取 |
| [openai/shap-e](https://github.com/openai/shap-e) | 条件 3D 隐式函数生成 | MIT | 需检查模型卡、权重和数据条款 |
| [openai/jukebox](https://github.com/openai/jukebox) | 分层 VQ-VAE、Transformer 音乐生成 | Noncommercial Use License | **非商业许可**；不可当作 MIT/Apache 代码复用 |
| [openai/human-eval](https://github.com/openai/human-eval) | 代码生成评测、pass@k、执行测试框架 | MIT | 仓库标记 Deprecated；运行不可信生成代码必须使用隔离沙箱 |
| [openai/evals](https://github.com/openai/evals) | LLM 评测框架、评测任务与评分流程 | 本轮根 LICENSE 未成功读取 | 评测代码和评测数据需分别核验 |
| [openai/simple-evals](https://github.com/openai/simple-evals) | MMLU、GPQA、MATH、HumanEval、SimpleQA、BrowseComp 等评测实现 | MIT | README 标注 2025 年 7 月起不再为新模型/新基准更新 |
| [openai/gpt-oss](https://github.com/openai/gpt-oss) | 开放权重模型参考推理、PyTorch/Triton/Metal 实现、工具参考实现 | Apache-2.0（仓库代码） | 模型权重另有模型许可/使用条款；必须区分代码许可与权重许可 |
| [openai/harmony](https://github.com/openai/harmony) | 对话消息序列化格式、通道、工具调用与结构化输出协议 | Apache-2.0 | 是协议/格式规范，不是模型推理算法 |
| [openai/gpt-oss-safeguard](https://github.com/openai/gpt-oss-safeguard) | 基于推理模型的安全策略分类与内容判定参考 | Apache-2.0（仓库代码） | 模型权重和代码许可分别核验 |

**许可证初核说明：** 本轮通过 GitHub 读取上述仓库根 LICENSE 文件；Gym 和 Evals 的根 LICENSE 未成功读取，不能视为无许可证或默认允许复用。子目录、第三方依赖、数据集、模型权重和模型卡条款仍需分别审查。Jukebox 明确不是宽松开源许可。

## 2. 强化学习与策略优化

### 2.1 OpenAI Baselines
README 将其定位为高质量强化学习算法实现集合。源码可重点审查：
- DQN 及其变体；
- PPO / PPO2；
- A2C；
- ACKTR；
- TRPO；
- 向量化环境、并行 rollout、经验回放、优势估计与策略更新。

PPO2 源码暴露了常见工程超参数：并行环境步数、minibatch、epoch、clip range、GAE 参数、熵系数、value loss 系数和梯度裁剪。移植时必须把算法定义与特定 TensorFlow/环境工程实现分开。

### 2.2 Spinning Up
优先研究：
- VPG（Vanilla Policy Gradient）；
- TRPO（Trust Region Policy Optimization）；
- PPO（Proximal Policy Optimization）；
- DDPG（Deep Deterministic Policy Gradient）；
- TD3（Twin Delayed DDPG）；
- SAC（Soft Actor-Critic）；
- GAE（Generalized Advantage Estimation）；
- Replay Buffer、目标网络、熵正则化、策略/价值函数分离。

适合建立统一的 RL 对照实验：同环境、同网络容量、同训练步数、同随机种子集合，比较样本效率、回报方差、稳定性和 wall-clock 时间。

### 2.3 官方公开研究论文：PPO / RLHF / 推理时计算
- PPO：OpenAI 2017 年公开算法及代码，核心是对策略更新幅度进行裁剪约束的策略梯度优化。<https://openai.com/index/openai-baselines-ppo/>
- InstructGPT / RLHF：公开文章说明监督微调、偏好比较、奖励模型和 PPO 优化组成的训练流程。<https://openai.com/index/instruction-following/>
- Process Supervision：按推理步骤提供监督/奖励，而非只评估最终答案。<https://openai.com/index/improving-mathematical-reasoning-with-process-supervision/>
- o1 reasoning：官方文章披露大规模强化学习与 test-time compute 扩展的研究结论，但没有发布完整 o1 训练源码或完整算法配方。<https://openai.com/index/learning-to-reason-with-llms/>
- Deep Research：官方说明其使用端到端强化学习训练多步浏览、工具使用、回溯和综合研究轨迹；不是公开可复制的完整内部实现。<https://openai.com/index/introducing-deep-research/>

## 3. 语言、编码与模型推理基础

### 3.1 tiktoken / BPE
提取点：
- Byte Pair Encoding；
- byte-level tokenization；
- reversible encode/decode；
- vocabulary / merge-rank lookup；
- special token handling；
- 高性能 Rust 核心与 Python API。

VANTHEX 可独立实现 tokenizer 研究版本，使用公开语料构造词表，测试 Unicode、任意字节、中文、混合语言、特殊 token 和往返一致性。OpenAI 特定模型的词表/编码配置应遵循其公开文件许可和兼容性说明。

### 3.2 Harmony
提取点：
- 消息边界与角色编码；
- channel metadata；
- tool routing；
- constrained/structured output；
- 多模态 token 标记；
- 消息结束、回合结束和交接控制流的区别。

Harmony 是序列化协议与控制流格式，不是“思考算法”。可用于研究结构化对话协议，但不能据此推断未公开的服务端调度实现。

### 3.3 GPT-OSS 参考推理实现
官方仓库公开：
- 教育用途 PyTorch 参考推理；
- 基于 PyTorch + Triton 的优化推理实现；
- Apple Silicon Metal 实现；
- CUDA Graphs 与基础缓存；
- 浏览器工具和无状态 Python 工具参考实现；
- 兼容 Responses API 的服务示例。

可提取的工程方向：权重加载、KV cache、注意力与矩阵算子、量化/数值格式、批处理、CUDA Graph、Metal kernel、工具协议适配。**必须在具体源码文件层面确认每一项是否存在及其实际实现，不能只凭 README 推断算法细节。**

## 4. 视觉、扩散与 3D 生成

### 4.1 CLIP
- 图像编码器与文本编码器；
- 对比学习目标；
- 图文配对嵌入空间；
- cosine similarity / temperature-scaled logits；
- zero-shot classification；
- 图文检索与跨模态相似性。

### 4.2 Diffusion 家族
- Improved DDPM：学习方差、噪声日程、重要性采样 VLB。
- Guided Diffusion：分类器条件引导和扩散采样。
- GLIDE：文本条件扩散、classifier-free guidance、inpainting。
- Consistency Models：Consistency Training、Consistency Distillation、快速少步生成。

必须分清训练目标、反向采样器、噪声调度、guidance 和模型架构；它们不是同一个“扩散算法”。

### 4.3 3D 生成
- Point-E：条件点云生成；SDF 回归辅助点云/网格处理。
- Shap-E：条件隐式 3D 表示生成。

这些属于模型/生成系统，不应与传统几何算法（凸包、最近点、网格布尔等）混为一类。

## 5. 语音与音乐

### Whisper
README 明确描述其为多任务 Transformer encoder-decoder：
- 多语言语音识别；
- 语音翻译；
- 语言识别；
- voice activity detection；
- 任务通过特殊 token 统一表示。

可独立研究的算法组件：log-Mel 特征、encoder-decoder Transformer、序列解码、beam search / sampling、时间戳对齐和任务 token。具体实现细节需继续从源码定位，训练语料和完整训练系统并未因开源推理仓库而全部公开。

### Jukebox
- 分层 VQ-VAE / 离散音频编码；
- 自回归 Transformer；
- 多尺度音乐序列生成；
- 条件音乐/歌词生成。

**限制：根 LICENSE 为 Noncommercial Use License。** 可做文献和算法思想分析；任何源码复用、改编、分发或商业用途必须先逐条审查许可，不应直接复制到可商业使用的 VANTHEX 核心。

## 6. 评测、验证与安全

### HumanEval
- Code generation benchmark；
- unit-test based functional correctness；
- pass@k 估计；
- 任务采样与代码执行隔离。

安全要求：生成代码是不可信输入，必须在隔离环境运行；不能把仓库中历史执行脚本直接用于生产环境。

### Evals / Simple Evals
- 基准任务定义；
- prompt / sampling 配置；
- exact match、数值答案和代码测试评分；
- 多次采样、pass@k、聚合指标；
- 基准数据版本与结果可复现记录。

Simple Evals 的 README 已明确 2025-07 起不再更新新模型/新基准；HumanEval README 标记 deprecated。历史结果不能与不同提示词、不同采样预算、不同版本的结果直接横比。

### Safety / Monitorability
- Process supervision：步骤级监督信号。
- Chain-of-thought monitorability：评估推理过程是否可监测，研究 test-time compute、RL 和预训练规模的影响。
- GPT-OSS Safeguard：按给定策略进行内容分类与安全推理。

安全分类模型是特定任务系统，不等于通用安全证明；评估数据、误报/漏报、分布偏移和对抗测试必须单独建立。

## 7. OpenAI 官方算法候选池（去重后）

| 算法/技术 | 来源 | 建议优先级 | 备注 |
|---|---|---|---|
| PPO / PPO2 | Baselines / PPO 论文 | P0 | VANTHEX 有基础优化，但需要 RL 版本完整实现 |
| TRPO | Baselines / Spinning Up | P1 | 信赖域策略优化 |
| VPG + GAE | Spinning Up | P1 | 策略梯度与优势估计 |
| DQN variants | Baselines | P1 | 价值学习与经验回放 |
| DDPG / TD3 | Spinning Up | P1 | 连续动作控制 |
| SAC | Spinning Up | P0 | 最大熵 Actor-Critic |
| Procgen generalization benchmark | Procgen | P1 | 测试泛化，不是学习算法 |
| BPE tokenizer | tiktoken | P0 | 字节级子词编码 |
| CLIP contrastive objective | CLIP | P0 | 跨模态对比学习 |
| Improved DDPM | improved-diffusion | P1 | 学习方差与噪声日程 |
| Classifier Guidance | guided-diffusion | P1 | 条件扩散引导 |
| Classifier-Free Guidance | GLIDE | P1 | 无分类器引导 |
| Consistency Training | consistency_models | P1 | 一致性训练 |
| Consistency Distillation | consistency_models | P1 | 少步生成蒸馏 |
| Point-cloud generation | Point-E | P2 | 3D 点云生成 |
| Implicit 3D generation | Shap-E | P2 | 3D 隐式表示 |
| Whisper multitask seq2seq | Whisper | P1 | 语音多任务序列模型 |
| Hierarchical VQ-VAE + Transformer | Jukebox | P2 | 许可限制严格 |
| pass@k estimator | HumanEval | P0 | 代码生成评测 |
| LLM task evaluation harness | Evals / Simple Evals | P0 | 评测框架 |
| Process supervision | OpenAI paper | P1 | 训练研究方向，完整内部训练代码未公开 |
| RL for reasoning / test-time compute | OpenAI paper | P1 | 论文披露，不代表完整实现公开 |
| Harmony serialization | Harmony | P1 | 协议，不是推理算法 |
| GPT-OSS inference reference | gpt-oss | P1 | 公开模型参考实现，权重许可另查 |

## 8. 重要的非公开边界

以下不能列为“已获取的 OpenAI 官方算法源码”：
- ChatGPT / GPT-4 / GPT-5 / o-series 的完整模型架构、训练配方和训练数据流水线（除明确公开部分外）；
- OpenAI 生产服务的完整推理调度、路由、缓存和内部安全系统；
- 未公开的奖励模型、内部评测集、训练数据和模型权重；
- 论文只给出结论或高层描述、没有足够细节复现的内部方法。

对公开论文，只能记录论文明确给出的目标函数、算法步骤、实验设定与限制；缺失细节标记为“未公开/不可复现”，不自行补成官方实现。

## 9. 下一轮逐源码审查顺序

1. PPO2、TRPO、SAC、TD3：先从 Baselines / Spinning Up 定位核心源码与公式。
2. tiktoken：BPE 构建、编码路径、缓存、特殊 token 和 Unicode 测试。
3. CLIP：对比损失、温度参数、零样本分类和检索评测。
4. Improved DDPM / Consistency Models：噪声调度、训练目标、采样器和数值误差。
5. Whisper：前后处理、模型接口、解码和时间戳处理。
6. HumanEval / Evals：pass@k、评测偏差、执行隔离和复现实验。
7. GPT-OSS：公开参考推理实现的 attention、cache、batching、Triton/Metal 路径。
8. Point-E / Shap-E / Jukebox：仅在完成模型许可与资源需求核查后进入实现评估。

每个候选算法都必须形成单独审查卡：数学定义、输入输出、复杂度、数值稳定性、边界行为、参考实现、许可、正确性测试、benchmark。没有同条件数据支持，不声称 VANTHEX 版本更快或更好。

## 10. 本轮状态

- OpenAI 官方组织公开仓库初筛：已完成一轮。
- 主要仓库 README/算法文档读取：已完成一轮。
- 上表仓库根 LICENSE 初核：已完成一轮；Gym、Evals 未能读取根 LICENSE。
- 官方研究论文/技术说明初筛：已完成一轮。
- 全部 OpenAI 组织仓库穷尽式扫描：未完成。
- 所有源码逐文件审查：未完成。
- 源码复制/移植到 VANTHEX：本轮未进行。
- 新算法实现与测试：本轮未进行。
