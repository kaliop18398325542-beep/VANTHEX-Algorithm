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


## Google / Google Research / Google DeepMind 专项来源

本专项已新增完整提取记录： [GOOGLE_ALGORITHM_HARVEST.md](GOOGLE_ALGORITHM_HARVEST.md)。

本轮已读取 README/算法文档及根 LICENSE 的来源：
- `google/or-tools` — 组合优化、CP-SAT、Glop、PDLP、背包、装箱、TSP、VRP、图最短路、最大流、最小费用流、指派。
- `google/graph-mining` — 大规模层次聚类、并行相关聚类、Affinity Clustering、图划分。
- `google/vizier` — 黑盒优化、超参数优化、分布式试验。
- `google/learned_optimization` — 学习型优化器、元学习、ES、PES。
- `google/jaxopt` — 可微分优化、隐式微分（已停止维护，谨慎参考）。
- `google/network-opt` — 拓扑网络优化搜索。
- `google/applied-data-structures-algorithms` — 数据结构与算法课程代码。
- `google-deepmind/clrs` — CLRS 经典算法推理基准与算法轨迹。
- `google-deepmind/open_spiel` — Minimax、Alpha-Beta、MCTS、UCT、博弈论优化等。
- `google/XNNPACK` — 神经网络推理算子、SIMD、量化与性能优化。
- `google/highway` — 可移植 SIMD/vector 算法基础设施。
- `google/guava` — 集合、图、哈希、字符串与并发数据结构工具。
- `google-research/google-research` — Google Research 多领域开源研究代码库（规模庞大，按子目录专项核验）。

许可证状态：上述仓库根 LICENSE 已在本轮读取；仍需对具体子目录、NOTICE、第三方依赖、数据集和模型权重逐项核验。不得将“根许可证已读取”扩大解释为所有子目录与依赖均已获准复用。


## OpenAI 官方公开算法专项来源

专项记录：[OPENAI_OFFICIAL_ALGORITHM_HARVEST.md](OPENAI_OFFICIAL_ALGORITHM_HARVEST.md)。

已初筛的 OpenAI 官方仓库：
- `openai/baselines`、`openai/spinningup`：PPO、TRPO、SAC、TD3、DDPG、DQN 等强化学习基线。
- `openai/gym`、`openai/procgen`：强化学习环境与泛化基准（环境不是算法本身）。
- `openai/tiktoken`：BPE tokenizer。
- `openai/whisper`：多任务语音 Transformer。
- `openai/CLIP`：图文对比学习。
- `openai/improved-diffusion`、`openai/guided-diffusion`、`openai/glide-text2im`、`openai/consistency_models`：扩散与一致性模型。
- `openai/point-e`、`openai/shap-e`：3D 生成。
- `openai/jukebox`：分层音频生成（根 LICENSE 为 Noncommercial Use License，不能当作宽松开源许可）。
- `openai/human-eval`、`openai/evals`、`openai/simple-evals`：代码与模型评测。
- `openai/gpt-oss`、`openai/harmony`、`openai/gpt-oss-safeguard`：开放权重模型参考推理、消息格式协议与安全分类模型。

注意：研究论文公开不等于完整训练源码公开；模型权重、数据集、代码和依赖许可证需要分别核验。ChatGPT/GPT 系列内部未公开实现不作为可收集源码。


## 全球国家/地区 AI 算法与数据资源总图

全球专项目录：[GLOBAL_AI_ALGORITHM_AND_DATA_ATLAS.md](GLOBAL_AI_ALGORITHM_AND_DATA_ATLAS.md)。

本专项第一轮建立了国家/地区资源入口地图、AI 算法分类、数据集元数据标准、算法审查卡、许可与隐私边界，以及 P0–P3 实施优先级。覆盖美国、中国、欧盟、英国、法国、德国、日本、韩国、加拿大、印度、新加坡、澳大利亚、瑞士、荷兰、瑞典、芬兰、爱沙尼亚、西班牙、意大利、巴西、墨西哥、阿联酋、沙特、以色列、台湾地区、南非、肯尼亚、尼日利亚、印度尼西亚、越南等首批入口。

重点平台包括 Data.gov、NIST、NSF、OpenDataLab、阿里天池、AI Japan R&D Network、韩国 AI Hub、IndiaAI、European Data Portal、AI-on-Demand、UCI、OpenML、Hugging Face Datasets、Google Research Datasets 等。

注意：国家/地区入口发现不等于穷尽式扫描；平台公开不等于每个数据集允许训练、再分发或商用。数据集、算法源码、模型权重和依赖许可必须分别核验。目录收录不代表算法已在本项目实现或测试。


## 五常 AI 算法与数据专项（当前主要研究范围）

专项文档：[P5_AI_ALGORITHM_AND_DATA_HARVEST.md](P5_AI_ALGORITHM_AND_DATA_HARVEST.md)。

当前范围明确限定为联合国安理会五个常任理事国：美国、中国、俄罗斯、英国、法国。文档为五国分别建立官方数据入口、国家科研机构、大学/实验室、企业公开研究、算法方向和数据集许可审查规则。

首批确认入口包括：
- 美国：Data.gov、NIST AI、NSF 数据资源、AI2、Stanford/BAIR 等研究线索。
- 中国：OpenDataLab、阿里天池、ModelScope、PaddlePaddle、MindSpore、OpenMMLab、OpenBMB 等。
- 俄罗斯：ML-registry、data.gov.ru、Yandex 开源、Sber AI、AIRI、HSE、Skoltech 等。
- 英国：Alan Turing Institute、data.gov.uk、UK Data Service、HDR UK、UKRI、DeepMind 等。
- 法国：Recherche Data Gouv、data.gouv.fr、Inria、CNRS、CEA、HAL 等。

本专项的国家入口发现状态不等于穷尽式扫描；每个算法、数据集、模型权重和依赖必须独立核验许可。目录收录不代表已经下载、实现或通过测试。


## 全球开源社区 AI 算法补充来源

五常专项之外，另设跨国开源社区候选池，收录个人开发者、小型团队、大学实验室和开源组织的优秀算法。入口包括 GitHub Explore/Topics、Hugging Face Models/Datasets、Papers with Code、OpenML、arXiv、Zenodo、Codeberg 等。候选项目按数学正确性、复现质量、实际效果、工程质量、新颖性、文档和许可证进行证据化评审；stars/forks 不作为质量证明。详见 [P5_AI_ALGORITHM_AND_DATA_HARVEST.md](P5_AI_ALGORITHM_AND_DATA_HARVEST.md) 第 13 节。


## 全球开源社区 AI 算法候选（第一批）

专项记录：[COMMUNITY_AI_ALGORITHM_HARVEST.md](COMMUNITY_AI_ALGORITHM_HARVEST.md)。

第一批候选：
- `vllm-project/vllm` — PagedAttention、连续批处理、前缀缓存、推测解码。
- `Dao-AILab/flash-attention` — IO-aware exact attention、FlashAttention-2/3。
- `facebookresearch/faiss` — IVF/PQ/HNSW 等向量检索、GPU 相似度搜索与 e-means 聚类。
- `bitsandbytes-foundation/bitsandbytes` — LLM.int8、块级 8-bit optimizer、4-bit/QLoRA 量化支持。
- `state-spaces/mamba` — selective state space model 与 selective scan。
- `BlinkDL/RWKV-LM` — 递归/并行序列建模与线性时间推理路径。
- `MzeroMiko/VMamba` — 视觉状态空间模型与二维 selective scan。

当前均为 DISCOVERED 候选，尚未标记为独立复现、benchmark 或采用。根许可证提示不替代固定版本、NOTICE、依赖、权重和数据许可核验。详见专项文档的数学审查重点和入库门槛。


## 全球开源社区 AI 算法候选（第二批）

专项记录：[COMMUNITY_AI_ALGORITHM_HARVEST_2.md](COMMUNITY_AI_ALGORITHM_HARVEST_2.md)。新增候选：
- `flashinfer-ai/flashinfer` — LLM serving attention/GEMM/MoE GPU kernels、KV cache layouts 与负载均衡调度。
- `huggingface/datatrove` — 大规模文本抽取、过滤、去重和数据 pipeline（仓库页面标示 Apache-2.0，需固定版本复核）。
- `vwxyzjn/cleanrl` — PPO、DQN、C51、DDPG、TD3、SAC、PPG 等单文件强化学习参考实现。
- `thu-ml/tianshou` — 模块化 online/offline、on/off-policy、multi-agent/model-based RL 算法框架；注意 v2 API 变更。
- `microsoft/dion` — Muon、Dion2/Dion3、NorMuon 正交优化器实现。

当前均为候选，未标记为已复现、已 benchmark 或采用。详见专项文件中的逐项数学、正确性、性能和许可审查任务。


## 全球开源社区 AI 算法候选（第三批）

专项记录：[COMMUNITY_AI_ALGORITHM_HARVEST_3.md](COMMUNITY_AI_ALGORITHM_HARVEST_3.md)。新增候选：
- `google/automl/lion` — 符号程序搜索发现的 Lion 优化器；上游仓库已归档，固定历史版本与许可待核。
- `Liuhong99/Sophia` — Sophia-G 二阶随机优化器与对角 Hessian 估计。
- `p-lambda/dsir` — Importance Resampling 训练数据选择。
- `mlfoundations/datacomp` — 多模态图文数据策展 benchmark 与固定训练/评估协议。
- `togethercomputer/stripedhyena` — Hyena 长卷积与局部注意力混合序列架构。
- `RWKV-Vibe/rwkv-fla` — RWKV/线性注意力模型的 Triton kernel 集合。
- `tinkoff-ai/CORL` — CQL、IQL、AWAC、TD3+BC 等离线及离线转在线 RL 单文件实现。
- `alex-petrenko/sample-factory` — APPO/PPO 高吞吐同步/异步强化学习训练系统。

当前均为 DISCOVERED 候选，尚未标记为已完成源码审查、独立复现、benchmark 或采用。固定版本、根/子目录许可证、依赖、数据集和权重许可需分别核验。


## 算法源码级审查（2026-12-18：Lion / Sophia-G / DSIR）

已建立三份独立审查记录：
- [LION_SOURCE_REVIEW.md](reviews/LION_SOURCE_REVIEW.md) — 公式、源码更新顺序、单状态内存特征、参数校验缺口、上游归档状态、独立实现和 benchmark 计划。
- [SOPHIA_G_SOURCE_REVIEW.md](reviews/SOPHIA_G_SOURCE_REVIEW.md) — Sophia-G 与精确 Hessian 的区别、随机梯度平方曲率代理、低频更新时序、有效 token scaling、混合精度与参数组风险。
- [DSIR_SOURCE_REVIEW.md](reviews/DSIR_SOURCE_REVIEW.md) — hashed n-gram 密度比、Gumbel-top-k、缓存对齐、抽样数量边界、语言偏差、pickle 风险和数据 provenance。

固定审查点：
- google/automl: `6a54c8741e7c3265d4547c4f35f47a0391122dc5`；根 LICENSE Apache-2.0，具体 Lion PyTorch 文件头亦为 Apache-2.0；仓库于 2026-05-06 归档。
- Liuhong99/Sophia: `a7e157229b71d58cf995d32854f1be15c265b350`；根 LICENSE MIT。
- p-lambda/dsir: `4802a1c71cdb1ae3c8367e20df64fe14da6d597d`；根 LICENSE MIT。

以上只代表指定文件与根许可证已读取，不代表全部子目录、依赖、训练数据、模型权重已完成许可证审查。三项均未移植、未运行测试、未 benchmark、未采用。


## 大模型厂商公开算法候选（第一批）

专项文档：[LLM_COMPANY_ALGORITHM_HARVEST_1.md](LLM_COMPANY_ALGORITHM_HARVEST_1.md)。

本批新增公开来源候选：
- DeepSeek：DualPipe/DualPipeV、Engram、FlashMLA/DSA、DeepEP、DeepInfer、DeepSeek-OCR/OCR-2。
- Moonshot/Kimi：Kimi Delta Attention/Kimi Linear、MoBA、Attention Residuals、FlashKDA、Mooncake。
- Meta/FAIR：xFormers、fairseq2、torchtune（已停止积极维护）、fairseq。
- Microsoft：DeepSpeed（ZeRO/Ulysses/offload）、TorchScale/DeepNet、UniLM/MiniLM/E5、Trace。
- Mistral：mistral-common、归档的 mistral-inference、Mixtral MoE 公开架构。
- Qwen/Alibaba：Qwen3.5 混合 Gated Delta Networks + sparse MoE 架构线索、官方模型实现入口；DAPO/verl 单独标注为 ByteDance Seed 发起的社区生态，不归类为 Qwen 官方代码。
- Anthropic：Circuit Tracing / Attribution Graphs、稀疏特征与 SAE 可解释性研究方法。

本批为公开来源发现与方向拆解。除页面明确展示的 DualPipe MIT、Engram Apache-2.0 外，其余许可证均待固定版本核验。未宣称完整克隆、源码级审查、独立复现、benchmark 或采用。

## 大模型厂商与研究机构公开算法候选（第二批）

专项文档：[LLM_COMPANY_ALGORITHM_HARVEST_2.md](LLM_COMPANY_ALGORITHM_HARVEST_2.md)。

新增重点来源：
- DeepSeek：DeepGEMM、DeepSelect、TileKernels、DeepJIT、3FS。
- Qwen：FlashQLA、Qwen4/Qwen3.8 混合线性与稀疏注意力、N-gram embedding、Muon。
- THUDM：slime、ReST-MCTS*、TreeRL/EPTree、IndexCache、LongAlign/LongWriter/LongCite、WebRL/ReST-RL。
- InternLM：OREAL、LMDeploy/TurboMind、XTuner V1、InternLM-Math、SIM-CoT、ARM-Thinker、Lagent。
- OpenBMB：MiniCPM、ParamMute、UltraRAG、UltraEval-Audio、CPM.cu。
- BAAI/FlagOpen：FlagEmbedding/BGE、BGE-VL、SciSage、MegaPairs。
- ByteDance：Axion 1.0；verl 单独标为社区生态。
- Tencent Hunyuan：GradLoc、Hunyuan-A13B、DiagSafe、RepoProbe。
- Baidu/Paddle：PaddleNLP、ERNIE/ERNIEKit、FastDeploy、PaddleOCR。
- MiniMax：M1、M2.1、Mini-Agent、OpenAgentCore。
- NVIDIA：Transformer Engine、TensorRT-LLM、Megatron-LM、CUTLASS、NeMo/AutoModel。

本批完成重点 README 级初审，不是完整源码审查。各仓库固定版本、许可证、依赖、权重和数据许可仍需逐项核验；未声称已移植、复现、benchmark 或采用。

## 大模型厂商与研究机构公开算法候选（第三批）

专项文档：[LLM_COMPANY_ALGORITHM_HARVEST_3.md](LLM_COMPANY_ALGORITHM_HARVEST_3.md)。

本批补充来源：
- Cohere Labs：Tiny Aya 技术报告、多语言评测清单；旧 Cohere-For-AI 组织已迁移至 Cohere-Labs。
- AI21 Labs：FACTOR、SenseBERT、In-Context RALM、Parallel Context Windows、PMI Masking。
- IBM Granite：Granite 4.2、Granite Guardian、Granite Embeddings、Granite TSFM、TinyTimeMixer、PatchTST、PatchTSMixer。
- xAI：Grok-1 JAX/Haiku MoE 参考实现与公开权重；仓库明确说明 MoE 层实现不是高性能 kernel。
- Apple MLX：统一内存数组框架、自动微分、自动向量化、lazy evaluation、动态图与 MLX LM/Swift 生态。
- Huawei Noah：HEBO、MCBO、NAP、RDUCB、SparsePO、EM-LLM、PanGu-α、PMLM、TinyBERT、DynaBERT、CAME。
- StepFun：StepTronOSS 的 SFT/RLVR 训练系统、PaCoRe、音频/视频/代码模型及评测项目。
- AWS Neuron：NeuronX Distributed、分布式训练/推理、NKI 自定义 kernel、MoE kernel。
- Baichuan：M3 的 SPAR / Fact-Aware RL、Baichuan-Audio 的 RVQ 与 flow-matching decoder。
- 01.AI：Yi、Yi-1.5、Yi-Coder、LLaVA 等模型与多模态入口。

本批已读取部分 README 和根 LICENSE：MLX（MIT）、StepTronOSS（Apache-2.0）、NeuronX Distributed（MIT No Attribution）、Grok-1（Apache-2.0，LICENSE.txt）、Baichuan-Audio（Apache-2.0）；Huawei Pretrained-Language-Model 根 LICENSE 路径未找到，不能推断其统一许可。其余项目按文档逐项标注，模型权重、数据集、子目录与依赖仍需独立审查。

本批为公开来源发现与部分 README/根许可证初审，未完成所有源码审查、复现、benchmark 或采用。组织仓库条目数是本轮搜索返回的可见结果，不是全组织永久总量。


## 2026-12-18：HEBO/MCBO、StepTronOSS、Baichuan-M3 源码/证据审查

新增审查记录：
- [HEBO_MCBO_SOURCE_REVIEW.md](reviews/HEBO_MCBO_SOURCE_REVIEW.md) — 固定审查点 `huawei-noah/HEBO@77636146d2a2208d971e589062d4ec3d050029f0`；审查 MCBO 构建器、混合核、Exact GP、EI/LCB、候选优化器和信赖域。发现 acquisition optimizer 默认参数共享字典被原地修改，以及 gp_ssk 三个参数错误读取同一配置键两项 P1 候选缺陷。
- [STEPTRONOSS_RLVR_SOURCE_REVIEW.md](reviews/STEPTRONOSS_RLVR_SOURCE_REVIEW.md) — 固定审查点 `stepfun-ai/SteptronOss@5169489282b14e83efd581225540ad9f2ca2c5c9`；审查 PPO clipped loss、GAE、boxed exact-match outcome reward、weight-version flow controller。README 项目状态仍将 RLVR implementation 标为未完成。
- [BAICHUAN_M3_ALGORITHM_EVIDENCE_REVIEW.md](reviews/BAICHUAN_M3_ALGORITHM_EVIDENCE_REVIEW.md) — 固定审查点 `baichuan-inc/Baichuan-M3-235B@ad50b76c555c24ad171bbe16f6a14b37254a76e0`；SPAR 与 Fact-Aware RL 目前确认到方法说明/架构图，未确认训练源码可复现。

许可证初核：MCBO 子项目 LICENSE 为 MIT；StepTronOSS 根 LICENSE 为 Apache-2.0；Baichuan-M3 根 LICENSE 为 Apache-2.0。依赖、模型权重、训练数据和外部知识库许可仍需独立审查。三项均未移植、未运行训练、未 benchmark、未采用。


## 2026-12-18：MCBO 配置问题最小复现

新增 [HEBO_MCBO_ISSUE_REPRODUCTION.md](reviews/HEBO_MCBO_ISSUE_REPRODUCTION.md)：
- acquisition optimizer 默认字典共享污染：使用与上游源码相同的 Python 赋值+原地 update 语义完成最小复现，确认自定义参数会泄漏到后续默认构建；完整 MCBO 集成测试尚未运行。
- SSK 参数映射：固定源码确认 gap_decay、match_decay、max_subsequence_length 共用 ssk_gap_decay 配置键；确认显式覆盖会同时改写三个参数。尚未运行 kernel 构造与数值测试。
- 只新增研究文档，未修改上游 HEBO，也未新增 VANTHEX 算法实现或采用结论。


## 2026-12-18：Huawei Noah NAP 源码级审查

新增 [NAP_SOURCE_REVIEW.md](reviews/NAP_SOURCE_REVIEW.md)，固定审查点 `huawei-noah/HEBO@77636146d2a2208d971e589062d4ec3d050029f0`。确认 NAP 的核心方向是集合式历史上下文、无位置编码 Transformer、query-independent attention mask、目标分布辅助预测与 PPO meta-BO acquisition learning。发现 NAP 子目录存在文件级许可差异：NAP/LICENSE 声明 MIT，但 `NAP/nap/environment/function_gym.py` 明确标注 AGPL-3.0；另有 top_k=0 未定义变量、fine_tune 调试断点/参数生成器相加、旧依赖与梯度累积尾部等工程风险。只完成部分源码审查，未运行训练、未复现论文、未移植或采用。


## 2026-12-18：StepTronOSS RLVR / PPO / Flow Controller 深度审查

新增 [STEPTRONOSS_RLVR_DEEP_SOURCE_REVIEW.md](reviews/STEPTRONOSS_RLVR_DEEP_SOURCE_REVIEW.md)，固定审查点 `stepfun-ai/SteptronOss@5169489282b14e83efd581225540ad9f2ca2c5c9`。

- 奖励示例：最后一个 boxed answer 与 ground truth 精确字符串比较；截断/错误奖励 0，正确奖励 1。它是最小规则奖励示例，不是通用数学 verifier。
- 策略更新：PPO clipped objective + GAE(lambda) + critic MSE + 可选 reference/sample KL；这些是成熟 RL 组件，不是新的 PPO 数学公式。
- 系统机制：on-policy / one-step-off / fully-async；权重版本同步、pre_gen/pre_train 持久队列、backpressure、max_staleness 和 prompt-count yield 值得独立抽象。
- 测试边界：已审阅 simulator 与 fake worker 测试，但未执行 pytest；未运行真实 vLLM/Redis/GPU 多进程或多机训练。上游文档将 fully-async 定位为 first pass。
- 风险：失败回调队列生命周期、in-flight checkpoint 恢复、奖励投机、版本陈旧样本偏差、真实吞吐与尾批效应需要进一步验证。
- 建议 VANTHEX 拆为 verifiers、rl、orchestration 三个独立层，先做纯数学单测与确定性状态机模拟。
- 状态：SOURCE_REVIEWED_PARTIAL；无代码移植、无算法采用、无测试通过声明。


## 空间 / 感知 / 声音 / 视频算法候选（2026-12-18）

专项记录：[SPATIAL_PERCEPTION_AUDIO_VIDEO_HARVEST.md](SPATIAL_PERCEPTION_AUDIO_VIDEO_HARVEST.md)。

新增公开来源入口：
- 空间：UZ-SLAMLab/ORB_SLAM3、princeton-vl/DROID-SLAM、princeton-vl/DPVO、luigifreda/pyslam、borglab/gtsam、isl-org/Open3D、PointCloudLibrary/pcl、OctoMap/octomap、nerfstudio-project/nerfstudio、graphdeco-inria/gaussian-splatting、naver/dust3r、naver/mast3r、facebookresearch/vggt。
- 感知：facebookresearch/detr、fundamentalvision/Deformable-DETR、lyuwenyu/RT-DETR、IDEA-Research/GroundingDINO、facebookresearch/sam2、facebookresearch/Mask2Former、NVlabs/SegFormer、facebookresearch/dinov2、DepthAnything/Depth-Anything-V2、princeton-vl/RAFT、facebookresearch/co-tracker、FoundationVision/ByteTrack、NVlabs/FoundationPose、open-mmlab/mmpose。
- 声音：openai/whisper、modelscope/FunASR、FunAudioLLM/SenseVoice、facebookresearch/fairseq（wav2vec 2.0）、wenet-e2e/wenet、pyannote/pyannote-audio、microsoft/unilm（BEATs）、YuanGongND/ast、facebookresearch/demucs、Audio-AGI/AudioSep、Rikorose/DeepFilterNet、snakers4/silero-vad。
- 视频：MCG-NJU/VideoMAE、facebookresearch/SlowFast、open-mmlab/mmaction2、OpenGVLab/InternVideo、facebookresearch/TimeSformer；视频分割/跟踪与 SAM 2、XMem、ByteTrack、CoTracker 交叉。

当前是候选来源索引和算法路线图，不代表上述所有仓库均已固定 commit、完整读取源码或核验许可证；模型权重、数据集、依赖、子目录和专利许可需分别审查。

## 接入算法与服务器算法候选（2026-12-18）

专项记录：[INTEGRATION_AND_SERVER_ALGORITHM_HARVEST.md](INTEGRATION_AND_SERVER_ALGORITHM_HARVEST.md)。

新增来源入口：Envoy、HAProxy、NGINX、Traefik、Caddy、Apache Camel、Temporal、Debezium、Kafka、Flink、Resilience4j、etcd、Redis、RocksDB、Cilium、OpenTelemetry Collector、Prometheus、Keycloak、OpenFGA、OPA、SPIRE、Tokio。

候选算法族包括：协议/能力协商、适配器与 schema 演进、重试退避与预算、断路器、bulkhead、deadline、hedged requests、自适应并发、限流、幂等/去重、outbox/inbox、Saga、事件溯源、工作流 DAG、负载均衡、缓存淘汰、队列公平调度、背压、网络 I/O、拥塞控制、分布式共识/成员发现/故障检测/CRDT。

以上是候选来源入口与算法族索引，不代表逐个固定版本、源码审查、复现或许可核验。