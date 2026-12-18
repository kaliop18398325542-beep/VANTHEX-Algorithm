# 五常 AI 算法与数据专项收集

> 研究范围：联合国安全理事会五个常任理事国（P5）：美国、中国、俄罗斯、英国、法国。
>
> 项目定位：VANTHEX-Algorithm 是独立算法研究库。此专项收集公开算法、论文、源码、模型技术资料、数据集与评测基准；不把项目扩展为 AI Agent、应用或数字生命。
>
> 状态：第一轮国家级来源地图与收集规范已建立。来源入口不等于已下载所有数据；算法名称不等于已取得完整源码；论文公开不等于训练数据和权重公开。

## 1. 五国范围与研究原则

五个国家分别建立独立来源清单、算法审查卡和数据集登记表：
- 美国（US）
- 中国（CN）
- 俄罗斯（RU）
- 英国（UK）
- 法国（FR）

跨国合作项目按“主要发布机构、算法作者机构、数据采集地域、数据维护者”分别记录，避免仅按域名或作者国籍武断归属。若项目为多国合作，允许多标签。

收集对象：
1. 算法：数学方法、论文、官方源码、工程变体、参考实现。
2. 数据：训练、预训练、微调、验证、测试、科学与行业数据。
3. 模型：公开结构、权重、推理实现、训练/微调代码；权重与代码分别审查。
4. 基准：任务、数据切分、评测指标、复现脚本、数据污染和偏差。
5. 工程方法：分布式训练、推理优化、编译器、量化、内存与算子优化。

排除项：
- 未公开的政府/企业内部数据、模型权重或源代码。
- 泄露数据、凭据、受访问控制保护的数据，以及绕过访问限制取得的内容。
- 未核验许可证就直接复制的代码或数据。
- 将公开论文、新闻稿或模型介绍误称为完整算法源码。

## 2. 国家资料库结构

后续按以下路径分国建立清单：

- `research/p5/US/README.md`
- `research/p5/CN/README.md`
- `research/p5/RU/README.md`
- `research/p5/UK/README.md`
- `research/p5/FR/README.md`
- `research/p5/CROSS_COUNTRY_COMPARISON.md`

每国目录再分：
- `algorithms.md`：算法清单与论文。
- `repositories.md`：官方源码仓库与版本。
- `datasets.md`：数据集目录与条款。
- `models.md`：模型结构、权重与推理实现。
- `benchmarks.md`：基准与复现记录。
- `reviews/`：逐项算法审查卡。

## 3. 美国（US）第一轮来源地图

### 官方与国家科研入口
- Data.gov：https://data.gov/ — 美国政府开放数据目录，可发现各联邦机构数据与代码仓库。
- NIST AI：https://www.nist.gov/artificial-intelligence — AI 测试、测量、标准、风险与评估研究。
- NSF 数据入口：https://www.nsf.gov/digital/data — NSF 数据资源、研究资助摘要、AI use-case inventory。
- NIH 数据资源：https://www.nih.gov/ — 生物医学与健康研究入口；具体数据库按数据使用条款分别审查。
- NASA 数据：https://data.nasa.gov/ — 地球科学、遥感、空间科学等数据。
- DOE / Office of Science：https://science.osti.gov/ — 科学计算、能源与科研数据入口。

### 重点研究机构与开源项目线索
- Allen Institute for AI（AI2）：https://allenai.org/ — 语言、科学文献、模型与数据资源。
- Google Research：https://research.google/ — 算法与数据研究；企业公开研究，不代表政府项目。
- OpenAI：https://openai.com/research/ 与 https://github.com/openai — 公开论文、开源代码和开放权重项目。
- Meta FAIR：https://ai.meta.com/research/ 与 https://github.com/facebookresearch — 视觉、语言、多模态与优化实现。
- Microsoft Research：https://www.microsoft.com/en-us/research/ 与 https://github.com/microsoft — 机器学习、系统、优化和数据工程。
- Stanford AI Lab：https://ai.stanford.edu/ — 学术论文、算法和数据集。
- Berkeley BAIR：https://bair.berkeley.edu/ — 强化学习、机器人、视觉与基础模型研究。

### 第一轮优先研究方向
- 强化学习：PPO、TRPO、SAC、TD3、DQN、模型式强化学习。
- 语言与多模态：Transformer、对比学习、tokenization、检索增强、语音识别。
- 生成模型：Diffusion、Consistency、VAE、GAN、自回归生成。
- 评测：HumanEval/pass@k、模型评估、数据污染检查、鲁棒性和校准。
- 系统：GPU kernel、分布式训练、量化、KV cache、推理调度。

### 已确认入口证据
Data.gov 明确提供美国政府开放数据目录及联邦源码仓库发现入口；NSF 提供数据资源与 AI use-case inventory。它们是数据/研究发现入口，不是统一 AI 训练集下载包。

## 4. 中国（CN）第一轮来源地图

### 数据与公共平台
- OpenDataLab：https://opendatalab.com/ — AI 数据集目录，覆盖视觉、NLP、多模态、通用机器学习和音频等。
- OpenDataLab 数据资源索引：https://github.com/opendatalab/opendatalab-datasets — 公开数据来源与数据集介绍索引。
- 阿里天池：https://tianchi.aliyun.com/ — 数据竞赛、行业数据与评测任务；逐条核对数据许可。
- ModelScope：https://www.modelscope.cn/ — 模型、数据集和代码资源；分别核对权重、代码和数据条款。
- 国家及地方公共数据平台：按数据发布机构、开放协议、行业限制逐项登记，不把“公共数据”直接等同于可用于模型训练。
- 中国科学院与高校科研数据仓库：按具体研究团队和仓库核验。

### 研究机构与开源算法线索
- 中国科学院：https://www.cas.cn/
- 上海人工智能实验室：https://www.shlab.org.cn/
- 清华大学：https://www.tsinghua.edu.cn/
- 北京大学：https://www.pku.edu.cn/
- 浙江大学：https://www.zju.edu.cn/
- 百度 PaddlePaddle：https://github.com/PaddlePaddle/Paddle
- 华为 MindSpore：https://www.mindspore.cn/
- OpenMMLab：https://github.com/open-mmlab
- OpenBMB：https://github.com/OpenBMB
- THUDM：https://github.com/THUDM

### 第一轮优先研究方向
- 中文预训练语料、分词与 tokenizer、多语言语料清洗和去重。
- 视觉检测、分割、视频理解、OCR、文档解析。
- 多模态预训练、图文/音视频对齐、跨模态检索。
- 大模型训练与推理优化、混合专家、量化和高效微调。
- 工业、遥感、医疗、科学计算等垂直领域算法。

### 已确认入口证据
OpenDataLab 当前公开页面展示 AI 数据集目录，并按视觉、自然语言、多模态、通用机器学习、音频等类别组织；其资源页列出 OmniDocBench、万卷丝路、书生万卷等数据资源。每个数据集仍需逐项核验原始来源、版本、许可与用途。

## 5. 俄罗斯（RU）第一轮来源地图

### 数据与模型登记入口
- 行业机器学习模型与数据集登记平台（ML-registry）：https://registry.cit.gov.ru/ — 用于分类、检索行业机器学习模型与训练数据集。
- 俄罗斯开放数据门户：https://data.gov.ru/ — 公共部门数据发现入口；逐条检查可访问性与再利用条件。
- 俄罗斯科学电子图书馆 eLIBRARY：https://elibrary.ru/ — 论文发现入口；不是源码许可平台。
- CyberLeninka：https://cyberleninka.ru/ — 学术论文发现入口；论文开放阅读不代表代码和数据开放。

### 研究机构与开源算法线索
- Yandex 开源项目：https://github.com/yandex — 搜索、推荐、机器学习、数据处理和系统工程。
- Yandex Research：https://research.yandex.com/ — 研究论文与技术方向。
- Sber AI：https://sber.ai/ — 语言模型、语音、生成模型和机器学习工具。
- Sber 开源组织：https://github.com/sberbank-ai — 公开代码与模型项目，逐仓库核对许可。
- HSE University：https://www.hse.ru/en/ — AI、数据科学与统计研究。
- AIRI：https://airi.net/ — 人工智能研究机构与项目。
- Skoltech：https://www.skoltech.ru/ — 机器学习、机器人、科学与工程研究。
- ITMO University：https://en.itmo.ru/ — AI、算法、计算机视觉和数据科学研究。

### 第一轮优先研究方向
- 俄语与多语言 NLP、形态学丰富语言的分词/词形还原/语言建模。
- 搜索、排序、推荐、广告与用户行为序列建模。
- 图机器学习、知识图谱、异常检测和时间序列。
- 语音识别、语音合成、说话人识别。
- 科学机器学习、优化、机器人与计算机视觉。

### 已确认入口证据
ML-registry 官方页面将自身描述为行业机器学习模型和数据集登记系统。Sber 曾公开 PyTorch Life Stream，介绍事件序列嵌入与对比学习算法；这些公开材料可作为算法审查线索，但不能由此推断所有 Sber 内部算法均已公开。

## 6. 英国（UK）第一轮来源地图

### 国家与科研数据入口
- data.gov.uk：https://www.data.gov.uk/ — 英国政府开放数据目录。
- UK Data Service：https://ukdataservice.ac.uk/ — 社会科学与人口等研究数据，访问条件因数据而异。
- HDR UK：https://www.hdruk.ac.uk/ — 健康数据研究基础设施与数据发现；敏感健康数据通常有治理与受控访问要求。
- The Alan Turing Institute：https://www.turing.ac.uk/ — 英国国家级 AI 与数据科学研究机构。
- UKRI：https://www.ukri.org/ — 国家科研资助与项目发现入口。
- Zenodo UK 相关项目与大学仓库：按实际托管机构登记，不将 Zenodo 的国际平台属性误写成英国国家平台。

### 重点研究机构与开源线索
- Alan Turing Institute：https://www.turing.ac.uk/
- University of Oxford：https://www.ox.ac.uk/
- University of Cambridge：https://www.cam.ac.uk/
- UCL：https://www.ucl.ac.uk/
- Imperial College London：https://www.imperial.ac.uk/
- University of Edinburgh：https://www.ed.ac.uk/
- DeepMind：https://deepmind.google/ — 英国重要 AI 研究机构/企业研究来源；具体项目按发布主体和许可登记。
- Hugging Face：https://huggingface.co/ — 法国起源、国际运营的平台，不应简单归为英国资源。

### 第一轮优先研究方向
- 强化学习、规划、博弈与决策算法。
- 概率机器学习、贝叶斯推断、因果推断与不确定性量化。
- 医疗健康数据科学、科学机器学习、气候与能源建模。
- 可信 AI、公平性、可解释性、模型评测和安全。
- 语言模型、数据质量、合成数据与评估方法。

### 已确认入口证据
Alan Turing Institute 官方说明其为英国国家 AI 与数据科学研究机构，并公开研究成果发布政策；其研究数据项目强调隐私、数据标准和研究可复现性。受控健康数据不能视作可自由下载的数据集。

## 7. 法国（FR）第一轮来源地图

### 国家与科研数据入口
- Recherche Data Gouv：https://recherche.data.gouv.fr/ — 法国国家科研数据管理、发布与发现生态。
- data.gouv.fr：https://www.data.gouv.fr/ — 法国公共数据门户；提供机器学习数据集目录线索。
- Inria 数据仓库：https://recherche.data.gouv.fr/en/ — 通过 Recherche Data Gouv 发现 Inria 机构数据。
- HAL Open Science：https://hal.science/ — 法国科研论文与研究成果开放档案。
- CNRS：https://www.cnrs.fr/en — 国家科学研究中心与研究团队入口。
- Bpifrance / France 2030 等计划资料可作为政策/项目线索，不作为算法源码来源。

### 重点研究机构与开源线索
- Inria：https://www.inria.fr/en — 计算机科学、数学、AI、机器人和软件研究。
- CNRS：https://www.cnrs.fr/en
- CEA：https://www.cea.fr/english
- Institut Pasteur：https://www.pasteur.fr/en
- Sorbonne Université：https://www.sorbonne-universite.fr/en
- Université Paris-Saclay：https://www.universite-paris-saclay.fr/en
- Hugging Face：https://huggingface.co/ — 法国起源的 AI 平台与模型生态；具体项目按当前发布组织、作者、代码和权重许可核验。

### 第一轮优先研究方向
- 数学优化、凸优化、组合优化与运筹学。
- 概率图模型、统计学习、贝叶斯方法。
- 计算机视觉、医学影像、机器人和自动控制。
- 科学机器学习、物理建模、材料与生命科学。
- 语言模型、多语言 NLP、隐私保护和可信 AI。

### 已确认入口证据
Recherche Data Gouv 是法国科研数据发现、保存与共享的国家生态；目录遵循 FAIR 原则。Inria 有机构数据仓库入口。data.gouv.fr 提供机器学习数据集分类页面。平台收录不代表每个数据集均可无限制训练或商业使用。

## 7. 五国共同算法分类

所有国家来源最终映射到统一分类，避免同一算法重复收录：
1. 传统机器学习：线性/逻辑回归、SVM、树模型、随机森林、梯度提升、朴素贝叶斯。
2. 表示学习与聚类：PCA、矩阵分解、K-means、GMM、DBSCAN、谱聚类。
3. 深度网络：CNN、RNN、LSTM、GRU、残差网络、归一化。
4. Transformer/序列模型：注意力、稀疏/线性注意力、位置编码、状态空间模型、MoE。
5. 语言模型：tokenizer、预训练目标、指令微调、偏好优化、检索增强、推理时计算。
6. 强化学习：DQN、PPO、TRPO、SAC、TD3、模型式 RL、多智能体 RL。
7. 生成模型：VAE、GAN、Flow、Diffusion、Consistency、自回归生成。
8. 视觉：检测、分割、跟踪、深度估计、视觉语言模型。
9. 语音：ASR、TTS、声学建模、语音增强、说话人识别。
10. 多模态：图文/视频/音频对齐、跨模态检索与融合。
11. 图学习：GNN、GCN、GAT、GraphSAGE、图聚类、链接预测。
12. 搜索与推荐：BM25、向量检索、ANN、重排、协同过滤、序列推荐。
13. 优化：SGD、Adam、L-BFGS、贝叶斯优化、CMA-ES、多目标优化。
14. 科学 AI：物理信息网络、神经算子、微分方程、气候/材料/药物建模。
15. 机器人与控制：SLAM、路径规划、MPC、模仿学习、运动规划。
16. 数据工程：去重、质量评估、数据选择、主动学习、弱监督、合成数据。
17. 可信与隐私：差分隐私、联邦学习、鲁棒性、公平性、可解释性。
18. 推理系统：量化、剪枝、蒸馏、KV cache、算子融合、编译优化、并行推理。

## 8. 每项算法/数据必须登记的字段

### 算法记录
- canonical ID、名称、别名、提出年份、作者和机构。
- 国家/地区标签及其依据（机构/作者/合作关系）。
- 原始论文、官方仓库、精确版本或 commit。
- 数学定义、目标函数、输入输出、假设与前置条件。
- 时间/空间复杂度、收敛性、数值稳定性、随机性。
- 失败模式、边界测试、与相关算法的差异。
- 许可证、依赖许可证、专利/使用限制。
- 独立实现、单元测试、性质测试、基准结果。
- 与成熟参考实现的速度、内存、精度对比。

### 数据集记录
- 数据集名称、国家/机构、官方来源、版本、日期、哈希。
- 任务、模态、语言、领域、样本数、数据切分。
- 原始采集来源、标注流程、质量说明。
- 许可证原文、训练/微调/评测/再分发/商业使用权限。
- 个人信息、敏感信息、版权、地理与行业合规风险。
- 下载/API 方式、访问限制、预处理和去重方式。
- 已知偏差、代表性不足、数据泄漏/污染风险。

## 9. 审查状态标记

- **A — 已核验**：已读取指定版本源码/数据、许可证和必要条款，并有可复现记录。
- **B — 官方入口已确认**：发布机构的官方入口已确认，具体资源条目仍需审查。
- **C — 研究线索**：论文或社区线索，待回到原始发布方核验。
- **X — 暂不复用**：许可不明、受限访问、隐私/版权风险或来源不清。

严禁将“可浏览”写成“可下载”，将“可下载”写成“可训练”，将“可训练”写成“可商用”。论文、源码、数据、权重和依赖许可分别记录。

## 10. 执行顺序

### 第一阶段：五国官方入口逐项盘点
完成 US/CN/RU/UK/FR 五个目录，记录各国官方平台、国家研究机构、大学实验室、企业研究团队和公共数据目录。

### 第二阶段：算法源码批次审查
按领域分批处理：
- 第一批：机器学习基础、优化、检索与排序。
- 第二批：Transformer、语言模型、tokenizer、语音和视觉。
- 第三批：强化学习、生成模型、多模态。
- 第四批：科学 AI、机器人、图学习、隐私与系统优化。

### 第三阶段：数据集登记与合法性检查
优先登记可公开下载且许可清晰的数据集。受控访问数据只记录申请流程，不尝试绕过限制。

### 第四阶段：独立实现与对照测试
算法实现前先写规格与参考测试；实现后对照至少一个可信参考实现。性能优化必须在同硬件、同数据、同参数和同精度条件下 benchmark。

### 第五阶段：五国横向比较
比较同一任务的算法、数据质量、数据规模、模型能力、计算成本、复现难度和许可可用性。不能仅凭国家标签判断技术优劣。

## 11. 第一轮已确认来源

- 美国 Data.gov：https://data.gov/
- 美国 NIST AI：https://www.nist.gov/artificial-intelligence
- 美国 NSF 数据入口：https://www.nsf.gov/digital/data
- 中国 OpenDataLab：https://opendatalab.com/
- 中国 OpenDataLab 数据索引：https://github.com/opendatalab/opendatalab-datasets
- 俄罗斯 ML-registry：https://registry.cit.gov.ru/
- 俄罗斯 Yandex 开源：https://github.com/yandex
- 俄罗斯 Sber AI 开源：https://github.com/sberbank-ai
- 英国 Alan Turing Institute：https://www.turing.ac.uk/
- 英国 UK Data Service：https://ukdataservice.ac.uk/
- 法国 Recherche Data Gouv：https://recherche.data.gouv.fr/
- 法国 data.gouv.fr 机器学习数据集目录：https://www.data.gouv.fr/pages/donnees-apprentissage-automatique
- 法国 Inria：https://www.inria.fr/en

## 12. 本轮完成与未完成

已完成：
- 将研究重点限定为五常：美国、中国、俄罗斯、英国、法国。
- 为五国建立第一轮官方/机构/开源来源地图。
- 列出五国各自的重点算法方向和数据发现入口。
- 统一算法分类、数据集元数据、许可审查和执行流程。

未完成：
- 尚未穷尽五国所有政府部门、大学、企业、实验室与研究团队。
- 尚未逐项下载和校验所有数据集。
- 尚未逐仓库审查全部源码和依赖许可。
- 本文候选算法不代表已在 VANTHEX-Algorithm 实现或通过测试。
- 国家级入口可能存在语言、地域、注册和受控访问限制，需逐项记录。

下一步从五国中按算法领域逐批深入，优先处理可验证的官方源码、开放数据和可复现实验。


## 13. 全球开源社区优秀 AI 算法专项（跨越五国范围）

本专项是五常国家资料库之外的补充来源。算法的价值按可验证的技术质量判断，不以开发者国籍、机构规模、商业知名度或 GitHub 星标数作为决定性标准。个人开发者、小型团队、大学实验室和社区维护项目均可进入候选池。

### 13.1 社区与代码发现入口

以下是发现线索的入口，不代表其中所有仓库都优秀或许可均已核验：
- GitHub Explore：https://github.com/explore
- GitHub Topics / Trending：https://github.com/topics
- Hugging Face Models：https://huggingface.co/models
- Hugging Face Datasets：https://huggingface.co/datasets
- Papers with Code：https://paperswithcode.com/
- OpenML：https://www.openml.org/
- arXiv：https://arxiv.org/ （论文发现后必须回到作者/机构官方实现核验）
- Zenodo：https://zenodo.org/
- Codeberg：https://codeberg.org/
- 各国大学、独立研究实验室、开源基金会与专业技术社区的官方仓库。

### 13.2 优先寻找的高价值小众算法

- 高效注意力与序列建模：FlashAttention 类 IO-aware attention、稀疏注意力、线性注意力、状态空间序列模型、长上下文算法。
- 推理与模型压缩：量化、低秩适配、蒸馏、剪枝、 speculative decoding、KV cache 压缩与调度。
- 检索与记忆表示：HNSW/ANN 变体、向量量化、倒排与向量混合检索、重排、长文档索引。
- 训练与优化：新型优化器、学习率调度、梯度压缩、分布式优化、低显存训练。
- 强化学习与搜索：模型式 RL、策略优化、树搜索、进化策略、黑盒/贝叶斯优化。
- 生成模型：快速采样、Consistency/Flow Matching、扩散加速、离散生成与可控生成。
- 多模态与感知：音频/视频建模、跨模态对齐、视觉定位、轻量视觉语言模型。
- 数据算法：数据去重、样本选择、主动学习、数据质量估计、合成数据筛选和 benchmark contamination 检测。
- 科学与工程算法：神经算子、物理约束学习、图算法、稀疏计算、GPU kernel 与编译优化。

以上是搜集方向，不代表每个方向的算法已完成源码审查或已证明优于基线。

### 13.3 社区项目准入评分

每个候选项目采用 100 分审查表，分数必须有证据：
- 正确性与理论依据：20 分（数学定义、假设、边界条件、证明或可靠论证）。
- 实验质量与可复现性：20 分（数据、参数、随机种子、硬件、脚本、基线）。
- 实际效果：20 分（精度/质量、速度、内存、吞吐或成本，按任务选择指标）。
- 工程质量：15 分（测试、异常处理、数值稳定性、可维护性）。
- 新颖性与增益：10 分（相对已知方法的实质贡献，避免重复包装）。
- 文档与透明度：5 分（清楚说明限制、失败案例和适用范围）。
- 许可证与数据合规：10 分（代码、权重、数据、依赖分别核验；许可不清不得直接复用）。

许可证/数据合规为硬门槛：即使总分很高，若来源不明、许可不明或存在不可接受的隐私/版权风险，也只能列入“观察/不可复用”，不能移植。

### 13.4 反刷榜与基准规范

- 不以 GitHub stars、forks、下载量或社交媒体热度替代性能证据。
- 对照基线必须同数据切分、同硬件、同精度、同批大小、同测量口径。
- 至少报告多次运行的均值和方差；随机算法记录种子。
- 报告训练成本、推理成本、显存/内存、吞吐、延迟和质量指标中适用的项目。
- 公开失败案例、数据泄漏、benchmark contamination 和调参预算。
- 区分论文结果、作者报告、第三方复现与本项目独立复现。
- 只有复现并确认收益后，才可将其标记为“建议采用”。

### 13.5 社区候选状态

- DISCOVERED：发现线索，尚未审查。
- SOURCE_VERIFIED：确认官方源码和具体版本。
- LICENSE_VERIFIED：代码、依赖、权重、数据许可分别完成核验。
- REPRODUCED：按记录环境成功复现实验。
- BENCHMARKED：与可信基线完成公平对照。
- ADOPTED：通过质量门槛，决定纳入本项目。
- REJECTED / BLOCKED：证据不足、无法复现、许可/合规问题或性能无增益。

### 13.6 社区专项执行顺序

1. 按前述算法领域建立社区候选仓库池。
2. 先读论文、README、源码结构、LICENSE、NOTICE 和依赖许可证。
3. 记录版本/commit，固定数据与环境。
4. 提取数学定义和伪代码，识别与已收录方法的重复关系。
5. 独立实现或在许可证允许时适配，不整库盲目复制。
6. 运行作者测试，再建立独立正确性测试。
7. 与成熟基线做公平 benchmark。
8. 将审查结果、性能数据和采用/淘汰理由写入仓库。

本专项不会把“开源社区里所有项目”宣称为已经扫描完毕；会持续按领域和证据等级分批收集。
