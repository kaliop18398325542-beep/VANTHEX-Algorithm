# 全球各国家与地区 AI 算法、模型及数据资源总图

> 状态：第一轮全球资源地图（目录与来源发现阶段）。这不是“全球所有算法/数据已下载”的声明。每一项资源必须继续核对具体版本、来源、许可、访问限制与可复现性。
>
> 目标：为 VANTHEX-Algorithm 建立跨国家、跨机构、跨领域的 AI 算法与数据研究索引。项目仍然是算法研究库，不扩展成 AI Agent、应用或数字生命项目。

## 1. 收集边界与证据等级

本库收集合法公开且可验证的资料：
- 算法：论文、数学定义、官方源码、参考实现、工程优化、评测方法。
- 数据：训练/微调/验证/测试数据、语料、多模态数据、科学与行业数据、合成数据。
- 模型：公开模型结构、权重、推理实现、训练/微调代码；必须分别记录代码与权重许可。
- 基准：任务定义、数据切分、指标、评测脚本、已知偏差和数据污染风险。
- 国家/地区归属：按发布机构、维护者、项目所在地、数据采集地域分别记录，不简单按网站域名判定。

证据等级：
1. **A — 已核验源码/数据**：已读取具体版本文件、来源、许可证和访问条款。
2. **B — 官方入口已确认**：官方平台或机构页面已确认，但具体条目尚未逐项审查。
3. **C — 研究线索**：论文、二级索引或社区目录，待回到原始发布方核验。
4. **X — 不可直接复用**：许可不明、限制访问、个人信息/敏感数据、非商业限制或来源无法确认。

“平台可访问”不等于“所有条目可训练、可再分发或可商用”。数据集、代码、模型权重、第三方依赖和论文可能采用不同条款。受控访问数据只记录申请流程，不尝试绕过限制。

## 2. 全球国家/地区资源入口（第一轮）

以下是优先核验入口，不代表每个国家都拥有统一的国家级 AI 算法仓库。

| 国家/地区 | 官方/机构入口与研究线索 | 主要方向 | 当前证据 |
|---|---|---|---|
| 美国 | Data.gov；NIST；NSF；Google Research；OpenAI；各大学研究仓库 | 通用 AI、视觉、语言、语音、科学计算、评测、安全 | B |
| 中国 | OpenDataLab；阿里天池；国家/地方公共数据平台；高校与科研院所开源仓库 | 中文语料、多模态、工业、医疗、遥感、科学智能 | B/C |
| 欧盟（跨国） | European Data Portal；AI-on-Demand（AIoD）；Horizon Europe 项目 | 多语种、可信 AI、机器人、工业、科学数据 | B |
| 英国 | data.gov.uk；Alan Turing Institute；UKRI/科研数据仓库 | 可信 AI、医疗、气候、语言、科学机器学习 | B/C |
| 法国 | data.gouv.fr；INRIA；CNRS；法国高校与研究机构 | 数学优化、视觉、语言、机器人、科学 AI | B/C |
| 德国 | GovData；国家/州科研数据基础设施；DFKI；Fraunhofer | 工业 AI、制造、机器人、自动驾驶、可信 AI | B/C |
| 日本 | AI Japan R&D Network；AIST；NICT；理化学研究所 RIKEN | 日语、语音、视觉、机器人、材料与科学 AI | B |
| 韩国 | AI Hub（MSIT/NIA）；ETRI；韩国科研数据平台 | 韩语、医疗、图像视频、交通、灾害、农业、制造 | B |
| 加拿大 | Open Government Portal；CIFAR；Vector Institute；Mila；Amii | 机器学习基础研究、语言、医疗、气候 | B/C |
| 印度 | IndiaAI Datasets Platform；数据.gov.in；AI4Bharat | 多语言、语音、OCR、农业、公共服务 | B |
| 新加坡 | data.gov.sg；AI Singapore；A*STAR | 多语种、城市系统、医疗、金融、可信 AI | B/C |
| 澳大利亚 | data.gov.au；CSIRO；国家科研数据基础设施 | 环境、农业、医疗、遥感、科学 AI | B/C |
| 瑞士 | opendata.swiss；ETH Zürich；EPFL；IDSIA | 机器人、优化、视觉、科学机器学习 | B/C |
| 荷兰 | data.overheid.nl；SURF；各大学研究仓库 | 语言、医疗、物流、地理空间、责任 AI | B/C |
| 瑞典 | dataportal.se；AI Sweden；科研数据基础设施 | 工业、交通、语言、医疗、能源 | B/C |
| 芬兰 | avoindata.fi；Finnish Center for AI（FCAI）；CSC | 芬兰语/多语种、科学计算、医疗、可信 AI | B/C |
| 爱沙尼亚 | avaandmed.eesti.ee；国家数字治理与研究机构 | 语言、数字公共服务、隐私保护技术 | B/C |
| 西班牙 | datos.gob.es；Barcelona Supercomputing Center；研究机构 | 西班牙语/区域语言、气候、医学、超级计算 | B/C |
| 意大利 | dati.gov.it；CINECA；国家研究委员会 CNR | 视觉、文化遗产、医学、制造、科学计算 | B/C |
| 巴西 | dados.gov.br；国家科研机构与大学 | 葡萄牙语、农业、气候、医疗、卫星数据 | B/C |
| 墨西哥 | datos.gob.mx；大学与公共科研机构 | 西班牙语、农业、城市、公共数据 | B/C |
| 阿联酋 | UAE政府开放数据门户；MBZUAI；国家 AI 机构 | 阿拉伯语、能源、城市、医疗、多模态 | B/C |
| 沙特阿拉伯 | SDAIA；国家开放数据平台 | 阿拉伯语、能源、城市、公共服务 | B/C |
| 以色列 | data.gov.il；Technion；Weizmann；Hebrew University | 视觉、语言、医疗、机器人、网络安全研究 | B/C |
| 台湾地区 | data.gov.tw；国家实验研究院及大学研究平台 | 繁体中文、半导体、医疗、制造、语音 | B/C |
| 南非 | data.gov.za；国家科研基金会与大学 | 多语言、农业、气候、公共健康 | B/C |
| 肯尼亚 | Kenya Open Data；大学与科研组织 | 斯瓦希里语/本地语言、农业、健康、金融普惠 | B/C |
| 尼日利亚 | Nigeria Open Data；大学与研究机构 | 多语言、农业、医疗、金融科技 | B/C |
| 印度尼西亚 | Satu Data Indonesia；BRIN；大学研究平台 | 印尼语/地方语言、农业、灾害、海洋 | B/C |
| 越南 | 国家开放数据入口及研究机构 | 越南语、制造、农业、交通、医疗 | C |

说明：B/C 是入口发现等级，不代表该国所有资源都已逐项访问。各国的开放程度、数据可下载性、API 条款和再利用权利差异很大。对国家归属有争议的项目按发布机构和数据来源分别标注。

## 3. 已确认的首批重点平台

### 3.1 美国与国际通用平台
- Data.gov：美国联邦政府开放数据目录；可按 AI、科学、医疗、环境、交通等主题检索。官网：https://data.gov/
- NIST：AI 测试、测量、标准与安全研究入口：https://www.nist.gov/artificial-intelligence
- NSF：科研项目与公开数据资源：https://www.nsf.gov/
- UCI Machine Learning Repository：经典机器学习数据集与基准：https://archive.ics.uci.edu/
- OpenML：数据集、算法、实验和可复现实验共享：https://www.openml.org/
- Hugging Face Datasets：多语言、文本、音频、视觉、多模态数据目录：https://huggingface.co/datasets
- Papers with Code：论文、方法、代码与基准线索；必须回源核验：https://paperswithcode.com/
- Google Research Datasets：https://research.google/resources/
- Google Dataset Search：https://datasetsearch.research.google.com/

### 3.2 中国
- OpenDataLab：https://opendatalab.org.cn/  — AI-ready 数据资源、文档解析/标注工具及公开数据集线索。
- 阿里天池：https://tianchi.aliyun.com/  — 多行业数据与竞赛任务，逐个核对数据条款。
- 中国公开算法与模型项目需按具体机构/仓库核验，不以“中国来源”作为许可证或数据合法性的替代证明。

### 3.3 日本
- AI Japan R&D Network 的 AIST/NICT 数据入口：https://www.ai-japan.go.jp/technologies/audiovisual-processing/nictai/en/
- AIST：https://www.aist.go.jp/
- NICT：https://www.nict.go.jp/
- RIKEN：https://www.riken.jp/

### 3.4 韩国
- AI Hub：https://www.aihub.or.kr/
- AI Hub 覆盖韩语、医疗、图像视频、交通物流、灾害安全、环境、农业、教育、制造和法律等领域；部分资源存在受控访问区，不能把受控数据视为公开可下载数据。

### 3.5 印度
- IndiaAI：https://indiaai.gov.in/
- IndiaAI Datasets Platform 是国家级数据平台建设项目，重点是为 AI 创新提供高质量非个人数据；需核对平台当前实际可用条目与访问方式。

### 3.6 欧盟
- European Data Portal：https://data.europa.eu/
- AI-on-Demand：https://research.aiodp.eu/
- AI-on-Demand 目录聚合数据、模型、论文及工具元数据；通过 API/SDK 发现资源后仍需回到原始发布方核验。
- 欧盟高价值数据主题包括地理空间、地球观测与环境、气象、统计、企业及交通/移动数据。

### 3.7 全球机器学习数据与算法索引
- Hugging Face Hub：https://huggingface.co/
- OpenML：https://www.openml.org/
- UCI：https://archive.ics.uci.edu/
- TensorFlow Datasets：https://www.tensorflow.org/datasets
- Zenodo：https://zenodo.org/
- Figshare：https://figshare.com/
- Harvard Dataverse：https://dataverse.harvard.edu/
- Re3data：https://www.re3data.org/

## 4. AI 算法分类总目录

每个国家和机构的项目都映射到统一分类，避免同一算法因命名不同而重复收录。

1. 传统机器学习：线性/逻辑回归、朴素贝叶斯、SVM、决策树、随机森林、梯度提升、kNN。
2. 聚类与表示学习：K-means、GMM、DBSCAN、HDBSCAN、谱聚类、流形学习、矩阵分解。
3. 深度学习基础：MLP、CNN、RNN、LSTM、GRU、残差网络、归一化、注意力。
4. Transformer 与序列建模：自注意力、稀疏注意力、线性注意力、位置编码、状态空间模型、混合专家。
5. 大语言模型算法：分词、预训练目标、指令微调、偏好优化、RLHF/DPO/GRPO 类方法、检索增强、长上下文、推理时计算。
6. 强化学习：动态规划、Monte Carlo、TD、Q-learning、DQN、PPO、TRPO、SAC、TD3、模型式 RL、多智能体 RL。
7. 生成模型：VAE、GAN、Flow、Diffusion、Consistency、Autoregressive、离散生成。
8. 计算机视觉：检测、分割、跟踪、姿态估计、深度估计、视觉 Transformer、视觉语言模型。
9. 语音与音频：ASR、TTS、声学建模、说话人识别、音频事件检测、神经编解码。
10. 多模态学习：图文对齐、视频理解、跨模态检索、音视频联合建模、具身感知。
11. 图机器学习：GNN、GCN、GAT、GraphSAGE、图聚类、链接预测、知识图谱嵌入。
12. 搜索与检索：倒排索引、BM25、向量检索、ANN、HNSW、重排、混合检索。
13. 优化算法：SGD、Adam、AdamW、L-BFGS、CMA-ES、贝叶斯优化、进化算法、多目标优化。
14. 科学与工程 AI：物理信息网络、神经算子、微分方程求解、材料/药物发现、气候与地球系统模型。
15. 机器人与控制：SLAM、路径规划、模型预测控制、模仿学习、运动规划、强化控制。
16. 隐私与安全：差分隐私、安全聚合、联邦学习、鲁棒性、公平性、可解释性、模型审计。
17. 数据算法：去重、质量评分、异常检测、数据选择、合成数据、主动学习、弱监督、标注一致性。
18. 推理与部署：量化、剪枝、蒸馏、KV Cache、算子融合、编译优化、并行和分布式训练/推理。

## 5. 数据集元数据标准

每个数据集建立一条独立记录，至少包含：
- 唯一 ID、名称、别名、国家/地区、发布机构、维护者。
- 官方页面、下载地址/API、版本、发布时间、最后更新时间、访问日期。
- 任务类型、模态、语言、领域、样本规模、字段结构、数据切分。
- 原始采集来源、采集时间范围、标注方式、标注质量说明。
- 许可证名称与原文链接、商业使用限制、再分发限制、署名要求。
- 隐私/个人信息、敏感属性、版权风险、地理或行业合规要求。
- 是否允许训练、微调、评测、衍生数据发布；未知时标记“待核验”。
- 数据哈希、下载校验、预处理脚本、去重规则、污染检查。
- 已知偏差、代表性限制、数据泄漏风险、失效/撤回记录。

## 6. 算法审查卡标准

每个算法单独建立审查文档：
- 名称、别名、提出者、年份、国家/机构归属（如可确认）。
- 原始论文、官方源码、版本/commit、许可证和依赖许可。
- 数学定义、目标函数、输入输出、适用假设。
- 时间/空间复杂度、收敛条件、数值稳定性、随机性与种子。
- 边界条件、异常输入、失败模式、已知局限。
- 与经典算法/工程变体/后续方法的区别。
- 独立实现、单元测试、性质测试、基准测试。
- 与成熟参考实现的精度/速度/内存对比。
- 复现实验环境、硬件、软件版本、数据版本和结果。
- 结论：采用、保留观察、淘汰、暂不可复现。

## 7. 收集与实现优先级

**P0 — 先建立可靠底座**
- 数据：UCI、OpenML、Hugging Face、Data.gov、European Data Portal、AI Hub、OpenDataLab 等平台的元数据发现和许可证登记。
- 算法：线性/逻辑回归、决策树、随机森林、GBDT、K-means、PCA、SVM、朴素贝叶斯。
- 评测：分类/回归/聚类指标、校准、数据切分、交叉验证、置信区间、数据泄漏检查。

**P1 — 深度学习与生成模型**
- Transformer、CNN、对比学习、VAE、GAN、Diffusion、Consistency。
- 多语言 NLP、ASR、TTS、视觉检测/分割、多模态检索。

**P2 — 强化学习与高级优化**
- DQN、PPO、SAC、TD3、模型式 RL、多目标优化、贝叶斯优化、进化策略。

**P3 — 科学、机器人、图与安全**
- GNN、神经算子、科学机器学习、SLAM、MPC、联邦学习、差分隐私、鲁棒性评测。

## 8. 防止重复、污染和错误归属

- 同一算法有多个实现时，按数学方法建立一个 canonical ID，再登记各国/机构实现。
- 论文、源码、数据集和模型权重分开建记录，不能用其中一个的许可替代其他许可。
- 数据集版本变化必须保留版本与哈希；不能静默替换。
- 多语言数据按语言、地区变体、书写系统和标注规范细分。
- 训练/验证/测试集按原始发布方规则处理；跨数据集去重，排查 benchmark contamination。
- 对个人信息、医疗、金融、生物识别、未成年人数据采用更严格审查；不因“公开可见”就自动视为可训练。
- 不采集泄露数据、凭据、绕过访问控制的数据或违反服务条款的内容。
- 对闭源/未公开内部算法只记录公开论文和可验证描述，不声称获得内部源码或训练数据。

## 9. 第一轮来源依据

- OECD.AI Policy Navigator（覆盖 80+ 司法辖区/组织）：https://oecd.ai/en/dashboards/policy-initiatives/ai-hub
- 韩国 AI Hub 平台说明：https://oecd.ai/en/dashboards/policy-initiatives/ai-hub
- 美国 Data.gov：https://data.gov/
- 欧盟 European Data Portal：https://data.europa.eu/
- 欧盟 AI-on-Demand：https://research.aiodp.eu/
- 日本 AIST/NICT 数据入口：https://www.ai-japan.go.jp/technologies/audiovisual-processing/nictai/en/
- 印度 IndiaAI Datasets Platform：https://indiaai.gov.in/hub/indiaai-datasets-platform
- 中国 OpenDataLab：https://opendatalab.org.cn/
- 阿里天池数据集：https://tianchi.aliyun.com/specials/promotion/about
- Google Research Datasets：https://research.google/resources/
- Hugging Face Datasets 文档：https://huggingface.co/docs/hub/en/datasets-overview
- OpenML 数据集文档：https://docs.openml.org/contributing/backend/Datasets/
- UCI Machine Learning Repository：https://archive.ics.uci.edu/

## 10. 本轮结论与未完成事项

已完成：
- 建立全球国家/地区资源地图与统一算法分类。
- 列出首批国家级、跨国级和研究机构入口。
- 定义算法、数据、模型、评测四类资产的元数据和许可审查要求。
- 定义 P0–P3 的后续研究顺序。

尚未完成：
- 尚未逐一穷尽所有国家、大学、实验室、企业和政府部门。
- 尚未逐条下载/校验数据集，也未对所有数据集许可作出结论。
- 尚未逐文件审查所有算法源码。
- 本文目录中的算法不代表已经在 VANTHEX-Algorithm 中实现。
- 本文列出的资源入口不代表所有资源都可自由训练或商用。

下一步应按国家/地区分批建立资源清单，再按算法领域逐项源码审查、独立实现、测试和 benchmark；每次提交都记录真实的验证结果。
