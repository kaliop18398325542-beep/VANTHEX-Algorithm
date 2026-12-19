# 全球开源社区 AI 算法候选收集（第二批）

> 状态：本批为官方仓库候选登记。除明确写明的仓库页面信息外，尚未完成固定版本源码审查、完整许可证审查、独立复现或本项目 benchmark。不要将作者/项目自述的性能数字当成本项目实测结果。

## 1. 新增候选

| 项目 | 官方仓库 | 研究对象 | 重点价值 | 状态 |
|---|---|---|---|---|
| FlashInfer | https://github.com/flashinfer-ai/flashinfer | Attention、GEMM、MoE kernels；KV cache 布局；动态请求调度 | 面向 LLM serving 的可组合 GPU kernel 与负载均衡调度 | DISCOVERED |
| DataTrove | https://github.com/huggingface/datatrove | 大规模文本抽取、过滤、去重、pipeline | 训练数据治理；可组合处理块；本地/集群工作流 | SOURCE_DISCOVERED；仓库页面显示 Apache-2.0，仍待固定版本核验 |
| CleanRL | https://github.com/vwxyzjn/cleanrl | PPO、DQN、C51、DDPG、TD3、SAC、PPG 等单文件 RL 实现 | 每个算法变体集中呈现实现细节，便于逐行审计与复现 | DISCOVERED |
| Tianshou | https://github.com/thu-ml/tianshou | Online/offline RL、on/off-policy、multi-agent 与 model-based 算法接口 | 模块化研究实现；注意 v2 有重大 API 重构 | DISCOVERED |
| Dion | https://github.com/microsoft/dion | Muon、Dion2/Dion3、NorMuon 正交优化器 | 分布式训练中的正交优化器实现，值得与 AdamW/Muon 基线比较 | DISCOVERED |

## 2. 数学与工程审查任务

### FlashInfer
- 研究：KV cache 多种存储布局、attention kernel 模板、JIT specialization、plan/run 分离与负载均衡。
- 正确性：与高精度参考 attention 对比输出和梯度误差；覆盖 ragged/paged KV、mask、不同 head size 和序列长度。
- 性能：分别测 prefill/decode、短长上下文、单请求/批请求、不同 GPU 架构；报告 kernel latency、端到端 inter-token latency、吞吐和显存。
- 归因：将 kernel、调度、缓存布局的收益做消融，不能将端到端系统提升全归因于单个 kernel。

### DataTrove
- 研究：文本解析、语言识别、质量过滤、近重复/精确重复去重、分片、数据流式处理。
- 正确性：构造重复样本、近重复、乱码、混合语言、空文档、超长文档和异常输入测试。
- 质量：记录每个过滤阶段的保留率、误删率、漏删率、吞吐、峰值内存与可重启能力。
- 合规：逐数据源记录原始来源、许可、个人信息与再分发限制；工具本身可用不代表被处理数据可自由训练。

### CleanRL
- 研究：将 PPO/DQN/SAC 等算法的实现细节与论文公式逐项对照。
- 正确性：核对 advantage normalization、GAE、target update、entropy、clipping、termination/truncation 语义。
- 复现：使用官方 benchmark 配置和固定随机种子；报告多种子均值/方差。
- 定位：CleanRL 是便于研究审计的单文件实现范式，不应误当作一个新的 RL 数学算法。

### Tianshou
- 研究：Replay Buffer、Collector、policy/algorithm 分离、offline RL 数据流和多智能体接口。
- 版本：v2 与早期版本 API 不兼容，审查必须固定版本。
- 正确性：核对 n-step return、优先经验回放、重要性采样权重、并行采样和终止标志。
- 定位：它主要提供模块化算法实现与研究基础设施，不能将框架功能全部算作新算法。

### Dion / Muon 系列
- 研究：正交化更新、矩阵参数更新、分布式张量并行和通信/计算开销。
- 正确性：检查矩阵形状、正交化迭代误差、数值稳定性、低秩/小矩阵退化情况。
- 基准：与 SGD、AdamW、Muon 在相同模型、数据、token budget、batch、精度和训练预算下比较收敛速度、最终验证指标、吞吐、显存与通信成本。
- 版本：仓库说明 Dion 是 legacy，优先研究 Dion2/Dion3 与 NorMuon，但必须先审原始论文/算法定义。
- 限制：不能因优化器名称较新或微软发布就推断其普遍优于 AdamW。

## 3. 新增研究问题

1. FlashInfer 与 vLLM、FlashAttention 的功能边界和依赖关系是什么？避免重复收录相同 kernel。
2. DataTrove 的去重/过滤方法哪些是通用算法，哪些只是 pipeline orchestration？
3. CleanRL 的同一算法实现与 OpenAI Baselines、Spinning Up 的差异来自公式、超参数还是工程细节？
4. Tianshou v2 的算法覆盖与数据流设计是否能为本项目提供可复用的参考规格？
5. Dion2/Dion3/NorMuon 在何种参数形状、模型规模、并行配置下有可重复收益？

## 4. 许可与复现门槛

- 每个仓库固定 tag/commit 后读取 LICENSE、NOTICE、子目录许可和依赖声明。
- 数据来源与数据许可单独审查，不能由 DataTrove 的许可证推导数据集许可。
- 论文结果、作者 benchmark、第三方复现和 VANTHEX 自己的测试分别标记。
- 不直接复制未经许可审查的代码；优先依据论文和公开规格独立实现。
- 任何“更快/更好”结论都必须附同条件基准配置、原始结果和误差范围。

## 5. 来源依据

- FlashInfer 官方仓库与论文：https://github.com/flashinfer-ai/flashinfer 、https://arxiv.org/abs/2501.01005
- DataTrove 官方仓库：https://github.com/huggingface/datatrove
- CleanRL 官方仓库与 JMLR 论文：https://github.com/vwxyzjn/cleanrl 、https://jmlr.org/papers/v23/21-1342.html
- Tianshou 官方仓库与论文：https://github.com/thu-ml/tianshou 、https://arxiv.org/abs/2107.14171
- Dion 官方仓库：https://github.com/microsoft/dion

本批新增 5 个候选；均未标记为 ADOPTED。
