# 全球开源社区 AI 算法候选收集（第三批）

> 状态：本批新增 8 个候选，依据公开论文、官方仓库或项目文档登记。尚未完成固定 commit 的逐文件源码审查、完整许可证审查、独立复现或 VANTHEX benchmark。论文报告与项目自述不等于本项目实测。

## 1. 新增候选

| 项目 | 官方来源 | 研究对象 | 值得研究的原因 | 当前状态 |
|---|---|---|---|---|
| Lion | https://github.com/google/automl/tree/master/lion | 符号程序搜索发现的 EvoLved Sign Momentum 优化器 | 只维护动量状态；更新方向采用符号，显存与更新规则值得和 AdamW 对照 | DISCOVERED；上游仓库已归档，固定历史版本与许可证待核 |
| Sophia | https://github.com/Liuhong99/Sophia | Sophia-G 二阶随机优化器；对角 Hessian 估计与裁剪 | 以低频曲率估计改善参数更新；适合研究额外计算成本与收敛收益 | DISCOVERED |
| DSIR | https://github.com/p-lambda/dsir | Importance Resampling 数据选择；基于特征分布匹配训练语料 | 将训练数据选择从纯启发式过滤提升为可量化的分布匹配问题 | DISCOVERED |
| DataComp | https://github.com/mlfoundations/datacomp | 多模态图文训练集策展与固定训练协议评估 | 可比较过滤、数据来源与数据组合对模型质量的影响 | DISCOVERED；数据与图像权利需逐项审查 |
| StripedHyena | https://github.com/togethercomputer/stripedhyena | Hyena 长卷积与局部/分组注意力混合架构 | 探索长上下文下卷积、门控与注意力的组合，不局限于标准 Transformer | DISCOVERED |
| RWKV-FLA | https://github.com/RWKV-Vibe/rwkv-fla | RWKV/线性注意力模型的 Triton kernel | 研究递归/线性序列模型的 GPU kernel、并行扫描和推理效率 | DISCOVERED |
| CORL | https://github.com/tinkoff-ai/CORL | CQL、IQL、AWAC、TD3+BC、EDAC、ReBRAC 等离线/离线转在线 RL 实现 | 单文件实现利于逐项对照论文公式与复现实验；需留意上游维护状态 | DISCOVERED |
| Sample Factory | https://github.com/alex-petrenko/sample-factory | APPO/PPO 高吞吐同步与异步采样训练系统 | 研究采样器、并行环境、off-policy correction 与单机训练吞吐之间的权衡 | DISCOVERED |

## 2. 数学与工程审查任务

### Lion
- 核对符号动量更新的精确定义、权重衰减处理、超参数缩放规则及其与 AdamW 的差异。
- 基准必须控制 token 数、模型、batch、学习率调参预算、精度和硬件；同时报告训练损失、下游质量、GPU 时间、峰值显存。
- 不能把“状态张量更少”直接等同于训练整体更快或最终效果更好。
- Google 仓库页面显示该目录所在 automl 仓库已归档；仅将其作为算法与历史实现来源，不假定仍在维护。

### Sophia
- 对照论文核验 Hessian 对角估计器、估计频率、EMA、分母稳定项、逐坐标 clipping 与 Sophia-G 具体实现。
- 比较每步额外开销、总训练 FLOPs、达到同一验证损失所需 token/step、最终下游任务质量。
- 检查曲率估计偏差、稀疏/低精度梯度、非有限值与不同 batch 尺寸下的稳定性。
- 论文报告的加速结果是作者实验结论，不作为 VANTHEX 实测。

### DSIR
- 核验 importance resampling 的特征表示、目标分布估计、权重截断/平滑和抽样过程。
- 用可控合成语料验证目标分布匹配、权重退化、采样方差和分布偏移。
- 比较随机抽样、规则过滤、近重复去重与 DSIR；评估数据质量时固定模型、token 预算和训练配方。
- 重点记录数据选择耗时、内存、有效样本多样性与下游任务表现。

### DataComp
- 将它视为数据策展 benchmark/实验协议，不误记为单一过滤算法。
- 研究图文相似度过滤、元数据过滤、去重、来源混合及数据质量评估。
- 评估数据泄漏、近重复跨 split、语言/主题偏差、图文错配与版权风险。
- CommonPool 中样本来自公开互联网，不代表图片本身可以自由复制、再发布或用于任意训练。

### StripedHyena
- 核验 Hyena 长卷积、门控、局部/分组注意力的计算图与复杂度。
- 与标准 attention、FlashAttention 和线性序列模型分别比较；统一上下文长度、模型参数量、训练 token 和硬件。
- 覆盖长距离检索、复制/定位、语言建模、长上下文推理及递归生成状态正确性。
- 报告 prefill/decode latency、吞吐、显存和长序列数值误差。

### RWKV-FLA
- 固定具体模型变体与 kernel commit，拆分算法公式和 Triton 工程优化。
- 检查并行 scan 与递归逐 token 推理是否一致；覆盖不同 head/state shape、序列长度、dtype、mask 和边界长度。
- 与朴素 PyTorch 参考实现逐项比对前向输出及梯度。
- benchmark 记录 GPU 型号、Triton/CUDA 版本、编译时间、kernel latency、端到端吞吐和显存。

### CORL
- 逐算法核对 CQL/IQL/AWAC/TD3+BC/EDAC/ReBRAC 等论文公式、数据归一化、终止标志、target update 和评估协议。
- 采用固定 D4RL 或其他明确许可的数据版本，记录数据集哈希、环境版本和随机种子。
- 报告多随机种子均值、标准差/置信区间，不能只挑最好一次运行。
- 先确认上游仓库当前维护状态与依赖锁定；不要把实现集合误认为一个新算法。

### Sample Factory
- 研究 APPO/PPO、异步采样、批次队列、环境并行、off-policy correction 和训练资源调度。
- 将算法收益与系统吞吐收益分开做消融。
- 在相同环境步数与相同墙钟时间两种口径下分别报告样本效率和训练效率。
- 检查异步队列延迟、策略版本陈旧度、吞吐饱和、确定性和多环境稳定性。

## 3. 本批优先级建议

1. **优先独立复现：Lion、Sophia。** 两者适合在现有算法库里先做小规模、可控的优化器对照；先完成公式与数值测试，再进入模型训练 benchmark。
2. **优先做数据算法原型：DSIR。** 可先用小型合成语料验证分布匹配与 importance resampling，不需要立即准备大规模训练集。
3. **优先做系统/架构审查：RWKV-FLA、StripedHyena。** 两者硬件和依赖要求较高，先读公式和 kernel，再决定是否搭建 GPU 环境。
4. **RL 作为独立实验组：CORL、Sample Factory。** 先复核算法定义、环境和数据集，再做复现，避免把训练系统吞吐误判为算法优势。
5. **DataComp 作为评测框架：** 先复用其公开评测思路，暂不下载或再分发未经权利审查的原始图像。

## 4. 许可与证据规则

- 每个仓库必须固定 tag/commit；逐项读取根 LICENSE、NOTICE、子目录许可、依赖许可证和模型/数据许可。
- 论文可读、代码可读、权重可下载、数据可下载是四种不同状态，分别登记。
- 公开互联网数据不自动获得训练、再发布或商业使用授权。
- 仅在许可证允许且保留要求满足时才考虑复制/适配源码；否则优先按论文独立实现。
- 作者报告、第三方复现、VANTHEX 自己的测试分栏记录，禁止混写。

## 5. 来源依据

- Lion 论文：https://openreview.net/forum?id=ne6zeqLFCZ
- Lion 官方实现：https://github.com/google/automl/tree/master/lion
- Sophia 论文：https://arxiv.org/abs/2305.14342
- Sophia 官方实现：https://github.com/Liuhong99/Sophia
- DSIR 官方实现：https://github.com/p-lambda/dsir
- DataComp 论文：https://arxiv.org/abs/2304.14108
- DataComp 官方实现：https://github.com/mlfoundations/datacomp
- StripedHyena 官方实现：https://github.com/togethercomputer/stripedhyena
- RWKV-FLA 官方实现：https://github.com/RWKV-Vibe/rwkv-fla
- CORL 官方实现与文档：https://github.com/tinkoff-ai/CORL 、https://corl-team.github.io/CORL/
- Sample Factory 官方实现与论文：https://github.com/alex-petrenko/sample-factory 、https://arxiv.org/abs/2006.11751

本批新增 8 个候选；均未标记为 IMPLEMENTED、REPRODUCED、BENCHMARKED 或 ADOPTED。
