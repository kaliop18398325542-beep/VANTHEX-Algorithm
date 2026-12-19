# Huawei Noah NAP 源码级审查（部分）

- 上游仓库：https://github.com/huawei-noah/HEBO/tree/77636146d2a2208d971e589062d4ec3d050029f0/NAP
- 固定审查点：huawei-noah/HEBO@77636146d2a2208d971e589062d4ec3d050029f0
- 论文：End-to-End Meta-Bayesian Optimisation with Transformer Neural Processes，NeurIPS 2023。
- 状态：SOURCE_REVIEWED_PARTIAL；未安装依赖、未运行训练/测试、未复现论文结果、未移植。

## 1. 算法定位

NAP（Neural Acquisition Process）不是通用对话模型，也不是简单把 Transformer 接到 BO 上。它是一个端到端 meta-Bayesian optimization 方法：从多个相关任务的历史观测中学习一个策略，直接为候选点输出 acquisition score/动作分布，同时学习目标函数的概率预测作为辅助训练信号。

论文动机是把 surrogate model 与 acquisition function 联合学习，而不是分别拟合。论文摘要说明其以 Transformer Neural Process 架构预测 acquisition values，并用 RL 优化跨任务的累计 regret；辅助预测损失用于缓解 RL 奖励稀疏和 Transformer 从零训练不稳定的问题。

## 2. 模型结构与关键机制

### 2.1 上下文与候选点 token

固定源码：
- NAP/nap/policies/transformer.py
- NAP/nap/policies/nap.py

常规数值版流程：
1. 对输入候选/历史 x 使用线性层编码。
2. 对已观测 y 使用独立线性层编码。
3. 历史 token 由 x embedding + y embedding 构成；未评估 query token 只使用 x embedding。
4. 拼接历史与 query token 后送入 TransformerEncoder。
5. 对 query token 的输出做 bucket decoder，形成目标函数预测分布。
6. 依据配置选择 EI、UCB、MLP acquisition head 或直接输出模型预测。
7. 可选 value head 输出 PPO critic value。

源码使用无位置编码的 TransformerEncoder，并通过 query mask 控制注意力：
- 历史 token 可读取历史上下文；
- query token 可读取历史上下文和自身；
- query token 之间不能互相读取。

这一结构实现论文强调的 history-order invariance（历史点顺序不变性）与 query independence（一个 query 的预测不依赖同批其他 query）。这两项是值得保留的结构性归纳偏置，不应在重写时误删。

### 2.2 辅助概率建模

预测头支持：
- 一个输出维度：平方误差；
- 两个输出维度：均值 + softplus 方差参数，使用 Gaussian NLL；
- 多 bucket 输出：离散 BarDistribution，对应 bucket log-likelihood/交叉熵式损失。

这项辅助损失为 Transformer 提供可监督的函数预测目标；它不是简单的“预测下一个 token”。

### 2.3 Meta-RL / PPO 优化

PPO_NAP 的 batch 更新组合：
- PPO clipped policy objective；
- critic value MSE；
- entropy regularization（可选）；
- 辅助预测损失；
- 可选 covariance regularization。

训练脚本示例配置包括 PPO、GAE(lambda)、advantage normalization、梯度裁剪、gradient accumulation、并行 rollout workers 和可选 DDP。任务环境每轮选择一个 query，评估黑盒目标、更新历史，再产生 regret-derived reward。

重要区分：
- PPO/GAE 是已知 RL 算法组件，不是 NAP 新发明的优化公式；
- NAP 的主要贡献在 Transformer Neural Process 的 query/history 注意力结构、联合预测 acquisition 与目标分布，以及跨任务 end-to-end meta-training；
- 训练环境中的随机函数、GP、HPO 数据与真实任务数据是训练/评测支撑，不是算法权重本身。

## 3. 源码发现的问题与工程风险

### P1：NAP 子目录存在不同文件级许可证

已读取：
- NAP/LICENSE：声明 MIT；
- NAP/nap/policies/nap.py：文件头声明 MIT；
- NAP/nap/policies/transformer.py：文件头声明 MIT；
- NAP/nap/environment/function_gym_nap.py：文件头声明 MIT；
- NAP/nap/environment/function_gym.py：文件头明确声明 GNU AGPL-3.0；
- NAP/README.md：另列出 metabo-iclr2020/MetaBO 的 AGPL-3.0 许可说明。

因此不能把 NAP 整个目录笼统标成 MIT，也不能因为目录级 LICENSE 是 MIT 就覆盖明确带 AGPL 文件头的 function_gym.py。该文件定义 MetaBOEnv，并被 scripts/metabo 下的实验脚本引用。需要按文件来源和派生关系做许可隔离；在完成法律/来源核验前，不复制或改写该 AGPL 文件及其派生部分。MIT 标头文件也仍需逐文件检查是否包含来自 AGPL 上游的实质性代码。

### P1：数据与 pickle 信任边界

NAP/nap/environment/hpo.py 使用 pickle.load 读取 HPO 数据文件；训练脚本依赖外部 HPO_data/HPOB_data 与预训练 GP 文件路径。不能对不可信来源的 pickle 直接反序列化。数据集、GP checkpoint、模型权重的许可和 provenance 与代码许可分开审查。仓库 README 的训练命令不代表所有实验数据已包含在仓库内。

### P2：top-k 过滤器在 top_k=0 时存在未定义变量

NAP/nap/policies/nap.py 的 top_k_top_p_filtering：
- 只有 top_k > 0 时才定义 indices_to_remove；
- 函数末尾无条件 return logits, indices_to_remove；
- 因此显式配置 top_k=0 时会触发 UnboundLocalError。
此外 top_p 的过滤逻辑目前整段注释，top_p 参数不会执行 nucleus filtering。默认 top_k=5 不触发前述未定义变量，但配置边界需要测试。

### P2：fine_tune 分支尚不能视为可用功能

NAP.forward 的 fine_tune 分支包含 breakpoint()，且将多个 parameters() 生成器用 + 相加后传入 list；在标准 PyTorch 中生成器不能这样直接相加。默认 self.fine_tune=False，因此常规路径不触发；若未来启用该路径，需先修复并加测试，不能把该分支描述为已完成在线微调能力。

### P2：旧依赖与复现环境

NAP/requirements.txt 指定 gym==0.25、botorch==0.8.0、numpy==1.22.0，但 torch 未固定版本。代码中使用 np.asscalar 等旧 API；在当前固定 numpy 1.22 环境可能仍可运行，但 NumPy 2.x 已移除此 API。需要建立明确 lockfile/容器和现代依赖兼容测试，不能直接用最新依赖假设可运行。

### P2：训练更新边界需要回归测试

PPO_NAP.optimize_on_batch 按 grad_accumulation 的整数倍执行 optimizer.step；最后不足一个累积组的梯度没有在该函数退出前显式 flush/step/zero。它们可能跨到下一批更新继续累积，最终尾部梯度也可能未应用。需要构造 minibatch 数不能被 grad_accumulation 整除的单测，明确预期语义后再修复；当前列为待验证训练循环风险，不宣称已证明训练结果错误。

## 4. 许可与复用结论

- NAP/LICENSE 和若干核心模型文件声明 MIT，可作为独立审查对象。
- function_gym.py 明确标注 AGPL-3.0；该文件及其派生部分不能按 MIT 处理。
- README 中 MetaBO AGPL 提示进一步说明该目录有外部来源边界；不能仅依据根/目录 LICENSE 推断全部代码均为 MIT。
- 论文、源码、数据集、预训练权重、实验结果和第三方依赖分别核验；HPO-B、抗体、MIP/EDA 等任务数据不得默认可再分发。

推荐 VANTHEX 采用“独立实现数学与接口”的路径，不直接复制 NAP 代码。保留核心设计：集合式历史表示、无位置编码、query-independent mask、概率预测辅助任务、学习型 acquisition head、跨任务 regret 优化。重新实现时对 AGPL 文件做完全隔离，不引入该文件或其派生实现。

## 5. 独立实现的验证矩阵

1. **结构性质**：打乱历史观测顺序，输出应在数值容差内保持不变。
2. **Query independence**：同一历史下，单独预测 q 与把 q 放入不同 query batch 中，预测应一致。
3. **无泄漏 mask**：query token 不得读取其他 query token；未来/未观测 y 不得进入历史表示。
4. **概率校准**：NLL、CRPS、覆盖率、方差排序与 OOD 任务不确定性。
5. **BO 效果**：同一任务划分、同一初始点、同一黑盒调用预算，对照 Random Search、EI-GP、MetaBO/NP-EI 等可复现基线。
6. **训练稳定性**：PPO clip fraction、KL、entropy、value loss、auxiliary NLL、梯度范数、NaN/Inf、不同 seed 方差。
7. **工程边界**：top_k=0、batch size=1、单 query、多 query、mixed categorical/numeric、CPU/GPU、DDP 与 checkpoint resume。
8. **数据治理**：数据 manifest、任务级 train/validation/test 切分、pickle 安全边界、权重与数据许可记录。

## 6. 当前结论

NAP 是值得深入的高价值候选：其关键价值是把可交换历史上下文、query 独立的 Transformer Neural Process、概率预测辅助损失和 RL acquisition learning 组合成 meta-BO 策略。它适合优化器/超参数调优/昂贵黑盒搜索，不是通用 LLM 或通用“自主智能”。

本次只完成固定版本的部分源码与许可证审查。没有运行上游训练或测试，没有复现论文性能，没有下载/复制实验数据或权重，没有新增 VANTHEX 算法实现，也没有将 NAP 标记为已采用。
