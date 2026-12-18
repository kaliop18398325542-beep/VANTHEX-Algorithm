# HEBO / MCBO 源码级审查（部分）

- 上游：https://github.com/huawei-noah/HEBO
- 固定审查点：`77636146d2a2208d971e589062d4ec3d050029f0`
- 状态：SOURCE_REVIEWED_PARTIAL；未运行上游测试、未移植、未 benchmark。

## 项目边界

HEBO 是 Noah's Ark Lab 的研究代码集合；MCBO 是其中面向组合变量/混合变量黑盒优化的独立子项目。MCBO README 明确说明它提供可组合的优化组件，拼装出的算法不应被称为各论文方法的官方实现。README 报告的 47 个 MCBO 组合、10 个任务和 4000 多次实验是上游论文/README 的实验记录，不是 VANTHEX 实测，也不意味着存在 47 个互不相关的新数学算法。

## 算法链路

1. SearchSpace：连续、离散、类别变量编码、反变换与约束检查。
2. 初始设计：uniform / Sobol / scrambled Sobol。
3. Surrogate：GP、组合/随机分解 GP、稀疏 Bayesian linear regression。
4. Acquisition：EI、LCB、Thompson Sampling。
5. Acquisition optimizer：GA、SA、LS、交错离散/连续搜索、MAB、message passing、random search。
6. Trust region：Casmopolitan 同时维护数值半径与类别 Hamming 半径，依据成功/失败反馈调整。
7. 真实目标反馈写入 buffer，进入下一轮。

## 关键数学

### 混合核

`MixtureKernel` 将类别核 (k_c) 与数值核 (k_n) 组合：

[
k(x,x')=(1-lambda)(k_c+k_n)+lambda k_ck_n
]

(lambda) 可固定或作为受区间约束的可学习参数。类别核包括 Overlap、Transformed Overlap、Hamming Embedding、String Subsequence Kernel 等；数值维可使用 Matérn 等核，避免将类别 ID 错当连续数值。

### GP 代理模型

`ExactGPModel` 使用 GPyTorch Exact GP，以边际似然优化超参数；默认 double precision、Adam，并对训练数据量、Cholesky 尺寸设上限。训练点超限会下采样；目标标准化过程还加入小幅随机扰动。复现时必须显式记录 RNG、采样索引、模型配置和失败恢复情况。精确 GP 的矩阵计算会随样本数增长而昂贵。

### 采集函数

最小化问题的 EI：

[
u=(y_{min}-mu)/sigma,quad EI=sigma[uPhi(u)+phi(u)]
]

源码返回 (-EI)，统一交给最小化接口。LCB 为：

[
LCB=mu-etasigma
]

独立实现仍需补齐非有限方差、零方差、极端尺度与 dtype 边界。

### 候选优化和信赖域

GA 在约束过滤后的搜索空间中优化 acquisition；有信赖域时，初始种群限制在当前区域。IS 将离散爬山与连续梯度搜索交错；MAB 将类别维 bandit 与数值维梯度结合；MP 面向特定随机树分解 GP。Casmopolitan 分别维护数值归一化半径与类别 Hamming 半径，并包含成功/失败容忍阈值和重启策略。

## 源码发现的问题

### P1：模块级默认字典被原地修改

`MCBO/mcbo/optimizers/bo_builder.py:get_acq_optim` 多处分支采用：

```python
kwargs = DEFAULT_ACQ_OPTIM_IS_KWARGS
kwargs.update(acq_optim_kwargs)
```

这会直接修改模块级共享字典。一次构建传入的覆盖参数可能污染后续构建，导致实验顺序依赖。建议每个分支先 `.copy()`，并增加“先自定义、后默认”的顺序无关性测试。

### P1：String Subsequence Kernel 配置键疑似误接

`gp_ssk` 分支把 `ssk_gap_decay` 同时用于 `gap_decay`、`match_decay` 和 `max_subsequence_length`。后两项无法独立配置，默认最大子序列长度还会接收到 gap decay 的浮点值，而不是独立的整数长度参数。建议分别读取 `ssk_gap_decay`、`ssk_match_decay`、`ssk_max_subsequence_length`，增加默认值、类型、边界和核矩阵数值测试。

### P2：随机性与预算治理

目标扰动、训练数据下采样、Sobol 初始化、GA/SA 都涉及随机状态。VANTHEX 应把 RNG 显式传入，记录 seed、采样索引、真实目标调用次数、重复点、失败评估和 wall-clock。算法比较应固定真实目标调用预算，而不只是迭代次数。

## 许可证

固定审查点的 `MCBO/LICENSE` 已读取，为 MIT，版权声明 Huawei Technologies Co., Ltd. 2023。复用代码需保留版权与许可声明。此许可不自动覆盖 HEBO 其他子项目、第三方依赖、数据集或模型权重。NAP README 另提示 MetaBO 依赖采用 AGPL-3.0，需单独处理。

## VANTHEX 建议

优先独立实现：混合搜索空间类型/编码、EI/LCB/TS 接口、Overlap/Transformed Overlap 核、GA/局部搜索/MAB acquisition optimizer、数值+类别双半径信赖域。GP 后端作为可选依赖，不要强制进入核心库。先在公开混合变量任务上与 Random Search、纯 GA、纯 SA 对照，再决定保留哪些组件。

## 未完成

未运行上游 MCBO 测试或全量论文复现实验；未审查全部依赖；未新增 VANTHEX 代码、测试或 benchmark。两个 P1 是固定源码中可直接观察到的配置缺陷，仍需最小复现实验确认影响范围。
