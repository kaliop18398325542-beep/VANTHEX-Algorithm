# Lion 优化器源码级审查

- 审查日期：2026-12-18
- 算法论文：Xiangning Chen et al., *Symbolic Discovery of Optimization Algorithms*，arXiv:2302.06675
- 官方实现：https://github.com/google/automl/tree/master/lion
- 审查固定点：google/automl `master` 当前解析到 commit `6a54c8741e7c3265d4547c4f35f47a0391122dc5`；实现文件 `lion/lion_pytorch.py`
- 状态：SOURCE_REVIEWED_PARTIAL；尚未移植、运行测试或 benchmark。

## 1. 算法定位

Lion（EvoLved Sign Momentum）是通过符号程序搜索发现的优化器。它不维护 AdamW 的一阶矩和二阶矩两个状态张量，而只维护一个动量 EMA；更新时先将当前动量与当前梯度按第一组系数混合，再取逐元素符号。它不是 AdamW 的简单换皮：更新方向与幅值机制都不同。

## 2. 更新公式

令梯度为 (g_t)，动量状态为 (m_t)，两个系数为 (eta_1,eta_2)：

[
u_t=operatorname{sign}(eta_1m_{t-1}+(1-eta_1)g_t)
]

[
	heta_t=(1-etalambda)	heta_{t-1}-eta u_t
]

[
m_t=eta_2m_{t-1}+(1-eta_2)g_t
]

重要：用于当前参数更新的混合量使用 (eta_1)，而写回长期动量状态使用 (eta_2)。两者不能混成一个 EMA。官方 PyTorch 源码的顺序是先 decoupled weight decay，再计算 update，再更新参数，最后更新动量状态。

## 3. 源码逐项观察

官方 PyTorch 实现核心路径：
1. 对每个有梯度的参数执行 `p.data.mul_(1 - lr * weight_decay)`。
2. 首次使用时创建 `exp_avg = zeros_like(p)`。
3. 计算 `update = exp_avg * beta1 + grad * (1-beta1)`。
4. 执行 `p.add_(update.sign_(), alpha=-lr)`。
5. 执行 `exp_avg.mul_(beta2).add_(grad, alpha=1-beta2)`。

这与上面的公式一致。状态只有一个与参数同形状的 `exp_avg`，因此相对 AdamW 的两个全尺寸状态张量可节省约一个参数量级的优化器状态内存；实际显存还取决于参数/梯度精度、master weights、分片和框架实现。

## 4. 已发现的工程审查点

- 参数校验：源码校验 `lr >= 0` 和 beta 范围，但 `weight_decay` 未做非负/有限数检查；`lr=+inf` 也可能通过当前比较。独立实现必须校验所有超参数均为有限值，且 lr、weight_decay 非负。
- 稀疏梯度：源码没有明确的稀疏梯度支持契约；需要明确拒绝或实现，不可让底层算子随机报错。
- 数值与 dtype：需要测试 FP32、BF16/FP16 梯度、极端梯度、零梯度、非有限梯度、参数/梯度设备不一致。
- 参数更新：优先用受控的 no-grad 原位参数更新，避免直接依赖 `p.data` 的不安全别名习惯。
- 梯度累积：Lion 使用传入的最终梯度；梯度缩放、累积和 clipping 必须在 optimizer.step 前按训练协议执行。
- 权重衰减：是 decoupled decay；不要误写成把 (lambda	heta) 加入梯度再取 sign。两者不是同一个算法。
- beta 解释：官方 README 给出的典型 (eta_1=0.9,eta_2=0.99)；这些是搜索所得配置，不代表所有任务最优。
- 学习率：官方建议 Lion 的 lr 常比 AdamW 小约 3–10 倍，并按比例提高 weight decay；必须在同等调参预算下比较，不能照搬单个任务的超参。

## 5. 优势与局限

优势：
- 单个动量状态张量，优化器状态内存低于 AdamW 常见的双矩状态。
- 更新规则短、容易实现与审查。
- 对大 batch 的训练配置有吸引力；论文和官方报告展示了多个任务上的竞争力。

局限：
- sign 更新使每个非零坐标的更新幅度基本相同，丢失梯度幅值信息，可能对小 batch 噪声和稀疏梯度敏感。
- 官方文档指出 Lion 通常偏好较大的 batch；这不是硬性要求，但必须在小/中/大 batch 上做消融。
- 更低状态内存不等于训练必然更快；真实吞吐取决于融合 kernel、通信、内存带宽和模型结构。
- 上游 `google/automl` 仓库已于 2026-05-06 归档。算法仍可研究，但不应将其视为活跃维护项目。

## 6. 许可证与复用

- 根 LICENSE：Apache-2.0。
- `lion_pytorch.py` 文件头明确标注 Apache-2.0。
- 若直接复制/改编该实现，需保留版权与许可证，修改文件需标明变更，并遵守 NOTICE（若分发中存在）。
- 本审查读取了根 LICENSE 和具体 PyTorch 文件头；其他框架实现、依赖和整个仓库其他子目录未逐项审查。
- 建议 VANTHEX 按公式独立实现，并在 review 中引用论文与官方实现；如直接移植代码则另建第三方许可清单。

## 7. VANTHEX 独立实现规格

建议新增 `algorithms/optimizers/lion.py`，接口遵循 PyTorch Optimizer 生态但保持可选依赖：
- `LionState`: 每个参数仅保存 momentum。
- `step(parameters, gradients, lr, betas, weight_decay)`。
- 默认不做 bias correction；与论文/官方公式一致。
- 支持 parameter groups；拒绝不支持的 sparse gradient。
- 明确 decay 是否应用于所有参数；提供 no_decay 分组以处理 bias、LayerNorm 等参数。
- 对梯度是否已 unscale、clip 的责任写进文档。

## 8. 必须通过的测试

1. 单步手算对照：验证 update 使用 beta1、state 使用 beta2。
2. 多步手算轨迹对照，验证 decay 顺序。
3. beta1 与 beta2 不相等时专门测试，防止实现误用。
4. 零梯度、零动量、正负梯度与 sign(0) 行为。
5. weight_decay=0 与非零；检查 decoupled decay。
6. NaN/Inf/负 lr/负 decay/非法 beta 拒绝。
7. 稀疏梯度明确拒绝。
8. 参数组不同 lr/betas/decay。
9. 与固定版本官方实现逐步参数差分（相同 dtype、初始状态和梯度）。
10. FP32 数值基线；BF16/FP16 仅在明确支持后验证。

## 9. Benchmark 方案

基线：SGD+momentum、AdamW、Lion；相同模型、初始化、训练数据顺序、token 数、batch、scheduler、精度、梯度裁剪和调参预算。记录：
- 最终验证 loss/perplexity 或任务指标；
- 达到同一质量阈值所需 tokens、steps、wall-clock；
- step time、tokens/s、峰值显存、optimizer state bytes；
- 不同 batch size、不同 weight decay 和 learning rate 网格；
- 至少多个固定随机种子，报告均值与离散度。

## 10. 当前结论

**建议：进入独立实现候选（优先级 P1），暂不宣称已采用。** 公式简单，能直接补充现有优化算法库；在完成数值测试和公平训练对照前，不给出性能优于 AdamW 的结论。
