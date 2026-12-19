# Sophia-G 优化器源码级审查

- 审查日期：2026-12-18
- 论文：Hong Liu et al., *Sophia: A Scalable Stochastic Second-order Optimizer for Language Model Pre-training*，arXiv:2305.14342
- 官方实现：https://github.com/Liuhong99/Sophia
- 固定点：`main` 当前解析到 `a7e157229b71d58cf995d32854f1be15c265b350`（2024-01-30）
- 关键文件：`sophia.py`、`train_sophiag.py`
- 状态：SOURCE_REVIEWED_PARTIAL；尚未移植、运行测试或 benchmark。

## 1. 算法定位与版本辨析

Sophia 是 Second-order Clipped Stochastic Optimization。论文讨论两种对角曲率估计路线；官方 PyTorch 仓库实现的是 **Sophia-G**，不是把任意 Hessian 对角线精确算出来的通用二阶牛顿法。Sophia-G 使用随机标签/随机输出采样得到梯度，再用梯度平方的 EMA 近似曲率信息。

它的目标是利用不同参数维度的曲率差异调整更新，同时用逐坐标 clipping 限制非凸区域或估计误差导致的过大更新。

## 2. 核心更新公式

梯度 EMA：

[
m_t=eta_1m_{t-1}+(1-eta_1)g_t
]

曲率代理 EMA（Sophia-G）：

[
h_t=eta_2h_{t-k}+(1-eta_2)hat g_todothat g_t
]

其中 (hat g_t) 是从模型预测分布采样伪标签后得到的随机梯度；只在每隔 (k) 步更新一次 hessian 状态。参数更新：

[
	heta_{t+1}=(1-etalambda)	heta_t
-etaoperatorname{sign}(m_t)
minleft(rac{|m_t|}{ho B h_t+epsilon},1ight)
]

(B) 是用于归一化的 batch/token 数量，(ho) 控制裁剪尺度。官方代码把论文中的学习率参数重新参数化，因此不能把不同论文/实现中的 (eta)、(ho) 数值不加转换地混用。

## 3. 官方源码执行路径

- `update_hessian()`：对当前有梯度的参数执行 `hessian = beta2*hessian + (1-beta2)*grad*grad`。
- 训练循环在每隔 `k` 步时，重新前向得到 logits，从模型 categorical 分布采样伪标签，计算采样交叉熵并反向传播，然后调用 `optimizer.update_hessian()`。
- `step(bs=...)`：更新梯度 EMA；对参数执行 decoupled weight decay；按 `abs(exp_avg)/(rho*bs*hessian + 1e-15)` 计算比例并 clamp 到 1；用 `sign(exp_avg)` 方向更新参数。
- hessian 状态和 exp_avg 状态都与参数同形状，因此 Sophia-G 的优化器状态并非 Lion 那样只有一个张量；内存占用应与 Adam 类双状态优化器做实测对照。

## 4. 关键审查点与风险

### 4.1 采样估计器不是精确 Hessian
`grad.square()` 是随机梯度平方代理，不能在文档中称为“精确 Hessian 对角线”。需要把 Sophia-G 与论文中的其他估计器区分。伪标签采样、token mask、loss reduction 和 batch scaling 都影响估计器。

### 4.2 hessian 更新频率是训练循环职责
官方优化器没有在每次 `step()` 内自动决定何时估计 hessian；调用方必须按约定调用 `update_hessian()`。漏调用会让 hessian 状态长期为零或陈旧，导致比例项大量被 clip 到 1；调用频率错误会改变算法。

### 4.3 batch/token 缩放必须一致
README 示例用 `total_bs * block_size` 作为 bs。分布式训练、梯度累积、padding、变长序列和 loss reduction 都可能改变真实有效 token 数。错误的 bs 会改变分母与裁剪比例。VANTHEX 必须定义 bs 是样本数还是有效 token 数，并在代码/API/文档中统一。

### 4.4 数值稳定性
- 分母加 `1e-15`，但不同 dtype 下这个常数的有效性不同；BF16/FP16 下可能下溢或被舍入。
- 需要检查 hessian 非负、有限，梯度平方不溢出。
- `rho)、`bs` 必须严格为有限正数；官方只检查 rho 非负，bs 的运行时契约需要调用方负责。
- hessian 初始化为零时，第一轮更新会强烈依赖 clipping；必须测试 warm-up 与第一次 hessian 更新时序。
- 不应把所有参数都默认相同 decay；bias、归一化参数等需参数组策略。

### 4.5 参数组和设备行为
源码有 `capturable`、`maximize` 和 complex tensor 分支，但状态初始化部分读取 `self.defaults['capturable']`，而 step 的实际行为又使用 group 参数；参数组覆盖 capturable 时需专门测试。当前实现是单 tensor 路径，没有提供完整的 fused/multi-tensor kernel 方案。
- 不支持 sparse gradients，源码会显式报错。
- 训练脚本和依赖较旧（README 指定 PyTorch 2.1.2、Transformers 4.33.0 等），移植时要隔离版本兼容层。
- 状态恢复、checkpoint、DDP、torch.compile、CUDA graph 和混合精度需逐项验证，不能由单机 eager 通过推断。

## 5. 许可证与第三方依赖

- 官方仓库根 LICENSE 为 MIT。
- README 明确代码基于 nanoGPT 与 levanter；不能仅凭 Sophia 根 LICENSE 就推断所有上游依赖、模型权重、OpenWebText 数据及训练资产都可按 MIT 任意再分发。
- 本轮读取 Sophia 的根 LICENSE 与核心源码；尚未逐文件审查模型代码、配置、数据目录、第三方依赖和训练数据来源。
- 推荐独立按论文公式实现，并保留论文引用；若复制官方代码则保留 MIT 版权声明和许可证，并对 nanoGPT/levanter 派生部分单独核查。

## 6. VANTHEX 独立实现规格

建议新增 `algorithms/optimizers/sophia_g.py`，明确分离两个阶段：
1. `update_curvature(sampled_gradients, interval)`：仅在配置的间隔更新 hessian EMA。
2. `step(gradients, effective_tokens, lr, rho, ...)`：更新一阶 EMA、应用 decoupled decay、执行 clipped preconditioned update。

接口必须暴露并记录：
- `hessian_update_interval`；
- `effective_tokens`；
- `beta1`、`beta2`、`rho`；
- 伪标签采样策略与随机种子；
- 参数组 decay 策略；
- hessian 更新是否成功/最近更新时间。

不要在通用 Python 算法库核心依赖 PyTorch；可以先实现纯 Python/NumPy 参考公式，PyTorch 作为可选适配层。

## 7. 测试清单

1. 一维二次函数上手算更新对照。
2. hessian EMA 的 beta2 与间隔 k 行为。
3. hessian 更新间隔漏调/多调时检测或明确暴露。
4. clip 比例边界：小于 1、等于 1、大于 1。
5. hessian 为零、极小值、非有限值和梯度平方溢出。
6. 有效 token 数与 bs 缩放差分。
7. weight decay 先后顺序。
8. sparse gradient 拒绝。
9. parameter group 的 capturable/maximize 行为。
10. checkpoint 保存恢复后逐步轨迹一致。
11. 与固定官方版本在 FP32 下逐步参数差分。
12. 混合精度下检查分母精度、状态 dtype 和有限值。

## 8. Benchmark 方案

与 AdamW、Lion 做同模型公平对照。除 loss/perplexity、tokens-to-target、wall-clock、tokens/s、峰值显存外，还要报告：
- hessian 额外 forward/backward 的成本；
- hessian 更新频率 k；
- clip 比例/win_rate 随训练变化；
- 不同有效 token 数与序列长度下的敏感性；
- 每个参数状态字节数；
- 多随机种子均值与离散度。

论文报告的 125M–1.5B GPT 实验加速是作者在其设置下的结果，不代表 VANTHEX 或其他模型必然获得相同倍数。

## 9. 当前结论

**建议：作为 P1 高价值研究项，独立实现前先写好 token 计数和曲率估计接口。** Sophia-G 的关键价值在于低频曲率代理和 clipping；关键风险在于估计器语义、调用时序、token scaling 和额外反向传播成本。没有完成这些控制前，不把它描述成“更快的二阶优化器已验证”。
