# StepTronOSS RLVR / PPO 源码审查（部分）

- 上游：https://github.com/stepfun-ai/SteptronOss
- 固定审查点：`5169489282b14e83efd581225540ad9f2ca2c5c9`
- 状态：SOURCE_REVIEWED_PARTIAL；未运行训练或上游测试。

## 项目定位与完成度

StepTronOSS 是 SFT/RLVR/评测训练系统，不是单一 RL 算法。README 将其定位为模块化训练框架，但项目状态表中 **RLVR implementation 仍标为未完成**。仓库存在 RLVR 样例和 PPO/RL 组件，不代表整个 RLVR 生产训练栈已经验收。

## 已检查的训练链路

### Rollout 与奖励样例

`playground/rlvr/simple_trainable.py` 请求 vLLM completion endpoint，从输出中提取最后一个 `\\boxed{...}`，与 ground truth 做字符串精确匹配。截断奖励为 0，答对为 1，答错为 0；随后构造 prompt+response trajectory 与 generation mask。

示例数据源将题目固定为“strawberry 里有几个 r”，ground truth 固定为 3。这是训练链路示例，不是通用数学 verifier 或大规模 RLVR 数据管线。

### Advantage / Return

示例 `RLVRTrainerConfig.get_advantage_and_returns` 按 packed sequence 边界拆分样本，用 generation mask 取 response token 对应的 critic values，把样本级 reward 放到最后一个 response token，再调用 GAE：

[
delta_t=r_t+gamma V(s_{t+1})-V(s_t),quad
A_t=delta_t+gammalambda A_{t+1}
]

前序 token 的信用分配主要依赖 GAE 折扣传播与 critic value 估计。

### Actor / Critic

Actor 使用 PPO clipped surrogate：

[
r_t(	heta)=exp(logpi_	heta-logpi_{mathrm{old}})
]
[
L_{mathrm{clip}}=-mathbb{E}[min(r_tA_t,operatorname{clip}(r_t,1-epsilon,1+epsilon)A_t)]
]

还可加入 reference KL 与 old-policy/sample KL 项。Critic 使用 returns 的 MSE loss。该示例应归类为 PPO + outcome reward 的 RLVR 训练示范，不是新的独立 policy-gradient 数学算法。

## Rollout 调度系统

SimpleFlowController 用显式 inference weight version 管理 on-policy / one-step-off 生成版本，按 prompt block 生成后交给训练器。FullyAsyncFlowController 将生成与训练解耦，通过 `max_untrained_prompts` 做背压、`max_staleness` 限制旧权重 rollout、`prompt_per_iter` 控制训练批次，并用队列、线程和 Condition 协调。

这是影响吞吐、样本新鲜度和稳定性的系统调度逻辑，不是 RL reward 或 policy optimization 算法。仓库 AGENTS.md 明确将 fully-async 标为 first pass，建议先用 flow controller simulator 验证；fake generator 测试不能替代真实 vLLM、多机多 GPU、故障恢复和长尾延迟验证。

## 工程审查点

1. README 尚未将 RLVR implementation 标为完成；需确认从数据、rollout、reward、advantage、actor/critic update 到 checkpoint 的完整可复现闭环。
2. boxed exact-match 仅适用于格式严格、答案可规范化的任务；需处理等价表达、单位、分数/小数、超时和 verifier 误判。
3. 样例仅给终局 outcome reward，没有展示通用过程奖励或分阶段奖励机制。
4. 必须记录 rollout policy version、train policy version、样本生成耗时、staleness 分布和丢弃样本比例。
5. 要验证服务中断、队列残留、checkpoint 恢复、worker 退出、部分样本失败和训练进程异常。
6. 固定审查点的一个提交专门为 advantage normalization 增加 NaN/Inf 检查，并添加 CPU 单测；这表明非有限 advantage 是需要显式防护的实际风险。该补丁仍需在完整训练链路验证。
7. fully-async 的 A/B 不能只看短任务平均时间；要分开报告 warmup、steady-state、tail drain，并用足够长迭代。

## 许可证

固定审查点根 LICENSE 为 Apache-2.0。复制/修改源码时保留许可证、版权和 NOTICE（如有），修改文件需标注变更。第三方 kernel、模型权重、数据集与依赖另行核验。

## VANTHEX 建议

不建议直接移植整个训练框架。可借鉴 rollout/train 分离接口、weight-version/staleness 状态、verifier 插件、trajectory+mask 数据模型、GAE/PPO 可选实现，以及 flow simulator + fake generator 测试方法。若项目只需要算法库，应做轻量模块，不引入 Redis、多角色进程、Megatron 3D parallel、vLLM 等整套系统依赖。

## 未完成

未运行上游 tests、未执行真实训练、未验证多机/多 GPU 与 vLLM 端到端一致性、未 benchmark 三种调度策略、未验证异步 checkpoint 恢复，也未移入 VANTHEX。
