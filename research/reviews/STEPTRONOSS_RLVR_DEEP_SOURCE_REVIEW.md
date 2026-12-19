# StepTronOSS RLVR / PPO / 异步采样闭环深度审查

- 上游仓库：https://github.com/stepfun-ai/SteptronOss
- 固定审查点：stepfun-ai/SteptronOss@5169489282b14e83efd581225540ad9f2ca2c5c9
- 本报告覆盖 PPOTrainer、RLVR 样例、SimpleTrainable、EnvTrajectory/PPOSample、SimpleFlowController、FullyAsyncFlowController、flow simulator、相关测试和 AGENTS.md。
- 根许可证：Apache-2.0（固定版本 LICENSE）。
- 状态：SOURCE_REVIEWED_PARTIAL；本轮未安装依赖、未运行 pytest、未启动 vLLM/Redis/GPU 多进程训练，也未验证真实多机吞吐。

## 1. 先区分三层：奖励算法、策略优化、训练调度

### A. 奖励/验证层（示例，不是通用 verifier）

`playground/rlvr/simple_trainable.py`：
1. 调用 OpenAI-compatible vLLM `/v1/completions` 接口；
2. 读取生成 token IDs 与输出文本；
3. 正则提取最后一个 `\\boxed{...}`；
4. 与传入的 ground-truth 字符串做 strip 后精确比较；
5. 截断（finish_reason == "length"）奖励 0；否则答对 1，答错 0；
6. 构造 prompt+response token trajectory 和 response generation mask。

这是可工作的最小规则奖励样例，但不是通用数学推理验证器：
- 不做数学等价化（例如分数、表达式、单位、格式归一）；
- 不做多答案、区间、证明步骤或部分得分；
- 不验证推理过程是否有效；
- 正则不支持任意嵌套花括号的通用解析；
- 只用最后一个 boxed 区域，模型可能通过输出格式而非正确推理获得奖励；
- finish_reason 不是 length 时，即使输出缺少 boxed 答案也只是奖励 0，并非显式格式错误类别。

### B. 策略优化层（PPO + GAE，属于成熟算法组件）

`playground/rlvr/qwen3_1p5b_rlvr_math.py`：
- 对每条 response 的 token value 取出 generation mask 对应位置；
- 奖励张量先置零，只在 response 最后一个 token 放置 episode-level raw_reward；
- 用 `compute_gae` 计算 GAE(lambda) 与 returns；
- actor loss 是标准 PPO clipped surrogate：ratio = exp(new_logprob - old_logprob)，对 ratio 做 [1-clip, 1+clip] 截断；
- 可选 reference KL 与 sample/old-policy KL 项；
- critic 对 returns 做 MSE；
- advantage 在策略更新前裁剪，并在 trainer 中做批次归一化。

判断：PPO、GAE、critic MSE、KL penalty 都是已有方法。StepTronOSS 的价值是把它们集成到大模型 token 级训练和多进程执行路径，而不是提出了新的 PPO 数学公式。

### C. 采样/训练调度层（最值得借鉴的系统机制）

`steptronoss/core/generators/flow_controller.py`：
- SimpleFlowController 支持 on-policy 和 one-step-off；
- 使用 infer_weight_version / train_weight_version 标记训练权重版本；
- 训练侧部署新权重到 vLLM worker；
- 采样侧通过 pre_gen / pre_train 持久队列衔接 prompt、版本信号、生成结果和 train sentinel；
- generation worker 以回调方式提交完成的 trajectory；
- trainer 每轮拿到固定 prompt_per_iter 的结果，再进入 PPO update。

FullyAsyncFlowController 进一步引入：
- `prompt_per_iter`：训练侧每批消费的 prompt 数；
- `max_untrained_prompts`：尚未训练的 prompt/生成任务上限，形成 backpressure；
- `max_staleness`：允许正在运行的旧权重 rollout 落后到何种版本；
- `max_concurrent_genables`：生成并发上限；
- Condition + lock 协调 source、pre_gen、pre_train、running_genables；
- 训练侧在推进版本前检查运行中任务的 scheduled_version，防止超过 staleness；
- rollout 完成后进入 pre_train，训练消费后由 weight_dumped ack，释放持久队列中的已交付样本。

这是一个异步生产者-消费者系统与策略版本一致性控制问题，不是新的 RL 更新规则。它值得 VANTHEX 单独抽象成“版本化采样调度器”。

## 2. 真实代码与测试能证明什么

### 已有实现证据

- PPOTrainer.train_step 串起 rollout、奖励指标、样本过滤、packing、reference/actor logprob、critic GAE/value、advantage normalization、actor PPO update。
- flow simulator 对 on-policy、one-step-off、fully-async 的时间线、并发、backpressure、staleness 做离散模拟。
- 测试包含 simulator 时间线断言、fully-async backpressure、max_concurrent、staleness 阻塞、非法死锁配置拒绝、controller smoke test、runtime 与 simulator 的部分对照，以及 generation error allow-errors 路径。
- AGENTS.md 明确指出 FullyAsyncFlowController 是 first pass，应先用 simulator 推演并继续验证；生成器 README 也将其描述为 early/first-pass，而不是 battle-tested production。

### 证据边界

- 这些测试代码已审阅，但本轮没有执行 pytest，因此不报告测试通过。
- Flow simulator 是离散时钟模型；它不能证明真实网络、vLLM batch、GPU kernel、Redis、模型权重传输和长尾调度下的吞吐。
- scaffold smoke test 使用 FakeGenerationController/FakeTrainableItem；它验证队列和版本控制路径，不等于真实模型训练。
- FullyAsync 的示例文件保留了历史 synthetic-latency A/B 的 5–8% / 20–23% 结果说明，但 AGENTS.md 说明临时 sleep harness 已从共享 RLVR 文件移除。因此这些数字只能视为历史合成场景报告，不可当作真实模型训练性能承诺。
- README 的项目状态仍把 RLVR implementation 列为待输入/待完成状态。样例和部分组件存在，不代表整个 RLVR 产品路径已完成。

## 3. 工程风险与后续压力测试

### P0：失败任务的队列生命周期

FullyAsync 的 callback 在 `genable_allow_errors=False` 且生成结果为 Exception 时会抛出异常；异常分支会移除 running_genables 并重新抛出。需要在真实 GenerationController 回调线程/事件循环中验证：
- worker 异常是否可观测、是否会使整个生成 worker 停止；
- pre_gen ack、持久队列 pending 项与 checkpoint 恢复如何处理；
- 失败后 trainer 是否会一直等待 prompt_per_iter；
- 失败任务是否需要显式 failed/dead-letter 状态与超时策略。

当前只标记为故障路径审查项，不宣称已经复现死锁或 worker 崩溃。

### P0：checkpoint 与 in-flight generation 恢复

state_dict 保存 flow、版本号、running_genables_snapshot；load_state_dict 会重置 running_genables，并依靠 pre_gen pending items 重建未完成任务。必须做进程被杀、Redis 断开、生成请求超时、权重同步中断、训练消费后尚未 ack 等故障注入测试，确保无重复训练、无丢失 prompt、版本不会倒退。

### P1：奖励健壮性

建立可插拔 verifier API，而不是把 boxed regex 绑定在训练框架里。最少支持：
- 规范化与数学等价判定；
- 格式错误、截断、超时、工具失败等独立结果码；
- 部分奖励/过程奖励接口；
- verifier 版本、证据与输入输出 hash；
- 防止奖励泄漏、格式投机、重复采样与 reward hacking 的测试。

### P1：异步策略的公平比较

on-policy / one-step-off / fully-async 必须使用相同：
- 模型与初始权重；
- prompt 集合与数据顺序；
- 生成参数、token budget、prompt budget；
- GPU 数量与并发上限；
- optimizer、batch、PPO epoch；
- 多个随机种子。

指标至少包括 tokens/sec、有效样本/sec、GPU utilization、训练等待时间、生成等待时间、weight-sync 时间、rollout staleness 分布、reward/correctness、KL、clip fraction、峰值显存、失败率、恢复时间。短训练要剥离 warmup/drain，避免尾批影响均值。

### P1：版本一致性与采样偏差

每条 rollout 都应携带 actor weight version、sampling config hash、tokenizer/model revision、prompt/data ID、generation engine version。分析旧版本样本在 PPO ratio/KL 中的处理是否足够；不能只限制 staleness 就默认所有 off-policy 偏差已消除。

### P2：吞吐优化

权重同步、actor/critic offload、packed sequence、DP/PP/CP、异步生成应分别 profile。先定位瓶颈再选 kernel；不要把框架的 GPU 依赖或多角色编排整体复制进轻量算法库。

## 4. 对 VANTHEX 的提取建议

建议拆成三个可独立测试的包：

1. `verifiers/`：纯函数式奖励验证器接口；先实现 exact-match、normalized numeric、symbolic equivalence（依赖可选）、process reward adapter。
2. `rl/`：独立实现 PPO clipped objective、GAE(lambda)、advantage normalization、KL diagnostics；输入输出明确，不依赖 vLLM/Redis。
3. `orchestration/`：版本化 rollout scheduler，支持 on-policy、one-step-off、bounded fully-async；用 simulator 和 deterministic fake workers 测试队列、backpressure、staleness、checkpoint resume、failure recovery。

优先级：
- P0：先独立实现 verifier contract + PPO/GAE 数学单测；
- P1：实现版本化 scheduler 的状态机和 simulator；
- P2：真实 vLLM/多 GPU 集成；只有性能基准显示有收益时才引入更重的服务依赖。

许可证：上游根许可证 Apache-2.0。若直接复制文件，仍需保留版权/许可证与 NOTICE 要求，并逐项审查依赖和模型/数据权利。推荐独立重写算法接口与状态机，保留来源引用和设计出处，不把外部模型权重/数据集视为 Apache 代码许可覆盖。

## 5. 最终结论

StepTronOSS 当前最有价值的可迁移内容不是“一个新 PPO 算法”，而是：
- token 级 PPO/GAE 的训练闭环工程化；
- 可插拔生成任务与 EnvTrajectory 数据契约；
- actor 权重版本同步；
- on-policy / one-step-off / bounded fully-async rollout 策略；
- simulator-first 的异步调度开发方法。

尚不能确认的内容：
- 真实大模型训练中的 fully-async 性能收益；
- 复杂奖励验证的泛化质量；
- 多机故障恢复与长时间稳定性；
- RLVR 完整功能是否达到生产级。

本轮只新增审查报告；没有复制 StepTronOSS 源码、没有改动 VANTHEX 算法实现、没有运行上游测试或训练，也没有把候选标记为已采用。
