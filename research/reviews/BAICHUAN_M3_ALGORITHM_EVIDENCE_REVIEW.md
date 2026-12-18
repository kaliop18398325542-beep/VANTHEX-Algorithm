# Baichuan-M3 SPAR / Fact-Aware RL 公开证据审查

- 上游：https://github.com/baichuan-inc/Baichuan-M3-235B
- 固定审查点：`ad50b76c555c24ad171bbe16f6a14b37254a76e0`
- 状态：PUBLIC_METHOD_DESCRIPTION_REVIEWED；本次未找到可运行的训练算法源码。

## 公开方法说明

### SPAR：Segmented Pipeline Reinforcement Learning

上游展开为 Step-Penalized Advantage with Relative baseline。README 将临床交互拆成四个阶段：病史采集、鉴别诊断、实验室检查/检验、最终诊断。每阶段具有独立奖励，并叠加过程级奖励，以缓解长交互的奖励稀疏和信用分配问题。

README 未给出足以独立复现的完整数学定义：step penalty、relative baseline、阶段边界判定、奖励归一化、跨阶段 advantage 传播与训练伪代码仍需从技术报告/博客继续核实。

### Fact-Aware RL

README 描述将事实验证放进 RL 循环：对生成的医疗 claim 在线检测，与权威医学证据核验；通过缓存降低重复核验成本；动态奖励聚合，在任务学习与事实约束之间做阶段性平衡。

当前描述不足以复现 claim 拆分、证据检索、来源优先级、矛盾消解、缓存失效策略和 reward aggregation 细节。

### 其他训练/推理方法

README 另描述 Domain-Specific RL → Offline Distillation → MOPD 三阶段训练，以及 Gated Eagle3 speculative decoding、W4 量化。这些属于训练配方、推理加速和量化，不能与 SPAR/Fact-Aware RL 混为同一种算法。

## 公开程度

本次固定版本检查到 README 方法描述、架构图、技术报告链接、模型调用示例和 Apache-2.0 LICENSE；检查范围内未找到 SPAR/Fact-Aware RL 的可运行训练实现、完整 reward/verifier 模块或可复现训练脚本。README 还将 SCAN-bench 表述为“将开放”，本次不视为数据集已公开。

因此：方法概念公开；训练算法完整源码未确认公开；医学数据/事实库许可未确认；模型权重许可需按模型卡单独核验。

## VANTHEX 可研究的通用思想

1. 分阶段过程奖励：用显式阶段状态机描述长任务，每阶段提供可验证的局部完成信号，再聚合为任务级目标。
2. Verifier-in-the-loop：反馈不只依赖模型自评，而是纳入可追溯外部证据。缓存必须绑定输入、证据版本和 verifier 版本，防止旧结果错配。

独立实现前必须定义 stage schema、阶段迁移、reward contract、evidence IDs/来源可信度/时间戳、缓存键与失效规则、误报漏报评估集，以及 reward hacking 压力测试。

## 不可直接外推

Baichuan-M3 是医疗增强模型。医疗事实可靠性结论不能直接外推到通用推理、代码、搜索或数字生命任务。README 中准确率、排名、量化显存比例和推理加速均为上游自报结果，VANTHEX 未独立复现。Apache-2.0 仓库许可证不自动覆盖医学文献、临床数据、模型权重或外部事实数据库。

## 结论

SPAR 与 Fact-Aware RL 记为高价值公开方法候选，不记为已获取算法源码、已复现或已实现。若后续论文/技术博客给出完整伪代码和公式，可独立实现可验证的通用版本；缺少关键细节时必须标注“方法描述可研究、复现信息不足”。
