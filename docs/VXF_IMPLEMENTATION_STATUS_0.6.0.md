# VANTHEX-Algorithm 0.6.0 — VXF 实验状态

## 算法

VXF (VANTHEX Adaptive Fusion) v0.1 是自适应节点选择算法候选。它融合延迟、队列深度、错误率三类反馈；通过 SLA 压力动态调整目标权重；使用置信探索奖励探测观测不足节点；通过切换滞回降低路由抖动。

## 实现与测试

- 实现：`src/vanthex_algorithm/server/vxf.py`
- 测试：`tests/test_vxf.py`
- 数学规格：`docs/VXF_ADAPTIVE_FUSION_V0.1.md`
- 对照脚本：`benchmarks/bench_vxf.py`
- 公共 API：`vanthex_algorithm.server.VXFBalancer` 和根包 `vanthex_algorithm.VXFBalancer`

## 算法状态

- 代码原型：已写入独立研究分支。
- 专项测试：GitHub Actions run #134，Python 3.10/3.11/3.12 均成功；每个版本 69 passed。
- 合成 benchmark：run #134 的 smoke test 成功，参数为 repeats=1、requests=100、seed=7；结果见 `benchmarks/results/VXF_SMOKE_2026-12-18.md`。
- 真实负载测试：未进行。
- 文献查新：未完成。
- 性能优势：未证明；本次合成场景中 VXF 的延迟指标落后于静态融合基线，但路由切换次数显著更少，体现的是稳定性/延迟权衡。
- 生产采用：未批准。

## 关键限制

- SLA 压力由外部监控系统输入，VXF 本身不采集真实 SLO。
- 目前只使用请求完成后的反馈；不管理连接、超时、健康探测或服务发现。
- 错误率 EWMA 有滞后，异常快速熔断应交给调用层 Circuit Breaker。
- 所有节点都被排除时采用 fail-open，调用方必须有告警、备用路径和安全策略。
- 探索奖励与权重学习率需按真实业务分布校准；默认参数不是生产推荐值。
- 这是组合式算法候选，不将已有组成机制包装成未经证明的全球首创。

## 版本门槛

只有 CI、边界测试、对照基准、稳定性测试和许可证/依赖审查全部完成，才可从实验候选升级。没有合并、发布、部署或真实流量授权。
