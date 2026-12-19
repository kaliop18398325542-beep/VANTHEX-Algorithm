# VANTHEX-Algorithm 0.5.0 实现状态

## 本批实现范围

本版本增加可靠接入和服务器侧的基础算法原语：

- 指数退避与 jitter、重试预算。
- Token Bucket、GCRA。
- Circuit Breaker 状态机。
- 进程内幂等结果复用和并发请求合并。
- Round Robin、Smooth Weighted Round Robin、Power of Two Choices。
- EWMA 延迟选择、一致性哈希。
- 线程安全 LRU 缓存。

## 公共 API

可从 `vanthex_algorithm` 根包导入；也可从 `vanthex_algorithm.integration` 与 `vanthex_algorithm.server` 分域导入。

## 正确性契约

1. Retry：最多执行 max_attempts 次；只有显式允许的异常才重试；调用者必须确保操作可安全重放。
2. RetryBudget：令牌按单调时钟补充；不能使用超出 capacity 的单次消费。
3. TokenBucket：初始桶满，按 refill_per_second 连续补充，允许突发不超过 capacity。
4. GCRA：interval 表示名义请求间隔；burst=N 允许 N 个请求在同一时刻通过。
5. CircuitBreaker：调用方对每个准入请求恰好记录一次 success 或 failure；半开状态限制探测并发。
6. IdempotencyStore：相同 key + fingerprint 返回首次结果；相同 key 不同 fingerprint 抛冲突；同进程并发请求合并。
7. RoundRobin：按输入节点顺序循环。
8. SmoothWeightedRoundRobin：以平滑加权方式分配选择次数。
9. PowerOfTwoChoices：随机抽取两个不同节点，返回负载较低者。
10. EWMASelector：按观测延迟的 EWMA 选择当前估计延迟最低的节点；未观测节点按无穷大处理。
11. ConsistentHashRing：SHA-256 虚拟节点哈希环；节点加入/移除时只改变环上相邻区间的归属。
12. LRUCache：get 更新最近使用顺序；容量溢出淘汰最久未使用项。

## 未实现 / 不可误用的部分

- 没有网络协议栈、API Gateway、连接池、服务发现或真实请求转发。
- 没有持久化或跨实例幂等；不能将进程内 IdempotencyStore 用作支付/账务等生产唯一性保障。
- 没有分布式限流、分布式缓存或缓存一致性协议。
- 没有健康检查、熔断指标窗口、滑动错误率或自适应并发控制。
- 没有 Maglev、Rendezvous Hash、Least-Request、Adaptive Load Balancing。
- 没有 Raft/Paxos、Gossip/SWIM、CRDT 或多副本复制。
- 没有 benchmark 性能结论。

## 验收状态

- 代码已写入实现分支。
- 专项单元测试已写入仓库。
- CI workflow 已配置实现分支触发。
- 当前 Actions 状态未确认；不能标记测试通过。
- Draft PR #1 未合并。
