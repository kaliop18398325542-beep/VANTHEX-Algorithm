# 接入算法与服务器算法收集（2026-12-18）

> 本文建立两个新研究域：Integration Algorithms（接入/集成算法）与 Server/Distributed Systems Algorithms（服务器与分布式系统算法）。收集对象包括可独立实现的算法、协议机制、可靠性模式和成熟开源参考实现；它们不是同一种计数单位。当前为候选目录，不代表源码审查、复现、测试或生产采用。

## 0. 定义与边界

### 接入算法（Integration）
研究系统如何安全、可靠、可观测地连接外部 API、模型服务、数据库、消息系统、插件、设备与第三方平台。包括协议协商、适配器、身份认证、流控、重试、幂等、去重、事件投递、工作流、版本兼容和故障隔离。

### 服务器算法（Server）
研究服务端如何接受请求、调度资源、分配流量、缓存数据、处理并发、跨节点复制状态、检测故障、维持一致性与高可用。包括网络 I/O、负载均衡、缓存、队列、调度、分片、复制、共识、限流、过载保护和可观测性。

### 计数规则
- 算法、协议、设计模式、框架、服务器产品、内核实现分开登记。
- Round Robin 与 Weighted Round Robin 是不同策略；同一策略在多个产品中出现不重复计数。
- Redis、Envoy、NATS、PostgreSQL 等是参考实现，不把产品本身算成算法。
- 每个算法需记录输入/输出、状态、复杂度、失败语义、可测试性、适用负载和安全边界。
- 不把“重试”当作无条件可靠性：必须考虑幂等、重放安全、预算、抖动、截止时间和下游负载。

## 1. 接入算法与机制

### 1.1 API / 协议接入与适配

| 算法/机制 | 目标 | 研究要点 | 参考项目 |
|---|---|---|---|
| Adapter / Anti-Corruption Layer | 统一不同 API/数据模型 | 领域模型映射、错误语义映射、版本隔离 | Apache Camel: https://github.com/apache/camel |
| Protocol Negotiation | 协议协商 | ALPN、HTTP/1.1/2/3、gRPC、WebSocket Upgrade、能力降级 | Envoy: https://github.com/envoyproxy/envoy |
| Content Negotiation | 内容类型协商 | Accept、Content-Type、编码、schema version | HTTP semantics / Envoy |
| Schema Evolution | 消息/接口演进 | 向前/向后/完全兼容、字段默认值、未知字段 | Buf: https://github.com/bufbuild/buf ; Protobuf: https://github.com/protocolbuffers/protobuf |
| API Composition | 聚合多个服务结果 | 并行 fan-out、超时预算、部分失败、响应拼装 | GraphQL: https://github.com/graphql/graphql-spec ; Apollo Router: https://github.com/apollographql/router |
| Backend-for-Frontend (BFF) | 为不同客户端提供接口层 | 手机/网页/桌面接口隔离、聚合与版本管理 | Gateway patterns; Envoy/Traefik |
| Capability Discovery | 发现服务能力 | manifest、版本、feature negotiation、兼容矩阵 | gRPC reflection: https://github.com/grpc/grpc |
| Connector/Plugin Registry | 动态连接器注册 | 声明式 manifest、权限范围、生命周期、隔离与撤销 | Apache Camel、Backstage: https://github.com/backstage/backstage |

### 1.2 可靠调用与故障恢复

| 算法/机制 | 核心思想 | 必须验证的边界 |
|---|---|---|
| Exponential Backoff + Jitter | 失败后指数退避并加入随机抖动 | full/equal/decorrelated jitter；最大延迟；deadline；重试预算 |
| Retry Budget | 限制重试流量 | 防止故障期间重试放大；按服务/租户隔离 |
| Circuit Breaker | Closed/Open/Half-open 状态机 | 连续失败/滑动窗口、探测并发、恢复抖动 |
| Bulkhead Isolation | 分舱限制并发与资源 | 每上游/租户/任务池配额，避免线程/连接耗尽 |
| Timeout Budget Propagation | 全链路截止时间传播 | 连接/请求/队列超时分层，不能每一跳重新获得完整超时 |
| Hedged Requests | 对慢请求发出受控副本 | tail latency、重复副作用、取消、成本上限 |
| Fallback / Graceful Degradation | 退化服务或使用缓存结果 | 过期数据标记、功能降级边界、不可伪装成功 |
| Adaptive Concurrency Limit | 根据延迟/排队动态调节并发 | 梯度/窗口控制、稳定性、冷启动和反馈延迟 |
| Load Shedding / Admission Control | 过载时提前拒绝低优先级请求 | 优先级、公平性、拒绝码、恢复滞回 |
| Idempotency Key | 相同操作重复提交只产生一次业务效果 | key 作用域、保存期限、并发竞争、请求体哈希 |
| Request Coalescing / Singleflight | 合并相同并发请求 | cache stampede、取消传播、租户隔离 |
| Deduplication Window | 消息/事件去重 | 至少一次投递下的幂等消费者、去重状态 TTL |
| Dead Letter Queue | 保存无法处理的消息 | poison message、重放权限、审计与保留策略 |

参考实现：
- Envoy: https://github.com/envoyproxy/envoy
- Resilience4j: https://github.com/resilience4j/resilience4j
- failsafe: https://github.com/failsafe-lib/failsafe
- Polly: https://github.com/App-vNext/Polly
- Go singleflight: https://pkg.go.dev/golang.org/x/sync/singleflight

### 1.3 事件接入、消息与工作流

| 算法/模式 | 目标 | 研究要点 | 参考项目 |
|---|---|---|---|
| Transactional Outbox | 数据库提交与事件发布一致 | 同事务写 outbox、relay、重复发布与幂等消费 | Debezium: https://github.com/debezium/debezium |
| Inbox / Idempotent Consumer | 消费端防重复 | 消息 ID 唯一约束、业务事务边界 |
| Saga Orchestration | 跨服务长事务 | 正向步骤、补偿动作、超时与人工介入 | Temporal: https://github.com/temporalio/temporal |
| Saga Choreography | 事件驱动的分布式流程 | 事件契约、循环依赖、全局可观测性 |
| Event Sourcing | 以事件作为状态变化记录 | append-only log、快照、重放、schema 演进 | EventStoreDB: https://github.com/EventStore/EventStore |
| CQRS | 命令与查询模型分离 | 一致性延迟、投影重建、读模型版本 |
| Stream Processing | 连续事件处理 | watermark、窗口、乱序、迟到数据、状态后端 | Apache Flink: https://github.com/apache/flink ; Kafka Streams: https://github.com/apache/kafka |
| Partitioning / Consumer Groups | 并行消费 | 分区键、顺序保证、再均衡、热点分区 |
| Backpressure | 下游慢时控制上游 | demand signaling、缓冲上限、丢弃/阻塞/采样策略 | Reactive Streams: https://github.com/reactive-streams/reactive-streams-jvm |
| Workflow DAG Scheduling | 依赖任务编排 | 拓扑调度、重试、租约、取消、持久化状态 | Temporal、Argo Workflows: https://github.com/argoproj/argo-workflows |

### 1.4 身份、授权与安全接入

- OAuth 2.0 Authorization Code + PKCE、Client Credentials、Device Authorization。
- OpenID Connect、JWT 验签与密钥轮换、Opaque Token Introspection。
- mTLS、SPIFFE/SPIRE 工作负载身份、证书轮换。
- RBAC、ABAC、ReBAC；最小权限、租户隔离、委托授权与撤销。
- HMAC 请求签名、Webhook 签名校验、时间戳/nonce 防重放。
- API key 哈希存储、密钥轮换、scope、配额和审计。
- SSRF 防护、DNS rebinding 防护、出口 allowlist、协议/端口约束、响应大小限制。
- 参考：Keycloak https://github.com/keycloak/keycloak；OpenFGA https://github.com/openfga/openfga；OPA https://github.com/open-policy-agent/opa；SPIRE https://github.com/spiffe/spire。

## 2. 服务器与分布式系统算法

### 2.1 负载均衡与流量调度

| 算法 | 策略 | 适用/风险 |
|---|---|---|
| Round Robin | 轮询分发 | 节点能力接近、请求成本接近 |
| Weighted Round Robin | 按权重分配 | 节点异构；权重更新要平滑 |
| Least Connections | 选择活动连接较少节点 | 长连接场景；连接数不一定等于实际负载 |
| Least Requests | 选择活动请求较少节点 | 请求时长差异明显时较合适 |
| Power of Two Choices | 随机采两个节点取较轻者 | 低开销、避免全局排序 |
| Consistent Hashing | key 映射到节点环 | 缓存亲和；节点变化时迁移有限；需虚拟节点 |
| Rendezvous / HRW Hashing | 为 key 计算节点排名 | 节点增删时映射稳定，适合分片选择 |
| Maglev Hashing | 查表式一致性哈希 | 高吞吐、低查找成本；需评估表构建与节点变化 |
| EWMA Latency | 根据延迟指数滑动平均选路 | 适应慢节点；需防止测量噪声与流量偏置 |
| Adaptive Load Balancing | 综合队列、延迟、错误率与资源 | 反馈控制要防振荡与过度迁移 |
| Locality-Aware Routing | 优先同区域/低成本区域 | 跨区容灾与成本、数据驻留约束 |

参考：
- Envoy: https://github.com/envoyproxy/envoy
- HAProxy: https://github.com/haproxy/haproxy
- NGINX: https://github.com/nginx/nginx
- Traefik: https://github.com/traefik/traefik
- Caddy: https://github.com/caddyserver/caddy
- Katran (L4 load balancer): https://github.com/facebookincubator/katran

### 2.2 网络 I/O 与连接管理

- epoll / kqueue / IOCP / io_uring：事件通知与异步 I/O 模型。
- Reactor、Proactor、线程池、协程调度。
- TCP 拥塞控制：Reno、CUBIC、BBR；拥塞窗口、RTT、丢包与带宽估计。
- TCP pacing、队列管理：CoDel、FQ-CoDel、PIE；bufferbloat 与公平队列。
- QUIC：连接迁移、流多路复用、拥塞控制、丢包恢复。
- HTTP/2 multiplexing、HTTP/3/QUIC、gRPC streaming、WebSocket backpressure。
- Zero-copy、sendfile、splice、io_uring fixed buffers；要同时测 CPU、内存带宽、尾延迟和复杂度。
- 参考：Linux kernel https://github.com/torvalds/linux；Cloudflare quiche https://github.com/cloudflare/quiche；ngtcp2 https://github.com/ngtcp2/ngtcp2。

### 2.3 缓存、存储与数据分片

| 算法/策略 | 目标 | 研究重点 |
|---|---|---|
| LRU | 最近最少使用淘汰 | O(1) 结构、扫描污染 |
| LFU / TinyLFU | 频率驱动淘汰 | 计数衰减、准入策略 |
| ARC | 自适应 LRU/LFU | 工作负载变化与 ghost lists |
| CLOCK / CLOCK-Pro | 低开销近似 LRU | 页面/对象缓存、扫描抗性 |
| W-TinyLFU | 准入 + 分段 LRU | 小缓存命中率与频率估计 |
| Write-through / Write-back | 缓存写策略 | 一致性、崩溃恢复、脏数据 |
| Cache Stampede Prevention | 防止热点过期击穿 | singleflight、随机 TTL、后台刷新 |
| Rendezvous / Consistent Hash Sharding | 数据分片 | 重平衡、热点 key、节点变化 |
| LSM-tree | 写优化存储 | memtable、SSTable、compaction、读放大 |
| B-tree / B+tree | 索引与范围查询 | 页分裂、并发控制、写放大 |
| Bloom / Cuckoo Filter | 快速判断不存在 | 假阳性、删除支持、内存成本 |
| HyperLogLog | 近似基数统计 | 误差、寄存器合并 |
| Count-Min Sketch | 近似频率统计 | 过估计、宽深参数 |
| Heavy Hitters | 热点检测 | Space-Saving、Misra-Gries |

参考：Redis https://github.com/redis/redis；RocksDB https://github.com/facebook/rocksdb；Dragonfly https://github.com/dragonflydb/dragonfly；TiKV https://github.com/tikv/tikv。

### 2.4 并发、排队与任务调度

- FIFO、Priority Queue、Weighted Fair Queuing、Deficit Round Robin、Start-time Fair Queuing。
- Work Stealing、Chase-Lev deque、线程池与协程调度。
- MLFQ、CFS/EEVDF、优先级继承、优先级反转处理。
- Token Bucket、Leaky Bucket、Fixed Window、Sliding Log、Sliding Window Counter、GCRA。
- Admission Control、队列长度上限、动态并发、背压、过载丢弃。
- NUMA-aware scheduling、CPU affinity、I/O scheduler（BFQ、mq-deadline、none）。
- 参考：Linux kernel、Tokio https://github.com/tokio-rs/tokio、NATS https://github.com/nats-io/nats-server、Flink。

### 2.5 分布式一致性、复制与故障检测

| 算法/协议 | 解决的问题 | 重点 |
|---|---|---|
| Raft | 复制状态机共识 | leader election、log replication、commit index、snapshot |
| Multi-Paxos | 共识 | safety/liveness、leader、日志恢复 |
| Viewstamped Replication | 状态机复制 | view change、日志提交 |
| PBFT | 拜占庭容错共识 | n≥3f+1、消息复杂度与成员管理 |
| SWIM | 成员发现与故障检测 | gossip、探测、误报与传播 |
| Phi Accrual Failure Detector | 自适应故障怀疑 | 心跳间隔分布、阈值与网络抖动 |
| Gossip Protocol | 状态传播 | 收敛、反熵、带宽与分区恢复 |
| Vector Clock / Version Vector | 因果关系 | 并发更新检测、版本膨胀 |
| CRDT | 无协调合并状态 | 收敛条件、操作/状态型 CRDT、语义限制 |
| Quorum Replication | 多副本读写 | R/W quorum、读修复、冲突处理 |
| Anti-Entropy / Merkle Tree | 副本差异修复 | 分层哈希、增量同步 |
| Consistent Snapshot | 分布式一致快照 | barrier、通道状态、恢复点 |

参考：
- etcd / Raft: https://github.com/etcd-io/etcd
- HashiCorp Raft: https://github.com/hashicorp/raft
- Dragonboat: https://github.com/lni/dragonboat
- Apache Cassandra: https://github.com/apache/cassandra
- CockroachDB: https://github.com/cockroachdb/cockroach
- TiKV: https://github.com/tikv/tikv
- memberlist (SWIM-style): https://github.com/hashicorp/memberlist

### 2.6 服务器安全、可观测与容量控制

- TLS 1.3 握手、证书验证、会话恢复、密钥轮换。
- WAF 规则匹配、IP reputation、连接速率限制、SYN cookies、DDoS 限流。
- eBPF/XDP 流量观测、过滤和快速转发；程序验证器与权限边界。
- RED/USE 指标、分布式 tracing、tail-based sampling、日志采样与 cardinality 控制。
- SLO/error budget、burn-rate alerting、容量预测、排队论与 Little's Law。
- Autoscaling：阈值、HPA、队列长度驱动、预测伸缩；防止抖动和冷启动。
- 参考：Cilium https://github.com/cilium/cilium；Pixie https://github.com/pixie-io/pixie；OpenTelemetry https://github.com/open-telemetry/opentelemetry-collector；Prometheus https://github.com/prometheus/prometheus。

## 3. 首轮建议深入审查的 15 项

| 优先级 | 算法/机制 | 归属 | 原因 |
|---|---|---|---|
| P1 | Token Bucket + GCRA | 接入/服务器 | 适合 API 配额、突发流量与公平限流 |
| P1 | Exponential Backoff + Full Jitter + Retry Budget | 接入 | 避免重试风暴，易做确定性测试 |
| P1 | Circuit Breaker + Bulkhead | 接入 | 隔离故障依赖，保护服务线程/连接池 |
| P1 | Idempotency + Inbox/Outbox | 接入/事件 | 解决重复请求、消息至少一次投递 |
| P1 | Deadline Propagation | 接入 | 避免级联超时和资源浪费 |
| P1 | Adaptive Concurrency / Load Shedding | 服务器 | 保护高负载下的尾延迟与可用性 |
| P1 | Power of Two Choices + EWMA | 服务器 | 低开销动态负载均衡 |
| P1 | Consistent Hash / Maglev | 服务器 | 节点变化时保持路由稳定 |
| P1 | LRU / TinyLFU / W-TinyLFU | 服务器 | 构建多层缓存准入与淘汰 |
| P1 | Backpressure + Fair Queueing | 服务器 | 控制慢消费者和多租户公平性 |
| P1 | Raft | 分布式 | 服务配置、注册表或任务状态的强一致基础 |
| P1 | SWIM + Phi Accrual | 分布式 | 节点成员管理与故障怀疑 |
| P2 | Saga + Workflow DAG | 接入 | 跨服务长事务和补偿 |
| P2 | CRDT / Vector Clocks | 分布式 | 离线、多主和冲突合并场景 |
| P2 | io_uring / eBPF / XDP | 服务器 | 深入内核 I/O 与网络性能优化，门槛较高 |

## 4. VANTHEX 未来独立实现建议

建议将本领域分成可测试的纯算法层和运行时集成层：

- `integration/retry.py`：退避、抖动、重试预算、deadline。
- `integration/circuit_breaker.py`：断路器状态机。
- `integration/idempotency.py`：幂等键与请求去重接口。
- `integration/rate_limit.py`：Token Bucket、GCRA、Sliding Window。
- `integration/outbox.py`：事务发件箱状态机（数据库适配器独立）。
- `server/load_balancing.py`：Round Robin、Weighted RR、Power of Two、Consistent Hash。
- `server/cache_policy.py`：LRU、LFU、TinyLFU。
- `server/queueing.py`：公平队列、背压、过载保护。
- `distributed/membership.py`：SWIM/心跳故障怀疑模拟器。
- `distributed/raft/ `：单独子项目；先做状态机模拟和故障注入，不要直接用于生产。

重要边界：
1. 算法核心尽量纯函数/可注入时钟与随机源，便于确定性测试。
2. 网络、数据库、Redis、消息队列适配器与算法逻辑分离。
3. 重试只用于明确可重放请求；非幂等操作必须有幂等键或禁止重试。
4. 不把单机模拟器的通过等同于分布式生产可靠性。
5. Raft/PBFT/CRDT 等必须做故障注入、分区、乱序、重复消息和恢复测试。
6. 所有租户配额、凭证、密钥和审计数据按安全边界隔离；算法不能绕过授权。

## 5. 本轮状态

- 完成接入算法和服务器/分布式算法的分类、候选来源入口、首轮优先级。
- 本轮没有克隆所有参考项目，没有固定每个上游版本，没有逐文件审查许可证，没有独立复现或 benchmark。
- 表中候选算法不计入仓库已实现算法数量；参考项目不计作算法数量。
- 生产采用前必须完成威胁建模、失败语义、资源上限、并发测试、故障注入、压测和许可审查。

## 6. 公开来源参考

- Envoy: https://github.com/envoyproxy/envoy
- HAProxy: https://github.com/haproxy/haproxy
- NGINX: https://github.com/nginx/nginx
- Traefik: https://github.com/traefik/traefik
- Caddy: https://github.com/caddyserver/caddy
- Apache Camel: https://github.com/apache/camel
- Temporal: https://github.com/temporalio/temporal
- Debezium: https://github.com/debezium/debezium
- Apache Kafka: https://github.com/apache/kafka
- Apache Flink: https://github.com/apache/flink
- Resilience4j: https://github.com/resilience4j/resilience4j
- etcd: https://github.com/etcd-io/etcd
- Redis: https://github.com/redis/redis
- RocksDB: https://github.com/facebook/rocksdb
- Cilium: https://github.com/cilium/cilium
- OpenTelemetry Collector: https://github.com/open-telemetry/opentelemetry-collector
