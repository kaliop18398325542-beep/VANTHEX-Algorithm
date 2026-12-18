# Google 开源算法专项收集

> 收集范围：Google、Google Research、Google DeepMind 公开发布且可访问的源代码、算法文档与论文实现。
>
> 本文是**来源审查与算法提取清单**，不表示已把这些外部仓库的全部源代码复制到 VANTHEX，也不表示已在本项目环境完成构建或验证。优先保留算法规格、论文引用、接口行为和测试用例；源码复用必须遵循对应仓库的许可证及第三方依赖声明。

## 1. 重点来源与已核验范围

本轮已通过 GitHub 读取下列仓库 README/算法文档，并读取其根目录 LICENSE。许可证结论仅针对本轮读取的仓库根 LICENSE；仍需检查子目录的第三方代码、NOTICE、数据集和模型权重条款。

| 来源 | 算法领域 | 本轮读取到的内容 | 根许可证 |
|---|---|---|---|
| [google/or-tools](https://github.com/google/or-tools) | 组合优化、图、网络流、调度 | README、graph README、algorithms README | Apache-2.0 |
| [google/graph-mining](https://github.com/google/graph-mining) | 大规模图聚类、社区发现、图分区 | README、研究论文链接 | Apache-2.0 |
| [google/vizier](https://github.com/google/vizier) | 黑盒优化、超参数优化、分布式试验 | README、示例 API | Apache-2.0 |
| [google/jaxopt](https://github.com/google/jaxopt) | 可微分优化、批量优化、隐式微分 | README；项目已停止维护 | Apache-2.0 |
| [google/learned_optimization](https://github.com/google/learned_optimization) | 学习型优化器、元学习、ES、PES、截断反向传播 | README | Apache-2.0 |
| [google/network-opt](https://github.com/google/network-opt) | 拓扑网络优化、搜索策略 | README、论文信息 | Apache-2.0 |
| [google/applied-data-structures-algorithms](https://github.com/google/applied-data-structures-algorithms) | 数据结构、排序、搜索、图算法课程材料 | README、许可说明 | Apache-2.0（代码）；课程内容 CC BY 4.0 |
| [google-deepmind/clrs](https://github.com/google-deepmind/clrs) | 经典算法与算法推理基准 | README、CLRS-30 描述 | Apache-2.0 |
| [google-deepmind/open_spiel](https://github.com/google-deepmind/open_spiel) | 博弈搜索、强化学习、多智能体、博弈论优化 | README、算法清单 | Apache-2.0 |
| [google/XNNPACK](https://github.com/google/XNNPACK) | SIMD 神经网络算子、量化、卷积与推理优化 | README、算子覆盖 | BSD（需遵守完整 LICENSE 条款） |
| [google/highway](https://github.com/google/highway) | 可移植 SIMD、向量化计算 | README | BSD-3-Clause / Apache-2.0 双许可 |
| [google/guava](https://github.com/google/guava) | 集合、图结构、哈希、字符串、并发工具 | README | Apache-2.0 |
| [google-research/google-research](https://github.com/google-research/google-research) | Google Research 多领域论文代码 | 根 README | Apache-2.0（源码）；数据集另按 CC BY 4.0 |

## 2. OR-Tools：优先提取的算法

Google OR-Tools 是本轮最值得优先深入的来源之一。官方 README 明确列出约束规划、CP-SAT、线性规划、PDLP、装箱、集合覆盖、背包、TSP、VRP，以及最短路径、最小费用流、最大流和线性指派等能力。

### 2.1 图搜索与路径
- Bounded Dijkstra：有界最短路径入口。
- Bidirectional Dijkstra：双向 Dijkstra，适用于部分大图查询。
- Parallel shortest paths：多源并行最短路径；文档说明仅在并行确有收益时使用，包含 Dijkstra / Bellman-Ford。
- DAG shortest path：有向无环图最短路径。
- Resource-constrained DAG shortest path：带资源约束的 DAG 路径。
- Hamiltonian path / cycle：基于动态规划的哈密顿路径与回路。
- Eulerian path / cycle：欧拉路径与回路。
- Connected components：连通分量。
- Strongly connected components：强连通分量。
- Bron-Kerbosch：最大团与团覆盖相关实现。

### 2.2 流、匹配与指派
- Goldberg-Tarjan Push-Relabel：最大流。
- Goldberg-Tarjan Push-Relabel：最小费用流相关实现。
- Goldberg-Kennedy Push-Relabel：线性和指派问题。
- Min-Cost Flow：带容量、费用、供需约束的最小费用流。
- Linear Sum Assignment：线性和指派。
- Max Flow：最大流。

### 2.3 组合优化
- CP-SAT：约束规划/布尔可满足性与整数规划结合的求解体系。
- Glop：线性规划求解器。
- PDLP：大规模线性规划的一阶方法求解器。
- Knapsack：背包问题算法。
- Bin Packing：装箱问题算法。
- Set Covering：集合覆盖。
- Traveling Salesperson Problem：旅行商问题。
- Vehicle Routing Problem：车辆路径问题。
- Scheduling：调度与资源分配问题。
- MathOpt / MPSolver：数学优化建模接口与多求解器接入。

**提取要求：** 对每项问题算法记录数学模型、约束、可行性、最优性/近似保证、终止条件、数值容差和求解状态；不要把“求解器 API”误写成单一算法。

## 3. Google Graph Mining：大规模图算法

Google Graph Mining 公开代码明确包含共享内存并行聚类算法和顺序算法。研究方向还包括图构建、节点分类、节点嵌入、图神经网络、可视化、多样化采样和相似性排序。

已从 README 确认的重点：
- Hierarchical Agglomerative Graph Clustering：层次凝聚图聚类，研究目标包括并行深度和超大规模图。
- Parallel Correlation Clustering：并行相关聚类/社区发现。
- Affinity Clustering：大规模层次聚类。
- Distributed Balanced Partitioning via Linear Embedding：基于线性嵌入的分布式平衡图划分。

Google Research 的 Graph Mining 团队公开介绍还提及：
- 大规模连通分量；
- K-means、DBSCAN、层次聚类、相关聚类；
- Densest Subgraph；
- Triangle Counting；
- PageRank；
- Harmonic Centrality；
- Locality Sensitive Hashing 与邻居搜索构图；
- 图采样和分布式图分析。

其中部分属于团队研究能力/论文方向，不能在未定位到具体公开代码和许可之前标记为可直接移植。

## 4. Open Source Vizier：黑盒与实验优化

从 README 确认这是基于 Google Vizier 的开源黑盒优化研究与服务框架。它支持参数空间、目标指标、并行评估和服务化试验管理。

优先提取研究主题：
- Black-box Optimization；
- Hyperparameter Optimization；
- Conditional Search Space；
- Multi-metric / Multi-objective Study；
- Early Stopping；
- Transfer Learning；
- Parallel / Distributed Trial Evaluation；
- Experiment Suggestion / Measurement 生命周期。

注意：Vizier 是优化平台和算法接口框架，具体 DEFAULT 算法、策略和服务实现必须继续读取对应源码后逐一登记，不应将 README 示例直接等同于某个特定优化算法。

## 5. Learned Optimization 与 JAXopt

### learned_optimization
README 明确列出：
- Hand-designed Optimizers；
- Learned Optimizers；
- Meta-training / Meta-testing；
- Evolution Strategies（ES）；
- Persistent Evolution Strategies（PES）；
- Truncated Backpropagation Through Time；
- Gradient Estimators；
- Meta-learning of dynamical systems。

价值：这是从“人工设计更新规则”扩展到“学习优化规则”的研究方向，适合作为 VANTHEX 优化算法研究的独立专题。

### JAXopt
README 确认：
- GPU / TPU / CPU 硬件加速；
- 批量化优化；
- 可微分优化问题解；
- 隐式微分与迭代展开反向传播；
- 部分能力已迁移到 Optax。
- **维护状态：项目 README 明确表示不再维护或开发。**

处理原则：只提取仍有理论价值且可验证的算法思想，不将停止维护项目作为新依赖的默认选择。

## 6. OpenSpiel：博弈搜索与多智能体算法

从公开算法文档读取到的算法包括：
- Minimax；
- Alpha-Beta Pruning；
- Monte Carlo Tree Search（MCTS）；
- UCT；
- Information Set MCTS（IS-MCTS）；
- Max^n；
- Perfect Information Monte Carlo（PIMC）；
- Lemke-Howson；
- Sequence-form Linear Programming；
- Sequence-form LP for Sequential Equilibrium；
- Least Core（线性规划方法）；
- Least Core（鞍点/Lagrangian 方法）；
- Shapley Value（含 Monte Carlo 近似）；
- Stackelberg Equilibrium Solver；
- MIP-Nash；
- ADIDAS。

OpenSpiel 文档会区分充分测试、轻度测试等状态。VANTHEX 收录时必须保留这种验证等级，不能只看算法名称就认定其成熟度相同。

## 7. CLRS Algorithmic Reasoning Benchmark

CLRS 是 Google DeepMind 发布的经典算法推理基准，目标不仅是给出算法实现，还提供算法执行过程中的中间状态轨迹（hints），用于研究模型对算法步骤的学习和泛化。

已确认的算法族包括：
- 排序：Insertion Sort、Bubble Sort、Heap Sort、QuickSort；
- 搜索/选择：Minimum、Binary Search、Quickselect；
- 分治：Maximum Subarray；
- 贪心：Activity Selection、Task Scheduling；
- 动态规划：Matrix Chain Multiplication、Longest Common Subsequence、Optimal Binary Search Tree；
- 图算法：DFS、BFS、Topological Sort、Articulation Points、Bridges、Kosaraju SCC、Kruskal MST、Prim MST；
- 其他 CLRS 经典算法继续按基准代码和版本逐项核验。

特别价值：可借鉴其输入分布约束、算法轨迹、训练/验证/测试划分和 OOD 泛化评测，构建 VANTHEX 自己的算法测试基准。算法实现与“学习算法步骤的模型”必须分开记录。

## 8. XNNPACK 与 Highway：性能工程算法

### XNNPACK
README 列出的算子覆盖：
- Convolution / Depthwise Convolution / Deconvolution；
- Average Pooling / Max Pooling；
- Bilinear Resize；
- Fully Connected；
- Add / Subtract / Multiply / Divide；
- Min / Max / Clamp；
- Sigmoid / Softmax / Tanh；
- ELU / Leaky ReLU / PReLU / HardSwish；
- Quantization / Dequantization；
- Transpose / Channel Shuffle 等。

这部分是神经网络推理算子和低层性能实现，不是通用数学算法大全。对 VANTHEX 的价值在于 SIMD、量化、内存布局、缓存、算子融合与跨平台性能设计。

### Highway
README 说明其为可移植 SIMD/vector intrinsics 库，支持多架构，并服务于图像处理、压缩、视频分析、线性代数、密码学、排序和随机生成等领域。

重点研究：
- SIMD 算子设计；
- 多 ISA 分派；
- Runtime dispatch；
- 向量化 Gather / Masked Load；
- 跨架构一致性与性能基准。

## 9. Google 资料中值得新增到 VANTHEX 候选池的项目

| 算法/技术 | 来源 | 建议级别 | 与现有目录关系 |
|---|---|---|---|
| Bounded Dijkstra | OR-Tools | P1 | Dijkstra 的工程化变体 |
| Bidirectional Dijkstra | OR-Tools | P0 | 当前图搜索目录缺项 |
| Parallel Multi-source Shortest Paths | OR-Tools | P1 | 并行图算法新增 |
| DAG Shortest Path | OR-Tools | P0 | 当前最短路目录缺项 |
| Resource-constrained DAG Path | OR-Tools | P2 | 约束路径优化 |
| Hamiltonian Path DP | OR-Tools | P1 | 组合优化/动态规划 |
| Eulerian Path | OR-Tools | P0 | 图遍历新增 |
| Bron-Kerbosch | OR-Tools | P1 | 当前候选有，作为实现对照 |
| Push-Relabel | OR-Tools | P0 | 最大流实现候选 |
| Goldberg-Kennedy Assignment | OR-Tools | P1 | 指派优化 |
| PDLP | OR-Tools | P1 | 大规模一阶线性规划 |
| CP-SAT | OR-Tools | P0 | 约束求解系统 |
| Vehicle Routing | OR-Tools | P0 | 路由优化 |
| Set Covering | OR-Tools | P0 | 组合优化 |
| Hierarchical Agglomerative Graph Clustering | Graph Mining | P1 | 大规模并行聚类 |
| Parallel Correlation Clustering | Graph Mining | P1 | 并行社区发现 |
| Affinity Clustering | Graph Mining | P1 | 层次聚类 |
| Distributed Balanced Graph Partitioning | Graph Mining | P2 | 分布式图划分 |
| Densest Subgraph | Google Research | P1 | 图优化 |
| Triangle Counting | Google Research | P1 | 图统计/流式算法 |
| Harmonic Centrality | Google Research | P1 | 图中心性 |
| Black-box Optimization | Vizier | P0 | 优化算法框架 |
| Learned Optimizers | learned_optimization | P2 | 学习型优化 |
| ES / PES | learned_optimization | P1 | 随机/进化梯度估计 |
| Implicit Differentiation | JAXopt | P1 | 可微分优化 |
| Minimax / Alpha-Beta | OpenSpiel | P0 | 博弈树搜索 |
| MCTS / UCT | OpenSpiel | P0 | 蒙特卡洛树搜索 |
| IS-MCTS | OpenSpiel | P1 | 不完全信息博弈 |
| Lemke-Howson | OpenSpiel | P2 | 纳什均衡求解 |
| Sequence-form LP | OpenSpiel | P1 | 扩展式博弈优化 |
| Shapley Value Approximation | OpenSpiel | P1 | 博弈论归因 |
| CLRS Algorithm Trajectories | CLRS | P1 | 算法过程测试/推理基准 |
| SIMD Kernel Optimization | XNNPACK / Highway | P1 | 性能优化基础设施 |

## 10. 当前去重与缺口

与 VANTHEX 现有实现重合：
- Dijkstra、Bellman-Ford、DFS、BFS、拓扑排序、并查集；
- 梯度下降、模拟退火、Pareto；
- 部分矩阵与排序/评分算法。

明确应新增或优先审查：
1. 双向 Dijkstra、DAG 最短路径、资源约束路径。
2. 欧拉路径、哈密顿路径动态规划。
3. Push-Relabel、线性指派、最小费用流的成熟实现对照。
4. CP-SAT、PDLP、VRP、Set Cover、Knapsack。
5. 并行相关聚类、层次图聚类、图划分、Densest Subgraph、Triangle Counting。
6. Minimax、Alpha-Beta、MCTS、UCT、IS-MCTS。
7. Lemke-Howson、Shapley 近似、Sequence-form LP。
8. Learned Optimizers、ES、PES、隐式微分。
9. SIMD、量化、卷积算子和多架构运行时分派。

## 11. 后续抓取与验证步骤

- [ ] 获取各来源的默认分支、commit SHA、release/tag 和活跃状态。
- [ ] 读取完整 LICENSE、NOTICE、第三方目录许可证及数据/模型权重条款。
- [ ] 逐个定位算法源码文件、公开论文和原始算法引用。
- [ ] 对同名算法比较算法变体、参数、数值精度和复杂度保证。
- [ ] 以 VANTHEX 现有接口编写独立实现或适配层。
- [ ] 使用参考实现做差分测试；记录随机种子、测试规模和误差容限。
- [ ] 在同一机器、同一输入、同一编译选项下做重复 benchmark。
- [ ] 只把完成审查的实现纳入正式包；其余保留为候选研究资料。

## 12. 本轮状态

- Google 来源初筛与主要 README/算法文档读取：已完成一轮。
- 根 LICENSE 核验：上表列出的仓库已读取根 LICENSE。
- Google 全组织全部仓库扫描：未完成。
- 所有算法源码逐文件审查：未完成。
- 将 Google 源码复制进 VANTHEX：本轮未进行。
- 将新算法实现进 VANTHEX：本轮未进行。
- 本轮新增内容属于研究索引与算法候选提取，不应描述为“Google 算法源码已经全部移植”。
