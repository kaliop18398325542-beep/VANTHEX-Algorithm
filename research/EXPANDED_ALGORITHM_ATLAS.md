# VANTHEX 全领域算法图谱（扩展收集批次）

> 目标：尽可能系统地收集主流、实用、小众和专业算法，作为后续独立实现、验证、比较和筛选的候选池。
>
> **重要边界：** 本文件是算法目录，不代表所有条目已经实现或验证。算法名称、论文、参考实现和源码许可证必须逐项核验。不得将第三方仓库整库复制进本项目；优先依据公开数学定义和论文独立实现。若复用源码，必须保留版权与许可证要求。

## 选择分级

- **P0 主流基础**：通用性强，适合作为标准库基础。
- **P1 高实用价值**：特定问题上明显有用，应纳入候选实现。
- **P2 小众/专业**：适用于特定数据规模、结构或领域，先研究再决定。
- **R 参考/谨慎**：研究价值高，但实现复杂、假设严格或不适合自行生产化。

状态约定：本目录收录 ≠ 已实现；已实现 ≠ 已通过全面验证；测试通过 ≠ 性能优于成熟库。

---

## 1. 排序、选择与次序统计

| 算法 | 分级 | 典型用途/备注 |
|---|---|---|
| Insertion Sort | P0 | 小数组、近乎有序数组 |
| Selection Sort | P1 | 教学、交换次数受限场景 |
| Bubble Sort | P2 | 教学基线，不作为性能候选 |
| Shell Sort | P1 | 原地排序，性能依赖间隔序列 |
| Merge Sort | P0 | 稳定排序、外部排序基础 |
| QuickSort | P0 | 通用平均高效排序，注意最坏情况 |
| HeapSort | P0 | 原地、最坏 O(n log n) |
| IntroSort | P0 | 快排/堆排/插排混合，工程常用 |
| TimSort | P0 | 稳定、利用自然有序段 |
| Counting Sort | P0 | 有界整数键 |
| Radix Sort | P0 | 整数/定长键排序 |
| Bucket Sort | P1 | 分布适合时有效 |
| Pigeonhole Sort | P2 | 小范围离散键 |
| Flashsort | P2 | 特定分布数值排序 |
| Tree Sort | P2 | 与平衡树结构相关 |
| Patience Sorting | P2 | 最长递增子序列相关 |
| External Merge Sort | P0 | 数据不能全部放入内存 |
| Tournament Sort | P2 | 多路归并/选择 |
| Quickselect | P0 | 第 k 小/大元素 |
| Median of Medians | P1 | 最坏线性选择保证 |
| BFPRT | P1 | Median of Medians 的经典选择算法 |
| Introselect | P1 | 快速选择的工程混合策略 |
| Top-k Heap | P0 | 流式或部分排序 |
| Partial Sort | P0 | 只需要前 k 项 |
| Stable Partition | P1 | 保持相对次序的划分 |

## 2. 搜索、字符串与文本处理

| 算法 | 分级 | 典型用途/备注 |
|---|---|---|
| Linear Search | P0 | 无序小集合 |
| Binary Search | P0 | 有序数组/单调谓词 |
| Exponential Search | P1 | 未知边界的有序范围 |
| Interpolation Search | P2 | 分布均匀的有序数值 |
| Jump Search | P2 | 分块有序查找 |
| Fibonacci Search | P2 | 有序数组查找变体 |
| Ternary Search | P1 | 单峰函数/区间优化 |
| KMP | P0 | 线性时间单模式匹配 |
| Z Algorithm | P1 | 前缀匹配、字符串分析 |
| Boyer-Moore | P0 | 长文本模式匹配 |
| Horspool | P1 | Boyer-Moore 简化变体 |
| Sunday / Quick Search | P1 | 实用字符串搜索 |
| Rabin-Karp | P0 | 滚动哈希、多模式候选匹配 |
| Aho-Corasick | P0 | 多模式字符串匹配 |
| Trie / Radix Trie | P0 | 前缀检索、词典 |
| Double-Array Trie | P1 | 紧凑词典结构 |
| Suffix Array | P1 | 子串查询与文本索引 |
| Suffix Automaton | P1 | 子串集合与重复子串 |
| Suffix Tree | P2 | 线性理论结构，工程复杂 |
| FM-index | P2 | 压缩全文索引 |
| Burrows-Wheeler Transform | P1 | 压缩与索引 |
| Levenshtein Distance | P0 | 编辑距离 |
| Damerau-Levenshtein | P1 | 相邻换位编辑距离 |
| Jaro / Jaro-Winkler | P1 | 姓名/短字符串相似度 |
| Myers Diff | P0 | 文本差异与版本比较 |
| Hunt-Szymanski LCS | P2 | 稀疏匹配的最长公共子序列 |
| Bitap / Shift-Or | P2 | 位并行近似匹配 |
| Wu-Manber | P2 | 多模式匹配 |
| Unicode Normalization | P0 | 文本等价规范化，不等同于分词 |
| Grapheme Segmentation | P1 | 用户可见字符边界 |
| Chinese Word Segmentation | P0 | 中文检索前处理；模型/词典依赖需记录 |
| Viterbi Decoding | P1 | HMM/序列标注解码 |

## 3. 图论、网络与组合结构

| 算法 | 分级 | 典型用途/备注 |
|---|---|---|
| BFS / DFS | P0 | 遍历与连通性基础 |
| Bidirectional BFS | P1 | 单源单目标无权最短路 |
| Iterative Deepening DFS | P1 | 深度受限搜索 |
| Dijkstra | P0 | 非负边权最短路径 |
| 0-1 BFS | P0 | 边权仅为 0/1 |
| Dial's Algorithm | P1 | 小范围非负整数权 |
| A* | P0 | 启发式最短路径；依赖启发函数条件 |
| IDA* | P1 | 内存受限启发搜索 |
| Bellman-Ford | P0 | 负边权与负环检测 |
| SPFA | P2 | 特定输入可能快，最坏情况差 |
| Floyd-Warshall | P0 | 全点对最短路，小图 |
| Johnson | P1 | 稀疏图全点对最短路 |
| Yen's K Shortest Paths | P1 | K 条无环候选路径 |
| Eppstein K Shortest Paths | P2 | K 短路径 |
| Contraction Hierarchies | P2 | 大型道路网络路由 |
| ALT (A*, Landmarks, Triangle inequality) | P2 | 路网启发式加速 |
| Kruskal | P0 | 最小生成树 |
| Prim | P0 | 最小生成树 |
| Boruvka | P1 | 并行/分阶段生成树 |
| Tarjan SCC | P0 | 强连通分量 |
| Kosaraju SCC | P0 | 强连通分量 |
| Gabow SCC | P2 | 强连通分量变体 |
| Bridges / Articulation Points | P0 | 桥与割点 |
| Biconnected Components | P1 | 双连通分量 |
| Union-Find / DSU | P0 | 动态连通性合并 |
| Offline Dynamic Connectivity | P2 | 离线动态连通性 |
| Topological Sort (Kahn/DFS) | P0 | DAG 依赖排序 |
| Transitive Closure | P1 | 可达关系 |
| Hopcroft-Karp | P1 | 二分图最大匹配 |
| Hungarian / Kuhn-Munkres | P0 | 指派问题 |
| Edmonds-Karp | P1 | 最大流基线 |
| Dinic | P0 | 最大流 |
| Push-Relabel | P1 | 最大流，专业高效实现 |
| Min-Cost Max-Flow | P1 | 最小费用最大流 |
| Stoer-Wagner | P2 | 全局最小割 |
| Karger / Karger-Stein | P2 | 随机最小割 |
| Bron-Kerbosch | P1 | 极大团枚举 |
| Maximum Clique | P2 | NP-hard，分支剪枝 |
| Chinese Postman | P2 | 邮差问题 |
| Hierholzer | P1 | 欧拉路径/回路 |
| Fleury | P2 | 欧拉路径教学算法 |
| Traveling Salesperson (Held-Karp) | P1 | TSP 精确动态规划 |
| Christofides | P2 | 度量 TSP 近似 |
| Steiner Tree Approximation | P2 | 网络连接近似 |
| Graph Coloring (DSATUR) | P2 | 图着色启发式 |
| Weisfeiler-Leman | P2 | 图同构启发式/图特征 |
| PageRank | P0 | 链接/图节点重要性 |
| HITS | P1 | Hub/Authority |
| Betweenness Centrality | P0 | 中介中心性 |
| Closeness Centrality | P1 | 接近中心性 |
| Louvain | P0 | 社区发现 |
| Leiden | P0 | 社区发现改进 |
| Label Propagation | P1 | 社区发现 |
| Girvan-Newman | P2 | 层次社区发现 |
| Spectral Clustering | P1 | 图谱聚类 |
| MinHash / LSH | P0 | 近似集合相似检索 |

## 4. 数据结构及其配套算法

- Array / Dynamic Array、Linked List、Deque、Ring Buffer。
- Binary Heap、D-ary Heap、Pairing Heap、Fibonacci Heap、Binomial Heap、Leftist Heap、Skew Heap。
- Binary Search Tree、AVL、Red-Black Tree、Treap、Splay Tree、B-tree、B+ tree。
- Hash Table、Cuckoo Hashing、Robin Hood Hashing、Hopscotch Hashing、Consistent Hashing、Rendezvous Hashing。
- Trie、Radix Tree、Patricia Trie、Ternary Search Tree。
- Fenwick Tree / BIT、Segment Tree、Lazy Propagation、Persistent Segment Tree、Wavelet Tree。
- Sparse Table、Disjoint Sparse Table、Interval Tree、Range Tree、R-tree、R*-tree。
- Bloom Filter、Counting Bloom Filter、Cuckoo Filter、Xor Filter、Binary Fuse Filter。
- LRU、LFU、ARC、CLOCK、TinyLFU 缓存淘汰策略。
- Skip List、Indexed Skip List、Rope、Piece Table、Gap Buffer。
- HyperLogLog、Count-Min Sketch、Count Sketch、KLL Sketch、t-digest。
- Merkle Tree、Sparse Merkle Tree、Merkle DAG。

## 5. 数值分析、线性代数与科学计算

- 向量内积、范数、矩阵乘法、分块矩阵乘法、Strassen、Winograd。
- Gaussian Elimination、LU、Cholesky、QR、Householder、Givens Rotation。
- SVD、Eigenvalue Decomposition、Schur、Lanczos、Arnoldi、Power Iteration。
- Jacobi、Gauss-Seidel、SOR、Conjugate Gradient、Preconditioned CG、GMRES、BiCGSTAB、MINRES。
- Iterative Refinement、Condition Number Estimation、Residual Estimation。
- Bisection、Regula Falsi、Newton-Raphson、Secant、Brent、Muller。
- Fixed-Point Iteration、Halley、Householder Root Finding。
- Newton-Cotes、Trapezoidal、Simpson、Romberg、Gaussian Quadrature、Adaptive Quadrature、Clenshaw-Curtis。
- Monte Carlo Integration、Quasi-Monte Carlo Integration。
- Euler、Heun、Midpoint、RK4、Dormand-Prince、Adams-Bashforth、Adams-Moulton、BDF、Symplectic Integrators。
- Lagrange、Newton Interpolation、Hermite、Cubic Spline、B-spline、Chebyshev Approximation。
- Finite Difference、Finite Element、Finite Volume、Spectral Methods。
- FFT、DCT、DST、STFT、Wavelet Transform、Convolution、Overlap-Add、Overlap-Save。
- Automatic Differentiation、Forward Mode、Reverse Mode、Dual Numbers。
- Interval Arithmetic、Compensated Summation、Kahan、Neumaier。
- Special Functions：Gamma、Bessel、Airy、Erf、Elliptic Integrals。

## 6. 连续优化、离散优化与运筹学

- Gradient Descent、SGD、Momentum、Nesterov、AdaGrad、RMSProp、Adam、AdamW、LAMB。
- Newton、Damped Newton、BFGS、L-BFGS、DFP、SR1、Trust Region、Line Search、Wolfe Conditions。
- Coordinate Descent、Proximal Gradient、FISTA、ISTA、ADMM。
- Nelder-Mead、Powell、COBYLA、Pattern Search、DIRECT。
- Interior Point、Simplex、Revised Simplex、Dual Simplex、Branch-and-Bound、Branch-and-Cut、Cutting Planes。
- Lagrangian Relaxation、Augmented Lagrangian、Sequential Quadratic Programming。
- Dynamic Programming、Knapsack、Subset Sum、Set Cover、Exact Cover、Dancing Links。
- SAT、CDCL、DPLL、SMT、Constraint Programming、CP-SAT。
- Vehicle Routing、Job Shop Scheduling、Flow Shop Scheduling、Bin Packing、Facility Location。
- Simulated Annealing、Tabu Search、Variable Neighborhood Search、Iterated Local Search、GRASP、Reactive Search。
- Bayesian Optimization、Gaussian Process Optimization、Tree-structured Parzen Estimator。
- CMA-ES、Differential Evolution、Particle Swarm、Ant Colony、Artificial Bee Colony。
- Genetic Algorithm、Genetic Programming、Memetic Algorithm、NSGA-II、NSGA-III、SPEA2、MOEA/D。
- Hypervolume、IGD、Spread、Epsilon Indicator（多目标评价指标）。

## 7. 概率、统计、随机与时间序列

- PRNG：PCG、Xoshiro、SplitMix、Mersenne Twister（用途与统计性质区分）。
- CSPRNG：系统安全随机源接口；不得自行设计生产密码随机数生成器。
- Sobol、Halton、Latin Hypercube Sampling。
- Inverse Transform、Rejection Sampling、Importance Sampling、Alias Method、Reservoir Sampling。
- Metropolis-Hastings、Gibbs Sampling、Hamiltonian Monte Carlo、NUTS、Sequential Monte Carlo。
- Bootstrap、Jackknife、Permutation Test、Randomization Test。
- MLE、MAP、EM、Variational Inference、Bayesian Updating。
- Kalman Filter、Extended Kalman、Unscented Kalman、Particle Filter。
- Hidden Markov Model、Viterbi、Forward-Backward。
- AR、MA、ARMA、ARIMA、SARIMA、State Space Models。
- Change Point Detection、CUSUM、EWMA、Online Mean/Variance。
- t-test、ANOVA、Mann-Whitney、Wilcoxon、K-S、Anderson-Darling、Chi-square。
- Multiple Testing：Bonferroni、Holm、Benjamini-Hochberg。
- Robust Statistics：Median、MAD、Huber Loss、Theil-Sen、RANSAC。
- Survival Analysis：Kaplan-Meier、Cox Model。
- Copula、Extreme Value Theory、Bootstrap Confidence Intervals。

## 8. 机器学习与模式识别基础

- Linear / Ridge / Lasso / Elastic Net Regression、Logistic Regression、Perceptron。
- KNN、KD-tree、Ball Tree、Approximate Nearest Neighbors、HNSW、IVF、Product Quantization。
- Naive Bayes、LDA、QDA、SVM、Kernel Methods。
- Decision Tree、Random Forest、Extra Trees、AdaBoost、Gradient Boosting、HistGradientBoosting。
- K-means、K-medoids、DBSCAN、HDBSCAN、OPTICS、Mean Shift、Spectral Clustering、Hierarchical Clustering。
- Gaussian Mixture、EM Clustering、Affinity Propagation。
- PCA、Incremental PCA、Kernel PCA、ICA、NMF、LDA Topic Model。
- t-SNE、UMAP、Isomap、LLE、MDS。
- Isolation Forest、One-Class SVM、Local Outlier Factor、Elliptic Envelope。
- Calibration：Platt Scaling、Isotonic Regression、Temperature Scaling。
- Feature Selection：Mutual Information、ReliefF、RFE、Permutation Importance。
- Online Learning、Passive-Aggressive、FTRL、Concept Drift Detection。
- Metric Learning、Contrastive Loss、Triplet Mining（作为算法研究条目，不代表本库引入模型依赖）。

## 9. 信息论、编码、压缩与相似性

- Shannon Entropy、Cross Entropy、KL Divergence、Jensen-Shannon、Mutual Information。
- Huffman、Canonical Huffman、Arithmetic Coding、Range Coding、ANS、rANS、tANS、FSE。
- LZ77、LZ78、LZW、LZSS、LZMA、DEFLATE、Brotli、Zstandard、LZ4。
- Run-Length Encoding、Delta Encoding、Frame of Reference、Bit Packing、Varint。
- Golomb、Rice、Elias Gamma/Delta、Universal Codes。
- Burrows-Wheeler、Move-to-Front、PPM。
- Hamming、Levenshtein、Jaccard、Dice、Cosine、Pearson、Spearman。
- SimHash、MinHash、TLSH、Locality-Sensitive Hashing。
- Inverted Index、TF-IDF、BM25、BM25F、Query Likelihood、Learning-to-Rank、Reciprocal Rank Fusion。
- Reservoir Sampling、Count-Min Sketch、HyperLogLog（同时属于流式统计）。

## 10. 计算几何、空间索引与图形算法

- Orientation Predicate、Robust Predicates、Segment Intersection。
- Graham Scan、Monotone Chain、QuickHull、Chan's Algorithm。
- Closest Pair of Points、Rotating Calipers、Line Sweep。
- Voronoi Diagram、Delaunay Triangulation、Constrained Delaunay。
- Point-in-Polygon、Winding Number、Ray Casting。
- KD-tree、R-tree、R*-tree、Quadtree、Octree、Bounding Volume Hierarchy。
- AABB、OBB、GJK、EPA、SAT Collision Detection。
- Ray-Triangle Intersection、Bresenham、Midpoint Circle、Scanline Fill。
- Marching Squares、Marching Cubes、Dual Contouring。
- Fast Marching、Distance Transform、Skeletonization。

## 11. 图像、信号与音频算法

- Convolution、Correlation、Gaussian Blur、Median Filter、Bilateral Filter。
- Sobel、Scharr、Canny、Laplacian、Harris Corner、FAST、ORB、SIFT。
- Optical Flow：Lucas-Kanade、Farneback。
- RANSAC、Hough Transform、Image Registration。
- Otsu Thresholding、Adaptive Thresholding、Watershed、Connected Components。
- Morphology：Erosion、Dilation、Opening、Closing、Skeletonization。
- FFT、STFT、Mel Filter Bank、MFCC、Spectrogram。
- FIR、IIR、Butterworth、Chebyshev、Elliptic Filters。
- Resampling、Polyphase Filtering、Window Functions。
- VAD、DTW、Pitch Detection、LPC、Autocorrelation。
- Audio Fingerprinting、Peak Picking、Spectral Flux。

## 12. 分布式、并行与流式算法

- Parallel Prefix Sum、Reduction、Map/Scan、Work Stealing。
- Parallel Sorting、Parallel BFS、Parallel Shortest Path。
- MapReduce、Bulk Synchronous Parallel、Graph Processing Models。
- Reservoir Sampling、Count-Min Sketch、HyperLogLog、Space-Saving Heavy Hitters。
- Sliding Window Aggregation、Exponential Histograms。
- Consistent Hashing、Rendezvous Hashing、Gossip、Leader Election。
- Paxos、Raft、PBFT（协议研究条目；必须明确故障模型和安全性假设）。
- Vector Clocks、Lamport Clocks、CRDT、Merkle Tree Anti-Entropy。
- Bloom Filter Based Membership、Quorum Reads/Writes。
- Distributed Top-k、Approximate Counting、Sampling。

## 13. 密码学与安全算法（隔离审查区）

- AES、ChaCha20、SHA-2、SHA-3、HMAC、HKDF。
- RSA、ECDSA、EdDSA、ECDH、X25519。
- Argon2、scrypt、PBKDF2（密码哈希/密钥派生）。
- Merkle Tree、Authenticated Data Structures、Commitment Schemes。
- Constant-Time Comparison、Side-Channel Resistant Implementation。
- 生产用途必须依赖成熟、审计过的密码库；不把自研密码算法作为安全替代品，不自行设计密钥交换协议。

## 14. 小众但值得保留的算法专题

| 算法/专题 | 价值 |
|---|---|
| Dancing Links (DLX) | 精确覆盖、数独、组合搜索 |
| Algorithm X | 精确覆盖问题 |
| Knuth-Morris-Pratt Failure Automaton | 模式匹配状态转移 |
| Boyer-Moore Voting | 多数元素候选筛选 |
| Misra-Gries | 流式频繁项近似统计 |
| Space-Saving | Top-K 高频元素 |
| KLL Sketch | 流式分位数近似 |
| t-digest | 分位数估计，尤其尾部分位数 |
| Count-Min Sketch | 高频计数近似 |
| HyperLogLog++ | 基数估计 |
| Min-Cost Flow | 资源分配、匹配、调度 |
| Hungarian Algorithm | 最优指派 |
| Blossom Algorithm | 一般图最大匹配 |
| Matroid Greedy | 一类可证明贪心最优问题 |
| Edmonds' Blossom | 非二分图匹配 |
| Chu-Liu/Edmonds | 有向最小生成树/最小树形图 |
| Edmonds-Karp / Dinic | 网络流 |
| Push-Relabel | 高性能最大流 |
| Gomory-Hu Tree | 全点对最小割结构 |
| Stoer-Wagner | 无向全局最小割 |
| Karger-Stein | 随机最小割 |
| Min-Cost Circulation | 网络流优化 |
| Suurballe | 两条不相交最短路径 |
| Dominator Tree | 控制流图、程序分析 |
| Lengauer-Tarjan | 支配树 |
| SSA Construction | 编译器中间表示分析 |
| Register Allocation Graph Coloring | 编译器寄存器分配 |
| Aho-Corasick Failure Links | 多模式检索 |
| FM-index | 压缩文本索引 |
| Wavelet Tree | 序列范围统计 |
| Persistent Data Structures | 历史版本查询 |
| Heavy-Light Decomposition | 树路径查询 |
| Centroid Decomposition | 树分治 |
| Link-Cut Tree | 动态树 |
| Euler Tour Tree | 动态森林 |
| Li Chao Tree | 线性函数最值查询 |
| Convex Hull Trick | DP 优化 |
| Divide and Conquer DP Optimization | 特定动态规划优化 |
| Knuth Optimization | 特定区间 DP 优化 |
| SMAWK | 全单调矩阵行最小值 |
| Monge Optimization | 特殊结构优化 |
| Fast Walsh-Hadamard Transform | XOR/子集变换 |
| Subset Convolution | 子集卷积 |
| Meet-in-the-Middle | 指数搜索降维 |
| Bitset DP | 位并行动态规划 |
| A* with Landmarks | 大图路径搜索 |
| Contraction Hierarchies | 路网加速 |
| RANSAC | 含外点数据拟合 |
| PROSAC | 按匹配质量排序的鲁棒估计 |
| MLESAC | 最大似然鲁棒估计 |
| IRLS | 鲁棒回归/加权最小二乘 |
| Theil-Sen | 抗异常值斜率估计 |
| P² Quantile Estimator | 在线分位数估计 |
| Welford Algorithm | 在线均值和方差 |
| Reservoir Sampling | 未知长度数据流均匀抽样 |
| Alias Method | O(1) 离散分布抽样 |
| Vose Alias | Alias 表构建 |
| Ziggurat | 高效随机分布采样 |
| Rejection Sampling | 通用分布采样 |
| Adaptive Rejection Sampling | 对数凹分布采样 |
| NUTS | 自动调节 HMC 轨迹长度 |
| Rao-Blackwellization | 降低估计方差 |
| Sequential Probability Ratio Test | 序贯假设检验 |
| CUSUM | 在线变化检测 |
| Page-Hinkley | 概念漂移检测 |
| PELT | 变点检测 |
| Matrix Profile | 时间序列子序列匹配 |
| SAX | 时间序列符号化 |
| DTW | 时间序列弹性对齐 |
| FastDTW | 近似 DTW（精度需验证） |
| UCT / UCB | 多臂赌博机与树搜索 |
| Thompson Sampling | 贝叶斯探索 |
| EXP3 | 对抗性多臂赌博机 |
| Successive Halving | 资源分配与超参数筛选 |
| Hyperband | 多保真超参数优化 |
| FTRL-Proximal | 在线稀疏学习 |
| AdaBoost | 自适应提升 |
| Isolation Forest | 异常检测 |
| HDBSCAN | 密度聚类 |
| OPTICS | 密度可达结构 |
| Leiden | 图社区发现 |
| Label Propagation | 社区发现 |
| Personalized PageRank | 个性化图排序 |
| SimRank | 结构相似度 |
| Graph Edit Distance | 图结构相似性 |
| Weisfeiler-Leman Test | 图同构相关特征 |
| Tree Edit Distance | 树结构编辑距离 |
| Hungarian + IoU Matching | 目标匹配 |
| Chamfer Distance | 点集/几何比较 |
| Earth Mover's Distance | 分布/点集运输距离 |
| Sinkhorn Algorithm | 熵正则最优传输 |
| Procrustes Analysis | 形状/矩阵对齐 |
| Fast Marching Method | Eikonal 方程近似求解 |
| Marching Cubes | 等值面提取 |
| Dual Contouring | 网格等值面重建 |
| GJK / EPA | 凸体碰撞检测 |
| Sweep-and-Prune | 碰撞候选筛选 |
| BVH Construction | 空间层次加速 |
| SAH BVH | 表面积启发式 BVH 构建 |
| K-DOP | 离散方向多面体包围体 |
| Barnes-Hut | N-body 近似计算 |
| Fast Multipole Method | 多体问题加速 |
| Quadtree / Octree | 空间分区 |
| Morton / Z-order | 空间编码 |
| Hilbert Curve | 保局部性空间映射 |
| Locality Sensitive Hashing | 近似近邻 |
| HNSW | 图结构近似近邻 |
| IVF-PQ | 向量检索量化索引 |
| Product Quantization | 向量压缩检索 |
| Annoy / Random Projection Trees | 近似近邻索引 |
| SimHash | 文档近重复检测 |
| MinHash LSH | 集合相似搜索 |
| Consistent Weighted Sampling | 加权 Jaccard 近似 |
| Cuckoo Filter | 可删除成员测试结构 |
| XOR Filter | 紧凑成员测试结构 |
| Binary Fuse Filter | 高空间效率成员测试结构 |
| Merkle Patricia Trie | 状态承诺与键值证明 |
| Verkle Tree | 向量承诺树结构研究 |
| Reed-Solomon | 纠错编码 |
| BCH | 纠错编码 |
| LDPC | 现代纠错编码 |
| Polar Codes | 信道编码 |
| Viterbi Decoder | 卷积码/序列解码 |
| Arithmetic Coding | 熵编码 |
| ANS / rANS | 熵编码 |
| LZ4 / Zstandard | 工程压缩算法族 |
| Brotli | 通用压缩 |
| LZMA | 高压缩比算法 |
| Delta Encoding | 相邻差分压缩 |
| Frame of Reference | 整数列压缩 |
| Elias-Fano | 单调整数序列压缩 |
| Roaring Bitmap | 压缩位图集合 |
| WAH / EWAH | 位图压缩 |
| SIMD-BP128 | 位打包解码 |
| Galloping Search | 有序列表交集 |
| Skip Merge | 倒排列表求交 |
| WAND / Block-Max WAND | 高效 top-k 检索 |
| Reciprocal Rank Fusion | 多检索结果融合 |
| LambdaMART | Learning-to-Rank |
| Coordinate Ascent Ranking | 排序模型优化 |

## 15. 第一轮真正落地的优先级

### 第一组：先实现，收益明确
1. Merge Sort、QuickSort、HeapSort、IntroSort、Quickselect。
2. KMP、Z Algorithm、Boyer-Moore、Rabin-Karp、Aho-Corasick、Trie。
3. Binary Heap、Fenwick Tree、Segment Tree、Sparse Table、LRU、Bloom Filter。
4. Kruskal、Prim、Tarjan SCC、桥与割点、Dinic、Hopcroft-Karp。
5. LU、QR、Cholesky、CG、FFT、Newton、Brent。

### 第二组：小众但工程价值高
1. Welford、Reservoir Sampling、Alias Method、KLL、t-digest、HyperLogLog。
2. HNSW、IVF-PQ、MinHash、SimHash、WAND/Block-Max WAND。
3. Li Chao Tree、Heavy-Light Decomposition、Centroid Decomposition、Link-Cut Tree。
4. Contraction Hierarchies、ALT、Suurballe、Gomory-Hu Tree。
5. PELT、Matrix Profile、DTW、CUSUM、Page-Hinkley。

### 第三组：专业研究，单独立项审查
1. CMA-ES、NSGA-III、MOEA/D、Bayesian Optimization、Hyperband。
2. Fast Multipole、Barnes-Hut、有限元/有限体积方法。
3. Sinkhorn、最优传输、图编辑距离、Weisfeiler-Leman。
4. NUTS、HMC、Sequential Monte Carlo、Variational Inference。
5. Reed-Solomon、LDPC、Polar Codes、ANS、FM-index。

## 16. 参考实现与资料来源（先做研究入口，不等于许可审查完成）

| 来源项目/资料 | 覆盖方向 | 备注 |
|---|---|---|
| https://github.com/krahets/hello-algo | 基础数据结构与算法 | 教学清晰，逐文件核对许可 |
| https://github.com/TheAlgorithms/Python | 多领域算法样例 | 适合发现候选，不直接照搬 |
| https://github.com/cp-algorithms/cp-algorithms | 竞赛算法、图、数论、数据结构 | 理论与边界参考 |
| https://github.com/networkx/networkx | 图论、网络分析 | 图算法规格与差分参考 |
| https://github.com/Qiskit/rustworkx | 高性能图算法 | Rust 后端与性能比较 |
| https://github.com/scipy/scipy | 数值、优化、积分、信号 | 数值算法参考 |
| https://github.com/numpy/numpy | 数组、矩阵、随机数 | 数值基础设施 |
| https://github.com/scikit-learn/scikit-learn | 经典机器学习 | 评估协议与算法参考 |
| https://github.com/google/or-tools | 图、流、路由、调度、约束优化 | 组合优化参考 |
| https://github.com/ERGO-Code/HiGHS | LP/MIP/QP | 数学规划求解器 |
| https://github.com/cvxpy/cvxpy | 凸优化建模 | 建模接口与求解器生态 |
| https://github.com/anyoptimization/pymoo | 多目标与进化优化 | 算法比较与实验参考 |
| https://github.com/thieu1995/mealpy | 元启发式算法 | 参数与算法族候选 |
| https://github.com/statsmodels/statsmodels | 统计、时序、检验 | 统计方法参考 |
| https://github.com/sympy/sympy | 符号数学 | 精确代数算法参考 |
| https://github.com/duckdb/duckdb | 查询执行、向量化、数据处理 | 工程算法研究 |
| https://github.com/apache/datasketches-python | 概率数据结构与流式摘要 | Sketch 算法参考 |
| https://github.com/RedisBloom/RedisBloom | Bloom/Cuckoo/Count-Min/TopK 等 | 概率数据结构参考 |
| https://github.com/facebook/folly | 工程数据结构与算法 | 需逐项核对许可证 |
| https://github.com/abseil/abseil-cpp | 工程容器与算法工具 | C++ 工程参考 |
| https://github.com/google/highway | SIMD 算法基础设施 | 向量化实现参考 |
| https://github.com/fastfloat/fast_float | 快速浮点解析 | 专项数值工程算法 |
| https://github.com/lemire/ simdjson | SIMD JSON 解析 | URL/项目名需人工核验后纳入正式来源索引 |
| https://github.com/facebook/zstd | 熵编码与压缩 | 压缩算法参考 |
| https://github.com/lz4/lz4 | 快速无损压缩 | 压缩性能参考 |
| https://github.com/google/brotli | 通用压缩 | 编码/解码参考 |
| https://github.com/annoy/annoy | 近似近邻 | 向量检索参考 |
| https://github.com/nmslib/hnswlib | HNSW 近似近邻 | 向量检索参考 |
| https://github.com/facebookresearch/faiss | 向量索引、PQ、IVF | 近邻搜索参考 |
| https://github.com/spotify/annoy | 近似近邻 | 与上项同源项目重复，合并核验 |
| https://github.com/igraph/igraph | 图算法 | 大图分析参考 |
| https://github.com/networkit/networkit | 并行图算法 | 大规模图分析参考 |
| https://github.com/graph-tool/graph-tool | 高性能图分析 | C++ 后端参考 |
| https://github.com/igraph/python-igraph | Python 图接口 | 与 igraph 核心项目区分 |
| https://github.com/JuliaMath/Optim.jl | 数值优化 | 优化算法实现参考 |
| https://github.com/JuliaNLSolvers/Optim.jl | 非线性优化 | 与 JuliaMath/Optim.jl 可能为同一项目，需核验归并 |
| https://github.com/JuliaMath/Roots.jl | 求根算法 | 数值方法参考 |
| https://github.com/coin-or/Ipopt | 非线性规划 | 专业优化求解器 |
| https://github.com/coin-or/Cbc | 混合整数规划 | 组合优化参考 |
| https://github.com/coin-or/Clp | 线性规划 | 单纯形算法参考 |
| https://github.com/coin-or/HiGHS | 线性/整数优化 | 与 ERGO-Code/HiGHS 可能同一项目，需核验归并 |
| https://github.com/stan-dev/math | 概率统计与自动微分 | 数学实现参考 |
| https://github.com/stan-dev/stan | 贝叶斯推断 | 采样与推断参考 |
| https://github.com/pymc-devs/pymc | 概率编程 | MCMC/变分推断参考 |
| https://github.com/pyro-ppl/pyro | 概率建模 | 推断算法参考 |
| https://github.com/numba/numba | JIT/数组循环优化 | 工程实现技术，不是算法目录本身 |

## 17. 每个算法进入实现前的审查卡

每个算法必须单独填写：
1. 标准名称、别名、所属算法族。
2. 原始论文/教材/权威文档。
3. 数学定义、伪代码、输入输出。
4. 前置条件、不变量、失败模式。
5. 时间复杂度、空间复杂度、摊还复杂度。
6. 数值稳定性、误差界、随机性与种子控制。
7. 典型/最坏/对抗输入。
8. 至少一个成熟实现作为差分基线。
9. 源码许可证、版权义务、专利/商标注意事项。
10. 正确性测试、性质测试、随机差分测试。
11. 基准数据集、硬件、运行时、重复次数和置信区间。
12. 结论：实现、保留候选、暂缓、淘汰；不得凭主观印象宣布更快或更优。

## 18. 本轮结论

本图谱扩充了主流算法、小众数据结构、专业优化、概率统计、检索、压缩、几何、图像信号和分布式算法等研究范围。它是持续维护的候选池，不宣称穷尽全部已知算法。

接下来按优先级分批实现和审查。优先从排序、字符串、数据结构开始；每批独立测试，保留成熟基线，性能改进必须有同条件可复现实验支持。
