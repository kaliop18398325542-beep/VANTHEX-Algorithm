# 图算法第二批审查：DFS、Bellman-Ford、Floyd-Warshall、Union-Find

源码：`src/vanthex_algorithm/algorithms/graph.py`

参考：
- NetworkX shortest paths：https://networkx.org/documentation/stable/reference/algorithms/shortest_paths.html
- CP-Algorithms：https://cp-algorithms.com/
- NetworkX 图算法 API：https://networkx.org/documentation/stable/reference/algorithms/index.html

## 深度优先搜索（DFS）
- 目标：遍历图并返回一条找到的路径，不保证最短。
- 复杂度：邻接表 O(V+E)，额外空间 O(V)。
- 实现：迭代栈，避免递归深度限制。
- 待验证：大深度图、环、自环、重复边、断连图、起终点相同。
- 结论：保留为基础遍历算法。

## Bellman-Ford
- 目标：单源最短路径，允许负边权。
- 复杂度：O(VE)，辅助空间 O(V)。
- 实现：最多 V-1 轮松弛；无更新提前结束；额外一轮检测源点可达负权环。
- 语义：检测到从源点可达的负权环时抛出 ValueError，即使该环不在目标路径上；这是本接口的明确策略。
- 待验证：负边无负环、可达负环、不可达负环、孤立源点、负边自环、路径重建和溢出。
- 结论：保留，作为 Dijkstra 的负边权补充。

## Floyd-Warshall
- 目标：所有节点对的最短距离。
- 复杂度：O(V^3)，空间 O(V^2)。
- 实现：动态规划中间节点递推；支持负边权；检测负权环；平行边保留最小权重。
- 返回：嵌套映射；不可达节点距离为正无穷。
- 待验证：空图、单点、自环、负边、负环、平行边、浮点溢出。
- 结论：保留；同时作为小规模图的差分测试参考实现。

## 并查集（Disjoint Set Union / Union-Find）
- 目标：维护不相交集合的合并与连通性查询。
- 实现：路径压缩 + 按集合大小合并。
- 摊还复杂度：每次操作 O(α(n))，α 为反 Ackermann 函数，实际增长极慢；空间 O(n)。
- 当前语义：初始化/添加元素；未知元素查询抛 KeyError；union 返回是否真正合并；提供集合大小与组件数。
- 待验证：重复添加、重复合并、长链压缩、多个组件、未知元素。
- 结论：保留，后续可用于 Kruskal、连通分量与动态连通性基础。

## 本批限制

当前是独立实现的基础版本，没有从参考仓库复制代码。复杂度属于理论界；尚未做多规模性能比较、第三方差分和大图压力测试。测试通过后也只代表本仓库列出的输入范围。
