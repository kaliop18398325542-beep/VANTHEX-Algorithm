# 最短路径与图遍历算法审查

## 范围
BFS、Dijkstra、A*，源码：`src/vanthex_algorithm/algorithms/search.py`。

参考：
- NetworkX shortest path 总览：https://networkx.org/documentation/stable/reference/algorithms/shortest_paths.html
- NetworkX Dijkstra：https://networkx.org/documentation/stable/reference/algorithms/shortest_paths/dijkstra.html

## BFS
- 目标：无权图中最少边数路径。
- 复杂度：邻接表实现 O(V+E)，辅助空间 O(V)。
- 当前优点：队列、访问即标记、parent 回溯，避免重复入队。
- 限制：只返回一条最短路径；同长度路径由邻接顺序决定；没有对邻接节点可哈希性/图结构做显式校验。
- 结论：**保留**。后续补充空图、起终点相同、不可达、自环、多重边和随机图差分测试。

## Dijkstra
- 前提：所有边权非负。NetworkX 将其作为核心前提；存在负边时应考虑 Bellman-Ford。见上方官方文档。
- 复杂度：二叉堆常见界 O((V+E) log V)，惰性删除时堆可能暂存 O(E) 条目。
- 已修正：全图边权校验，避免因提前弹出目标而漏检图中其他位置的负边；检测路径代价溢出；抽出路径回溯函数。A* 同样先验证全图边权，并检测启发值与优先级溢出。
- 待补：随机小图与 Bellman-Ford/Floyd-Warshall 差分；非数值边权、零权环、多重边、非法边记录和极端数值。
- 结论：**保留并继续验证**，不能仅凭示例测试标记完全正确。

## A*
- 前提：边权非负；启发函数 admissible（不高估真实剩余代价）才能保证最优性。当前实现允许重新打开已更新节点，因此不要求启发函数一致，但仍要求可采纳。
- 当前限制：无法从黑盒启发函数自动证明可采纳性；调用者必须承担该契约。
- 已修正：全图边权校验、启发函数返回值校验、路径代价与优先级溢出检测。
- 待补：零启发函数与 Dijkstra 差分；一致与不一致但可采纳启发式；不可采纳启发式反例；起终点相同；启发函数异常。
- 结论：**保留，API 文档必须明确启发函数契约**。

## 统一验收要求
1. 随机生成小图，与独立参考算法比较距离。
2. 对返回路径逐边验证存在性，重新计算路径代价。
3. 记录节点数、边数、图密度、随机种子和多次运行统计。
4. 分别测试稀疏图、稠密图、网格图和断连图。
5. 不把 NetworkX 的运行时间直接当作跨机器性能结论。