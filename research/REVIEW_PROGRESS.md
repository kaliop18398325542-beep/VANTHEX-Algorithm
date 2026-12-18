# 算法审查进度

最后更新：2026-12-18

## 本轮范围

第一轮逐项检查：
- 图搜索：BFS、Dijkstra、A*
- 数值：矩阵乘法、高斯消元
- 归一化：Min-Max、Softmax
- 信息检索：BM25
- 任务依赖：Kahn 拓扑排序
- 决策：加权排序、成对偏好权重更新

## 已提交的代码修正

- 最短路径：全图有限非负边权校验；路径/优先级溢出检测；路径重建复用。
- 高斯消元：改为 scaled partial pivoting；检测非有限中间值。
- 矩阵乘法：检查维度、数值和结果溢出。
- Min-Max：缩放后归一化，避免极端范围 high-low 溢出。
- Softmax：先减最大值再按温度缩放。
- BM25：参数/文档 ID 校验；可注入 tokenizer；倒排 postings；只返回命中文档。
- 加权排序：有限数校验、唯一 ID、分数溢出检查。
- 偏好更新：边际值和更新溢出检查、稳定 sigmoid、确定性键顺序。
- CI：增加 `algorithm-harvest/**` 分支 push 触发。

## 测试情况

- 测试文件当前定义 **40 个测试函数**。
- 第一轮 CI run #27（提交 `915eb3f`）发现 3 项测试失败：浮点断言精度过严，以及两项测试遗漏 `decide` 导入。已修正。
- CI run #32（测试代码提交 `20bb478`）：**completed / success**。
  - Python 3.10：**success**
  - Python 3.11：**success**
  - Python 3.12：**success**
- 该 run 包含 40 项测试；三个 Python 版本的测试步骤全部通过。

## 仍未完成的验证

1. BFS/Dijkstra/A*：除新增固定随机种子 Floyd-Warshall 差分测试外，仍需更多图形态和大规模基准。
2. 线性代数：需残差、条件数、病态矩阵及 LAPACK 对照。
3. BM25：已加入独立公式测试；仍需中文分词评估、不同语料规模基准及成熟实现差分。
4. Softmax/Min-Max：仍需极端温度、次正规数和误差边界测试。
5. 拓扑排序：明确重复依赖与输出顺序契约。
6. 排序/偏好更新：需更多数值边界、数据集验证和基准。

## 审查原则

“保留”只代表保留算法方向；“实现已修正”不等于“验证完成”；“测试通过”只针对明确记录的代码提交、Python 版本和测试范围。没有测量的数据不填写性能提升百分比。


## 第二批图算法

新增 DFS、Bellman-Ford、Floyd-Warshall、Union-Find，源码在 `src/vanthex_algorithm/algorithms/graph.py`，并加入 6 项测试（测试总数目前 46）。审查说明见 `research/reviews/GRAPH_ALGORITHMS_REVIEW.md`。

CI run #38（代码提交 `042aef7`）：**completed / success**。Python 3.10、3.11、3.12 三个版本的测试步骤全部成功。
