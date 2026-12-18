# BM25 检索算法审查

源码：`src/vanthex_algorithm/algorithms/retrieval.py`

参考：
- Robertson & Zaragoza, The Probabilistic Relevance Framework: BM25 and Beyond：https://doi.org/10.1561/1500000019
- Lucene BM25Similarity：https://lucene.apache.org/core/9_12_0/core/org/apache/lucene/search/similarities/BM25Similarity.html

## 当前实现
- 文档级倒排统计由 Counter 构建。
- IDF 使用 `log(1 + (N-df+0.5)/(df+0.5))` 的正值变体。
- 文档长度归一化参数 k1、b。
- 查询词先转为集合，重复查询词不重复计分。
- 每次查询遍历所有文档并排序，当前不是高效倒排检索引。

## 发现的问题
1. 构造器未校验 k1、b；负 k1 或超范围 b 会产生不合理分数/分母。
2. limit 未校验，负数会触发 Python 负切片语义。
3. 重复 doc_id 没有拒绝，调用方无法稳定区分命中项。
4. 中文分词目前只是连续汉字字符序列匹配，不做词语切分；中文长句可能被视为一个整体 token，中文召回能力有限。
5. 每次查询扫描所有文档，复杂度约 O(N·Q + N log N)，其中 Q 为查询词数量；应构建 postings 再只处理命中文档。
6. 空查询仍会返回所有文档的 0 分结果；需要明确产品语义。
7. 没有 BM25 变体/参数基准，也没有对照 Lucene 等成熟实现。

## 本轮已完成的修正\n- 校验 k1、b、limit。\n- 拒绝重复文档 ID 和非字符串文档内容。\n- 支持可注入 tokenizer；默认 tokenizer 的中文局限仍然存在。\n- 构建 term postings，仅对命中文档计算分数；空查询返回空结果。\n- 增加参数、ID、空查询和自定义 tokenizer 测试。\n\n## 建议修正
- 参数校验：k1>0，b∈[0,1]；limit 为非负整数。
- 明确重复 ID 策略（建议拒绝）。
- 明确中文分词接口：默认简单 tokenization，同时允许注入 tokenizer；不要把字符 n-gram 或外部分词器悄悄混入默认行为。
- 建立 term->[(doc_index, tf)] postings，查询仅计算命中文档。
- 添加测试：空语料、空查询、重复 ID、无匹配、重复词、长文档、短文档、参数边界、中文 tokenizer。
- 对照测试：固定小语料，和独立 BM25 参考公式逐文档比较分数。

## 初步结论
**保留 BM25 思路，已完成第一轮工程修正。** 倒排索引降低了查询时对无关文档的扫描，但尚未完成与 Lucene/独立公式实现的差分测试和性能基准；中文分词仍需专门 tokenizer。