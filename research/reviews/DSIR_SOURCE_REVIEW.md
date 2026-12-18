# DSIR 数据选择算法源码级审查

- 审查日期：2026-12-18
- 论文：Sang Michael Xie et al., *Data Selection for Language Models via Importance Resampling*，NeurIPS 2023，arXiv:2302.03169
- 官方实现：https://github.com/p-lambda/dsir
- 固定点：`main` 当前解析到 `4802a1c71cdb1ae3c8367e20df64fe14da6d597d`（2024-02-28）
- 关键文件：`data_selection/base.py`、`data_selection/hashed_ngram_dsir.py`
- 状态：SOURCE_REVIEWED_PARTIAL；尚未移植、运行测试或 benchmark。

## 1. 算法定位

DSIR（Data Selection with Importance Resampling）针对训练语料筛选：给定大规模 raw corpus 和一个较小的 target corpus，估计 raw 样本的重要性权重，再按权重进行不放回抽样，使被选语料在特征空间中的分布更接近目标语料。

它不是近邻检索，也不是逐样本用大模型打分；核心是用低维/可计算特征近似目标分布与原始分布的密度比，再执行重要性重采样。

## 2. 重要性权重原理

记 raw 特征分布为 (p_r(x))，target 特征分布为 (p_t(x))，理想权重与密度比成正比：

[
w(x)propto rac{p_t(x)}{p_r(x)}
]

实现采用 hashed n-gram 特征向量 (phi(x))，先估计 raw/target 的特征桶概率，再近似计算：

[
log w(x)approx phi(x)^	op
[log(p_t+epsilon)-log(p_r+epsilon)]
]

这样把大规模文本样本映射到固定维度的哈希特征空间，避免为每个样本运行昂贵的模型 embedding 或检索服务。随后通过 Gumbel noise + top-k 实现按权重不放回抽样。

## 3. 官方代码流水线

1. 读取 raw 与 target 数据，并允许自定义 load/parse 函数。
2. `HashedNgramDSIR` 将文本小写、分词，统计 unigram 到指定 n-gram 的计数。
3. 使用 SHA-256 将每个 n-gram 映射到固定数量的桶。
4. `fit_importance_estimator()`：统计 raw/target 桶频率，归一化成概率，计算 log-density-ratio 向量。
5. `compute_importance_weights()`：对 raw 数据每条样本计算特征与 log ratio 的点积，分 shard 保存 log weights；同时保存样本长度等 metadata。
6. `resample()`：按 Gumbel-top-k 加权不放回抽样，按 mask 回读原始语料并写出 jsonl。
7. 可保存中间对象以便在相同 raw/target 设置下重复 resample。

官方 README 的基准是在 96 核、96GB RAM 的单 CPU 节点上对解压后的 The Pile 做选择，报告约 4.47 小时；这是上游硬件和数据条件下的作者结果，不是 VANTHEX 实测。

## 4. 关键实现细节

### 4.1 Hashed n-gram 特征
- 默认 wordpunct tokenizer；可选 NLTK word_tokenize。
- 默认 ngrams=2、num_buckets=10000。
- unigram 和 2-gram 的计数共同组成特征。
- 哈希碰撞会把不同 token/ngram 的计数叠加；桶数越少，内存和计算更低，但分布估计偏差可能更大。
- SHA-256 可重复，但逐 token 做密码学哈希可能成为 CPU 热点；独立实现可评估更快的稳定哈希，但必须保持 seed/version 可复现。

### 4.2 多目标语料
`separate_targets=True` 时分别拟合多个 target，并按 target_proportions 决定每个 target 的样本配额；默认按目标语料 token 数比例分配。不同领域（如代码与自然语言）混合时，这比直接把 target 合并后拟合更容易控制来源配比。

### 4.3 抽样
对 log weight 加 Gumbel 噪声后取 top-k，可实现按权重不放回抽样的 Gumbel-top-k 形式。若 `top_k=True`，则直接取权重最大的样本，变成确定性截断选择，二者语义不同，不能混为同一个“采样”模式。

## 5. 源码审查发现与改进要求

### P0：抽样数量边界
源码调用 `np.argpartition(-weights, curr_num_to_sample)[:curr_num_to_sample]`。NumPy 的 kth 必须是有效索引；当请求数等于可用样本数或超过可用样本数时，可能越界/失败。独立实现应先检查可用数量：请求数为 0 返回空；请求数等于可用数直接全选；超过可用数要明确报错或按显式策略截断。

### P0：缓存与数据集对齐
权重按数据遍历顺序写入 shard 文件，后续 resample 又按原始数据遍历顺序套用 mask。若 raw 文件内容、顺序、分片数、加载器行为或空行处理在两个阶段之间变化，权重会错配到其他样本。官方当前流程没有在核心 API 中强制校验每个原始数据文件的内容哈希/样本数/分片 manifest。VANTHEX 必须建立缓存 manifest，记录输入文件 hash、样本计数、顺序、解析器版本、特征配置和算法版本；不匹配就拒绝 resample。

### P1：参数验证
- `target_proportions` 在构造时直接除以总和，未完整验证长度、非负性、有限性和总和大于零。
- `num_proc`、数据路径列表空值、num_to_sample 负值、target 数据为空等输入需要显式检查。
- raw/target 特征计数总和为零时，概率归一化可能产生 NaN。
- `num_buckets`、`ngrams`、`min_example_length`、Laplace smoothing 需要范围校验。

### P1：缓存内存与扩展性
代码使用 mmap 读入每个 shard 的 log weights，但随后 `np.concatenate` 合并，仍可能产生大块内存副本。数据规模增长时，内存峰值不仅取决于权重文件大小，还取决于拼接数组、metadata、mask 和抽样临时数组。应评估分块/外存 top-k、分层抽样和内存映射方案。

### P1：多目标权重数值
`log_diff = log(target_probs + 1e-8) - log(raw_probs + 1e-8)` 是工程平滑，不是对所有稀疏桶都无偏的密度比估计。要研究 smoothing 与 hash collisions 对高权重尾部的影响，避免少量稀有桶产生极端权重。

### P1：语言与分词偏差
默认 NLTK 英文分词不适合直接用于中文、日文等无空格语言。中文需要可插拔的字/词/子词 tokenizer，并在固定 tokenizer 版本下训练和评估；跨语言数据必须检查语言分布偏差。哈希 n-gram 不能理解语义相似、事实正确性或文档质量。

### P1：不可信 pickle
`save/load` 使用 Python pickle。加载不可信 pickle 文件可能执行任意代码。VANTHEX 不应从陌生来源加载 DSIR pickle；优先采用带 schema 的 JSON/NPZ/Parquet 缓存，并对元数据校验。

### P2：其他工程细节
- metadata 目录存在性被用作“是否有 metadata”的信号；中断任务或旧缓存可能导致 shard 文件不完整。需要逐 shard 校验文件存在、长度与权重数组一致。
- 采样使用 NumPy 全局随机状态，官方核心 API 没有显式 seed 参数；独立实现必须注入 RNG 并保存 seed。
- 文件输出与 cache_dir/out_dir 的移动语义需要在已有目录、失败重试和并发场景下测试。
- 自定义 loader/parse 函数必须稳定、确定，并记录可识别版本；函数名相同不代表行为相同。

## 6. 许可证与数据权利

- DSIR 根 LICENSE 为 MIT，允许在保留版权与许可声明的条件下使用、修改和分发代码。
- 论文公开与数据可访问不代表训练数据可任意复制、再发布或商用。
- README 提到的 The Pile、RefinedWeb、RedPajama 和预过滤语料具有各自的数据来源与使用条件；必须逐数据集、逐子集核验条款、个人信息与删除要求。
- 读取了根 LICENSE、README、base.py、hashed_ngram_dsir.py；依赖、experimental 子目录、预过滤数据和预训练模型尚未逐项许可审查。

## 7. VANTHEX 独立实现规格

建议新增 `data_selection/dsir.py` 或独立模块：
- 可插拔 FeatureExtractor（hashed n-gram、字符 n-gram、子词 n-gram、稀疏向量）。
- 可插拔 DensityRatioEstimator。
- 稳定 log-weight 计算与显式 smoothing。
- Gumbel-top-k 不放回抽样，支持注入随机数生成器。
- 支持 separate targets 与配额校验。
- 分块处理、分 shard 写入；缓存 manifest 强制校验输入内容哈希与样本对齐。
- 缓存格式不使用不可信 pickle。
- 记录被选样本 ID 与选择原因/权重摘要，便于审计。
- 数据集输出保留来源、许可、去重 ID 和 provenance 元数据。

## 8. 测试清单

1. 合成两桶分布：抽样后分布应向 target 靠近。
2. raw=target 时权重应接近常数。
3. 目标域样本完全缺失时的 smoothing 与权重上限。
4. 哈希碰撞与 bucket 数量敏感性。
5. Gumbel-top-k 与小规模精确加权不放回分布模拟对照。
6. num_to_sample=0、1、可用样本数、超过可用样本数。
7. target_proportions 长度错误、负值、NaN、全零。
8. 空数据集、全空文本、只有短文本、全被 metadata filter 拒绝。
9. 中断/恢复缓存、文件内容改变、文件顺序改变、shard 数变化时必须拒绝错配。
10. 固定 seed 输出完全可复现。
11. 多进程与单进程结果一致（允许浮点统计顺序差异时定义容差）。
12. 中文/英文/混合语料 tokenizer 对照。
13. 内存峰值、吞吐和百万级样本扩展测试。

## 9. Benchmark 方案

比较 Random、长度/语言规则过滤、MinHash 去重后随机抽样、DSIR hashed n-gram、TF-IDF/embedding 近邻或其他强基线。固定模型架构、token budget、训练步数、数据去重、训练配方与评估集。指标包括：
- KL reduction（在相同特征空间测量，避免只用自己优化的特征证明自己）；
- 目标域验证集质量、通用验证集质量、任务迁移质量；
- 数据多样性、语言/主题覆盖、重复率、污染/泄漏率；
- 选择耗时、CPU 核时、峰值 RAM、缓存磁盘、输出吞吐；
- 不同 target size、raw corpus size、bucket count、ngram order 的消融。

## 10. 当前结论

**建议：作为 P1 优先实现的数据算法。** DSIR 可与优化器形成互补：先筛选更合适的训练数据，再用不同优化器训练。但它只优化“在指定特征空间下接近目标分布”，不保证样本事实正确、语义完整或无偏。先实现可审计、可复现的小规模版本，再扩展到大语料。
