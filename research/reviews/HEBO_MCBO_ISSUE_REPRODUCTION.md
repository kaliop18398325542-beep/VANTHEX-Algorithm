# HEBO / MCBO 两项配置问题最小复现记录

- 上游仓库：https://github.com/huawei-noah/HEBO
- 固定审查点：77636146d2a2208d971e589062d4ec3d050029f0
- 核心文件：MCBO/mcbo/optimizers/bo_builder.py
- 本记录只验证源码中可独立验证的配置语义；没有安装并运行完整 MCBO/GPyTorch 栈，也没有修改上游仓库。
- 总体状态：一个共享状态污染问题已由最小语义复现确认；一个 SSK 参数映射问题已由固定源码确认，运行期影响仍待完整依赖环境验证。

## 1. Acquisition optimizer 默认字典被共享修改

### 固定源码事实

上游 BoBuilder.get_acq_optim 的多个分支均采用同一结构：

    kwargs = DEFAULT_ACQ_OPTIM_IS_KWARGS
    kwargs.update(acq_optim_kwargs)

右侧没有复制，kwargs 与模块级默认字典是同一个对象；.update() 会永久修改该对象。相同模式也出现在 LS、SA、GA、MAB、MP、RS 分支。

### 最小语义复现

在 Python 中执行与上游这两行语义等价的最小代码：

    DEFAULT = {"n_iter": 100, "n_restarts": 3}

    def build(**overrides):
        kwargs = DEFAULT
        kwargs.update(overrides)
        return kwargs

    first = build(n_iter=7)
    second = build()

    assert first is second is DEFAULT
    assert second["n_iter"] == 7

结果：断言通过。第二次不传 n_iter，仍继承第一次的 7，而不是默认值 100。这证明了共享字典写入和调用顺序依赖的 Python 语义。它是对上游实际语句结构的最小复现，不等同于已运行完整 MCBO 构建器。

### 影响范围

- 同一 Python 进程中，多次创建 BO builder 时可能发生配置串扰。
- 测试顺序、实验顺序或不同任务的构建顺序可能改变后续优化器参数。
- 由于多个 optimizer 分支都采用相同写法，问题不局限于 Interleaved Search。
- 当前没有证明每一种构建路径都会在实际训练中触发可观测性能偏差；需要完整环境测试确定影响面。

### 建议修复

每个分支均使用局部副本：

    kwargs = DEFAULT_ACQ_OPTIM_IS_KWARGS.copy()
    kwargs.update(acq_optim_kwargs)

不要只修一个分支。为 IS/LS/SA/GA/MAB/MP/RS 分别增加顺序无关性测试：

1. 先以覆盖参数构建实例 A；
2. 再以空覆盖参数构建实例 B；
3. 断言 B 使用原始默认值；
4. 反向执行 A/B，断言结果一致；
5. 断言模块级 DEFAULT 字典在构建前后不变。

状态：**REPRODUCED_MINIMAL_SEMANTICS**；完整上游集成测试尚未运行。

## 2. String Subsequence Kernel 参数映射错误

### 固定源码事实

在同一固定版本的 BoBuilder.get_model、model_id == "gp_ssk" 分支中，构造 nominal_kernel_kwargs 时出现：

    gap_decay=model_kwargs.get("ssk_gap_decay", 0.5),
    match_decay=model_kwargs.get("ssk_gap_decay", 0.8),
    max_subsequence_length=model_kwargs.get("ssk_gap_decay", 3),

三个目标参数都读取 ssk_gap_decay。因此：

- ssk_match_decay 没有被读取；
- ssk_max_subsequence_length 没有被读取；
- 未提供 ssk_gap_decay 时，三个表达式分别回退到 0.5、0.8、3；
- 一旦用户提供 ssk_gap_decay，三个参数将被同一个值覆盖；max_subsequence_length 因而可能收到浮点数。

注意：dict.get(key, default) 仅在 key 不存在时使用 default。这里的三个默认值本身不同，但 key 相同；所以默认情况下是 0.5、0.8、3，显式设置 gap decay 后才会将三个值一起覆盖。这是配置键复用错误，而不是默认值全都变成 0.5。

### 已确认与未确认

- 已确认：固定源码把三个参数绑定到同一个配置键。
- 已确认：显式传入 ssk_gap_decay 会同步覆盖 match decay 与最大子序列长度。
- 未确认：当前未运行 SSK kernel 的完整构造与 forward，因此不宣称浮点长度一定导致崩溃；具体影响取决于下游 kernel 对该值的处理。
- 未确认：没有通过运行期测试确定 ssk_match_decay / ssk_max_subsequence_length 是否还存在其他别名或外部配置路径。

### 建议修复

    gap_decay = model_kwargs.get("ssk_gap_decay", 0.5)
    match_decay = model_kwargs.get("ssk_match_decay", 0.8)
    max_subsequence_length = model_kwargs.get("ssk_max_subsequence_length", 3)

并增加输入验证：
- 两个 decay 参数必须是有限数，且位于该 kernel 数学定义允许的区间；
- 最大子序列长度必须是正整数，拒绝 bool、浮点数和非有限数；
- 对默认配置与显式独立配置分别验证核矩阵有限、对称及对角线行为；
- 验证改变一个参数不会改变另外两个参数。

状态：**SOURCE_MAPPING_CONFIRMED**；kernel 构造/数值测试尚未运行。

## 3. 后续验证计划

P0：
1. 在隔离环境安装固定版本依赖，运行上游现有测试。
2. 对七类 acquisition optimizer 增加配置隔离回归测试。
3. 为 SSK 构建一个最小 nominal-only SearchSpace，检查默认和显式配置实际传入的参数类型和值。
4. 若上游测试可运行，先在本地临时补丁分支验证修复，不向上游提交改动。

P1：
1. 将两个问题写入 VANTHEX 的外部算法审查清单。
2. VANTHEX 独立实现时采用不可变默认配置/每次构建副本策略，并将 SSK 参数作为三个独立、强类型配置项。
3. 对修复前后做同一 seed、同一 objective-call budget 的差分测试。

## 4. 结论

第一项已证明为 Python 对象别名与原地更新导致的共享状态污染；第二项已证明为配置键接线错误。两者均值得在复用 MCBO 思路前规避。当前只更新研究审查记录，没有复制 MCBO 源码、没有改动 VANTHEX 的算法实现、没有宣称完整上游测试通过，也没有将 MCBO 标记为已采用。
