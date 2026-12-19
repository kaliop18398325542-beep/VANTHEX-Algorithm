# VANTHEX 700 MB FP16 因果模型规格（v1）

## 目标规格

| 项目 | 数值 |
|---|---:|
| 词表大小 | 32,768 |
| 隐藏维度 | 1,280 |
| Transformer 层数 | 15 |
| 注意力头数 | 20 |
| FFN 维度 | 4,096 |
| 最大上下文 | 4,096 tokens |
| 位置编码 | 可学习绝对位置嵌入 |
| 输出头 | 不与 token embedding 共享权重 |
| 参数精度 | FP16 |
| 参数总量 | 346,234,368 |
| 纯权重大小 | 692,468,736 bytes（约 692.5 MB / 660.2 MiB） |

本规格对应当前 VANTHEX SequenceFoundation 的参数拓扑：token embedding、learned position embedding、每层多头注意力投影、两层 FFN、两组 LayerNorm，以及独立词表输出投影。参数量由 `training.model_profile.sequence_parameter_count` 精确计算。

## 权重状态

**当前仓库只包含模型规格和权重文件 I/O 工具，不包含 700 MB 权重，也不包含预训练结果。** 参数量和文件大小是结构推算值。只有在明确训练语料、完成训练并通过验证后，才可称为训练权重。

建议生产权重采用 Safetensors FP16，并按约 190 MB 分片，发布时为每个分片和索引清单记录 SHA-256。GitHub 普通 Contents API 不适合存放此体积的二进制权重；实际分片应通过支持大文件的模型仓库、对象存储或 Release/LFS 上传流程发布。

## 训练与运行约束

- 692.5 MB 仅是 FP16 模型参数体积，不包括梯度、激活、KV cache、优化器状态或临时工作区。
- Adam 训练还需要一阶、二阶矩状态；若保留 FP32 主权重与 FP32 优化器状态，训练显存/内存需求会远高于权重文件本身。
- 当前 VANTHEX Python tuple-backed Tensor/autograd 是算法正确性参考实现，不适合直接实例化或训练 3.45 亿参数模型。
- 生产运行前需要连续内存张量后端、FP16/BF16 算子、优化矩阵乘法、分片加载和硬件加速内核。
- 当前模型采用 learned absolute position embedding；本配置不宣称已实现 RoPE、GQA 或 fused attention。

## 已实现的权重 I/O 与模型映射

- `save_safetensors_f16`：按 FP16 编码流式写入单个 Safetensors 文件，临时文件完成后原子替换目标文件。
- `save_safetensors_sharded_f16`：按张量边界分片，写出 `model-xxxxx-of-yyyyy.safetensors` 和 `model.safetensors.index.json`，索引记录每个分片的 SHA-256。超出目标分片大小的单个张量会独占一个较大的分片，不会被静默拆开。
- `SafeTensorFile`：校验头部、dtype、shape、offset 连续性，并支持有界内存的逐块读取与单张量哈希。
- `sequence_parameter_layout`：不创建模型 Tensor，按实际 SequenceFoundation 注册表的命名和形状规则生成参数布局。
- `validate_safetensors_model_checkpoint`：先验证分片清单与 SHA-256，再核对每个参数的名称、shape 和 FP16 总字节数；不将整个 checkpoint 载入内存。

这些接口解决的是权重文件的存储、完整性和模型结构映射，不代表已生成模型参数，也不代表当前 CPU Tensor 引擎已能运行完整大模型。

## 内存预算（显式假设）

新增 `estimate_sequence_memory()`，分别估算权重、KV cache、梯度、Adam 一阶/二阶状态和 FP32 master weights；不把激活、临时工作区或运行时开销伪装成精确值。按本模型配置、batch=1、上下文=4096、权重/KV=FP16、梯度/Adam/master=FP32：

| 项目 | 字节 |
|---|---:|
| FP16 权重 | 692,468,736 |
| FP16 KV cache（单请求满上下文） | 314,572,800 |
| 推理持久内存合计（权重 + KV） | 1,007,041,536 |
| FP32 梯度 | 1,384,937,472 |
| Adam 两组 FP32 状态 | 2,769,874,944 |
| FP32 master weights | 1,384,937,472 |
| 训练持久内存合计（不含激活等） | 6,232,218,624 |

这是按所列数据类型计算的持久内存预算，不是实际显存峰值；训练峰值还会受到激活保存策略、算子工作区、内存分配器和并行策略影响。

## 下一阶段验收

1. 用参数估算器校验模型结构与目标字节数。
2. 通过小模型合成 checkpoint 测试参数布局与分片验证。
3. 将模型构建与推理路径接入高性能张量后端。
4. 使用明确语料训练，记录数据指纹、训练配置、验证损失和权重哈希。


## PyTorch 张量后端

新增可选模块 `training.torch_weight_backend`，不改变无第三方依赖的参考核心：

```bash
pip install 'vanthex-algorithm[torch]'
```

调用 `load_torch_safetensors_checkpoint(directory, dimensions, device="cuda")` 会先验证索引、分片哈希和参数布局，再将 FP16 权重按小块复制到预分配的 PyTorch 张量。该接口需要目标设备有足够显存/内存；流式读取减少源文件与 Python 中间副本，并不消除模型本身的权重驻留开销。

新增 `build_torch_sequence_foundation(weights, dimensions)`，可将通过布局校验的命名张量构建为可执行的 `torch.nn.Module`。前向图覆盖 token/position embedding、LayerNorm、因果多头自注意力、残差连接、ReLU FFN 与词表输出投影；支持批量输入，并可通过 PyTorch autograd 反向传播。当前测试覆盖单头/多头前向、因果遮罩和梯度有限性。

这意味着仓库已有可运行的 PyTorch 模型计算路径，但**不代表 700 MB 权重已训练**，也不代表已在目标 GPU 上完成性能验收。训练速度、显存峰值和生成质量仍需在实际硬件与真实语料上测量。


## PyTorch 训练步骤

`train_torch_sequence_step(model, input_ids, target_ids, optimizer)` 提供基于 PyTorch 的 next-token 单步训练：
- 接受单条序列或批量的输入/目标 token；
- 使用 token-averaged cross entropy；
- 在 optimizer 更新前检查 loss 与梯度有限性；
- 支持全局 L2 梯度裁剪；
- 可选接入 VANTHEX warmup/cosine scheduler；
- 返回 loss、token 数、裁剪前梯度范数和学习率。

此接口是可执行的训练 step，不是完整的大规模训练作业管理器。数据集分片、分布式训练、混合精度 loss scaling、梯度累积与目标 GPU 的吞吐/显存测试仍需继续完善和实测。

## PyTorch 训练断点恢复

新增 `save_torch_training_checkpoint(path, model, optimizer, step=..., scheduler=None, metadata=None)` 与 `load_torch_training_checkpoint(...)`：
- 保存模型参数、优化器状态、可选 scheduler 状态、训练步数及 CPU/CUDA RNG 状态；
- 先写同目录临时文件并 fsync，再原子替换目标文件；
- 恢复时严格加载模型 state_dict，并校验 scheduler 状态是否匹配；
- 使用 `torch.load(weights_only=True)` 的受限反序列化模式，不执行 checkpoint 中的任意 pickle 对象；
- 可通过 `restore_rng=False` 禁用随机数状态恢复。

该 checkpoint 用于训练续跑，不替代面向推理发布的 Safetensors 权重文件。跨设备恢复仍需在目标环境验证 CUDA 设备数量、PyTorch 版本与优化器兼容性。

## 混合精度与梯度累积

新增 `TorchSequenceTrainer`，在原有单步训练接口之外提供训练批次管理：
- `accumulation_steps` 控制微批次累积，只有达到边界才执行 optimizer update；
- `flush()` 处理 epoch 末尾不足一个完整累积窗口的微批次，并按实际微批次数重新缩放梯度；
- `autocast_dtype=torch.bfloat16` 或 `torch.float16` 启用 PyTorch autocast；
- 可选传入 GradScaler，执行缩放反向传播、更新前 unscale 和溢出跳步处理；
- 学习率调度器只在成功的 optimizer update 后前进一步。

示例：

```python
import torch
from vanthex_algorithm.training import TorchSequenceTrainer

optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
trainer = TorchSequenceTrainer(
    model,
    optimizer,
    accumulation_steps=4,
    autocast_dtype=torch.bfloat16,  # CUDA FP16 可配合 torch.amp.GradScaler
    max_grad_norm=1.0,
)
from vanthex_algorithm.training import train_torch_sequence_epoch
metrics = train_torch_sequence_epoch(trainer, batches)  # 自动 flush epoch 尾部
```

注意：梯度累积按微批次 loss 的平均值处理；若各微批次 token 数不同，这不是严格的全局 token 加权平均。CUDA FP16 训练建议显式提供适配设备的 GradScaler；BF16 通常不需要 loss scaling。实际吞吐、数值稳定性和峰值显存必须在目标硬件测量。


### 梯度累积的 token 加权语义

训练器已采用严格的 token 加权累积：每个 microbatch 对交叉熵使用 `reduction="sum"`，在一个 optimizer update 窗口内累加梯度与目标 token 数，反向传播完成后再统一除以该窗口的 token 总数。这样不同 microbatch 的 batch size 不同时，更新结果仍与拼接成一个 batch 后计算 token-mean loss 的结果一致；`flush()` 对不足配置步数的尾窗口也遵循相同规则。梯度裁剪在归一化之后执行。


## 确定性 next-token 批处理

新增 `iter_dataset_batches(dataset, sampler, batch_size, drop_last=False)`，将现有滑动窗口 `SequenceDataset` 与可恢复 `SequenceSampler` 连接为 mini-batch 迭代器。每条样本的 target 相对 input 严格右移一个 token；默认保留最后一个不满 batch，`drop_last=True` 时丢弃尾批。该接口不依赖 PyTorch，返回可直接传入 `TorchSequenceTrainer.train_batch` 的嵌套 token 序列，并保留 sampler cursor 供训练状态检查点恢复。


## 验证集评估

新增 `evaluate_torch_sequence_epoch(model, batches, autocast_dtype=None)`。评估在 `torch.no_grad()` 下执行，使用目标 token 总数加权计算平均交叉熵，并报告 perplexity；无样本时返回零 token 与零指标。函数会恢复模型调用前的 train/eval 状态，即使批次校验或前向执行失败也会恢复。评估不执行 optimizer 或 scheduler 更新。训练器同时兼容返回数值学习率的 VANTHEX scheduler，以及自行更新 optimizer 参数组的原生 PyTorch scheduler。


## 700 MB 权重生成与语料训练入口

新增 `generate_safetensors_model_weights()`，并提供命令：

```bash
pip install 'vanthex-algorithm[torch]'
vanthex-generate-weights --output ./vanthex-700mb-init --seed 20261219
```

该命令按 canonical 参数布局逐块生成 FP16 初始化权重，默认按约 190 MB 分片，写出 Safetensors 与 SHA-256 索引；不需要在内存中同时创建 3.46 亿参数的完整 Python 列表。完成后会重新校验所有分片、参数名、shape 和总字节数。该产物是**可加载的随机初始化权重**，不是预训练权重，也没有凭空包含知识。

新增 `train_text_corpus()` 与 `vanthex-train-text`，提供从 UTF-8 语料到 next-token 训练的完整基础路径：

```bash
vanthex-train-text \\
  --corpus ./data/train.txt \\
  --weights ./vanthex-700mb-init \\
  --output ./runs/vanthex-first-run \\
  --device cuda \\
  --epochs 1 \\
  --sequence-length 256 \\
  --batch-size 1 \\
  --accumulation-steps 8
```

每个 epoch 都会计算训练 loss 与验证 loss/perplexity，保存可恢复的 PyTorch 训练状态，并导出新一轮 FP16 Safetensors 权重。训练默认用 FP32 参数与 AdamW，配合 BF16 autocast；目标 GPU 必须有足够显存。训练内存远大于 692.5 MB 权重文件。

**当前训练数据编码边界：** 该首版入口使用仓库现有 UTF-8 ByteTokenizer（token ID 0–255），模型输出头仍按 32,768 词表规格构建，因此目前只训练字节 token 子集。它可作为端到端训练和验证基线，但不是成熟的 32K BPE 词表。要提升语言建模效率与质量，下一阶段应训练并固化与 32K 输出词表一致的 BPE tokenizer，再用同一 tokenizer 重新训练模型。训练质量取决于语料规模、清洗质量、训练步数与硬件实测；生成随机权重本身不会产生智能。


## PyTorch parameter precision policy

The Safetensors checkpoint stores inference weights in FP16. When
`build_torch_sequence_foundation(..., trainable=False)` is used, the module
retains the loaded FP16 storage for inference. When
`build_torch_sequence_foundation(..., trainable=True)` is used, FP16/BF16
source tensors are promoted to FP32 trainable parameters. This gives AdamW
FP32 parameters and optimizer moments rather than updating low-precision
master weights. The caller should release the temporary source weight mapping
after model construction if it is no longer needed.

Autocast controls eligible operation precision during training; it does not
change the FP32 master parameter dtype. CUDA FP16 training should pass a
GradScaler to `TorchSequenceTrainer`; BF16 training generally does not require
loss scaling. The persistent-memory estimator remains an estimate and excludes
activations and temporary attention workspaces.
