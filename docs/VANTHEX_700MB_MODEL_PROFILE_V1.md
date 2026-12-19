# VANTHEX 700 MB FP16 因果模型规格（v1）

## 目标规格

| 项目 | 数值 |
|---|---:|
| 词表大小 | 32,768 |
| 隐藏维度 | 1,280 |
| Transformer 层数 | 15 |
| 注意力头数 | 20 |
| FFN 维度 | 3,456 |
| 最大上下文 | 4,096 tokens |
| 位置编码 | 可学习绝对位置嵌入 |
| 输出头 | 不与 token embedding 共享权重 |
| 参数精度 | FP16 |
| 参数总量 | 345,360,768 |
| 纯权重大小 | 690,721,536 bytes（约 690.7 MB / 658.7 MiB） |

本规格对应当前 VANTHEX SequenceFoundation 的参数拓扑：token embedding、learned position embedding、每层多头注意力投影、两层 FFN、两组 LayerNorm，以及独立词表输出投影。参数量由 training.model_profile.sequence_parameter_count 精确计算。

## 权重状态

**当前仓库只包含模型规格，不包含 700 MB 权重，也不包含预训练结果。** 参数量和文件大小是结构推算值。只有在明确训练语料、完成训练并通过验证后，才可称为训练权重。

建议生产权重采用 Safetensors FP16，并按约 190 MB 分片，发布时为每个分片和索引清单记录 SHA-256。GitHub 普通 Contents API 不适合存放此体积的二进制权重；实际分片应通过支持大文件的模型仓库、对象存储或 Release/LFS 上传流程发布。

## 训练与运行约束

- 690.7 MB 仅是 FP16 模型参数体积，不包括梯度、激活、KV cache、优化器状态或临时工作区。
- Adam 训练还需要一阶、二阶矩状态；若保留 FP32 主权重与 FP32 优化器状态，训练显存/内存需求会远高于权重文件本身。
- 当前 VANTHEX Python tuple-backed Tensor/autograd 是算法正确性参考实现，不适合直接实例化或训练 3.45 亿参数模型。
- 生产运行前需要连续内存张量后端、FP16/BF16 算子、优化矩阵乘法、分片加载和硬件加速内核。
- 当前模型采用 learned absolute position embedding；本配置不宣称已实现 RoPE、GQA 或 fused attention。

## 下一阶段验收

1. 用参数估算器校验模型结构与目标字节数。
2. 实现连续内存权重张量与 Safetensors 分片读写。
3. 完成分片完整性、缺失/重复参数、shape/dtype 和 checksum 校验。
4. 将模型构建与推理路径接入高性能张量后端。
5. 使用明确语料训练，记录数据指纹、训练配置、验证损失和权重哈希。
