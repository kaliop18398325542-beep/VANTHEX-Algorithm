# v0.10 GPU continuation — observed training results

Status: **experimental checkpoint, target not met, persistent binary export not completed**.

This run resumed the repository's own v0.9 FP16 checkpoint (294,819,840 parameters). Source and initial checkpoint SHA-256 verification passed in Colab before training. No other pretrained model was substituted.

- GPU: NVIDIA Tesla T4 (CUDA).
- Training script: `tools/train_base_v10_gpu.py`.
- Training examples: 1,128; separate 40-question held-out evaluation (10 per domain); causal corpus: 338 passages. Exact training/evaluation question overlap check passed.
- Actual optimizer updates: 160, elapsed 54.3 seconds; 12,654 supervised target tokens.
- Changed FP16 parameter values after save/reload: 204,447,914.
- Held-out correct-answer loss: 3.1758854078209917 → 2.779009152581726.
- Exact free generation: 0/40 before and after. Macro exact accuracy: 0%. Target: 80%.
- Two-choice preference: 24/40 → 23/40; this is not successful free generation.

| Domain | Exact before | Exact after | Preference before | Preference after |
|---|---:|---:|---:|---:|
| Math | 0/10 | 0/10 | 6/10 | 6/10 |
| Language | 0/10 | 0/10 | 5/10 | 7/10 |
| Tool intent | 0/10 | 0/10 | 8/10 | 7/10 |
| Code | 0/10 | 0/10 | 5/10 | 3/10 |

Checkpoint was written and reloaded in Colab; seven Safetensors shards. The package was created and SHA-256 verified on the runtime. Binary transfer via browser timed out (including a small report download). The original v0.9 checkpoint is unchanged. **Do not treat the v0.10 binary as published or durably backed up.** No external model, paid quota purchase, or multimodal capability claim.

Archive: `VANTHEX-v10-GPU-checkpoint.tar`, 590295040 bytes, SHA-256 `41142645d794be1e8a85ba802e84508c6c7ebb339f30ab4aad6d56c776d2d4de`.

Observed SHA-256 from runtime checksum manifest:

```
9b2db44368535f37e12404d4ad1cfdb30540b90a673eaf3732dfc6aa79d0ba4c model-00001-of-00007.safetensors
179ec2a6c2c49f6b05a41fdfa1a274c2dcf08616e592fcdb327feee6e1ee3fd4 model-00002-of-00007.safetensors
a1fdc8336b14fd4d78d7d476339ff48994041d94786bce8581dc2fa569174879 model-00003-of-00007.safetensors
10a71c666bcf9a293db6b8852c572c813acef6ca2d0d6f63f2fe11307840799f model-00004-of-00007.safetensors
9cd8aa5ea90b0adcb048d93f7cd37a894f7915b74213c4fb81132bae51e54950 model-00005-of-00007.safetensors
613d1ad56936d8c9ffed93c2986b64183efef0e8c05c31613cb0a4e6c57384b4 model-00006-of-00007.safetensors
a7843ad5d56c6b7cfa233711070fb6ad0d37ee7a363c307b7d753e1b960e13b7 model-00007-of-00007.safetensors
b65f80fcfc8939ef815f807b72496d5973304d2ac4336871290c896b56c8c9bb model.safetensors.index.json
48945da82a43b9ee44bc0930dd8af2191cff75cf706a64e98715dbc708a6b471 training_report.json
```

The small training corpus is inadequate evidence of broad competence. Next steps: secure durable storage first, expand licensed and diverse pretraining data, monitor untouched evaluation, and train and evaluate multimodal and real tool execution separately. Do not optimize directly on held-out questions.
