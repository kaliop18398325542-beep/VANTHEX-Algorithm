# Genesis COXVBN — experimental 1.494B profile

This checkpoint is a depth expansion of VANTHEX v12 (295M), not a fully pretrained 1.5B model. 70 additional pre-normalization residual layers are initialized with independently sampled inner weights and zero terminal residual projections. The old model is preserved apart from 20 SGD updates to the active 259-token output head. The 82-layer full forward pass was not tested in the CPU-only session. No third-party voice data was included.

The production profile is `genesis-1.5b` (1,494,492,160 FP16 parameters). It needs an accelerator and substantially more memory for full training. Use the original repository tokenizer and exact v12 sharded checkpoint with checksum manifest.

Reproduce with Python 3.12 and NumPy, from repository root:

```bash
mkdir -p stage0
cp configs/genesis_persona.json stage0/persona_config.json
PYTHONPATH=src python tools/train_genesis_head.py /path/to/v12 stage1
PYTHONPATH=src python tools/expand_genesis_15b.py /path/to/v12 stage1 stage0 model-1.5b
```

The script verifies source SHA-256 checksums, stores the trained output-head patch, writes real sharded Safetensors, verifies shape and checksum integrity, then checks byte-preservation of inherited tensors and the exact zero residual projections of new layers. Full end-to-end inference and substantial additional training are still required. The small held-out token metric is not a free-generation or autonomous tool-use score. See `docs/genesis_1_5b_head_training_report.json`. Save each completed stage and the checksum manifest to a distinct backup folder, and verify backup file count and sizes before continuing.


## Stage 3: genuine full-depth CPU training

Run `PYTHONPATH=src OPENBLAS_NUM_THREADS=6 python tools/genesis_train_full_cpu.py /path/to/stage2 /path/to/stage3 --steps 4`. The 82-block pre-norm Transformer forward/backward implementation was numerically differentiated on a small model (38 coordinates, maximum absolute error 9.4e-11). It completed four full-depth SGD updates on the real 1.494B checkpoint, with all 82 layers changed and 346,671,510 distinct FP16 parameter values changed versus the stage2 source. Only 34 supervised target byte tokens were used. The 16-token held-out loss decreased from 3.4787 to 3.1669, token accuracy stayed at 37.5%. This is not mature pretraining, a comprehensive capability benchmark, or a generation test.

The full integrity-validated checkpoint is recoverable with a lossless XOR delta against the exact stage2 parent. `genesis_backup_delta.py` and `genesis_restore_delta.py` create and restore the package; each reconstructed shard must match its trained SHA-256. When running the backup script from the repository, keep the corresponding training/restore scripts alongside it. Never overwrite the stage2 parent. Full-scale training still needs substantial accelerator compute and a properly licensed corpus.
