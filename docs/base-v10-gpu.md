# VANTHEX v0.10 GPU continuation experiment

The training program is pinned to the v0.9 Safetensors index SHA-256
53f870afe6783588feed8cb0a3d8c03826aedd5c0b2c6c15e6982c5bddc0ff60.
Before training, every file in the input SHA256SUMS is validated. It uses
the canonical VANTHEX tensor layout and Torch sequence foundation, without
substituting any other model. All 294,819,840 parameters are trainable.

The primary evaluation is normalized exact match of **unconstrained greedy
generation** on a fixed forty-question synthetic holdout (ten per language,
math, code, and tool-intent category), with equal weighting of categories.
80% is a target, not a claimed result. Contrasting correct/incorrect answer
loss and the v0.9 regression set are secondary measures. These are narrow
authored tasks, not evidence of general AI, real semantic audiovisual
understanding, physical device use, or independent research ability.

The corpus reuses original repo-authored examples and docs, adding authored
language/tool/code examples and deterministic arithmetic/Python examples.
No other teacher model, private corpus, or external data is used. Distinct
question strings are held out, but conceptual overlap with training is
intentional and is a limitation. GPU mixed precision uses FP32 master
parameters, scaled FP16 compute, clipped gradients, and fused AdamW.
Skipped updates are logged. The script refuses a mismatched base, CUDA
unavailability on GPU mode, or overwrite of an existing output folder.

```sh
python -m pip install -e ".[torch,weights]"
PYTHONPATH=src:tools python -u tools/train_base_v10_gpu.py \
  --base /path/to/v09 --out /path/to/new/v10 \
  --steps 160 --batch-size 6 --max-seconds 600 --device cuda
```

The training runtime is temporary; exported shards, config, corpus,
fixed holdout, per-step logs, reloaded evaluation results and SHA256SUMS
must be persisted separately before teardown. The earlier tool adapters
remain pinned to their specific base hashes. No result is implied by
the presence of this script.
