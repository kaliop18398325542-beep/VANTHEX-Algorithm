# VANTHEX v0.9 causal language continuation

The input checkpoint is v0.8, SHA-256 of the Safetensors index
`5ade1253719cf64d2eccf5a12d0821bfbc91610e417ebb11a8083d9980b94e92`.
The v0.8 seven weight shards were re-read from Drive metadata and matched
the local copy byte-for-byte by SHA-256 before training. No earlier
checkpoint is overwritten. No external teacher model or paid GPU.

The corpus expands to original short responses, repository documentation
spans, prior authored supervised examples, and outputs from the actual
calculator. The objective uses all next-byte targets for the initial
causal warmup; afterwards it uses masked answer loss with periodic
causal rehearsal. Reserved padded vocabulary IDs are excluded.
All model parameters are trainable; invalid/reserved output rows receive
no supervised gradient. No optimizer state is retained. This is a
small CPU experiment, not broad pretraining.

The script stores the available and sampled corpus, held-out questions,
per-step losses, independently reloaded checkpoint scores, exact greedy
generation probes and actual changed FP16 values. Small forced-choice
tests are not an indication of general language ability.
Causal spans come from the explicitly selected public repository
documentation; no other private sources or datasets are used.

## Reproduction

```sh
python -m pip install -e ".[torch,weights,dev]"
python tools/train_base_v09.py --base /path/to/v08/checkpoint --out /path/to/fresh/v09/checkpoint --steps 72
python tools/check_generation_parity.py --base /path/to/fresh/v09/checkpoint --out /path/to/parity.json
python -m pytest -q
```

The original v0.8 tool strategy is still pinned to its own exact base hash.
Do not use it directly with v0.9 unless retrained and validated against
the new model. The original run-004 embodied model remains separate.

## Measured results

72 actual optimizer steps, 8,877 target byte tokens, 84 unique causal samples
and 132 unique supervised samples; 202,331,953 FP16 values across 1,831 tensors
changed after reloading. Held-out correct-answer CE (token weighted) changed
from 2.94247855 to 2.62313794 after export and reload. Correct preference
improved from 14/20 to 17/20. All eight held-out greedy-generation probes
still failed exact match (e.g. `VANTHEX` became `HEX`); unrestricted
language generation and tool calls from the bare model are not reliable.
Repository pytest: 511 passed, 1 skipped. Training was CPU only.
