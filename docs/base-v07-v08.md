# VANTHEX full-parameter continuation v0.7 / v0.8

These checkpoints continue the original 294,819,840-parameter VANTHEX
run-004 FP16 persona base, not an external pre-trained model.
v0.7 uses 72 supervised optimizer updates on 72 original bilingual,
mathematical, code, safety and tool-format examples. The objective uses
only the 259 defined byte IDs; padding/reserved vocabulary columns are
excluded from the loss. The checkpoint remains sharded FP16.
v0.8 continues from the exact v0.7 index hash, with a larger original
corpus that includes actual repository symbol/module facts, original
calculator and graph tool results, language and identity examples.
Both use full-model trainable parameters and record actual exported
FP16 changes. These are small-scale supervised experiments, not pretraining
at production scale. No optimizer state is retained. Loss and pairwise
rankings are not equivalent to open-ended answer correctness.

## Source inheritance

The independent SourceIndex catalogs Python functions, classes and direct
methods in a trusted local clone's src/vanthex_algorithm directory. It
does not import or execute indexed code. A result includes actual source
lines, path, line range and SHA-256 of the source file.
The catalog is for retrieval, not a claim the entire repository has been
memorized by model weights. Non-Python assets, other repos, nested
definitions and private remote resources are not indexed.

```sh
python -m vanthex_algorithm.runtime.source_index --repo . dijkstra
# Tool policy with explicit read-only source lookup:
python -m vanthex_algorithm.runtime.tool_policy --base /path/to/run004/checkpoint --embodied-bundle weights/embodied-v05 --policy-bundle weights/tool-policy-v06 --source-repo . --ask "source: dijkstra"
```

Original v0.6 tool policy is pinned to run-004. Do not load it with a
different base index hash. An optional distinct policy base path requires
a matching retrained policy; the embodied checkpoint retains its own
original hash. No physical device or external account access has been
added.

## Reproduction

```sh
python -m pip install -e ".[torch,weights,dev]"
python tools/train_base_v07.py --base /path/to/run004/checkpoint --out /path/to/v07 --steps 72
python tools/train_base_v08.py --base /path/to/v07 --out /path/to/v08 --steps 64
python -m pytest -q
```

Large checkpoints are stored separately. The public metadata includes
the index hash, checksums, training examples, test prompts and full
reports. Original weights are never overwritten.

## Actual recorded results

- v0.7: 72 updates, 714 target byte tokens, 192,212,990 exported FP16
  parameter values changed; loss 5.6694 -> 3.6273, correct preference 12/22
  unchanged. All four greedy generation probes failed exactly.
- v0.8: 64 updates with batches of three, 168 distinct examples, 1,424
  target byte tokens, 199,794,495 FP16 values changed; loss 3.8156 -> 2.9906
  on its own 20-question held-out split, correct preference 11/20 -> 12/20.
  All four greedy probes again failed exactly. Do not treat this as a
  deployable general-purpose chat model.
- Local source catalog: 128 Python files, 922 indexed symbols.
- Repository test suite: 510 passed, one skipped.

## v0.8 policy compatibility

The v0.6 tool policy was warm-started on the v0.8 native hidden features,
with a fresh copy of the corresponding native projection and 240 actual
optimizer updates. The original 49-task suite is a regression suite,
not an independent new benchmark. Correct tool/status/output matches
went from 44/49 before adaptation to 47/49 after; feedback classification
was 49/49. Additional smoke: 14/15; exact source lookup returned the
actual dijkstra definition. Native-only output projection remains weak
(0/15; native + low-rank 1/15), meaning the complete routing policy and
lexical branch remain necessary. The original embodied system still uses
run-004; the new v0.8 policy uses a separate v0.8 base and therefore
requires both checkpoints in memory. The physical device and external
service limitations are unchanged.

```sh
python tools/train_tool_policy.py --base /path/to/run004/checkpoint --embodied weights/embodied-v05 --policy-base /path/to/v08 --warm-start weights/tool-policy-v06/policy.safetensors --out weights/tool-policy-v08
python tools/evaluate_tool_policy.py --base /path/to/run004/checkpoint --embodied weights/embodied-v05 --policy-base /path/to/v08 --bundle weights/tool-policy-v08 --source-repo .
python -m vanthex_algorithm.runtime.tool_policy --base /path/to/run004/checkpoint --embodied-bundle weights/embodied-v05 --policy-base /path/to/v08 --policy-bundle weights/tool-policy-v08 --source-repo . --ask "A 到 E 的距离乘以 4"
```
