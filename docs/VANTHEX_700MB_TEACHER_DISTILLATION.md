# VANTHEX 700MB teacher-guided initialization and distillation

Status: implementation plan; no teacher weights have been downloaded and no student has been trained.

## Teacher candidate

Use `Qwen/Qwen2.5-0.5B-Instruct` as the first *teacher candidate*, subject to a final license and model-revision audit before redistribution. Its published model card identifies Apache-2.0 licensing, 0.49B parameters, multilingual support including Chinese and English, and an instruction-tuned causal-LM training stage.

The teacher is not a drop-in weight source for the current VANTHEX student. Qwen2.5 uses RoPE, SwiGLU, RMSNorm, grouped-query attention and tied embeddings; the current VANTHEX profile uses learned absolute position embeddings, ReLU feed-forward layers, LayerNorm, a different attention layout and an untied output projection. Tensor names and shapes therefore do not match. Blindly copying tensors would produce invalid or semantically broken weights.

## Safe transfer strategy

1. Pin the teacher repository revision and record its model card, license, tokenizer files and SHA-256 checksums.
2. Keep the teacher tokenizer for teacher inference only. Do not reinterpret teacher token IDs as VANTHEX token IDs.
3. Build a curated prompt corpus covering Chinese/English conversation, explanations, arithmetic, code, structured outputs and reasoning demonstrations. Generate teacher responses with deterministic decoding settings and preserve prompt/response provenance.
4. Train the VANTHEX student with its own tokenizer using next-token supervised learning on the generated text. This is sequence-level knowledge distillation; it transfers behavior through text, not direct tensor copying.
5. Add a separate instruction-tuning phase using reviewed prompt/response pairs. Filter unsafe, low-quality, duplicated and self-contradictory outputs.
6. Evaluate held-out perplexity, instruction following, Chinese/English quality, arithmetic, code execution tests and refusal behavior. Keep the best checkpoint by validation metrics.
7. Export the final student parameters to sharded FP16 Safetensors, then verify every tensor name, shape, shard checksum and total byte count.

## Current student profile

The existing 700MB target is 346,234,368 parameters and 692,468,736 FP16 parameter bytes (about 692.5 decimal MB). This is parameter storage only; optimizer state, activations, KV cache and runtime workspace require additional memory.

The current `weight_init.py` creates reproducible random initialization with LayerNorm scale set to one and biases set to zero. Its metadata correctly says `trained=false`. It does not create language knowledge. Do not label this checkpoint as pretrained or intelligent.

## Teacher weight classification output

The pinned teacher audit now classifies each discovered tensor by functional role:
- `token_embeddings`: token embedding table.
- `attention`: Q/K/V/O projections and attention tensors.
- `feed_forward`: gate/up/down projections and MLP tensors.
- `normalization`: RMSNorm and other normalization tensors.
- `position_encoding`: rotary or explicit position tensors.
- `language_model_head`: output projection / LM head.
- `bias` and `other`: remaining tensors.

The generated `teacher_weight_audit.json` includes per-tensor names, shapes, dtypes, shard names, categories, and per-category tensor/parameter totals. This is a metadata classification, not a claim that the teacher tensors have been imported into the VANTHEX student.

## Repository weight status

No teacher binary is currently present in this Git repository. The audit command downloads the pinned snapshot to the machine where it is executed; it does not upload multi-hundred-megabyte shards through the GitHub text Contents API. The current connected-server inventory is empty, so this session cannot execute the download on the user's private server or transfer the resulting files into Git LFS. Keep model binaries out of ordinary Git commits; after the user connects a machine with Git LFS configured, the downloaded snapshot can be staged there, subject to the model license and repository storage limits. The audit JSON and checksums can be committed independently.

## Compute and delivery constraints

The full student must be trained through the PyTorch backend on a machine with enough accelerator memory or a properly implemented sharded/optimizer-offload strategy. The existing tiny CPU tests establish code behavior only; they do not demonstrate that the 346M-parameter profile has been trained. Do not commit model binaries through the GitHub Contents API. Store large checkpoints in an approved model registry, object store or Git LFS, and publish checksums plus a manifest in this repository.

## Acceptance criteria

- Teacher revision, license and tokenizer are recorded.
- Distillation corpus has provenance and a held-out split with no prompt/response leakage.
- Student training loss decreases and validation metrics improve over the random-initialized baseline.
- The exported checkpoint passes the VANTHEX Safetensors layout and checksum validators.
- A clean process can load the checkpoint and produce repeatable, non-empty outputs.
- Report exact hardware, training tokens, steps, wall-clock time, peak memory and evaluation results.

Until those criteria are met, status remains **teacher selected / student not yet distilled**.


## Implemented teacher corpus generator

The repository now includes `training/teacher_corpus.py` and the `vanthex-distill-generate` CLI. It requires an immutable 40-character Hugging Face commit SHA, loads the teacher with `trust_remote_code=false`, generates samples across six categories, deduplicates normalized responses, writes atomically to JSONL, and records model/revision/tokenizer/generation provenance plus per-record SHA-256. `verify_teacher_corpus` checks schema, hashes, duplicate responses and consistent teacher identity/revision. Install the optional dependencies with `pip install -e '.[teacher]'`.

Example (replace the placeholder with an audited commit SHA):

```bash
vanthex-distill-generate --output data/teacher-corpus.jsonl --revision <40-character-commit-sha> --samples-per-category 100 --max-new-tokens 384
```

The generator has not been run against the remote teacher in CI; tests validate schema, integrity, revision pinning and corruption handling without downloading model weights. The corpus contains teacher text, not student-ready token IDs. A student-tokenizer training stage is still pending, including the required resolution of the current 259-token ByteTokenizer versus 32,768-token student profile mismatch.


## Implemented student tokenizer alignment

Added `training/student_tokenizer.py`. It trains a VANTHEX-owned BPE tokenizer from the teacher JSONL prompt/response text using ByteLevel pre-tokenization, preserving complete UTF-8 byte coverage. It does not reuse teacher token IDs. The trainer requires the resulting vocabulary size to match the requested student profile exactly (32,768 by default); if the corpus cannot support that many entries, it fails rather than silently creating an incompatible embedding table. The saved tokenizer manifest records the vocabulary size, special-token IDs, training corpus paths and tokenizer JSON SHA-256.

Install the optional tokenizer dependency with `pip install -e '.[teacher]'`. Example:

```bash
vanthex-tokenizer-train --corpus data/teacher-corpus.jsonl --output artifacts/student-tokenizer --vocabulary-size 32768
```

The 259-ID ByteTokenizer remains available for small reference experiments, but it must not be used with the 32,768-row student embedding table. The tokenizer implementation and tests are in place; a real 32K tokenizer has not yet been trained because no teacher corpus has been generated in this environment.


## Pinned teacher weight download and tensor audit

Added `training/teacher_weights.py` and the `vanthex-teacher-inspect` CLI. The default teacher revision is pinned to `2b01de6d1108f9b2b5e46a726aa678a359b6c03b`. The command downloads the actual Safetensors shards and tokenizer/config files, inspects tensor keys, shapes and dtypes without materializing tensor payloads, verifies the index key set, computes per-shard SHA-256, and writes `teacher_weight_audit.json`.

Run on a machine with network access and enough disk space:

```bash
pip install -e '.[teacher]'
vanthex-teacher-inspect --output artifacts/qwen-teacher --revision 2b01de6d1108f9b2b5e46a726aa678a359b6c03b
```

The current environment has no connected user server/device, so the model binaries have **not** been downloaded here. The download/audit command is committed for execution on the user's machine. The audit intentionally refuses automatic weight transplantation: the pinned teacher config reports hidden size 896, 24 layers, 14 query heads / 2 KV heads, vocabulary 151,936, RoPE, RMSNorm, SiLU and tied embeddings; the VANTHEX student profile is 1,280 wide, 15 layers, 20-head MHA, 32,768 vocabulary, learned absolute positions, LayerNorm, ReLU and untied output projection. This is a global architecture mismatch, not a simple tensor rename. Transfer the teacher's learned behavior through text-level distillation instead.
