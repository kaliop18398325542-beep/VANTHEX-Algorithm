# VANTHEX v0.11 — observed GPU training results

## Observed outcome

The notebook's persisted cell outputs were read after reconnection. Training resumed v0.10, finished 1,200 optimizer updates on NVIDIA Tesla T4 in 456.5 s of update loop, and saved/reloaded the FP16 checkpoint. Total elapsed reported time was 513.4323 s. 206,059,115 FP16 parameter values changed; 129,813 supervised target tokens and 6,793 distinct sampled training question strings were processed. Dataset: 13,754 authored/procedural QA samples and 3,399 causal passages.

Independent holdout (80 questions; no exact training question overlap):

| Category | Exact before | Exact after | Preference before | Preference after |
|---|---:|---:|---:|---:|
| Math | 0/20 | 0/20 | 11/20 | 8/20 |
| Code | 0/20 | 0/20 | 8/20 | 15/20 |
| Language | 0/20 | 0/20 | 11/20 | 13/20 |
| Tool intent | 0/20 | 2/20 | 10/20 | 13/20 |

Macro exact accuracy: 0% to 2.5%; target 80% NOT met. Choice preference: 40/80 to 49/80, not free-generation accuracy. Correct-answer cross entropy 3.392230609922887 to 1.819108570810237. Real guarded tool execution: 0/12, no credit for invalid/unexecuted tool names.

## Export and recovery status

The notebook confirmed 36 batches, 591810560 archive bytes, archive SHA256 `6fbe946624b085058e23fb29b73c6162a0fa13809157deff0a150a9b0fffdb02`. Reassembly and checkpoint verification succeeded. Restored index SHA256 `a7e50de352f46a99e76c1242e62cb9fee588d95d2f0aa5bb6a34c051336ccc8a`.

When reconnecting, Colab reported **Runtime disconnected / No active sessions**. The persisted notebook output demonstrates successful training and temporary export, but the v0.11 binary is not verified in durable storage; no v0.10/v0.11 folder was found on the connected original Drive. The verified v0.9 checkpoint remains available. Do not imply recovery or persistent publication of v0.11; do not overwrite v0.9. Before repeating GPU work, validate a persistent checkpoint transfer route. Replay is a new run and may not reproduce the previous index hash bit-for-bit.

Code: `tools/train_base_v11_gpu.py`, `tools/export_checkpoint_batches.py`, `tools/evaluate_v11_tool_execution.py`.
