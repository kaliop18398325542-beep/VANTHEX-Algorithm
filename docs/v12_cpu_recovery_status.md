# v0.12 CPU recovery checkpoint (observed status)

This is a **separate recovery branch from verified v0.9**, not a continuation of the unavailable v0.11 GPU binary. The source index SHA256 is `53f870afe6783588feed8cb0a3d8c03826aedd5c0b2c6c15e6982c5bddc0ff60`.

Actual full-model CPU training: 20 optimizer updates in 240.7 seconds (time-limited), 1,225 supervised target tokens. Source and exported tensors were compared independently: 294,819,840 finite FP16 parameter values, 200,888,040 changed. Checkpoint index SHA256: `bceac6ab8e1271cb307318a4a87142a437cbdc24044981db07bbeeafad13fd64`.

Dataset: 13,754 authored/procedural QA examples, 3,399 causal passages, 20 newly authored holdout questions with five per domain. The before-test result was 0/20 exact, 14/20 paired preference, correct-answer CE 3.2948579042012454. Reloaded evaluation finished: 0/20 exact, 9/20 paired preference, correct-answer CE 3.6647920462921375. The 8 previously observed regression cases scored 0 exact, 3 preference. Accuracy target was not met; validation regressed versus v0.9. Keep as an experimental recovery checkpoint, not a promoted model. Full output: [v12_cpu_recovery_final_report.json](v12_cpu_recovery_final_report.json).

All seven Safetensors shards and 11 supporting files have been uploaded as a separate version to the user's connected Google Drive; every file's remote SHA-256 matched local bytes. A separate `SHA256SUMS.weights-and-config`, full `training_report.json`, and final `SHA256SUMS` were also uploaded and hash-verified. Original v0.9 remains unchanged. No public weight publication or replacement with another model occurred. Training source: `tools/train_base_v12_recovery.py`. No actual multimodal or tool execution success claimed.
