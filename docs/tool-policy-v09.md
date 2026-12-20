# v0.9 experimental tool policy

240 supervised optimizer updates, 45,266 trainable parameters, 459 real local execution traces. Warm-started from v0.8. The new v0.9 base is frozen. Held-out action accuracy moved from 47/49 to 46/49, despite lower classification loss; additional smoke cases 14/15. Native-only 0/15, native plus low-rank 1/15, full policy 14/15. Retain v0.8 as the recommended validated runtime; v0.9 is experimental. No hardware grants, no external model, no real network tools. Exact source and embodied checkpoints are pinned in config.json.
