# VANTHEX AI Algorithm Core — Architecture v0.1

## Mission

VANTHEX-Algorithm is evolving from a general-purpose algorithm library into a model-agnostic algorithm foundation for AI training and runtime. It must provide reusable, testable algorithms and explicit contracts for perception, learning, memory, reasoning, planning, decisions, tool orchestration, and compute/runtime coordination.

This repository is not itself a pretrained AI model. It does not create language understanding merely by registering algorithms. A trained model still requires model architecture, datasets, an optimizer/training loop, compute backends, evaluation, and deployment packaging. This project supplies algorithmic components and integration contracts for those systems.

## Architectural rules

1. Algorithm first, framework second. Each component must have a defined problem, mathematical/operational contract, input/output schema, complexity notes, failure modes, tests, and benchmark where meaningful.
2. Model agnostic. Do not bind the core to one LLM, model family, accelerator, or provider.
3. Explicit data flow. Modules exchange typed data/artifacts; no hidden global state or implicit cross-module mutation.
4. Capability-based composition. A planner selects algorithms by declared capabilities and validated input requirements, not by hard-coded vendor names.
5. Learning is measurable. Parameter updates must identify training signals, objective, optimizer/state, reproducibility controls, and evaluation criteria. Do not call static heuristics learning.
6. Safe tool boundary. Tool discovery and planning are separate from execution. External calls require an adapter, explicit permissions, timeouts, resource limits, and auditable results. The algorithm core must not silently execute arbitrary commands.
7. Evidence labels. Distinguish DISCOVERED, DESIGNED, IMPLEMENTED, UNIT_TESTED, BENCHMARKED, and INTEGRATED. Never promote a component based on documentation alone.
8. Domain separation. Audio, vision/video, spatial, model training, memory/retrieval, reasoning/planning, tool integration, and server/runtime are distinct domains with shared contracts. The audio package currently provides a radix-2 one-sided STFT and triangular HTK Mel filterbanks; it does not yet provide VAD, ASR, speaker diarization, source separation, or spatial audio.

## Target subsystem map

| Subsystem | Responsibilities | Initial algorithm families |
|---|---|---|
| Training & optimization | data batching/sampling, loss, gradients, optimizer updates, schedules, regularization, evaluation | SGD, Momentum, Adam/AdamW, gradient clipping, learning-rate schedules, cross-entropy |
| Audio perception | framing, feature extraction, speech activity, recognition interfaces, speaker/event features | STFT and HTK Mel filterbanks implemented as dependency-free DSP primitives; VAD, CTC/sequence decoding and streaming segmentation remain planned |
| Vision & video | image features, detection, tracking, temporal aggregation | convolution/attention primitives, NMS, Kalman filtering, temporal windows |
| Spatial perception | 3D indexing, point clouds, geometry, localization, mapping, spatial relations | KD-tree, R-tree, Octree, voxel grids, ICP, RANSAC, occupancy grids, SLAM components |
| Memory & knowledge | episodic/semantic memory, retrieval, consolidation, decay, graph relations | BM25, vector retrieval adapters, graph traversal, deduplication, recency/relevance ranking |
| Reasoning & decision | evidence aggregation, uncertainty, constraints, multi-objective selection | calibrated scoring, Bayesian updates, Pareto optimization, search/planning |
| Planning & orchestration | task decomposition, dependencies, algorithm selection and composition | DAG planning, cost-aware planning, policy selection |
| Tool & server runtime | capability discovery, resource-aware scheduling, retries, isolation and observability | existing integration/server primitives including VXF |

The table is a target map, not a claim that every listed algorithm is already implemented.

## Shared execution contract

The first implementation milestone introduces:
- AlgorithmSpec: stable identifier, version, domain, declared capabilities, and determinism metadata.
- AlgorithmInput: task-scoped input payload plus metadata.
- AlgorithmOutput: result payload plus diagnostics.
- Algorithm protocol: a synchronous, side-effect-bounded run contract.
- AlgorithmRegistry: explicit registration and lookup; no implicit imports, code loading, or execution.

This registry is a catalog/dispatch foundation. It is not a workflow engine, model trainer, plugin sandbox, or autonomous agent.

## Training architecture boundary

Training is being introduced in separately testable layers. The current branch contains MSE/cross-entropy losses, vector SGD/AdamW, optimizer state, global-norm clipping, and a minimal dependency-free reverse-mode autodiff prototype. The autodiff engine supports flat row-major tensors, scalar broadcasting, elementwise arithmetic, sum/mean, ReLU, exp/log, rank-2 matrix multiplication, graph traversal, and central finite-difference checks. Broadcasting is scalar-only; this is not a production tensor framework and has no GPU kernels, convolution, attention, mixed precision, distributed execution, or compiler. Remaining layers:
1. Dataset and sample contracts (provenance, split, labels, transformations).
2. Model adapter contract (forward pass and parameter access delegated to a backend).
3. Loss functions, reverse-mode automatic differentiation, and gradient/update algorithms.
4. Validation, gradient accumulation, learning-rate schedules, early stopping, and evaluation gates.
5. Backend adapters, performance profiling, and larger-scale reproducibility tests.
6. Evaluation gates for quality, robustness, leakage, and regression.

The current training increment also adds a deterministic MiniBatchSampler (seed plus epoch, drop-last option, serializable sampler state), an optimizer-connected TrainingLoop, and JSON-compatible checkpoint helpers. The loop accepts caller-owned parameter Tensors and a caller-provided scalar loss function, runs reverse-mode backpropagation, computes a global gradient norm, optionally clips across all parameters, and applies SGD or AdamW updates. Checkpoints include model parameter values/shapes, optimizer state, step count, and optional sampler state; restore validates compatibility before mutating live parameters. The caller still owns the model forward pass and dataset storage; this is a small reference loop, not a production data loader or framework trainer. GPU/accelerator execution belongs behind optional backend adapters; it must not become a mandatory dependency of the base package.

## Spatial architecture boundary

Spatial algorithms are a first-class subsystem under `vanthex_algorithm.spatial`. The current branch implements a balanced exact 3D KD-tree, deterministic centroid voxel downsampling, a sparse log-odds occupancy grid, and validated SE(3) rigid transforms. Transforms use right-handed 3D frames, column vectors, and p_target = R_target_source p_source + t_target_source; composition applies the argument first and rejects mismatched frame labels. Translation units are caller-defined and must be consistent. ICP, RANSAC, NDT, TSDF/ESDF, localization, and SLAM are not yet implemented. ICP, RANSAC, NDT, TSDF/ESDF, localization, and SLAM are not yet implemented. Separate:
- spatial indexing (KD-tree/R-tree/Octree),
- point-cloud filtering and registration (voxelization, ICP, RANSAC, NDT),
- geometric primitives and validated SO(3)/SE(3) transforms,
- mapping (occupancy/TSDF/ESDF),
- localization and SLAM composition,
- scene and relation representations,
- collision checking and path planning.

Existing spatial prototypes from prior branches or research notes must be inspected and reconciled before copying or counting them. Do not assume the current source tree contains them.

## Delivery sequence

- M0 — Foundation: shared contracts, explicit registry, tests, architecture document.
- M1 — Inventory and correctness: reconcile source tree, registry, tests, and research candidates; fix count/status drift.
- M2 — Training core: backend-independent loss/optimizer primitives, minimal reverse-mode autodiff, and deterministic gradient checks.
- M3 — Spatial core: promote audited spatial prototypes into a first-class package and test against reference implementations.
- M4 — Audio and vision: implement low-level, testable signal/image primitives; keep pretrained-model adapters separate.
- M5 — Memory/reasoning/planning: connect retrieval, memory policies, uncertainty, planning, and decision contracts.
- M6 — Tool/runtime orchestration: permissioned adapters, capability matching, execution feedback, and resource-aware scheduling.
- M7 — End-to-end evaluation: representative tasks, ablations, reproducible benchmarks, safety and failure testing.

## Non-goals for this milestone

- No claim of consciousness or human-like understanding.
- No arbitrary autonomous shell/server control.
- No forced adoption of every researched algorithm.
- No model training claim until a real dataset, model backend, training loop, and evaluation run exist.
- No merging, release, or deployment as part of this branch.
