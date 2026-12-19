# Multi-domain Fusion v0.1

## Purpose

The fusion core provides a common decision layer for heterogeneous algorithm
outputs. It does **not** ingest or understand raw pixels, waveforms, point
clouds, token streams, or model weights. Domain algorithms remain responsible
for modality-specific inference and must emit calibrated, documented signals.

## Pipeline

```text
raw domain input
  -> domain algorithm / adapter
  -> calibrated feature + confidence + provenance
  -> normalization by FeatureSpec
  -> confidence-weighted fusion
  -> candidate ranking + coverage
  -> downstream policy / action
  -> measured outcome and explicit feedback
  -> optional weight adaptation
```

## Initial domain adapters (planned integration contracts)

| Domain | Candidate signal examples | Candidate algorithms (not bundled here) |
|---|---|---|
| Spatial | localization error, map consistency, path cost, obstacle risk | SLAM, ESKF/UKF, ICP, occupancy mapping, A*/D* Lite |
| Perception | detection confidence, tracking stability, depth uncertainty | DETR-family, SAM 2, ByteTrack, depth estimation |
| Audio | ASR confidence, source-direction error, speech quality | Whisper/FunASR, VAD, GCC-PHAT, MVDR |
| Video | track continuity, action confidence, temporal consistency | VideoMAE, SlowFast, CoTracker, SAM 2 |
| AI/retrieval | calibrated relevance, reranker score, inference confidence | BM25, embedding retrieval, reranking, model routing |
| Server | normalized latency, queue pressure, error rate, availability | VXF, EWMA, load balancing, rate limiting |

These are integration targets, not claims that the listed third-party algorithms
have been copied, independently reproduced, or integrated.

## Scoring contract

Each `FeatureSpec` defines a stable feature name, source modality, calibration
range, and direction. Values are clamped to [0, 1] after min-max scaling.
Lower-is-better features retain the scaled value; higher-is-better features
invert it. Each `Signal` supplies a candidate ID, feature value, and confidence
in [0, 1].

For candidate (c), feature (i), normalized cost (x_{ci}), configured
weight (w_i), and confidence (q_{ci}):

`score(c) = sum(x_ci * w_i * q_ci) / sum(w_i * q_ci)`

Lower scores rank first. Coverage is the sum of observed effective weights
divided by the total configured weight. Missing features are not imputed;
they lower coverage. Safety-critical callers must enforce an explicit minimum
coverage and independent hard constraints before acting.

## Adaptation and safety

- Weight adaptation is explicit and driven by caller-supplied non-negative
  pressure values. It is not autonomous learning and does not infer causality.
- Raw features must be calibrated to comparable ranges before fusion.
- Confidence values must be calibrated; arbitrary model logits are not
  probabilities and must not be passed as confidence without calibration.
- Do not fuse incompatible objectives (e.g. perceptual quality and monetary
  cost) without an explicit policy and documented conversion.
- Hard safety constraints, authorization, privacy checks, and emergency stops
  remain outside the weighted score and cannot be overridden by it.
- Every production adapter should carry timestamp, source/model version,
  coordinate frame or sampling context, and provenance in its integration
  envelope. The v0.1 scalar API intentionally leaves envelope transport to
  adapters.

## Spatial mapping implementation

The experimental `spatial` package now includes a bounded 2-D occupancy grid
with world/grid coordinate conversion, Bresenham ray traversal, clamped
log-odds hit/miss updates, probability queries, and mean path occupancy risk.
The `path_risk_signals` adapter converts candidate paths into normalized
spatial signals that can be ranked by `MultiDomainFusion`.

This is a grid-mapping primitive, not SLAM. It does not estimate robot pose,
calibrate sensors, synchronize timestamps, perform loop closure, or maintain
3-D geometry. The ray update assumes the supplied origin and endpoint already
share a calibrated 2-D world coordinate frame.

## 3-D point-cloud preprocessing implementation

The experimental `spatial` package includes a dependency-free voxel-grid
downsampler. It assigns points to deterministic integer voxel keys using
floor-based indexing (including negative coordinates), then emits one centroid
per occupied voxel in lexicographic key order. A configurable origin defines
the voxel grid alignment.

This is a preprocessing primitive only. It does not estimate poses, align
scans, find correspondences, estimate rigid transforms, or implement ICP.
All points are assumed to already share one Cartesian coordinate frame.

## 3-D point-cloud registration implementation

The `KDTree3D` index supports exact nearest-neighbour queries with deterministic input-index tie-breaking. It is immutable after construction and can be reused when querying a fixed target cloud. The implementation is dependency-free and optimized for repeated static-cloud queries; it is not a GPU or approximate-neighbour search system.

The experimental spatial package now provides an exact nearest-neighbour query backed by a deterministic balanced 3-D KD-tree, plus a point-to-point ICP baseline. The target KD-tree is built once and reused across ICP iterations, avoiding a full target-cloud scan for every correspondence query. ICP estimates a rigid rotation and translation mapping the source cloud into the target frame using centroid-based quaternion fitting and iterative nearest-neighbour correspondences. It reports final RMSE, correspondence fitness, iteration count, and transformed points; an optional maximum correspondence distance rejects distant matches.

This is a local registration baseline, not a complete SLAM system. KD-tree queries are exact and typically reduce search work for spatially distributed clouds, though worst-case query complexity remains linear. There is no robust outlier loss, point-to-plane objective, normal estimation, multi-scale registration, loop closure, pose graph, or global initialization. ICP can converge to a local minimum and requires a reasonable initial alignment. Inputs must share Cartesian units, and the estimated transform maps source coordinates into target coordinates.

## 3-D spatial perception and scene representation

The spatial package now includes a sparse probabilistic `OccupancyMap3D`. It
uses a configurable voxel size and log-odds updates; a sensor-origin-to-return
ray marks traversed voxels free and the return voxel occupied. A 3-D
Amanatides-Woo traversal handles rays across voxel boundaries. Occupied voxel
centres can be exported as a point set for downstream geometry or rendering.

The package also includes a time-aware `SpatialEntity` record containing
3-D position, dimensions, velocity, quaternion orientation, timestamp,
confidence, and semantic label. It supports constant-velocity position
prediction, Euclidean distance, axis-aligned bounding-box overlap, relative
position, and deterministic pairwise relation extraction.

These components provide a foundation for a 3-D world representation; they
do not themselves infer depth from ordinary RGB images, recognize objects,
estimate camera/robot pose, or produce a textured polygon mesh. Inputs must be
provided by calibrated RGB-D/depth cameras, LiDAR, stereo reconstruction, or
other upstream perception systems. Entity dimensions are currently treated
as axis-aligned for overlap checks; orientation is stored but not yet applied
to oriented-box geometry. Time synchronization, sensor extrinsics, dynamic
occupancy decay, loop closure, and map persistence remain future work.


## RGB-D image-to-3D reconstruction baseline

The new `depth_image_to_point_cloud` function back-projects a calibrated
pinhole-camera depth image into camera-frame XYZ coordinates using
`fx/fy/cx/cy`, a configurable depth-unit scale, depth limits, and pixel
stride. Invalid and out-of-range depth samples are skipped. The
`transform_point_cloud` function applies a supplied affine 4x4 camera pose,
allowing multiple calibrated views to be expressed in one world frame before
map integration.

The `OccupancyMap3D.occupied_keys()` API exposes occupied voxel indices.
`voxel_surface_mesh` extracts the exposed quad faces of those voxels,
deduplicates vertices, and `TriangleMesh.to_obj()` serializes the result as
Wavefront OBJ. This creates a viewable block/voxel surface mesh from observed
depth geometry; it is not smooth surface reconstruction, texture mapping,
object recognition, or a learned monocular depth model.

A complete capture pipeline is therefore:
calibrated RGB-D/depth frame -> camera-frame point cloud -> calibrated
camera-to-world transform -> 3-D occupancy integration -> exposed voxel
surface mesh -> OBJ viewer. For ordinary RGB-only images, an upstream depth
estimator, stereo pair, multi-view reconstruction, or other geometric depth
source is still required. The core does not invent metric depth from pixels.


## Stereo depth and TSDF fusion baseline

The spatial package now includes a simple rectified-stereo block matcher,
`stereo_sad_disparity`, using local sum-of-absolute-differences (SAD)
matching, plus `disparity_to_depth`, which converts disparity to metric depth
using the calibrated pinhole relation Z = fx * baseline / disparity.
Inputs must be rectified grayscale images with matching dimensions, known
intrinsics and baseline. This is an educational CPU baseline; it is not
Semi-Global Matching, learned stereo, or a complete camera calibration stack.

The sparse `TSDFVolume` integrates posed depth returns by sampling a truncated
signed-distance band along each sensor ray and maintaining a weighted running
mean per voxel. Its `surface_points` method exposes observed voxel centres
near the zero-distance surface. These points can be passed to downstream
surface extraction or visualization.

The TSDF baseline does not yet implement color integration, projective
frustum weighting, camera tracking, loop closure, pose graph optimization,
mesh extraction by Marching Cubes, or memory-bounded spatial hashing. The
existing voxel-boundary OBJ exporter remains a blocky occupancy surface, not
a smooth TSDF mesh. For RGB-only input, a learned monocular depth estimator
or multi-view geometric reconstruction remains an upstream requirement.

## Audio processing implementation

The experimental `audio` package includes a dependency-free short-time energy
VAD baseline. It computes frame RMS, supports overlapping frames, includes a
partial final frame, and applies a configurable hangover. The
`speech_activity_signal` adapter converts the fraction of speech-classified
frames into a fusion signal.

This is an interpretable energy-threshold baseline only. It is not ASR,
speaker diarization, source separation, beamforming, or a noise-robust neural
VAD. Inputs must be normalized mono PCM floats in [-1, 1].

## Vision/video detection implementation

The experimental `vision` package includes continuous-coordinate bounding-box
IoU, deterministic greedy non-maximum suppression, score filtering, and
class-aware or class-agnostic suppression. Its adapter exposes retained
detection scores as fusion signals.

This is detection post-processing for image/video frames, not an object
detector, temporal tracker, video encoder, or action-recognition model.
Detection quality still depends on the upstream detector and its calibration.

## Video tracking implementation

The experimental `vision` package now includes an online IoU association baseline.
It predicts each track box with a constant-velocity model, performs deterministic
greedy class-aware IoU matching, retains temporarily missed tracks for a bounded
number of frames, and supports a configurable minimum-hit confirmation view.

A second baseline, KalmanIoUTracker, adds four independent constant-velocity
Kalman filters over center-x, center-y, width, and height. It supports elapsed
frame-time units, process/measurement variance configuration, greedy class-aware
IoU association, bounded lost-track retention, and minimum-hit confirmation.

This remains a compact baseline: it does not implement ByteTrack's high/low
confidence association, DeepSORT appearance embeddings, Hungarian global
assignment, re-identification, camera-motion compensation, or a production
multi-object tracking pipeline. It assumes detections are ordered by frame and
does not estimate camera motion.


## Unified VANTHEX orchestration core

The new `VANTHEXEngine` provides one entry point for coordinating algorithm
families without flattening their distinct mathematical implementations.
Algorithms are registered as `AlgorithmSpec` stages with a domain label,
input/output keys, explicit dependencies, and a handler. A run builds a
deterministic dependency plan, executes selected stages and their prerequisites,
and exposes successful outputs to downstream stages through a read-only
context. A failed stage is reported; its dependent stages are skipped while
independent stages may continue. Required stages and optional fail-fast mode
can stop subsequent execution.

The engine can optionally invoke the existing `MultiDomainFusion` on calibrated
`Signal` records and filter ranked candidates by minimum feature coverage.
Raw image tensors, waveforms, point clouds, server telemetry and model outputs
are not directly averaged together. Each domain algorithm must first produce
a documented output or calibrated decision signal. Safety constraints,
authorization, privacy, and actuation remain separate hard gates.

This is the integration backbone, not a claim that every algorithm in the
repository has already been wired into one end-to-end runtime. Existing
algorithms remain independently testable modules; domain adapters must be
registered with explicit data contracts before they can participate in a
specific pipeline. The engine is synchronous and in-process in this version;
it does not yet provide async scheduling, process isolation, distributed
execution, persistence, cancellation, or automatic model loading.

## Current implementation status

Implemented in this branch: scalar feature specification, normalization,
confidence-weighted candidate ranking, coverage reporting, deterministic tie
breaking, input validation, and explicit multiplicative weight adaptation.

Not implemented: raw sensor processing beyond 2-D/3-D occupancy ray integration, voxel point-cloud preprocessing, KD-tree/ICP registration baseline, and energy VAD; ICP/SLAM, learned modality-specific models, advanced temporal tracking, timestamp
synchronization, coordinate transforms, temporal fusion, uncertainty covariance
propagation, distributed state, online policy learning, or production actuation.

VXF remains a separate server scheduler. A server adapter can expose its
telemetry as signals; VXF is not silently replaced by this generic scorer.
