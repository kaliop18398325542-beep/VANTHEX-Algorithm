from .core.types import Candidate, Decision, Task
from .core.fusion import FeatureSpec, FusionResult, MultiDomainFusion, Signal
from .core.engine import AlgorithmSpec, AlgorithmExecution, EngineReport, VANTHEXEngine
from .core.pipelines import build_graph_engine
from .spatial import GridCell, OccupancyGrid2D, OccupancyMap3D, VoxelCell, SpatialEntity, pairwise_spatial_relations, path_risk_signals, Point3D, voxel_downsample, depth_image_to_point_cloud, transform_point_cloud, TriangleMesh, voxel_surface_mesh, stereo_sad_disparity, disparity_to_depth, TSDFVolume, nearest_neighbor, icp_point_to_point, KDTree3D
from .audio import AudioFrame, EnergyVAD, speech_activity_signal
from .vision import Detection, intersection_over_union, non_max_suppression, detection_signals, IoUTracker, Track, KalmanBoxFilter, KalmanIoUTracker
from .algorithms.ranking import rank_candidates, decide
from .algorithms.planning import topological_plan
from .algorithms.retrieval import BM25Index
from .algorithms.scoring import minmax_normalize, softmax
from .algorithms.optimization import pareto_front, gradient_descent, simulated_annealing
from .algorithms.adaptation import update_preference_weights
from .algorithms.search import breadth_first_search, dijkstra, a_star
from .algorithms.linear_algebra import matrix_multiply, solve_linear_system
from .algorithms.graph import depth_first_search, bellman_ford, floyd_warshall, UnionFind
from .integration import (
    RetryBudget, RetryPolicy, run_with_retry, GCRALimiter, TokenBucket,
    BreakerState, CircuitBreaker, IdempotencyConflict, IdempotencyStore,
)
from .server import (
    ConsistentHashRing, EWMASelector, LRUCache, PowerOfTwoChoices,
    RoundRobin, SmoothWeightedRoundRobin, VXFBalancer,
)
from .evaluation import EvaluationReport, FusionEvaluationEngine, MetricResult, MetricSpec
from .verifiers import VerificationResult, ExactMatchVerifier, NumericVerifier
from .rl import generalized_advantage_estimation, normalize_advantages, ppo_clipped_objective
from .orchestration import Rollout, VersionedRolloutQueue
from .training import (Adam, SGD, Tensor, RuntimeConfig, RuntimeOverloadedError, RuntimeSnapshot, RuntimeState, VANTHEXRuntime, clip_grad_norm, cross_entropy_from_logits, linear_warmup_cosine, mean_squared_error, VanthexModel, VanthexModelConfig, BASE_DIMENSIONS, TokenizerProtocol, get_model_profile, base_model_report)

__all__ = [
    "Candidate", "Decision", "Task", "AlgorithmSpec", "AlgorithmExecution", "EngineReport", "VANTHEXEngine", "OccupancyMap3D", "VoxelCell", "SpatialEntity", "pairwise_spatial_relations", "FeatureSpec", "FusionResult",
    "MultiDomainFusion", "Signal", "GridCell", "OccupancyGrid2D",
    "path_risk_signals", "Point3D", "voxel_downsample", "depth_image_to_point_cloud", "transform_point_cloud", "TriangleMesh", "voxel_surface_mesh", "stereo_sad_disparity", "disparity_to_depth", "TSDFVolume", "nearest_neighbor",
    "icp_point_to_point", "KDTree3D", "AudioFrame", "EnergyVAD", "speech_activity_signal",
    "Detection", "intersection_over_union", "non_max_suppression", "detection_signals", "IoUTracker", "Track", "KalmanBoxFilter", "KalmanIoUTracker",
    "rank_candidates", "decide", "topological_plan", "BM25Index",
    "minmax_normalize", "softmax", "pareto_front", "gradient_descent",
    "simulated_annealing", "update_preference_weights", "breadth_first_search",
    "dijkstra", "a_star", "matrix_multiply", "solve_linear_system",
    "depth_first_search", "bellman_ford", "floyd_warshall", "UnionFind",
    "RetryBudget", "RetryPolicy", "run_with_retry", "GCRALimiter", "TokenBucket",
    "BreakerState", "CircuitBreaker", "IdempotencyConflict", "IdempotencyStore",
    "ConsistentHashRing", "EWMASelector", "LRUCache", "PowerOfTwoChoices",
    "RoundRobin", "SmoothWeightedRoundRobin", "VXFBalancer",
    "EvaluationReport", "FusionEvaluationEngine", "MetricResult", "MetricSpec",
    "Adam", "SGD", "Tensor", "clip_grad_norm", "cross_entropy_from_logits",
    "linear_warmup_cosine", "mean_squared_error", "build_graph_engine",
    "VerificationResult", "ExactMatchVerifier", "NumericVerifier",
    "generalized_advantage_estimation", "normalize_advantages", "ppo_clipped_objective",
    "Rollout", "VersionedRolloutQueue",
    "RuntimeConfig", "RuntimeOverloadedError", "RuntimeSnapshot", "RuntimeState", "VANTHEXRuntime",
    "VanthexModel", "VanthexModelConfig", "BASE_DIMENSIONS", "TokenizerProtocol", "get_model_profile", "base_model_report",
]
__version__ = "0.8.0"
