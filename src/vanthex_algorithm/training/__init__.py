"""Training primitives, autodiff tensors, layers, weights and checkpoints."""
from .tensor import Tensor
from .nn import (
    Embedding, LayerNorm, Linear, MultiHeadSelfAttention, SelfAttention, TokenEmbedding,
    TransformerBlock, train_step,
)
from .causal import CausalSelfAttention
from .cache import (
    SequenceKVCache, PagedSequenceKVCache, BatchPagedSequenceKVCacheView,
)
from .batch_cache import BatchPagedKVCache
from .batch import SequenceBatch, DecodeBatch
from .scheduler import ContinuousBatchScheduler
from .weights import (
    ParameterRegistry, he_normal, he_uniform, normal, ones, uniform,
    xavier_normal, xavier_uniform, zeros,
)
from .checkpoint import load_weights, save_weights
from .starter import load_starter_model, relu_model
from .multimodal import MultimodalFoundation, load_multimodal_foundation
from .multimodal_transformer import MultimodalTransformerFusion
from .multimodal_sequence import (MultimodalSequenceFoundation, create_multimodal_sequence_foundation, multimodal_sequence_parameter_registry)
from .sequence import (
    SequenceFoundation, evaluate, sequence_parameter_registry,
    token_cross_entropy, train_epoch,
)
from .tokenizer import ByteTokenizer
from .tokenizer_protocol import TokenizerProtocol
from .profiles import BASE_PROFILE, MODEL_700MB_PROFILE, MODEL_PROFILES, get_model_profile
from .generation import autoregressive_generate
from .factory import create_sequence_foundation
from .dataset import (
    SequenceDataset, SequenceSampler, iter_dataset_samples, iter_dataset_batches, split_text_corpus,
)
from .loop import (
    evaluate_sequence, load_sequence_checkpoint, save_sequence_checkpoint,
    train_sequence_epoch,
)
from .model_profile import (SequenceModelDimensions, estimated_weight_bytes, sequence_parameter_count)
from .base_model import (BASE_DIMENSIONS, BASE_INITIALIZATION_SEED, BASE_MODEL_NAME, BASE_MODEL_VERSION, base_model_report)
from .safetensors_io import (SafeTensorFile, save_safetensors_f16, save_safetensors_sharded_f16, verify_safetensors_sharded_f16)
from .parameter_layout import (ParameterSpec, sequence_parameter_layout, validate_safetensors_model_checkpoint, stream_safetensors_model_checkpoint)
from .torch_weight_backend import (TorchWeightStore, load_torch_safetensors_checkpoint, build_torch_sequence_foundation, train_torch_sequence_step)
from .torch_checkpoint import (save_torch_training_checkpoint, load_torch_training_checkpoint)
from .torch_trainer import TorchSequenceTrainer, train_torch_sequence_epoch, evaluate_torch_sequence_epoch
from .torch_inference import (TorchKVCache, new_torch_kv_cache, torch_forward_cached, torch_forward_cached_batch, generate_torch_sequence, generate_torch_batch)
from .torch_training import fit_torch_sequence
from .weight_init import generate_safetensors_model_weights
from .vanthex_model import VanthexModel, VanthexModelConfig
from .teacher_corpus import generate_teacher_corpus, verify_teacher_corpus
from .student_tokenizer import StudentBPETokenizer, train_student_tokenizer
from .teacher_weights import download_and_audit_teacher
from .train_text import train_text_corpus
from .memory_estimator import (SequenceMemoryEstimate, estimate_sequence_memory)
from .training_state import (
    load_optimizer_state, load_training_state, optimizer_state_dict,
    save_training_state,
)
from .core import (
    Adam, SGD, WarmupCosineScheduler, clip_grad_norm, cross_entropy_from_logits,
    linear_warmup_cosine, mean_squared_error, softmax,
)
from .multimodal_losses import (
    combine_multimodal_losses, cross_modal_contrastive_loss,
    feature_reconstruction_loss, temporal_smoothness_loss,
)
from .perception import (
    EncodedModality, encode_audio_frames, encode_spatial_entities,
    encode_video_tracks, encode_vision_detections, fuse_perception_features,
)
from .runtime import (RuntimeConfig, RuntimeOverloadedError, RuntimeSnapshot, RuntimeState, VANTHEXRuntime)
from .multimodal_training import (
    load_multimodal_checkpoint, save_multimodal_checkpoint,
    train_multimodal_contrastive_epoch, train_multimodal_contrastive_step,
)

from .autograd import Tensor as AutogradTensor, numerical_gradient
from .batching import MiniBatchSampler
from .core_checkpoint import create_training_checkpoint, restore_training_checkpoint
from .core_loop import StepMetrics, TrainingLoop
from .losses import cross_entropy_from_logits as autograd_cross_entropy_from_logits, mean_squared_error as autograd_mean_squared_error
from .optimizers import AdamW, AdamWState, SGD as AutogradSGD, clip_grad_norm as autograd_clip_grad_norm

__all__ = [
    "SequenceModelDimensions", "sequence_parameter_count", "estimated_weight_bytes",
    "BASE_DIMENSIONS", "BASE_INITIALIZATION_SEED", "BASE_MODEL_NAME", "BASE_MODEL_VERSION", "base_model_report",
    "VanthexModel", "VanthexModelConfig",
    "SafeTensorFile", "save_safetensors_f16", "save_safetensors_sharded_f16", "verify_safetensors_sharded_f16",
    "ParameterSpec", "sequence_parameter_layout", "validate_safetensors_model_checkpoint", "stream_safetensors_model_checkpoint",
    "TorchWeightStore", "load_torch_safetensors_checkpoint", "build_torch_sequence_foundation", "train_torch_sequence_step", "generate_safetensors_model_weights", "generate_teacher_corpus", "verify_teacher_corpus", "StudentBPETokenizer", "train_student_tokenizer", "download_and_audit_teacher",
    "save_torch_training_checkpoint", "load_torch_training_checkpoint", "TorchSequenceTrainer", "train_torch_sequence_epoch", "evaluate_torch_sequence_epoch", "TorchKVCache", "new_torch_kv_cache", "torch_forward_cached", "torch_forward_cached_batch", "generate_torch_sequence", "generate_torch_batch", "fit_torch_sequence", "train_text_corpus",
    "SequenceMemoryEstimate", "estimate_sequence_memory",
    "Tensor", "Linear", "Embedding", "LayerNorm", "SelfAttention", "MultiHeadSelfAttention",
    "CausalSelfAttention", "SequenceKVCache", "PagedSequenceKVCache",
    "BatchPagedSequenceKVCacheView", "BatchPagedKVCache", "SequenceBatch", "DecodeBatch", "ContinuousBatchScheduler", "TokenEmbedding", "TransformerBlock", "train_step",
    "ParameterRegistry", "zeros", "ones", "normal", "uniform",
    "xavier_uniform", "xavier_normal", "he_uniform", "he_normal",
    "save_weights", "load_weights", "load_starter_model", "relu_model",
    "MultimodalFoundation", "load_multimodal_foundation",
    "MultimodalTransformerFusion", "MultimodalSequenceFoundation",
    "create_multimodal_sequence_foundation", "multimodal_sequence_parameter_registry",
    "SequenceFoundation", "sequence_parameter_registry",
    "token_cross_entropy", "train_epoch", "evaluate",
    "ByteTokenizer", "TokenizerProtocol", "BASE_PROFILE", "MODEL_700MB_PROFILE", "MODEL_PROFILES", "get_model_profile", "autoregressive_generate", "create_sequence_foundation",
    "SequenceDataset", "SequenceSampler", "iter_dataset_samples", "iter_dataset_batches", "split_text_corpus",
    "train_sequence_epoch", "evaluate_sequence",
    "save_sequence_checkpoint", "load_sequence_checkpoint",
    "optimizer_state_dict", "load_optimizer_state",
    "save_training_state", "load_training_state",
    "Adam", "SGD", "WarmupCosineScheduler", "clip_grad_norm", "cross_entropy_from_logits",
    "linear_warmup_cosine", "mean_squared_error", "softmax",
    "combine_multimodal_losses", "cross_modal_contrastive_loss",
    "feature_reconstruction_loss", "temporal_smoothness_loss",
    "EncodedModality", "encode_audio_frames", "encode_spatial_entities",
    "encode_video_tracks", "encode_vision_detections", "fuse_perception_features",
    "load_multimodal_checkpoint", "save_multimodal_checkpoint",
    "train_multimodal_contrastive_epoch", "train_multimodal_contrastive_step",
    "RuntimeConfig", "RuntimeOverloadedError", "RuntimeSnapshot", "RuntimeState", "VANTHEXRuntime",
    "AutogradTensor", "numerical_gradient", "MiniBatchSampler",
    "create_training_checkpoint", "restore_training_checkpoint", "StepMetrics", "TrainingLoop",
    "autograd_cross_entropy_from_logits", "autograd_mean_squared_error",
    "AdamW", "AdamWState", "AutogradSGD", "autograd_clip_grad_norm",
]
