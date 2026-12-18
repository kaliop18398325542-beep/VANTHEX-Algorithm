"""Typed perception-to-token adapters for the shared multimodal sequence model.

These deterministic CPU encoders bridge existing VANTHEX perception outputs
to 16-D feature tokens. They are feature engineering baselines, not learned
raw-image, waveform, or point-cloud neural encoders.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Sequence

from .multimodal import FEATURE_WIDTH
from .tensor import Tensor
from vanthex_algorithm.audio.vad import AudioFrame
from vanthex_algorithm.spatial.scene import SpatialEntity
from vanthex_algorithm.vision.nms import Detection
from vanthex_algorithm.vision.tracking import Track


@dataclass(frozen=True)
class EncodedModality:
    """A modality token sequence and its absolute timestamps in seconds."""
    features: Tensor
    timestamps: tuple[float, ...]

    def __post_init__(self):
        if self.features.ndim != 2 or self.features.shape[1] != FEATURE_WIDTH:
            raise ValueError(f"features must have shape [tokens, {FEATURE_WIDTH}]")
        if self.features.shape[0] == 0:
            raise ValueError("encoded modality must contain at least one token")
        if len(self.timestamps) != self.features.shape[0]:
            raise ValueError("timestamps must match encoded token count")
        if any(not math.isfinite(value) for value in self.timestamps):
            raise ValueError("timestamps must be finite seconds")
        if any(self.timestamps[i] > self.timestamps[i + 1]
               for i in range(len(self.timestamps) - 1)):
            raise ValueError("timestamps must be non-decreasing")


def _stable_code(value: str) -> float:
    digest = hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest()
    integer = int.from_bytes(digest, "big")
    return (integer / ((1 << 64) - 1)) * 2.0 - 1.0


def _sequence(rows: Sequence[Sequence[float]], timestamps) -> EncodedModality:
    if not rows:
        raise ValueError("at least one perception item is required")
    if any(len(row) != FEATURE_WIDTH for row in rows):
        raise ValueError(f"each encoded token must contain {FEATURE_WIDTH} features")
    return EncodedModality(
        Tensor.from_data([list(row) for row in rows]),
        tuple(float(value) for value in timestamps),
    )


def encode_vision_detections(
    detections: Sequence[Detection],
    *,
    image_size: tuple[int, int],
    timestamp: float,
) -> EncodedModality:
    """Encode NMS detections as normalized box/score/class feature tokens."""
    width, height = image_size
    if (isinstance(width, bool) or isinstance(height, bool)
            or not isinstance(width, int) or not isinstance(height, int)
            or width <= 0 or height <= 0):
        raise ValueError("image_size must contain positive integer width and height")
    if not math.isfinite(timestamp):
        raise ValueError("timestamp must be finite seconds")
    rows = []
    for item in detections:
        x1, y1, x2, y2 = item.x1 / width, item.y1 / height, item.x2 / width, item.y2 / height
        box_width, box_height = x2 - x1, y2 - y1
        area = box_width * box_height
        rows.append((
            x1, y1, x2, y2,
            (x1 + x2) / 2, (y1 + y2) / 2,
            box_width, box_height, area, item.score,
            _stable_code(item.label), _stable_code(item.detection_id),
            float(timestamp), box_width / box_height,
            math.sqrt(area), 1.0,
        ))
    return _sequence(rows, (timestamp,) * len(rows))


def encode_audio_frames(
    frames: Sequence[AudioFrame],
    *,
    sample_rate: int,
) -> EncodedModality:
    """Encode energy-VAD frames as RMS/activity/time feature tokens."""
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    if any(frame.start_sample < 0 or frame.end_sample <= frame.start_sample
           or not math.isfinite(frame.rms) or frame.rms < 0 or frame.rms > 1
           for frame in frames):
        raise ValueError("audio frames must have valid sample ranges and normalized RMS")
    rows, timestamps = [], []
    total_samples = max((frame.end_sample for frame in frames), default=1)
    for index, frame in enumerate(frames):
        start = frame.start_sample / sample_rate
        end = frame.end_sample / sample_rate
        duration = end - start
        rms = frame.rms
        rows.append((
            rms, float(frame.speech), start, end, duration,
            math.log(max(rms, 1e-8)), rms * rms,
            float(frame.start_sample) / max(1, total_samples),
            float(frame.end_sample) / max(1, total_samples),
            float(index) / max(1, len(frames) - 1),
            math.sqrt(rms), float(rms >= 0.02),
            float(frame.end_sample - frame.start_sample) / sample_rate,
            1.0 / sample_rate, 1.0 if frame.speech else -1.0, 1.0,
        ))
        timestamps.append(start)
    return _sequence(rows, timestamps)


def encode_spatial_entities(
    entities: Sequence[SpatialEntity],
    *,
    position_scale: float = 10.0,
    velocity_scale: float = 5.0,
    timestamp_scale: float = 60.0,
) -> EncodedModality:
    """Encode 3-D entity pose, motion, extent and semantic identity."""
    scales = (position_scale, velocity_scale, timestamp_scale)
    if any(not math.isfinite(value) or value <= 0 for value in scales):
        raise ValueError("spatial normalization scales must be finite and positive")
    rows, timestamps = [], []
    for entity in entities:
        position = tuple(value / position_scale for value in entity.position)
        velocity = tuple(value / velocity_scale for value in entity.velocity)
        dimensions = tuple(value / position_scale for value in entity.dimensions)
        quaternion = entity.orientation
        rows.append((
            *position, *velocity, *dimensions, *quaternion,
            entity.confidence, entity.timestamp / timestamp_scale,
            _stable_code(entity.label), 1.0,
        ))
        timestamps.append(entity.timestamp)
    return _sequence(rows, timestamps)


def encode_video_tracks(
    tracks: Sequence[Track],
    *,
    image_size: tuple[int, int],
    timestamp: float,
) -> EncodedModality:
    """Encode tracker outputs as normalized box, persistence and identity tokens."""
    width, height = image_size
    if (isinstance(width, bool) or isinstance(height, bool)
            or not isinstance(width, int) or not isinstance(height, int)
            or width <= 0 or height <= 0):
        raise ValueError("image_size must contain positive integer width and height")
    if not math.isfinite(timestamp):
        raise ValueError("timestamp must be finite seconds")
    rows = []
    for track in tracks:
        x1, y1, x2, y2 = (
            track.box[0] / width, track.box[1] / height,
            track.box[2] / width, track.box[3] / height,
        )
        box_width, box_height = x2 - x1, y2 - y1
        rows.append((
            x1, y1, x2, y2,
            (x1 + x2) / 2, (y1 + y2) / 2,
            box_width, box_height, box_width * box_height,
            track.score, float(track.hits), float(track.age),
            float(track.missed), _stable_code(track.track_id),
            _stable_code(track.label), float(timestamp),
        ))
    return _sequence(rows, (timestamp,) * len(rows))


def fuse_perception_features(
    model,
    modalities: dict[str, EncodedModality],
    *,
    validity_masks: dict[str, tuple[bool, ...] | list[bool]] | None = None,
) -> Tensor:
    """Encode already-extracted typed perception outputs through shared fusion."""
    if not modalities:
        raise ValueError("at least one encoded modality is required")
    unknown = set(modalities) - {"vision", "audio", "spatial", "video"}
    if unknown:
        raise ValueError(f"unsupported modalities: {sorted(unknown)}")
    features = {name: item.features for name, item in modalities.items()}
    timestamps = {name: item.timestamps for name, item in modalities.items()}
    return model(features, validity_masks=validity_masks, timestamps=timestamps)
