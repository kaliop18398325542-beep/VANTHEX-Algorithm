import pytest

from vanthex_algorithm.audio.vad import AudioFrame
from vanthex_algorithm.spatial.scene import SpatialEntity
from vanthex_algorithm.training import (
    Adam, Tensor, create_multimodal_sequence_foundation, train_step,
)
from vanthex_algorithm.training.perception import (
    EncodedModality, encode_audio_frames, encode_spatial_entities,
    encode_video_tracks, encode_vision_detections, fuse_perception_features,
)
from vanthex_algorithm.vision.nms import Detection
from vanthex_algorithm.vision.tracking import Track


def test_existing_vision_audio_spatial_video_outputs_feed_shared_model_and_train():
    vision = encode_vision_detections(
        [Detection("det-1", "person", 10, 20, 50, 100, 0.9)],
        image_size=(100, 200), timestamp=1.0,
    )
    audio = encode_audio_frames(
        [AudioFrame(0, 320, 0.15, True), AudioFrame(320, 640, 0.02, True)],
        sample_rate=16000,
    )
    spatial = encode_spatial_entities([
        SpatialEntity(
            "object-1", (1.0, 2.0, 3.0), (0.5, 0.5, 1.0),
            velocity=(0.1, 0.0, 0.0), timestamp=1.0,
            confidence=0.95, label="person",
        )
    ])
    video = encode_video_tracks(
        [Track("track-1", "person", (10, 20, 50, 100), 0.9, 3, 4, 0)],
        image_size=(100, 200), timestamp=1.04,
    )
    assert vision.features.shape == (1, 16)
    assert audio.features.shape == (2, 16)
    assert spatial.features.shape == (1, 16)
    assert video.features.shape == (1, 16)

    model = create_multimodal_sequence_foundation(
        model_width=8, max_sequence_length=4, num_layers=1,
        feedforward_width=12, num_heads=2, seed=211,
    )
    modalities = {
        "vision": vision, "audio": audio,
        "spatial": spatial, "video": video,
    }
    hidden = fuse_perception_features(model, modalities)
    assert hidden.shape == (5, 8)
    pooled = model.mean_pool(hidden)
    before = tuple(parameter.data for parameter in model.parameters)
    train_step(pooled.sum(), model.parameters, Adam(learning_rate=0.001))
    assert any(parameter.data != old for parameter, old in zip(model.parameters, before))


def test_perception_encoders_validate_inputs_and_keep_absolute_timestamps():
    detection = Detection("d", "car", 0, 0, 10, 10, 0.8)
    encoded = encode_vision_detections([detection], image_size=(20, 20), timestamp=3.5)
    assert encoded.timestamps == (3.5,)
    with pytest.raises(ValueError, match="image_size"):
        encode_vision_detections([detection], image_size=(0, 20), timestamp=3.5)
    with pytest.raises(ValueError, match="sample_rate"):
        encode_audio_frames([AudioFrame(0, 10, 0.1, True)], sample_rate=0)
    with pytest.raises(ValueError, match="normalization scales"):
        encode_spatial_entities(
            [SpatialEntity("s", (0, 0, 0), (1, 1, 1))],
            position_scale=0,
        )
    with pytest.raises(ValueError, match="image_size"):
        encode_video_tracks(
            [Track("t", "car", (0, 0, 10, 10), 0.8, 1, 1, 0)],
            image_size=(10, 0), timestamp=1.0,
        )


def test_encoded_modality_rejects_timestamp_count_and_empty_tokens():
    with pytest.raises(ValueError, match="at least one"):
        EncodedModality(Tensor.from_data([[]]), ())
    with pytest.raises(ValueError, match="timestamps must match"):
        EncodedModality(Tensor.from_data([[0.0] * 16]), ())
