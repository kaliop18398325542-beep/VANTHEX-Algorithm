import pytest

from vanthex_algorithm.training.model_profile import SequenceModelDimensions
from vanthex_algorithm.training.weight_init import generate_safetensors_model_weights
from vanthex_algorithm.training.train_text import train_text_corpus


def test_tiny_corpus_training_saves_valid_weights_and_resume_state(tmp_path):
    pytest.importorskip("torch")
    dimensions = SequenceModelDimensions(
        vocabulary_size=259,
        model_width=8,
        max_sequence_length=16,
        num_layers=1,
        num_heads=2,
        feedforward_width=16,
    )
    weights_dir = tmp_path / "initial"
    generate_safetensors_model_weights(
        weights_dir, dimensions, seed=5, max_shard_bytes=4096, chunk_values=13
    )
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(("hello world. this is a tiny training corpus. " * 30), encoding="utf-8")

    history = train_text_corpus(
        corpus,
        weights_dir,
        tmp_path / "run",
        dimensions=dimensions,
        sequence_length=4,
        batch_size=2,
        epochs=1,
        accumulation_steps=2,
        learning_rate=1e-3,
        validation_fraction=0.2,
        seed=9,
        device="cpu",
        use_bfloat16=False,
        shard_bytes=4096,
    )

    assert len(history) == 1
    assert history[0]["train"]["tokens"] > 0
    assert history[0]["validation"]["tokens"] > 0
    assert (tmp_path / "run" / "training-state.pt").is_file()
    tokenizer_path = tmp_path / "run" / "tokenizer" / "tokenizer.json"
    assert tokenizer_path.is_file()
    from vanthex_algorithm.training.tokenizer import ByteTokenizer
    saved_tokenizer = ByteTokenizer.load(tokenizer_path)
    assert saved_tokenizer.vocabulary_size == dimensions.vocabulary_size
    from vanthex_algorithm.training.vanthex_model import VanthexModel, VanthexModelConfig
    loaded_model = VanthexModel.load(VanthexModelConfig(
        checkpoint_dir=tmp_path / "run" / "weights-epoch-0001",
        tokenizer_dir=tmp_path / "run" / "tokenizer",
        dimensions=dimensions,
        device="cpu",
    ))
    assert loaded_model.tokenizer.encode("你好") == saved_tokenizer.encode("你好")
    assert isinstance(loaded_model.generate("hello", max_new_tokens=2), str)
    from vanthex_algorithm.training.parameter_layout import validate_safetensors_model_checkpoint
    summary = validate_safetensors_model_checkpoint(
        tmp_path / "run" / "weights-epoch-0001", dimensions
    )
    assert summary["validated"] is True
