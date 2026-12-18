import pytest

from vanthex_algorithm.training import ByteTokenizer
from vanthex_algorithm.training.dataset import SequenceDataset, SequenceSampler
from vanthex_algorithm.training.dataset import iter_dataset_samples


def test_sequence_dataset_creates_shifted_next_token_windows():
    dataset = SequenceDataset.from_text("abc", sequence_length=2, stride=1)
    tokenizer = ByteTokenizer()
    encoded = tokenizer.encode("abc")
    assert len(dataset) == len(encoded) - 2
    inputs, targets = dataset[0]
    assert inputs == tuple(encoded[:2])
    assert targets == tuple(encoded[1:3])


def test_sampler_order_is_deterministic_and_resumable():
    dataset = SequenceDataset.from_text("abcdef", sequence_length=2)
    first = SequenceSampler(len(dataset), seed=41, shuffle=True)
    iterator = iter_dataset_samples(dataset, first)
    next(iterator)
    next(iterator)
    saved = first.state_dict()

    restored = SequenceSampler(len(dataset), seed=0, shuffle=False)
    restored.load_state_dict(saved)
    remainder_a = list(first.iter_indices())
    remainder_b = list(restored.iter_indices())
    assert remainder_a == remainder_b


def test_sampler_rejects_dataset_mismatch():
    sampler = SequenceSampler(5)
    state = sampler.state_dict()
    other = SequenceSampler(4)
    try:
        other.load_state_dict(state)
    except ValueError as error:
        assert "dataset size" in str(error)
    else:
        raise AssertionError("mismatched dataset must be rejected")


def test_sampler_state_round_trip_through_training_checkpoint(tmp_path):
    from vanthex_algorithm.training import (
        Adam, ParameterRegistry, Tensor, load_sequence_checkpoint,
        save_sequence_checkpoint,
    )

    registry = ParameterRegistry()
    registry.register("w", Tensor.from_data([1.0, 2.0], requires_grad=True))
    optimizer = Adam(learning_rate=0.01)
    optimizer.step((1.0, 2.0), (0.1, -0.1))
    sampler = SequenceSampler(4, seed=13, shuffle=True, epoch=3, cursor=1)
    path = tmp_path / "sequence-state.json"
    save_sequence_checkpoint(
        path, registry, optimizer, sampler, global_step=7,
        metadata={"experiment": "unit"},
    )

    restored_registry = ParameterRegistry()
    restored_registry.register("w", Tensor.from_data([0.0, 0.0], requires_grad=True))
    restored_optimizer = Adam(learning_rate=0.01)
    restored_sampler = SequenceSampler(4)
    result = load_sequence_checkpoint(
        path, restored_registry, restored_optimizer, restored_sampler
    )
    assert result["epoch"] == 3
    assert restored_sampler.state_dict() == sampler.state_dict()
    assert restored_registry.state_dict() == registry.state_dict()


def test_sequence_checkpoint_rejects_sampler_mismatch_before_model_restore(tmp_path):
    from vanthex_algorithm.training import (
        Adam, ParameterRegistry, Tensor, load_sequence_checkpoint,
        save_sequence_checkpoint,
    )

    registry = ParameterRegistry()
    registry.register("w", Tensor.from_data([1.0, 2.0], requires_grad=True))
    path = tmp_path / "sequence-state.json"
    save_sequence_checkpoint(
        path, registry, Adam(learning_rate=0.01),
        SequenceSampler(4, epoch=2), global_step=0,
    )

    restored = ParameterRegistry()
    parameter = restored.register("w", Tensor.from_data([8.0, 9.0], requires_grad=True))
    with pytest.raises(ValueError, match="dataset size"):
        load_sequence_checkpoint(
            path, restored, Adam(learning_rate=0.01), SequenceSampler(5)
        )
    assert parameter.data == (8.0, 9.0)


def test_sequence_dataset_loads_text_file(tmp_path):
    path = tmp_path / "corpus.txt"
    path.write_text("file corpus", encoding="utf-8")
    from_file = SequenceDataset.from_file(path, sequence_length=3)
    from_text = SequenceDataset.from_text("file corpus", sequence_length=3)
    assert from_file == from_text


def test_split_text_corpus_is_deterministic_and_non_overlapping():
    from vanthex_algorithm.training import split_text_corpus

    training, validation = split_text_corpus("abcdefghij", validation_fraction=0.2)
    assert training == "abcdefgh"
    assert validation == "ij"
    assert training + validation == "abcdefghij"


def test_dataset_fingerprint_detects_content_and_window_changes():
    first = SequenceDataset.from_text("same-size", sequence_length=3)
    same = SequenceDataset.from_text("same-size", sequence_length=3)
    changed = SequenceDataset.from_text("other-size", sequence_length=3)
    changed_window = SequenceDataset.from_text("same-size", sequence_length=2)
    assert first.fingerprint == same.fingerprint
    assert first.fingerprint != changed.fingerprint
    assert first.fingerprint != changed_window.fingerprint


def test_sequence_checkpoint_rejects_changed_corpus_with_same_window_count(tmp_path):
    from vanthex_algorithm.training import (
        Adam, ParameterRegistry, Tensor, load_sequence_checkpoint,
        save_sequence_checkpoint,
    )

    source = SequenceDataset.from_text("abcdef", sequence_length=2)
    changed = SequenceDataset.from_text("uvwxyz", sequence_length=2)
    assert len(source) == len(changed)
    registry = ParameterRegistry()
    registry.register("w", Tensor.from_data([1.0, 2.0], requires_grad=True))
    checkpoint = tmp_path / "fingerprinted.json"
    save_sequence_checkpoint(
        checkpoint, registry, Adam(learning_rate=0.01),
        SequenceSampler(len(source)), global_step=0,
        dataset_fingerprint=source.fingerprint,
    )

    restored = ParameterRegistry()
    parameter = restored.register("w", Tensor.from_data([8.0, 9.0], requires_grad=True))
    with pytest.raises(ValueError, match="fingerprint"):
        load_sequence_checkpoint(
            checkpoint, restored, Adam(learning_rate=0.01),
            SequenceSampler(len(changed)), dataset_fingerprint=changed.fingerprint,
        )
    assert parameter.data == (8.0, 9.0)
