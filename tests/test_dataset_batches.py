import pytest

from vanthex_algorithm.training.dataset import (
    SequenceDataset,
    SequenceSampler,
    iter_dataset_batches,
)


def make_dataset():
    return SequenceDataset(tuple(range(12)), sequence_length=3, stride=1)


def test_batches_keep_shifted_targets_and_partial_tail():
    dataset = make_dataset()
    sampler = SequenceSampler(len(dataset), shuffle=False)
    batches = list(iter_dataset_batches(dataset, sampler, batch_size=4))

    assert [len(inputs) for inputs, _ in batches] == [4, 4, 1]
    assert batches[0][0][0] == (0, 1, 2)
    assert batches[0][1][0] == (1, 2, 3)
    assert sampler.cursor == len(dataset)


def test_drop_last_discards_only_incomplete_batch():
    dataset = make_dataset()
    sampler = SequenceSampler(len(dataset), shuffle=False)
    batches = list(iter_dataset_batches(dataset, sampler, batch_size=4, drop_last=True))

    assert [len(inputs) for inputs, _ in batches] == [4, 4]
    assert sampler.cursor == len(dataset)


def test_batch_iterator_is_deterministic_for_same_sampler_seed():
    dataset = make_dataset()
    first = list(iter_dataset_batches(
        dataset, SequenceSampler(len(dataset), seed=19), batch_size=3
    ))
    second = list(iter_dataset_batches(
        dataset, SequenceSampler(len(dataset), seed=19), batch_size=3
    ))
    assert first == second


@pytest.mark.parametrize("batch_size", [0, -1, True, 1.5])
def test_batch_iterator_rejects_invalid_batch_size(batch_size):
    dataset = make_dataset()
    sampler = SequenceSampler(len(dataset))
    with pytest.raises(ValueError, match="batch_size"):
        list(iter_dataset_batches(dataset, sampler, batch_size))
