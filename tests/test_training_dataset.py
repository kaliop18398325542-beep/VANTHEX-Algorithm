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
