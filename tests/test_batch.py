import pytest

from vanthex_algorithm.training.batch import DecodeBatch, SequenceBatch


def test_sequence_batch_pads_ragged_rows_and_resets_positions():
    batch = SequenceBatch.from_sequences(
        [[4, 5, 6], [9]], pad_token_id=0, pad_to_multiple_of=4,
    )
    assert batch.batch_size == 2
    assert batch.padded_width == 4
    assert batch.lengths == (3, 1)
    assert batch.total_tokens == 4
    assert batch.padding_tokens == 4
    assert batch.token_ids.to_list() == [[4.0, 5.0, 6.0, 0.0],
                                         [9.0, 0.0, 0.0, 0.0]]
    assert batch.position_ids.to_list() == [[0.0, 1.0, 2.0, 0.0],
                                            [0.0, 0.0, 0.0, 0.0]]
    assert batch.token_mask == (True, True, True, False,
                                True, False, False, False)


@pytest.mark.parametrize("sequences", [[], [[]], [[1], []], [[-1]], [[True]]])
def test_sequence_batch_rejects_invalid_sequences(sequences):
    with pytest.raises(ValueError):
        SequenceBatch.from_sequences(sequences)


def test_sequence_batch_rejects_invalid_padding_multiple():
    with pytest.raises(ValueError, match="pad_to_multiple_of"):
        SequenceBatch.from_sequences([[1]], pad_to_multiple_of=0)


def test_decode_batch_keeps_request_positions_independent():
    batch = DecodeBatch.from_active([
        ("request-a", 12, 3),
        ("request-b", 21, 17),
    ])
    assert batch.batch_size == 2
    assert batch.token_ids == (12, 21)
    assert batch.position_ids == (3, 17)
    assert batch.request_ids == ("request-a", "request-b")


def test_decode_batch_rejects_duplicate_request_ids_and_bad_positions():
    with pytest.raises(ValueError, match="unique"):
        DecodeBatch.from_active([("same", 1, 0), ("same", 2, 1)])
    with pytest.raises(ValueError, match="non-negative"):
        DecodeBatch.from_active([("request", 1, -1)])
