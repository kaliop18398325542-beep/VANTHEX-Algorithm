import pytest

from vanthex_algorithm.training.runtime import (
    RuntimeConfig, RuntimeOverloadedError, VANTHEXRuntime,
)
from vanthex_algorithm.training.student_tokenizer import StudentBPETokenizer


class FakeBPEBackend:
    def token_to_id(self, token):
        return {"[PAD]": 0, "[BOS]": 1, "[EOS]": 2, "[UNK]": 3}[token]

    def get_vocab_size(self, with_added_tokens=True):
        return 264


def test_student_bpe_special_token_ids_satisfy_read_only_protocol():
    tokenizer = StudentBPETokenizer(
        FakeBPEBackend(), metadata={"vocabulary_size": 264}
    )
    assert (tokenizer.pad_id, tokenizer.bos_id, tokenizer.eos_id, tokenizer.unk_id) == (0, 1, 2, 3)


def test_runtime_does_not_decrement_active_count_before_admission():
    runtime = VANTHEXRuntime(config=RuntimeConfig(
        model_width=8,
        max_sequence_length=8,
        num_layers=1,
        feedforward_width=16,
        num_heads=1,
        max_concurrent_requests=1,
        max_pending_requests=1,
        request_timeout_seconds=0.01,
        max_new_tokens=1,
        allow_untrained=True,
    ))
    runtime.start()
    assert runtime._execution_slots.acquire(blocking=False)
    try:
        with pytest.raises(RuntimeOverloadedError, match="capacity wait timed out"):
            runtime.generate("x")
        snapshot = runtime.snapshot()
        assert snapshot.active_requests == 0
        assert snapshot.requests_total == 0
    finally:
        runtime._execution_slots.release()
        runtime.close()
