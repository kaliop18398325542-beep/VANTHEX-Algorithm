import pytest

from vanthex_algorithm.training.teacher_weights import classify_tensor, download_and_audit_teacher


def test_teacher_audit_requires_immutable_revision(tmp_path):
    with pytest.raises(ValueError, match="40-character"):
        download_and_audit_teacher(tmp_path, revision="main")


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("model.embed_tokens.weight", "token_embeddings"),
        ("model.layers.0.self_attn.q_proj.weight", "attention"),
        ("model.layers.0.mlp.gate_proj.weight", "feed_forward"),
        ("model.layers.0.input_layernorm.weight", "normalization"),
        ("model.norm.weight", "normalization"),
        ("lm_head.weight", "language_model_head"),
        ("model.layers.0.rotary_emb.inv_freq", "position_encoding"),
        ("unknown.tensor", "other"),
    ],
)
def test_teacher_tensor_classification(name, expected):
    assert classify_tensor(name) == expected
