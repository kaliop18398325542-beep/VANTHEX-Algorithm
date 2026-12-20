import pytest
from vanthex_algorithm.training.model_profile import SequenceModelDimensions,sequence_parameter_layout
from vanthex_algorithm.training.torch_weight_backend import build_torch_sequence_foundation

def test_restricted_byte_projection_matches_full_logits_and_has_gradients():
    torch=pytest.importorskip("torch")
    dims=SequenceModelDimensions(vocabulary_size=270,model_width=8,max_sequence_length=8,num_layers=1,num_heads=2,feedforward_width=16)
    rng=torch.Generator().manual_seed(71)
    weights={s.name:torch.randn(s.shape,generator=rng)*.02 for s in sequence_parameter_layout(dims)}
    model=build_torch_sequence_foundation(weights,dims,trainable=True)
    ids=torch.tensor([1,72,85,3])
    hidden=model(ids,return_hidden=True)[2:]
    reduced=hidden@model.parameter("output.weight")[:,:259]+model.parameter("output.bias")[:259]
    assert torch.allclose(reduced,model(ids)[2:,:259],atol=1e-6)
    loss=torch.nn.functional.cross_entropy(reduced,torch.tensor([83,2]));loss.backward()
    assert model.parameter("output.weight").grad[:,:259].abs().sum()>0
    assert model.parameter("output.weight").grad[:,259:].abs().sum()==0
    assert torch.isfinite(model.parameter("embedding.token.weight").grad).all()
