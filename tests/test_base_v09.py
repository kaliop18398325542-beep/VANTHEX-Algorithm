import pytest
from vanthex_algorithm.training.model_profile import SequenceModelDimensions, sequence_parameter_layout
from vanthex_algorithm.training.torch_weight_backend import build_torch_sequence_foundation
from vanthex_algorithm.training.torch_inference import new_torch_kv_cache, torch_forward_cached

def test_byte_output_cache_and_padding_parity():
    torch=pytest.importorskip("torch")
    dims=SequenceModelDimensions(vocabulary_size=270,model_width=8,max_sequence_length=12,num_layers=2,num_heads=2,feedforward_width=16)
    rng=torch.Generator().manual_seed(91)
    weights={sp.name:torch.randn(sp.shape,generator=rng)*.03 for sp in sequence_parameter_layout(dims)}
    model=build_torch_sequence_foundation(weights,dims,trainable=False).eval()
    ids=[1,72,85,3,83]
    with torch.no_grad():
        full=model(torch.tensor(ids))
        cache=new_torch_kv_cache(model)
        for i,item in enumerate(ids):
            cached=torch_forward_cached(model,item,cache)
            assert torch.allclose(cached[:259],full[i,:259],atol=1e-5,rtol=1e-5)
        # Right-padding never affects earlier causal positions.
        padded=model(torch.tensor([ids+[0,0],ids+[80,81]]))
        assert torch.allclose(padded[0,:len(ids)],full,atol=1e-5,rtol=1e-5)
