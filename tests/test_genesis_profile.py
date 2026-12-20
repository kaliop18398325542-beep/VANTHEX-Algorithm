from vanthex_algorithm.training.profiles import get_model_profile
from vanthex_algorithm.training.model_profile import sequence_parameter_count, estimated_weight_bytes

def test_genesis_profile_exact_parameter_count():
    dims = get_model_profile("genesis-1.5b")
    assert dims.num_layers == 82
    assert sequence_parameter_count(dims) == 1494492160
    assert estimated_weight_bytes(dims) == 2988984320
