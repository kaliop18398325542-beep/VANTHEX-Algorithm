from vanthex_algorithm.training import (
    BASE_PROFILE,
    MODEL_700MB_PROFILE,
    ByteTokenizer,
    TokenizerProtocol,
    get_model_profile,
)


def test_byte_tokenizer_implements_shared_protocol():
    tokenizer = ByteTokenizer()
    assert isinstance(tokenizer, TokenizerProtocol)
    ids = tokenizer.encode("VANTHEX")
    assert tokenizer.decode(ids) == "VANTHEX"
    assert tokenizer.vocabulary_size == 259
    assert tokenizer.eos_id == 2


def test_named_profiles_are_shared_and_valid():
    base = get_model_profile(BASE_PROFILE)
    large = get_model_profile(MODEL_700MB_PROFILE)
    assert (base.model_width, base.num_layers) == (768, 8)
    assert (large.model_width, large.num_layers) == (1024, 22)
    assert large.vocabulary_size == base.vocabulary_size
