import json

from vanthex_algorithm.training.cli import main


def test_cli_trains_from_text_and_writes_weights_and_checkpoint(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("VANTHEX causal training baseline. " * 5, encoding="utf-8")
    weights = tmp_path / "model.json"
    checkpoint = tmp_path / "model.state.json"
    tokenizer = tmp_path / "model.json.tokenizer.json"

    result = main([
        "--corpus", str(corpus),
        "--output", str(weights),
        "--checkpoint", str(checkpoint),
        "--epochs", "1",
        "--sequence-length", "2",
        "--model-width", "2",
        "--layers", "1",
        "--feedforward-width", "4",
        "--learning-rate", "0.001",
        "--minimum-learning-rate", "0.0001",
        "--validation-fraction", "0.2",
        "--seed", "7",
    ])

    assert result == 0
    assert weights.exists()
    assert checkpoint.exists()
    assert tokenizer.exists()
    payload = json.loads(weights.read_text(encoding="utf-8"))
    assert payload["metadata"]["weights_status"] == "trained_from_supplied_corpus"
    assert payload["metadata"]["global_step"] > 0
    assert payload["parameters"]
