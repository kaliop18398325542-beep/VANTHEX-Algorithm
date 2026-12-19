from vanthex_algorithm.runtime import Conversation, NativeVanthexAssistant, Tool, ToolRegistry
from vanthex_algorithm.training.model_profile import SequenceModelDimensions
from vanthex_algorithm.training.vanthex_model import VanthexModel, VanthexModelConfig


class FakeTokenizer:
    vocabulary_size = 32


class FakeGenerator:
    def __init__(self):
        self.prompt = None
        self.kwargs = None

    def generate(self, prompt, **kwargs):
        self.prompt = prompt
        self.kwargs = kwargs
        return "native answer"


def test_native_assistant_uses_repository_conversation_contract(tmp_path):
    dimensions = SequenceModelDimensions(32, 8, 16, 1, 2, 16)
    config = VanthexModelConfig(tmp_path / "weights", tmp_path / "tokenizer", dimensions=dimensions)
    generator = FakeGenerator()
    model = VanthexModel(config, generator, FakeTokenizer())
    assistant = NativeVanthexAssistant(model, max_new_tokens=19)
    conversation = Conversation(system_prompt="Be concise")

    answer = assistant.reply(conversation, "hello")

    assert answer == "native answer"
    assert [message["role"] for message in conversation.messages] == ["user", "assistant"]
    assert "<|system|>\\nBe concise" in generator.prompt
    assert "<|user|>\\nhello" in generator.prompt
    assert generator.kwargs == {"max_new_tokens": 19}


def test_native_assistant_only_calls_explicitly_registered_tools(tmp_path):
    dimensions = SequenceModelDimensions(32, 8, 16, 1, 2, 16)
    config = VanthexModelConfig(tmp_path / "weights", tmp_path / "tokenizer", dimensions=dimensions)
    registry = ToolRegistry()
    registry.register(Tool("sum", "Add two numbers", lambda args: args["a"] + args["b"]))
    model = VanthexModel(config, FakeGenerator(), FakeTokenizer())
    assistant = NativeVanthexAssistant(model, tool_registry=registry)

    assert assistant.call_tool("sum", {"a": 2, "b": 3}) == 5
