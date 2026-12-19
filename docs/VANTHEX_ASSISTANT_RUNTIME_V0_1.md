# VANTHEX Assistant Runtime v0.1

This is the first usable inference layer for VANTHEX. It loads an **existing pretrained causal language model** and provides:
- chat-template-aware prompt construction, with a plain-text fallback;
- autoregressive response generation;
- conversation history management and reset;
- a strict allow-listed tool registry (no arbitrary code execution);
- a command-line chat loop.

## Important capability boundary

The runtime code is not itself a trained language model. It cannot answer intelligently until a compatible pretrained checkpoint and tokenizer are supplied. The VANTHEX-Base 96M architecture profile is randomly initialized/not trained and is not a substitute for pretrained weights.

Do not point this runtime at random weights and expect language ability. For the first functional deployment, use a compatible instruction-tuned checkpoint that the operator is licensed and authorized to use. Keep that checkpoint separate from this source repository unless model licensing and storage policy explicitly permit committing it.

## Install

Install a PyTorch build suitable for the host GPU, then install Transformers:

~~~bash
pip install transformers accelerate safetensors
~~~

PyTorch installation should follow the official command matching the host CUDA driver/runtime.

## Run

~~~bash
export VANTHEX_MODEL_ID=/path/to/pretrained-instruct-checkpoint
python -m vanthex_algorithm.runtime.assistant
~~~

Or:

~~~bash
python -m vanthex_algorithm.runtime.assistant --model /path/to/pretrained-instruct-checkpoint --max-new-tokens 512
~~~

A Hugging Face model ID can be used when the machine has authorized network access and the model terms permit it.

## Python API

~~~python
from vanthex_algorithm.runtime.assistant import (
    Conversation, RuntimeConfig, VanthexAssistant, Tool, ToolRegistry
)

assistant = VanthexAssistant(
    RuntimeConfig(model_id="/models/instruct-checkpoint")
).load()

conversation = Conversation()
print(assistant.reply(conversation, "请解释什么是梯度下降。"))

tools = ToolRegistry()
tools.register(Tool(
    name="health_check",
    description="Return service health information",
    handler=lambda arguments: {"ok": True},
))
result = tools.call("health_check", {})
~~~

## Security and operational notes

- trust_remote_code defaults to false. Only enable it after reviewing and trusting the model repository code.
- The tool registry only invokes explicitly registered handlers. The model output is never evaluated as Python or shell code.
- Tool arguments must be validated by each handler; add authorization and audit logging around sensitive actions.
- Conversation history is in-memory only. Durable memory, retrieval, multimodal perception, planning, and autonomous task execution are separate modules and are not claimed as implemented here.
- Start with a small, compatible instruction model and verify tokenizer/model compatibility, GPU memory use, latency, and quality on a held-out prompt set before deployment.
- No weights are downloaded, initialized, or trained by this module.
