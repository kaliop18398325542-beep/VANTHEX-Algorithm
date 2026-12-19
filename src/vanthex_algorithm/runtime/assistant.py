"""VANTHEX Assistant Runtime: pretrained causal-LM inference and tool routing.

This runtime loads a pretrained Hugging Face causal language model. It does not
create intelligence from random weights; model weights are supplied separately.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping


@dataclass
class RuntimeConfig:
    model_id: str
    device_map: str = "auto"
    torch_dtype: str = "auto"
    trust_remote_code: bool = False
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    repetition_penalty: float = 1.05


@dataclass
class Conversation:
    system_prompt: str = "你是 VANTHEX，一个严谨、可靠的智能助手。先理解任务，再给出清晰答案；不确定时明确说明。"
    messages: list[dict[str, str]] = field(default_factory=list)

    def add(self, role: str, content: str) -> None:
        if role not in {"user", "assistant", "system"}:
            raise ValueError(f"unsupported role: {role}")
        self.messages.append({"role": role, "content": content})

    def clear(self) -> None:
        self.messages.clear()

    def prompt_messages(self) -> list[dict[str, str]]:
        return [{"role": "system", "content": self.system_prompt}, *self.messages]


class VanthexAssistant:
    """Inference wrapper around a real pretrained causal language model."""

    def __init__(self, config: RuntimeConfig):
        self.config = config
        self.tokenizer: Any = None
        self.model: Any = None
        self._torch: Any = None

    def load(self) -> "VanthexAssistant":
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install torch and transformers before loading VANTHEX.") from exc
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_id, trust_remote_code=self.config.trust_remote_code
        )
        if self.config.torch_dtype == "auto":
            dtype = "auto"
        else:
            dtype = getattr(torch, self.config.torch_dtype, None)
            if dtype is None:
                raise ValueError(f"unknown torch dtype: {self.config.torch_dtype}")
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_id,
            torch_dtype=dtype,
            device_map=self.config.device_map,
            trust_remote_code=self.config.trust_remote_code,
        )
        self.model.eval()
        return self

    def _require_loaded(self) -> None:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model is not loaded. Load a pretrained checkpoint first.")

    def _encode(self, messages: list[dict[str, str]]) -> Any:
        tok = self.tokenizer
        if getattr(tok, "chat_template", None):
            encoded = tok.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
            )
            return encoded.to(self.model.device)
        text = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)
        text += "\nASSISTANT:"
        return tok(text, return_tensors="pt").input_ids.to(self.model.device)

    def generate(self, conversation: Conversation, *, max_new_tokens: int | None = None) -> str:
        self._require_loaded()
        input_ids = self._encode(conversation.prompt_messages())
        kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens or self.config.max_new_tokens,
            "repetition_penalty": self.config.repetition_penalty,
            "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "do_sample": self.config.temperature > 0,
        }
        if self.config.temperature > 0:
            kwargs.update(temperature=self.config.temperature, top_p=self.config.top_p)
        with self._torch.inference_mode():
            output = self.model.generate(input_ids=input_ids, **kwargs)
        generated = output[0, input_ids.shape[-1]:]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

    def reply(self, conversation: Conversation, user_text: str) -> str:
        conversation.add("user", user_text)
        answer = self.generate(conversation)
        conversation.add("assistant", answer)
        return answer


@dataclass
class Tool:
    name: str
    description: str
    handler: Callable[[Mapping[str, Any]], Any]


class ToolRegistry:
    """Explicit allow-list; model-generated text never executes arbitrary code."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if not tool.name or tool.name in self._tools:
            raise ValueError("tool name must be non-empty and unique")
        self._tools[tool.name] = tool

    def schemas(self) -> list[dict[str, str]]:
        return [{"name": t.name, "description": t.description} for t in self._tools.values()]

    def call(self, name: str, arguments: Mapping[str, Any]) -> Any:
        if name not in self._tools:
            raise KeyError(f"tool is not allow-listed: {name}")
        return self._tools[name].handler(arguments)

    def dispatch_json(self, payload: str) -> Any:
        request = json.loads(payload)
        if not isinstance(request, dict) or set(request) - {"name", "arguments"}:
            raise ValueError("tool request must contain only name and arguments")
        name = request.get("name")
        arguments = request.get("arguments", {})
        if not isinstance(name, str) or not isinstance(arguments, dict):
            raise ValueError("invalid tool request types")
        return self.call(name, arguments)


def main() -> int:
    import argparse
    import os

    parser = argparse.ArgumentParser(description="Run the VANTHEX pretrained assistant runtime.")
    parser.add_argument("--model", default=os.environ.get("VANTHEX_MODEL_ID"))
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()
    if not args.model:
        parser.error("provide --model or set VANTHEX_MODEL_ID to a pretrained checkpoint")
    assistant = VanthexAssistant(
        RuntimeConfig(model_id=args.model, max_new_tokens=args.max_new_tokens)
    ).load()
    conversation = Conversation()
    print("VANTHEX ready. Enter /exit to quit; /clear clears the conversation.")
    while True:
        try:
            text = input("你：").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text == "/exit":
            break
        if text == "/clear":
            conversation.clear()
            print("上下文已清空。")
            continue
        if text:
            try:
                print("VANTHEX：" + assistant.reply(conversation, text))
            except Exception as exc:
                print(f"运行错误：{type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
