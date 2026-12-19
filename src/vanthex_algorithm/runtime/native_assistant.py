"""Native VANTHEX Base model adapter for the repository assistant runtime.

This adapter makes the repository-owned PyTorch model usable by the existing
Conversation, MemoryAwareAssistant and allowlisted ToolRegistry abstractions.
It does not invoke arbitrary tools based on generated text.
"""
from __future__ import annotations

from typing import Any

from .assistant import Conversation, ToolRegistry
from ..training.vanthex_model import VanthexModel


class NativeVanthexAssistant:
    """Duck-compatible assistant backed by VanthexModel rather than Transformers."""

    @classmethod
    def from_safetensors(
        cls,
        checkpoint_dir: str,
        tokenizer_dir: str,
        *,
        device: str = "cpu",
        profile: str = "base",
        max_new_tokens: int = 256,
        tool_registry: ToolRegistry | None = None,
    ) -> "NativeVanthexAssistant":
        """Load a named Safetensors profile through the canonical model loader."""
        from ..training.vanthex_model import VanthexModelConfig
        from ..training.profiles import get_model_profile
        model = VanthexModel.load(VanthexModelConfig(
            checkpoint_dir=checkpoint_dir,
            tokenizer_dir=tokenizer_dir,
            device=device,
            dimensions=get_model_profile(profile),
        ), trainable=False)
        return cls(model, tool_registry=tool_registry, max_new_tokens=max_new_tokens)

    def __init__(
        self,
        model: VanthexModel,
        *,
        tool_registry: ToolRegistry | None = None,
        max_new_tokens: int = 256,
    ):
        if not isinstance(model, VanthexModel):
            raise TypeError("model must be a loaded VanthexModel")
        if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        self.model = model
        self.tool_registry = tool_registry or ToolRegistry()
        self.max_new_tokens = max_new_tokens

    @staticmethod
    def _serialize(conversation: Conversation) -> str:
        """Serialize the repository's role-based conversation deterministically."""
        messages = [("system", conversation.system_prompt), *(
            (message["role"], message["content"])
            for message in conversation.messages
        )]
        return "\n\n".join(
            f"<|{role}|>\n{content}" for role, content in messages
        ) + "\n\n<|assistant|>\n"

    def generate(self, conversation: Conversation, *, max_new_tokens: int | None = None) -> str:
        prompt = self._serialize(conversation)
        return self.model.generate(
            prompt,
            max_new_tokens=(self.max_new_tokens if max_new_tokens is None else max_new_tokens),
        )

    def reply(self, conversation: Conversation, user_text: str) -> str:
        if not isinstance(user_text, str) or not user_text.strip():
            raise ValueError("user_text must be a non-empty string")
        conversation.add("user", user_text)
        answer = self.generate(conversation)
        conversation.add("assistant", answer)
        return answer

    def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        """Invoke one explicitly allowlisted tool; model text is never auto-executed."""
        return self.tool_registry.call(name, arguments)
