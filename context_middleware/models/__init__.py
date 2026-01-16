"""
Model adapters for various LLM providers.
"""
from .base import BaseLLMAdapter, LLMAdapterFactory, TokenCounter
from .openai_adapter import OpenAIAdapter, OpenAICompatibleAdapter

# Try to import Anthropic adapter
try:
    from .anthropic_adapter import AnthropicAdapter
except ImportError:
    AnthropicAdapter = None

__all__ = [
    "BaseLLMAdapter",
    "LLMAdapterFactory",
    "TokenCounter",
    "OpenAIAdapter",
    "OpenAICompatibleAdapter",
    "AnthropicAdapter",
]
