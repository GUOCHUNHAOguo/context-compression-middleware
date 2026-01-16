"""
Base classes and interfaces for LLM model adapters.
"""
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, AsyncIterator
import tiktoken
import logging

from ..types import Message, ModelConfig

logger = logging.getLogger(__name__)


class TokenCounter:
    """Utility class for counting tokens."""
    
    _encoders: Dict[str, tiktoken.Encoding] = {}
    
    @classmethod
    def get_encoder(cls, model_name: str) -> tiktoken.Encoding:
        """Get or create a tiktoken encoder for the given model."""
        # Map model names to encoding names
        encoding_map = {
            "gpt-4": "cl100k_base",
            "gpt-4-turbo": "cl100k_base",
            "gpt-4o": "o200k_base",
            "gpt-4.1": "o200k_base",
            "gpt-3.5-turbo": "cl100k_base",
            "claude": "cl100k_base",  # Approximation
            "gemini": "cl100k_base",  # Approximation
        }
        
        # Find matching encoding
        encoding_name = "cl100k_base"  # Default
        for key, enc in encoding_map.items():
            if key in model_name.lower():
                encoding_name = enc
                break
        
        if encoding_name not in cls._encoders:
            try:
                cls._encoders[encoding_name] = tiktoken.get_encoding(encoding_name)
            except Exception:
                cls._encoders[encoding_name] = tiktoken.get_encoding("cl100k_base")
        
        return cls._encoders[encoding_name]
    
    @classmethod
    def count_tokens(cls, text: str, model_name: str = "gpt-4") -> int:
        """Count tokens in a text string."""
        if not text:
            return 0
        encoder = cls.get_encoder(model_name)
        return len(encoder.encode(text))
    
    @classmethod
    def count_message_tokens(cls, messages: List[Message], model_name: str = "gpt-4") -> int:
        """Count total tokens in a list of messages."""
        total = 0
        for msg in messages:
            # Base tokens per message (role, separators, etc.)
            total += 4  # Approximate overhead per message
            total += cls.count_tokens(msg.content, model_name)
            if msg.name:
                total += cls.count_tokens(msg.name, model_name)
            if msg.tool_calls:
                for tc in msg.tool_calls:
                    total += cls.count_tokens(str(tc), model_name)
        return total


class BaseLLMAdapter(ABC):
    """Abstract base class for LLM adapters."""
    
    def __init__(self, config: ModelConfig):
        self.config = config
        self.token_counter = TokenCounter()
    
    @abstractmethod
    async def complete(
        self,
        messages: List[Dict[str, Any]],
        **kwargs
    ) -> str:
        """Generate a completion for the given messages."""
        pass
    
    @abstractmethod
    async def stream_complete(
        self,
        messages: List[Dict[str, Any]],
        **kwargs
    ) -> AsyncIterator[str]:
        """Stream a completion for the given messages."""
        pass
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text using this model's tokenizer."""
        return self.token_counter.count_tokens(text, self.config.model_name)
    
    def count_messages_tokens(self, messages: List[Message]) -> int:
        """Count total tokens in messages."""
        return self.token_counter.count_message_tokens(messages, self.config.model_name)
    
    def get_context_window(self) -> int:
        """Get the context window size for this model."""
        return self.config.context_window
    
    def prepare_messages(self, messages: List[Message]) -> List[Dict[str, Any]]:
        """Convert Message objects to API-compatible format."""
        return [msg.to_dict() for msg in messages]


class LLMAdapterFactory:
    """Factory for creating LLM adapters."""
    
    _adapters: Dict[str, type] = {}
    
    @classmethod
    def register(cls, provider: str, adapter_class: type):
        """Register an adapter class for a provider."""
        cls._adapters[provider.lower()] = adapter_class
    
    @classmethod
    def create(cls, config: ModelConfig) -> BaseLLMAdapter:
        """Create an adapter instance for the given configuration."""
        provider = config.provider.lower()
        
        if provider not in cls._adapters:
            raise ValueError(f"Unknown provider: {provider}. Available: {list(cls._adapters.keys())}")
        
        return cls._adapters[provider](config)
    
    @classmethod
    def available_providers(cls) -> List[str]:
        """Get list of available providers."""
        return list(cls._adapters.keys())
