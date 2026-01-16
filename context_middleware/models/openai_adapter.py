"""
OpenAI and OpenAI-compatible API adapter.
"""
import os
import logging
from typing import List, Dict, Any, AsyncIterator, Optional

from openai import AsyncOpenAI

from .base import BaseLLMAdapter, LLMAdapterFactory
from ..types import ModelConfig

logger = logging.getLogger(__name__)


class OpenAIAdapter(BaseLLMAdapter):
    """Adapter for OpenAI and OpenAI-compatible APIs."""
    
    # Context window sizes for common models
    CONTEXT_WINDOWS = {
        "gpt-4": 8192,
        "gpt-4-32k": 32768,
        "gpt-4-turbo": 128000,
        "gpt-4-turbo-preview": 128000,
        "gpt-4o": 128000,
        "gpt-4o-mini": 128000,
        "gpt-4.1": 1000000,
        "gpt-4.1-mini": 1000000,
        "gpt-4.1-nano": 1000000,
        "gpt-3.5-turbo": 16385,
        "gpt-3.5-turbo-16k": 16385,
    }
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        
        # Set up API key and base URL
        api_key = config.api_key or os.getenv("OPENAI_API_KEY")
        base_url = config.base_url or os.getenv("OPENAI_BASE_URL")
        
        if not api_key:
            raise ValueError("OpenAI API key is required")
        
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url
        )
        
        # Update context window if not specified
        if config.context_window == 128000:  # Default value
            for model_prefix, window in self.CONTEXT_WINDOWS.items():
                if config.model_name.startswith(model_prefix):
                    config.context_window = window
                    break
    
    async def complete(
        self,
        messages: List[Dict[str, Any]],
        **kwargs
    ) -> str:
        """Generate a completion using OpenAI API."""
        try:
            response = await self.client.chat.completions.create(
                model=self.config.model_name,
                messages=messages,
                max_tokens=kwargs.get("max_tokens", self.config.max_tokens),
                temperature=kwargs.get("temperature", self.config.temperature),
                **self.config.extra_params
            )
            return response.choices[0].message.content or ""
        except Exception as e:
            logger.error(f"OpenAI completion error: {e}")
            raise
    
    async def stream_complete(
        self,
        messages: List[Dict[str, Any]],
        **kwargs
    ) -> AsyncIterator[str]:
        """Stream a completion using OpenAI API."""
        try:
            stream = await self.client.chat.completions.create(
                model=self.config.model_name,
                messages=messages,
                max_tokens=kwargs.get("max_tokens", self.config.max_tokens),
                temperature=kwargs.get("temperature", self.config.temperature),
                stream=True,
                **self.config.extra_params
            )
            
            async for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            logger.error(f"OpenAI streaming error: {e}")
            raise


class OpenAICompatibleAdapter(OpenAIAdapter):
    """Adapter for OpenAI-compatible APIs (e.g., local LLMs, vLLM, etc.)."""
    
    def __init__(self, config: ModelConfig):
        # For compatible APIs, base_url is required
        if not config.base_url:
            raise ValueError("base_url is required for OpenAI-compatible APIs")
        
        # Use a placeholder key if not provided
        if not config.api_key:
            config.api_key = "no-key"
        
        super().__init__(config)


# Register adapters
LLMAdapterFactory.register("openai", OpenAIAdapter)
LLMAdapterFactory.register("openai_compatible", OpenAICompatibleAdapter)
