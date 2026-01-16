"""
Anthropic Claude API adapter.
"""
import os
import logging
from typing import List, Dict, Any, AsyncIterator

try:
    from anthropic import AsyncAnthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

from .base import BaseLLMAdapter, LLMAdapterFactory
from ..types import ModelConfig

logger = logging.getLogger(__name__)


class AnthropicAdapter(BaseLLMAdapter):
    """Adapter for Anthropic Claude API."""
    
    # Context window sizes for Claude models
    CONTEXT_WINDOWS = {
        "claude-3-opus": 200000,
        "claude-3-sonnet": 200000,
        "claude-3-haiku": 200000,
        "claude-3-5-sonnet": 200000,
        "claude-3-5-haiku": 200000,
        "claude-4": 200000,
    }
    
    def __init__(self, config: ModelConfig):
        if not ANTHROPIC_AVAILABLE:
            raise ImportError("anthropic package is not installed. Run: pip install anthropic")
        
        super().__init__(config)
        
        api_key = config.api_key or os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("Anthropic API key is required")
        
        self.client = AsyncAnthropic(api_key=api_key)
        
        # Update context window if not specified
        if config.context_window == 128000:
            for model_prefix, window in self.CONTEXT_WINDOWS.items():
                if config.model_name.startswith(model_prefix):
                    config.context_window = window
                    break
    
    def _convert_messages(self, messages: List[Dict[str, Any]]) -> tuple:
        """Convert OpenAI-style messages to Anthropic format."""
        system_prompt = ""
        converted = []
        
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            
            if role == "system":
                system_prompt = content
            elif role == "assistant":
                converted.append({"role": "assistant", "content": content})
            elif role == "tool":
                # Convert tool results to user message with tool result format
                converted.append({
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": msg.get("tool_call_id", ""),
                            "content": content
                        }
                    ]
                })
            else:
                converted.append({"role": "user", "content": content})
        
        # Ensure messages alternate between user and assistant
        # Merge consecutive same-role messages if needed
        merged = []
        for msg in converted:
            if merged and merged[-1]["role"] == msg["role"]:
                # Merge with previous message
                if isinstance(merged[-1]["content"], str):
                    merged[-1]["content"] = merged[-1]["content"] + "\n\n" + str(msg["content"])
                else:
                    merged[-1]["content"].extend(msg["content"] if isinstance(msg["content"], list) else [{"type": "text", "text": msg["content"]}])
            else:
                merged.append(msg)
        
        return system_prompt, merged
    
    async def complete(
        self,
        messages: List[Dict[str, Any]],
        **kwargs
    ) -> str:
        """Generate a completion using Anthropic API."""
        try:
            system_prompt, converted_messages = self._convert_messages(messages)
            
            response = await self.client.messages.create(
                model=self.config.model_name,
                max_tokens=kwargs.get("max_tokens", self.config.max_tokens),
                system=system_prompt if system_prompt else None,
                messages=converted_messages,
                temperature=kwargs.get("temperature", self.config.temperature),
            )
            
            # Extract text from response
            content = response.content
            if content and len(content) > 0:
                return content[0].text
            return ""
        except Exception as e:
            logger.error(f"Anthropic completion error: {e}")
            raise
    
    async def stream_complete(
        self,
        messages: List[Dict[str, Any]],
        **kwargs
    ) -> AsyncIterator[str]:
        """Stream a completion using Anthropic API."""
        try:
            system_prompt, converted_messages = self._convert_messages(messages)
            
            async with self.client.messages.stream(
                model=self.config.model_name,
                max_tokens=kwargs.get("max_tokens", self.config.max_tokens),
                system=system_prompt if system_prompt else None,
                messages=converted_messages,
                temperature=kwargs.get("temperature", self.config.temperature),
            ) as stream:
                async for text in stream.text_stream:
                    yield text
        except Exception as e:
            logger.error(f"Anthropic streaming error: {e}")
            raise


# Register adapter if anthropic is available
if ANTHROPIC_AVAILABLE:
    LLMAdapterFactory.register("anthropic", AnthropicAdapter)
