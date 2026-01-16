"""
Context Manager - The core orchestrator of the compression middleware.

This module provides the main interface for managing conversation context,
integrating triggering, compression, and storage components.
"""
import logging
from typing import List, Dict, Any, Optional, Callable, Awaitable
from datetime import datetime
from dataclasses import dataclass, field
import asyncio
import copy

from .types import (
    Message,
    MessageRole,
    ContextStats,
    CompressionResult,
    CompressionStrategy,
    TriggerCondition,
    StrategyConfig,
    StructuredSummary,
    ModelConfig,
    MiddlewareConfig,
)
from .models import LLMAdapterFactory, BaseLLMAdapter, TokenCounter
from .triggers import TriggeringEngine, TriggerResult, create_default_triggers
from .strategies import CompressionEngine, create_default_compression_engine
from .storage import StorageFactory, BaseStorage

logger = logging.getLogger(__name__)


@dataclass
class CompressionEvent:
    """Event emitted when compression occurs."""
    timestamp: datetime
    trigger_result: TriggerResult
    compression_result: CompressionResult
    stats_before: ContextStats
    stats_after: ContextStats


class ContextManager:
    """
    Main context manager that orchestrates all compression components.
    
    This is the primary interface for the middleware. It:
    - Tracks conversation history
    - Monitors context statistics
    - Triggers compression when needed
    - Executes compression strategies
    - Manages storage of compressed content
    
    Usage:
        manager = ContextManager(config)
        
        # Add messages
        manager.add_message(Message(role=MessageRole.USER, content="Hello"))
        
        # Get compressed context for LLM
        messages = await manager.get_context()
        
        # Or use the middleware wrapper
        response = await manager.complete(messages)
    """
    
    def __init__(
        self,
        config: MiddlewareConfig = None,
        llm_adapter: BaseLLMAdapter = None,
        storage: BaseStorage = None,
    ):
        self.config = config or MiddlewareConfig()
        
        # Initialize components
        self._messages: List[Message] = []
        self._system_prompt: Optional[str] = None
        self._current_summary: Optional[StructuredSummary] = None
        
        # Statistics
        self._stats = ContextStats()
        self._compression_history: List[CompressionEvent] = []
        
        # Event handlers
        self._on_compression_callbacks: List[Callable[[CompressionEvent], Awaitable[None]]] = []
        
        # Initialize LLM adapter
        if llm_adapter:
            self._llm_adapter = llm_adapter
        elif self.config.models:
            model_config = self.config.get_model(self.config.default_model_id)
            if model_config:
                self._llm_adapter = LLMAdapterFactory.create(model_config)
            else:
                self._llm_adapter = None
        else:
            self._llm_adapter = None
        
        # Initialize summarizer adapter (may be different from main adapter)
        if self.config.summarizer_model_id and self.config.summarizer_model_id != self.config.default_model_id:
            summarizer_config = self.config.get_model(self.config.summarizer_model_id)
            if summarizer_config:
                self._summarizer_adapter = LLMAdapterFactory.create(summarizer_config)
            else:
                self._summarizer_adapter = self._llm_adapter
        else:
            self._summarizer_adapter = self._llm_adapter
        
        # Initialize storage
        if storage:
            self._storage = storage
        elif self.config.storage_backend:
            storage_kwargs = {}
            if self.config.storage_backend == "file":
                storage_kwargs["base_path"] = self.config.storage_path or ".context_storage"
            self._storage = StorageFactory.create(
                self.config.storage_backend,
                **storage_kwargs
            )
        else:
            self._storage = None
        
        # Initialize triggering engine
        triggers = self.config.triggers or create_default_triggers(
            token_threshold=self.config.max_context_ratio
        )
        self._trigger_engine = TriggeringEngine(triggers)
        
        # Initialize compression engine
        self._compression_engine = CompressionEngine(
            strategies=self.config.strategies,
            llm_adapter=self._summarizer_adapter,
            storage=self._storage
        )
        
        # If no strategies configured, use defaults
        if not self.config.strategies:
            self._compression_engine = create_default_compression_engine(
                llm_adapter=self._summarizer_adapter,
                storage=self._storage
            )
    
    # ==================== Message Management ====================
    
    def set_system_prompt(self, prompt: str):
        """Set the system prompt."""
        self._system_prompt = prompt
        self._update_stats()
    
    def add_message(self, message: Message):
        """Add a message to the conversation history."""
        # Calculate token count if not set
        if message.token_count == 0 and self._llm_adapter:
            message.token_count = self._llm_adapter.count_tokens(message.content)
        elif message.token_count == 0:
            message.token_count = len(message.content) // 4  # Rough estimate
        
        self._messages.append(message)
        self._update_stats()
    
    def add_user_message(self, content: str, **kwargs) -> Message:
        """Convenience method to add a user message."""
        msg = Message(role=MessageRole.USER, content=content, **kwargs)
        self.add_message(msg)
        return msg
    
    def add_assistant_message(self, content: str, **kwargs) -> Message:
        """Convenience method to add an assistant message."""
        msg = Message(role=MessageRole.ASSISTANT, content=content, **kwargs)
        self.add_message(msg)
        return msg
    
    def add_tool_result(
        self,
        content: str,
        tool_call_id: str,
        name: str = None,
        **kwargs
    ) -> Message:
        """Convenience method to add a tool result message."""
        msg = Message(
            role=MessageRole.TOOL_RESULT,
            content=content,
            tool_call_id=tool_call_id,
            name=name,
            **kwargs
        )
        self.add_message(msg)
        return msg
    
    def get_messages(self) -> List[Message]:
        """Get all messages (uncompressed view)."""
        return self._messages.copy()
    
    def clear_messages(self):
        """Clear all messages."""
        self._messages.clear()
        self._current_summary = None
        self._stats = ContextStats()
    
    # ==================== Context Retrieval ====================
    
    async def get_context(
        self,
        auto_compress: bool = True,
        force_compress: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Get the current context, optionally compressing if needed.
        
        Args:
            auto_compress: Whether to automatically compress if triggers fire
            force_compress: Force compression regardless of triggers
        
        Returns:
            List of messages in API-compatible format
        """
        # Check if compression is needed
        if force_compress or (auto_compress and await self._should_compress()):
            await self.compress()
        
        # Build message list
        messages = []
        
        # Add system prompt if set
        if self._system_prompt:
            messages.append({
                "role": "system",
                "content": self._system_prompt
            })
        
        # Add conversation messages
        for msg in self._messages:
            messages.append(msg.to_dict())
        
        return messages
    
    async def get_context_for_model(
        self,
        model_id: str = None,
        auto_compress: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Get context optimized for a specific model.
        
        Ensures the context fits within the model's context window.
        """
        model_config = self.config.get_model(model_id)
        if not model_config:
            return await self.get_context(auto_compress=auto_compress)
        
        context_window = model_config.context_window
        current_tokens = self._stats.total_tokens
        
        # If we're over the limit, force compression
        force_compress = current_tokens > context_window * self.config.max_context_ratio
        
        return await self.get_context(
            auto_compress=auto_compress,
            force_compress=force_compress
        )
    
    # ==================== Compression ====================
    
    async def _should_compress(self) -> bool:
        """Check if compression should be triggered."""
        if len(self._messages) < self.config.min_messages_before_compression:
            return False
        
        context_window = 128000  # Default
        if self._llm_adapter:
            context_window = self._llm_adapter.get_context_window()
        
        result = self._trigger_engine.evaluate(
            stats=self._stats,
            messages=self._messages,
            context_window=context_window
        )
        
        return result.should_compress
    
    async def compress(
        self,
        strategy: CompressionStrategy = None
    ) -> CompressionResult:
        """
        Compress the current context.
        
        Args:
            strategy: Specific strategy to use (optional)
        
        Returns:
            CompressionResult with details about the compression
        """
        if not self._messages:
            return CompressionResult(success=True, messages_affected=0)
        
        stats_before = copy.copy(self._stats)
        
        # Get context window size
        context_window = 128000
        if self._llm_adapter:
            context_window = self._llm_adapter.get_context_window()
        
        # Evaluate triggers for logging
        trigger_result = self._trigger_engine.evaluate(
            stats=self._stats,
            messages=self._messages,
            context_window=context_window
        )
        
        # Execute compression
        compressed_messages, result = await self._compression_engine.compress(
            messages=self._messages,
            system_prompt=self._system_prompt,
            keep_recent=self.config.keep_recent_messages,
            current_summary=self._current_summary,
            strategy=strategy
        )
        
        if result.success:
            self._messages = compressed_messages
            self._update_stats()
            
            # Update current summary if available
            if "structured_summary" in result.metadata:
                self._current_summary = StructuredSummary.from_dict(
                    result.metadata["structured_summary"]
                )
            
            # Record compression event
            stats_after = copy.copy(self._stats)
            event = CompressionEvent(
                timestamp=datetime.now(),
                trigger_result=trigger_result,
                compression_result=result,
                stats_before=stats_before,
                stats_after=stats_after
            )
            self._compression_history.append(event)
            
            # Notify callbacks
            await self._notify_compression(event)
            
            logger.info(
                f"Compression completed: {result.tokens_saved} tokens saved "
                f"({result.compression_ratio:.1%} reduction)"
            )
        
        return result
    
    async def _notify_compression(self, event: CompressionEvent):
        """Notify registered callbacks about compression."""
        for callback in self._on_compression_callbacks:
            try:
                await callback(event)
            except Exception as e:
                logger.error(f"Compression callback error: {e}")
    
    def on_compression(
        self,
        callback: Callable[[CompressionEvent], Awaitable[None]]
    ):
        """Register a callback to be called when compression occurs."""
        self._on_compression_callbacks.append(callback)
    
    # ==================== Statistics ====================
    
    def _update_stats(self):
        """Update context statistics."""
        self._stats.message_count = len(self._messages)
        self._stats.user_message_count = sum(
            1 for m in self._messages if m.role == MessageRole.USER
        )
        self._stats.assistant_message_count = sum(
            1 for m in self._messages if m.role == MessageRole.ASSISTANT
        )
        self._stats.tool_call_count = sum(
            1 for m in self._messages if m.tool_calls
        )
        self._stats.tool_result_count = sum(
            1 for m in self._messages 
            if m.role in (MessageRole.TOOL, MessageRole.TOOL_RESULT)
        )
        
        # Calculate token counts
        self._stats.total_tokens = sum(m.token_count for m in self._messages)
        
        if self._system_prompt:
            if self._llm_adapter:
                self._stats.system_prompt_tokens = self._llm_adapter.count_tokens(
                    self._system_prompt
                )
            else:
                self._stats.system_prompt_tokens = len(self._system_prompt) // 4
            self._stats.total_tokens += self._stats.system_prompt_tokens
    
    def get_stats(self) -> ContextStats:
        """Get current context statistics."""
        return copy.copy(self._stats)
    
    def get_compression_history(self) -> List[CompressionEvent]:
        """Get history of compression events."""
        return self._compression_history.copy()
    
    # ==================== LLM Integration ====================
    
    async def complete(
        self,
        auto_compress: bool = True,
        **kwargs
    ) -> str:
        """
        Get a completion from the LLM using the current context.
        
        This is a convenience method that:
        1. Gets the compressed context
        2. Calls the LLM
        3. Adds the response to the conversation
        
        Args:
            auto_compress: Whether to auto-compress before calling LLM
            **kwargs: Additional parameters for the LLM
        
        Returns:
            The LLM's response text
        """
        if not self._llm_adapter:
            raise RuntimeError("No LLM adapter configured")
        
        # Get context
        messages = await self.get_context(auto_compress=auto_compress)
        
        # Call LLM
        response = await self._llm_adapter.complete(messages, **kwargs)
        
        # Add response to conversation
        self.add_assistant_message(response)
        
        return response
    
    # ==================== Content Restoration ====================
    
    async def restore_content(self, reference_id: str) -> Optional[str]:
        """
        Restore compressed content by reference ID.
        
        Args:
            reference_id: The reference ID of the stored content
        
        Returns:
            The original content, or None if not found
        """
        if not self._storage:
            return None
        
        return await self._storage.retrieve(reference_id)
    
    # ==================== Serialization ====================
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize the context manager state."""
        return {
            "messages": [
                {
                    "id": m.id,
                    "role": m.role.value,
                    "content": m.content,
                    "name": m.name,
                    "tool_call_id": m.tool_call_id,
                    "tool_calls": m.tool_calls,
                    "timestamp": m.timestamp.isoformat(),
                    "token_count": m.token_count,
                    "is_compressed": m.is_compressed,
                    "original_content_ref": m.original_content_ref,
                    "compression_type": m.compression_type,
                    "metadata": m.metadata,
                }
                for m in self._messages
            ],
            "system_prompt": self._system_prompt,
            "current_summary": self._current_summary.to_dict() if self._current_summary else None,
            "stats": self._stats.to_dict(),
        }
    
    @classmethod
    def from_dict(
        cls,
        data: Dict[str, Any],
        config: MiddlewareConfig = None
    ) -> "ContextManager":
        """Deserialize a context manager from dict."""
        manager = cls(config=config)
        
        manager._system_prompt = data.get("system_prompt")
        
        if data.get("current_summary"):
            manager._current_summary = StructuredSummary.from_dict(
                data["current_summary"]
            )
        
        for msg_data in data.get("messages", []):
            msg = Message(
                id=msg_data.get("id"),
                role=MessageRole(msg_data["role"]),
                content=msg_data["content"],
                name=msg_data.get("name"),
                tool_call_id=msg_data.get("tool_call_id"),
                tool_calls=msg_data.get("tool_calls"),
                timestamp=datetime.fromisoformat(msg_data["timestamp"]) if msg_data.get("timestamp") else datetime.now(),
                token_count=msg_data.get("token_count", 0),
                is_compressed=msg_data.get("is_compressed", False),
                original_content_ref=msg_data.get("original_content_ref"),
                compression_type=msg_data.get("compression_type"),
                metadata=msg_data.get("metadata", {}),
            )
            manager._messages.append(msg)
        
        manager._update_stats()
        return manager


def create_context_manager(
    model_provider: str = "openai",
    model_name: str = "gpt-4.1-mini",
    api_key: str = None,
    base_url: str = None,
    token_threshold: float = 0.75,
    **kwargs
) -> ContextManager:
    """
    Convenience function to create a context manager with common settings.
    
    Args:
        model_provider: LLM provider (openai, anthropic, openai_compatible)
        model_name: Model name
        api_key: API key (uses env var if not provided)
        base_url: Base URL for API (optional)
        token_threshold: Token threshold for compression trigger
        **kwargs: Additional config options
    
    Returns:
        Configured ContextManager instance
    """
    model_config = ModelConfig(
        id="default",
        provider=model_provider,
        model_name=model_name,
        api_key=api_key,
        base_url=base_url,
    )
    
    triggers = create_default_triggers(token_threshold=token_threshold)
    
    config = MiddlewareConfig(
        models=[model_config],
        default_model_id="default",
        summarizer_model_id="default",
        triggers=triggers,
        max_context_ratio=token_threshold,
        **kwargs
    )
    
    return ContextManager(config=config)
