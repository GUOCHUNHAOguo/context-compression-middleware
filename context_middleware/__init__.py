"""
Context Compression Middleware

A smart context compression middleware for LLM-based agents.
Supports multiple compression strategies, intelligent triggering,
and various LLM providers.

Usage:
    from context_middleware import ContextManager, create_context_manager
    
    # Quick start
    manager = create_context_manager(
        model_provider="openai",
        model_name="gpt-4.1-mini",
        token_threshold=0.75
    )
    
    # Add messages
    manager.add_user_message("Hello, how are you?")
    
    # Get compressed context
    context = await manager.get_context()
    
    # Or use the complete method
    response = await manager.complete()
"""

__version__ = "0.1.0"
__author__ = "Manus AI"

from .types import (
    Message,
    MessageRole,
    ContextStats,
    CompressionResult,
    CompressionStrategy,
    TriggerType,
    TriggerCondition,
    StrategyConfig,
    StructuredSummary,
    ModelConfig,
    MiddlewareConfig,
)

from .manager import (
    ContextManager,
    CompressionEvent,
    create_context_manager,
)

from .models import (
    BaseLLMAdapter,
    LLMAdapterFactory,
    TokenCounter,
    OpenAIAdapter,
    OpenAICompatibleAdapter,
)

from .triggers import (
    TriggeringEngine,
    TriggerResult,
    create_default_triggers,
)

from .strategies import (
    CompressionEngine,
    BaseCompressionStrategy,
    StrategyRegistry,
    create_default_compression_engine,
)

from .storage import (
    BaseStorage,
    MemoryStorage,
    FileStorage,
    StorageFactory,
)

__all__ = [
    # Version
    "__version__",
    # Types
    "Message",
    "MessageRole",
    "ContextStats",
    "CompressionResult",
    "CompressionStrategy",
    "TriggerType",
    "TriggerCondition",
    "StrategyConfig",
    "StructuredSummary",
    "ModelConfig",
    "MiddlewareConfig",
    # Manager
    "ContextManager",
    "CompressionEvent",
    "create_context_manager",
    # Models
    "BaseLLMAdapter",
    "LLMAdapterFactory",
    "TokenCounter",
    "OpenAIAdapter",
    "OpenAICompatibleAdapter",
    # Triggers
    "TriggeringEngine",
    "TriggerResult",
    "create_default_triggers",
    # Strategies
    "CompressionEngine",
    "BaseCompressionStrategy",
    "StrategyRegistry",
    "create_default_compression_engine",
    # Storage
    "BaseStorage",
    "MemoryStorage",
    "FileStorage",
    "StorageFactory",
]
