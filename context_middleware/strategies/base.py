"""
Base classes for compression strategies.
"""
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, TYPE_CHECKING
from dataclasses import dataclass, field
import logging

from ..types import (
    Message,
    CompressionResult,
    CompressionStrategy,
    StrategyConfig,
    StructuredSummary,
)

if TYPE_CHECKING:
    from ..models.base import BaseLLMAdapter
    from ..storage.base import BaseStorage

logger = logging.getLogger(__name__)


@dataclass
class CompressionContext:
    """Context passed to compression strategies."""
    messages: List[Message]
    system_prompt: Optional[str] = None
    keep_recent: int = 5
    current_summary: Optional[StructuredSummary] = None
    llm_adapter: Optional["BaseLLMAdapter"] = None
    storage: Optional["BaseStorage"] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseCompressionStrategy(ABC):
    """Abstract base class for compression strategies."""
    
    strategy_type: CompressionStrategy = None
    
    def __init__(self, config: StrategyConfig = None):
        self.config = config or StrategyConfig(strategy=self.strategy_type)
        self.params = self.config.params
    
    @abstractmethod
    async def compress(
        self,
        context: CompressionContext
    ) -> tuple[List[Message], CompressionResult]:
        """
        Compress the messages in the context.
        
        Returns:
            Tuple of (compressed_messages, compression_result)
        """
        pass
    
    def get_messages_to_compress(
        self,
        messages: List[Message],
        keep_recent: int = 5
    ) -> tuple[List[Message], List[Message]]:
        """
        Split messages into those to compress and those to keep.
        
        Returns:
            Tuple of (messages_to_compress, messages_to_keep)
        """
        if len(messages) <= keep_recent:
            return [], messages
        
        split_point = len(messages) - keep_recent
        return messages[:split_point], messages[split_point:]
    
    def calculate_token_count(self, messages: List[Message]) -> int:
        """Calculate total token count for messages."""
        return sum(msg.token_count for msg in messages)


class StrategyRegistry:
    """Registry for compression strategies."""
    
    _strategies: Dict[CompressionStrategy, type] = {}
    
    @classmethod
    def register(cls, strategy_type: CompressionStrategy, strategy_class: type):
        """Register a strategy class."""
        cls._strategies[strategy_type] = strategy_class
    
    @classmethod
    def get(cls, strategy_type: CompressionStrategy) -> Optional[type]:
        """Get a strategy class by type."""
        return cls._strategies.get(strategy_type)
    
    @classmethod
    def create(
        cls,
        strategy_type: CompressionStrategy,
        config: StrategyConfig = None
    ) -> BaseCompressionStrategy:
        """Create a strategy instance."""
        strategy_class = cls.get(strategy_type)
        if not strategy_class:
            raise ValueError(f"Unknown strategy type: {strategy_type}")
        return strategy_class(config)
    
    @classmethod
    def available_strategies(cls) -> List[CompressionStrategy]:
        """Get list of available strategies."""
        return list(cls._strategies.keys())
