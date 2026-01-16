"""
Compression Engine - Orchestrates multiple compression strategies.
"""
import logging
from typing import List, Optional, Dict, Any
from datetime import datetime

from .base import (
    BaseCompressionStrategy,
    CompressionContext,
    StrategyRegistry,
)
from ..types import (
    Message,
    CompressionResult,
    CompressionStrategy,
    StrategyConfig,
    StructuredSummary,
)

logger = logging.getLogger(__name__)


class CompressionEngine:
    """
    Main compression engine that orchestrates multiple strategies.
    
    Supports:
    - Single strategy execution
    - Strategy pipeline (multiple strategies in sequence)
    - Automatic strategy selection based on context
    """
    
    def __init__(
        self,
        strategies: List[StrategyConfig] = None,
        llm_adapter=None,
        storage=None
    ):
        self.strategy_configs = strategies or []
        self.llm_adapter = llm_adapter
        self.storage = storage
        self._strategies: Dict[CompressionStrategy, BaseCompressionStrategy] = {}
        
        # Initialize strategies
        for config in self.strategy_configs:
            if config.enabled:
                self._strategies[config.strategy] = StrategyRegistry.create(
                    config.strategy, config
                )
    
    def add_strategy(self, config: StrategyConfig):
        """Add a compression strategy."""
        self.strategy_configs.append(config)
        if config.enabled:
            self._strategies[config.strategy] = StrategyRegistry.create(
                config.strategy, config
            )
    
    def remove_strategy(self, strategy_type: CompressionStrategy):
        """Remove a compression strategy."""
        self.strategy_configs = [
            c for c in self.strategy_configs if c.strategy != strategy_type
        ]
        self._strategies.pop(strategy_type, None)
    
    def set_llm_adapter(self, adapter):
        """Set the LLM adapter for summarization strategies."""
        self.llm_adapter = adapter
    
    def set_storage(self, storage):
        """Set the storage backend for restorable content."""
        self.storage = storage
    
    async def compress(
        self,
        messages: List[Message],
        system_prompt: Optional[str] = None,
        keep_recent: int = 5,
        current_summary: Optional[StructuredSummary] = None,
        strategy: Optional[CompressionStrategy] = None,
        **kwargs
    ) -> tuple[List[Message], CompressionResult]:
        """
        Compress messages using configured strategies.
        
        Args:
            messages: List of messages to compress
            system_prompt: System prompt (will be preserved)
            keep_recent: Number of recent messages to keep uncompressed
            current_summary: Existing summary for iterative strategies
            strategy: Specific strategy to use (optional)
            **kwargs: Additional parameters passed to strategies
        
        Returns:
            Tuple of (compressed_messages, compression_result)
        """
        if not messages:
            return messages, CompressionResult(
                success=True,
                messages_affected=0
            )
        
        # Build compression context
        context = CompressionContext(
            messages=messages,
            system_prompt=system_prompt,
            keep_recent=keep_recent,
            current_summary=current_summary,
            llm_adapter=self.llm_adapter,
            storage=self.storage,
            metadata=kwargs
        )
        
        # If specific strategy requested, use only that
        if strategy:
            return await self._execute_single_strategy(strategy, context)
        
        # Otherwise, execute strategy pipeline
        return await self._execute_pipeline(context)
    
    async def _execute_single_strategy(
        self,
        strategy_type: CompressionStrategy,
        context: CompressionContext
    ) -> tuple[List[Message], CompressionResult]:
        """Execute a single compression strategy."""
        if strategy_type not in self._strategies:
            # Try to create it on the fly
            try:
                strategy = StrategyRegistry.create(strategy_type)
            except ValueError:
                logger.error(f"Strategy not available: {strategy_type}")
                return context.messages, CompressionResult(
                    success=False,
                    error_message=f"Strategy not available: {strategy_type}"
                )
        else:
            strategy = self._strategies[strategy_type]
        
        try:
            return await strategy.compress(context)
        except Exception as e:
            logger.error(f"Strategy {strategy_type} failed: {e}")
            return context.messages, CompressionResult(
                success=False,
                strategy_used=strategy_type,
                error_message=str(e)
            )
    
    async def _execute_pipeline(
        self,
        context: CompressionContext
    ) -> tuple[List[Message], CompressionResult]:
        """Execute compression strategy pipeline."""
        if not self._strategies:
            return context.messages, CompressionResult(
                success=True,
                messages_affected=0
            )
        
        # Sort strategies by priority
        sorted_configs = sorted(
            [c for c in self.strategy_configs if c.enabled],
            key=lambda c: c.priority,
            reverse=True
        )
        
        current_messages = context.messages
        total_original_tokens = sum(m.token_count for m in current_messages)
        total_affected = 0
        all_refs = []
        last_summary = None
        strategies_used = []
        
        for config in sorted_configs:
            strategy = self._strategies.get(config.strategy)
            if not strategy:
                continue
            
            # Update context with current messages
            context.messages = current_messages
            
            try:
                compressed, result = await strategy.compress(context)
                
                if result.success and result.messages_affected > 0:
                    current_messages = compressed
                    total_affected += result.messages_affected
                    strategies_used.append(config.strategy)
                    
                    if result.stored_references:
                        all_refs.extend(result.stored_references)
                    
                    if result.summary_generated:
                        last_summary = result.summary_generated
                    
                    # Update current summary for iterative strategies
                    if "structured_summary" in result.metadata:
                        context.current_summary = StructuredSummary.from_dict(
                            result.metadata["structured_summary"]
                        )
                    
                    logger.info(
                        f"Strategy {config.strategy.value} compressed "
                        f"{result.messages_affected} messages, "
                        f"saved {result.tokens_saved} tokens"
                    )
            except Exception as e:
                logger.error(f"Strategy {config.strategy} failed in pipeline: {e}")
                continue
        
        final_tokens = sum(m.token_count for m in current_messages)
        
        return current_messages, CompressionResult(
            success=True,
            strategy_used=strategies_used[0] if strategies_used else None,
            original_token_count=total_original_tokens,
            compressed_token_count=final_tokens,
            messages_affected=total_affected,
            summary_generated=last_summary,
            stored_references=all_refs,
            metadata={
                "strategies_executed": [s.value for s in strategies_used],
                "pipeline_length": len(sorted_configs)
            }
        )
    
    async def compress_with_auto_strategy(
        self,
        messages: List[Message],
        context_stats: Dict[str, Any],
        **kwargs
    ) -> tuple[List[Message], CompressionResult]:
        """
        Automatically select and apply the best compression strategy
        based on context analysis.
        """
        # Analyze context to determine best strategy
        tool_result_count = sum(
            1 for m in messages 
            if m.role in (MessageRole.TOOL, MessageRole.TOOL_RESULT)
        )
        large_content_count = sum(
            1 for m in messages if len(m.content) > 1000
        )
        total_messages = len(messages)
        
        # Strategy selection logic
        selected_strategies = []
        
        # If many tool results, prioritize tool output clearing
        if tool_result_count > 5:
            selected_strategies.append(CompressionStrategy.TOOL_OUTPUT_CLEARING)
        
        # If large content blocks, use restorable content
        if large_content_count > 3:
            selected_strategies.append(CompressionStrategy.RESTORABLE_CONTENT)
        
        # If still need compression, use summarization
        if not selected_strategies or total_messages > 20:
            # Use iterative if we have existing summary
            if kwargs.get("current_summary"):
                selected_strategies.append(CompressionStrategy.ITERATIVE_SUMMARY)
            else:
                selected_strategies.append(CompressionStrategy.STRUCTURED_SUMMARY)
        
        # Execute selected strategies
        context = CompressionContext(
            messages=messages,
            llm_adapter=self.llm_adapter,
            storage=self.storage,
            **kwargs
        )
        
        current_messages = messages
        combined_result = CompressionResult(success=True)
        
        for strategy_type in selected_strategies:
            strategy = StrategyRegistry.create(strategy_type)
            context.messages = current_messages
            
            try:
                compressed, result = await strategy.compress(context)
                if result.success:
                    current_messages = compressed
                    combined_result.messages_affected += result.messages_affected
                    combined_result.tokens_saved += result.tokens_saved
            except Exception as e:
                logger.warning(f"Auto-strategy {strategy_type} failed: {e}")
        
        combined_result.metadata["auto_selected_strategies"] = [
            s.value for s in selected_strategies
        ]
        
        return current_messages, combined_result


def create_default_compression_engine(
    llm_adapter=None,
    storage=None
) -> CompressionEngine:
    """Create a compression engine with default strategy configuration."""
    default_strategies = [
        StrategyConfig(
            strategy=CompressionStrategy.TOOL_OUTPUT_CLEARING,
            enabled=True,
            priority=10,
            params={"keep_last_n": 3, "remove_completely": False}
        ),
        StrategyConfig(
            strategy=CompressionStrategy.RESTORABLE_CONTENT,
            enabled=True,
            priority=8,
            params={"min_content_length": 1000}
        ),
        StrategyConfig(
            strategy=CompressionStrategy.STRUCTURED_SUMMARY,
            enabled=True,
            priority=5,
            params={}
        ),
    ]
    
    return CompressionEngine(
        strategies=default_strategies,
        llm_adapter=llm_adapter,
        storage=storage
    )


# Import MessageRole for auto strategy
from ..types import MessageRole
