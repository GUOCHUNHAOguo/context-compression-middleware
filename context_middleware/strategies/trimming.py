"""
Trimming-based compression strategies.

Implements strategies that remove or replace content:
- Tool Output Clearing: Remove old tool call results
- Restorable Content: Replace large content with references
"""
import re
import hashlib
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
    MessageRole,
    CompressionResult,
    CompressionStrategy,
)

logger = logging.getLogger(__name__)


class ToolOutputClearingStrategy(BaseCompressionStrategy):
    """
    Tool output clearing strategy.
    
    Removes or truncates tool call results from older messages,
    keeping only the most recent tool outputs.
    """
    
    strategy_type = CompressionStrategy.TOOL_OUTPUT_CLEARING
    
    def __init__(self, config=None):
        super().__init__(config)
        # Number of recent tool results to keep in full
        self.keep_last_n = self.params.get("keep_last_n", 3)
        # Maximum length for truncated tool outputs
        self.truncate_length = self.params.get("truncate_length", 200)
        # Whether to completely remove or just truncate
        self.remove_completely = self.params.get("remove_completely", False)
    
    async def compress(
        self,
        context: CompressionContext
    ) -> tuple[List[Message], CompressionResult]:
        """Compress by clearing old tool outputs."""
        messages = context.messages
        
        # Find all tool result messages
        tool_result_indices = [
            i for i, msg in enumerate(messages)
            if msg.role in (MessageRole.TOOL, MessageRole.TOOL_RESULT)
        ]
        
        if len(tool_result_indices) <= self.keep_last_n:
            # Not enough tool results to compress
            return messages, CompressionResult(
                success=True,
                strategy_used=self.strategy_type,
                original_token_count=self.calculate_token_count(messages),
                compressed_token_count=self.calculate_token_count(messages),
                messages_affected=0
            )
        
        # Indices of tool results to compress (all except last N)
        indices_to_compress = tool_result_indices[:-self.keep_last_n] if self.keep_last_n > 0 else tool_result_indices
        
        original_tokens = self.calculate_token_count(messages)
        compressed_messages = []
        affected_count = 0
        
        for i, msg in enumerate(messages):
            if i in indices_to_compress:
                if self.remove_completely:
                    # Create a placeholder message
                    placeholder = Message(
                        id=msg.id,
                        role=msg.role,
                        content=f"[Tool output cleared - {len(msg.content)} chars]",
                        name=msg.name,
                        tool_call_id=msg.tool_call_id,
                        timestamp=msg.timestamp,
                        is_compressed=True,
                        original_content_ref=msg.id,
                        compression_type="tool_output_cleared"
                    )
                    
                    # Store original content if storage is available
                    if context.storage:
                        await context.storage.store(msg.id, msg.content)
                    
                    compressed_messages.append(placeholder)
                else:
                    # Truncate the content
                    truncated_content = self._truncate_content(msg.content)
                    truncated_msg = Message(
                        id=msg.id,
                        role=msg.role,
                        content=truncated_content,
                        name=msg.name,
                        tool_call_id=msg.tool_call_id,
                        timestamp=msg.timestamp,
                        is_compressed=True,
                        original_content_ref=msg.id if context.storage else None,
                        compression_type="tool_output_truncated"
                    )
                    
                    if context.storage:
                        await context.storage.store(msg.id, msg.content)
                    
                    compressed_messages.append(truncated_msg)
                
                affected_count += 1
            else:
                compressed_messages.append(msg)
        
        # Update token counts
        if context.llm_adapter:
            for msg in compressed_messages:
                if msg.is_compressed:
                    msg.token_count = context.llm_adapter.count_tokens(msg.content)
        
        compressed_tokens = self.calculate_token_count(compressed_messages)
        
        return compressed_messages, CompressionResult(
            success=True,
            strategy_used=self.strategy_type,
            original_token_count=original_tokens,
            compressed_token_count=compressed_tokens,
            messages_affected=affected_count
        )
    
    def _truncate_content(self, content: str) -> str:
        """Truncate content to specified length."""
        if len(content) <= self.truncate_length:
            return content
        
        # Keep beginning and end
        half_length = self.truncate_length // 2
        return f"{content[:half_length]}\n...[truncated {len(content) - self.truncate_length} chars]...\n{content[-half_length:]}"


class RestorableContentStrategy(BaseCompressionStrategy):
    """
    Restorable content replacement strategy.
    
    Identifies large content blocks (file contents, web pages, etc.)
    and replaces them with references that can be restored later.
    """
    
    strategy_type = CompressionStrategy.RESTORABLE_CONTENT
    
    def __init__(self, config=None):
        super().__init__(config)
        # Minimum content length to consider for replacement
        self.min_content_length = self.params.get("min_content_length", 1000)
        # Patterns that indicate restorable content
        self.restorable_patterns = self.params.get("restorable_patterns", [
            r"```[\s\S]{500,}```",  # Large code blocks
            r"<html[\s\S]{500,}</html>",  # HTML content
            r"\{[\s\S]{500,}\}",  # Large JSON objects
        ])
    
    async def compress(
        self,
        context: CompressionContext
    ) -> tuple[List[Message], CompressionResult]:
        """Compress by replacing large content with references."""
        messages = context.messages
        keep_recent = context.keep_recent
        
        # Only process messages outside the keep_recent window
        if len(messages) <= keep_recent:
            return messages, CompressionResult(
                success=True,
                strategy_used=self.strategy_type,
                original_token_count=self.calculate_token_count(messages),
                compressed_token_count=self.calculate_token_count(messages),
                messages_affected=0
            )
        
        original_tokens = self.calculate_token_count(messages)
        compressed_messages = []
        affected_count = 0
        stored_refs = []
        
        for i, msg in enumerate(messages):
            # Skip recent messages
            if i >= len(messages) - keep_recent:
                compressed_messages.append(msg)
                continue
            
            # Check if message has large content
            if len(msg.content) >= self.min_content_length:
                # Try to identify and replace restorable content
                new_content, refs = await self._process_content(
                    msg.content, msg.id, context.storage
                )
                
                if refs:
                    compressed_msg = Message(
                        id=msg.id,
                        role=msg.role,
                        content=new_content,
                        name=msg.name,
                        tool_call_id=msg.tool_call_id,
                        tool_calls=msg.tool_calls,
                        timestamp=msg.timestamp,
                        is_compressed=True,
                        original_content_ref=msg.id,
                        compression_type="restorable_content",
                        metadata={**msg.metadata, "content_refs": refs}
                    )
                    compressed_messages.append(compressed_msg)
                    affected_count += 1
                    stored_refs.extend(refs)
                else:
                    compressed_messages.append(msg)
            else:
                compressed_messages.append(msg)
        
        # Update token counts
        if context.llm_adapter:
            for msg in compressed_messages:
                if msg.is_compressed:
                    msg.token_count = context.llm_adapter.count_tokens(msg.content)
        
        compressed_tokens = self.calculate_token_count(compressed_messages)
        
        return compressed_messages, CompressionResult(
            success=True,
            strategy_used=self.strategy_type,
            original_token_count=original_tokens,
            compressed_token_count=compressed_tokens,
            messages_affected=affected_count,
            stored_references=stored_refs
        )
    
    async def _process_content(
        self,
        content: str,
        message_id: str,
        storage: Optional[Any]
    ) -> tuple[str, List[str]]:
        """Process content and replace large blocks with references."""
        refs = []
        new_content = content
        
        # Check for file paths and URLs that indicate restorable content
        file_patterns = [
            (r"File: ([^\n]+)\n```[\s\S]*?```", "file"),
            (r"URL: (https?://[^\s]+)[\s\S]*?(?=URL:|$)", "url"),
            (r"```(\w+)?\n([\s\S]{500,}?)```", "code_block"),
        ]
        
        for pattern, content_type in file_patterns:
            matches = list(re.finditer(pattern, content))
            for match in reversed(matches):  # Process in reverse to maintain positions
                matched_text = match.group(0)
                
                if len(matched_text) >= self.min_content_length:
                    # Generate reference ID
                    ref_id = self._generate_ref_id(matched_text)
                    
                    # Store content if storage is available
                    if storage:
                        await storage.store(ref_id, matched_text)
                    
                    # Create reference placeholder
                    if content_type == "file":
                        file_path = match.group(1)
                        placeholder = f"[Content from file: {file_path} - ref:{ref_id}]"
                    elif content_type == "url":
                        url = match.group(1)
                        placeholder = f"[Content from URL: {url} - ref:{ref_id}]"
                    else:
                        lang = match.group(1) or "text"
                        placeholder = f"[Code block ({lang}, {len(matched_text)} chars) - ref:{ref_id}]"
                    
                    new_content = new_content[:match.start()] + placeholder + new_content[match.end():]
                    refs.append(ref_id)
        
        # If no patterns matched but content is still large, store the whole thing
        if not refs and len(content) >= self.min_content_length * 2:
            ref_id = self._generate_ref_id(content)
            if storage:
                await storage.store(ref_id, content)
            
            # Create a summary placeholder
            preview = content[:200].replace("\n", " ")
            new_content = f"[Large content ({len(content)} chars): {preview}... - ref:{ref_id}]"
            refs.append(ref_id)
        
        return new_content, refs
    
    def _generate_ref_id(self, content: str) -> str:
        """Generate a unique reference ID for content."""
        content_hash = hashlib.md5(content.encode()).hexdigest()[:12]
        return f"ref_{content_hash}"


# Register strategies
StrategyRegistry.register(CompressionStrategy.TOOL_OUTPUT_CLEARING, ToolOutputClearingStrategy)
StrategyRegistry.register(CompressionStrategy.RESTORABLE_CONTENT, RestorableContentStrategy)
