"""
Summarization-based compression strategies.

Implements various summarization approaches:
- Rolling Summary: Summarize oldest messages
- Structured Summary: Use predefined template for key information
- Iterative Summary: Incrementally update existing summary
"""
import json
import logging
from typing import List, Optional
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
    StructuredSummary,
)

logger = logging.getLogger(__name__)


# Prompt templates for summarization
ROLLING_SUMMARY_PROMPT = """You are a context compression assistant. Your task is to summarize the following conversation history while preserving all important information.

Focus on:
1. Key decisions made
2. Important facts and data
3. File paths and code references
4. Errors encountered and their resolutions
5. Current task progress and next steps

Conversation to summarize:
{conversation}

Provide a concise but comprehensive summary that captures all essential information needed to continue the task."""


STRUCTURED_SUMMARY_PROMPT = """You are a context compression assistant. Analyze the following conversation and extract key information into a structured format.

Conversation:
{conversation}

Previous summary (if any):
{previous_summary}

Extract the following information in JSON format:
{{
    "session_intent": "The overall goal or purpose of this session",
    "current_goal": "The immediate task being worked on",
    "key_decisions": ["List of important decisions made"],
    "file_modifications": [
        {{"path": "file path", "action": "created/modified/deleted", "description": "what changed"}}
    ],
    "important_facts": ["Key facts, data points, or findings"],
    "open_questions": ["Unresolved questions or issues"],
    "next_steps": ["Planned next actions"],
    "error_history": [
        {{"error": "error description", "resolution": "how it was resolved or 'unresolved'"}}
    ]
}}

Respond ONLY with the JSON object, no additional text."""


ITERATIVE_SUMMARY_PROMPT = """You are a context compression assistant. Update the existing summary with new information from the recent conversation.

Existing Summary:
{existing_summary}

New Conversation to Incorporate:
{new_conversation}

Update the summary to include new information while keeping the structure. Merge new decisions, facts, and changes with existing ones. Remove outdated information if it has been superseded.

Provide the updated summary in the same JSON format as the input."""


class RollingSummaryStrategy(BaseCompressionStrategy):
    """
    Rolling summary strategy.
    
    Summarizes the oldest portion of the conversation history
    and replaces it with a summary message.
    """
    
    strategy_type = CompressionStrategy.ROLLING_SUMMARY
    
    async def compress(
        self,
        context: CompressionContext
    ) -> tuple[List[Message], CompressionResult]:
        """Compress using rolling summary."""
        messages = context.messages
        keep_recent = context.keep_recent
        
        # Split messages
        to_compress, to_keep = self.get_messages_to_compress(messages, keep_recent)
        
        if not to_compress:
            return messages, CompressionResult(
                success=True,
                strategy_used=self.strategy_type,
                original_token_count=self.calculate_token_count(messages),
                compressed_token_count=self.calculate_token_count(messages),
                messages_affected=0
            )
        
        original_tokens = self.calculate_token_count(to_compress)
        
        # Build conversation text for summarization
        conversation_text = self._format_conversation(to_compress)
        
        # Generate summary using LLM
        if context.llm_adapter:
            prompt = ROLLING_SUMMARY_PROMPT.format(conversation=conversation_text)
            summary_text = await context.llm_adapter.complete([
                {"role": "user", "content": prompt}
            ])
        else:
            # Fallback: simple truncation
            summary_text = f"[Summary of {len(to_compress)} messages]"
        
        # Create summary message
        summary_message = Message(
            role=MessageRole.SYSTEM,
            content=f"[Conversation Summary]\n{summary_text}",
            timestamp=datetime.now(),
            is_compressed=True,
            compression_type="rolling_summary"
        )
        
        # Calculate token count for summary
        if context.llm_adapter:
            summary_message.token_count = context.llm_adapter.count_tokens(summary_message.content)
        else:
            summary_message.token_count = len(summary_message.content) // 4  # Rough estimate
        
        # Build compressed message list
        compressed_messages = [summary_message] + to_keep
        compressed_tokens = self.calculate_token_count(compressed_messages)
        
        return compressed_messages, CompressionResult(
            success=True,
            strategy_used=self.strategy_type,
            original_token_count=original_tokens + self.calculate_token_count(to_keep),
            compressed_token_count=compressed_tokens,
            messages_affected=len(to_compress),
            summary_generated=summary_text
        )
    
    def _format_conversation(self, messages: List[Message]) -> str:
        """Format messages into a readable conversation string."""
        lines = []
        for msg in messages:
            role = msg.role.value.upper()
            content = msg.content[:2000] if len(msg.content) > 2000 else msg.content
            lines.append(f"[{role}]: {content}")
        return "\n\n".join(lines)


class StructuredSummaryStrategy(BaseCompressionStrategy):
    """
    Structured summary strategy.
    
    Extracts key information into a predefined structure,
    ensuring important details are preserved.
    """
    
    strategy_type = CompressionStrategy.STRUCTURED_SUMMARY
    
    async def compress(
        self,
        context: CompressionContext
    ) -> tuple[List[Message], CompressionResult]:
        """Compress using structured summary."""
        messages = context.messages
        keep_recent = context.keep_recent
        
        to_compress, to_keep = self.get_messages_to_compress(messages, keep_recent)
        
        if not to_compress:
            return messages, CompressionResult(
                success=True,
                strategy_used=self.strategy_type,
                original_token_count=self.calculate_token_count(messages),
                compressed_token_count=self.calculate_token_count(messages),
                messages_affected=0
            )
        
        original_tokens = self.calculate_token_count(to_compress)
        
        # Build conversation text
        conversation_text = self._format_conversation(to_compress)
        
        # Get previous summary if exists
        previous_summary = ""
        if context.current_summary:
            previous_summary = json.dumps(context.current_summary.to_dict(), indent=2)
        
        # Generate structured summary
        if context.llm_adapter:
            prompt = STRUCTURED_SUMMARY_PROMPT.format(
                conversation=conversation_text,
                previous_summary=previous_summary or "None"
            )
            response = await context.llm_adapter.complete([
                {"role": "user", "content": prompt}
            ])
            
            # Parse JSON response
            try:
                # Clean up response (remove markdown code blocks if present)
                response = response.strip()
                if response.startswith("```"):
                    response = response.split("```")[1]
                    if response.startswith("json"):
                        response = response[4:]
                
                summary_data = json.loads(response)
                structured_summary = StructuredSummary.from_dict(summary_data)
            except json.JSONDecodeError as e:
                logger.warning(f"Failed to parse structured summary: {e}")
                structured_summary = StructuredSummary(
                    session_intent="Unable to parse structured summary",
                    important_facts=[response[:500]]
                )
        else:
            structured_summary = StructuredSummary(
                session_intent=f"Summary of {len(to_compress)} messages"
            )
        
        # Create summary message
        summary_content = structured_summary.to_markdown()
        summary_message = Message(
            role=MessageRole.SYSTEM,
            content=f"[Structured Context Summary]\n{summary_content}",
            timestamp=datetime.now(),
            is_compressed=True,
            compression_type="structured_summary",
            metadata={"structured_summary": structured_summary.to_dict()}
        )
        
        if context.llm_adapter:
            summary_message.token_count = context.llm_adapter.count_tokens(summary_message.content)
        else:
            summary_message.token_count = len(summary_message.content) // 4
        
        compressed_messages = [summary_message] + to_keep
        compressed_tokens = self.calculate_token_count(compressed_messages)
        
        return compressed_messages, CompressionResult(
            success=True,
            strategy_used=self.strategy_type,
            original_token_count=original_tokens + self.calculate_token_count(to_keep),
            compressed_token_count=compressed_tokens,
            messages_affected=len(to_compress),
            summary_generated=summary_content,
            metadata={"structured_summary": structured_summary.to_dict()}
        )
    
    def _format_conversation(self, messages: List[Message]) -> str:
        """Format messages for summarization."""
        lines = []
        for msg in messages:
            role = msg.role.value.upper()
            content = msg.content[:3000] if len(msg.content) > 3000 else msg.content
            lines.append(f"[{role}]: {content}")
        return "\n\n".join(lines)


class IterativeSummaryStrategy(BaseCompressionStrategy):
    """
    Iterative summary strategy.
    
    Incrementally updates an existing summary with new information,
    rather than regenerating from scratch each time.
    """
    
    strategy_type = CompressionStrategy.ITERATIVE_SUMMARY
    
    async def compress(
        self,
        context: CompressionContext
    ) -> tuple[List[Message], CompressionResult]:
        """Compress using iterative summary update."""
        messages = context.messages
        keep_recent = context.keep_recent
        
        to_compress, to_keep = self.get_messages_to_compress(messages, keep_recent)
        
        if not to_compress:
            return messages, CompressionResult(
                success=True,
                strategy_used=self.strategy_type,
                original_token_count=self.calculate_token_count(messages),
                compressed_token_count=self.calculate_token_count(messages),
                messages_affected=0
            )
        
        original_tokens = self.calculate_token_count(to_compress)
        
        # Check if we have an existing summary to update
        existing_summary = context.current_summary
        
        if existing_summary and context.llm_adapter:
            # Update existing summary
            new_conversation = self._format_conversation(to_compress)
            existing_json = json.dumps(existing_summary.to_dict(), indent=2)
            
            prompt = ITERATIVE_SUMMARY_PROMPT.format(
                existing_summary=existing_json,
                new_conversation=new_conversation
            )
            
            response = await context.llm_adapter.complete([
                {"role": "user", "content": prompt}
            ])
            
            try:
                response = response.strip()
                if response.startswith("```"):
                    response = response.split("```")[1]
                    if response.startswith("json"):
                        response = response[4:]
                
                updated_data = json.loads(response)
                updated_summary = StructuredSummary.from_dict(updated_data)
            except json.JSONDecodeError:
                # Fall back to structured summary
                logger.warning("Failed to parse iterative summary, falling back to structured")
                structured_strategy = StructuredSummaryStrategy(self.config)
                return await structured_strategy.compress(context)
        else:
            # No existing summary, create new one using structured strategy
            structured_strategy = StructuredSummaryStrategy(self.config)
            return await structured_strategy.compress(context)
        
        # Create updated summary message
        summary_content = updated_summary.to_markdown()
        summary_message = Message(
            role=MessageRole.SYSTEM,
            content=f"[Context Summary - Updated]\n{summary_content}",
            timestamp=datetime.now(),
            is_compressed=True,
            compression_type="iterative_summary",
            metadata={"structured_summary": updated_summary.to_dict()}
        )
        
        if context.llm_adapter:
            summary_message.token_count = context.llm_adapter.count_tokens(summary_message.content)
        else:
            summary_message.token_count = len(summary_message.content) // 4
        
        compressed_messages = [summary_message] + to_keep
        compressed_tokens = self.calculate_token_count(compressed_messages)
        
        return compressed_messages, CompressionResult(
            success=True,
            strategy_used=self.strategy_type,
            original_token_count=original_tokens + self.calculate_token_count(to_keep),
            compressed_token_count=compressed_tokens,
            messages_affected=len(to_compress),
            summary_generated=summary_content,
            metadata={"structured_summary": updated_summary.to_dict()}
        )
    
    def _format_conversation(self, messages: List[Message]) -> str:
        """Format messages for summarization."""
        lines = []
        for msg in messages:
            role = msg.role.value.upper()
            content = msg.content[:2000] if len(msg.content) > 2000 else msg.content
            lines.append(f"[{role}]: {content}")
        return "\n\n".join(lines)


# Register strategies
StrategyRegistry.register(CompressionStrategy.ROLLING_SUMMARY, RollingSummaryStrategy)
StrategyRegistry.register(CompressionStrategy.STRUCTURED_SUMMARY, StructuredSummaryStrategy)
StrategyRegistry.register(CompressionStrategy.ITERATIVE_SUMMARY, IterativeSummaryStrategy)
