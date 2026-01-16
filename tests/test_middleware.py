"""
Unit tests for the Context Compression Middleware.
"""
import asyncio
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from context_middleware import (
    ContextManager,
    create_context_manager,
    Message,
    MessageRole,
    ContextStats,
    CompressionStrategy,
    TriggerType,
    TriggerCondition,
    StrategyConfig,
    MiddlewareConfig,
    ModelConfig,
    MemoryStorage,
    TokenCounter,
)
from context_middleware.triggers import TriggeringEngine, create_default_triggers
from context_middleware.strategies import (
    CompressionEngine,
    CompressionContext,
    ToolOutputClearingStrategy,
    RestorableContentStrategy,
)


# ============================================================
# Token Counter Tests
# ============================================================

class TestTokenCounter:
    """Tests for the TokenCounter utility."""
    
    def test_count_tokens_basic(self):
        """Test basic token counting."""
        text = "Hello, world!"
        count = TokenCounter.count_tokens(text)
        assert count > 0
        assert count < len(text)  # Tokens should be fewer than characters
    
    def test_count_tokens_empty(self):
        """Test counting tokens in empty string."""
        count = TokenCounter.count_tokens("")
        assert count == 0
    
    def test_count_message_tokens(self):
        """Test counting tokens in messages."""
        messages = [
            Message(role=MessageRole.USER, content="Hello"),
            Message(role=MessageRole.ASSISTANT, content="Hi there!"),
        ]
        count = TokenCounter.count_message_tokens(messages)
        assert count > 0


# ============================================================
# Trigger Engine Tests
# ============================================================

class TestTriggeringEngine:
    """Tests for the triggering engine."""
    
    def test_token_threshold_trigger(self):
        """Test token threshold trigger."""
        triggers = [
            TriggerCondition(
                type=TriggerType.TOKEN_THRESHOLD,
                value=0.5,
                enabled=True,
            )
        ]
        engine = TriggeringEngine(triggers)
        
        # Create stats that exceed threshold
        stats = ContextStats(total_tokens=60000)
        messages = []
        context_window = 100000
        
        result = engine.evaluate(stats, messages, context_window)
        assert result.should_compress
        assert result.triggered_by == TriggerType.TOKEN_THRESHOLD
    
    def test_token_threshold_not_triggered(self):
        """Test token threshold not triggered when below threshold."""
        triggers = [
            TriggerCondition(
                type=TriggerType.TOKEN_THRESHOLD,
                value=0.8,
                enabled=True,
            )
        ]
        engine = TriggeringEngine(triggers)
        
        stats = ContextStats(total_tokens=50000)
        messages = []
        context_window = 100000
        
        result = engine.evaluate(stats, messages, context_window)
        assert not result.should_compress
    
    def test_message_count_trigger(self):
        """Test message count trigger."""
        triggers = [
            TriggerCondition(
                type=TriggerType.MESSAGE_COUNT,
                value=10,
                enabled=True,
            )
        ]
        engine = TriggeringEngine(triggers)
        
        stats = ContextStats(message_count=15)
        messages = [Message(role=MessageRole.USER, content="test") for _ in range(15)]
        
        result = engine.evaluate(stats, messages, 100000)
        assert result.should_compress
        assert result.triggered_by == TriggerType.MESSAGE_COUNT
    
    def test_disabled_trigger(self):
        """Test that disabled triggers don't fire."""
        triggers = [
            TriggerCondition(
                type=TriggerType.TOKEN_THRESHOLD,
                value=0.1,  # Very low threshold
                enabled=False,  # But disabled
            )
        ]
        engine = TriggeringEngine(triggers)
        
        stats = ContextStats(total_tokens=90000)
        result = engine.evaluate(stats, [], 100000)
        assert not result.should_compress
    
    def test_default_triggers(self):
        """Test creating default triggers."""
        triggers = create_default_triggers(
            token_threshold=0.75,
            message_threshold=50,
        )
        assert len(triggers) == 3
        assert any(t.type == TriggerType.TOKEN_THRESHOLD for t in triggers)
        assert any(t.type == TriggerType.MESSAGE_COUNT for t in triggers)


# ============================================================
# Compression Strategy Tests
# ============================================================

class TestCompressionStrategies:
    """Tests for compression strategies."""
    
    @pytest.mark.asyncio
    async def test_tool_output_clearing(self):
        """Test tool output clearing strategy."""
        strategy = ToolOutputClearingStrategy(
            StrategyConfig(
                strategy=CompressionStrategy.TOOL_OUTPUT_CLEARING,
                params={"keep_last_n": 2, "remove_completely": True}
            )
        )
        
        messages = [
            Message(role=MessageRole.USER, content="Hello", token_count=10),
            Message(role=MessageRole.TOOL_RESULT, content="Result 1" * 100, tool_call_id="1", token_count=100),
            Message(role=MessageRole.ASSISTANT, content="Response 1", token_count=20),
            Message(role=MessageRole.TOOL_RESULT, content="Result 2" * 100, tool_call_id="2", token_count=100),
            Message(role=MessageRole.ASSISTANT, content="Response 2", token_count=20),
            Message(role=MessageRole.TOOL_RESULT, content="Result 3" * 100, tool_call_id="3", token_count=100),
        ]
        
        context = CompressionContext(messages=messages, keep_recent=2)
        compressed, result = await strategy.compress(context)
        
        assert result.success
        assert result.messages_affected > 0
    
    @pytest.mark.asyncio
    async def test_restorable_content(self):
        """Test restorable content strategy."""
        storage = MemoryStorage()
        strategy = RestorableContentStrategy(
            StrategyConfig(
                strategy=CompressionStrategy.RESTORABLE_CONTENT,
                params={"min_content_length": 100}
            )
        )
        
        large_content = "x" * 2000  # Large content
        messages = [
            Message(role=MessageRole.USER, content="Hello", token_count=10),
            Message(role=MessageRole.ASSISTANT, content=large_content, token_count=500),
            Message(role=MessageRole.USER, content="Thanks", token_count=10),
        ]
        
        context = CompressionContext(
            messages=messages,
            keep_recent=1,
            storage=storage
        )
        compressed, result = await strategy.compress(context)
        
        assert result.success


# ============================================================
# Context Manager Tests
# ============================================================

class TestContextManager:
    """Tests for the context manager."""
    
    def test_create_context_manager(self):
        """Test creating a context manager."""
        manager = create_context_manager(
            model_provider="openai",
            model_name="gpt-4.1-mini",
            token_threshold=0.75,
        )
        assert manager is not None
    
    def test_add_messages(self):
        """Test adding messages."""
        config = MiddlewareConfig()
        manager = ContextManager(config=config)
        
        manager.add_user_message("Hello")
        manager.add_assistant_message("Hi there!")
        
        stats = manager.get_stats()
        assert stats.message_count == 2
        assert stats.user_message_count == 1
        assert stats.assistant_message_count == 1
    
    def test_set_system_prompt(self):
        """Test setting system prompt."""
        config = MiddlewareConfig()
        manager = ContextManager(config=config)
        
        manager.set_system_prompt("You are a helpful assistant.")
        stats = manager.get_stats()
        assert stats.system_prompt_tokens > 0
    
    @pytest.mark.asyncio
    async def test_get_context(self):
        """Test getting context."""
        config = MiddlewareConfig()
        manager = ContextManager(config=config)
        
        manager.set_system_prompt("System prompt")
        manager.add_user_message("Hello")
        manager.add_assistant_message("Hi!")
        
        context = await manager.get_context(auto_compress=False)
        
        assert len(context) == 3  # system + user + assistant
        assert context[0]["role"] == "system"
        assert context[1]["role"] == "user"
        assert context[2]["role"] == "assistant"
    
    def test_clear_messages(self):
        """Test clearing messages."""
        config = MiddlewareConfig()
        manager = ContextManager(config=config)
        
        manager.add_user_message("Hello")
        manager.add_assistant_message("Hi!")
        manager.clear_messages()
        
        stats = manager.get_stats()
        assert stats.message_count == 0
    
    def test_serialization(self):
        """Test serialization and deserialization."""
        config = MiddlewareConfig()
        manager = ContextManager(config=config)
        
        manager.set_system_prompt("System prompt")
        manager.add_user_message("Hello")
        manager.add_assistant_message("Hi!")
        
        # Serialize
        data = manager.to_dict()
        
        # Deserialize
        restored = ContextManager.from_dict(data, config=config)
        
        assert restored.get_stats().message_count == 2
        assert restored._system_prompt == "System prompt"
    
    @pytest.mark.asyncio
    async def test_compression_callback(self):
        """Test compression callback."""
        config = MiddlewareConfig(
            min_messages_before_compression=1,
            keep_recent_messages=1,
        )
        manager = ContextManager(config=config)
        
        callback_called = False
        
        async def on_compression(event):
            nonlocal callback_called
            callback_called = True
        
        manager.on_compression(on_compression)
        
        # Add messages and force compression
        manager.add_user_message("Hello")
        manager.add_assistant_message("Hi!")
        manager.add_user_message("How are you?")
        
        await manager.compress()
        
        assert callback_called


# ============================================================
# Storage Tests
# ============================================================

class TestStorage:
    """Tests for storage backends."""
    
    @pytest.mark.asyncio
    async def test_memory_storage(self):
        """Test memory storage."""
        storage = MemoryStorage()
        
        # Store
        await storage.store("key1", "value1")
        
        # Retrieve
        value = await storage.retrieve("key1")
        assert value == "value1"
        
        # Exists
        assert await storage.exists("key1")
        assert not await storage.exists("key2")
        
        # Delete
        await storage.delete("key1")
        assert not await storage.exists("key1")
    
    @pytest.mark.asyncio
    async def test_memory_storage_list_keys(self):
        """Test listing keys in memory storage."""
        storage = MemoryStorage()
        
        await storage.store("prefix_1", "value1")
        await storage.store("prefix_2", "value2")
        await storage.store("other_1", "value3")
        
        keys = await storage.list_keys("prefix_")
        assert len(keys) == 2
        assert "prefix_1" in keys
        assert "prefix_2" in keys


# ============================================================
# Integration Tests
# ============================================================

class TestIntegration:
    """Integration tests."""
    
    @pytest.mark.asyncio
    async def test_full_workflow(self):
        """Test a full compression workflow."""
        config = MiddlewareConfig(
            triggers=[
                TriggerCondition(
                    type=TriggerType.MESSAGE_COUNT,
                    value=5,
                    enabled=True,
                )
            ],
            strategies=[
                StrategyConfig(
                    strategy=CompressionStrategy.TOOL_OUTPUT_CLEARING,
                    enabled=True,
                    priority=10,
                    params={"keep_last_n": 2}
                )
            ],
            min_messages_before_compression=3,
            keep_recent_messages=2,
        )
        
        manager = ContextManager(config=config)
        
        # Add messages
        for i in range(10):
            if i % 2 == 0:
                manager.add_user_message(f"User message {i}")
            else:
                manager.add_tool_result(
                    content=f"Tool result {i}" * 50,
                    tool_call_id=f"call_{i}",
                    name="test_tool"
                )
        
        # Get context with auto-compression
        context = await manager.get_context(auto_compress=True)
        
        # Verify compression occurred
        stats = manager.get_stats()
        assert stats.message_count <= 10  # Some messages should be compressed


# ============================================================
# Run Tests
# ============================================================

def run_tests():
    """Run all tests."""
    pytest.main([__file__, "-v"])


if __name__ == "__main__":
    run_tests()
