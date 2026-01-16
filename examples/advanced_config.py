"""
Advanced Configuration Example

This example demonstrates advanced configuration options including:
- Multiple model configurations
- Custom trigger conditions
- Custom compression strategies
- Storage backends
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from context_middleware import (
    ContextManager,
    MiddlewareConfig,
    ModelConfig,
    TriggerCondition,
    TriggerType,
    StrategyConfig,
    CompressionStrategy,
    Message,
    MessageRole,
    FileStorage,
)


async def multi_model_example():
    """Example with multiple model configurations."""
    print("=" * 60)
    print("Multi-Model Configuration Example")
    print("=" * 60)
    
    # Configure multiple models
    config = MiddlewareConfig(
        models=[
            # Main model for completions
            ModelConfig(
                id="main",
                provider="openai",
                model_name="gpt-4.1-mini",
                api_key=os.getenv("OPENAI_API_KEY"),
                context_window=1000000,
                temperature=0.7,
            ),
            # Smaller model for summarization (cheaper)
            ModelConfig(
                id="summarizer",
                provider="openai",
                model_name="gpt-4.1-nano",
                api_key=os.getenv("OPENAI_API_KEY"),
                context_window=1000000,
                temperature=0.3,  # Lower temperature for more consistent summaries
            ),
            # Local model example (commented out)
            # ModelConfig(
            #     id="local",
            #     provider="openai_compatible",
            #     model_name="llama3-70b",
            #     base_url="http://localhost:8080/v1",
            #     api_key="no-key",
            # ),
        ],
        default_model_id="main",
        summarizer_model_id="summarizer",  # Use cheaper model for summarization
    )
    
    manager = ContextManager(config=config)
    
    print(f"Configured {len(config.models)} models")
    print(f"Default model: {config.default_model_id}")
    print(f"Summarizer model: {config.summarizer_model_id}")
    
    return manager


async def custom_triggers_example():
    """Example with custom trigger configurations."""
    print("\n" + "=" * 60)
    print("Custom Triggers Example")
    print("=" * 60)
    
    config = MiddlewareConfig(
        models=[
            ModelConfig(
                id="default",
                provider="openai",
                model_name="gpt-4.1-mini",
                context_window=128000,
            ),
        ],
        default_model_id="default",
        triggers=[
            # Primary trigger: Token threshold at 70%
            TriggerCondition(
                type=TriggerType.TOKEN_THRESHOLD,
                value=0.70,
                enabled=True,
                priority=10,
            ),
            # Secondary trigger: Message count
            TriggerCondition(
                type=TriggerType.MESSAGE_COUNT,
                value=30,
                enabled=True,
                priority=5,
            ),
            # Time-based trigger (disabled by default)
            TriggerCondition(
                type=TriggerType.TIME_INTERVAL,
                value="15m",  # 15 minutes
                enabled=False,
                priority=1,
            ),
            # Event trigger for subtask completion
            TriggerCondition(
                type=TriggerType.EVENT,
                value="subtask_completed",
                enabled=True,
                priority=8,
                metadata={"event_name": "subtask_completed"}
            ),
        ],
        min_messages_before_compression=5,
        keep_recent_messages=5,
    )
    
    manager = ContextManager(config=config)
    
    print(f"Configured {len(config.triggers)} triggers:")
    for trigger in config.triggers:
        status = "enabled" if trigger.enabled else "disabled"
        print(f"  - {trigger.type.value}: {trigger.value} ({status}, priority={trigger.priority})")
    
    return manager


async def custom_strategies_example():
    """Example with custom compression strategy configuration."""
    print("\n" + "=" * 60)
    print("Custom Strategies Example")
    print("=" * 60)
    
    config = MiddlewareConfig(
        models=[
            ModelConfig(
                id="default",
                provider="openai",
                model_name="gpt-4.1-mini",
            ),
        ],
        default_model_id="default",
        strategies=[
            # First: Clear old tool outputs
            StrategyConfig(
                strategy=CompressionStrategy.TOOL_OUTPUT_CLEARING,
                enabled=True,
                priority=10,  # Highest priority, runs first
                params={
                    "keep_last_n": 5,  # Keep last 5 tool results
                    "remove_completely": False,  # Truncate instead of remove
                    "truncate_length": 300,
                }
            ),
            # Second: Replace large content with references
            StrategyConfig(
                strategy=CompressionStrategy.RESTORABLE_CONTENT,
                enabled=True,
                priority=8,
                params={
                    "min_content_length": 800,  # Content larger than 800 chars
                }
            ),
            # Third: Structured summarization
            StrategyConfig(
                strategy=CompressionStrategy.STRUCTURED_SUMMARY,
                enabled=True,
                priority=5,
                params={}
            ),
            # Alternative: Iterative summary (disabled)
            StrategyConfig(
                strategy=CompressionStrategy.ITERATIVE_SUMMARY,
                enabled=False,
                priority=4,
                params={}
            ),
        ],
        keep_recent_messages=5,
    )
    
    manager = ContextManager(config=config)
    
    print(f"Configured {len(config.strategies)} strategies:")
    for strategy in config.strategies:
        status = "enabled" if strategy.enabled else "disabled"
        print(f"  - {strategy.strategy.value}: priority={strategy.priority} ({status})")
        if strategy.params:
            print(f"    params: {strategy.params}")
    
    return manager


async def file_storage_example():
    """Example with file-based storage backend."""
    print("\n" + "=" * 60)
    print("File Storage Example")
    print("=" * 60)
    
    # Create file storage
    storage = FileStorage(base_path="/tmp/context_storage")
    
    config = MiddlewareConfig(
        models=[
            ModelConfig(
                id="default",
                provider="openai",
                model_name="gpt-4.1-mini",
            ),
        ],
        default_model_id="default",
        storage_backend="file",
        storage_path="/tmp/context_storage",
    )
    
    manager = ContextManager(config=config, storage=storage)
    
    # Add some messages with large content
    manager.add_user_message("Please analyze this code:")
    manager.add_assistant_message("""
Here's a detailed analysis of your code:

```python
# This is a very long code example that would normally be stored
# in the file storage when compressed...

class DataProcessor:
    def __init__(self, config):
        self.config = config
        self.data = []
        self.processed = False
    
    def load_data(self, source):
        # Load data from various sources
        if source.startswith('http'):
            self.data = self._load_from_url(source)
        elif source.endswith('.csv'):
            self.data = self._load_from_csv(source)
        else:
            self.data = self._load_from_json(source)
        return self
    
    def process(self):
        # Process the loaded data
        results = []
        for item in self.data:
            processed_item = self._transform(item)
            validated_item = self._validate(processed_item)
            results.append(validated_item)
        self.data = results
        self.processed = True
        return self
    
    def save(self, destination):
        if not self.processed:
            raise ValueError("Data must be processed before saving")
        # Save to destination
        pass
```

The code follows good practices including:
1. Clear separation of concerns
2. Method chaining support
3. Input validation
4. Error handling
""")
    
    # Force compression to see storage in action
    print("\nForcing compression...")
    result = await manager.compress()
    
    print(f"Compression result:")
    print(f"  - Success: {result.success}")
    print(f"  - Tokens saved: {result.tokens_saved}")
    print(f"  - Stored references: {len(result.stored_references)}")
    
    # Check stored files
    import os
    storage_path = "/tmp/context_storage"
    if os.path.exists(storage_path):
        files = os.listdir(storage_path)
        print(f"\nStored files ({len(files)}):")
        for f in files[:5]:  # Show first 5
            print(f"  - {f}")
    
    return manager


async def yaml_config_example():
    """Example showing how to load configuration from YAML."""
    print("\n" + "=" * 60)
    print("YAML Configuration Example")
    print("=" * 60)
    
    # This is what a YAML config file would look like
    yaml_config = """
# config.yaml
models:
  - id: openai_main
    provider: openai
    model_name: gpt-4.1-mini
    temperature: 0.7
    context_window: 1000000
  
  - id: openai_summarizer
    provider: openai
    model_name: gpt-4.1-nano
    temperature: 0.3

  - id: anthropic_claude
    provider: anthropic
    model_name: claude-3-5-sonnet-20240620
    max_tokens: 4096

  - id: local_llama
    provider: openai_compatible
    base_url: http://localhost:8080/v1
    model_name: llama3-70b-instruct

default_model_id: openai_main
summarizer_model_id: openai_summarizer

triggers:
  - type: token_threshold
    value: 0.75
    enabled: true
    priority: 10
  
  - type: message_count
    value: 50
    enabled: true
    priority: 5

strategies:
  - strategy: tool_output_clearing
    enabled: true
    priority: 10
    params:
      keep_last_n: 3
  
  - strategy: structured_summary
    enabled: true
    priority: 5

settings:
  max_context_ratio: 0.8
  min_messages_before_compression: 5
  keep_recent_messages: 5
  storage_backend: file
  storage_path: .context_storage
"""
    
    print("Example YAML configuration:")
    print(yaml_config)
    
    # In practice, you would load this with:
    # import yaml
    # with open('config.yaml') as f:
    #     config_dict = yaml.safe_load(f)
    # config = MiddlewareConfig.from_dict(config_dict)


async def main():
    """Run all advanced examples."""
    await multi_model_example()
    await custom_triggers_example()
    await custom_strategies_example()
    await file_storage_example()
    await yaml_config_example()
    
    print("\n" + "=" * 60)
    print("All advanced examples completed!")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
