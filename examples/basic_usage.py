"""
Basic Usage Example

This example demonstrates the basic usage of the Context Compression Middleware.
"""
import asyncio
import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from context_middleware import (
    ContextManager,
    create_context_manager,
    Message,
    MessageRole,
    CompressionStrategy,
)


async def basic_example():
    """Basic example showing how to use the context manager."""
    print("=" * 60)
    print("Basic Usage Example")
    print("=" * 60)
    
    # Create a context manager with default settings
    # Uses OpenAI by default, reads API key from OPENAI_API_KEY env var
    manager = create_context_manager(
        model_provider="openai",
        model_name="gpt-4.1-mini",
        token_threshold=0.75,  # Compress when reaching 75% of context window
    )
    
    # Set a system prompt
    manager.set_system_prompt(
        "You are a helpful assistant that helps users with coding tasks."
    )
    
    # Simulate a conversation
    print("\n--- Adding messages ---")
    
    # Add user message
    manager.add_user_message("Can you help me write a Python function to sort a list?")
    print(f"Added user message. Current stats: {manager.get_stats().message_count} messages")
    
    # Add assistant response
    manager.add_assistant_message("""
Sure! Here's a simple Python function to sort a list:

```python
def sort_list(items, reverse=False):
    \"\"\"Sort a list in ascending or descending order.\"\"\"
    return sorted(items, reverse=reverse)

# Example usage
numbers = [3, 1, 4, 1, 5, 9, 2, 6]
sorted_numbers = sort_list(numbers)
print(sorted_numbers)  # [1, 1, 2, 3, 4, 5, 6, 9]
```

This function uses Python's built-in `sorted()` function which implements Timsort.
""")
    print(f"Added assistant message. Current stats: {manager.get_stats().message_count} messages")
    
    # Add tool result (simulating a code execution)
    manager.add_tool_result(
        content="[1, 1, 2, 3, 4, 5, 6, 9]",
        tool_call_id="call_123",
        name="python_execute"
    )
    print(f"Added tool result. Current stats: {manager.get_stats().message_count} messages")
    
    # Get current statistics
    stats = manager.get_stats()
    print(f"\n--- Current Statistics ---")
    print(f"Total messages: {stats.message_count}")
    print(f"Total tokens: {stats.total_tokens}")
    print(f"User messages: {stats.user_message_count}")
    print(f"Assistant messages: {stats.assistant_message_count}")
    print(f"Tool results: {stats.tool_result_count}")
    
    # Get the context (will auto-compress if needed)
    print("\n--- Getting context ---")
    context = await manager.get_context(auto_compress=True)
    print(f"Context has {len(context)} messages")
    
    # Force compression to see it in action
    print("\n--- Forcing compression ---")
    result = await manager.compress(strategy=CompressionStrategy.ROLLING_SUMMARY)
    print(f"Compression result:")
    print(f"  - Success: {result.success}")
    print(f"  - Messages affected: {result.messages_affected}")
    print(f"  - Tokens saved: {result.tokens_saved}")
    print(f"  - Compression ratio: {result.compression_ratio:.1%}")
    
    return manager


async def conversation_simulation():
    """Simulate a longer conversation to trigger automatic compression."""
    print("\n" + "=" * 60)
    print("Conversation Simulation (Auto-compression)")
    print("=" * 60)
    
    manager = create_context_manager(
        model_provider="openai",
        model_name="gpt-4.1-mini",
        token_threshold=0.5,  # Lower threshold for demo
        min_messages_before_compression=5,
        keep_recent_messages=3,
    )
    
    # Register compression callback
    async def on_compression(event):
        print(f"\n[COMPRESSION EVENT]")
        print(f"  Triggered by: {event.trigger_result.triggered_by}")
        print(f"  Tokens before: {event.stats_before.total_tokens}")
        print(f"  Tokens after: {event.stats_after.total_tokens}")
        print(f"  Saved: {event.compression_result.tokens_saved} tokens")
    
    manager.on_compression(on_compression)
    
    # Simulate a multi-turn conversation
    conversation = [
        ("user", "I need help building a web scraper in Python."),
        ("assistant", "I'd be happy to help you build a web scraper! Let me create a basic example using requests and BeautifulSoup.\n\n```python\nimport requests\nfrom bs4 import BeautifulSoup\n\ndef scrape_page(url):\n    response = requests.get(url)\n    soup = BeautifulSoup(response.text, 'html.parser')\n    return soup\n```"),
        ("user", "Can you add error handling?"),
        ("assistant", "Of course! Here's the improved version with error handling:\n\n```python\nimport requests\nfrom bs4 import BeautifulSoup\nfrom requests.exceptions import RequestException\n\ndef scrape_page(url, timeout=10):\n    try:\n        response = requests.get(url, timeout=timeout)\n        response.raise_for_status()\n        return BeautifulSoup(response.text, 'html.parser')\n    except RequestException as e:\n        print(f'Error scraping {url}: {e}')\n        return None\n```"),
        ("user", "Now add rate limiting."),
        ("assistant", "Here's the version with rate limiting using time.sleep:\n\n```python\nimport time\nimport requests\nfrom bs4 import BeautifulSoup\n\nclass RateLimitedScraper:\n    def __init__(self, delay=1.0):\n        self.delay = delay\n        self.last_request = 0\n    \n    def scrape(self, url):\n        elapsed = time.time() - self.last_request\n        if elapsed < self.delay:\n            time.sleep(self.delay - elapsed)\n        \n        response = requests.get(url)\n        self.last_request = time.time()\n        return BeautifulSoup(response.text, 'html.parser')\n```"),
        ("user", "Can you add proxy support?"),
        ("assistant", "Here's the complete version with proxy support:\n\n```python\nimport time\nimport requests\nfrom bs4 import BeautifulSoup\nfrom typing import Optional, Dict\n\nclass AdvancedScraper:\n    def __init__(self, delay: float = 1.0, proxies: Optional[Dict] = None):\n        self.delay = delay\n        self.proxies = proxies or {}\n        self.last_request = 0\n        self.session = requests.Session()\n    \n    def scrape(self, url: str) -> Optional[BeautifulSoup]:\n        self._rate_limit()\n        try:\n            response = self.session.get(url, proxies=self.proxies, timeout=10)\n            response.raise_for_status()\n            return BeautifulSoup(response.text, 'html.parser')\n        except Exception as e:\n            print(f'Error: {e}')\n            return None\n    \n    def _rate_limit(self):\n        elapsed = time.time() - self.last_request\n        if elapsed < self.delay:\n            time.sleep(self.delay - elapsed)\n        self.last_request = time.time()\n```"),
        ("user", "Perfect! Now let's add async support."),
        ("assistant", "Here's the async version using aiohttp:\n\n```python\nimport asyncio\nimport aiohttp\nfrom bs4 import BeautifulSoup\nfrom typing import Optional, List\n\nclass AsyncScraper:\n    def __init__(self, delay: float = 1.0, max_concurrent: int = 5):\n        self.delay = delay\n        self.semaphore = asyncio.Semaphore(max_concurrent)\n    \n    async def scrape(self, url: str) -> Optional[BeautifulSoup]:\n        async with self.semaphore:\n            async with aiohttp.ClientSession() as session:\n                try:\n                    async with session.get(url) as response:\n                        html = await response.text()\n                        await asyncio.sleep(self.delay)\n                        return BeautifulSoup(html, 'html.parser')\n                except Exception as e:\n                    print(f'Error: {e}')\n                    return None\n    \n    async def scrape_many(self, urls: List[str]) -> List[Optional[BeautifulSoup]]:\n        tasks = [self.scrape(url) for url in urls]\n        return await asyncio.gather(*tasks)\n```"),
    ]
    
    print("\n--- Simulating conversation ---")
    for role, content in conversation:
        if role == "user":
            manager.add_user_message(content)
        else:
            manager.add_assistant_message(content)
        
        stats = manager.get_stats()
        print(f"[{role.upper()}] Added message. Total: {stats.message_count} msgs, {stats.total_tokens} tokens")
        
        # Check context (may trigger compression)
        await manager.get_context(auto_compress=True)
    
    # Final statistics
    print("\n--- Final Statistics ---")
    stats = manager.get_stats()
    print(f"Total messages: {stats.message_count}")
    print(f"Total tokens: {stats.total_tokens}")
    print(f"Compressions performed: {stats.compressions_performed}")
    print(f"Total tokens saved: {stats.tokens_saved}")
    
    # Show compression history
    history = manager.get_compression_history()
    if history:
        print(f"\n--- Compression History ({len(history)} events) ---")
        for i, event in enumerate(history):
            print(f"  Event {i+1}: Saved {event.compression_result.tokens_saved} tokens")


async def main():
    """Run all examples."""
    await basic_example()
    await conversation_simulation()
    print("\n" + "=" * 60)
    print("All examples completed!")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
