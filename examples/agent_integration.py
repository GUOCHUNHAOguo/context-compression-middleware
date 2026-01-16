"""
Agent Integration Example

This example demonstrates how to integrate the context compression middleware
with an Agent system, similar to how it would be used in production.
"""
import asyncio
import json
import os
import sys
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from context_middleware import (
    ContextManager,
    create_context_manager,
    Message,
    MessageRole,
    CompressionEvent,
)


# ============================================================
# Simulated Tool Definitions
# ============================================================

@dataclass
class Tool:
    name: str
    description: str
    
    async def execute(self, **kwargs) -> str:
        raise NotImplementedError


class FileReadTool(Tool):
    name = "file_read"
    description = "Read contents of a file"
    
    async def execute(self, path: str) -> str:
        # Simulate file reading
        return f"""# File: {path}

def main():
    print("Hello, World!")
    
    # This is a simulated file content
    # In a real scenario, this would be actual file content
    data = load_data()
    process(data)
    save_results()

if __name__ == "__main__":
    main()
"""


class WebSearchTool(Tool):
    name = "web_search"
    description = "Search the web for information"
    
    async def execute(self, query: str) -> str:
        # Simulate web search results
        return f"""Search results for: {query}

1. Result 1: Introduction to {query}
   URL: https://example.com/intro
   Summary: A comprehensive guide to understanding {query}...

2. Result 2: Advanced {query} Techniques
   URL: https://example.com/advanced
   Summary: Deep dive into advanced concepts...

3. Result 3: {query} Best Practices
   URL: https://example.com/best-practices
   Summary: Industry best practices for {query}...
"""


class CodeExecuteTool(Tool):
    name = "code_execute"
    description = "Execute Python code"
    
    async def execute(self, code: str) -> str:
        # Simulate code execution
        return f"Execution successful.\nOutput: [Simulated output for code execution]"


# ============================================================
# Agent Implementation with Context Compression
# ============================================================

class Agent:
    """
    A simple Agent implementation that uses the context compression middleware.
    """
    
    def __init__(self, context_manager: ContextManager):
        self.context_manager = context_manager
        self.tools: Dict[str, Tool] = {}
        
        # Register compression callback for logging
        self.context_manager.on_compression(self._on_compression)
    
    def register_tool(self, tool: Tool):
        """Register a tool for the agent to use."""
        self.tools[tool.name] = tool
    
    async def _on_compression(self, event: CompressionEvent):
        """Handle compression events."""
        print(f"\n[Agent] Context compressed!")
        print(f"  - Trigger: {event.trigger_result.triggered_by}")
        print(f"  - Tokens saved: {event.compression_result.tokens_saved}")
        print(f"  - Before: {event.stats_before.total_tokens} tokens")
        print(f"  - After: {event.stats_after.total_tokens} tokens")
    
    async def process_user_input(self, user_input: str) -> str:
        """Process user input and generate a response."""
        # Add user message
        self.context_manager.add_user_message(user_input)
        
        # Get context (may trigger compression)
        context = await self.context_manager.get_context(auto_compress=True)
        
        # In a real implementation, this would call the LLM
        # For this example, we simulate the response
        response = await self._simulate_llm_response(user_input)
        
        # Add assistant response
        self.context_manager.add_assistant_message(response)
        
        return response
    
    async def execute_tool(self, tool_name: str, tool_call_id: str, **kwargs) -> str:
        """Execute a tool and add the result to context."""
        if tool_name not in self.tools:
            result = f"Error: Tool '{tool_name}' not found"
        else:
            result = await self.tools[tool_name].execute(**kwargs)
        
        # Add tool result to context
        self.context_manager.add_tool_result(
            content=result,
            tool_call_id=tool_call_id,
            name=tool_name
        )
        
        return result
    
    async def _simulate_llm_response(self, user_input: str) -> str:
        """Simulate LLM response (in production, this would call the actual LLM)."""
        # Simple simulation based on keywords
        if "file" in user_input.lower():
            return "I'll help you with that file. Let me read it first."
        elif "search" in user_input.lower():
            return "I'll search for that information for you."
        elif "code" in user_input.lower() or "run" in user_input.lower():
            return "I'll execute that code for you."
        else:
            return "I understand. How can I help you further?"
    
    def get_stats(self) -> Dict[str, Any]:
        """Get current context statistics."""
        stats = self.context_manager.get_stats()
        return {
            "messages": stats.message_count,
            "tokens": stats.total_tokens,
            "compressions": stats.compressions_performed,
            "tokens_saved": stats.tokens_saved,
        }


# ============================================================
# Agent Loop Simulation
# ============================================================

async def simulate_agent_loop():
    """Simulate a complete agent loop with context compression."""
    print("=" * 60)
    print("Agent Integration Example")
    print("=" * 60)
    
    # Create context manager with appropriate settings
    context_manager = create_context_manager(
        model_provider="openai",
        model_name="gpt-4.1-mini",
        token_threshold=0.6,  # Lower threshold for demo
        min_messages_before_compression=8,
        keep_recent_messages=4,
    )
    
    # Set system prompt
    context_manager.set_system_prompt("""You are a helpful AI assistant with access to the following tools:
- file_read: Read contents of a file
- web_search: Search the web for information
- code_execute: Execute Python code

Use these tools to help the user accomplish their tasks.""")
    
    # Create agent
    agent = Agent(context_manager)
    
    # Register tools
    agent.register_tool(FileReadTool())
    agent.register_tool(WebSearchTool())
    agent.register_tool(CodeExecuteTool())
    
    # Simulate a multi-turn conversation with tool usage
    interactions = [
        # Turn 1: User asks to read a file
        ("user", "Can you read the file at /home/user/main.py?"),
        ("tool", ("file_read", "call_001", {"path": "/home/user/main.py"})),
        
        # Turn 2: User asks to search
        ("user", "Now search for Python best practices"),
        ("tool", ("web_search", "call_002", {"query": "Python best practices"})),
        
        # Turn 3: User asks to run code
        ("user", "Execute this code: print('Hello')"),
        ("tool", ("code_execute", "call_003", {"code": "print('Hello')"})),
        
        # Turn 4: More file operations
        ("user", "Read another file: /home/user/utils.py"),
        ("tool", ("file_read", "call_004", {"path": "/home/user/utils.py"})),
        
        # Turn 5: Another search
        ("user", "Search for async Python patterns"),
        ("tool", ("web_search", "call_005", {"query": "async Python patterns"})),
        
        # Turn 6: Code execution
        ("user", "Run the async example code"),
        ("tool", ("code_execute", "call_006", {"code": "asyncio.run(main())"})),
        
        # Turn 7: Summary request
        ("user", "Can you summarize what we've done so far?"),
    ]
    
    print("\n--- Starting Agent Loop ---\n")
    
    for i, interaction in enumerate(interactions):
        interaction_type = interaction[0]
        
        if interaction_type == "user":
            user_input = interaction[1]
            print(f"[User]: {user_input}")
            response = await agent.process_user_input(user_input)
            print(f"[Assistant]: {response}")
        
        elif interaction_type == "tool":
            tool_name, tool_call_id, kwargs = interaction[1]
            print(f"[Tool Call]: {tool_name}({kwargs})")
            result = await agent.execute_tool(tool_name, tool_call_id, **kwargs)
            print(f"[Tool Result]: {result[:100]}..." if len(result) > 100 else f"[Tool Result]: {result}")
        
        # Print stats after each interaction
        stats = agent.get_stats()
        print(f"  [Stats] Messages: {stats['messages']}, Tokens: {stats['tokens']}")
        print()
    
    # Final statistics
    print("\n--- Final Statistics ---")
    stats = agent.get_stats()
    print(f"Total messages: {stats['messages']}")
    print(f"Total tokens: {stats['tokens']}")
    print(f"Compressions performed: {stats['compressions']}")
    print(f"Total tokens saved: {stats['tokens_saved']}")
    
    # Show compression history
    history = context_manager.get_compression_history()
    if history:
        print(f"\n--- Compression History ({len(history)} events) ---")
        for i, event in enumerate(history):
            print(f"  Event {i+1}:")
            print(f"    - Trigger: {event.trigger_result.triggered_by}")
            print(f"    - Strategy: {event.compression_result.strategy_used}")
            print(f"    - Saved: {event.compression_result.tokens_saved} tokens")


# ============================================================
# Middleware Wrapper Pattern
# ============================================================

class ContextCompressionMiddleware:
    """
    A middleware wrapper that can be used with any LLM client.
    
    This pattern allows easy integration with existing codebases.
    """
    
    def __init__(
        self,
        llm_client,  # Any LLM client (OpenAI, Anthropic, etc.)
        context_manager: ContextManager = None,
        **kwargs
    ):
        self.llm_client = llm_client
        self.context_manager = context_manager or create_context_manager(**kwargs)
    
    async def chat(
        self,
        messages: List[Dict[str, Any]],
        **kwargs
    ) -> str:
        """
        Process a chat request with automatic context compression.
        
        This method:
        1. Adds new messages to the context manager
        2. Checks if compression is needed
        3. Gets the compressed context
        4. Calls the LLM
        5. Adds the response to the context
        """
        # Add new messages to context
        for msg in messages:
            role = MessageRole(msg["role"])
            content = msg.get("content", "")
            
            message = Message(
                role=role,
                content=content,
                name=msg.get("name"),
                tool_call_id=msg.get("tool_call_id"),
                tool_calls=msg.get("tool_calls"),
            )
            self.context_manager.add_message(message)
        
        # Get compressed context
        context = await self.context_manager.get_context(auto_compress=True)
        
        # Call LLM (in production, this would use self.llm_client)
        # response = await self.llm_client.chat.completions.create(
        #     messages=context,
        #     **kwargs
        # )
        
        # Simulated response
        response = "This is a simulated LLM response."
        
        # Add response to context
        self.context_manager.add_assistant_message(response)
        
        return response


async def middleware_pattern_example():
    """Example showing the middleware wrapper pattern."""
    print("\n" + "=" * 60)
    print("Middleware Wrapper Pattern Example")
    print("=" * 60)
    
    # In production, you would pass your actual LLM client
    # from openai import AsyncOpenAI
    # client = AsyncOpenAI()
    
    middleware = ContextCompressionMiddleware(
        llm_client=None,  # Would be your actual client
        model_provider="openai",
        model_name="gpt-4.1-mini",
        token_threshold=0.75,
    )
    
    # Use the middleware
    response = await middleware.chat([
        {"role": "user", "content": "Hello, how are you?"}
    ])
    
    print(f"Response: {response}")
    print(f"Context stats: {middleware.context_manager.get_stats().to_dict()}")


async def main():
    """Run all examples."""
    await simulate_agent_loop()
    await middleware_pattern_example()
    
    print("\n" + "=" * 60)
    print("All agent integration examples completed!")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
