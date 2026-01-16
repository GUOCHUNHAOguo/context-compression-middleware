# Context Compression Middleware

一个智能的上下文压缩中间件，专为基于 LLM 的 Agent 系统设计。该中间件能够自动管理和压缩对话上下文，确保在不丢失关键信息的前提下，将上下文大小维持在最优区间。

## 特性

- **多模型支持**: 支持 OpenAI、Anthropic、以及任何 OpenAI 兼容的 API（如本地部署的 LLM）
- **智能触发**: 基于 token 阈值、消息数量、时间间隔等多种条件智能决策何时压缩
- **多种压缩策略**: 
  - 滚动摘要 (Rolling Summary)
  - 结构化摘要 (Structured Summary)
  - 迭代式摘要 (Iterative Summary)
  - 工具输出清理 (Tool Output Clearing)
  - 可恢复内容替换 (Restorable Content)
- **可扩展存储**: 支持内存、文件系统等多种存储后端
- **完全异步**: 基于 asyncio 的异步设计，适合高并发场景
- **可观测性**: 提供详细的统计数据和压缩事件回调

## 安装

```bash
# 基础安装
pip install context-compression-middleware

# 包含 Anthropic 支持
pip install context-compression-middleware[anthropic]

# 完整安装（包含所有可选依赖）
pip install context-compression-middleware[all]
```

## 快速开始

### 基础用法

```python
import asyncio
from context_middleware import create_context_manager, MessageRole

async def main():
    # 创建上下文管理器
    manager = create_context_manager(
        model_provider="openai",
        model_name="gpt-4.1-mini",
        token_threshold=0.75,  # 达到 75% 上下文窗口时触发压缩
    )
    
    # 设置系统提示词
    manager.set_system_prompt("You are a helpful assistant.")
    
    # 添加消息
    manager.add_user_message("Hello, how are you?")
    manager.add_assistant_message("I'm doing well, thank you!")
    
    # 获取压缩后的上下文（自动压缩）
    context = await manager.get_context()
    
    # 查看统计信息
    stats = manager.get_stats()
    print(f"Messages: {stats.message_count}, Tokens: {stats.total_tokens}")

asyncio.run(main())
```

### 高级配置

```python
from context_middleware import (
    ContextManager,
    MiddlewareConfig,
    ModelConfig,
    TriggerCondition,
    TriggerType,
    StrategyConfig,
    CompressionStrategy,
)

# 配置多个模型
config = MiddlewareConfig(
    models=[
        ModelConfig(
            id="main",
            provider="openai",
            model_name="gpt-4.1-mini",
            context_window=1000000,
        ),
        ModelConfig(
            id="summarizer",
            provider="openai",
            model_name="gpt-4.1-nano",  # 使用更便宜的模型进行摘要
            temperature=0.3,
        ),
    ],
    default_model_id="main",
    summarizer_model_id="summarizer",
    
    # 配置触发条件
    triggers=[
        TriggerCondition(
            type=TriggerType.TOKEN_THRESHOLD,
            value=0.75,
            enabled=True,
            priority=10,
        ),
        TriggerCondition(
            type=TriggerType.MESSAGE_COUNT,
            value=50,
            enabled=True,
            priority=5,
        ),
    ],
    
    # 配置压缩策略
    strategies=[
        StrategyConfig(
            strategy=CompressionStrategy.TOOL_OUTPUT_CLEARING,
            enabled=True,
            priority=10,
            params={"keep_last_n": 3},
        ),
        StrategyConfig(
            strategy=CompressionStrategy.STRUCTURED_SUMMARY,
            enabled=True,
            priority=5,
        ),
    ],
    
    keep_recent_messages=5,
)

manager = ContextManager(config=config)
```

### 与 Agent 集成

```python
from context_middleware import ContextManager, CompressionEvent

class MyAgent:
    def __init__(self):
        self.context_manager = create_context_manager(
            model_provider="openai",
            model_name="gpt-4.1-mini",
        )
        
        # 注册压缩事件回调
        self.context_manager.on_compression(self.on_compression)
    
    async def on_compression(self, event: CompressionEvent):
        print(f"Context compressed! Saved {event.compression_result.tokens_saved} tokens")
    
    async def process(self, user_input: str):
        self.context_manager.add_user_message(user_input)
        
        # 获取压缩后的上下文
        context = await self.context_manager.get_context()
        
        # 调用 LLM...
        response = await self.call_llm(context)
        
        self.context_manager.add_assistant_message(response)
        return response
```

## 压缩策略详解

### 1. 工具输出清理 (Tool Output Clearing)

清理或截断较早的工具调用结果，保留最近的 N 个。这是最安全、最轻量的压缩方式。

```python
StrategyConfig(
    strategy=CompressionStrategy.TOOL_OUTPUT_CLEARING,
    params={
        "keep_last_n": 3,        # 保留最近 3 个工具结果
        "remove_completely": False,  # False=截断, True=完全移除
        "truncate_length": 200,   # 截断长度
    }
)
```

### 2. 可恢复内容替换 (Restorable Content)

将大块内容（文件、代码、网页等）存储到外部，用引用替换。支持后续恢复。

```python
StrategyConfig(
    strategy=CompressionStrategy.RESTORABLE_CONTENT,
    params={
        "min_content_length": 1000,  # 超过 1000 字符才处理
    }
)
```

### 3. 结构化摘要 (Structured Summary)

使用预定义模板提取关键信息，确保重要细节不丢失。

```python
StrategyConfig(
    strategy=CompressionStrategy.STRUCTURED_SUMMARY,
)
```

生成的摘要包含：
- 会话意图
- 当前目标
- 关键决策
- 文件修改记录
- 重要事实
- 待解决问题
- 下一步计划
- 错误历史

### 4. 迭代式摘要 (Iterative Summary)

增量更新现有摘要，而不是每次重新生成。更高效且保持一致性。

## 触发条件

| 类型 | 描述 | 示例 |
|------|------|------|
| `TOKEN_THRESHOLD` | 达到上下文窗口的指定比例 | `value=0.75` (75%) |
| `MESSAGE_COUNT` | 消息数量达到阈值 | `value=50` |
| `TIME_INTERVAL` | 距离上次压缩的时间间隔 | `value="10m"` |
| `EVENT` | 特定事件触发 | `value="subtask_completed"` |

## API 参考

### ContextManager

主要的上下文管理类。

```python
class ContextManager:
    def set_system_prompt(self, prompt: str): ...
    def add_message(self, message: Message): ...
    def add_user_message(self, content: str) -> Message: ...
    def add_assistant_message(self, content: str) -> Message: ...
    def add_tool_result(self, content: str, tool_call_id: str, name: str = None) -> Message: ...
    async def get_context(self, auto_compress: bool = True) -> List[Dict]: ...
    async def compress(self, strategy: CompressionStrategy = None) -> CompressionResult: ...
    def get_stats(self) -> ContextStats: ...
    def on_compression(self, callback: Callable): ...
```

### ContextStats

上下文统计信息。

```python
@dataclass
class ContextStats:
    total_tokens: int
    message_count: int
    user_message_count: int
    assistant_message_count: int
    tool_call_count: int
    tool_result_count: int
    compressions_performed: int
    tokens_saved: int
```

## 最佳实践

1. **选择合适的触发阈值**: 建议设置在 70-80% 之间，留出足够的响应空间
2. **策略优先级**: 先执行轻量级策略（如工具输出清理），再执行重量级策略（如摘要）
3. **保留近期消息**: 始终保留最近的 3-5 条消息，避免丢失即时上下文
4. **使用结构化摘要**: 对于复杂任务，结构化摘要能更好地保留关键信息
5. **监控压缩效果**: 使用回调和统计数据监控压缩效果，及时调整策略

## 参考资料

本项目的设计参考了以下业界最佳实践：

- [Anthropic: Effective Context Engineering for AI Agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
- [LangChain: Context Engineering for Agents](https://www.blog.langchain.com/context-engineering-for-agents/)
- [Cursor: Dynamic Context Discovery](https://cursor.com/blog/dynamic-context-discovery)
- [Factory AI: Evaluating Context Compression](https://factory.ai/news/evaluating-compression)
- [Manus: Context Engineering for AI Agents](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)

## License

MIT License
