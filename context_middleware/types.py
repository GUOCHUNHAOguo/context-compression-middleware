"""
Core data types and models for the Context Compression Middleware.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional, List, Dict
from datetime import datetime
import uuid


class MessageRole(str, Enum):
    """Enum for message roles in the conversation."""
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"
    TOOL_RESULT = "tool_result"


class CompressionStrategy(str, Enum):
    """Available compression strategies."""
    ROLLING_SUMMARY = "rolling_summary"
    STRUCTURED_SUMMARY = "structured_summary"
    ITERATIVE_SUMMARY = "iterative_summary"
    TOOL_OUTPUT_CLEARING = "tool_output_clearing"
    RESTORABLE_CONTENT = "restorable_content"


class TriggerType(str, Enum):
    """Types of compression triggers."""
    TOKEN_THRESHOLD = "token_threshold"
    MESSAGE_COUNT = "message_count"
    TIME_INTERVAL = "time_interval"
    EVENT = "event"
    MANUAL = "manual"


@dataclass
class Message:
    """Represents a single message in the conversation history."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    role: MessageRole = MessageRole.USER
    content: str = ""
    name: Optional[str] = None  # For tool calls
    tool_call_id: Optional[str] = None  # For tool results
    tool_calls: Optional[List[Dict[str, Any]]] = None  # For assistant tool calls
    timestamp: datetime = field(default_factory=datetime.now)
    token_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    # Compression-related fields
    is_compressed: bool = False
    original_content_ref: Optional[str] = None  # Reference to stored original content
    compression_type: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert message to dictionary format for LLM API calls."""
        result = {
            "role": self.role.value if self.role != MessageRole.TOOL_RESULT else "tool",
            "content": self.content
        }
        if self.name:
            result["name"] = self.name
        if self.tool_call_id:
            result["tool_call_id"] = self.tool_call_id
        if self.tool_calls:
            result["tool_calls"] = self.tool_calls
        return result


@dataclass
class ContextStats:
    """Statistics about the current context state."""
    total_tokens: int = 0
    message_count: int = 0
    user_message_count: int = 0
    assistant_message_count: int = 0
    tool_call_count: int = 0
    tool_result_count: int = 0
    system_prompt_tokens: int = 0
    
    # Compression stats
    compressions_performed: int = 0
    tokens_saved: int = 0
    last_compression_time: Optional[datetime] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_tokens": self.total_tokens,
            "message_count": self.message_count,
            "user_message_count": self.user_message_count,
            "assistant_message_count": self.assistant_message_count,
            "tool_call_count": self.tool_call_count,
            "tool_result_count": self.tool_result_count,
            "system_prompt_tokens": self.system_prompt_tokens,
            "compressions_performed": self.compressions_performed,
            "tokens_saved": self.tokens_saved,
            "last_compression_time": self.last_compression_time.isoformat() if self.last_compression_time else None
        }


@dataclass
class CompressionResult:
    """Result of a compression operation."""
    success: bool = True
    strategy_used: Optional[CompressionStrategy] = None
    original_token_count: int = 0
    compressed_token_count: int = 0
    tokens_saved: int = 0
    compression_ratio: float = 0.0
    messages_affected: int = 0
    summary_generated: Optional[str] = None
    stored_references: List[str] = field(default_factory=list)
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        if self.original_token_count > 0:
            self.tokens_saved = self.original_token_count - self.compressed_token_count
            self.compression_ratio = 1 - (self.compressed_token_count / self.original_token_count)


@dataclass
class TriggerCondition:
    """Configuration for a compression trigger."""
    type: TriggerType
    value: Any  # Threshold value, depends on type
    enabled: bool = True
    priority: int = 0  # Higher priority triggers are checked first
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StrategyConfig:
    """Configuration for a compression strategy."""
    strategy: CompressionStrategy
    enabled: bool = True
    priority: int = 0
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StructuredSummary:
    """Structured summary format for context compression."""
    session_intent: str = ""
    current_goal: str = ""
    key_decisions: List[str] = field(default_factory=list)
    file_modifications: List[Dict[str, str]] = field(default_factory=list)
    important_facts: List[str] = field(default_factory=list)
    open_questions: List[str] = field(default_factory=list)
    next_steps: List[str] = field(default_factory=list)
    error_history: List[Dict[str, str]] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.now)
    
    def to_markdown(self) -> str:
        """Convert structured summary to markdown format."""
        sections = []
        
        if self.session_intent:
            sections.append(f"## Session Intent\n{self.session_intent}")
        
        if self.current_goal:
            sections.append(f"## Current Goal\n{self.current_goal}")
        
        if self.key_decisions:
            decisions = "\n".join(f"- {d}" for d in self.key_decisions)
            sections.append(f"## Key Decisions\n{decisions}")
        
        if self.file_modifications:
            mods = "\n".join(
                f"- `{m.get('path', 'unknown')}`: {m.get('action', 'modified')} - {m.get('description', '')}"
                for m in self.file_modifications
            )
            sections.append(f"## File Modifications\n{mods}")
        
        if self.important_facts:
            facts = "\n".join(f"- {f}" for f in self.important_facts)
            sections.append(f"## Important Facts\n{facts}")
        
        if self.open_questions:
            questions = "\n".join(f"- {q}" for q in self.open_questions)
            sections.append(f"## Open Questions\n{questions}")
        
        if self.next_steps:
            steps = "\n".join(f"- {s}" for s in self.next_steps)
            sections.append(f"## Next Steps\n{steps}")
        
        if self.error_history:
            errors = "\n".join(
                f"- {e.get('error', 'unknown')}: {e.get('resolution', 'unresolved')}"
                for e in self.error_history
            )
            sections.append(f"## Error History\n{errors}")
        
        return "\n\n".join(sections)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_intent": self.session_intent,
            "current_goal": self.current_goal,
            "key_decisions": self.key_decisions,
            "file_modifications": self.file_modifications,
            "important_facts": self.important_facts,
            "open_questions": self.open_questions,
            "next_steps": self.next_steps,
            "error_history": self.error_history,
            "timestamp": self.timestamp.isoformat()
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StructuredSummary":
        timestamp = data.get("timestamp")
        if isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(timestamp)
        return cls(
            session_intent=data.get("session_intent", ""),
            current_goal=data.get("current_goal", ""),
            key_decisions=data.get("key_decisions", []),
            file_modifications=data.get("file_modifications", []),
            important_facts=data.get("important_facts", []),
            open_questions=data.get("open_questions", []),
            next_steps=data.get("next_steps", []),
            error_history=data.get("error_history", []),
            timestamp=timestamp or datetime.now()
        )


@dataclass
class ModelConfig:
    """Configuration for an LLM model."""
    id: str
    provider: str  # openai, anthropic, openai_compatible
    model_name: str
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    max_tokens: int = 4096
    temperature: float = 0.7
    context_window: int = 128000  # Default context window size
    extra_params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MiddlewareConfig:
    """Main configuration for the context compression middleware."""
    # Model configurations
    models: List[ModelConfig] = field(default_factory=list)
    default_model_id: Optional[str] = None
    summarizer_model_id: Optional[str] = None
    
    # Trigger configurations
    triggers: List[TriggerCondition] = field(default_factory=list)
    
    # Strategy configurations
    strategies: List[StrategyConfig] = field(default_factory=list)
    
    # General settings
    max_context_ratio: float = 0.8  # Compress when reaching this ratio of context window
    min_messages_before_compression: int = 5
    keep_recent_messages: int = 5  # Always keep N most recent messages
    keep_system_prompt: bool = True
    enable_logging: bool = True
    
    # Storage settings
    storage_backend: str = "memory"  # memory, file, redis
    storage_path: Optional[str] = None
    
    def get_model(self, model_id: Optional[str] = None) -> Optional[ModelConfig]:
        """Get model configuration by ID."""
        target_id = model_id or self.default_model_id
        for model in self.models:
            if model.id == target_id:
                return model
        return self.models[0] if self.models else None
