"""
Intelligent Triggering Engine for context compression.

This module implements the decision logic for when to trigger context compression,
supporting multiple trigger conditions and intelligent scoring.
"""
import logging
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any, Callable
from dataclasses import dataclass, field

from ..types import (
    TriggerType,
    TriggerCondition,
    ContextStats,
    Message,
)

logger = logging.getLogger(__name__)


@dataclass
class TriggerResult:
    """Result of trigger evaluation."""
    should_compress: bool = False
    triggered_by: Optional[TriggerType] = None
    urgency_score: float = 0.0  # 0.0 to 1.0, higher = more urgent
    reason: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


class TriggerEvaluator:
    """Base class for trigger evaluators."""
    
    def evaluate(
        self,
        condition: TriggerCondition,
        stats: ContextStats,
        messages: List[Message],
        context_window: int,
        **kwargs
    ) -> TriggerResult:
        """Evaluate if this trigger condition is met."""
        raise NotImplementedError


class TokenThresholdTrigger(TriggerEvaluator):
    """Trigger based on token count threshold."""
    
    def evaluate(
        self,
        condition: TriggerCondition,
        stats: ContextStats,
        messages: List[Message],
        context_window: int,
        **kwargs
    ) -> TriggerResult:
        threshold_ratio = float(condition.value)
        current_ratio = stats.total_tokens / context_window if context_window > 0 else 0
        
        should_compress = current_ratio >= threshold_ratio
        
        # Calculate urgency based on how far over threshold we are
        if should_compress:
            # Urgency increases as we get closer to 100%
            urgency = min(1.0, (current_ratio - threshold_ratio) / (1.0 - threshold_ratio) + 0.5)
        else:
            urgency = current_ratio / threshold_ratio * 0.4  # Pre-threshold urgency
        
        return TriggerResult(
            should_compress=should_compress,
            triggered_by=TriggerType.TOKEN_THRESHOLD if should_compress else None,
            urgency_score=urgency,
            reason=f"Token usage: {current_ratio:.1%} (threshold: {threshold_ratio:.1%})",
            metadata={
                "current_tokens": stats.total_tokens,
                "context_window": context_window,
                "current_ratio": current_ratio,
                "threshold_ratio": threshold_ratio
            }
        )


class MessageCountTrigger(TriggerEvaluator):
    """Trigger based on message count."""
    
    def evaluate(
        self,
        condition: TriggerCondition,
        stats: ContextStats,
        messages: List[Message],
        context_window: int,
        **kwargs
    ) -> TriggerResult:
        threshold = int(condition.value)
        current_count = stats.message_count
        
        should_compress = current_count >= threshold
        urgency = min(1.0, current_count / threshold) if threshold > 0 else 0
        
        return TriggerResult(
            should_compress=should_compress,
            triggered_by=TriggerType.MESSAGE_COUNT if should_compress else None,
            urgency_score=urgency,
            reason=f"Message count: {current_count} (threshold: {threshold})",
            metadata={
                "current_count": current_count,
                "threshold": threshold
            }
        )


class TimeIntervalTrigger(TriggerEvaluator):
    """Trigger based on time since last compression."""
    
    def evaluate(
        self,
        condition: TriggerCondition,
        stats: ContextStats,
        messages: List[Message],
        context_window: int,
        **kwargs
    ) -> TriggerResult:
        # Parse interval value (e.g., "5m", "1h", "30s")
        interval_str = str(condition.value)
        interval_seconds = self._parse_interval(interval_str)
        
        last_compression = stats.last_compression_time
        if last_compression is None:
            # If never compressed, check from first message
            if messages:
                last_compression = messages[0].timestamp
            else:
                return TriggerResult(
                    should_compress=False,
                    reason="No messages to compress"
                )
        
        time_since = (datetime.now() - last_compression).total_seconds()
        should_compress = time_since >= interval_seconds
        urgency = min(1.0, time_since / interval_seconds) if interval_seconds > 0 else 0
        
        return TriggerResult(
            should_compress=should_compress,
            triggered_by=TriggerType.TIME_INTERVAL if should_compress else None,
            urgency_score=urgency,
            reason=f"Time since last compression: {time_since:.0f}s (threshold: {interval_seconds}s)",
            metadata={
                "time_since_seconds": time_since,
                "interval_seconds": interval_seconds
            }
        )
    
    def _parse_interval(self, interval_str: str) -> int:
        """Parse interval string to seconds."""
        interval_str = interval_str.strip().lower()
        
        if interval_str.endswith("s"):
            return int(interval_str[:-1])
        elif interval_str.endswith("m"):
            return int(interval_str[:-1]) * 60
        elif interval_str.endswith("h"):
            return int(interval_str[:-1]) * 3600
        elif interval_str.endswith("d"):
            return int(interval_str[:-1]) * 86400
        else:
            return int(interval_str)


class EventTrigger(TriggerEvaluator):
    """Trigger based on specific events."""
    
    def evaluate(
        self,
        condition: TriggerCondition,
        stats: ContextStats,
        messages: List[Message],
        context_window: int,
        **kwargs
    ) -> TriggerResult:
        event_name = condition.metadata.get("event_name", condition.value)
        triggered_event = kwargs.get("event")
        
        should_compress = triggered_event == event_name
        
        return TriggerResult(
            should_compress=should_compress,
            triggered_by=TriggerType.EVENT if should_compress else None,
            urgency_score=0.8 if should_compress else 0.0,
            reason=f"Event trigger: {event_name}" if should_compress else "No matching event",
            metadata={"event_name": event_name, "triggered_event": triggered_event}
        )


class TriggeringEngine:
    """
    Main triggering engine that evaluates multiple conditions
    and makes intelligent compression decisions.
    """
    
    def __init__(self, conditions: List[TriggerCondition] = None):
        self.conditions = conditions or []
        self._evaluators: Dict[TriggerType, TriggerEvaluator] = {
            TriggerType.TOKEN_THRESHOLD: TokenThresholdTrigger(),
            TriggerType.MESSAGE_COUNT: MessageCountTrigger(),
            TriggerType.TIME_INTERVAL: TimeIntervalTrigger(),
            TriggerType.EVENT: EventTrigger(),
        }
        
        # Custom scoring weights for intelligent decision
        self._weights = {
            TriggerType.TOKEN_THRESHOLD: 1.0,
            TriggerType.MESSAGE_COUNT: 0.6,
            TriggerType.TIME_INTERVAL: 0.4,
            TriggerType.EVENT: 0.8,
        }
    
    def add_condition(self, condition: TriggerCondition):
        """Add a trigger condition."""
        self.conditions.append(condition)
    
    def remove_condition(self, trigger_type: TriggerType):
        """Remove all conditions of a specific type."""
        self.conditions = [c for c in self.conditions if c.type != trigger_type]
    
    def set_weight(self, trigger_type: TriggerType, weight: float):
        """Set the weight for a trigger type in intelligent scoring."""
        self._weights[trigger_type] = weight
    
    def evaluate(
        self,
        stats: ContextStats,
        messages: List[Message],
        context_window: int,
        **kwargs
    ) -> TriggerResult:
        """
        Evaluate all conditions and return the combined result.
        
        Uses intelligent scoring to determine if compression should occur,
        considering multiple factors and their weights.
        """
        if not self.conditions:
            return TriggerResult(
                should_compress=False,
                reason="No trigger conditions configured"
            )
        
        results: List[TriggerResult] = []
        
        # Evaluate each condition
        for condition in self.conditions:
            if not condition.enabled:
                continue
            
            evaluator = self._evaluators.get(condition.type)
            if not evaluator:
                logger.warning(f"No evaluator for trigger type: {condition.type}")
                continue
            
            result = evaluator.evaluate(
                condition, stats, messages, context_window, **kwargs
            )
            results.append(result)
        
        if not results:
            return TriggerResult(
                should_compress=False,
                reason="No enabled conditions to evaluate"
            )
        
        # Calculate weighted urgency score
        total_weight = 0
        weighted_urgency = 0
        triggered_conditions = []
        
        for i, result in enumerate(results):
            condition = self.conditions[i]
            weight = self._weights.get(condition.type, 0.5)
            
            weighted_urgency += result.urgency_score * weight
            total_weight += weight
            
            if result.should_compress:
                triggered_conditions.append(result)
        
        final_urgency = weighted_urgency / total_weight if total_weight > 0 else 0
        
        # Determine if we should compress
        # Either any condition is triggered, or urgency score is very high
        should_compress = len(triggered_conditions) > 0 or final_urgency >= 0.9
        
        # Find the most urgent trigger
        most_urgent = max(results, key=lambda r: r.urgency_score) if results else None
        
        return TriggerResult(
            should_compress=should_compress,
            triggered_by=most_urgent.triggered_by if most_urgent and should_compress else None,
            urgency_score=final_urgency,
            reason=self._build_reason(results, triggered_conditions),
            metadata={
                "all_results": [
                    {
                        "type": self.conditions[i].type.value,
                        "should_compress": r.should_compress,
                        "urgency": r.urgency_score,
                        "reason": r.reason
                    }
                    for i, r in enumerate(results)
                ],
                "triggered_count": len(triggered_conditions),
                "weighted_urgency": final_urgency
            }
        )
    
    def _build_reason(
        self,
        all_results: List[TriggerResult],
        triggered: List[TriggerResult]
    ) -> str:
        """Build a human-readable reason string."""
        if not triggered:
            return "No triggers activated"
        
        reasons = [r.reason for r in triggered if r.reason]
        return " | ".join(reasons) if reasons else "Compression triggered"
    
    def should_compress_now(
        self,
        stats: ContextStats,
        messages: List[Message],
        context_window: int,
        **kwargs
    ) -> bool:
        """Simple boolean check for whether to compress."""
        result = self.evaluate(stats, messages, context_window, **kwargs)
        return result.should_compress


def create_default_triggers(
    token_threshold: float = 0.75,
    message_threshold: int = 50,
    time_interval: str = "10m"
) -> List[TriggerCondition]:
    """Create a default set of trigger conditions."""
    return [
        TriggerCondition(
            type=TriggerType.TOKEN_THRESHOLD,
            value=token_threshold,
            enabled=True,
            priority=10
        ),
        TriggerCondition(
            type=TriggerType.MESSAGE_COUNT,
            value=message_threshold,
            enabled=True,
            priority=5
        ),
        TriggerCondition(
            type=TriggerType.TIME_INTERVAL,
            value=time_interval,
            enabled=False,  # Disabled by default
            priority=1
        ),
    ]
