"""
Compression strategies for context management.
"""
from .base import (
    BaseCompressionStrategy,
    CompressionContext,
    StrategyRegistry,
)
from .summarization import (
    RollingSummaryStrategy,
    StructuredSummaryStrategy,
    IterativeSummaryStrategy,
)
from .trimming import (
    ToolOutputClearingStrategy,
    RestorableContentStrategy,
)
from .engine import (
    CompressionEngine,
    create_default_compression_engine,
)

__all__ = [
    # Base
    "BaseCompressionStrategy",
    "CompressionContext",
    "StrategyRegistry",
    # Summarization
    "RollingSummaryStrategy",
    "StructuredSummaryStrategy",
    "IterativeSummaryStrategy",
    # Trimming
    "ToolOutputClearingStrategy",
    "RestorableContentStrategy",
    # Engine
    "CompressionEngine",
    "create_default_compression_engine",
]
