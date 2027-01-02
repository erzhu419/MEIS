"""MEIS v5: Native Zero-Full-KV Hierarchical Hegel-Attention (Regime S)."""

from .config import (
    SPECIAL_TOKENS,
    SPECIAL_TOKEN_IDS,
    SLOTS_12,
    ModelConfig,
    SlotSpec,
    TrainConfig,
)
from .contracts import (
    ATMSGraphSpec,
    BatchSample,
    ForwardOutput,
    MemoryContext,
    StructuredRecord,
)

__all__ = [
    "SPECIAL_TOKENS",
    "SPECIAL_TOKEN_IDS",
    "SLOTS_12",
    "ModelConfig",
    "SlotSpec",
    "TrainConfig",
    "ATMSGraphSpec",
    "BatchSample",
    "ForwardOutput",
    "MemoryContext",
    "StructuredRecord",
]
