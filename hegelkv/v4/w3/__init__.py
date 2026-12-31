"""MEIS v4 Wave 3 additive modules (MEIS-Reconstruct, Shadow Portal, Joint Bloom, Probes).

Worker 0 owns this package initializer and `contracts.py`.
Parallel workers add standalone modules under `hegelkv/v4/w3/`.
"""
from hegelkv.v4.w3.contracts import (
    INVALID_PAGE_ID,
    K_MAX_DEFAULT,
    LAYOUT_NAMES,
    BudgetController,
    Layout,
    LayoutBuilder,
    ReplayEngine,
    Route,
    SemanticScout,
    ServingBackend,
    Trace,
    VoteSelector,
    assert_finite_json,
    gap_positions,
    hash_bytes,
    hash_int_seq,
    safe_gap_cap,
)

__all__ = [
    "INVALID_PAGE_ID",
    "K_MAX_DEFAULT",
    "LAYOUT_NAMES",
    "BudgetController",
    "Layout",
    "LayoutBuilder",
    "ReplayEngine",
    "Route",
    "SemanticScout",
    "ServingBackend",
    "Trace",
    "VoteSelector",
    "assert_finite_json",
    "gap_positions",
    "hash_bytes",
    "hash_int_seq",
    "safe_gap_cap",
]
