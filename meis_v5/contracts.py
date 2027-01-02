"""Shared immutable interfaces separating address resolution from value consumption."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor


@dataclass(frozen=True)
class ATMSGraphSpec:
    """Declarative OR-of-AND assumption support graph for exact host closure."""

    nodes: tuple[str, ...]
    grounded_roots: tuple[str, ...]
    # Maps derived node_id -> tuple of conjunction clauses (each clause is a tuple of premises).
    proofs: dict[str, tuple[tuple[str, ...], ...]] = field(default_factory=dict)
    revoked_nodes: tuple[str, ...] = ()
    # Optional explicit directed edges (src, dst) for conservative union impact accounting.
    old_edges: tuple[tuple[str, str], ...] = ()
    new_edges: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class StructuredRecord:
    """One addressable record with STRICT header/payload separation.

    INVARIANT: `header_token_ids` MUST NEVER contain protected payload tokens from
    `payload_token_ids`. Enc_addr reads only `header_token_ids` and public metadata;
    Enc_value reads only `payload_token_ids` for authorized terminal records.
    """

    record_id: str
    role: str  # e.g., "binding", "terminal", "distractor", "neutral"
    canonical_role: str  # anonymized role shown to isolated value reader (no physical page id)
    scope_id: str
    entity_id: str
    relation: str
    epoch: int
    physical_pos: int
    binding_key: str  # logical binding handle linking Pass-1 binding -> Pass-2 terminal
    header_token_ids: tuple[int, ...]
    payload_token_ids: tuple[int, ...]
    support_node: str  # node ID in ATMSGraphSpec governing eligibility
    is_valid_gt: bool = True
    is_binding_header: bool = False
    is_terminal_record: bool = False


@dataclass(frozen=True)
class MemoryContext:
    """Complete structured memory context passed alongside a query sequence."""

    records: tuple[StructuredRecord, ...]
    graph: ATMSGraphSpec | None = None
    # Ground-truth labels (TRAINING LOSS & ORACLE DIAGNOSTICS ONLY — NEVER read by forward policy!)
    valid_binding_ids: tuple[str, ...] = ()
    valid_terminal_ids: tuple[str, ...] = ()
    # Valid (binding_record_id, terminal_record_id) pairs for exact path marginalization loss.
    valid_paths: tuple[tuple[str, str], ...] = ()
    # Eligible mask precomputed by host verified support closure (1=eligible, 0=quarantined).
    eligible_mask: tuple[bool, ...] = ()
    # Optional list of binding-record indices visible during Pass 1 (defaults to all binding headers).
    pass1_candidate_indices: tuple[int, ...] | None = None
    # Clean isolated query flag: if True, upper causal stack only sees tokens >= query_start_idx
    # plus authorized cross-attended value spans (blocks SWA relay leakage).
    isolate_query_segment: bool = False
    query_start_idx: int = 0
    # Optional metadata for diagnostics (e.g., family_id, condition M1..M7, depth, layout).
    meta: dict[str, Any] = field(default_factory=dict)
    # Public query constraints for typed terminal selection.
    query_scope_id: str | None = None
    query_entity_id: str | None = None


@dataclass
class BatchSample:
    """One microbatch=1 training or evaluation item returned by data_mix / benchmarks."""

    kind: str  # "text" | "f1_binding" | "f2_interference" | "f3_atms"
    input_ids: Tensor  # [1, T] long
    target_ids: Tensor  # [1, T] long (-100 ignored)
    doc_ids: Tensor | None = None  # [1, T] long document IDs for reset masking
    boundary_pos: Tensor | None = None  # [1, T] long position within chunk [0..B-1]
    answer_mask: Tensor | None = None  # [1, T] bool (strictly answer tokens for L_answer)
    memory: MemoryContext | None = None
    # Optional authority-preserving counterfactual twin for L_counterfactual
    cf_input_ids: Tensor | None = None
    cf_memory: MemoryContext | None = None
    cf_preserves_answer: bool = False
    family_id: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ForwardOutput:
    """Unified return object emitted by every MEIS v5 arm."""

    logits: Tensor  # [B, T, V]
    # Auxiliary routing/validity tensors (None for pure LM baselines without memory reader)
    route_loss: Tensor | None = None
    valid_logits: Tensor | None = None  # [R] logits for BCEWithLogits vs verified eligibility
    valid_targets: Tensor | None = None  # [R] float {0, 1}
    pass1_probs: Tensor | None = None  # [N_b]
    pass2_probs: Tensor | None = None  # [N_t]
    selected_binding_idx: int | None = None
    selected_terminal_indices: tuple[int, ...] = ()
    # Diagnostics
    distractor_sensitivity: Tensor | None = None  # sum_{i in D} |a_i - lambda b_i|
    diff_lambda: float | None = None
    quarantine_grad_leak: float | None = None
    state_bits: int = 0
    extras: dict[str, Any] = field(default_factory=dict)
