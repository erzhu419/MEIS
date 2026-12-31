"""Shared immutable contracts and geometry primitives for MEIS v4 Wave 3.

Matches `workflow/03_meis_v4/attachments/MEIS_v4_wave3_dispatch.md` and
`workflow/03_meis_v4/attachments/MEIS_v4_fourcell_audit.py`.
"""
from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

INVALID_PAGE_ID: int = -1
K_MAX_DEFAULT: int = 32
LAYOUT_NAMES: tuple[str, ...] = (
    "A",
    "B_static",
    "C",
    "D",
    "X",
    "Y",
    "G64_G64",
    "P_G64",
    "Gsafe",
)


def hash_bytes(data: bytes) -> str:
    """Return full SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def hash_int_seq(values: Sequence[int]) -> str:
    """Deterministic SHA-256 digest of a signed int64 sequence."""
    h = hashlib.sha256()
    arr = [int(v) for v in values]
    h.update(struct.pack("<Q", len(arr)))
    if arr:
        h.update(struct.pack(f"<{len(arr)}q", *arr))
    return h.hexdigest()


def assert_finite_json(obj: Any, path: str = "$") -> None:
    """Raise ValueError if any nested float is NaN or Inf."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            assert_finite_json(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_finite_json(v, f"{path}[{i}]")


def gap_positions(
    indices: Sequence[int],
    next_position: int,
    gap_cap: int | None = None,
) -> tuple[list[int], int]:
    """Return (survivor positions, first query position).

    Exact match to `MEIS_v4_fourcell_audit.py`:
    - `gap_cap=None` yields physical coordinates (Cell C).
    - `gap_cap=0` yields compact contiguous coordinates (Cell D).
    - `gap_cap=delta` caps every omitted gap (including the virtual -1 origin
      and final gap to `next_position`) at `delta`.
    """
    if gap_cap is not None and (
        isinstance(gap_cap, bool) or not isinstance(gap_cap, int) or gap_cap < 0
    ):
        raise ValueError(f"gap_cap must be None or non-negative int, got {gap_cap!r}")
    if isinstance(next_position, bool) or not isinstance(next_position, int):
        raise ValueError(f"next_position must be int, got {next_position!r}")

    prev = -1
    out = -1
    result: list[int] = []
    for raw in (*indices, next_position):
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise ValueError(f"position index must be int, got {raw!r}")
        if raw <= prev:
            raise ValueError(
                f"physical positions must be strictly increasing: {raw} <= {prev}"
            )
        gap = raw - prev - 1
        out += 1 + (gap if gap_cap is None else min(gap, gap_cap))
        result.append(out)
        prev = raw
    return result[:-1], result[-1]


def safe_gap_cap(
    n_surv: int,
    n_online: int,
    n_gaps: int,
    *,
    max_pos: int = 32768,
    hard_cap: int = 64,
) -> int:
    """Compute bounded inter-run gap cap fitting within `max_pos`.

    Implements: `min(hard_cap, floor((max_pos - n_surv - n_online) / m))`,
    handling `m == 0` directly and rejecting `n_surv + n_online > max_pos`.
    """
    if n_surv < 0 or n_online < 0 or n_gaps < 0:
        raise ValueError("n_surv, n_online, and n_gaps must be non-negative")
    if n_surv + n_online > max_pos:
        raise ValueError(
            f"survivor+online tokens ({n_surv}+{n_online}) exceed max_pos ({max_pos})"
        )
    if n_gaps == 0:
        return hard_cap
    slack = max_pos - n_surv - n_online
    return max(0, min(hard_cap, slack // n_gaps))


def _dedup_ranked_pages(
    ranked_page_ids: Sequence[int],
    valid_mask: Sequence[bool],
    k_max: int,
    invalid_id: int,
) -> tuple[tuple[int, ...], tuple[bool, ...]]:
    """Deduplicate valid page IDs preserving first-seen rank order, then pad/truncate to `k_max`."""
    if len(ranked_page_ids) != len(valid_mask):
        raise ValueError("ranked_page_ids and valid_mask must have identical lengths")
    deduped: list[int] = []
    seen: set[int] = set()
    for pid, valid in zip(ranked_page_ids, valid_mask):
        pid_i = int(pid)
        if not valid or pid_i == invalid_id:
            continue
        if pid_i < 0:
            raise ValueError(f"Valid page ID must be non-negative, got {pid_i}")
        if pid_i in seen:
            continue
        seen.add(pid_i)
        deduped.append(pid_i)
        if len(deduped) == k_max:
            break
    padded_ids = tuple(deduped + [invalid_id] * (k_max - len(deduped)))
    padded_mask = tuple([True] * len(deduped) + [False] * (k_max - len(deduped)))
    return padded_ids, padded_mask


@dataclass(frozen=True)
class Route:
    """Immutable router output conforming to the Wave 3 boundary contract."""

    ranked_page_ids: tuple[int, ...]
    valid_mask: tuple[bool, ...]
    k: int
    scores: tuple[float, ...] = ()
    entropy: float = 0.0
    margin: float = 0.0
    coverage: float = 0.0
    charged_physical_reads: int = 0
    index_bytes: int = 0
    route_ms: float = 0.0
    k_max: int = K_MAX_DEFAULT
    invalid_id: int = INVALID_PAGE_ID
    selector_name: str = ""
    route_hash: str = ""

    def __post_init__(self) -> None:
        if self.k_max <= 0:
            raise ValueError("k_max must be positive")
        if self.k < 0 or self.k > self.k_max:
            raise ValueError(f"k={self.k} out of range [0, {self.k_max}]")
        if len(self.ranked_page_ids) != len(self.valid_mask):
            raise ValueError("ranked_page_ids and valid_mask length mismatch")
        if len(self.ranked_page_ids) != self.k_max:
            raise ValueError(
                f"ranked_page_ids length {len(self.ranked_page_ids)} != k_max {self.k_max}"
            )
        seen: set[int] = set()
        valid_count = 0
        for pid, valid in zip(self.ranked_page_ids, self.valid_mask):
            if valid:
                if pid == self.invalid_id or pid < 0:
                    raise ValueError(f"Invalid valid page id: {pid}")
                if pid in seen:
                    raise ValueError(f"Duplicate valid page id in Route: {pid}")
                seen.add(pid)
                valid_count += 1
            elif pid != self.invalid_id:
                raise ValueError(f"Masked-out slot must use invalid_id={self.invalid_id}, got {pid}")
        if valid_count > self.k:
            raise ValueError(f"valid_count={valid_count} exceeds k={self.k}")
        if self.scores and len(self.scores) != self.k_max:
            raise ValueError("scores must be empty or match k_max")
        for val_name in ("entropy", "margin", "coverage", "route_ms"):
            val = float(getattr(self, val_name))
            if not math.isfinite(val):
                raise ValueError(f"Route.{val_name} must be finite, got {val}")
        if not self.route_hash:
            object.__setattr__(self, "route_hash", hash_int_seq(self.chronological_pages()))

    def chronological_pages(self) -> tuple[int, ...]:
        """Return valid selected page IDs sorted strictly ascending for materialization."""
        return tuple(
            sorted(pid for pid, v in zip(self.ranked_page_ids, self.valid_mask) if v)
        )

    @classmethod
    def from_raw(
        cls,
        ranked_page_ids: Sequence[int],
        valid_mask: Sequence[bool] | None = None,
        *,
        k: int | None = None,
        scores: Sequence[float] = (),
        entropy: float = 0.0,
        margin: float = 0.0,
        coverage: float = 0.0,
        charged_physical_reads: int = 0,
        index_bytes: int = 0,
        route_ms: float = 0.0,
        k_max: int = K_MAX_DEFAULT,
        invalid_id: int = INVALID_PAGE_ID,
        selector_name: str = "",
    ) -> "Route":
        """Build a deduplicated, padded `Route` (dedup strictly before truncation)."""
        raw_ids = [int(x) for x in ranked_page_ids]
        raw_mask = (
            [x != invalid_id for x in raw_ids]
            if valid_mask is None
            else [bool(m) for m in valid_mask]
        )
        eff_k = k_max if k is None else int(k)
        if eff_k < 0 or eff_k > k_max:
            raise ValueError(f"k={eff_k} out of range [0, {k_max}]")
        padded_ids, padded_mask = _dedup_ranked_pages(raw_ids, raw_mask, k_max, invalid_id)
        # Apply k budget after deduplication.
        if eff_k < k_max:
            padded_ids = tuple(
                pid if i < eff_k else invalid_id for i, pid in enumerate(padded_ids)
            )
            padded_mask = tuple(m if i < eff_k else False for i, m in enumerate(padded_mask))
        score_map: dict[int, float] = {}
        if scores:
            if len(scores) != len(raw_ids):
                raise ValueError("scores must align with ranked_page_ids")
            for pid, valid, sc in zip(raw_ids, raw_mask, scores):
                if valid and pid not in score_map:
                    score_map[pid] = float(sc)
        padded_scores = (
            tuple(score_map.get(pid, 0.0) if m else 0.0 for pid, m in zip(padded_ids, padded_mask))
            if scores
            else ()
        )
        return cls(
            ranked_page_ids=padded_ids,
            valid_mask=padded_mask,
            k=eff_k,
            scores=padded_scores,
            entropy=float(entropy),
            margin=float(margin),
            coverage=float(coverage),
            charged_physical_reads=int(charged_physical_reads),
            index_bytes=int(index_bytes),
            route_ms=float(route_ms),
            k_max=k_max,
            invalid_id=invalid_id,
            selector_name=selector_name,
        )


@dataclass(frozen=True)
class Layout:
    """Immutable survivor layout separating write and read coordinate frames."""

    layout_name: str
    physical_token_indices: tuple[int, ...]
    packed_token_ids: tuple[int, ...]
    write_positions: tuple[int, ...]
    read_positions: tuple[int, ...]
    query_start_read_pos: int
    accepted_context_limit: int
    prefix_version: str = "v0"
    query_start_write_pos: int = 0
    survivor_hash: str = ""
    write_layout_hash: str = ""
    read_layout_hash: str = ""

    def __post_init__(self) -> None:
        n = len(self.physical_token_indices)
        if not (len(self.packed_token_ids) == len(self.write_positions) == len(self.read_positions) == n):
            raise ValueError("Layout sequence fields must have identical lengths")
        for seq_name, seq in (
            ("physical_token_indices", self.physical_token_indices),
            ("write_positions", self.write_positions),
            ("read_positions", self.read_positions),
        ):
            for i in range(1, len(seq)):
                if seq[i] <= seq[i - 1]:
                    raise ValueError(f"{seq_name} must be strictly increasing at index {i}")
            if seq and seq[0] < 0:
                raise ValueError(f"{seq_name} must be non-negative")
        if self.query_start_read_pos < (self.read_positions[-1] + 1 if self.read_positions else 0):
            raise ValueError("query_start_read_pos overlaps survivor read positions")
        if self.query_start_read_pos > self.accepted_context_limit:
            raise ValueError(
                f"query_start_read_pos={self.query_start_read_pos} > accepted_context_limit={self.accepted_context_limit}"
            )
        if not self.survivor_hash:
            object.__setattr__(
                self,
                "survivor_hash",
                hash_int_seq([*self.physical_token_indices, -1, *self.packed_token_ids]),
            )
        if not self.write_layout_hash:
            object.__setattr__(
                self,
                "write_layout_hash",
                hash_int_seq([*self.write_positions, -1, self.query_start_write_pos]),
            )
        if not self.read_layout_hash:
            object.__setattr__(
                self,
                "read_layout_hash",
                hash_int_seq([*self.read_positions, -1, self.query_start_read_pos]),
            )

    def cache_key(self, model_id: str, layer_boundary: int = 0) -> str:
        """Return collision-resistant KV cache key tied to revision, survivor, layout, and boundary."""
        raw = "|".join([
            model_id,
            self.prefix_version,
            self.survivor_hash,
            self.write_layout_hash,
            self.read_layout_hash,
            str(int(layer_boundary)),
        ]).encode("utf-8")
        return hash_bytes(raw)


@dataclass(frozen=True)
class Trace:
    """Immutable per-example execution trace for paired auditing and latency accounting."""

    cohort_id: str
    branch: str
    sha: str
    model_tag: str
    dtype: str
    seed: int
    budget: int
    hashes: Mapping[str, str] = field(default_factory=dict)
    answer_tokens: tuple[int, ...] = ()
    text: str = ""
    stop_reason: str = ""
    route_diag: Mapping[str, Any] = field(default_factory=dict)
    byte_counts: Mapping[str, int] = field(default_factory=dict)
    timings_ms: Mapping[str, float] = field(default_factory=dict)
    peak_vram_mb: float = 0.0
    peak_cpu_mb: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = {
            "cohort_id": self.cohort_id,
            "branch": self.branch,
            "sha": self.sha,
            "model_tag": self.model_tag,
            "dtype": self.dtype,
            "seed": self.seed,
            "budget": self.budget,
            "hashes": dict(self.hashes),
            "answer_tokens": list(self.answer_tokens),
            "text": self.text,
            "stop_reason": self.stop_reason,
            "route_diag": dict(self.route_diag),
            "byte_counts": dict(self.byte_counts),
            "timings_ms": dict(self.timings_ms),
            "peak_vram_mb": float(self.peak_vram_mb),
            "peak_cpu_mb": float(self.peak_cpu_mb),
            "error": self.error,
        }
        assert_finite_json(d)
        return d


@runtime_checkable
class LayoutBuilder(Protocol):
    def build_layout(
        self,
        name: str,
        physical_indices: Sequence[int],
        token_ids: Sequence[int],
        next_position: int,
        *,
        accepted_context_limit: int = 32768,
        prefix_version: str = "v0",
    ) -> Layout: ...


@runtime_checkable
class ReplayEngine(Protocol):
    def reconstruct(
        self,
        model: Any,
        layout: Layout,
        *,
        donor_state: Any = None,
        layer_boundary: int = 0,
    ) -> Any: ...


@runtime_checkable
class VoteSelector(Protocol):
    def select_pages(
        self,
        query_hidden_or_q: Any,
        page_keys_or_index: Any,
        eligible_pages: Sequence[int],
        *,
        top_k: int,
        page_cap: int = K_MAX_DEFAULT,
    ) -> Route: ...


@runtime_checkable
class SemanticScout(Protocol):
    def build_index(self, token_ids: Sequence[int], page_size: int = 64) -> Any: ...

    def route(
        self,
        question_ids: Sequence[int],
        index: Any,
        eligible_pages: Sequence[int],
        *,
        top_k: int = 16,
    ) -> Route: ...


@runtime_checkable
class BudgetController(Protocol):
    def choose_budget(self, route: Route, *, cost_lambda: float = 0.0) -> int: ...


@runtime_checkable
class ServingBackend(Protocol):
    def answer(
        self,
        question_ids: Sequence[int],
        *,
        max_new_tokens: int = 32,
        mode: str = "raw_archive",
    ) -> Trace: ...
