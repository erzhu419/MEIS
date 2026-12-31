"""Wave 4 write/read geometry on a fixed chronological survivor union."""
from __future__ import annotations

from itertools import pairwise
from typing import Any, Mapping, Sequence

import torch

from hegelkv.v4.track2_recompress import rotate_keys_delta
from hegelkv.v4.w3.runtime import UnsupportedPosition
from hegelkv.v4.w4.contracts import (
    assert_paired_geometry_inputs,
    bounded_layout_positions,
    hash_int_seq,
    paired_route_hash_rope_independent,
    resolve_gsafe_cap,
    survivor_hash,
)


GEOMETRY_ARMS = (
    "D", "X64", "Y64", "Gsafe", "C", "Y",
    "Gsafe_gap_after_sink", "Gsafe_gap_before_tail",
)


def _runs(ordered: Sequence[int]) -> int:
    return int(bool(ordered)) + sum(b > a + 1 for a, b in pairwise(ordered))


def build_geometry_layout(
    indices: Sequence[int], next_position: int, arm: str, *,
    sink_end: int = 64, tail_start: int | None = None, n_online: int = 64,
    max_pos: int = 32768, hard_cap: int = 64,
    ranked_page_ids: Sequence[int] | None = None,
    physical_read_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Return both frames, including the virtual question cuts in the hashes.

    Supply the frozen proposal order and physical reads when replaying a route.
    For a bare survivor union, the only available order is chronological.
    """
    if arm not in GEOMETRY_ARMS:
        raise ValueError(f"Unknown geometry arm: {arm}")
    if len(indices) + n_online > max_pos:
        raise UnsupportedPosition("Survivors plus online reservation exceed the reader limit")
    safe = resolve_gsafe_cap(indices, next_position, n_online, max_pos, hard_cap)
    if tail_start is None:
        # Same page alignment as W3 RawArchiveStore.build_layout.
        tail_start = max(0, next_position - 512) // 64 * 64
    write_cap, read_cap = {
        "D": (0, 0), "X64": (64, 0), "Y64": (0, 64),
        "C": (None, None), "Y": (0, None),
    }.get(arm, (safe, safe))
    placebo = {
        "Gsafe_gap_after_sink": "all_gap_after_sink",
        "Gsafe_gap_before_tail": "all_gap_before_tail",
    }.get(arm)
    write, qw, read, qr, meta = bounded_layout_positions(
        indices, next_position, write_gap_cap=write_cap, read_gap_cap=read_cap,
        sink_end=sink_end, tail_start=tail_start, placebo=placebo,
    )
    if max(qw, qr) + n_online > max_pos:
        raise UnsupportedPosition(f"{arm} exceeds {max_pos} positions with {n_online} reserved")
    meta.update(
        write_gap_cap=write_cap, read_gap_cap=read_cap, placebo=placebo,
        n_runs=_runs(indices),
        n_gaps=sum(b > a + 1 for a, b in pairwise((-1, *indices, next_position))),
    )
    if physical_read_ids is None:
        physical_read_ids = sorted({i // 64 for i in indices})
    if ranked_page_ids is None:
        ranked_page_ids = physical_read_ids
    return {
        "arm": arm,
        "write_positions": write, "q_write": qw,
        "read_positions": read, "q_read": qr,
        # Use the same cut delimiter as W3 Layout.
        "write_layout_hash": hash_int_seq([*write, -1, qw]),
        "read_layout_hash": hash_int_seq([*read, -1, qr]),
        "survivor_hash": survivor_hash(indices),
        "route_hash_rope_indep": paired_route_hash_rope_independent(
            ranked_page_ids, physical_read_ids, indices,
        ),
        "meta": meta,
    }


def rephase_keys(
    engine, keys: torch.Tensor, write_positions: Sequence[int], read_positions: Sequence[int],
) -> torch.Tensor:
    """Move already rotated keys from the causal write frame to the read frame."""
    if keys.ndim < 2 or len(write_positions) != keys.size(-2) or len(read_positions) != keys.size(-2):
        raise ValueError("Expected one write and read position per key")
    if tuple(write_positions) == tuple(read_positions):
        return keys
    delta = torch.tensor([r - w for w, r in zip(write_positions, read_positions)], device=keys.device)
    return rotate_keys_delta(keys, delta, engine.model.model.rotary_emb.inv_freq)


def compute_stratification(
    selected_pages: Sequence[int], gold_page: int, directive_page: int,
    stale_page: int, prefix_len: int, page_size: int = 64,
) -> dict[str, Any]:
    """Score one retained R6 session after routing, in physical coordinates.

    Each contiguous selected run is one fragment. Distance counts intervening
    tokens from the end of the latest read support page to the question cut.
    The stale record is a distractor unless it shares a support page.
    """
    pages = set(selected_pages)
    if page_size <= 0 or prefix_len < 0 or any(p < 0 or p * page_size >= prefix_len for p in pages):
        raise ValueError("Invalid page size, prefix length or selection")
    supports = {gold_page, directive_page}
    hits = supports & pages
    runs = _runs(sorted(pages))
    return {
        "joint_coverage": supports <= pages,
        "n_runs": runs,
        "fragments_per_session": runs,
        "distractor_pages": len(pages - supports),
        "stale_included": stale_page in pages,
        "final_support_distance": max(0, prefix_len - (max(hits) + 1) * page_size) if hits else None,
    }


def run_geometry_arm_pair_check(ref_row: Mapping[str, Any], cand_row: Mapping[str, Any]) -> None:
    """Require matching nonempty prefix, question, survivor and route digests."""
    assert_paired_geometry_inputs(ref_row, cand_row)
