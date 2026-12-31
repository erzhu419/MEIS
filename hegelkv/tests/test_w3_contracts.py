"""Unit tests for Wave 3 shared contracts and geometry helpers."""
from __future__ import annotations

import math
import pytest

from hegelkv.v4.w3 import (
    INVALID_PAGE_ID,
    K_MAX_DEFAULT,
    Layout,
    Route,
    Trace,
    assert_finite_json,
    gap_positions,
    hash_int_seq,
    safe_gap_cap,
)


def test_gap_positions_matches_turn10_audit():
    idx = [0, 1, 7, 10]
    assert gap_positions(idx, 15, None) == (idx, 15)
    assert gap_positions(idx, 15, 0) == ([0, 1, 2, 3], 4)
    assert gap_positions(idx, 15, 2) == ([0, 1, 4, 7], 10)
    assert gap_positions([], 9, 1) == ([], 1)
    assert gap_positions([], 9, None) == ([], 9)
    with pytest.raises(ValueError):
        gap_positions([0, 0], 5, 0)
    with pytest.raises(ValueError):
        gap_positions([0, 5], 5, 0)
    with pytest.raises(ValueError):
        gap_positions([0, 2], 5, -1)


def test_safe_gap_cap_bounds():
    assert safe_gap_cap(1000, 100, 0, max_pos=32768, hard_cap=64) == 64
    assert safe_gap_cap(1000, 100, 10, max_pos=32768, hard_cap=64) == 64
    assert safe_gap_cap(32000, 500, 10, max_pos=32768, hard_cap=64) == 26
    assert safe_gap_cap(32768, 0, 1, max_pos=32768, hard_cap=64) == 0
    with pytest.raises(ValueError):
        safe_gap_cap(32700, 100, 5, max_pos=32768)


def test_route_dedup_before_truncation_and_chronological():
    r = Route.from_raw(
        [5, 5, 2, 9, 2, 1],
        scores=[0.9, 0.8, 0.7, 0.6, 0.5, 0.4],
        k=3,
        selector_name="test",
    )
    assert r.k_max == K_MAX_DEFAULT
    assert r.k == 3
    assert r.ranked_page_ids[:4] == (5, 2, 9, INVALID_PAGE_ID)
    assert r.valid_mask[:4] == (True, True, True, False)
    assert r.scores[:4] == (0.9, 0.7, 0.6, 0.0)
    assert r.chronological_pages() == (2, 5, 9)
    assert r.route_hash == hash_int_seq((2, 5, 9))

    with pytest.raises(ValueError):
        Route(
            ranked_page_ids=(1, 1) + (INVALID_PAGE_ID,) * (K_MAX_DEFAULT - 2),
            valid_mask=(True, True) + (False,) * (K_MAX_DEFAULT - 2),
            k=2,
        )


def test_layout_hashes_and_cache_key():
    phys = (0, 1, 10, 11)
    toks = (101, 102, 201, 202)
    r_pos, q_start = gap_positions(phys, 20, 2)
    lay_c = Layout(
        layout_name="C",
        physical_token_indices=phys,
        packed_token_ids=toks,
        write_positions=phys,
        read_positions=phys,
        query_start_read_pos=20,
        query_start_write_pos=20,
        accepted_context_limit=32768,
        prefix_version="v1",
    )
    lay_x = Layout(
        layout_name="X",
        physical_token_indices=phys,
        packed_token_ids=toks,
        write_positions=phys,
        read_positions=tuple(r_pos),
        query_start_read_pos=q_start,
        query_start_write_pos=20,
        accepted_context_limit=32768,
        prefix_version="v1",
    )
    assert lay_c.survivor_hash == lay_x.survivor_hash
    assert lay_c.write_layout_hash == lay_x.write_layout_hash
    assert lay_c.read_layout_hash != lay_x.read_layout_hash
    assert lay_c.cache_key("qwen1.5b", 0) != lay_x.cache_key("qwen1.5b", 0)
    assert lay_c.cache_key("qwen1.5b", 0) != lay_c.cache_key("qwen1.5b", 14)


def test_trace_and_finite_guard():
    tr = Trace(
        cohort_id="c0",
        branch="meis-v4",
        sha="deadbeef",
        model_tag="qwen1.5b",
        dtype="bf16",
        seed=401,
        budget=16,
        timings_ms={"route_ms": 5.0, "refill_ms": 20.0},
    )
    d = tr.to_dict()
    assert d["budget"] == 16
    with pytest.raises(ValueError):
        assert_finite_json({"x": [1.0, math.nan]})
