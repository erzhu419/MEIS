"""Standalone CPU checks for the Wave 3 serving runtime and T7 command line."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from hegelkv.sota_bench.sparse_qwen import SparseQwenEngine
from hegelkv.v4.w3 import assert_finite_json, gap_positions, run_t7
from hegelkv.v4.w3.runtime import (
    RawArchiveStore, UnsupportedPosition, WarmHybridKVStore, amortize_queries,
    b_static_packed, benchmark_serving_request, coalesce_spans, native_full_kv,
    pack_ku_chronological_blind, retrieved_text_contiguous_prefill, sink_heavy_hitter_eviction,
)


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def tiny():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    config = Qwen2Config(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_attention_heads=4,
        num_key_value_heads=2, num_hidden_layers=3, max_position_embeddings=512,
        eos_token_id=0, bos_token_id=1, attn_implementation="sdpa",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(37)
        return SparseQwenEngine(Qwen2ForCausalLM(config), page_size=4, local_window=8)


def test_raw_archive_256k_bounds_and_invalidation():
    n = 262144
    spans = [(0, 128), (2048, n - 64)]
    original = list(spans)
    index = torch.zeros((4096, 4, 64), dtype=torch.bfloat16)
    archive = RawArchiveStore(torch.arange(n), visible_spans=spans, summary_index=index,
                              authorized_state=torch.tensor([7]), prefix_version="v1")
    assert archive.token_ids.dtype == torch.int32
    counts = archive.byte_counts()
    assert counts["token_id_bytes"] == 1_048_576
    assert counts["index_bytes"] == 2_097_152
    assert counts["workspace_bytes"] >= 0
    pages = [900, 40, 300]
    layout = archive.build_layout(pages, name="Gsafe", n_online=96)
    phys = layout.physical_token_indices
    assert tuple(sorted(set(phys))) == phys == layout.packed_token_ids
    assert all(i < 128 or 2048 <= i < n - 64 for i in phys)
    assert set(pages) <= {i // 64 for i in phys}
    assert layout.write_positions == layout.read_positions
    assert layout.query_start_read_pos + 96 <= 32768
    assert max(layout.write_positions) < 32768
    # Exercise a tight cap where counting the missing end page changes the bound.
    tight = archive.build_layout(pages, n_online=96, max_pos=len(phys) + 96 + 16)
    expected, start = gap_positions(phys, n, 3)  # five nonempty gaps
    assert tight.read_positions == tuple(expected)
    assert tight.query_start_read_pos == start
    with pytest.raises(UnsupportedPosition):
        archive.build_layout(pages, name="D", n_online=96, max_pos=len(phys) + 95)
    with pytest.raises(UnsupportedPosition):
        archive.build_layout(pages, name="C", n_online=96)
    assert spans == original and archive.visible_spans == tuple(original)
    archive.invalidate("v2")
    assert archive.authorized_state is None and archive.summary_index is None
    changed = archive.build_layout(pages, n_online=96)
    assert changed.prefix_version == "v2"
    assert changed.cache_key("tiny") != layout.cache_key("tiny")


def test_warm_gather_coalesces_and_isolates_frames():
    assert coalesce_spans([]) == []
    assert coalesce_spans([7, 2, 1, 5, 3, 5, 8]) == [(1, 4), (5, 6), (7, 9)]
    archive = RawArchiveStore(range(48), page_size=4)
    layout = archive.build_layout([2, 3, 6], n_online=4, sink_tokens=4, local_window=4)
    store = WarmHybridKVStore("tiny", device="cpu", capacity_pages=8)
    pages = torch.arange(12 * 2 * 4 * 8).reshape(12, 2, 4, 8)
    store.load_layer(0, pages)
    for ids in ([6, 2], [3, 2, 6]):
        gathered = store.gather(layout, 0, ids)
        assert gathered.is_contiguous() and torch.equal(gathered, pages[ids])
    stats = store.stats()
    assert (stats["cache_hits"], stats["cache_misses"]) == (2, 3)
    assert stats["miss_rate"] == pytest.approx(3 / 5)
    assert stats["h2d_bytes"] == 0
    for i, field in enumerate(("prefix_version", "read_layout_hash", "write_layout_hash")):
        other = replace(layout, **{field: "changed"})
        assert torch.equal(store.gather(other, 0, [2]), pages[[2]])
        assert store.stats()["cache_misses"] == 4 + i
    # Loading new payloads for an existing layer invalidates resident copies.
    store.load_layer(0, pages + 1)
    assert torch.equal(store.gather(layout, 0, [2]), pages[[2]] + 1)


class ByteTokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(text.encode())

    def decode(self, ids, **kwargs):
        return bytes(ids).decode()


def test_chronological_ku_audits_only_after_packing():
    row = dict(
        question_type="knowledge-update", question_id="q1", question="What changed?",
        question_date="2025-01-02", answer="latest", answer_session_ids=["last"],
        haystack_dates=["2025-01-01", "2024-12-31", "2024-12-31"],
        haystack_session_ids=["last", "first", "second"],
        haystack_sessions=[
            [dict(role="user", content=text, has_answer=i == 0)]
            for i, text in enumerate(("latest", "original", "same date"))
        ],
    )
    tokenizer = ByteTokenizer()
    full = pack_ku_chronological_blind([row], tokenizer, max_tokens=4096)
    history = tokenizer.decode(full.items[0].prefix_ids)
    assert history.index("original") < history.index("same date") < history.index("latest")
    limit = history.index("[Session 2025")
    first = pack_ku_chronological_blind([row], tokenizer, max_tokens=limit)
    changed = deepcopy(row)
    changed.update(answer="original", answer_session_ids=["first"])
    for i, session in enumerate(changed["haystack_sessions"]):
        session[0]["has_answer"] = i == 1
    second = pack_ku_chronological_blind([changed], tokenizer, max_tokens=limit)
    assert bytes(first.items[0].prefix_ids) == bytes(second.items[0].prefix_ids)
    assert bytes(first.items[0].prefix_ids) == history[:limit].encode()
    assert first.items[0].question_ids == second.items[0].question_ids
    assert first.lost_evidence_question_ids == ["q1"]
    assert not second.lost_evidence_question_ids
    skipped = pack_ku_chronological_blind([row], tokenizer, max_tokens=1)
    assert not skipped.items and skipped.skipped_question_ids == ["q1"]


@torch.inference_mode()
def test_native_and_retrieved_match_full_kv(tiny):
    ids = list(range(2, 50))
    archive = RawArchiveStore(ids, page_size=4)
    question = [60, 61, 62]
    native = native_full_kv(tiny, archive, n_online=8)
    assert native.layout.packed_token_ids == tuple(ids)
    with pytest.raises(UnsupportedPosition):
        native_full_kv(tiny, RawArchiveStore([3] * 510, page_size=4), n_online=8)
    retrieved = retrieved_text_contiguous_prefill(tiny, archive, [2, 6], n_online=8)
    assert len(retrieved.layout.packed_token_ids) < len(ids)
    for reader in (native, retrieved):
        packed = reader.layout.packed_token_ids
        assert reader.layout.read_positions == tuple(range(len(packed)))
        reference = tiny.generate(tiny.prefill_prefix(packed), question, method="full_kv",
                                  max_new_tokens=5, stop_token_ids=())
        for _ in range(2):  # Reusing a prefix must never extend it with the previous query.
            assert list(reader.decode(question, max_new_tokens=5)["token_ids"]) == reference.token_ids
    shifted = b_static_packed(tiny, archive, [2, 6], n_online=8)
    assert shifted.layout.write_positions == shifted.layout.physical_token_indices
    assert shifted.layout.read_positions == tuple(range(len(shifted.layout.packed_token_ids)))
    assert len(shifted.decode(question, max_new_tokens=5)["token_ids"]) == 5


def test_cpu_streaming_eviction_and_benchmark(tiny):
    archive = RawArchiveStore(range(2, 50), page_size=4)
    counts = {"sink": 0, "retrieved": 0}

    def ingest(name):
        counts[name] += 1
        if name == "sink":
            reader = sink_heavy_hitter_eviction(tiny, archive, budget=16, sink_tokens=4, n_online=36,
                                               chunk_size=7)
            indices = reader.layout.physical_token_indices
            assert indices[:4] == (0, 1, 2, 3)
            assert 4 < len(indices) <= 16
        else:
            reader = retrieved_text_contiguous_prefill(tiny, archive, [2, 6], n_online=36)
        return lambda on_token: reader.decode([51, 52], max_new_tokens=32, on_token=on_token)

    results = benchmark_serving_request(
        {name: lambda name=name: ingest(name) for name in counts},
        device="cpu", warmup=1, repetitions=2, seed=401,
    )
    assert results.keys() == counts.keys()
    assert_finite_json(results)
    for name, result in results.items():
        assert counts[name] >= 3
        assert result["status"] == "ok"
        times = result["timings_ms"]
        assert 0 < times["warm_ttft_ms"] <= times["total_8tok_ms"] <= times["total_32tok_ms"]
        assert times["cold_ttft_ms"] > 0 and times["itl_ms"] > 0
        assert 0 < result["p50"]["total_32tok_ms"] <= result["p95"]["total_32tok_ms"]
    assert amortize_queries(64, 12) == {1: 76, 8: 20, 32: 14}


STAGES = ("3.1_crossed", "3.1_diag256", "3.2_replay", "3.2_router", "3.4_serving")


@pytest.mark.parametrize("stage", STAGES)
def test_cli_parses_without_siblings(stage):
    args = run_t7.parse_args([
        "--stage", stage, "--model-path", "tiny", "--model-tag", "tiny", "--suite", "r6_evicted",
        "--eval-lens", "16384", "32768", "--eval-pairs", "1", "--data-dir", ".",
        "--top-k", "8", "--page-cap", "16", "--dtype", "fp32", "--device", "cpu",
        "--seed", "123", "--output-json", "unused.json", "--dry-run",
    ])
    assert args.stage == stage and args.dry_run
    assert list(args.eval_lens) == [16384, 32768]
    assert (args.eval_pairs, args.top_k, args.page_cap, args.seed) == (1, 8, 16, 123)


def test_cli_help_missing_sibling_and_strict_json():
    proc = subprocess.run([sys.executable, str(Path(run_t7.__file__)), "--help"],
                          text=True, capture_output=True, check=True)
    assert all(stage in proc.stdout for stage in STAGES)
    with pytest.raises(ImportError, match="absent_wave3_sibling"):
        run_t7.require_siblings("absent_wave3_sibling")
    data = {"rows": [{"timings_ms": {"total": 1.5}}]}
    assert json.loads(run_t7.dumps_finite(data)) == data
    for value in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError):
            run_t7.dumps_finite({"rows": [{"timings_ms": {"total": value}}]})


@pytest.mark.parametrize("name", ["Gsafe", "C", "D", "X"])
def test_warm_exact_replay_matches_raw_and_rejects_stale(tiny, name):
    archive = RawArchiveStore(range(96), visible_spans=[(0, 27), (32, 96)], page_size=4)
    store = WarmHybridKVStore("tiny", layer_boundary=0)
    store.ingest(tiny, archive, segment_size=16)
    pages = [1, 5, 6, 9]
    raw = archive.refill(tiny, pages, n_online=6, name=name)
    warm = store.refill(tiny, pages, n_online=6, name=name)
    assert warm.layout == raw.layout
    assert 27 not in warm.layout.physical_token_indices
    for actual, expected in zip(warm.kv, raw.kv, strict=True):
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    assert warm.decode([1, 2], max_new_tokens=4) == raw.decode([1, 2], max_new_tokens=4)
    misses = store.cache_misses
    store.refill(tiny, pages, n_online=6, name=name)
    assert store.cache_hits == misses == store.cache_misses > 0
    archive.invalidate("after deletion")
    with pytest.raises(ValueError, match="stale"):
        store.refill(tiny, pages, n_online=6, name=name)
    for reader in (raw, warm):
        with pytest.raises(ValueError, match="stale"):
            reader.decode([1], max_new_tokens=1)


def test_full_warm_boundary_and_static_donor_isolation(tiny):
    archive = RawArchiveStore(range(48), page_size=4)
    donor = native_full_kv(tiny, archive, n_online=8)
    warm = WarmHybridKVStore("tiny", layer_boundary=len(tiny.model.model.layers))
    warm.ingest(tiny, archive)
    pages = [2, 4]
    reader = warm.refill(tiny, pages, name="D", n_online=8)
    shifted = b_static_packed(tiny, archive, pages, n_online=8, donor=donor)
    torch.testing.assert_close(reader.kv, shifted.kv)
    other = RawArchiveStore(range(48), page_size=4, visible_spans=[(0, 12), (16, 48)])
    with pytest.raises(ValueError, match="stale"):
        b_static_packed(tiny, other, pages, n_online=8, donor=donor)


def test_256k_real_refill_stays_within_tiny_reader_limit(tiny):
    archive = RawArchiveStore(torch.arange(262144) % 120, page_size=4)
    pages = [10, 4000, 44000, 64000]
    reader = archive.refill(tiny, pages, n_online=8)
    assert len(reader.layout.packed_token_ids) == 4 + 8 + 4 * len(pages)
    assert reader.layout.query_start_read_pos + 8 <= 512
    assert archive.workspace_bytes == (4 + 8) * len(reader.layout.packed_token_ids)
    assert len(reader.decode([25, 37], max_new_tokens=6)["token_ids"]) == 6


def test_failed_serving_arm_preserved(tiny):
    from hegelkv.v4.w3.runtime import failure_status

    archive = RawArchiveStore([3] * 550, page_size=4)

    def bounded():
        reader = archive.refill(tiny, [70], n_online=33)
        return lambda mark: reader.decode([7], max_new_tokens=32, on_token=mark)

    results = benchmark_serving_request(
        {"native": lambda: native_full_kv(tiny, archive, n_online=33), "bounded": bounded},
        warmup=0, repetitions=2,
    )
    failed = results["native"]
    assert failed["status"] == "unsupported_pos_limit" and failed["timings_ms"] == {}
    assert [f["trial"] for f in failed["failures"]] == [0, 1]
    assert results["bounded"]["status"] == "ok"
    assert len(results["bounded"]["samples"]) == 2
    assert failure_status(torch.OutOfMemoryError()) == "OOM"
    assert_finite_json(results)


def test_dry_run_lists_lengths_without_producing_benchmarks(capsys):
    run_t7.main(["--stage", "3.4_serving", "--dry-run"])
    report = json.loads(capsys.readouterr().out)
    assert report["rows"] == [] and report["status"] == "dry_run"
    assert report["config"]["eval_lens"] == [16384, 32768, 65536, 131072, 262144]
