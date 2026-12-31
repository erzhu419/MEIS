"""Standalone CPU checks for the Wave 3 serving runtime and T7 command line."""
from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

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
        for sample in result["samples"]:
            assert sample["process_peak_cpu_mb"] == sample["peak_cpu_mb"] > 0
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


def _cpu_args(stage, *flags):
    return run_t7.parse_args(["--stage", stage, "--model-path", "tiny", "--device", "cpu",
                              "--eval-pairs", "1", "--warmup", "0", "--repetitions", "1", *flags])


def test_cli_router_defaults_and_arm_selection():
    args = _cpu_args("3.4_serving")
    assert (args.serving_router, args.serving_arms, args.router_arms) == ("semantic", None, None)
    assert run_t7._serving_arms(args, "r6_evicted") == run_t7.SERVING
    args = _cpu_args("3.4_serving", "--serving-router", "idf_lexical", "--stateful-evicted-control",
                     "--serving-arms", "native_state", "warm_hybrid", "raw_archive", "warm_hybrid")
    assert args.serving_router == "idf_lexical"
    assert args.serving_arms == ["raw_archive", "warm_hybrid", "native_state"]
    assert run_t7._serving_arms(args, "r6_evicted") == ("raw_archive", "warm_hybrid", "native_state")
    assert run_t7._serving_arms(args, "r6_retained") == ("raw_archive", "warm_hybrid")
    args = _cpu_args("3.4_serving", "--serving-arms", "native_state")
    with pytest.raises(ValueError):
        run_t7._serving_arms(args, "r6_evicted")
    args = _cpu_args("3.2_router", "--router-arms", "R1_idf_lexical", "R2_fixed_8")
    assert tuple(args.router_arms) == ("R1_idf_lexical", "R2_fixed_8")


@pytest.mark.parametrize("stage,flag", [
    ("3.4_serving", "--serving-router"), ("3.4_serving", "--serving-arms"), ("3.2_router", "--router-arms"),
])
def test_cli_rejects_unknown_router_or_arm(stage, flag):
    with pytest.raises(SystemExit) as exc:
        _cpu_args(stage, flag, "unknown")
    assert exc.value.code == 2


def test_streaming_eviction_does_not_credit_three_non_answer_tokens(monkeypatch):
    # Audit P1-02. Keep the production stream, budget and evaluator for this seed.
    args = _cpu_args("3.4_serving", "--eval-lens", "4099", "--seed", "401")
    job = run_t7.Job(args)
    case = next(job.cohorts())[0]
    assert (case.item.gold_page, case.item.gold_answer) == (25, "2527")
    assert job.engine.tokenizer.decode(case.ids[1606:1610]) == "2527"
    retained = []

    def observe(*args, **kwargs):
        reader = sink_heavy_hitter_eviction(*args, **kwargs)
        retained.extend(i for i in reader.layout.physical_token_indices if i // 64 == 25)
        return reader

    monkeypatch.setattr(run_t7.rt, "sink_heavy_hitter_eviction", observe)
    arm = "sink_heavy_hitter_eviction"
    output = run_t7._serving_factory(job, case, None, arm)()(None)
    row = job.record(case, arm, result=output, info=output["info"])
    assert retained == [1600, 1601, 1602]
    assert row["touched_page_recall"] == 1.
    assert row["full_page_recall"] == row["answer_token_recall"] == row["gold_page_recall_late"] == 0.
    assert case.retention(job.engine.tokenizer, [1606, 1608])["answer_token_recall"] == .5
    assert case.retention(job.engine.tokenizer, range(1600, 1664))["full_page_recall"] == 1.


def test_retention_short_final_page_and_unknown_answer():
    recall = run_t7.rt.retention_recall([0, 4, 5], {0, 1}, prefix_len=6, page_size=4)
    assert recall == dict(touched_page_recall=1., full_page_recall=.5, answer_token_recall=None)


@pytest.fixture
def short_decoder(monkeypatch):
    """Keep real Qwen2 projections, tokenization and decoding with four blocks for speed."""
    from hegelkv.sota_bench import run_sota_eval

    load = run_sota_eval._load_model

    def load_short(*args):
        tokenizer, model = load(*args)
        model.model.layers = model.model.layers[:4]
        model.config.num_hidden_layers = 4
        return tokenizer, model

    monkeypatch.setattr(run_sota_eval, "_load_model", load_short)


@pytest.fixture
def scout_training_seeds(monkeypatch):
    """Exercise real adapter training on a small synthetic corpus when requested."""
    from hegelkv.v4.w3 import scout

    build = scout.build_synthetic_scout_data
    seeds = []

    def small_corpus(n_scenes, *, seed):
        seeds.append(seed)
        return build(8, seed=seed, num_pages=4, page_size=16)

    monkeypatch.setattr(scout, "build_synthetic_scout_data", small_corpus)
    return seeds


@pytest.mark.parametrize("router,selector,needs_adapter", [
    ("semantic", "semantic_scout", True), ("lexical", "unigram", False),
    ("idf_lexical", "idf_unigram", False), ("hybrid_idf", "hybrid_idf", True),
])
def test_raw_archive_router_selection(router, selector, needs_adapter, short_decoder, scout_training_seeds):
    args = _cpu_args("3.4_serving", "--eval-lens", "1024", "--dtype", "fp32", "--top-k", "2",
                     "--serving-router", router, "--serving-arms", "raw_archive")
    rows = run_t7.stage_serving(args).rows
    assert scout_training_seeds == ([args.seed] if needs_adapter else [])
    assert [row["branch"] for row in rows] == ["raw_archive"] * 2
    for row in rows:
        assert row["status"] == "ok"
        assert row["route_diag"]["selector_name"] == selector
        assert len(row["forced_pages"]) == 2
        scout_bytes = row["byte_counts"]["scout_bytes"]
        assert scout_bytes > 0 if needs_adapter else scout_bytes == 0


def test_default_router_arms_and_parity(short_decoder, scout_training_seeds):
    args = _cpu_args("3.2_router", "--eval-lens", "1024", "--dtype", "fp32", "--top-k", "2",
                     "--budget-dev-pairs", "1")
    rows = run_t7.stage_router(args).rows
    expected = ["legacy_quest_hiertree", "R0_quest_hiertree", "legacy_snapkv", "R0_snapkv",
                "R1_lexical", "R1_semantic", "R2_fixed_8", "R2_fixed_16", "R2_fixed_32",
                "R2_adaptive", "R2_shuffled"]
    assert [row["branch"] for row in rows] == expected * 2
    assert all(row["route_parity"] is True for row in rows if row["branch"].startswith("R0_"))


def test_r1_router_subset_skips_legacy_and_budget(short_decoder, scout_training_seeds, monkeypatch):
    from hegelkv.v4.w3 import scout, vote

    def unexpected(*args, **kwargs):
        pytest.fail("unrequested router ran")

    monkeypatch.setattr(SparseQwenEngine, "prefill_prefix", unexpected)
    monkeypatch.setattr(vote, "route_question_gpu", unexpected)
    monkeypatch.setattr(scout.ScoutScan, "route", unexpected)
    for name in ("_legacy", "_calibrate", "_coverage", "_shuffled_budgets"):
        monkeypatch.setattr(run_t7, name, unexpected)
    arms = ["R1_lexical", "R1_idf_lexical", "R1_hybrid_idf"]
    args = _cpu_args("3.2_router", "--eval-lens", "1024", "--dtype", "fp32", "--top-k", "2",
                     "--router-arms", *reversed(arms))
    rows = run_t7.stage_router(args).rows
    assert scout_training_seeds == [args.seed]
    assert [row["branch"] for row in rows] == arms * 2
    assert [row["route_diag"]["selector_name"] for row in rows] == ["unigram", "idf_unigram", "hybrid_idf"] * 2
    assert all(row["status"] == "ok" and row["ingest_ms"] >= 0 for row in rows)


@pytest.mark.parametrize("stage,suite", [("3.1_crossed", "r6_retained"), ("3.2_replay", "r6_evicted")])
def test_tail_swap_reuses_physical_bundles_and_route(stage, suite, short_decoder, monkeypatch):
    from hegelkv.v4.w3 import replay

    args = _cpu_args(stage, "--suite", suite, "--eval-lens", "1027", "--include-tail-swap", "--dtype", "fp32")
    build, swap = replay.reconstruct_prefix_kv, replay.swap_remote_tail_kv
    online = run_t7.rt._PackedOnline
    builds = Counter()
    swaps, buffers = [], []

    def track_build(model, layout, **kwargs):
        if not kwargs["layer_boundary"]:
            builds[layout.layout_name] += 1
        return build(model, layout, **kwargs)

    def track_swap(a, c, remote, tail):
        assert (a["layout"].layout_name, c["layout"].layout_name) == ("A", "C")
        indices = a["layout"].physical_token_indices
        assert [i for i, keep in zip(indices, tail) if keep] == list(range(512, 1027))
        assert [i for i, keep in zip(indices, remote) if keep] == list(indices[64:128])
        swaps.append(a["layout"].survivor_hash)
        return swap(a, c, remote, tail)

    def track_online(reader, reserve):
        run = online(reader, reserve)
        buffers.append(run.kv[0][0])
        return run

    monkeypatch.setattr(replay, "reconstruct_prefix_kv", track_build)
    monkeypatch.setattr(replay, "swap_remote_tail_kv", track_swap)
    monkeypatch.setattr(run_t7.rt, "_PackedOnline", track_online)
    job = (run_t7.stage_crossed if stage == "3.1_crossed" else run_t7.stage_replay)(args)
    cohorts = {row["cohort_id"] for row in job.rows}
    assert builds["A"] == builds["C"] == len(swaps) == len(cohorts) == 4
    assert len({t.data_ptr() for t in buffers}) == len(job.rows)
    base = run_t7.CROSSED if stage == "3.1_crossed" else ("A", "C", "suffix_2", "suffix_3")
    for cohort in cohorts:
        rows = {r["branch"]: r for r in job.rows if r["cohort_id"] == cohort}
        assert set(base) <= rows.keys()
        for remote in ("orig", "rebuilt"):
            for tail in ("orig", "rebuilt"):
                row = rows[f"swap_{remote}_{tail}"]
                assert (row["remote_source"], row["tail_source"]) == (remote, tail)
                assert row["hashes"] == rows["A"]["hashes"] == rows["C"]["hashes"]
                assert row["route_hash"] == row["route_diag"]["route_hash"]
        assert rows["swap_orig_orig"]["token_ids"] == rows["A"]["token_ids"]
        assert rows["swap_rebuilt_rebuilt"]["token_ids"] == rows["C"]["token_ids"]


def test_stateful_evicted_control_swaps_only_authorized_state(short_decoder, monkeypatch):
    from hegelkv.v4.w3 import scout

    # The paired binding control is independent of semantic scout training.
    monkeypatch.setattr(run_t7, "_scout", lambda job, _, *, train_adapter=True:
                        scout.SemanticPageScout(job.engine.model.model.embed_tokens))
    args = _cpu_args("3.4_serving", "--eval-lens", "1024", "--stateful-evicted-control", "--dtype", "fp32")
    job = run_t7.stage_serving(args)
    assert len(job.rows) == 2 * (len(run_t7.SERVING) + 3)
    assert all(r["status"] == "ok" and r["process_peak_cpu_mb"] == r["peak_cpu_mb"] > 0 for r in job.rows)
    rows = {(r["world"], r["branch"]): r for r in job.rows if r["branch"] in run_t7.STATE_CONTROLS}
    assert len(rows) == 6
    items = run_t7.datasets.load_r6_items(job.engine.tokenizer, 1024, n_pairs=1, seed=args.seed, evicted=True)
    page = items[0].directive_page
    visible = [v for i, v in enumerate(items[0].prefix_ids) if i // 64 != page]
    assert {r["visible_token_hash"] for r in rows.values()} == {run_t7.hash_int_seq(visible)}
    assert len({r["question_hash"] for r in rows.values()}) == 1
    assert all(r["excluded_pages"] == [page] and page not in r["forced_pages"] for r in rows.values())
    for world in (0, 1):
        native, swapped, missing = (rows[world, arm] for arm in run_t7.STATE_CONTROLS)
        other = rows[1 - world, "native_state"]
        assert native["forced_pages"] == [items[world].gold_page]
        assert swapped["forced_pages"] == other["forced_pages"] != native["forced_pages"]
        assert swapped["authorized_state_hash"] == other["authorized_state_hash"]
        assert swapped["authorized_state_hash"] != native["authorized_state_hash"]
        assert missing["authorized_state_hash"] is None
        assert missing["route_hash"] == rows[1 - world, "stateless_control"]["route_hash"]
        state_bytes = swapped["byte_counts"]["authorized_state_bytes"]
        assert state_bytes == other["byte_counts"]["authorized_state_bytes"] > 0
        assert missing["byte_counts"]["authorized_state_bytes"] == 0
    with pytest.raises(ValueError, match="visible directive"):
        run_t7._capture_and_evict(job.engine.tokenizer, run_t7.Case("r6_evicted", 1024, 0, items[0]))


def test_budget_shuffle_respects_realized_length(monkeypatch):
    from hegelkv.v4.w3 import budget

    cases = [SimpleNamespace(length=4096, ids=range(n)) for n in (901, 902)]
    assert run_t7._shuffled_budgets(budget, cases, [8, 16], seed=1) == [8, 16]
    monkeypatch.setattr(budget, "shuffled_budget_control", lambda ks, lengths, seed: ks[::-1])
    with pytest.raises(ValueError, match="within-length"):
        run_t7._shuffled_budgets(budget, cases, [8, 16], seed=1)


def test_qwen_preflight_requires_compatible_rotary_heads_and_cuda_bf16(tiny, monkeypatch):
    model, cpu = tiny.model, torch.device("cpu")
    run_t7._preflight_qwen(model, cpu, "bf16")
    with monkeypatch.context() as patch:
        patch.setattr(model.model.rotary_emb, "forward", lambda x: x)
        with pytest.raises(RuntimeError, match="rotary_emb"):
            run_t7._preflight_qwen(model, cpu, "fp32")
    with monkeypatch.context() as patch:
        patch.delattr(model.model.layers[-1].self_attn, "head_dim")
        with pytest.raises(RuntimeError, match="head_dim"):
            run_t7._preflight_qwen(model, cpu, "fp32")
    with monkeypatch.context() as patch:
        patch.setattr(model.config, "num_key_value_heads", 3)
        with pytest.raises(RuntimeError, match="divisible"):
            run_t7._preflight_qwen(model, cpu, "fp32")
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    with pytest.raises(RuntimeError, match="--dtype fp16"):
        run_t7._preflight_qwen(model, torch.device("cuda:1"), "bf16")
