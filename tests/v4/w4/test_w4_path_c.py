"""Offline CPU checks for Path C geometry, local routing and serving isolation."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from hegelkv.v4.track2_recompress import rotate_keys_delta
from hegelkv.v4.w3 import scout
from hegelkv.v4.w4 import run_path_c as runner
from hegelkv.v4.w4.contracts import (
    W4ByteAccounting, assert_finite_json, paired_route_hash_rope_independent, survivor_hash,
)
from hegelkv.v4.w4.layout import (
    GEOMETRY_ARMS, build_geometry_layout, compute_stratification, rephase_keys,
    run_geometry_arm_pair_check,
)
from hegelkv.v4.w4.perf import (
    LocalBlockRepresentativeRouter, amortized_latency_ms, pooled_percentiles, sample_host_ram_bytes,
)


# Three omitted runs, all longer than 64 tokens.
INDICES = [page * 64 + i for page in (0, 3, 8, 12) for i in range(64)]
CUT = 13 * 64


def _layout(arm, **kwargs):
    return build_geometry_layout(INDICES, CUT, arm, tail_start=12 * 64, **kwargs)


def test_factorial_frames_and_equal_slack_placebos():
    dense = list(range(256))
    bounded = [i + 64 * (i // 64) for i in dense]
    frames = {
        "D": (dense, dense),
        "X64": (bounded, dense),
        "Y64": (dense, bounded),
        "Gsafe": (bounded, bounded),
        "C": (INDICES, INDICES),
        "Y": (dense, INDICES),
    }
    for arm, cut in (("Gsafe_gap_after_sink", 64), ("Gsafe_gap_before_tail", 192)):
        concentrated = [i if i < cut else i + 192 for i in dense]
        frames[arm] = (concentrated, concentrated)
    assert tuple(frames) == GEOMETRY_ARMS
    hashes = set()
    for arm, (write, read) in frames.items():
        layout = _layout(arm, ranked_page_ids=[8, 3], physical_read_ids=[3, 8])
        assert layout["write_positions"] == write
        assert layout["read_positions"] == read
        assert layout["q_write"] == write[-1] + 1
        assert layout["q_read"] == read[-1] + 1
        assert layout["survivor_hash"] == survivor_hash(INDICES)
        assert layout["route_hash_rope_indep"] == paired_route_hash_rope_independent(
            [8, 3], [3, 8], INDICES)
        meta = layout["meta"]
        assert (meta["n_runs"], meta["n_gaps"]) == (4, 3)
        assert meta["total_slack_write"] == write[-1] + 1 - len(dense)
        assert meta["total_slack_read"] == read[-1] + 1 - len(dense)
        assert meta["distinct_from_true_seam"] == arm.startswith("Gsafe_gap_")
        hashes.add((layout["write_layout_hash"], layout["read_layout_hash"]))
    assert len(hashes) == len(GEOMETRY_ARMS)


def test_bounded_online_reservation_zero_gap_and_unchanged_seams():
    dense = _layout("D")
    compact = _layout("Gsafe", hard_cap=0)
    for key in ("write_positions", "read_positions", "q_write", "q_read",
                "write_layout_hash", "read_layout_hash"):
        assert compact[key] == dense[key]
    for arm in ("Gsafe", "Gsafe_gap_after_sink", "Gsafe_gap_before_tail"):
        layout = _layout(arm, max_pos=256 + 3 * 5 + 32, n_online=32)
        assert layout["q_read"] == layout["q_write"] == 256 + 15
        single = build_geometry_layout([0, 1, 200, 201], 202, arm, sink_end=2, tail_start=200)
        assert not single["meta"]["distinct_from_true_seam"]
    for arm in ("C", "Y"):
        with pytest.raises(ValueError):
            _layout(arm, max_pos=CUT, n_online=1)
    with pytest.raises(ValueError):
        _layout("Gsafe", max_pos=256, n_online=1)


@pytest.mark.parametrize("arm", ["X64", "Y64", "Y"])
def test_mixed_rope_rephasing_matches_direct_rotation(arm):
    layout = _layout(arm)
    freq = torch.tensor([1.0, 0.01])
    decoder = SimpleNamespace(rotary_emb=SimpleNamespace(inv_freq=freq))
    engine = SimpleNamespace(model=SimpleNamespace(model=decoder))
    keys = torch.randn(1, 2, len(INDICES), 4, generator=torch.Generator().manual_seed(511))
    write, read = layout["write_positions"], layout["read_positions"]
    written = rotate_keys_delta(keys, torch.tensor(write), freq)
    expected = rotate_keys_delta(keys, torch.tensor(read), freq)
    torch.testing.assert_close(rephase_keys(engine, written, write, read), expected)


def test_geometry_requires_matching_frozen_inputs_including_rank():
    inputs = dict(prefix_hash="prefix", question_hash="question")
    ref = dict(_layout("D", ranked_page_ids=[8, 3], physical_read_ids=[3, 8]), **inputs)
    cand = dict(_layout("Y64", ranked_page_ids=[8, 3], physical_read_ids=[3, 8]), **inputs)
    run_geometry_arm_pair_check(ref, cand)
    with pytest.raises(ValueError):
        swapped = _layout("Y64", ranked_page_ids=[3, 8], physical_read_ids=[3, 8])
        run_geometry_arm_pair_check(ref, dict(swapped, **inputs))
    for key in (*inputs, "survivor_hash", "route_hash_rope_indep"):
        with pytest.raises(ValueError):
            run_geometry_arm_pair_check(ref, {**cand, key: "mismatch"})
        missing = {k: v for k, v in ref.items() if k != key}
        with pytest.raises(ValueError):
            run_geometry_arm_pair_check(missing, missing)


def test_page_stratification_uses_physical_runs_and_joint_coverage():
    stats = compute_stratification([8, 3, 4, 5, 3], 3, 8, 4, CUT)
    assert stats["joint_coverage"]
    assert stats["n_runs"] == stats["fragments_per_session"] == 2
    assert stats["distractor_pages"] == 2
    assert stats["final_support_distance"] == CUT - 9 * 64
    assert not compute_stratification([3, 4], 3, 8, 4, CUT)["joint_coverage"]


class _CountTokens(nn.Module):
    def __init__(self):
        super().__init__()
        self.lengths = []

    def forward(self, hidden):
        self.lengths.append(hidden.shape[-2])
        return hidden


def _tiny_router():
    model = nn.Module()
    model.embed_tokens = nn.Embedding.from_pretrained(
        torch.tensor([[1., 0.], [0., 1.], [1., 1.], [10., 100.]]))
    model.layers = nn.ModuleList(_CountTokens() for _ in range(3))
    return LocalBlockRepresentativeRouter(model), model.layers


def test_local_block_segment_and_layer_boundaries():
    router, layers = _tiny_router()
    index = router.build_index([1] * (4096 + 256))
    assert layers[0].lengths == layers[1].lengths == [4096, 256]
    assert not layers[2].lengths
    assert index.page_vectors.shape == (68, 2)
    assert index.index_bytes == 68 * (2 * 4 + 1)  # float32 vectors and boolean page mask
    assert index.ingest_ms >= 0 and index.encoder_digest


def test_local_block_cosine_ranking_and_exclusions():
    router, layers = _tiny_router()
    # Page 0 is ineligible, page 1 hidden. Page 4 would win with a raw dot product.
    prefix = ([0] * 128 + [2] * 64 + [0] * 48 + [1] * 16 +
              [3] * 64 + [1] * 64 + [0] * 64)
    index = router.build_index(prefix, excluded_spans=[(64, 128)])
    assert layers[0].lengths == [64, 320]  # Hidden IDs never enter a contextual encoder.
    route = router.route([1, 1, 0], index, [1, 2, 3, 4, 5, 6], top_k=3)
    assert route.selector_name == "local_block_layer2_adapt"
    assert route.ranked_page_ids[:3] == (6, 3, 2)
    assert route.chronological_pages() == (2, 3, 6)
    assert route.index_bytes == index.index_bytes > 0 and route.route_ms >= 0
    assert layers[0].lengths[-1] == layers[1].lengths[-1] == 3
    assert not layers[2].lengths
    prefix[64:128] = [3] * 64
    changed = router.build_index(prefix, excluded_spans=[(64, 128)])
    torch.testing.assert_close(index.page_vectors, changed.page_vectors)


def test_pooled_request_percentiles_and_small_sample_suppression():
    pooled = pooled_percentiles(list(reversed(range(20))))
    assert (pooled["n"], pooled["min"], pooled["max"]) == (20, 0, 19)
    assert pooled["p50"] == pooled["mean"] == 9.5
    assert pooled["p95"] == pytest.approx(18.05)
    small = pooled_percentiles(range(8))
    assert small["n"] == 8 and small["p50"] == 3.5
    assert small["p95"] is None and small["p95_suppressed"] is True
    assert pooled_percentiles(range(16))["p95"] is not None
    with pytest.raises(ValueError):
        pooled_percentiles([1.0, float("nan")])


def test_amortization_uses_observed_queries_once():
    assert amortized_latency_ms(32, list(range(1, 33))) == {"1": 33, "8": 8.5, "32": 17.5}
    with pytest.raises(ValueError):
        amortized_latency_ms(32, [1.0])
    assert sample_host_ram_bytes() > 0


def test_frozen_idf_order_matches_w3_with_tied_pages():
    ids = [i % 11 for i in range(64 * 28 + 7)]
    ids[64] = 12
    engine = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(vocab_size=16)))
    original = scout.SemanticPageScout(nn.Embedding(16, 8)).build_index(ids)
    frozen = runner._idf_index(ids, engine)
    assert frozen.index_bytes == 0 and frozen.posting_bytes == original.posting_bytes
    eligible = list(range(1, 20))
    for question in ([0, 8, 12, 12], [15]):
        expected = scout.route_idf_lexical(question, original, eligible)
        assert scout.route_idf_lexical(question, frozen, eligible) == expected


def test_global_warmup_nested_panel_and_separate_quality(monkeypatch):
    cases = [SimpleNamespace(cohort_id=str(i), suite="r6_retained") for i in range(256)]
    locked = runner._locked_prompts(cases, 32)
    capped = runner._locked_prompts(cases, 8)
    assert len({int(c.cohort_id) // 2 for c in locked}) == 32
    assert all(c in locked for c in capped)
    assert sum(int(c.cohort_id) % 2 for c in capped) == 4
    calls = []
    byte_counts = vars(W4ByteAccounting())

    def request(run, arm, case, *, natural=False):
        calls.append((case.cohort_id, natural))
        return dict(status="ok", cohort_id=case.cohort_id, bytes=byte_counts,
                    timings={"cold_ttft_ms": len(calls)})

    def shared(run, arm, case):
        assert case is cases[0]
        return {"status": "ok"}

    monkeypatch.setattr(runner, "_request", request)
    monkeypatch.setattr(runner, "_shared_archive", shared)
    run = SimpleNamespace(args=SimpleNamespace(warmup=5, repetitions=3), report={"rows": []})
    summary = runner._serve_arm(run, "idf_D", cases, locked)
    assert summary["warmups_completed"] == 5
    assert summary["pooled"]["cold_ttft_ms"] == pooled_percentiles(range(6, 102))
    assert calls[5:101] == [(c.cohort_id, False) for c in locked] * 3
    assert calls[101:] == [(c.cohort_id, True) for c in cases]
    assert sum(len(r["samples"]) for r in run.report["rows"]) == 96


def test_shared_archive_ingested_once_and_invalidated(monkeypatch):
    from hegelkv.sota_bench.run_sota_eval import _TinyTokenizer

    tokenizer = _TinyTokenizer()
    prefix = "".join(f"Vault Alias{i} -> 1234\n" for i in range(32))
    case = SimpleNamespace(suite="r6_retained", cohort_id="0", prefix_hash="frozen",
                           ids=tokenizer.encode(prefix))
    events = []

    class Session:
        ingest_ms, donor_build_ms, donor_bytes, pinned_bytes = 64, 32, 100, 100

        def __init__(self, run, arm, source, text, reserve):
            assert case is source and text == prefix
            events.append("ingest")

        def query(self, question):
            assert "1234" not in question
            events.append(question)
            return dict(prefix_hash="frozen", question_hash=question, route_hash_rope_indep="r",
                        timings=dict(warm_total_32tok_ms=10, warm_ttft_ms=5, h2d_ms=1),
                        bytes=vars(W4ByteAccounting(h2d_bytes=5)))

        def invalidate(self):
            events.append("invalidate")

    monkeypatch.setattr(runner, "_Session", Session)
    shared = runner._shared_archive(SimpleNamespace(tok=tokenizer), "full_context_donor", case)
    assert events[0] == "ingest" and events[-1] == "invalidate"
    assert len(events) == 34 and len(set(events[1:-1])) == 32
    assert shared["amortized_ms"] == {"1": 74, "8": 18, "32": 12}
    assert shared["h2d_bytes"] == {"1": 5, "8": 40, "32": 160}
    assert shared["amortized_donor_build_ms"]["8"] == 4


def _cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "hegelkv.v4.w4.run_path_c", "--dry-run",
         "--model-path", "tiny", "--device", "cpu", *args],
        cwd=ROOT, capture_output=True, text=True, timeout=60,
    )


@pytest.mark.parametrize("mode,arm,length", [
    ("geometry", None, None),
    ("serving", "idf_Gsafe", 16384),
    ("serving", "sink_heavy_hitter_eviction", 262144),
    ("suffix_donor", None, 16384),
])
def test_cpu_dry_run_protocol(tmp_path, mode, arm, length):
    output = tmp_path / "plan.json"
    args = ["--arm", arm] if arm else []
    if length:
        args.extend(["--eval-len", str(length)])
    proc = _cli("--mode", mode, "--output-json", str(output), *args)
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(output.read_text())
    assert_finite_json(plan)
    assert plan["mode"] == mode and plan["seed"] == 511
    assert plan["eval_lens"] == ([length] if length else [16384, 65536])
    assert plan["gpu_model"] == "cpu" and plan["gpu_uuid"] == "none"
    assert plan["software_ref"] and vars(W4ByteAccounting()).keys() <= plan["bytes"].keys()
    if mode == "geometry":
        assert plan["eval_pairs"] == 128 and tuple(plan["arms"]) == GEOMETRY_ARMS
    elif mode == "suffix_donor":
        assert set(plan["arms"]) == {"fresh", "full_context_donor", "4k_segment_donor"}
    else:
        capped = arm == "sink_heavy_hitter_eviction"
        assert plan["arms"] == [arm] and plan["arm"] == arm and plan["warmup"] == 5
        assert (plan["timing_prompts"], plan["repetitions"]) == ((8, 1) if capped else (32, 3))
        assert plan["p95_suppressed"] is capped


@pytest.mark.parametrize("args", [(), ("--arm", "idf_D", "--arm", "idf_Gsafe")])
def test_serving_requires_exactly_one_arm(args):
    proc = _cli("--mode", "serving", *args)
    assert proc.returncode != 0 and "--arm" in proc.stderr
