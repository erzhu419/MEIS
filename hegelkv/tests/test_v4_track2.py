"""Numerical checks for frozen-prefix RoPE packing, sparse decode and KV offload."""
import json
from pathlib import Path
import sys

import pytest
import torch

if not __package__:
    # The pytest console script adds the non-package tests directory to sys.path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hegelkv.sota_bench.sparse_qwen import (
    SparseQwenEngine, _beam_search, build_quest_hiertree, prefix_digest, quest_envelope_scores,
)
from hegelkv.v4.track2_recompress import (
    POLICIES, RecompressedSparseQwenEngine, recompression_positions, rotate_half, rotate_keys_delta,
)
from hegelkv.v4.track2_triton_offload import (
    pytorch_paged_gqa_decode, triton_hiertree_beam_route, triton_paged_gqa_decode,
    triton_quest_envelope_candidates,
)


_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.fixture(scope="module", autouse=True)
def _single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _tiny(layers: int) -> SparseQwenEngine:
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(17)
    cfg = Qwen2Config(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_attention_heads=4,
        num_key_value_heads=2, num_hidden_layers=layers, max_position_embeddings=512,
        eos_token_id=0, bos_token_id=1, attn_implementation="sdpa",
    )
    return SparseQwenEngine(Qwen2ForCausalLM(cfg), page_size=4, local_window=8)


@pytest.fixture(scope="module")
def tiny() -> SparseQwenEngine:
    return _tiny(3)


@pytest.mark.parametrize("dtype,tolerance", [(torch.float32, 1e-5), (torch.bfloat16, 1e-2)])
def test_rope_delta_rotation_exact(dtype, tolerance):
    torch.manual_seed(31)
    keys = torch.rand(3, 4, 5, 64) - .5
    x, y = keys.chunk(2, -1)
    assert torch.equal(rotate_half(keys), torch.cat((-y, x), -1))
    # Dyadic frequencies keep the angles exact in FP32 even for 16K shifts.
    inv_freq = 2. ** -torch.arange(32).float()
    old = torch.randint(1000, 16000, (3, 4, 1)) + torch.arange(5)

    def rope(pos):
        angle = pos[..., None] * inv_freq
        c, s = angle.cos(), angle.sin()
        return torch.cat((x * c - y * s, y * c + x * s), -1)

    cached = rope(old).to(dtype)
    page_deltas = torch.tensor([[-800, 100, -450, 0], [13, -71, 255, 4], [-6, 1024, 9, -3]])
    for delta in (page_deltas, torch.arange(-2, 3), torch.randint(-1000, 1000, old.shape)):
        new = old + (delta[..., None] if delta.ndim == 2 else delta)
        shifted = rotate_keys_delta(cached, delta, inv_freq)
        assert shifted.dtype == dtype
        assert (shifted.float() - rope(new)).abs().max() < tolerance


@pytest.mark.parametrize("method", ["forced_pages", "snapkv", "quest_hiertree"])
def test_prefix_state_digest_immutable(tiny, method):
    engine = RecompressedSparseQwenEngine(tiny)
    state = tiny.prefill_prefix(list(range(71)), excluded_pages={4, 10})
    before = prefix_digest(state)
    options = dict(method=method, top_k=2, dense_early_layers=0)
    if method == "forced_pages":
        options["forced_pages"] = [4, 7, 7, 0, 1, 10, -1, 15]
    question = list(range(35))  # Cross the frozen engine's online chunk boundary.
    generate = dict(max_new_tokens=3, stop_token_ids=[], **options)
    baseline = tiny.generate(state, question, **generate)
    for policy in POLICIES:
        result = engine.generate_recompressed(state, question, policy=policy, **generate)
        assert prefix_digest(state) == before
        assert len(result["token_ids"]) == 3
        assert 0 <= result["recomp_ms"] <= result["decode_ms_per_tok"] * 3
        for selected in result["selected_pages_union"].values():
            assert selected and not state.excluded_pages.intersection(selected)
            if method == "forced_pages":
                assert selected == [1, 7]
        if policy == "baseline_physical_pos":
            logits = engine.forward_logits_recompressed(state, question, policy=policy, **options)
            assert torch.equal(logits["logits"], tiny.forward_logits(state, question, **options))
            for key in ("token_ids", "selected_pages_last", "selected_pages_union", "j_rt"):
                assert result[key] == getattr(baseline, key)
        if method == "forced_pages":
            start = 23 if policy in ("recomp_contiguous_all", "recomp_head_adaptive") else 71
            assert result["max_rel_pos"] == result["max_abs_pos"] == start + len(question) + 1


@pytest.mark.parametrize("policy", POLICIES)
def test_recompress_contiguous_vs_tail_positions(policy):
    fixed = torch.tensor([*range(4), *range(60, 71)])
    routes = torch.tensor([[7, 1, -1, 7], [-1, 12, -1, -1], [-1, -1, -1, -1]])
    plan = recompression_positions(routes, fixed, page_size=4, sink_len=4,
                                   prefix_len=71, policy=policy)
    for head, pages in enumerate(([1, 7], [12], [])):
        assert plan.pages[head].tolist() == pages + [-1] * (4 - len(pages))
        tail = 60
        if policy == "baseline_physical_pos":
            starts = [4 * p for p in pages]
        elif policy == "recomp_remote_pack_to_tail":
            starts = list(range(60 - 4 * len(pages), 60, 4))
        else:
            tail = 4 + 4 * len(pages)
            starts = list(range(4, tail, 4))
        # All remote, local and online gaps agree between the two packings.
        # Only the sink stays farther away under the zero-shift tail policy.
        q = plan.question_start[head] + torch.arange(3)
        remote = plan.remote_starts[head, :len(pages), None] + torch.arange(4)
        positions = torch.cat((plan.fixed_positions[head], remote.flatten(), q))
        expected = [*range(4), *range(tail, tail + 11)]
        expected += [p + offset for p in starts for offset in range(4)]
        expected += list(range(tail + 11, tail + 14))
        assert positions.tolist() == expected
        if policy != "baseline_physical_pos":
            gaps = q[-1] - positions[4:]
            assert gaps[:11].tolist() == list(range(13, 2, -1))
            assert gaps[11:-3].tolist() == list(range(13 + 4 * len(pages), 13, -1))
            assert gaps[-3:].tolist() == [2, 1, 0]


@pytest.mark.parametrize("policy", ["recomp_contiguous_all", "recomp_remote_pack_to_tail",
                                     "recomp_head_adaptive"])
def test_packed_logits_match_direct_rope_prefill(policy):
    # In layer zero, prefix projections depend only on each token's embedding.
    # A fresh one-layer prefill gives an independent oracle with no delta rotations.
    engine = _tiny(1)
    physical = engine.prefill_prefix(list(range(71)))
    kept = [*range(8), *range(28, 32), *range(60, 71)]
    pos = [*range(4), *range(52, 71)] if policy == "recomp_remote_pack_to_tail" else range(23)
    packed = engine.prefill_prefix(kept, position_ids=list(pos))
    question = [42, 8, 18, 93]
    expected = engine.forward_logits(packed, question)
    actual = RecompressedSparseQwenEngine(engine).forward_logits_recompressed(
        physical, question, method="forced_pages", forced_pages=[7, 1, 7], policy=policy,
    )
    torch.testing.assert_close(actual["logits"], expected, rtol=1e-5, atol=1e-6)


@torch.inference_mode()
def test_head_adaptive_ragged_beam_logits():
    engine = _tiny(1)
    decoder = engine.model.model
    layer = decoder.layers[0]
    state = engine.prefill_prefix(list(range(39)))
    question = list(range(8))
    ids, pos = engine._inputs(question, None, state.next_position)
    hidden = decoder.embed_tokens(ids)
    q, _, _ = engine._project(layer, hidden, decoder.rotary_emb(hidden, pos))
    routes, _ = _beam_search(q, state.layers[0].tree, top_k=4, beam_width=1)
    # Independently project a compact sequence for every (head, query) pair.
    attended = torch.empty_like(q)
    for h, rows in enumerate(routes[0].tolist()):
        for j, row in enumerate(rows):
            remote = [4 * p + t for p in sorted(row) if p >= 0 for t in range(4)]
            packed = [*range(4), *remote, *range(28, 39), *question[:j + 1]]
            tokens, positions = engine._inputs(packed, None)
            x = decoder.embed_tokens(tokens)
            query, k, v = engine._project(layer, x, decoder.rotary_emb(x, positions))
            group = h // (engine.heads // engine.kv_heads)
            scores = k[0, group] @ query[0, h, -1] * q.size(-1) ** -.5
            attended[0, h, j] = scores.softmax(-1) @ v[0, group]
    expected = engine.model.lm_head(decoder.norm(engine._finish(layer, hidden, attended)))
    actual = RecompressedSparseQwenEngine(engine).forward_logits_recompressed(
        state, question, method="quest_hiertree", top_k=4, beam_width=1,
        policy="recomp_head_adaptive", dense_early_layers=0,
    )
    torch.testing.assert_close(actual["logits"], expected, rtol=1e-5, atol=1e-6)


def test_recompress_cli_r6_evicted(monkeypatch):
    from hegelkv.v4 import run_track2

    report = {}
    monkeypatch.setattr(run_track2, "_write_json", lambda path, data: report.update(data))
    run_track2.main([
        "--part", "recompress", "--suite", "r6_evicted", "--model-path", "tiny", "--device", "cpu",
        "--methods", "oracle_page", "--policies", "baseline_physical_pos", "recomp_contiguous_all",
        "--eval-lens", "1024", "--eval-pairs", "1", "--max-new-tokens", "1",
        "--output-json", "in-memory.json",
    ])
    json.dumps(report, allow_nan=False)
    assert len(report["recompress"]) == 2
    for cohort in report["recompress"]:
        assert cohort["prefix_count"] == 1
        assert [row["world"] for row in cohort["records"]] == [0, 1]
        assert "paired_both_worlds_exact" in cohort["summary"]


def test_no_eligible_remote_pages(tiny):
    # Sink plus a partial tail already cover the entire prefix.
    state = tiny.prefill_prefix(list(range(13)))
    assert state.n_eligible_remote == 0
    question = [42, 77, 4]
    expected = tiny.forward_logits(state, question)
    for policy in POLICIES[1:]:
        actual = RecompressedSparseQwenEngine(tiny).forward_logits_recompressed(
            state, question, policy=policy, method="quest_hiertree", dense_early_layers=0,
        )
        torch.testing.assert_close(actual["logits"], expected)
        assert actual["max_abs_pos"] == 15


def test_frozen_r6_route_replay():
    from hegelkv.sota_bench.datasets import load_r6_items
    from hegelkv.sota_bench.run_sota_eval import _load_model
    from hegelkv.v4.run_track2 import _digests, _forced

    tokenizer, model = _load_model("tiny", "cpu", "none")
    item = load_r6_items(tokenizer, 1024, n_pairs=1)[0]
    state = SparseQwenEngine(model).prefill_prefix(item.prefix_ids, item.excluded_pages)
    page = state.eligible_page_ids[0].item()
    row = dict(selected_page=page, **_digests(item.prefix_ids, item.question_ids))
    assert _forced(item, state, "b1_symtree", row) == [page]
    assert _forced(item, state, "m4_vanilla", dict(row, selected_page=-1)) == []
    with pytest.raises(ValueError, match="ineligible"):
        _forced(item, state, "b1_symtree", dict(row, selected_page=item.directive_page))
    with pytest.raises(ValueError, match="question_sha256"):
        _forced(item, state, "m4_vanilla", dict(row, question_sha256="wrong"))


def test_pytorch_paged_gqa_masked_slots():
    torch.manual_seed(20)
    q = torch.randn(4, 64)
    k, v = torch.randn(2, 2, 5, 64)
    kr, vr = torch.randn(2, 2, 3, 8, 64)
    slots = torch.tensor([[2, -1], [-1, -1], [1, 2], [-1, 1]], dtype=torch.int32)
    kr[:, 0] = vr[:, 0] = torch.nan
    actual = pytorch_paged_gqa_decode(q, k, v, kr, vr, slots)
    for h, row in enumerate(slots.tolist()):
        keys = torch.cat([k[h // 2], *(kr[h // 2, p] for p in row if p >= 0)])
        values = torch.cat([v[h // 2], *(vr[h // 2, p] for p in row if p >= 0)])
        expected = (keys @ q[h] / 8).softmax(0) @ values
        torch.testing.assert_close(actual[h], expected)


@_CUDA
@pytest.mark.parametrize("heads,kv_heads,dim", [(12, 2, 128), (16, 2, 128), (9, 3, 64)])
@pytest.mark.parametrize("dtype,tolerance", [(torch.float32, 1e-4), (torch.bfloat16, 5e-3)])
def test_triton_paged_gqa_decode_parity(heads, kv_heads, dim, dtype, tolerance):
    pytest.importorskip("triton")
    torch.manual_seed(7)
    q = torch.randn(heads, dim, device="cuda", dtype=dtype)
    # Strided tensors, an incomplete fixed tile, and an entirely masked head.
    k, v = torch.randn(kv_heads, 579, 2, dim, device="cuda", dtype=dtype).unbind(2)
    remote = torch.randn(kv_heads, 13, 64, 2, dim, device="cuda", dtype=dtype).unbind(3)
    slots = torch.randint(0, 13, (heads, 8), device="cuda", dtype=torch.int32)
    slots[0] = -1
    slots[:, 2::3] = -1
    if heads == 16:
        q = q[None, :, None, :]
    expected = pytorch_paged_gqa_decode(q, k, v, *remote, slots)
    actual = triton_paged_gqa_decode(q, k, v, *remote, slots)
    assert actual.shape == q.shape and actual.dtype == dtype
    assert (actual.float() - expected.float()).abs().max() < tolerance


@_CUDA
def test_triton_envelope_masked_candidates():
    pytest.importorskip("triton")
    torch.manual_seed(8)
    q = torch.randn(16, 128, device="cuda")
    bounds = torch.randn(2, 17, 3, 128, device="cuda")
    lo, hi = bounds.amin(-2), bounds.amax(-2)
    idx = torch.randint(0, 17, (16, 11), device="cuda", dtype=torch.int32)
    idx[:, 0], idx[:, -1] = -1, 17
    full = quest_envelope_scores(q[None, :, None], lo[None], hi[None])[0, :, 0]
    expected = full.gather(1, idx.long().clamp(0, 16))
    expected[:, [0, -1]] = -torch.inf
    scores = torch.empty_like(expected)
    triton_quest_envelope_candidates(q, lo, hi, idx, scores)
    torch.testing.assert_close(scores, expected, rtol=1e-6, atol=1e-5)


@_CUDA
@pytest.mark.parametrize("pages,beam", [(64, 8), (246, 8), (256, 1), (512, 16), (1024, 32)])
def test_triton_hiertree_beam_parity(pages, beam):
    pytest.importorskip("triton")
    torch.manual_seed(13)
    q = torch.randn(1, 12, 3, 128, device="cuda")
    bounds = torch.randn(1, 2, 2 * pages, 2, 128, device="cuda")
    ids = torch.arange(1, 2 * pages, 2, device="cuda")
    tree = build_quest_hiertree(bounds.amin(-2), bounds.amax(-2), ids)
    expected, nodes = _beam_search(q, tree, 8, beam)
    actual, count = triton_hiertree_beam_route(q, tree, 8, beam)
    assert torch.equal(actual, expected)
    assert torch.equal(count, nodes)


@_CUDA
def test_offloaded_kv_store_exact_and_lru():
    from hegelkv.v4.track2_triton_offload import OffloadedPagedKVStore

    torch.manual_seed(11)
    store = OffloadedPagedKVStore(
        n_layers=2, n_pages=8, h_kv=2, head_dim=128, page_size=64, hot_cache_slots=3,
        fixed_tokens=16, dtype=torch.bfloat16, device="cuda",
    )
    data = torch.randn(2, 2, 2, 8, 64, 128, dtype=torch.bfloat16, device="cuda")
    for i, (k, v) in enumerate(data):
        store.load_layer(i, k, v)
        assert store.host[i].is_pinned()
    with pytest.raises(ValueError):
        store.fetch_pages(0, [0, 1, 2, 3])
    # The third request must protect page zero even though the miss comes first.
    trace = [(0, [0, 1, 2], 0), (1, [0, 2], 0), (0, [3, 0], 1), (0, [2, 3, 0], 3),
             (0, [1], 0), (0, [3, 0], 2), (0, [2], 0), (1, [2, 0], 2)]
    hits = misses = 0
    snapshots = []
    for layer, ids, expected_hits in trace:
        slots = store.fetch_pages(layer, ids)
        hits += expected_hits
        misses += len(ids) - expected_hits
        assert (store.lru_hits, store.lru_misses) == (hits, misses)
        assert store.pcie_bytes == misses * (2 * 2 * 64 * 128 * data.element_size())
        assert slots.is_cuda and slots.dtype == torch.int32
        for cache in (store.k_cache, store.v_cache):
            snapshots.append(cache[layer].index_select(1, slots))
    # Delay synchronization to exercise ordering between transfer and compute.
    expected = [kv[:, ids] for layer, ids, _ in trace for kv in data[layer]]
    for actual, reference in zip(snapshots, expected):
        assert torch.equal(actual, reference)
    stats = store.stats()
    assert stats["pcie_bytes"] == store.pcie_bytes
    assert stats["host_ram_mb"] == data.nbytes / 2**20
    assert stats["hot_cache_mb"] == data.nbytes * 3 / 8 / 2**20


@_CUDA
def test_offloaded_decode_with_distinct_head_routes():
    pytest.importorskip("triton")
    from hegelkv.v4.track2_triton_offload import OffloadedPagedKVStore

    torch.manual_seed(33)
    fixed = torch.randn(2, 2, 39, 64, device="cuda")
    k, v = torch.randn(2, 2, 64, 16, 64, device="cuda")
    q = torch.randn(1, 12, 2, 64, device="cuda")
    for capacity in (4, 64):
        store = OffloadedPagedKVStore(1, 64, page_size=16, fixed_tokens=39, head_dim=64,
                                      hot_cache_slots=capacity, dtype=torch.float32)
        store.load_layer(0, k, v, fixed=fixed)
        pages, _ = _beam_search(q, store.trees[0], 4, 8)
        assert pages.unique().numel() > 4
        expected = pytorch_paged_gqa_decode(q, *fixed, k, v, pages)
        actual = store.decode_layer(0, q, 4)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        assert store.stats()["total_ms"] > 0


@_CUDA
def test_systems_locality_and_oom(monkeypatch):
    pytest.importorskip("triton")
    from hegelkv.v4 import track2_triton_offload as systems

    # A short synthetic stack exercises the real routing and PCIe path.
    monkeypatch.setitem(systems._SHAPES, "tiny", (2, 12))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (1, 1))
    rows = systems.benchmark_systems(["tiny"], [4096], [4], hot_slots=16, warmup=1, steps=5)
    json.dumps(rows, allow_nan=False)
    assert len(rows) == 6
    assert all(row["status"] == "OOM" for row in rows[:3])
    for row, target in zip(rows[3:], (0., .75, .90)):
        assert row["status"] == "OK"
        assert row["hit_rate"] == target
        assert row["lru_hits"] + row["lru_misses"] == 2 * 16 * 5
        assert row["pcie_bytes"] == row["lru_misses"] * 65536
        assert min(row[key] for key in ("total_ms", "attn_ms", "route_ms", "pcie_ms")) > 0
