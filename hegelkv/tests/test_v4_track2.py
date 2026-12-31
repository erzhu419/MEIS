"""Numerical checks for frozen-prefix RoPE packing, sparse decode and KV offload."""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from statistics import fmean
import sys
from unittest.mock import Mock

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
_REPREFILL = ("recomp_reprefill_physical_pos", "recomp_reprefill_selected")
_PHYSICAL = ("baseline_physical_pos", "recomp_reprefill_physical_pos")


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


@pytest.mark.parametrize("dtype,tolerance", [(torch.float32, 1e-4), (torch.bfloat16, .05)])
def test_qwen2_rope_delta_at_16k(dtype, tolerance):
    torch.manual_seed(44)
    dim, theta = 128, 1_000_000.
    inv_freq = 1. / theta ** (torch.arange(0, dim, 2).float() / dim)
    keys = torch.randn(2, 64, dim, dtype=torch.float64)
    pairs = torch.complex(*keys.chunk(2, -1))

    def direct(pos):
        # Use the model's stored frequencies and form both absolute phases in FP64.
        rotated = pairs * torch.exp(1j * (pos[:, None] * inv_freq.double()))
        return torch.cat((rotated.real, rotated.imag), -1)

    old, new = torch.arange(15744, 15808), torch.arange(64, 128)
    # Quantizing the physical cache to BF16 irreversibly loses information.
    # Compare both dtypes to the same unquantized direct rotation.
    cached = direct(old).to(dtype)
    shifted = rotate_keys_delta(cached, new - old, inv_freq)
    assert shifted.dtype == dtype
    assert (shifted.double() - direct(new)).abs().max() < tolerance


@pytest.mark.parametrize("top_k,expected", [(0, []), (2, [7, 1])])
def test_forced_page_budget_after_filtering(tiny, top_k, expected):
    state = tiny.prefill_prefix(list(range(71)), excluded_pages={4})
    reader = RecompressedSparseQwenEngine(tiny)
    for policy in ("baseline_physical_pos", "recomp_contiguous_all"):
        result = reader.generate_recompressed(
            state, [9, 8], policy=policy, top_k=top_k, max_new_tokens=1,
            forced_pages=[4, 7, 7, 0, 1, 6],
        )
        assert result["forced_pages"] == expected
        assert result["effective_top_k"] == len(expected)
        assert all(ids == sorted(expected) for ids in result["selected_pages_union"].values())


@_CUDA
def test_decode_peak_excludes_prior_allocations():
    engine = SparseQwenEngine(_tiny(1).model.cuda(), page_size=4, local_window=8)
    prefix = list(range(39))
    state = engine.prefill_prefix(prefix)
    reader = RecompressedSparseQwenEngine(engine)
    for method, policy in [("full_kv", "baseline_physical_pos"),
                           ("forced_pages", "recomp_contiguous_all"),
                           ("forced_pages", "recomp_reprefill_physical_pos"),
                           ("forced_pages", "recomp_reprefill_selected")]:
        scratch = torch.empty(32 * 2**20, device=engine.device, dtype=torch.uint8)
        previous_peak = torch.cuda.max_memory_allocated(engine.device) / 2**20
        del scratch
        resident = torch.cuda.memory_allocated(engine.device) / 2**20
        result = reader.generate_recompressed(
            state, [1, 2], method=method, policy=policy, forced_pages=[1], max_new_tokens=2,
            prefix_ids=prefix,
        )
        if policy in _REPREFILL:
            assert result["prefill_alloc_mb"] > resident  # Original and compact KV coexist.
        else:
            assert result["prefill_alloc_mb"] == resident
        assert 0 < resident <= result["prefill_alloc_mb"] <= result["decode_peak_vram_mb"] < previous_peak
        assert result["decode_peak_vram_mb"] == result["peak_vram_mb"]


@pytest.mark.parametrize("method", ["forced_pages", "snapkv", "quest_hiertree"])
def test_prefix_state_digest_immutable(tiny, method):
    engine = RecompressedSparseQwenEngine(tiny)
    prefix = list(range(71))
    state = tiny.prefill_prefix(prefix, excluded_pages={4, 10})
    before = prefix_digest(state)
    options = dict(method=method, top_k=2, dense_early_layers=0)
    if method == "forced_pages":
        options["forced_pages"] = [4, 7, 7, 0, 1, 10, -1, 15]
    question = list(range(35))  # Cross the frozen engine's online chunk boundary.
    generate = dict(max_new_tokens=3, stop_token_ids=[], **options)
    baseline = tiny.generate(state, question, **generate)
    for policy in POLICIES:
        result = engine.generate_recompressed(state, question, prefix_ids=prefix, policy=policy, **generate)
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
            start = 71 if policy in _PHYSICAL or policy == "recomp_remote_pack_to_tail" else 23
            assert result["max_rel_pos"] == result["max_abs_pos"] == start + len(question) + 1


@pytest.mark.parametrize("policy", _REPREFILL)
@pytest.mark.parametrize("method,cap", [
    ("forced_pages", None), ("snapkv", None), ("quest_hiertree", None),
    ("quest_hiertree", 2), ("snapkv", 0), ("streaming_llm", None),
])
def test_reprefill_selected_immutable_and_chronological(tiny, monkeypatch, method, cap, policy):
    # Physical positions and raw token IDs run in opposite directions.
    prefix, question = torch.arange(70, -1, -1)[None], [42, 8, 18, 93]
    state = tiny.prefill_prefix(prefix, excluded_pages={4, 10})
    before = prefix_digest(state)
    options = dict(method=method, top_k=2, dense_early_layers=0)
    if method == "forced_pages":
        options["forced_pages"] = [4, 7, 7, 0, 10, -1, 15, 3, 1]
        selected = [3, 7]  # Cap in selector order, then pack chronologically.
    elif method == "streaming_llm":
        selected = []
    else:
        # A one-token generation sees only the original prefix and question.
        routes = tiny.generate(state, question, max_new_tokens=1, **options).selected_pages_last
        votes = Counter(p for heads in routes.values() for head in heads for p in head)
        ranked = sorted(votes, key=lambda p: (-votes[p], p))
        selected = sorted(ranked[:4 if cap is None else cap])
    positions = [*range(4), *(4 * p + j for p in selected for j in range(4)), *range(60, 71)]
    kept = prefix[0, positions].tolist()
    compact = tiny.prefill_prefix(kept, position_ids=positions if policy in _PHYSICAL else None)
    logits = tiny.forward_logits(compact, question, method="full_kv")
    greedy = tiny.generate(compact, question, method="full_kv", max_new_tokens=3, stop_token_ids=[])

    prefill = SparseQwenEngine.prefill_prefix
    calls = []

    def capture(engine, prefix_ids, *args, **kwargs):
        calls.append((engine.local_window, torch.as_tensor(prefix_ids).flatten().tolist()))
        return prefill(engine, prefix_ids, *args, **kwargs)

    monkeypatch.setattr(SparseQwenEngine, "prefill_prefix", capture)
    reader = RecompressedSparseQwenEngine(tiny)
    options.update(prefix_ids=prefix, policy=policy, reprefill_page_cap=cap)
    forward = reader.forward_logits_recompressed(state, question, **options)
    generated = reader.generate_recompressed(state, question, max_new_tokens=3, stop_token_ids=[], **options)
    assert calls == [(len(kept), kept)] * 2
    assert prefix_digest(state) == before
    assert tiny.local_window == 8
    for result in (forward, generated):
        assert result["selected_pages_union"] == dict.fromkeys(range(len(state.layers)), selected)
        assert result["compact_prefix_len"] == 4 + len(selected) * 4 + 11
        assert result["reprefill_route_ms"] >= 0
        assert result["reprefill_ms"] > 0
    torch.testing.assert_close(forward["logits"], logits)
    assert generated["token_ids"] == greedy.token_ids


def test_reprefill_physical_reconstructs_remote_kv(tiny, monkeypatch):
    prefix = [i % 17 for i in range(71)]
    state = tiny.prefill_prefix(prefix, excluded_pages={4})
    before = prefix_digest(state)
    positions = [*range(4), *range(12, 16), *range(28, 32), *range(60, 71)]
    kept = [prefix[i] for i in positions]
    prefill = SparseQwenEngine.prefill_prefix
    rebuilt = []

    def capture(engine, prefix_ids, *args, **kwargs):
        assert torch.as_tensor(prefix_ids).flatten().tolist() == kept
        assert engine.local_window == len(kept)
        compact = prefill(engine, prefix_ids, *args, **kwargs)
        rebuilt.append(compact)
        return compact

    monkeypatch.setattr(SparseQwenEngine, "prefill_prefix", capture)
    reader = RecompressedSparseQwenEngine(tiny)
    for policy in _REPREFILL:
        result = reader.generate_recompressed(
            state, [42, 8, 18], policy=policy, prefix_ids=prefix, forced_pages=[7, 4, 3, 7],
            max_new_tokens=3, stop_token_ids=[],
        )
        assert result["compact_prefix_len"] == len(kept)
        assert prefix_digest(state) == before

    physical, compact = rebuilt
    remote = positions[4:12]
    # The first projection sees only embeddings and RoPE. Later values also
    # distinguish rebuilding the context from rotating the original keys.
    torch.testing.assert_close(physical.layers[0].k, state.layers[0].k[:, :, positions])
    torch.testing.assert_close(physical.layers[0].v, compact.layers[0].v)
    assert not torch.allclose(physical.layers[0].k[:, :, 4:12], compact.layers[0].k[:, :, 4:12])
    for field in ("k", "v"):
        reconstructed = getattr(physical.layers[-1], field)[:, :, 4:12]
        assert not torch.allclose(reconstructed, getattr(state.layers[-1], field)[:, :, remote])
        assert not torch.allclose(reconstructed, getattr(compact.layers[-1], field)[:, :, 4:12])


@pytest.mark.parametrize("policy", _REPREFILL)
def test_reprefill_missing_prefix_raises(tiny, policy):
    state = tiny.prefill_prefix(list(range(17)))
    reader = RecompressedSparseQwenEngine(tiny)
    for call in (reader.forward_logits_recompressed, reader.generate_recompressed):
        with pytest.raises(ValueError, match="prefix_ids"):
            call(state, [42], policy=policy, prefix_ids=None)


@pytest.mark.parametrize("policy", _REPREFILL)
def test_reprefill_rejects_excluded_selector_output(tiny, policy):
    prefix = list(range(39))
    state = tiny.prefill_prefix(prefix, excluded_pages={4})
    # Simulate stale selector metadata. Assembly must still enforce the exclusion.
    stale = replace(state, eligible_page_ids=torch.tensor([4]))
    with pytest.raises(ValueError, match="excluded"):
        RecompressedSparseQwenEngine(tiny).forward_logits_recompressed(
            stale, [42], policy=policy, prefix_ids=prefix, method="snapkv",
        )


@pytest.mark.parametrize("policy", POLICIES)
def test_recompress_contiguous_vs_tail_positions(policy):
    fixed = torch.tensor([*range(4), *range(60, 71)])
    routes = torch.tensor([[7, 1, -1, 7], [-1, 12, -1, -1], [-1, -1, -1, -1]])
    plan = recompression_positions(routes, fixed, page_size=4, sink_len=4,
                                   prefix_len=71, policy=policy)
    for head, pages in enumerate(([1, 7], [12], [])):
        assert plan.pages[head].tolist() == pages + [-1] * (4 - len(pages))
        tail = 60
        if policy in _PHYSICAL:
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
        if policy not in _PHYSICAL:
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


@pytest.mark.parametrize("method", ["oracle_page", "snapkv"])
def test_recompress_cli_r6_evicted(monkeypatch, method):
    from hegelkv.sota_bench.run_sota_eval import _TinyTokenizer
    from hegelkv.v4 import run_track2

    policies = ["baseline_physical_pos", "recomp_contiguous_all", *_REPREFILL]
    items = run_track2.load_r6_items(_TinyTokenizer(), 1024, n_pairs=1)
    report = {}
    monkeypatch.setattr(run_track2, "_write_json", lambda path, data: report.update(data))
    run_track2.main([
        "--part", "recompress", "--suite", "r6_evicted", "--model-path", "tiny", "--device", "cpu",
        "--methods", method, "--policies", *policies, "--top-k", "1",
        "--eval-lens", "1024", "--eval-pairs", "1", "--max-new-tokens", "3",
        "--output-json", "in-memory.json",
    ])
    json.dumps(report, allow_nan=False)
    assert [cohort["policy"] for cohort in report["recompress"]] == policies
    baseline = report["recompress"][0]["records"]
    for cohort in report["recompress"]:
        policy = cohort["policy"]
        assert cohort["prefix_count"] == 1
        assert [row["world"] for row in cohort["records"]] == [0, 1]
        assert "paired_both_worlds_exact" in cohort["summary"]
        assert cohort["summary"]["max_decode_peak_vram_mb"] == 0
        assert cohort["summary"]["max_prefill_alloc_mb"] == 0
        if policy in _REPREFILL:
            for field in ("reprefill_route_ms", "reprefill_ms", "compact_prefix_len"):
                assert cohort["summary"]["mean_" + field] == fmean(r[field] for r in cohort["records"])
        else:
            assert cohort["summary"]["mean_compact_prefix_len"] is None
        for row, base, item in zip(cohort["records"], baseline, items):
            for prediction, reference, question in (
                (row, base, item.question_ids),
                (row["unrelated"], base["unrelated"], item.unrelated_question_ids),
            ):
                pages = reference["forced_pages"]
                assert prediction["late_layer_union_pages"] == prediction["forced_pages"] == pages
                assert prediction["effective_top_k"] == len(pages)
                if method == "oracle_page":
                    assert pages == [prediction["gold_page"]]
                else:
                    assert len(pages) == 2  # The shared vote exceeds the per-head budget of one.
                    assert prediction["shared_route_ms"] == reference["shared_route_ms"] > 0
                    assert prediction["j_rt"] == reference["j_rt"] > 0
                    if policy in _REPREFILL:
                        assert prediction["reprefill_route_ms"] >= prediction["shared_route_ms"]
                compact_len = 64 + 64 * len(pages) + 512
                if policy in _REPREFILL:
                    assert prediction["compact_prefix_len"] == compact_len
                start = len(item.prefix_ids) if policy in _PHYSICAL else compact_len
                # The final sampled token is never fed back through the decoder.
                last = start + len(question) + len(prediction["token_ids"]) - 2
                assert prediction["max_abs_pos"] == prediction["max_rel_pos"] == last
                assert prediction["prefill_alloc_mb"] == prediction["decode_peak_vram_mb"] == 0


def test_no_eligible_remote_pages(tiny):
    # Sink plus a partial tail already cover the entire prefix.
    prefix = list(range(13))
    state = tiny.prefill_prefix(prefix)
    assert state.n_eligible_remote == 0
    question = [42, 77, 4]
    expected = tiny.forward_logits(state, question)
    for policy in POLICIES[1:]:
        actual = RecompressedSparseQwenEngine(tiny).forward_logits_recompressed(
            state, question, prefix_ids=prefix, policy=policy, method="quest_hiertree", dense_early_layers=0,
        )
        torch.testing.assert_close(actual["logits"], expected)
        assert actual["max_abs_pos"] == 15


@pytest.mark.parametrize("excluded,kept", [({1}, [0, 1, 2, 3]), ({0}, [4, 5, 6]), ({0, 1}, [])])
def test_reprefill_excluded_boundaries(tiny, excluded, kept):
    prefix = list(range(7))
    state = tiny.prefill_prefix(prefix, excluded_pages=excluded)
    assert state.n_remote == 0
    reader = RecompressedSparseQwenEngine(tiny)
    for policy in _REPREFILL:
        result = reader.forward_logits_recompressed(
            state, [42, 8], policy=policy, prefix_ids=prefix, method="streaming_llm",
        )
        expected = state if policy in _PHYSICAL else tiny.prefill_prefix(kept)
        torch.testing.assert_close(result["logits"], tiny.forward_logits(expected, [42, 8]))
        first = min(kept, default=len(prefix)) if policy in _PHYSICAL else 0
        assert result["compact_prefix_len"] == len(kept)
        assert result["max_abs_pos"] == expected.next_position.item() + 1
        assert result["max_rel_pos"] == result["max_abs_pos"] - first


def test_four_cells_skip_excluded_sink_and_partial_tail():
    # With one layer, the two cells in each coordinate system must agree
    # because there is no prior attention layer to contextualize prefix KV.
    engine = _tiny(1)
    reader = RecompressedSparseQwenEngine(engine)
    prefix = list(range(71))
    state = engine.prefill_prefix(prefix, excluded_pages={0, 17})
    kept = [*range(28, 32), *range(60, 68)]
    for physical in (True, False):
        positions = kept if physical else None
        start = len(prefix) if physical else len(kept)
        expected = engine.forward_logits(engine.prefill_prefix(kept, position_ids=positions),
                                         [42, 8], position_ids=[start, start + 1])
        policies = _PHYSICAL if physical else ("recomp_contiguous_all", "recomp_reprefill_selected")
        for policy in policies:
            result = reader.forward_logits_recompressed(
                state, [42, 8], policy=policy, prefix_ids=prefix, forced_pages=[7],
            )
            torch.testing.assert_close(result["logits"], expected, rtol=1e-5, atol=1e-6)
            assert result["max_abs_pos"] == start + 1
            assert result["max_rel_pos"] == start + 1 - (kept[0] if physical else 0)


def test_saved_route_provenance():
    from hegelkv.v4.run_track2 import _digests, _load_routes

    path = Mock(spec=Path)
    row = dict(benchmark="r6_evicted", length=1024, arm="b1_symtree", seed=3,
               pair_id=0, world=0, selected_page=1, **_digests([12], [34]))
    report = dict(split="test", seed=1, details=[row])
    key = ("r6_evicted", 1024, "b1_symtree", 3)  # Writer and dataset seeds differ.
    path.read_text.return_value = json.dumps(report)
    assert _load_routes(path, 1)[key][0, 0] == row

    for field in ("split", "seed", "prefix_sha256", "question_sha256"):
        incomplete = dict(report, details=[row.copy()])
        source = incomplete if field in report else incomplete["details"][0]
        del source[field]
        path.read_text.return_value = json.dumps(incomplete)
        with pytest.raises(ValueError, match=field):
            _load_routes(path, 1)
        assert key in _load_routes(path, 1, allow_unverified_routes=True)
        source[field] = None  # The override permits omissions only.
        path.read_text.return_value = json.dumps(incomplete)
        with pytest.raises(ValueError, match=field):
            _load_routes(path, 1, allow_unverified_routes=True)
    path.read_text.return_value = json.dumps([row])
    with pytest.raises(ValueError, match="split"):
        _load_routes(path, 1)
    assert key in _load_routes(path, 1, allow_unverified_routes=True)
    for mismatch in (dict(split="dev"), dict(seed=2), dict(seed=True)):
        path.read_text.return_value = json.dumps({**report, **mismatch})
        with pytest.raises(ValueError, match="mismatch"):
            _load_routes(path, 1, allow_unverified_routes=True)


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
    for field in ("prefix_sha256", "question_sha256"):
        missing = row.copy()
        del missing[field]
        with pytest.raises(ValueError, match=field):
            _forced(item, state, "m4_vanilla", missing)
        assert _forced(item, state, "m4_vanilla", missing, allow_unverified_routes=True) == [page]
        mismatch = {**row, field: "wrong", "selected_page": -1}
        for allow in (False, True):
            with pytest.raises(ValueError, match=field):
                _forced(item, state, "m4_vanilla", mismatch, allow_unverified_routes=allow)


@pytest.mark.parametrize("decode", [pytorch_paged_gqa_decode, triton_paged_gqa_decode])
@pytest.mark.parametrize("length", [0, 2])
def test_paged_decode_requires_one_query(decode, length):
    q = torch.ones(1, 2, length, 64)
    fixed = torch.ones(1, 2, 64)
    remote = torch.ones(1, 1, 2, 64)
    with pytest.raises(ValueError, match="single query"):
        decode(q, fixed, fixed, remote, remote, torch.tensor([[0], [0]]))


@pytest.mark.parametrize("device,decode", [
    ("cpu", pytorch_paged_gqa_decode),
    pytest.param("cuda", triton_paged_gqa_decode, marks=_CUDA),
])
def test_paged_decode_int64_slots_and_empty_rows(device, decode):
    if device == "cuda":
        pytest.importorskip("triton")
    q = torch.ones(1, 4, 1, 64, device=device)
    fixed = q.new_empty(1, 0, 64)
    keys = q.new_zeros(1, 2, 8, 64)
    values = torch.ones_like(keys)
    values[:, 1] = 2.
    slots = torch.tensor([[2**32, -1], [-(2**32), 2], [2**32, 1], [-1, 0]],
                         device=device, dtype=torch.int64)
    actual = decode(q, fixed, fixed, keys, values, slots)
    expected = q.new_tensor([0., 0., 2., 1.]).view(1, 4, 1, 1)
    torch.testing.assert_close(actual, expected.expand_as(q))


def test_pytorch_paged_decode_surfaces_nonfinite_scores():
    q = torch.ones(4, 64)
    fixed = torch.empty(1, 0, 64)
    keys = torch.zeros(1, 3, 2, 64)
    keys[0, :, 0, 0] = torch.tensor([torch.nan, torch.inf, -torch.inf])
    slots = torch.tensor([[0], [1], [2], [-1]])
    actual = pytorch_paged_gqa_decode(q, fixed, fixed, keys, torch.ones_like(keys), slots)
    assert actual[:3].isnan().all()
    assert actual[3].eq(0).all()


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
@pytest.mark.parametrize("heads", [12, 16])
@pytest.mark.parametrize("dtype,tolerance", [(torch.float32, 1e-4), (torch.bfloat16, 5e-3)])
def test_splitk_decode_parity_and_guards(heads, dtype, tolerance):
    pytest.importorskip("triton")
    torch.manual_seed(123)
    q = torch.randn(1, heads, 1, 128, dtype=dtype, device="cuda")
    k, v = torch.randn(2, 2, 577, 128, dtype=dtype, device="cuda")
    kr, vr = torch.randn(2, 2, 11, 64, 128, dtype=dtype, device="cuda")
    slots = torch.randint(1, 11, (heads, 8), device="cuda", dtype=torch.int64)
    kr[:, 0] = vr[:, 0] = torch.nan  # An int32 wraparound would read this page.
    slots[:, 0], slots[:, 1], slots[:, 2] = 1 << 32, -(1 << 32), -1
    slots[0, 3:] = 11
    slots[1, 3:-1] = -1
    for fixed in (0, 577):
        inputs = k[:, :fixed], v[:, :fixed], kr, vr, slots
        expected = pytorch_paged_gqa_decode(q, *inputs)
        for splits in (1, 4, 8, None):
            actual = triton_paged_gqa_decode(q, *inputs, num_splits=splits)
            assert (actual.float() - expected.float()).abs().max() < tolerance
            if not fixed:
                assert actual[0, 0].eq(0).all()
            with pytest.raises(ValueError, match="single query"):
                triton_paged_gqa_decode(q.expand(-1, -1, 2, -1), *inputs, num_splits=splits)
    with pytest.raises(ValueError, match="num_splits"):
        triton_paged_gqa_decode(q, *inputs, num_splits=3)


@_CUDA
@pytest.mark.parametrize("dtype,heads", [(torch.float32, 12), (torch.bfloat16, 16)])
def test_cuda_graph_gpu_decode_parity(dtype, heads):
    pytest.importorskip("triton")
    from hegelkv.v4.track2_triton_offload import _SparseDecodeGraph, _tree

    torch.manual_seed(79)
    layers, fixed, pages, top_k = 3, 576, 65, 8
    kv = torch.randn(layers, 2, 2, fixed + pages * 64, 128, device="cuda", dtype=dtype)
    remote = kv[:, :, :, fixed:].unflatten(3, (pages, 64))
    trees = [_tree(k) for k in remote[:, 0]]
    queries = torch.randn(3, layers, heads, 128, device="cuda", dtype=dtype)
    graph = _SparseDecodeGraph(queries[0], trees, top_k, kv, fixed)
    # A capture that reuses the warmup query will fail on both subsequent tokens.
    for step in queries[1:]:
        routes, result = graph.replay(step)
        for i, q in enumerate(step):
            expected_pages, _ = triton_hiertree_beam_route(q, trees[i], top_k)
            assert torch.equal(routes[i], expected_pages)
            expected = triton_paged_gqa_decode(q, *kv[i, :, :, :fixed], *remote[i], expected_pages)
            if dtype == torch.float32:
                assert torch.equal(result[i], expected)
            else:
                assert (result[i].float() - expected.float()).abs().max() < 1e-3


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
    ids = torch.arange(2 * pages, device="cuda")[1::2]  # Non-contiguous physical page map.
    tree = build_quest_hiertree(bounds.amin(-2), bounds.amax(-2), ids)
    expected, nodes = _beam_search(q, tree, 8, beam)
    actual, count = triton_hiertree_beam_route(q, tree, 8, beam)
    assert torch.equal(actual, expected)
    assert torch.equal(count, nodes)
    out = torch.empty_like(expected)
    fast, count = triton_hiertree_beam_route(q, tree, 8, beam, track_count=False, out=out)
    assert count is None and fast is out
    assert torch.equal(fast, expected)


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
    q = torch.randn(1, 12, 1, 64, device="cuda")
    for capacity in (4, 64):
        store = OffloadedPagedKVStore(1, 64, page_size=16, fixed_tokens=39, head_dim=64,
                                      hot_cache_slots=capacity, dtype=torch.float32)
        store.load_layer(0, k, v, fixed=fixed)
        with pytest.raises(ValueError, match="single query"):
            store.decode_layer(0, q.expand(-1, -1, 2, -1), 4)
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
    assert all(row["use_cuda_graph"] is False for row in rows[:3])
    for row, target in zip(rows[3:], (0., .75, .90)):
        assert row["status"] == "OK"
        assert row["use_cuda_graph"] is True and row["cuda_step_ms"] > 0
        assert row["hit_rate"] == target
        assert row["lru_hits"] + row["lru_misses"] == 2 * 16 * 5
        assert row["pcie_bytes"] == row["lru_misses"] * 65536
        assert min(row[key] for key in ("total_ms", "attn_ms", "route_ms", "pcie_ms")) > 0
