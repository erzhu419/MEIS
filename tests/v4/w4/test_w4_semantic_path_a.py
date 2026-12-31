"""Offline CPU checks for the Path A selectors and runner."""
from dataclasses import replace
import json
from math import comb
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from hegelkv.sota_bench.run_sota_eval import _TinyTokenizer as TinyTokenizer
from hegelkv.v4.w4 import contracts
from hegelkv.v4.w4.semantic import (
    BGE_QUERY_INSTRUCTION,
    CompactSemanticIndex,
    ShortlistMaxSimReranker,
    build_rrf_and_split_proposals,
    derangement_indices,
)


class MarkerTokenizer:
    """Record the actual BGE inputs, including every halo and instruction."""

    def __init__(self):
        self.texts = []

    def __call__(self, texts, **kwargs):
        self.texts.extend(texts)
        markers = [[int("X" in t), int("Y" in t or "X" not in t)] for t in texts]
        return {"input_ids": torch.tensor(markers)}


class MarkerEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(3.0))

    def forward(self, input_ids):
        cls = self.scale * input_ids.float()
        # Mean pooling would collapse X and Y into identical vectors.
        return SimpleNamespace(last_hidden_state=torch.stack([cls, cls.flip(-1)], dim=1))


def _index(**kwargs):
    return CompactSemanticIndex(model=MarkerEncoder(), tokenizer=MarkerTokenizer(),
                                device="cpu", **kwargs)


def test_bge_loads_only_local_weights(monkeypatch, tmp_path):
    from transformers import AutoModel, AutoTokenizer

    calls = []

    def loader(instance):
        def load(path, *, local_files_only):
            calls.append((path, local_files_only))
            return instance
        return load

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", loader(MarkerTokenizer()))
    monkeypatch.setattr(AutoModel, "from_pretrained", loader(MarkerEncoder()))
    index = CompactSemanticIndex(tmp_path, device="cpu")
    assert calls == [(tmp_path, True), (tmp_path, True)]
    assert index.dtype == torch.float32 and index.encoder_digest == contracts.file_or_dir_digest(tmp_path)


def test_halos_stop_at_adjacent_spans_and_partial_page_cuts():
    tokenizer = MarkerTokenizer()
    index = CompactSemanticIndex(model=MarkerEncoder(), tokenizer=tokenizer, device="cpu")
    ids = [ord(c) for c in "ABCDEF" for _ in range(64)]
    # Separate adjacent spans at 128 and hide all of D plus parts of C and E.
    index.build(ids, TinyTokenizer(), visible_spans=[(0, 128), (128, 189), (261, 384)])
    assert list(index.page_ids) == [0, 1, 2, 4, 5]
    assert tokenizer.texts == [
        "A" * 64 + "B" * 16, "A" * 16 + "B" * 64, "C" * 61,
        "E" * 59 + "F" * 16, "E" * 16 + "F" * 64,
    ]
    tokenizer.texts.clear()
    index.build(ids, TinyTokenizer(), visible_spans=[(40, 72), (120, 180)])
    assert tokenizer.texts == [
        "A" * 24 + "B" * 8, "A" * 16 + "B" * 8,
        "B" * 8 + "C" * 16, "B" * 8 + "C" * 52,
    ]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_compact_cls_scoring_and_accounting(dtype):
    encoder, tokenizer = MarkerEncoder(), MarkerTokenizer()
    index = CompactSemanticIndex(model=encoder, tokenizer=tokenizer, device="cpu",
                                 dtype=dtype, halo_tokens=0, batch_size=2)
    ids = [ord(c) for c in "XYXX" for _ in range(64)]
    index.build(ids, TinyTokenizer())
    assert not encoder.training and not encoder.scale.requires_grad
    assert index.page_vecs.dtype == dtype
    assert index.dense_index_bytes == 4 * 2 * index.page_vecs.element_size()
    assert index.ingest_ms >= 0 and index.encoder_digest
    assert index.retokenization_count == index.num_pages == 4
    assert tokenizer.texts == [c * 64 for c in "XYXX"]
    scores, ms = index.score_query("Question: X\nAnswer:", eligible_pages=[3, 1, 0],
                                   strip_wrappers_suite="nolima")
    assert tokenizer.texts[-1] == BGE_QUERY_INSTRUCTION + "X"
    assert scores == [(0, 1.0), (3, 1.0), (1, 0.0)] and ms >= 0


def _rrf(*rankings):
    scores = {}
    for ranking in rankings:
        for rank, pid in enumerate(ranking, 1):
            scores[pid] = scores.get(pid, 0) + 1 / (60 + rank)
    return sorted(scores, key=lambda pid: (-scores[pid], pid))


def test_rrf_uses_only_top64_and_split_scans_past_eight_duplicates():
    lexical = list(range(80))
    dense = list(reversed(range(8))) + list(range(79, 7, -1))
    result = build_rrf_and_split_proposals([(p, float(80 - p)) for p in lexical],
                                            [(p, 1 / r) for r, p in enumerate(dense, 1)])
    expected = _rrf(lexical[:64], dense[:64])
    assert result["bm25_64"] == lexical[:64] and result["dense_64"] == dense[:64]
    assert result["proposals_64"] == expected[:64]
    assert result["A4"] == dense[:16] and result["A5"] == expected[:16]
    assert result["A6"] == lexical[:8] + dense[8:16]
    assert len(set(result["A6"])) == 16


@pytest.mark.parametrize("n", [2, 3, 10, 99])
def test_negative_controls_are_deterministic_derangements(n):
    perm = derangement_indices(n, seed=33)
    assert perm == derangement_indices(n, seed=33)
    assert sorted(perm) == list(range(n))
    assert all(p != i for i, p in enumerate(perm))


def test_shuffled_dense_queries_change_a4_and_a5_with_fixed_lexical_ranks():
    index = _index(halo_tokens=0)
    index.build([ord(c) for c in "XYX" for _ in range(64)], TinyTokenizer())
    lexical = [(2, 3.0), (0, 2.0), (1, 1.0)]

    def select(shuffle):
        vectors = index.encode_queries_batch(["X", "Y"], shuffled_query=shuffle)
        dense = index.score_embedding(vectors[0], eligible_pages=[0, 1, 2])
        return build_rrf_and_split_proposals(lexical, dense, top_k=1)

    original, shuffled = select(False), select(True)
    assert original["bm25_64"] == shuffled["bm25_64"]
    for arm in ("A4", "A5"):
        assert original[arm] == [0] and shuffled[arm] == [1]


class RecordingLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, hidden_states, position_ids, **kwargs):
        self.calls.append((hidden_states.argmax(dim=-1), position_ids))
        return hidden_states


def _qwen():
    model = nn.Module()
    model.embed_tokens = nn.Embedding.from_pretrained(torch.eye(5), freeze=False)
    model.layers = nn.ModuleList(RecordingLayer() for _ in range(3))
    return model


def test_maxsim_local_positions_capped_weights_and_order_control():
    model = _qwen()
    rerank = ShortlistMaxSimReranker(model, idf_cap=2.0)
    pages = [[1] * 64, [2] * 64, [1, 2] * 32, [3] * 64, [4] * 64]
    ids = [t for page in pages for t in page]
    query, proposals = [1, 2, 3], [4, 3, 2, 1, 0]
    kwargs = dict(idf={1: 99., 2: 1., 3: 99.}, content_token_ids={1, 2}, top_k=3)
    selected, diag = rerank.rerank(ids, query, proposals, **kwargs)
    assert not model.training and not model.embed_tokens.weight.requires_grad
    assert not model.layers[2].calls
    for layer in model.layers[:2]:
        seen = []
        for tokens, positions in layer.calls:
            for row, pos in zip(tokens, positions.expand_as(tokens)):
                active = row.ne(0)
                seen.append(row[active].tolist())
                assert pos[active].tolist() == list(range(int(active.sum())))
        assert sorted(seen) == sorted([query, *pages])
    assert diag["maxsim_scores"] == {"0": 2., "1": 1., "2": 3., "3": 0., "4": 0.}
    assert diag["maxsim_ranked"] == [2, 0, 1, 3, 4]
    assert selected == _rrf(proposals, [2, 0, 1, 3, 4])[:3]
    assert diag["pages_inspected"] == 5 and diag["rerank_ms"] >= 0
    assert diag["h2d_bytes"] == 0 and not diag["query_shuffle_control"]
    shuffled, order = rerank.rerank(ids, query, proposals, **kwargs,
                                    candidate_order_shuffle_control=True)
    assert order["candidate_order_shuffle_control"] and shuffled == selected
    _, swapped = rerank.rerank(ids, query, proposals, **kwargs, shuffled_query_ids=[2])
    assert swapped["query_shuffle_control"] and swapped["maxsim_ranked"][:2] == [1, 2]


def test_maxsim_limits_inspection_to_64_center_pages():
    model = _qwen()
    ids = [1] * (64 * 64) + [2] * 64
    selected, diag = ShortlistMaxSimReranker(model).rerank(ids, [2], list(range(65)))
    assert diag["pages_inspected"] == 64 and diag["maxsim_ranked"] == list(range(64))
    assert selected == list(range(16))
    assert sum(int(tokens.eq(2).sum()) for tokens, _ in model.layers[0].calls) == 1


def test_maxsim_matches_causal_qwen_hidden_states_for_unequal_pages():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    config = Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                         num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=1,
                         max_position_embeddings=128)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = Qwen2ForCausalLM(config)
    rerank = ShortlistMaxSimReranker(model, page_size=4)
    pages, query = [[1, 3, 4, 2], [7, 5, 8, 2], [4, 9]], [1, 2, 3, 4, 5]
    _, diag = rerank.rerank([t for page in pages for t in page], query, [1, 0, 2])

    def features(ids):
        output = model.model(input_ids=torch.tensor([ids]), output_hidden_states=True, use_cache=False)
        return nn.functional.normalize(output.hidden_states[2][0], dim=-1)

    q = features(query)
    for i, page in enumerate(pages):
        expected = (features(page) @ q.T).amax(dim=0).sum().item()
        assert diag["maxsim_scores"][str(i)] == pytest.approx(expected, abs=1e-5)


def test_dry_run_prints_finite_execution_plan_without_data_or_weights(tmp_path):
    arms = ["A2_idf", "A4_bge", "A9_shortlist_maxsim", "legacy_snapkv"]
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "hegelkv.v4.w4.run_path_a", "--dry-run",
         "--stage", "confirm_fresh", "--data-dir", str(tmp_path / "missing-data"),
         "--model-path", "missing-qwen", "--bge-path", "missing-bge", "--device", "cpu",
         "--reader-layout", "C", "--skip-reader", "--arms", *arms],
        cwd=ROOT, capture_output=True, text=True, check=True, timeout=60,
    )
    plan = json.loads(proc.stdout)
    contracts.assert_finite_json(plan)
    assert plan["stage"] == "confirm_fresh" and plan["split"] == "fresh_confirm"
    assert plan["suite"] == "nolima" and plan["eval_lens"] == 16384
    assert plan["reader_layout"] == "C" and plan["arms"] == arms
    assert plan["skip_reader"] is True and plan["dry_run"] is True
    assert [plan[k] for k in ("top_k", "pool_k", "halo", "seed", "n_items")] == [16, 64, 16, 42, 100]


@pytest.fixture
def runner():
    from hegelkv.v4.w4 import run_path_a

    # W3's tiny Job seeds the CPU RNG and fixes the thread count to one.
    threads = torch.get_num_threads()
    try:
        with torch.random.fork_rng(devices=[]):
            yield run_path_a
    finally:
        torch.set_num_threads(threads)


@pytest.fixture
def tiny_panel(monkeypatch, tmp_path, runner):
    # X at the start of page 17 also makes page 16 a perfect match with halo.
    # With 18 eligible pages, the tie-break leaves page 17 outside the final 16.
    ids = [ord(".")] * (27 * 64)
    for page in range(1, 16):
        ids[page * 64 + 32] = ord("X")
    ids[17 * 64] = ord("X")
    ids[18 * 64 - 1:18 * 64 + 1] = [ord("!"), ord("?")]
    kind = "placement_replication"
    item = contracts.W4NoLiMaItem(
        exp_id="x", question_type="who", test_id="t", book_idx=1, depth=.7,
        prefix_ids=ids, question_ids=[ord("X")], gold_answers=["X"],
        needle_span=(17 * 64, 17 * 64 + 1), gold_needle_pages={17}, split_kind=kind,
    )
    # Query Y ranks page 18 first but misses the first token of this needle.
    straddling = replace(item, exp_id="y", question_ids=[ord("Y")], gold_answers=["!?"],
                         needle_span=(18 * 64 - 1, 18 * 64 + 1), gold_needle_pages={17, 18})

    def panel(*args, split, **kwargs):
        assert split == "fresh_confirm"
        return [item, straddling], {"split_kind": kind, "overlapping_families": ["x", "y"]}

    def index(*args, **kwargs):
        return _index(halo_tokens=kwargs.get("halo_tokens", 16))

    monkeypatch.setattr(runner, "load_nolima_w4_panel", panel)
    monkeypatch.setattr(runner, "CompactSemanticIndex", index)

    def run(*arms):
        output = tmp_path / "path_a.json"
        assert runner.main([
            "--stage", "confirm_fresh", "--data-dir", str(tmp_path), "--n-items", "2",
            "--model-path", "tiny", "--bge-path", "fake-offline", "--device", "cpu", "--skip-reader",
            "--arms", *arms, "--output-json", str(output),
        ]) == 0
        result = json.loads(output.read_text())
        contracts.assert_finite_json(result)
        assert result["split_kind"] == kind and len(result["rows"]) == 2 * len(arms)
        return [{r["branch"]: r for r in result["rows"] if r["exp_id"] == exp} for exp in ("x", "y")]
    return run


def test_path_a_scores_only_delivered_pages_and_preserves_split_kind(tiny_panel):
    rows, other = tiny_panel("A4_bge", "A4_bge_nohalo")
    assert rows["A4_bge"]["physical_read_ids"] == list(range(1, 17))
    assert rows["A4_bge_nohalo"]["physical_read_ids"] == [*range(1, 16), 17]
    for branch, hit in [("A4_bge", 0), ("A4_bge_nohalo", 1)]:
        row = rows[branch]
        assert row["status"] == "ok" and row["effective_k"] == 16
        metrics = row["metrics"]
        assert metrics["any_page_hit@16"] == metrics["full_needle_coverage@16"] == hit
        assert metrics["mrr"] == hit / 16 and metrics.get("contains_ci") is None
        assert metrics["hit@64"] == 1 and metrics["random_null_by_item"] == pytest.approx(16 / 18)
    straddling = other["A4_bge"]["metrics"]
    assert straddling["any_page_hit@16"] == 1 and straddling["full_needle_coverage@16"] == 0
    assert straddling["mrr"] == 1
    assert straddling["random_null_by_item"] == pytest.approx(1 - 1 / comb(18, 2))


def test_path_a_deranges_only_the_dense_signal(tiny_panel):
    pytest.importorskip("hegelkv.v4.w4.postings")
    cases = tiny_panel("A4_bge", "A4_bge_shuf", "A5_bm25_bge_rrf", "A5_bge_shuf")
    for i, rows in enumerate(cases):
        for original, shuffled in [("A4_bge", "A4_bge_shuf"), ("A5_bm25_bge_rrf", "A5_bge_shuf")]:
            assert rows[original]["route_diag"]["dense_query_index"] == i
            assert rows[shuffled]["route_diag"]["dense_query_index"] == 1 - i
            assert rows[original]["physical_read_ids"] != rows[shuffled]["physical_read_ids"]
        assert (rows["A5_bm25_bge_rrf"]["route_diag"]["bm25_64"] ==
                rows["A5_bge_shuf"]["route_diag"]["bm25_64"])


def test_all_arms_share_the_same_prefix_and_reader_question(tiny_panel, runner):
    pytest.importorskip("hegelkv.v4.w4.expansion")
    for i, rows in enumerate(tiny_panel(*runner.ARMS)):
        assert len(rows) == 17
        assert len({r["prompt_hash"] for r in rows.values()}) == 1
        for row in rows.values():
            assert row["status"] == "ok" and row["effective_k"] == 16
            assert sorted(set(row["ranked_page_ids"])) == row["physical_read_ids"]
            assert row["bytes"]["packed_kv_bytes"] == 0
        assert rows["A2_idf"]["bytes"]["dense_index_bytes"] == 0
        assert rows["A2_idf"]["bytes"]["posting_bytes"] > 0
        assert rows["A4_bge"]["bytes"]["posting_bytes"] == 0
        assert rows["A8_assoc_shuf"]["route_diag"]["expansion_index"] == 1 - i
        reference = rows["A9_shortlist_maxsim"]
        contracts.assert_paired_geometry_inputs(reference, rows["A9_order_shuf"])
        for arm in runner.MAXSIM:
            assert rows[arm]["ranked_proposal_ids"] == rows["A5_bm25_bge_rrf"]["ranked_proposal_ids"]
            assert rows[arm]["route_diag"]["pages_inspected"] == 18
        assert rows["A9_query_shuf"]["route_diag"]["maxsim_query_index"] == 1 - i
        for arm in runner.LEGACY:
            assert rows[arm]["route_diag"]["selector_state_bytes"] > 0


def test_runner_rejects_nonfinite_values_before_creating_output(monkeypatch, tmp_path, runner):
    output = tmp_path / "bad.json"
    monkeypatch.setattr(runner, "run", lambda args: {"rows": [{"metrics": {"mrr": float("nan")}}]})
    with pytest.raises(ValueError, match="Non-finite"):
        runner.main(["--stage", "screen_dev", "--model-path", "tiny", "--device", "cpu",
                     "--output-json", str(output)])
    assert not output.exists()


def test_conditional_accuracy_uses_only_its_evidence_subset(runner):
    item = SimpleNamespace(needle_span=(127, 129), gold_needle_pages={1, 2}, gold_answers=["ALICE"])
    case = SimpleNamespace(item=item, suite="nolima", eligible=(1, 2, 3))
    rows = []
    for ranked, text in [([1, 2], "Alice"), ([2, 3], "Bob"), ([1, 3], "It was Alice.")]:
        indices = [i for page in ranked for i in range(page * 64, (page + 1) * 64)]
        route = runner.Selection([1, 2, 3], ranked)
        scores = runner._score(case, route, indices, text)
        rows.append(dict(branch="A4_bge", status="ok", metrics=scores,
                         timings={"ingest_ms": 0., "route_ms": 0.}))
    summary = runner._summarize(rows)["A4_bge"]
    assert summary["contains_ci"] == pytest.approx(2 / 3)
    assert summary["em_ci"] == pytest.approx(1 / 3)
    assert summary["acc_given_full"] == 1 and summary["acc_given_incomplete"] == .5


def test_development_rerank_gate_does_not_use_confirmation_labels(runner):
    args = runner.parse_args(["--stage", "screen_dev", "--dry-run", "--device", "cpu"])
    cases = [SimpleNamespace(item=SimpleNamespace(gold_needle_pages={i})) for i in range(4)]
    routes = [{"A9_shortlist_maxsim": runner.Selection([0, 1, 2], [0])} for _ in cases]
    assert runner._dev_gate(args, cases, routes)["trigger"]
    for r in routes:
        r["A9_shortlist_maxsim"].pool = [0, 1]
    assert runner._dev_gate(args, cases, routes)["skip"]
    args = runner.parse_args(["--stage", "confirm_fresh", "--dry-run", "--device", "cpu"])
    assert not runner._dev_gate(args, cases, routes)


def test_stress_64k_requires_a_bounded_reader_layout(monkeypatch, runner):
    def panel(*args, split, seq_len, **kwargs):
        assert split == "stress_64k" and seq_len == 65536
        item = contracts.W4NoLiMaItem(
            exp_id="x", question_type="who", test_id="t", book_idx=1, depth=.5,
            prefix_ids=[ord("X")] * seq_len, question_ids=[ord("X")], gold_answers=["X"],
            needle_span=(32768, 32769), gold_needle_pages={512}, split_kind=split,
        )
        return [item], {"split_kind": split}

    monkeypatch.setattr(runner, "load_nolima_w4_panel", panel)
    flags = ["--stage", "screen_dev", "--eval-lens", "65536", "--device", "cpu",
             "--model-path", "tiny", "--skip-reader", "--arms", "A0_random"]
    bounded, = runner.run(runner.parse_args(flags))["rows"]
    physical, = runner.run(runner.parse_args(flags + ["--reader-layout", "C"]))["rows"]
    assert bounded["status"] == "ok" and bounded["effective_k"] == 16
    assert physical["status"] == "unsupported_pos_limit" and not physical["metrics"]


def test_ku_tiny_reader_keeps_absent_and_partial_evidence(tmp_path, runner):
    rows = [
        dict(question_id=qid, question_type="knowledge-update", question="Where?",
             question_date="2025-01-02", answer="Rome", answer_session_ids=sids,
             haystack_dates=["2025-01-01"], haystack_session_ids=["s1"],
             haystack_sessions=[[dict(role="user", content="." * 200),
                                 dict(role="user", content="Rome", has_answer="s1" in sids),
                                 dict(role="user", content="." * 720)]])
        for qid, sids in [("a", ["s1"]), ("b", ["s1", "missing"]), ("c", ["missing"])]
    ]
    source, output = tmp_path / "ku.json", tmp_path / "scores.json"
    source.write_text(json.dumps(rows))
    assert runner.main([
        "--stage", "ku_policies", "--suite", "longmemeval_ku", "--data-dir", str(source),
        "--ku-policy", "full_authorized_history", "--n-items", "0", "--arms", "A0_random",
        "--device", "cpu", "--model-path", "tiny", "--reader-layout", "C",
        "--output-json", str(output),
    ]) == 0
    result = json.loads(output.read_text())
    contracts.assert_finite_json(result)
    records = result["rows"]
    assert len(records) == 3 and all(r["status"] == "ok" for r in records)
    assert all(r["bytes"]["packed_kv_bytes"] > 0 and 0 < len(r["token_ids"]) <= 32 for r in records)
    by_question = {r["question_id"]: r["metrics"] for r in records}
    assert {q: m["evidence_cohort"] for q, m in by_question.items()} == {
        "a": "complete", "b": "partial", "c": "absent",
    }
    assert by_question["a"]["latest_rec"] == by_question["a"]["all_evid_rec"] == 1
    for metrics in by_question.values():
        assert all(0 <= metrics[key] <= 1 for key in ("ans_substr", "ans_substr_num", "token_f1"))
