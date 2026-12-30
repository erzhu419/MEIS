"""Offline numerical and data-contract tests for the frozen Qwen benchmark."""
import json
import random
import re

import pytest
import torch

from hegelkv import r6_qwen_adapter as r6
from hegelkv.interface import Kind
from hegelkv.sota_bench import (
    METHOD_NAMES, SparseQwenEngine, aggregate_r6, aggregate_records,
    load_longmemeval_ku_items, load_nolima_items, load_r6_items,
    score_longmemeval_item, score_nolima_item, score_r6_item,
)
from hegelkv.sota_bench.run_sota_eval import _TinyTokenizer, main
from hegelkv.sota_bench.sparse_qwen import (
    build_quest_hiertree, quest_envelope_scores, search_quest_hiertree,
)


@pytest.fixture(scope="module", autouse=True)
def _single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def tiny():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(13)
    # Include a real late layer so the late-layer exclusion checks are non-vacuous.
    cfg = Qwen2Config(vocab_size=128, hidden_size=32, intermediate_size=64,
                      num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=21,
                      max_position_embeddings=512, eos_token_id=0, bos_token_id=1,
                      attn_implementation="sdpa")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Qwen2ForCausalLM(cfg).to(device).eval()
    return SparseQwenEngine(model, page_size=8, local_window=16), model


def test_quest_envelope_matches_official_sign_formula():
    torch.manual_seed(31)
    q = torch.randn(1, 12, 5, 16)
    k = torch.randn(1, 2, 10, 64, 16)
    scores = quest_envelope_scores(q, k.amin(-2), k.amax(-2))
    sign = torch.where(q > 0, 1., -1.)
    keys = k.repeat_interleave(6, dim=1).unsqueeze(2)
    chunk_max = (keys * sign[..., None, None, :]).amax(-2)
    official = ((q * sign).unsqueeze(-2) @ chunk_max.mT).squeeze(-2)
    torch.testing.assert_close(scores, official, atol=1e-4, rtol=1e-4)
    assert torch.equal(scores.topk(4).indices, official.topk(4).indices)


@pytest.mark.parametrize("count,expected", [(64, 4 + 16 + 32), (246, 4 + 16 + 30 + 30)])
def test_quest_hiertree_admissible_upper_bound_and_narrower_jrt(count, expected):
    torch.manual_seed(7)
    q = torch.randn(1, 12, 5, 16)
    k = torch.randn(1, 2, 2 * count, 8, 16)
    eligible = torch.arange(1, 2 * count, 2)
    tree = build_quest_hiertree(k.amin(-2), k.amax(-2), eligible)
    child = quest_envelope_scores(q, k.amin(-2)[:, :, eligible], k.amax(-2)[:, :, eligible])
    for level in tree.levels[1:]:
        parent = quest_envelope_scores(q, level.k_min, level.k_max)
        assert (parent.repeat_interleave(4, -1)[..., :child.size(-1)] >= child - 1e-5).all()
        child = parent
    assert child.size(-1) <= 4
    # Monotonic scores expand the final, ragged group at every level. Padded
    # children there must contribute neither a page nor a node evaluation.
    bounds = torch.arange(2 * count).float()[None, None, :, None].expand(1, 2, -1, 16)
    tree = build_quest_hiertree(bounds, bounds, eligible)
    pages, j_rt = search_quest_hiertree(torch.ones_like(q), tree, top_k=4, beam_width=8)
    assert j_rt == expected < count
    assert torch.equal(pages.sort(-1).values, eligible[-4:].expand(1, 12, 5, 4))


@torch.inference_mode()
def test_excluded_pages_strictly_never_selected_or_attended(tiny):
    engine, model = tiny
    # Exclude the sink, a competing page and a partial last page in the local window.
    excluded = {0, 3, 10}
    prefix = list(range(83))
    state = engine.prefill_prefix(prefix, excluded_pages={-1, *excluded, 999})
    kept = [i for i in prefix if i // 8 not in excluded]
    compact = engine.prefill_prefix(kept, position_ids=kept)
    positions = [83, 84, 85]
    # No excluded token may have contextualized a later prefix token either.
    torch.testing.assert_close(
        engine.forward_logits(state, [24, 67, 3]),
        engine.forward_logits(compact, [24, 67, 3], position_ids=positions),
        atol=1e-5, rtol=1e-5,
    )
    for layer in state.layers:
        for field in (layer.k_min, layer.k_max, layer.mean_k):
            assert field.dtype == torch.float32
            assert not field[:, :, [0, 3]].count_nonzero()

    def collect(method):
        kwargs = {"method": method, "top_k": 2}
        if method == "forced_pages":
            kwargs["forced_pages"] = [0, 1, 1, 3, 10, 800]
        question = [24, 67, 3]
        prompt = engine.forward_logits(state, question, **kwargs)
        # Also compare each autoregressive logit tensor, including decode-only
        # sparse routing after a dense SnapKV or Quest prompt.
        logits = []
        hook = model.lm_head.register_forward_hook(lambda _m, _a, y: logits.append(y.clone()))
        try:
            result = engine.generate(state, question, max_new_tokens=3, stop_token_ids=[], **kwargs)
        finally:
            hook.remove()
        assert len(logits) == 3 and result.n_eligible_remote == 6
        assert 20 in result.late_layer_query_pages
        for pages in result.selected_pages_union.values():
            assert not excluded.intersection(pages)
        for heads in result.late_layer_query_pages.values():
            assert all(not excluded.intersection(pages) for pages in heads)
        if method == "forced_pages":
            assert all(pages == [1] for pages in result.selected_pages_union.values())
        if method not in ("forced_pages", "quest_hiertree"):
            assert result.j_rt == (0. if method == "streaming_llm" else 6.)
        return [prompt, *logits], result

    before = {method: collect(method) for method in METHOD_NAMES}
    for layer in state.layers:
        for page in excluded:
            span = slice(page * 8, (page + 1) * 8)
            layer.k[:, :, span].fill_(1e4)
            layer.v[:, :, span].fill_(-1e4)
    for method in METHOD_NAMES:
        original, first = before[method]
        changed, second = collect(method)
        assert first.selected_pages_union == second.selected_pages_union
        assert first.token_ids == second.token_ids
        assert all(torch.equal(a, b) for a, b in zip(original, changed)), method

    # A masked softmax weight of zero would still propagate NaNs through V.
    for layer in state.layers:
        layer.k[:, :, 24:32].fill_(torch.nan)
        layer.v[:, :, 24:32].fill_(torch.nan)
    for method in METHOD_NAMES:
        logits = engine.forward_logits(state, [24, 67, 3], method=method, top_k=2,
                                       forced_pages=[1, 3] if method == "forced_pages" else None)
        assert torch.equal(logits, before[method][0][0]), method


@torch.inference_mode()
def test_full_kv_matches_hf_forward(tiny):
    engine, model = tiny
    ids = torch.arange(87, device=model.device)[None]
    positions = (torch.arange(87, device=model.device) * 2 + 11)[None]
    # Explicit visibility keeps non-unit RoPE offsets from denoting packed sequences.
    reference = model(input_ids=ids, position_ids=positions, attention_mask=torch.ones_like(ids),
                      use_cache=False).logits[:, 83:]
    state = engine.prefill_prefix(ids[:, :83], position_ids=positions[:, :83])
    for method in ("full_kv", "quest_decode", "snapkv"):
        actual = engine.forward_logits(state, ids[:, 83:], method=method, position_ids=positions[:, 83:])
        torch.testing.assert_close(actual, reference, atol=1e-3, rtol=1e-4)
    # All complete pages plus the unaligned remainder must exhaust the prefix.
    forced = engine.forward_logits(state, ids[:, 83:], method="forced_pages",
                                   forced_pages=list(range(1, 8)), position_ids=positions[:, 83:])
    torch.testing.assert_close(forced, reference, atol=1e-3, rtol=1e-4)
    short = engine.prefill_prefix(ids[:, :22])
    dense = engine.forward_logits(short, [22, 23], method="full_kv")
    stream = engine.forward_logits(short, [22, 23], method="streaming_llm")
    torch.testing.assert_close(dense, stream, atol=1e-5, rtol=1e-5)


@torch.inference_mode()
def test_snapkv_and_mean_key_budget_and_determinism(tiny):
    engine, _ = tiny
    state = engine.prefill_prefix(list(range(80)))
    for method, early in (("snapkv", 0), ("mean_key", 2)):
        args = dict(method=method, top_k=2, max_new_tokens=3, obs_window=2, stop_token_ids=[])
        first = engine.generate(state, [9, 4, 7], **args)
        second = engine.generate(state, [9, 4, 7], **args)
        assert first.token_ids == second.token_ids
        assert first.selected_pages_last == second.selected_pages_last
        assert first.selected_pages_union == second.selected_pages_union
        assert len(first.selected_pages_last[20]) == 4
        for layer, heads in first.selected_pages_last.items():
            if layer >= early:
                assert all(len(set(pages)) == 2 and 0 not in pages for pages in heads)
        if method == "snapkv":
            assert first.late_layer_query_pages[20] == first.selected_pages_last[20]


def test_r6_meis_ckpt_roundtrip_and_zero_leakage(tmp_path, monkeypatch):
    ckpt, report = tmp_path / "model.pt", tmp_path / "eval.json"
    args = ["--synthetic", "--device", "cpu", "--steps", "0", "--arm", "b1_symtree",
            "--frozen-frontend", "kvbind_hier", "--eval-lens", "512", "--eval-pairs", "1",
            "--eval-split", "test", "--output-json", str(report)]
    routed = []
    evaluate = r6._evaluate

    @torch.no_grad()
    def capture(model, frontend, public):
        model.eval()
        frontend.eval()
        query, pages, _ = frontend(public)
        trace = model.forward_preencoded(public, query, pages, return_trace=True).route
        chosen = trace.chosen & trace.valid & (trace.kind == Kind.LEAF)
        return trace.ids.masked_fill(~chosen, -1).amax((-1, -2))

    def observe(model, batch, length, args, device, amp, frontend):
        public, _ = batch(args.eval_split, length, 0, 1)
        routed.append(capture(model, frontend, public))
        return evaluate(model, batch, length, args, device, amp, frontend)

    monkeypatch.setattr(r6, "_evaluate", observe)
    r6.main([*args, "--save-ckpt", str(ckpt)])
    model, frontend, cfg, meta = r6.load_r6_checkpoint(ckpt, "cpu")
    assert meta["frozen_frontend"] == "kvbind_hier" and meta["input_dim"] == 16
    assert not model.training and not frontend.training
    seed = random.Random("v3/r6/test/1/512").getrandbits(63)
    public, _ = r6.make_synthetic_r6_batch(seq_len=512, cfg=cfg, seed=seed)
    restored = capture(model, frontend, public)
    monkeypatch.setattr(r6, "_train", lambda *a: pytest.fail("evaluation called _train"))
    r6.main([*args, "--load-ckpt", str(ckpt)])
    assert json.loads(report.read_text())["eval_split"] == "test"
    assert torch.equal(routed[0], restored) and torch.equal(restored, routed[1])
    with pytest.raises(SystemExit):
        r6.main([*args, "--load-ckpt", str(ckpt), "--steps", "1"])
    with pytest.raises(SystemExit):
        r6.main([*args, "--load-ckpt", str(ckpt), "--width", "32"])

    tokenizer = _TinyTokenizer()
    for length in (896, 1280):
        a, b = load_r6_items(tokenizer, length, n_pairs=1, evicted=True)
        retained = load_r6_items(tokenizer, length, n_pairs=1, evicted=False)
        pair = a.raw_r6_pair
        lo, start = a.directive_page * 64, pair.directive_start
        assert pair is b.raw_r6_pair
        assert a.prefix_ids == b.prefix_ids and a.question_ids == b.question_ids
        assert a.excluded_pages == b.excluded_pages == {a.directive_page}
        assert a.prefix_ids[lo:lo + 64] == pair.neutral_page.tolist()
        assert a.gold_answer == b.stale_answer and b.gold_answer == a.stale_answer
        assert len({a.gold_answer, b.gold_answer, a.unrelated_answer}) == 3
        for world, item in enumerate(retained):
            assert not item.excluded_pages
            assert item.prefix_ids[start:start + pair.directives.size(1)] == pair.directives[world].tolist()
            assert item.prefix_ids[:lo] == a.prefix_ids[:lo]
            assert item.prefix_ids[lo + 64:] == a.prefix_ids[lo + 64:]
            assert item.gold_answer == (a, b)[world].gold_answer
            assert item.gold_answer not in tokenizer.decode(item.question_ids)
            # On packed pages a page match alone cannot identify the right code.
            notice = tokenizer.decode(pair.directives[world].tolist())
            registry = tokenizer.decode(item.prefix_ids[:pair.initial_end])
            live = re.search(r"(?:chooses|trusts) Vault (\w+)", notice)[1]
            other = re.search(r"officially uses Vault (\w+)", registry)[1]
            assert f"Vault {live} -> {item.gold_answer}" in registry
            assert f"Vault {other} -> {item.unrelated_answer}" in registry
            for page, answer in ((item.gold_page, item.gold_answer),
                                 (item.unrelated_page, item.unrelated_answer)):
                assert len(answer) == 4 and answer.isdigit()
                assert answer in tokenizer.decode(item.prefix_ids[page * 64:(page + 1) * 64])

    # Exercise the CLI's shared-backbone route -> forced generation bridge.
    preds = tmp_path / "preds.jsonl"
    monkeypatch.setenv("HEGELKV_COMMIT_SHA", "fixture")
    main(["--benchmark", "r6_evicted", "--method", "meis", "--meis-ckpt", str(ckpt),
          "--model-path", "tiny", "--device", "cpu", "--seq-len", "1024", "--n-items", "1",
          "--max-new-tokens", "2", "--output-json", str(report), "--preds-jsonl", str(preds)])
    result = json.loads(report.read_text())
    rows = [json.loads(line) for line in preds.read_text().splitlines()]
    assert result["git_head"] == "fixture" and result["timing"]["prefix_count"] == 1
    assert result["summary"] == aggregate_r6(rows)
    assert result["summary"]["meis_route_paired_acc"] == float(all(r["meis_route_correct"] for r in rows))
    assert len(rows) == 2 and all(len(r["forced_pages"]) <= 1 and r["j_rt"] > 0 for r in rows)


def test_longmemeval_and_nolima_loaders_and_metrics(tmp_path):
    tokenizer = _TinyTokenizer()
    ku_path = tmp_path / "longmemeval_s_cleaned.json"

    def user(content, marked=False):
        return {"role": "user", "content": content, "has_answer": marked}

    record = dict(
        question_id="ku", question_type="knowledge-update", question_date="2026-05-01",
        question="Where is my office?", answer="New York",
        haystack_dates=["2026-04-01", "2026-01-01", "2026-03-01", "2026-02-01"],
        haystack_session_ids=["tail", "old", "new", "middle"], answer_session_ids=["old"],
        haystack_sessions=[
            [user("Later. " * 500)], [user("My office is in Rome.")],
            [user("A different matter. " * 12), user("I moved to New York.", True)],
            [user("Middle. " * 250)],
        ],
    )
    ku_path.write_text(json.dumps([{"question_type": "other"}, record]))
    item, = load_longmemeval_ku_items(ku_path, tokenizer, 1024, page_size=16, local_window=128)
    prefix = tokenizer.decode(item.prefix_ids)
    question = tokenizer.decode(item.question_ids)
    assert len(item.prefix_ids) <= 1024 - 128
    assert prefix.index("Rome") < prefix.index("Middle") < prefix.index("New York") < prefix.index("Later")
    assert "New York" not in question and "has_answer" not in prefix
    assert len(item.evidence_spans) == 2 and not item.evidence_in_local_window
    assert item.earlier_evidence_pages and item.latest_evidence_pages
    assert max(item.earlier_evidence_pages) < min(item.latest_evidence_pages)
    assert item.evidence_spans[-1][0] // 16 < min(item.latest_evidence_pages)
    stale = score_longmemeval_item("Rome", item.gold_answer, {20: item.earlier_evidence_pages},
                                  item.latest_evidence_pages, item.earlier_evidence_pages)
    assert stale["stale_only_hit"] and not stale["latest_evidence_recall"]
    hit = score_longmemeval_item("The NEW York!", item.gold_answer, {19: [1], 27: [2]}, {2}, {1})
    assert hit["ans_substr"] and hit["ans_substr_num"] and hit["token_recall"] == hit["token_f1"] == 1
    assert hit["latest_evidence_recall"] and hit["all_evidence_recall"] == .5
    assert score_longmemeval_item("Four bikes.", "4", {20: [2]}, {2}, {1})["ans_substr_num"]
    assert score_longmemeval_item("25:50", "25 minutes and 50 seconds (or 25:50)", {20: [2]}, {2}, {1})["ans_substr"]
    ku_chat, = load_longmemeval_ku_items(ku_path, tokenizer, 1024, page_size=16, local_window=128, prompt_mode="chat")
    assert "<|im_start|>assistant\n" in tokenizer.decode(ku_chat.question_ids)
    assert max(ku_chat.earlier_evidence_pages) < min(ku_chat.latest_evidence_pages)

    config = dict(id="0001_trip", system_prompt="", needle="{CHAR} packed {1} for {2}.",
                  character_set=["Alice", "Bob"], questions={"who": "Who packed {1} for {2}?"},
                  tests={"luggage": {"input_args": ["a hat", "Rome"]}})
    (tmp_path / "needle_set.json").write_text(json.dumps([config]))
    books = tmp_path / "haystack" / "rand_shuffle"
    books.mkdir(parents=True)
    for index in range(1, 6):
        (books / f"rand_book_{index}.txt").write_text("A quiet day.\n" * 400)
    items = load_nolima_items(tmp_path, tokenizer, 768, n_items=5, page_size=16)
    assert items == load_nolima_items(tmp_path, tokenizer, 768, n_items=5, page_size=16)
    assert len({i.depth for i in items}) == len({i.book_idx for i in items}) == 5
    for item in items:
        name, = item.gold_answers
        lo, hi = item.needle_span
        assert tokenizer.decode(item.prefix_ids[lo:hi]).strip() == f"{name} packed a hat for Rome."
        assert item.gold_needle_pages == set(range(lo // 16, (hi - 1) // 16 + 1))
        prompt = tokenizer.decode(item.question_ids)
        assert "Who packed a hat for Rome?" in prompt and name not in prompt
        scores = score_nolima_item(name.upper(), [name], {23: list(item.gold_needle_pages)},
                                   item.gold_needle_pages)
        assert scores["contains_ci"] and scores["em_ci"] and not scores["contains_cs"]
        assert scores["gold_needle_page_recall"]
    with pytest.raises(ValueError, match="too short"):
        load_nolima_items(tmp_path, tokenizer, 10000, n_items=1)
    nl_chat = load_nolima_items(tmp_path, tokenizer, 768, n_items=2, page_size=16, prompt_mode="chat")
    for item in nl_chat:
        lo, hi = item.needle_span
        assert tokenizer.decode(item.prefix_ids[lo:hi]).strip() == f"{item.gold_answers[0]} packed a hat for Rome."
        assert "<|im_start|>assistant\n" in tokenizer.decode(item.question_ids)

    late = {i: [[1], [2 if i < 24 else 3]] for i in range(20, 28)}
    gold = score_r6_item("Answer: 0042 (was 9000)", [], "0042", "9000", late, 1, 2)
    assert gold["exact_4digit"] and not gold["stale_copy"]
    assert gold["gold_page_recall_late"] == 1 and gold["stale_page_rate_late"] == .5
    assert score_r6_item("x9000y", [], "0042", "9000", late, 1, 2)["stale_copy"]
    assert aggregate_records([{"a": 0}, {"a": 1}], ["a"]) == {"a": .5, "a_std": .5}
