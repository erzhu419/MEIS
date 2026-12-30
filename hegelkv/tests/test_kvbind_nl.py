"""Offline Route B contracts. KVBIND_NL_TEST_DEVICE=cuda opts into GPU router tests."""
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime
from itertools import combinations
import os
import re
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from hegelkv.sota_bench import diag_qwen3b_ceiling as diag
from hegelkv.sota_bench import kvbind_nl as nl
from hegelkv.sota_bench import open_domain_policy as public
from hegelkv.sota_bench import synth_nl_gen as synth
from hegelkv.sota_bench import train_eval_kvbind_nl as train_eval
from hegelkv.sota_bench.datasets import _HISTORY_CHAT, LongMemEvalItem, load_r6_items
from hegelkv.sota_bench.run_sota_eval import _TinyTokenizer
from hegelkv.sota_bench.sparse_qwen import SparseQwenEngine, _pool_units, prefix_digest
from hegelkv.sota_bench.train_eval_kvbind_nl import _tune_threshold, capture_public


_VARIANTS = ("wy_hier", "pairwise", "wy_current_only")
_ARMS = ("B_Snap", "B_Snap_R", "B_Tree")
_CPU = torch.device("cpu")
_ROUTER_DEVICE = torch.device(os.getenv("KVBIND_NL_TEST_DEVICE", "cpu"))


@pytest.fixture(autouse=True)
def _cpu_fixture():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(19)
            yield
    finally:
        torch.set_num_threads(threads)


def test_synth_nl_disjoint_splits_and_no_lme_leak():
    synth.assert_disjoint_splits()
    tokenizer = _TinyTokenizer()
    splits = ("train", "val", "test")
    pools = [synth.split_pools(split) for split in splits]
    for left, right in combinations(pools, 2):
        for key in ("domains", "topics", "slots", "templates", "values"):
            assert left[key] and right[key] and left[key].isdisjoint(right[key])

    # The sentinels run offline, even on machines with no benchmark corpora.
    assert {"[UPDATE]", "Vault", "Project X"} <= set(synth.FORBIDDEN_SENTINELS)
    stamp = r"\d{4}/\d\d/\d\d \([A-Za-z]+\) \d\d:\d\d"
    for split, pool in zip(splits, pools):
        rows = synth.generate_synth_episodes(tokenizer, split, 20, seed=9)
        assert rows == synth.generate_synth_episodes(tokenizer, split, 20, seed=9)
        assert Counter(row.role for row in rows) == {
            "current": 10, "previous": 3, "initial": 2, "compare": 3, "non_update": 2,
        }
        assert {"reaffirm", "diff_attr", "lookalike", "non_update"} <= {
            name for row in rows for name in row.hard_neg_types
        }
        for row in rows:
            assert row.split == split and row.domain in pool["domains"]
            assert row.role_id == {"current": 0, "non_update": 0, "previous": 1,
                                   "initial": 2, "compare": 3}[row.role]
            assert 0 <= row.n_updates <= 3
            assert row.is_update == (row.n_updates > 0) == (row.role != "non_update")
            prefix = tokenizer.decode(row.prefix_ids)
            question = tokenizer.decode(row.question_ids)
            assert prefix.startswith(_HISTORY_CHAT)
            assert not any(word.casefold() in (prefix + question).casefold()
                           for word in synth.FORBIDDEN_SENTINELS)
            sessions = re.findall(rf"\[Session ({stamp})\]\nUser: .+\nAssistant: .+\n\n", prefix)
            assert 6 <= len(sessions) <= 14
            asked = re.fullmatch(rf"\nQuestion \(as of ({stamp})\): .+\nProvide only the concise, "
                                 r"most up-to-date answer\.<\|im_end\|>\n<\|im_start\|>assistant\n",
                                 question)
            assert asked
            dates = [datetime.strptime(s[:10] + s[-6:], "%Y/%m/%d %H:%M")
                     for s in [*sessions, asked[1]]]
            assert dates == sorted(set(dates))

            # Reparse tokens independently to catch stale indices after shuffling.
            remote = max(0, len(row.prefix_ids) - 512) // 64
            units = public.parse_public_units(tokenizer, row.prefix_ids, 64, remote, range(1, remote))
            assert row.n_pages == remote
            assert row.eligible_page_ids == list(range(1, remote))
            assert row.unit_spans == [(u.lo, u.hi) for u in units]
            assert row.unit_session_idx == [u.session_idx for u in units]
            assert row.unit_can_write == [u.can_write for u in units]
            assert row.unit_page_weights == [u.page_weights for u in units]
            assert row.latest_unit_idx >= 0 and units[row.latest_unit_idx].can_write
            assert sum(row.is_overwrite_unit) == row.n_updates
            assert all(u < t and units[u].can_write and units[t].can_write and row.is_overwrite_unit[t]
                       for u, t in row.supersede_pairs)
            stale = {i for i, flag in enumerate(row.stale_unit_mask) if flag}
            assert stale == (set(row.superseded_unit_indices) if row.role == "current" else set())
            assert all(not (row.stale_unit_mask[i] or row.is_overwrite_unit[i])
                       for i, neg in enumerate(row.hard_negative_mask) if neg)
            if row.is_update:
                assert 0 <= row.init_unit_idx <= row.prev_unit_idx < row.latest_unit_idx
                assert row.superseded_unit_indices and row.supersede_pairs
            else:
                assert row.init_unit_idx == row.prev_unit_idx == -1
                assert not row.superseded_unit_indices and not row.supersede_pairs
            if row.role != "compare":
                target = {"initial": row.init_unit_idx, "previous": row.prev_unit_idx}.get(
                    row.role, row.latest_unit_idx)
                assert row.target_value in units[target].text
                assert set(row.target_pages) == set(units[target].page_weights)
            else:
                assert set(row.latest_pages) <= set(row.target_pages)

    low, high = synth.CACHE_SESSIONS
    for row in synth.iter_synth_episodes(tokenizer, "val", 8, min_sessions=low, max_sessions=high):
        assert len(row.prefix_ids) + len(row.question_ids) <= 4096
        assert len(row.eligible_page_ids) > 16


@torch.inference_mode()
def test_truncated_qwen_layer_drop_equivalence(tmp_path, monkeypatch):
    from transformers import Qwen2Config, Qwen2Model

    config = Qwen2Config(vocab_size=128, hidden_size=16, intermediate_size=32,
                         num_attention_heads=2, num_key_value_heads=1, num_hidden_layers=24,
                         use_cache=False, attn_implementation="sdpa")
    full = Qwen2Model(config).eval()
    full.save_pretrained(tmp_path)
    transfers = []
    original_to = Qwen2Model.to

    def record_layers(model, *args, **kwargs):
        transfers.append(len(model.layers))
        return original_to(model, *args, **kwargs)

    monkeypatch.setattr(Qwen2Model, "to", record_layers)
    short = nl.load_truncated_qwen_backbone(tmp_path, _CPU, max_layer=20, dtype=torch.float32)
    assert transfers and transfers[-1] == len(short.layers) == 21
    assert not short.training and not any(p.requires_grad for p in short.parameters())
    tokens = torch.arange(60).reshape(2, 30)
    spans = [(0, 2), (3, 17), (18, 18)]
    question = (18, 29)
    reference = full(tokens, use_cache=False, output_hidden_states=True).hidden_states
    raw = {12: [], 20: []}

    def collect(layer):
        def save(_block, _args, output):
            raw[layer].append(output[0] if isinstance(output, tuple) else output)
        return save

    handles = [short.layers[layer].register_forward_hook(collect(layer)) for layer in raw]
    try:
        got = nl.extract_l12_l20_features(short, tokens, spans, question_span=question)
    finally:
        for handle in handles:
            handle.remove()
    for layer, outputs in raw.items():
        assert [row.size(0) for row in outputs] == [1, 1]
        torch.testing.assert_close(torch.cat(outputs), reference[layer + 1], atol=1e-5, rtol=0)
    bounded = {}
    nl._bounded_encode(short, tokens[:1], 20, lambda i, h: bounded.update({i: h}))
    for layer in (12, 20):
        torch.testing.assert_close(bounded[layer], raw[layer][0], atol=1e-5, rtol=0)
    assert got["unit_valid"].tolist() == [[True, True, False]] * 2
    for i, row in enumerate(tokens):
        single = nl.extract_l12_l20_features(short, row[None], spans, question_span=question)
        untruncated = full(row[None], use_cache=False, output_hidden_states=True).hidden_states
        for layer in (12, 20):
            # HF tuple index zero is the embedding, so block i is tuple index i+1.
            h = reference[layer + 1][i:i + 1]
            assert torch.equal(raw[layer][i], untruncated[layer + 1])
            unit, _ = _pool_units(h, torch.tensor(spans), None)
            query, _ = _pool_units(h, torch.tensor([question]), None)
            for key, expected in ((f"unit_l{layer}", unit), (f"q_l{layer}", query[0])):
                assert got[key].dtype == torch.float32
                torch.testing.assert_close(got[key][i], expected, atol=1e-5, rtol=0)
                assert torch.equal(single[key], got[key][i])


def _inputs(device=_ROUTER_DEVICE):
    units = torch.randn(2, 5, 9, 16)
    queries = torch.randn(2, 5, 16)
    write = torch.tensor([[True, True, False, True, True, False, True, True, False]] * 5)
    pages = F.one_hot(torch.arange(9) % 6 + 1, num_classes=7).float().expand(5, -1, -1)
    return tuple(t.to(device) for t in (*units, *queries, write, pages))


@torch.inference_mode()
def test_kvbind_nl_causal_write_invariance():
    args = _inputs()
    end = 5  # Cut inside the second WY chunk.
    altered = [x.clone() for x in args]
    for x in altered[:2]:
        x[:, end:] = torch.randn_like(x[:, end:])
    altered[2].normal_()
    altered[3].normal_()
    altered[4][:, end:].logical_not_()
    altered[5].zero_()
    for variant in _VARIANTS:
        model = nl.KVBindNLRouter(16, 8, variant=variant, chunk_size=3).to(_ROUTER_DEVICE).eval()
        with patch.object(nl, "mode_w_chunk_wy", wraps=nl.mode_w_chunk_wy) as wy:
            a = model(*args, return_snapshots=True)
            b = model(*altered, return_snapshots=True)
            assert wy.called == (variant != "pairwise")
        for field in ("alpha_live", "alpha_init", "M_live", "M_init", "M_prev", "overwrite_logits"):
            torch.testing.assert_close(a[field][:, :end], b[field][:, :end], atol=1e-5, rtol=0)
        torch.testing.assert_close(a["supersede_logits"][:, :end, :end],
                                   b["supersede_logits"][:, :end, :end], atol=1e-5, rtol=0)
        assert bool(a["M_live"].count_nonzero()) == (variant != "pairwise")
        assert bool(a["M_init"].count_nonzero()) == (variant == "wy_hier")
        assert bool(a["M_prev"][:, :end].count_nonzero()) == (variant == "wy_hier")
        if variant == "wy_current_only":
            assert a["role_prob"].tolist() == [[1., 0., 0., 0.]] * 5
        write = args[4]
        valid_pairs = (write[:, :, None] & write[:, None, :]).triu(1)
        assert not a["supersede_prob"][~valid_pairs].count_nonzero()
        assert not a["alpha_live"][~write].count_nonzero()
        assert not a["alpha_init"][~write].count_nonzero()
        # A serial delta-rule reference checks the exclusive innovation, even
        # on closed gates and across chunk boundaries.
        x = nl._streams(*args[:2])
        keys, values = nl.signed_norm(model.key(x))[0], nl.signed_norm(model.value(x))[0]
        for shell in ("live", "init"):
            memory = torch.zeros_like(a["M_live"][:, 0])
            for t in range(keys.size(1)):
                k = keys[:, t]
                error = values[:, t] - (memory @ k[..., None]).squeeze(-1)
                if shell == "live":
                    torch.testing.assert_close(a["conflict_norm"][:, t], error.norm(dim=-1),
                                               atol=1e-5, rtol=0)
                memory += a["alpha_" + shell][:, t, None, None] * error[:, :, None] * k[:, None]
                torch.testing.assert_close(a["M_" + shell][:, t], memory, atol=1e-5, rtol=0)


@torch.inference_mode()
def test_kvbind_nl_annotation_permutation_invariance():
    @dataclass(frozen=True)
    class Annotated(public.PublicDocInput):
        gold_answer: str = ""
        latest_evidence_pages: tuple = ()
        earlier_evidence_pages: tuple = ()
        evidence_spans: tuple = ()

    engine = diag.load_reader("tiny", _CPU, page_size=8, local_window=8)
    tokenizer = engine.tokenizer
    prefix = tokenizer.encode("[Session 2025/01/02 (Thu) 09:10]\nUser: My pen uses green ink.\n"
                              "Assistant: Good choice.\n\n[Session 2025/01/03 (Fri) 10:20]\n"
                              "User: I switched my pen to blue ink.\nAssistant: Thanks for the news.\n\n")
    question = tokenizer.encode("\nQuestion: Which shade of ink do I use for my pen now?\nAnswer:")
    state, prompt, doc = capture_public(engine, prefix, question, top_k=3)
    assert isinstance(doc, public.PublicDocInput) and sum(u.can_write for u in doc.units) >= 2
    _, (lo, hi) = public.extract_raw_question(tokenizer, question)
    ref = nl.extract_l12_l20_features(engine.model.model, torch.tensor([prefix + question]),
                                      doc.unit_spans, question_span=(len(prefix) + lo, len(prefix) + hi))
    for field in ("unit_l12", "unit_l20", "q_l12", "q_l20"):
        torch.testing.assert_close(getattr(doc, field), ref[field], atol=1e-5, rtol=0)
    router = nl.KVBindNLRouter(doc.unit_l12.size(-1), 8).eval()
    annotated = Annotated(**vars(doc), gold_answer="blue", latest_evidence_pages=(3,),
                          earlier_evidence_pages=(1,), evidence_spans=((9, 16), (24, 26)))
    shuffled = replace(annotated, gold_answer="green", latest_evidence_pages=(1,),
                       earlier_evidence_pages=(3,), evidence_spans=((24, 26), (9, 16)))
    before = prefix_digest(state)
    clean = nl.route_public(router, doc)
    stock = engine.generate(state, question, method="snapkv", top_k=3, max_new_tokens=3)
    for arm in _ARMS:
        inactive = nl.modulate_pages(clean, prompt.raw_importance, doc.eligible_page_ids, 3,
                                     arm=arm, act_thresh=1.)
        row = diag.snap_rollout(engine, state, question, prompt, inactive.slates, max_new_tokens=3)
        assert inactive.noop and row["changed_slates"] == 0 and row["token_ids"] == stock.token_ids
    for item in (annotated, shuffled):
        result = nl.route_public(router, item)
        torch.testing.assert_close(result, clean, rtol=0, atol=0)
        for arm in _ARMS:
            args = prompt.raw_importance, doc.eligible_page_ids, doc.top_k
            a = nl.modulate_pages(clean, *args, arm=arm, act_thresh=0.)
            b = nl.modulate_pages(result, *args, arm=arm, act_thresh=0.)
            torch.testing.assert_close(a.slates, b.slates, rtol=0, atol=0)
    assert before == prefix_digest(state)

    # Both evaluators must use the same chronological oracle, independently of the learned role.
    item = LongMemEvalItem("ku", prefix, question, "blue", [(8, 16), (16, 24), (24, 32)],
                           {3}, {1, 2}, False)
    roles = {"ku": "previous"}
    args = SimpleNamespace(hard_evict=True, beta_stale=4., beta_boost=4., max_new_tokens=2)
    ablation = nl.KVBindNLRouter(doc.unit_l12.size(-1), 8, variant="wy_current_only").eval()
    ablation.role[-1].bias[2] = 100.
    block = train_eval._evaluate_item(engine, ablation, item, True, roles, 2, args)
    ceiling = {r["arm"]: r for r in diag._ku_rows(engine, state, item, args, roles)}
    for result in (block, ceiling):
        oracle = result["Orole_replay_k16"]
        assert oracle["evaluator_oracle"] and oracle["excluded"] == [1, 3]
        assert 2 in oracle["late_layer_union_pages"]
        assert result["Oold"]["oold_short_pool"] and result["Oold"]["excluded"] == [1, 2]
    for arm in _ARMS:
        assert block[arm]["role"] == block[arm]["effective_role"] == "current"
        assert block[arm]["aux_role"] == "initial"


def test_kvbind_nl_zero_gate_noop_and_budget():
    # All tied importances expose an accidental sort on the identity branch.
    eligible = torch.tensor([1, 2, 4, 5, 7, 8, 9, 10, 11])
    raw = {i: torch.ones(1, 3, 12) for i in range(2)}
    stock = {i: eligible[x.index_select(-1, eligible).topk(4).indices].unsqueeze(2)
             for i, x in raw.items()}
    stale = torch.zeros(1, 12)
    boost = torch.zeros_like(stale)
    boost[0, 11] = 1.
    out = dict(stale_prob_page=stale, boost_prob_page=boost)
    for arm in _ARMS:
        stale[0, 4] = 0.49
        off = nl.modulate_pages(out, raw, eligible.tolist(), 4, arm=arm, hard_evict=True)
        assert off.noop and not off.activated and off.excluded_pages == frozenset()
        for i in raw:
            assert not off.delta_scores[i].count_nonzero()
            assert torch.equal(off.slates[i], stock[i])
        stale[0, 4] = 0.5
        for hard in (False, True):
            on = nl.modulate_pages(out, raw, eligible.tolist(), 4, arm=arm, hard_evict=hard)
            assert on.activated and not on.noop
            assert on.excluded_pages == (frozenset({4}) if hard else frozenset())
            for i, pages in on.slates.items():
                assert pages.shape == (1, 3, 1, 4)
                assert on.delta_scores[i].count_nonzero()
                for head in pages[0, :, 0].tolist():
                    assert len(set(head)) == 4
                    assert set(head) <= set(eligible.tolist()) - on.excluded_pages
                assert torch.equal(raw[i], torch.ones_like(raw[i]))
    raw = {0: torch.arange(1., 13.).reshape(1, 1, 12)}
    snap, reranked, tree = [
        nl.modulate_pages(out, raw, eligible, 4, arm=arm, beta_stale=2., beta_boost=3.)
        for arm in _ARMS
    ]
    assert torch.equal(snap.delta_scores[0], -2. * stale[:, None])
    assert torch.equal(reranked.delta_scores[0], (3. * boost - 2. * stale)[:, None])
    assert not torch.equal(tree.delta_scores[0], reranked.delta_scores[0])

    # A higher-F1 threshold cannot bypass the non-update activation limit.
    scores = torch.tensor([.62, .51, .58, .40])
    labels = torch.tensor([True, True, True, False])
    best = _tune_threshold(scores, labels, ~labels, torch.tensor([.55, .20]))
    assert best["act_thresh"] == .6 and best["non_update_fp_rate"] == 0.
    fallback = _tune_threshold(scores, labels, ~labels, torch.tensor([.90, .77, .79]))
    assert fallback["threshold_fallback"] and fallback["non_update_fp_rate"] == pytest.approx(1 / 3)
    # Ordinary negatives break F1 ties even when every hard negative is classified correctly.
    tied = _tune_threshold(torch.tensor([.58, .64, .1]), torch.zeros(3, dtype=torch.bool),
                           torch.tensor([False, False, True]), torch.tensor([0.]))
    assert tied["act_thresh"] == .7


@torch.inference_mode()
def test_validation_page_gate_negatives_and_effective_role():
    # Every writable unit followed by another write scores above the entire threshold grid.
    router = nl.KVBindNLRouter(4, 4, variant="wy_current_only")
    for param in router.parameters():
        param.zero_()
    router.relevance[-1].bias.fill_(10.)
    router.pair_out.bias.fill_(10.)
    router.role[-1].bias[1] = 10.  # Auxiliary classifier predicts previous.
    blank = torch.zeros(5, dtype=torch.bool)
    row = dict(unit_l12=torch.zeros(5, 4), unit_l20=torch.zeros(5, 4),
               q_l12=torch.zeros(4), q_l20=torch.zeros(4),
               unit_valid=torch.tensor([True, True, True, False, True]),
               can_write=torch.tensor([True, True, False, True, True]),
               is_update=False, role_id=0, supersede_pairs=[], stale_unit_mask=blank,
               is_overwrite_unit=blank, hard_negative_mask=blank,
               page_weights=nl.dense_page_weights([{}, {2: 1.}, {3: 1.}, {}, {1: 1.}], 4),
               eligible_page_ids=[1, 3], latest_pages=[1], target_pages=[1])
    metrics = train_eval._validate(router, [row], _CPU, batch_size=1, k=2)
    threshold = metrics["act_thresh"]
    inputs, _ = train_eval._collate([row], _CPU)
    out = router(**inputs)
    assert out["stale_prob"].max() > threshold and out["stale_prob_page"].max() == 0.
    assert metrics["val_noop_exact_rate"] == 1. and metrics["val_unit_noop_rate"] == 0.
    assert metrics["non_update_fp_rate"] == 0. and metrics["val_n_eligible_gt_k"] == 0
    assert metrics["val_page_latest_recall_at_k_nontrivial"] is None
    assert metrics["val_page_role_recall_at_k_nontrivial"] is None
    raw = {0: torch.arange(4.).view(1, 1, 4)}
    for arm in _ARMS:
        mod = nl.modulate_pages(out, raw, row["eligible_page_ids"], 2, arm=arm,
                                act_thresh=threshold, hard_evict=True)
        assert mod.noop and not mod.activated and not mod.excluded_pages
        assert not mod.delta_scores[0].count_nonzero() and mod.slates[0].flatten().tolist() == [3, 1]

    # One positive, one ordinary false positive and a correctly rejected hard negative.
    update = dict(row, is_update=True, eligible_page_ids=[1, 2, 3],
                  stale_unit_mask=torch.tensor([True, False, False, False, False]),
                  hard_negative_mask=torch.tensor([False, False, False, False, True]),
                  page_weights=nl.dense_page_weights([{1: 1.}, {2: 1.}, {}, {}, {1: .9, 3: .1}], 4),
                  latest_pages=[1, 3], target_pages=[1, 3])
    mixed = train_eval._validate(router, [row, update], _CPU, batch_size=2, k=2)
    assert mixed["val_stale_fp_rate"] == pytest.approx(3 / 5)
    assert mixed["val_hard_negative_fp_rate"] == pytest.approx(2 / 4)
    assert mixed["val_n_eligible_gt_k"] == 1
    for name in ("latest", "role"):
        assert mixed[f"val_page_{name}_recall_at_k"] == .75
        assert mixed[f"val_page_{name}_recall_at_k_nontrivial"] == .5
    historical = dict(update, role_id=1, stale_unit_mask=blank)
    hist = train_eval._validate(router, [historical], _CPU, batch_size=1, k=2)
    assert hist["val_stale_fp_rate"] == pytest.approx(2 / 3)
    assert hist["val_hard_negative_fp_rate"] == 0.
    assert hist["val_role_acc"] == hist["aux_role_acc"] == 1. and hist["effective_role_acc"] == 0.
    assert hist["val_selection_score"] == pytest.approx(.5 - 2 / 3)


@pytest.mark.parametrize("cpu_bf16", [False, True])
def test_kvbind_nl_grad_checkpoint_false_backward(cpu_bf16):
    device = _CPU if cpu_bf16 else _ROUTER_DEVICE
    args = _inputs(device)
    role = torch.tensor([0, 1, 2, 3, 0])
    updated = torch.tensor([True, True, True, True, False])
    pairs = torch.zeros(5, 9, 9, dtype=torch.bool)
    pairs[updated, 0, 3] = pairs[updated, 3, 7] = True
    target = F.one_hot(torch.tensor([2, 4, 1, 1, 2]), 7).bool()
    target[3, 2] = True
    labels = dict(stale_unit_mask=pairs.any(2) & (role == 0)[:, None],
                  is_overwrite_unit=pairs.any(1), supersede=pairs, role_id=role,
                  is_update=updated, latest_pages=args[5][:, 7].bool(), target_pages=target)
    labels = {k: t.to(device) for k, t in labels.items()}
    for variant in _VARIANTS:
        model = nl.KVBindNLRouter(16, 8, variant=variant, chunk_size=3).to(device)
        assert model.grad_checkpoint is False
        memories = []
        write = nl.mode_w_chunk_wy

        def track_writes(*a, **kw):
            memory = write(*a, **kw)
            memory.retain_grad()
            memories.append(memory)
            return memory

        with patch.object(nl, "mode_w_chunk_wy", side_effect=track_writes):
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=cpu_bf16):
                outputs = model(*args)
                loss, metrics = nl.compute_kvbind_nl_loss(outputs, labels)
            assert torch.isfinite(loss) and all(torch.isfinite(torch.as_tensor(v)) for v in metrics.values())
            loss.backward()
        assert bool(memories) == (variant != "pairwise")
        if memories:
            assert any(m.grad is not None and m.grad.isfinite().all() and m.grad.count_nonzero()
                       for m in memories)
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None and param.grad.isfinite().all(), (variant, name)
                assert param.grad.count_nonzero(), (variant, name)


def test_exact_mcnemar_in_both_paired_summaries():
    def row(hit):
        scores = dict(ans_substr_num=hit, ans_substr=hit, token_f1=hit, token_recall=hit)
        return dict(scores=scores, evaluator_oracle=False, changed_slate_vs_S_frac=0.)

    blocks = [dict(S=row(0), full_kv=row(1)) for _ in range(6)] + [dict(S=row(1), full_kv=row(0))]
    summary = train_eval._summarize_blocks(blocks, ku=True)
    ceiling = diag._ku_summary({arm: [b[arm] for b in blocks] for arm in blocks[0]})
    # Six fixes and one loss give two binomial tails of (1 + 7) / 128 each.
    expected = dict(Fix=6, Loss=1, Net=5, mcnemar_p=.125)
    assert ceiling["full_kv"]["vs_S"] == expected
    assert all(summary["full_kv"][key] == value for key, value in expected.items())
    assert ceiling["S"]["vs_full_kv"]["mcnemar_p"] == .125
    assert summary["S"]["mcnemar_p"] == 1.
    assert diag.paired_changes([1] * 5, [0] * 5)["mcnemar_p"] == 1 / 16


def test_oracle_chronology_and_short_pool():
    state = SimpleNamespace(page_size=64, eligible_page_ids=torch.arange(1, 22))
    raw = torch.arange(22.).reshape(1, 1, 22)
    stock = raw.topk(16).indices.unsqueeze(2)
    prompt = SimpleNamespace(raw_importance={0: raw}, stock_static_pages={0: stock})
    # The sink, duplicate span and out-of-order input must leave exactly three evidence sessions.
    item = LongMemEvalItem("ku", [], [], "", [(192, 256), (64, 128), (0, 64), (128, 192), (64, 128)],
                           {3}, {1, 2}, False)
    for role, target in (("current", {3}), ("previous", {2}), ("initial", {1}), ("compare", {1, 2, 3})):
        slates, detail = diag.oracle_for_item(prompt, state, item, "Orole_replay_k16", role)
        pages = slates[0].flatten().tolist()
        assert len(set(pages)) == len(pages) == 16
        assert set(pages) & {1, 2, 3} == target
        assert set(detail["excluded"]) == {1, 2, 3} - target
        assert pages[len(target):] == list(range(21, 21 - (16 - len(target)), -1))
    single = replace(item, evidence_spans=[(64, 128)])
    slates, _ = diag.oracle_for_item(prompt, state, single, "Orole_replay_k16", "previous")
    assert torch.equal(slates[0], stock)
    short = replace(item, earlier_evidence_pages=set(range(1, 12)) - {3})
    slates, detail = diag.oracle_for_item(prompt, state, short, "Oold", "current")
    assert detail["oold_short_pool"] and detail["k_eff"] == 11
    assert slates[0].flatten().tolist() == [*range(21, 11, -1), 3]


@torch.inference_mode()
def test_diag_qwen3b_ceiling_tiny_helpers():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    assert diag.late_start(36) == 26 and diag.late_start(28) == 20
    config = Qwen2Config(vocab_size=256, hidden_size=32, intermediate_size=48,
                         num_attention_heads=16, num_key_value_heads=2, num_hidden_layers=36,
                         use_cache=False, attn_implementation="sdpa", eos_token_id=0)
    engine = SparseQwenEngine(Qwen2ForCausalLM(config), _TinyTokenizer(), page_size=8, local_window=8)
    prefix = list(range(113))
    state = diag.prefill_prefix(engine, prefix, excluded_pages={3}, prefill_chunk=17, chunk_size=11)
    stock = engine.prefill_prefix(prefix, excluded_pages={3})
    assert torch.equal(state.eligible_page_ids, stock.eligible_page_ids)
    assert len(state.layers) == len(stock.layers)
    for a, b in zip(state.layers, stock.layers):
        for key in ("k", "v", "k_min", "k_max", "mean_k"):
            torch.testing.assert_close(getattr(a, key), getattr(b, key), atol=1e-5, rtol=1e-5)
    before = prefix_digest(state)
    question = [22, 33, 44, 55]
    prompt = engine.capture_question_pass(state, question, top_k=4)
    scores = engine.forward_logits(state, question)
    torch.testing.assert_close(scores, engine.forward_logits(stock, question), atol=1e-5, rtol=1e-5)
    allowed = state.eligible_page_ids
    latest, earlier = {1}, {2, 5}
    # Change only head 15 in the final layer to catch hard-coded 1.5B telemetry.
    edited = {i: pages.clone() for i, pages in prompt.stock_static_pages.items()}
    last = edited[35][0, 15, 0]
    last[0] = min(set(allowed.tolist()) - set(last.tolist()))
    event = diag.snap_rollout(engine, state, question, prompt, edited, max_new_tokens=1)
    assert event["changed_slate_vs_S_frac"] == pytest.approx(1 / (10 * 16))
    for role in ("current", "previous", "initial", "compare"):
        slates = diag.oracle_slates(prompt.raw_importance, allowed, latest, earlier, role, top_k=4)
        assert set(slates) == set(range(len(state.layers)))
        for pages in slates.values():
            assert pages.shape == (1, engine.heads, 1, 4)
            for head in pages[0, :, 0].tolist():
                assert len(set(head)) == 4 and set(head) <= set(allowed.tolist())
                if role == "compare":
                    assert (latest | earlier) <= set(head)
                else:
                    assert set(head).isdisjoint(earlier if role == "current" else latest)
        row = diag.snap_rollout(engine, state, question, prompt, slates, replay=True, max_new_tokens=2)
        assert row["token_ids"] and before == prefix_digest(state)

    almost_all = SimpleNamespace(earlier_evidence_pages=set(allowed.tolist()) - {1})
    slates, meta = diag.oracle_for_item(prompt, state, almost_all, "Oold", "current", 4)
    short = diag.snap_rollout(engine, state, question, prompt, slates, max_new_tokens=2,
                              expected_k=meta["k_eff"])
    assert short["late_layer_union_pages"] == [1] and short["changed_slate_vs_S_frac"] == 1.

    # Replay is allowed only for the same physical history and question.
    item = load_r6_items(_TinyTokenizer(), 896, n_pairs=1, evicted=True)[0]
    routes = diag._route_index([
        dict(arm="b1_symtree", benchmark="r6_evicted", length=896, pair_id=item.pair_id,
             world=item.world, seed=seed, selected_page=seed, **diag._digests(item))
        for seed in (1, 2, 3)
    ])
    assert diag._matched_pages(routes, "r6_evicted", 896, item) == {1: 1, 2: 2, 3: 3}
    for field in ("prefix", "question"):
        ids = getattr(item, field + "_ids").copy()
        ids[-1] += 1
        tampered = replace(item, **{field + "_ids": ids})
        with pytest.raises(ValueError, match=field + "_sha256"):
            diag._matched_pages(routes, "r6_evicted", 896, tampered)


@torch.inference_mode()
def test_reader_rejects_nonfinite_prompt_and_decode_logits():
    engine = diag.load_reader("tiny", _CPU, page_size=8, local_window=8)
    state = engine.prefill_prefix(list(range(64)))
    item = SimpleNamespace(question_ids=[22, 33])
    prompt = engine.capture_question_pass(state, item.question_ids, top_k=2)
    good = torch.tensor([[[0., 1.]]])
    bad = torch.tensor([[[float("nan"), 1.]]])
    for method in ("full_kv", "quest_hiertree", "forced_pages"):
        for steps in ([bad], [good, bad]):
            with patch.object(engine, "_forward", side_effect=steps), pytest.raises(
                    ValueError, match="^non-finite logits$"):
                diag._generate(engine, state, item, method=method, max_new_tokens=2,
                               forced_pages=[1] if method == "forced_pages" else None)
    for replay in (False, True):
        for steps in ([bad], [good, torch.full_like(good, torch.inf)]):
            seeded = replace(prompt, base_logits=steps[0])
            with patch.object(engine, "_forward", side_effect=steps if replay else steps[1:]), pytest.raises(
                    ValueError, match="^non-finite logits$"):
                diag.snap_rollout(engine, state, item.question_ids, seeded, prompt.stock_static_pages,
                                  replay=replay, max_new_tokens=2)
