"""Deterministic T5 invariants on the offline, random-weight 28-block reader."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from hegelkv.sota_bench import aggregate_t5_matrix as aggregate
from hegelkv.sota_bench import open_domain_policy as policy
from hegelkv.sota_bench.datasets import LongMemEvalItem, load_r6_items
from hegelkv.sota_bench.replay_engine import _event, _evidence, run_shared_prefix_item
from hegelkv.sota_bench.run_sota_eval import _load_model, _TinyTokenizer
from hegelkv.sota_bench.run_t5_matrix import _control_pair, r6_state_route
from hegelkv.sota_bench.sparse_qwen import (
    SparseQwenEngine, _Online, _online_attention, prefix_digest,
)


_PUBLIC = ("S", "A", "D", "R0", "RC", "RD", "RX", "Q", "QD")
_ALL = (*_PUBLIC, "Oold", "Onear", "Orand")
_SUFFIX = "for the apartment with a private garden and balcony"
_QUESTION = f"What is my monthly rent now {_SUFFIX}?"


def test_nested_timestamp_question_span_and_role():
    tokenizer = _TinyTokenizer()
    for question, role in (("What is my rent now?", "current"),
                           ("What was my rent before?", "previous"),
                           ("What did I originally pay?", "initial")):
        wrapper = "\nQuestion (as of 2023/04/10 (Mon) 23:07): "
        ids = tokenizer.encode(wrapper + question +
                               "\nProvide only the concise, most up-to-date answer.<|im_end|>")
        raw, (lo, hi) = policy.extract_raw_question(tokenizer, ids)
        assert raw == question and "as of 2023" not in raw
        assert tokenizer.decode(ids[lo:hi]).strip() == question
        assert tokenizer.decode(ids[:lo]).rstrip() == wrapper.rstrip()
        assert policy.classify_temporal_role(raw) == role


def test_future_dialogue_marker_preserves_prose_write():
    tokenizer = _TinyTokenizer()

    def first_record(future):
        ids = tokenizer.encode("My rent is $100.\n\n" + future)
        remote = len(ids) // 4
        eligible = list(range(1, remote))
        units = policy.parse_public_units(tokenizer, ids, 4, remote, eligible)
        assert len(units) == 2
        first = units[0]
        assert first.can_write and first.text == "My rent is $100."
        assert tokenizer.decode(ids[first.lo:first.hi]) == first.text
        doc = policy.PublicDocInput(
            ids, [], 4, 0, 1, remote, eligible, 16, units=units,
            unit_l12=torch.ones(len(units), 4), q_l12=torch.ones(4),
            raw_question="What is my rent now?",
        )
        trace = []
        policy.detect_revision(doc, trace=trace)
        assert trace[0]["initial"] == trace[0]["latest"] == 0
        return first, policy.extract_slot_value(first.text), trace[0]

    # PublicUnit equality includes the physical span, session, turn and page weights.
    assert first_record("Note: I moved.") == first_record("User: I moved.")


def test_multiversion_historical_metrics_are_undefined():
    # Three disjoint sessions A, B, C. Only B is selected. The remaining
    # softmax mass is in the sink, outside the evidence sets.
    state = SimpleNamespace(page_size=8, prefix_len=40, n_remote=5,
                            eligible_page_ids=torch.arange(1, 5))
    item = LongMemEvalItem("abc", list(range(40)), [], "A", [(8, 16), (16, 24), (24, 32)],
                           {3}, {1, 2}, False)
    evidence = _evidence(item, True, state)
    assert evidence.n_evidence_sessions == 3
    weights = torch.zeros(40)
    weights[0], weights[16] = .2, .8
    masks = (*evidence.masks, *evidence.span_masks)
    names = ("m_latest", "m_earlier", "m_span_latest", "m_span_earlier")
    head_mass = {name: weights[mask].sum().expand(12) for name, mask in zip(names, masks)}
    head_mass["m_remote"] = weights[8:].sum().expand(12)
    run = SimpleNamespace(state=state, top_k=1, mass={i: head_mass for i in range(20, 28)})
    slates = {i: [[2]] * 12 for i in run.mass}
    current = _event(run, slates, slates, evidence, "current")
    assert current["attn_margin_current"] == pytest.approx(-.8)
    assert current["attn_mass_earlier"] == pytest.approx(.8)
    assert current["slate_recall_earlier"] == .5
    assert current["n_heads"] == 96
    assert current["changed_slate_vs_S_frac"] == 0
    for role in ("initial", "previous"):
        event = _event(run, slates, slates, evidence, role)
        for field in ("attn_margin_role", "attn_mass_role", "slate_recall_role", "slate_cap_recall_role"):
            assert event[field] is None
        # Relabeling an initially current row must obey the same version limit.
        row = dict(n_evidence_sessions=3, telemetry={"t0": current.copy()})
        data = {(aggregate.KU, length): {"abc": {"S": row}} for length in (8192, 16384)}
        path = Mock()
        path.read_text.return_value = '{"abc": "' + role + '"}'
        aggregate._assign_roles(data, path)
        assert row["telemetry"]["t0"] == event
        reads = aggregate._reads([row], "t0")
        assert reads["n_undefined_role_margin"] == 1
        assert reads["attn_margin_role"] is None
        assert reads["attn_margin_current"] == pytest.approx(-.8)
        # A single historical version remains identifiable.
        pair = replace(item, evidence_spans=item.evidence_spans[1:], earlier_evidence_pages={2})
        exact = _event(run, slates, slates, _evidence(pair, True, state), role)
        assert exact["attn_margin_role"] == pytest.approx(.8)
        assert exact["slate_recall_role"] == 1


def test_temporal_attribution_requires_independent_roles_and_ten_defined_pairs():
    # Every numerical threshold passes, so only role provenance and the
    # intersection of defined RD/R0 reads can block the mechanism claim.
    contrasts = {key: dict(net=4, delta_f1=0.) for key in (
        "RD-S", "RD-Q", "RD-R0", "RD-RC", "RD-RX", "Oold-S", "Onear-S",
        "Onear-Orand", "R0-S", "RC-S", "RX-S")}
    panel = dict(contrasts=contrasts, arms={"RD": {"activation_rate": 1.}},
                 roles=dict(historical_compare=dict(n=1, contrasts=contrasts), compare=dict(n=0)))
    negative = dict(contrasts={"RD-S": {"zero_observed_collateral": True}})

    def arm(margin):
        return dict(role="current", replayed=True, telemetry={
            "t0": dict(attn_margin_current=margin, attn_mass_role=.1, slate_cap_recall_role=.1),
            "t1_aligned": dict(slate_recall_role=.1, same_head_dual_coverage=.1),
        })

    def decide(defined, independent):
        items = []
        for i in range(10):
            left, right = .05, 0.
            if i >= defined:
                if i % 2:
                    left = None
                else:
                    right = None
            items.append(dict(S=arm(0.), RD=arm(left), R0=arm(right), Onear=arm(.1), D=arm(0.)))
        return aggregate._decision(panel, panel, [negative, negative], items,
                                   independent_roles=independent)

    sparse = decide(1, True)
    assert sparse["evidence"]["current_activated"] == 10
    assert sparse["evidence"]["n_defined_current_margins"] == 1
    assert sparse["gates"]["mechanism_underpowered"]
    assert not sparse["gates"]["temporal_attribution"]
    assert not decide(9, True)["gates"]["temporal_attribution"]
    provisional = decide(10, False)
    assert provisional["provisional_detector_roles"]
    assert provisional["evidence"]["n_defined_current_margins"] == 10
    assert not provisional["gates"]["mechanism_underpowered"]
    assert not provisional["gates"]["temporal_attribution"]
    assert provisional["gates"]["temporal_attribution_reason"] == "missing_independent_roles_json"
    assert decide(10, True)["gates"]["temporal_attribution"]


def test_failed_r6_reports_block_validity():
    b1 = dict(arm="b1_symtree", parity_bound_ok=True, code_score_mismatch_worlds=[])
    parity = dict(mode="r6_parity", passed=True, rows=[b1])
    neutral = dict(arm="neutral_notice", follows_notice_rate=1, paired_route=0, paired_generation=0)
    control = dict(mode="r6_state_control", passed=True, rows=[neutral])
    for report in (parity, control):
        aggregate._require_r6_success(report)
        with pytest.raises(ValueError, match="did not pass"):
            aggregate._require_r6_success(dict(report, passed=False))
    for error in (dict(parity_bound_ok=False), dict(code_score_mismatch_worlds=[{"world": 0}])):
        with pytest.raises(ValueError):
            aggregate._require_r6_success(dict(parity, rows=[dict(b1, **error)]))
    with pytest.raises(ValueError):
        aggregate._require_r6_success(dict(control, rows=[dict(neutral, paired_generation=1)]))


def _reader(amp):
    torch.manual_seed(73)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, model = _load_model("tiny", device, amp)
    # Exercise the natural second read even if a random logit selects token 0.
    model.generation_config.eos_token_id = []
    return SparseQwenEngine(model, tokenizer, page_size=8, local_window=16)


@pytest.fixture(scope="module")
def engine():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield _reader("none")
    finally:
        torch.set_num_threads(previous)


def _item(tokenizer, *, active=True):
    ids, sessions, pages = [], [], []
    for n, amount in enumerate(("$100", "now $200"), 1):
        start = len(ids)
        ids.extend(tokenizer.encode(f"[Session 2026-0{n}-01]\n"))
        lo = len(ids)
        role = "User" if n == 1 or active else "Assistant"
        ids.extend(tokenizer.encode(f"{role}: My monthly rent is {amount} {_SUFFIX}.\n"))
        pages.append(set(range(lo // 8, (len(ids) - 1) // 8 + 1)))
        ids.extend(tokenizer.encode("Assistant: " + "A map rests on the shelf. " * 12 + "\n\n"))
        sessions.append((start, len(ids)))
    question = tokenizer.encode(
        f"\nQuestion (as of 2026-04-01): {_QUESTION}\n"
        "Provide only the concise, most up-to-date answer.<|im_end|>\n<|im_start|>assistant\n"
    )
    return LongMemEvalItem("public-fixture", ids, question, "$200", sessions, pages[1], pages[0], False)


def _run(engine, item, arms):
    return run_shared_prefix_item(engine, item, benchmark="longmemeval_ku", arms=arms,
                                  top_k=16, max_new_tokens=3)


@pytest.fixture(scope="module")
def active(engine):
    """Keep one independent digest of the actual state supplied to every arm."""
    item = _item(engine.tokenizer)
    prefill = engine.prefill_prefix
    seen = []

    def remember(*args, **kwargs):
        state = prefill(*args, **kwargs)
        seen.append((state, prefix_digest(state)))
        return state

    with patch.object(engine, "prefill_prefix", remember), patch.object(
            engine, "capture_question_pass", wraps=engine.capture_question_pass) as capture:
        rows = _run(engine, item, _ALL)
        assert capture.call_count == 1
    assert set(rows) == set(_ALL) and len(seen) == 1
    return item, rows, *seen[0]


def test_annotation_permutation_invariance(engine, active):
    item, original, state, _ = active
    changed = replace(item, question_id="unrelated", gold_answer="unrelated",
                      evidence_spans=[(3, 8)], latest_evidence_pages=item.earlier_evidence_pages,
                      earlier_evidence_pages=item.latest_evidence_pages, evidence_in_local_window=True)
    prefill = engine.prefill_prefix

    def compare_features(*args, **kwargs):
        current = prefill(*args, **kwargs)
        for field in ("unit_l12", "unit_l20", "unit_valid"):
            assert torch.equal(getattr(state, field), getattr(current, field))
        return current

    with patch.object(engine, "prefill_prefix", compare_features):
        rows = _run(engine, changed, tuple(reversed(_PUBLIC)))
    for arm in _PUBLIC:
        for field in ("detection", "slates", "slates_t1", "slates_t1_aligned", "token_ids",
                      "hash_before"):
            assert original[arm][field] == rows[arm][field], (arm, field)
    # The evaluation masks actually moved, even though the routing did not.
    before = original["S"]["telemetry"]["t0"]
    after = rows["S"]["telemetry"]["t0"]
    assert before["attn_mass_latest"] == after["attn_mass_earlier"] > 0
    assert before["attn_mass_earlier"] == after["attn_mass_latest"] > 0


def test_prefix_kv_digest_immutability(active):
    _, rows, state, initial = active
    assert len(initial) == 64 and initial == prefix_digest(state)
    for arm in _ALL:
        assert rows[arm]["hash_before"] == initial == rows[arm]["hash_after"]
    # Ensure the digest is sensitive to even a single byte of a bound.
    clone = replace(state.layers[0], k_min=state.layers[0].k_min.contiguous().clone())
    clone.k_min.view(torch.uint8).flatten()[0] ^= 1
    assert prefix_digest(replace(state, layers=[clone, *state.layers[1:]])) != initial


def test_prefix_digest_covers_quest_tree_and_unit_features(active):
    state = replace(active[2], layers=active[2].layers[:1])
    initial = prefix_digest(state)
    layer, = state.layers
    tree = layer.tree
    assert len(tree.levels) > 1

    def flip_byte(tensor):
        copy = tensor.contiguous().clone()
        copy.view(torch.uint8).flatten()[0] ^= 1
        return copy

    def check_tree(changed):
        assert prefix_digest(replace(state, layers=[replace(layer, tree=changed)])) != initial

    # The original tree page IDs may alias the eligibility map. Replace
    # only the tree's copy so coverage of the map cannot hide a missing hash.
    check_tree(replace(tree, page_ids=flip_byte(tree.page_ids)))
    for i, level in enumerate(tree.levels):
        for field in ("k_min", "k_max"):
            levels = tree.levels.copy()
            levels[i] = replace(level, **{field: flip_byte(getattr(level, field))})
            check_tree(replace(tree, levels=levels))
    for field in ("unit_l12", "unit_l20", "unit_valid"):
        assert prefix_digest(replace(state, **{field: flip_byte(getattr(state, field))})) != initial
    assert prefix_digest(state) == initial


def test_oold_short_pool_caps_only_the_oracle(engine):
    # Three eligible pages. The second case leaves only the sink and local KV.
    item = _item(engine.tokenizer)
    for remaining in (1, 0):
        latest = 4 - remaining
        cut = latest * 8
        short = replace(item, prefix_ids=item.prefix_ids[:48],
                        evidence_spans=[(8, cut), (cut, cut + 8)],
                        earlier_evidence_pages=set(range(1, latest)), latest_evidence_pages={latest})
        rows = _run(engine, short, ("Oold", "S"))
        oracle, stock = rows["Oold"], rows["S"]
        assert stock["k_eff"] == 3 and not stock["oold_short_pool"]
        assert oracle["oold_short_pool"] and oracle["k_eff"] == remaining
        for heads in oracle["slates"].values():
            assert all(head == ([3] if remaining else []) for head in heads)
        for time in ("t0", "t1", "t1_aligned"):
            event = oracle["telemetry"][time]
            assert event["changed_slate_vs_S_frac"] == 1
            if not remaining and time != "t0":
                assert event["attn_mass_remote"] == 0


def _document(engine, item):
    ids = item.prefix_ids
    remote = (len(ids) - engine.local_window) // engine.page_size
    eligible = list(range(engine.sink_pages, remote))
    units = policy.parse_public_units(engine.tokenizer, ids, engine.page_size, remote, eligible)
    spans = [(u.lo, u.hi) for u in units]
    state = engine.prefill_prefix(ids, capture_unit_spans=spans)
    raw, span = policy.extract_raw_question(engine.tokenizer, item.question_ids)
    assert raw == _QUESTION and engine.tokenizer.decode(item.question_ids[slice(*span)]).strip() == raw
    prompt = engine.capture_question_pass(state, item.question_ids, q_content_span=span)
    return policy.PublicDocInput(
        ids, item.question_ids, engine.page_size, engine.local_window, engine.sink_pages,
        remote, eligible, 16, units=units, unit_spans=spans, unit_l12=state.unit_l12,
        unit_l20=state.unit_l20, unit_valid=state.unit_valid, raw_question=raw,
        q_l12=prompt.q_l12, q_l20=prompt.q_l20,
    )


def test_causal_write_invariance(engine, active):
    item = active[0]

    def history(suffix):
        tail = engine.tokenizer.encode(f"[Session 2026-03-01]\nUser: My {suffix}.\n")
        doc = _document(engine, replace(item, prefix_ids=item.prefix_ids + tail))
        trace = []
        policy.detect_revision(doc, trace=trace)
        return doc, trace

    a, left = history("monthly rent is now $300 for the apartment")
    b, right = history("weekly cost is now $900 for the warehouse")
    assert len(a.prefix_ids) == len(b.prefix_ids)
    assert a.units[:-1] == b.units[:-1] and a.units[-1] != b.units[-1]
    for x, y in ((a.unit_l12, b.unit_l12), (a.unit_l20, b.unit_l20)):
        assert x.dtype == y.dtype == torch.float32
        assert torch.equal(x[:-1], y[:-1]) and not torch.equal(x[-1], y[-1])
    assert len(left) == len(a.units) and left[:-1] == right[:-1]
    i, j, _ = [n for n, u in enumerate(a.units) if u.can_write]
    assert left[j]["proposal"] and left[j]["initial"] == left[j]["previous"] == i
    assert left[j]["latest"] == j

    # Isolate the writer from random feature similarities. An equal-value
    # confirmation must preserve the immediately preceding distinct version.
    units = [replace(a.units[i], text=f"My monthly rent is now ${value}.", session_idx=t)
             for t, value in enumerate((100, 200, 300, 300))]
    doc = replace(a, units=units, unit_valid=None, raw_question="What was my previous monthly rent?",
                  unit_l12=torch.ones(4, 16), unit_l20=None, q_l12=torch.ones(16), q_l20=None)
    trace = []
    hit = policy.detect_revision(doc, trace=trace)
    assert hit.activated and hit.role == "previous" and hit.g == 0
    assert (hit.initial_unit, hit.prev_distinct_unit, hit.new_unit) == (0, 1, 3)
    assert [row["previous"] for row in trace] == [None, 0, 1, 1]
    assert hit.scan_count == 6


def test_decode_only_first_token_identity(engine, active):
    item, rows, state, _ = active
    detection = rows["D"]["detection"]
    assert detection["role"] == "current" and detection["activated"] and detection["g"] > 0
    assert all(rows[a]["replayed"] for a in ("R0", "RC", "RD", "RX"))
    stock = engine.generate(state, item.question_ids, method="snapkv", top_k=16, max_new_tokens=3)
    assert stock.token_ids == rows["S"]["token_ids"]
    assert rows["A"]["token_ids"][0] == stock.token_ids[0] == rows["D"]["token_ids"][0]
    assert rows["D"]["slates"] == rows["RD"]["slates"]
    assert rows["S"]["slates"] == rows["R0"]["slates"]


@torch.inference_mode()
def test_dense_final_token_replay_identity(engine, record_property):
    for reader, tolerance in ((engine, 1e-4), (_reader("bf16"), 1e-2)):
        item = _item(reader.tokenizer)
        state = reader.prefill_prefix(item.prefix_ids)
        prompt = reader.capture_question_pass(state, item.question_ids)
        run = _Online(state, reader.heads, "full_kv", 16, None, None, 0, 32)
        run.kv = {i: (k[:, :, :-1, :], v[:, :, :-1, :])
                  for i, (k, v) in prompt.prompt_kv.items()}
        length = len(item.question_ids)
        ids, pos = reader._inputs(item.question_ids[-1:], None, state.prefix_len + length - 1)
        actual = reader._forward(run, ids, pos, last_only=True)
        assert all(k.size(2) == v.size(2) == length for k, v in run.kv.values())
        label = str(actual.dtype)
        record_property(label + "_tolerance", tolerance)
        record_property(label + "_max_error", (actual.float() - prompt.base_logits.float()).abs().max().item())
        record_property(label + "_token_mismatch", int(actual.argmax(-1).item() !=
                                                       prompt.base_logits.argmax(-1).item()))
        torch.testing.assert_close(actual.float(), prompt.base_logits.float(), atol=tolerance, rtol=0.)


def test_zero_gate_exact_noop(engine):
    rows = _run(engine, _item(engine.tokenizer, active=False), _PUBLIC)
    assert not rows["S"]["detection"]["activated"]
    for arm in ("A", "D", "R0", "RC", "RD", "RX", "QD"):
        stock = rows["Q" if arm == "QD" else "S"]
        assert rows[arm]["noop"] and not rows[arm]["replayed"]
        for field in ("token_ids", "slates", "slates_t1", "slates_t1_aligned"):
            assert rows[arm][field] == stock[field]
    for time in aggregate.TIMES:
        # Inactive QD equals Q but may still differ from S.
        assert (rows["QD"]["telemetry"][time]["changed_slate_vs_S_frac"] ==
                rows["Q"]["telemetry"][time]["changed_slate_vs_S_frac"])
    before = policy.extract_slot_value("His rent is $100.")
    after = policy.extract_slot_value("His rent is now $200.")
    assert not policy._replacement(before, after, "His rent is now $200.")
    # All equal importance makes an accidental secondary sorting pass visible.
    ids = torch.arange(1, 28, device=engine.device)
    scores = torch.ones((1, engine.heads, 28), device=engine.device)
    native = ids[scores.index_select(-1, ids).topk(16).indices].unsqueeze(2)
    off = policy.Detection("current")
    assert torch.equal(policy.build_arm_A_pages({0: scores}, ids, 16, off)[0], native)
    assert torch.equal(policy.build_arm_D_pages({0: scores}, ids, 16, off, [])[0], native)
    mixed = policy.Detection("current", activated=True, g=1.,
                             old_page_weights={1: 1.}, new_page_weights={1: .5})
    assert torch.equal(policy.build_arm_A_pages({0: scores}, ids, 16, mixed)[0], native)

    # Prose has no turn labels. Wrapper-only current cues cannot authorize a write.
    prose = engine.tokenizer.encode(
        "My monthly rent is $100.\n"
        'She wrote, "My monthly rent is now $300."\n'
        "If I moved, my monthly rent might be $300.\n"
        "My monthly rent is not $300.\n"
        "Is my monthly rent $300?"
    )
    units = policy.parse_public_units(engine.tokenizer, prose, 8, len(prose) // 8, ids.tolist())
    assert [u.can_write for u in units] == [True, False, False, False, False]
    for query, role in (("What changed from the first lease to now?", "compare"),
                        ("What did I pay originally?", "initial"),
                        ("What did I pay previously?", "previous"),
                        ("What did I pay?", "ambiguous")):
        wrapped = engine.tokenizer.encode(
            f"\nQuestion (as of 2026-04-01): {query}\nProvide only the concise, most up-to-date answer."
        )
        raw, _ = policy.extract_raw_question(engine.tokenizer, wrapped)
        assert raw == query and policy.classify_temporal_role(raw) == role


@torch.inference_mode()
def test_budget_dedup_eligibility_invariants(engine, active):
    item, rows, state, _ = active
    eligible = set(range(1, (len(item.prefix_ids) - 16) // 8))
    assert len(eligible) > 16
    for arm in _ALL:
        row = rows[arm]
        assert set(row["eligible_page_ids"]) == eligible
        for key in ("slates", "slates_t1", "slates_t1_aligned"):
            if key != "slates" and arm not in ("Q", "QD"):
                continue
            assert set(range(20, 28)) <= set(row[key])
            for heads in row[key].values():
                assert len(heads) == engine.heads
                for head in heads:
                    assert len(head) == len(set(head)) == min(16, len(eligible))
                    assert set(head) <= eligible
                    if arm == "Oold":
                        assert not set(head) & item.earlier_evidence_pages
                    if arm in ("Onear", "Orand"):
                        assert (item.latest_evidence_pages | item.earlier_evidence_pages) <= set(head)
    assert rows["Q"]["slates"] == rows["QD"]["slates"]
    assert rows["QD"]["qd_stats"]["n_anchor_checks"] > 0

    # Present a high-scoring, invalid anchor and a valid, low-scoring anchor.
    # A pruned leaf must remain unreachable, even under bundle priority.
    old = policy.PublicUnit(8, 16, 0, 0, "old", True, {1: 1.})
    new = policy.PublicUnit(32, 40, 1, 1, "new", True, {4: 1.})
    hit = policy.Detection("current", activated=True, g=1., old_unit=0, new_unit=1,
                           old_page_weights=old.page_weights, new_page_weights=new.page_weights)
    rerank, stats = policy.make_qd_leaf_rerank_fn(hit, [old, new], 2)
    leaves = state.eligible_page_ids.new_tensor([1, 2, 3, 4]).expand(1, engine.heads, 1, -1)
    picked = rerank(20, leaves, -leaves.float(), leaves != 1)
    assert all(set(head) == {2, 4} for head in picked[0, :, 0].tolist())
    assert int(stats["n_anchor_checks"]) == 2 * engine.heads
    assert int(stats["n_anchors_pruned"]) == engine.heads

    # A short archive exercises K clipping, a fully hidden span, and physical
    # spans that cross holes in the compact prefill.
    ids, excluded = list(range(84)), {2, 4}
    spans = [(10, 29), (16, 24), (30, 41)]
    short = engine.prefill_prefix(ids, excluded, capture_unit_spans=spans)
    keep = [i for i in ids if i // 8 not in excluded]
    compact_spans = [(sum(i < a for i in keep), sum(i < b for i in keep)) for a, b in spans]
    compact = engine.prefill_prefix(keep, position_ids=keep, capture_unit_spans=compact_spans)
    assert short.unit_valid.tolist() == [True, False, True]
    assert torch.equal(short.unit_l12, compact.unit_l12)
    assert torch.equal(short.unit_l20, compact.unit_l20)
    prompt = engine.capture_question_pass(short, item.question_ids)
    allowed = short.eligible_page_ids
    assert allowed.tolist() == [1, 3, 5, 6, 7]
    for slates in (prompt.stock_static_pages,
                   policy.build_arm_A_pages(prompt.raw_importance, allowed, 16, hit),
                   policy.build_arm_D_pages(prompt.raw_importance, allowed, 16, hit, [old, new])):
        for tensor in slates.values():
            assert tensor.shape == (1, engine.heads, 1, len(allowed))
            assert torch.equal(tensor.sort(-1).values, allowed.expand_as(tensor))


@torch.inference_mode()
def test_fp32_attention_mass_conservation(engine, active):
    # Zero queries give a known uniform distribution, including the different
    # causal denominators for two online positions. Test dense and gathered KV.
    state = engine.prefill_prefix(list(range(96)), excluded_pages={2})
    layer = state.layers[0]
    q = layer.k.new_zeros((1, engine.heads, 2, layer.k.size(-1)))
    kv = layer.k[:, :, :4]
    ids = torch.arange(state.prefix_len, device=engine.device) // state.page_size
    masks = ((ids <= 2) | (ids >= state.n_remote), ids == 3)
    selected = ids.new_tensor([[[[1, 3], [3, 4]], [[1, 4], [3, 1]]]])
    for pages in (None, selected):
        args = (q, layer, state, kv, kv, pages)
        result, mass = _online_attention(*args, eval_token_masks=masks)
        assert torch.equal(result, _online_attention(*args))
        n, o, r = (mass[name] for name in ("m_latest", "m_earlier", "m_remote"))
        assert all(t.dtype == torch.float32 and t.shape == (engine.heads, 2) for t in (n, o, r))
        assert ((n >= 0) & (o >= 0) & (n <= r) & (o <= r) & (r <= 1 + 1e-5)).all()
        assert (n + o <= r + 1e-5).all()
        used = state.eligible_page_ids.expand(engine.heads, 2, -1) if pages is None else pages[0]
        remote = used.size(-1) * state.page_size
        denominator = remote + state.fixed_tokens.numel() + ids.new_tensor([3, 4])
        torch.testing.assert_close(r, (remote / denominator).expand_as(r))
        for page, actual in ((1, n), (3, o)):
            present = (used == page).any(-1)
            assert torch.equal(actual > 0, present)
            torch.testing.assert_close(actual, present * state.page_size / denominator)

    for row in active[1].values():
        for time in ("t0", "t1", "t1_aligned"):
            event = row["telemetry"][time]
            assert event["n_heads"] == 8 * engine.heads
            assert event["attn_mass_latest"] + event["attn_mass_earlier"] <= (
                event["attn_mass_remote"] + 1e-5)


def test_r6_state_control_neutral_and_swapped(engine):
    tokenizer = _TinyTokenizer()

    class RedactionGuard:
        """Reject even attempts to copy the payload rows into a temporary."""

        def __init__(self, pair):
            self.ids = pair.prefix_ids
            self.private = {p + i for p in pair.payload_positions.tolist() for i in range(4)}

        def __getitem__(self, span):
            assert isinstance(span, slice)
            assert self.private.isdisjoint(range(*span.indices(len(self.ids))))
            return self.ids[span]

    for length in (896, 4096):
        items = load_r6_items(tokenizer, length, n_pairs=8, split="test", evicted=True)
        for a, b in zip(items[::2], items[1::2]):
            raw = a.raw_r6_pair
            public = replace(raw, prefix_ids=RedactionGuard(raw), gold_pages=None,
                             fresh_payloads=None, fresh_answers=None)
            routes = [[r6_state_route(tokenizer, public, world, mode) for world in (0, 1)]
                      for mode in ("operative_notice", "neutral_notice", "swapped_notice")]
            live, neutral, swapped = routes
            assert [r["page"] for r in live] == [a.gold_page, b.gold_page]
            assert [r["page"] for r in neutral] == [a.gold_page, a.gold_page]
            assert a.gold_page != b.gold_page
            assert [(r["page"], r["vault"]) for r in swapped] == [
                (r["page"], r["vault"]) for r in reversed(live)]
            assert all(r["dictionary_bytes"] > 0 and r["parse_ops"] > 0
                       for rows in routes for r in rows)
        if length == 896:
            reader = SparseQwenEngine(engine.model, tokenizer)
            block = _control_pair(reader, items[:2])
            neutral = [r for r in block if r["arm"] == "neutral_notice"]
            assert neutral[0]["token_ids"] == neutral[1]["token_ids"]
            assert not all(r["route_correct"] for r in neutral)
            assert not all(r["exact_4digit"] for r in neutral)
