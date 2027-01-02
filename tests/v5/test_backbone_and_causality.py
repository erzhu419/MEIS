"""Week-1 Regime S decoder, routing, quarantine, and physical replay gates."""

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from meis_v5.arms import build_model, c3_scan_parallel, c3_scan_sequential_ref
from meis_v5.atms import (
    compute_grounded_support,
    compute_impact_region,
    compute_record_eligibility,
    evaluate_graph_eligibility,
)
from meis_v5.backbone import SharedBackbone
from meis_v5.benchmarks.f1_binding import make_f1_isolated_access_sample, make_f1_sample
from meis_v5.benchmarks.f2_interference import CONDITIONS, make_f2_sample
from meis_v5.benchmarks.f3_atms_revision import make_f3_sample
from meis_v5.config import (
    ALL_ARMS,
    ANS_ID,
    QUERY_SEP_ID,
    REC_HDR_ID,
    REC_VAL_ID,
    ModelConfig,
    count_backbone_params,
)
from meis_v5.contracts import ATMSGraphSpec, BatchSample, MemoryContext, StructuredRecord


@pytest.fixture(autouse=True)
def _seed():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(501)
        yield


def _sample(n_terminals=4):
    """Two bindings, competing terminals, and one host-quarantined terminal."""
    records = []
    for i in range(n_terminals + 2):
        binding = i < 2
        name = f"b{i}" if binding else f"t{i - 2}"
        records.append(StructuredRecord(
            record_id=name, role="binding" if binding else "terminal",
            canonical_role="handle" if binding else "value",
            scope_id="s", entity_id="e", relation="r", epoch=i, physical_pos=i,
            binding_key=f"k{i % 2}", header_token_ids=(REC_HDR_ID, 10 + i, 40 + i),
            payload_token_ids=() if binding else (100 + i, 150 + i),
            support_node=name, is_binding_header=binding, is_terminal_record=not binding,
        ))
    nodes = tuple(r.support_node for r in records)
    prefix = _linearize(records)
    ids = torch.tensor([prefix + [QUERY_SEP_ID, 81, 82, 83, ANS_ID, 84, 85]])
    memory = MemoryContext(
        records=tuple(records),
        graph=ATMSGraphSpec(nodes, nodes, revoked_nodes=(nodes[-1],)),
        valid_binding_ids=("b0", "b1"), valid_terminal_ids=("t0", "t1"),
        valid_paths=(("b0", "t0"), ("b1", "t1")),
        isolate_query_segment=True, query_start_idx=len(prefix),
    )
    return BatchSample("f3_atms", ids, ids.roll(-1, dims=1), memory=memory)


def _linearize(records):
    prefix = []
    for record in records:
        prefix.extend(record.header_token_ids)
        if record.payload_token_ids:
            prefix.extend((REC_VAL_ID, *record.payload_token_ids))
    return prefix


def _swap_values(sample, indices):
    """Perturb both the external records and their physical copy in the prefix."""
    records = tuple(
        replace(r, payload_token_ids=tuple(t + 200 for t in r.payload_token_ids))
        if i in indices else r
        for i, r in enumerate(sample.memory.records)
    )
    ids = sample.input_ids.clone()
    ids[0, :sample.memory.query_start_idx] = torch.tensor(_linearize(records))
    return replace(sample, input_ids=ids, memory=replace(sample.memory, records=records))


def test_backbone_param_count_exact():
    cfg = ModelConfig()
    assert count_backbone_params(cfg) == 59_785_728
    model = SharedBackbone(cfg)
    assert model.embedding.weight is model.lm_head.weight
    assert sum(p.numel() for p in model.parameters()) == 59_785_728


def test_atms_grounded_closure_and_circular_support():
    chain = {"C": [("B",)], "B": [("A",)]}
    assert compute_grounded_support({"A"}, chain) == {"A", "B", "C"}
    assert compute_grounded_support({"A"}, chain, {"B"}) == {"A"}
    roots = {"A", "B", "D", "E"}
    proofs = {"C": [("A", "B"), ("D", "E")]}
    assert compute_grounded_support(roots, proofs, {"A"}) == {"B", "D", "E", "C"}
    assert compute_grounded_support(roots, proofs, {"A", "D"}) == {"B", "E"}
    assert compute_grounded_support(roots, proofs, {"D"}) == {"A", "B", "E", "C"}
    assert compute_grounded_support(roots, proofs, {"C"}) == roots
    spec = ATMSGraphSpec(
        ("A", "B", "C", "D"), ("A", "B"),
        {"C": (("A",), ("B", "C")), "D": ((),)}, revoked_nodes=("A",),
    )
    assert evaluate_graph_eligibility(spec) == (
        {"B", "D"}, {"A": False, "B": True, "C": False, "D": True},
    )
    assert compute_grounded_support(set(), {"D": [()]}, {"D"}) == set()
    old = {("A", "B"), ("B", "C")}
    new = {("C", "D"), ("D", "B"), ("X", "A")}
    assert compute_impact_region({"A"}, old, new) == {"A", "B", "C", "D"}
    mem = _sample().memory
    assert all(compute_record_eligibility(mem.records, None))
    assert compute_record_eligibility(mem.records, mem.graph) == (True,) * 5 + (False,)


@pytest.mark.parametrize("arm", ["full_causal", "swa_256", "local4_swa12", "c3_loglinear"])
@torch.no_grad()
def test_gate_g0_causality_and_doc_reset(arm):
    cfg = ModelConfig.tiny()
    model = build_model(arm, cfg).eval()
    ids = torch.randint(8, cfg.vocab_size, (1, 89))
    # Both cuts are inside chunks. Later chunks exercise the scan across the reset.
    split, future = 21, 58
    docs = (torch.arange(ids.size(1))[None] >= split).long()
    sample = BatchSample("text", ids, ids, doc_ids=docs)
    logits = model.forward_sample(sample).logits
    for changed, unchanged in [(slice(future, None), slice(None, future)),
                                (slice(None, split), slice(split, None))]:
        perturbed = ids.clone()
        perturbed[:, changed] ^= 1
        other = model.forward_sample(replace(sample, input_ids=perturbed)).logits
        assert torch.equal(logits[:, unchanged], other[:, unchanged])
        assert not torch.equal(logits[:, changed], other[:, changed])


@torch.no_grad()
def test_tiled_attention_bounds(monkeypatch):
    cfg = replace(ModelConfig.tiny(), n_layers=1, encoder_layers=0, upper_layers=1)
    sdpa = F.scaled_dot_product_attention
    calls = []

    def inspect(q, k, v, *args, **kwargs):
        calls.append((q.size(-2), k.size(-2)))
        return sdpa(q, k, v, *args, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", inspect)
    ids = torch.randint(8, cfg.vocab_size, (1, 103))
    model = SharedBackbone(cfg).eval()
    logits = model(ids, mode="tiled_swa")
    ids[:, 0] ^= 1
    other = model(ids, mode="tiled_swa")
    # A tile-wide left bound alone would expose key zero to the rest of tile three.
    cut = cfg.upper_sliding_window + 1
    assert torch.equal(logits[:, cut:], other[:, cut:])
    assert not torch.equal(logits[:, cut - 2], other[:, cut - 2])
    assert max(q for q, _ in calls) == cfg.chunk_size
    assert max(k for _, k in calls) == cfg.chunk_size + cfg.upper_sliding_window


@torch.no_grad()
def test_gate_g0_c4_counterfactual_invariance():
    cfg = ModelConfig.tiny()
    model = build_model("c4_rtr", cfg).eval()
    sample = _sample()
    start = sample.memory.query_start_idx
    assert start % cfg.chunk_size != 0
    out = model.forward_sample(sample)
    selected, = out.selected_terminal_indices
    others = set(range(len(sample.memory.records))) - {selected}
    twin = model.forward_sample(_swap_values(sample, others))
    assert twin.selected_terminal_indices == (selected,)
    assert twin.selected_binding_idx == out.selected_binding_idx
    assert torch.equal(twin.logits[:, start:], out.logits[:, start:])
    # Changing the authorized value changes the answer but cannot alter the route.
    changed = model.forward_sample(_swap_values(sample, {selected}))
    assert torch.equal(changed.pass1_probs, out.pass1_probs)
    assert torch.equal(changed.pass2_probs, out.pass2_probs)
    assert not torch.equal(changed.logits[:, -1], out.logits[:, -1])
    ids = sample.input_ids.clone()
    ids[:, start + 3] += 1
    later = model.forward_sample(replace(sample, input_ids=ids))
    assert torch.equal(later.logits[:, :start + 3], out.logits[:, :start + 3])


@pytest.mark.parametrize("arm", ALL_ARMS)
@torch.no_grad()
def test_generated_query_reset_by_arm(arm):
    cfg = ModelConfig.tiny()
    model = build_model(arm, cfg).eval()
    for make in (make_f1_sample, make_f1_isolated_access_sample, make_f2_sample, make_f3_sample):
        sample = make(41, chunk_size=cfg.chunk_size)
        start = sample.memory.query_start_idx
        raw = sample.input_ids.clone()
        raw[:, :start] ^= 1
        out = model(sample)
        other = model(replace(sample, input_ids=raw))
        isolated = sample.memory.isolate_query_segment or arm not in ("full_causal", "swa_256", "local4_swa12")
        assert torch.equal(out.logits[:, start:], other.logits[:, start:]) == isolated


@torch.no_grad()
def test_c4_generated_m6_competitor_substitution():
    model = build_model("c4_rtr", ModelConfig.tiny()).eval()
    sample = make_f2_sample(27, split="eval", condition="M6", chunk_size=16)
    start = sample.memory.query_start_idx
    assert not sample.memory.isolate_query_segment
    assert not torch.equal(sample.input_ids[:, :start], sample.cf_input_ids[:, :start])
    assert sum(a != b for a, b in zip(sample.memory.records, sample.cf_memory.records)) == 15
    # The controlled pair replaces every competitor while keeping the authorized value fixed.
    twin = replace(sample, input_ids=sample.cf_input_ids, memory=sample.cf_memory)
    out = model(sample, ablation="oracle_route")
    other = model(twin, ablation="oracle_route")
    selected, = out.selected_terminal_indices
    assert sample.memory.records[selected].record_id in sample.memory.valid_terminal_ids
    assert (out.logits[:, start:] - other.logits[:, start:]).abs().max().item() == 0.0

    # A learned route can miss. Change every rejected value in both copies.
    out = model(sample)
    selected, = out.selected_terminal_indices
    other = model(_mutate_generated(sample, set(range(16)) - {selected}))
    assert out.selected_terminal_indices == other.selected_terminal_indices
    assert (out.logits[:, start:] - other.logits[:, start:]).abs().max().item() == 0.0


def _mutate_generated(sample, indices):
    raw = sample.input_ids.clone()
    records = list(sample.memory.records)
    markers = (raw[0] == REC_VAL_ID).nonzero().flatten().tolist()
    assert indices and len(markers) == len(records)
    for i in indices:
        start = markers[i] + 1
        payload = records[i].payload_token_ids
        span = raw[0, start:start + len(payload)]
        assert tuple(span.tolist()) == payload
        span ^= 1
        records[i] = replace(records[i], payload_token_ids=tuple(span.tolist()))
    return replace(sample, input_ids=raw, memory=replace(sample.memory, records=tuple(records)))


@pytest.mark.parametrize("case,all_revoked", [("version_replacement", False), ("chain", True)])
@torch.no_grad()
def test_c4_generated_f3_revoked_substitution(case, all_revoked):
    model = build_model("c4_rtr", ModelConfig.tiny()).eval()
    sample = make_f3_sample(27, split="eval", case=case, step=2, chunk_size=16)
    start = sample.memory.query_start_idx
    revoked = {i for i, live in enumerate(sample.memory.eligible_mask) if not live}
    assert (len(revoked) == len(sample.memory.records)) == all_revoked
    out = model(sample)
    other = model(_mutate_generated(sample, revoked))
    assert len(out.selected_terminal_indices) == (0 if all_revoked else 1)
    assert out.selected_terminal_indices == other.selected_terminal_indices
    assert (out.logits[:, start:] - other.logits[:, start:]).abs().max().item() == 0.0


@pytest.mark.parametrize("arm", ["c1_sparse", "c1_diff", "direct_ptr", "c2_fixed", "c4_rtr"])
@torch.no_grad()
def test_f2_competition_and_hard_scope(arm):
    model = build_model(arm, ModelConfig.tiny()).eval()
    competing = arm in ("c1_sparse", "c1_diff")
    for condition in CONDITIONS:
        sample = make_f2_sample(55, split="eval", condition=condition, chunk_size=16)
        records = sample.memory.records
        out = model(sample)
        assert len(out.selected_terminal_indices) == (len(records) if competing else 1)
        controlled = model(sample, ablation="oracle_route")
        assert len(controlled.selected_terminal_indices) == len(out.selected_terminal_indices)
        assert any(records[i].record_id in sample.memory.valid_terminal_ids
                   for i in controlled.selected_terminal_indices)
        if condition == "M7":
            twin = replace(sample, input_ids=sample.cf_input_ids, memory=sample.cf_memory)
            other = model(twin, ablation="oracle_route")
            assert any(twin.memory.records[i].record_id in twin.memory.valid_terminal_ids
                       for i in other.selected_terminal_indices)
            # Compare at <ans>, before a different gold prefix could reveal the swap.
            pos = sample.answer_mask[0].nonzero()[0, 0]
            assert not torch.equal(controlled.logits[:, pos], other.logits[:, pos])
        if condition == "M4":
            assert len(model(sample, payload_budget=2).selected_terminal_indices) == (16 if competing else 2)
            assert len(model(sample, ablation="force_k16").selected_terminal_indices) == 16
            if competing:
                twin = _mutate_generated(sample, {i for i, r in enumerate(records)
                                                   if r.record_id not in sample.memory.valid_terminal_ids})
                assert not torch.equal(out.logits[sample.answer_mask], model(twin).logits[sample.answer_mask])


@pytest.mark.parametrize("make", [make_f1_sample, make_f1_isolated_access_sample])
@torch.no_grad()
def test_generated_f1_physical_header_inspections(make):
    sample = make(18, split="eval", chunk_size=16)
    totals = {}
    for arm in ("direct_ptr", "c2_fixed", "c4_rtr"):
        model = build_model(arm, ModelConfig.tiny()).eval()
        rows = []
        model.reader.addr.register_forward_pre_hook(lambda module, args: rows.append(len(args[0])))
        out = model(sample)
        info = out.extras
        assert rows == ([8, 8] if arm == "c4_rtr" else [16])
        assert len(out.valid_logits) == len(out.valid_targets) == sum(rows)
        assert info["inspected_headers_pass1"] == rows[0]
        assert info["inspected_headers_pass2_new"] == sum(rows[1:])
        if arm == "c4_rtr":
            assert info["inspected_headers_pass2"] == 8
            assert set(info["pass1_indices"]).isdisjoint(info["pass2_indices"])
        elif arm == "c2_fixed":
            assert len(info["shortlist"]) == 16
            assert set(info["pass2_indices"]) <= set(info["shortlist"])
        else:
            assert info["inspected_headers_pass2"] == 0
        totals[arm] = info["inspected_headers_total"]
    assert totals["c4_rtr"] == totals["c2_fixed"] == totals["direct_ptr"] == 16


def test_c4_bucket_miss_has_dense_supervision_without_label_peeking():
    model = build_model("c4_rtr", ModelConfig.tiny())
    sample = make_f1_isolated_access_sample(31, chunk_size=16)
    with torch.no_grad():
        original = model(sample)
    unseen = next(r.record_id for i, r in enumerate(sample.memory.records)
                  if r.is_terminal_record and i not in original.extras["pass2_indices"])
    b = sample.memory.records[original.selected_binding_idx].record_id
    memory = replace(sample.memory, valid_binding_ids=(b,), valid_terminal_ids=(unseen,),
                     valid_paths=((b, unseen),))
    out = model(replace(sample, memory=memory))
    assert torch.equal(original.logits, out.logits)
    assert original.extras["pass2_indices"] == out.extras["pass2_indices"]
    assert out.extras["inspected_headers_total"] == 16
    p = out.extras["bucket_probs"][1 - out.extras["bucket_index"]]
    torch.testing.assert_close(out.route_loss, -(_probs(out, 1)[out.selected_binding_idx] * p).log())
    out.route_loss.backward()
    for layer in (model.reader.q1, model.reader.q2, model.reader.binding, model.reader.addr):
        assert layer.weight.grad.isfinite().all()
        assert layer.weight.grad.abs().sum() > 0


@torch.no_grad()
def test_f1_continuation_links_reach_the_conditional_address():
    model = build_model("c4_rtr", ModelConfig.tiny()).eval()
    sample = make_f1_sample(52, split="eval", depth=4, chunk_size=16)
    # Hold the selected root and the candidate set fixed, and exchange the
    # final public links on the two paths. No value is changed.
    out = model(sample, ablation="oracle_route")
    records = list(sample.memory.records)
    source = records[out.selected_binding_idx].entity_id
    edges = [i for i in out.extras["pass1_indices"] if records[i].entity_id != source]
    sources = {records[i].entity_id for i in edges}
    a, b = [i for i in edges if records[i].binding_key not in sources]
    for i, dst in ((a, records[b]), (b, records[a])):
        records[i] = replace(records[i], binding_key=dst.binding_key,
                             header_token_ids=records[i].header_token_ids[:-1] + dst.header_token_ids[-1:])
    twin = replace(sample, memory=replace(sample.memory, records=tuple(records)))
    other = model(twin, ablation="oracle_route")
    assert out.selected_binding_idx == other.selected_binding_idx
    assert out.extras["pass2_indices"] == other.extras["pass2_indices"]
    assert not torch.equal(out.pass2_probs, other.pass2_probs)


def test_gate_g0_c1_diff_quarantine_zero_grad():
    cfg = ModelConfig.tiny()
    model = build_model("c1_diff", cfg).eval()
    q = torch.randn(3, cfg.d_model)
    values = torch.randn(4, cfg.d_model, requires_grad=True)
    allowed = torch.tensor([True, False, True, False])
    delta, sensitivity = model.reader.cross_attention(q, values, allowed, ~allowed)
    grad, = torch.autograd.grad(delta.square().sum(), values)
    assert torch.count_nonzero(grad[~allowed]) == 0
    assert torch.all(grad[allowed].norm(dim=1) > 0)
    assert sensitivity.item() == 0.0
    sample = _sample()
    start = sample.memory.query_start_idx
    with torch.no_grad():
        out = model.forward_sample(sample, payload_budget=2)
        changed = model.forward_sample(_swap_values(sample, {5}), payload_budget=2)
    assert out.diff_lambda == pytest.approx(cfg.diff_lambda_init)
    assert out.distractor_sensitivity.isfinite()
    assert 5 not in out.selected_terminal_indices
    assert torch.equal(out.logits[:, start:], changed.logits[:, start:])


@pytest.mark.parametrize("arm", ["local4_swa12", "c4_rtr"])
@torch.no_grad()
def test_gate_g1_physical_replay_equivalence(arm):
    cfg = ModelConfig.tiny()
    model = build_model(arm, cfg).eval()
    ids = torch.randint(8, cfg.vocab_size, (1, 5 * cfg.chunk_size + 7))
    encoded = model.backbone.encode_chunks(ids)
    positions = torch.tensor([4, 1, 3])[:, None] * cfg.chunk_size + torch.arange(cfg.chunk_size)
    replay = model.backbone.encode_spans_from_raw_ids(ids[0, positions])
    assert (replay - encoded[0, positions]).abs().max().item() < 1e-5
    tail = model.backbone.encode_spans_from_raw_ids(ids[:, -7:])
    assert (tail - encoded[:, -7:]).abs().max().item() < 1e-5
    sample = _sample()
    expected = model.forward_sample(sample)
    actual = model.forward_sample(sample, replay_raw_ids=True)
    torch.testing.assert_close(actual.logits, expected.logits, atol=1e-5, rtol=0)


@pytest.mark.parametrize("arm", ["c4_rtr", "c1_diff", "c2_fixed"])
@pytest.mark.parametrize("split", [None, 21])
@torch.no_grad()
def test_text_reader_replay_with_partial_tail(arm, split):
    cfg = ModelConfig.tiny()
    model = build_model(arm, cfg).eval()
    ids = torch.randint(8, cfg.vocab_size, (1, 5 * cfg.chunk_size + 7))
    docs = None if split is None else (torch.arange(ids.size(1))[None] >= split).long()
    sample = BatchSample("text", ids, ids, doc_ids=docs)
    gathered = model.forward_sample(sample, payload_budget=2).logits
    replay = model.forward_sample(sample, payload_budget=2, replay_raw_ids=True).logits
    torch.testing.assert_close(replay, gathered, atol=1e-5, rtol=0)
    if split is not None:
        changed = ids.clone()
        changed[:, :split] ^= 1
        other = model.forward_sample(
            replace(sample, input_ids=changed), payload_budget=2, replay_raw_ids=True
        )
        assert torch.equal(replay[:, split:], other.logits[:, split:])


def test_checkpoint_upper_backward_matches_eager():
    cfg = ModelConfig.tiny()
    eager = build_model("c4_rtr", cfg)
    checkpointed = build_model("c4_rtr", replace(cfg, grad_checkpoint_upper=True))
    checkpointed.load_state_dict(eager.state_dict())
    sample = _sample()
    for model in (eager, checkpointed):
        out = model.forward_sample(sample)
        loss = F.cross_entropy(out.logits.transpose(1, 2), sample.target_ids) + out.route_loss
        loss.backward()
        assert model.backbone.layers[-1].qkv.weight.grad.abs().sum() > 0
    for actual, expected in zip(checkpointed.parameters(), eager.parameters()):
        torch.testing.assert_close(actual.grad, expected.grad)


@torch.no_grad()
def test_c3_loglinear_scan_vs_sequential_parity():
    cfg = ModelConfig.tiny()
    a = torch.rand(2, 37, cfg.c3_state_dim)
    b = torch.randn_like(a)
    sequential = c3_scan_sequential_ref(a, b)
    # Two levels repeatedly fold older complete blocks into the highest slot.
    for levels in (None, 2):
        parallel = c3_scan_parallel(a, b, num_levels=levels)
        for prefix, expected in zip(parallel, sequential):
            assert (prefix - expected).abs().max().item() < 1e-5
    # (3x + 7) after (2x + 5) gives 6x + 22. Reversing them gives 6x + 19.
    a = torch.tensor([[2.0], [3.0]])
    b = torch.tensor([[5.0], [7.0]])
    assert c3_scan_parallel(a, b)[1][-1].item() == 22.0
    assert c3_scan_parallel(a.flip(0), b.flip(0))[1][-1].item() == 19.0
    model = build_model("c3_loglinear", cfg).eval()
    sample = _sample()
    out = model.forward_sample(sample)
    assert out.state_bits == 2 * cfg.c3_state_dim * cfg.c3_num_levels * 32
    # Hold query input fixed and vary only the external record stream.
    changed = _swap_values(sample, {2, 3, 4})
    other = model.forward_sample(replace(sample, memory=changed.memory))
    assert not torch.equal(out.logits[:, -1], other.logits[:, -1])
    assert out.selected_terminal_indices == ()


def _probs(out, stage):
    probs = out.pass1_probs if stage == 1 else out.pass2_probs
    return dict(zip(out.extras[f"pass{stage}_indices"], probs))


def test_c4_exact_path_marginal_and_gradients():
    model = build_model("c4_rtr", ModelConfig.tiny()).eval()
    sample = _sample()
    out = model.forward_sample(sample)
    with torch.no_grad():
        # Recover each p(j|b) independently by restricting resolution to that b.
        p1 = _probs(out, 1)
        mass = 0.0
        for binding, terminal in [(0, 2), (1, 3)]:
            mem = replace(sample.memory, pass1_candidate_indices=(binding,))
            branch = model.forward_sample(replace(sample, memory=mem))
            assert branch.selected_binding_idx == binding
            assert terminal not in branch.extras["pass1_indices"]
            mass = mass + p1[binding] * _probs(branch, 2)[terminal]
        torch.testing.assert_close(out.route_loss, -mass.log())
    out.route_loss.backward()
    reader = model.reader
    for layer in (reader.q1, reader.q2, reader.binding, reader.addr):
        assert layer.weight.grad.isfinite().all()
        assert layer.weight.grad.abs().sum() > 0


@torch.no_grad()
def test_c2_reranking_stays_inside_the_fixed_shortlist():
    cfg = ModelConfig.tiny()
    model = build_model("c2_fixed", cfg).eval()
    sample = _sample(19)
    out = model.forward_sample(sample, payload_budget=2)
    shortlist = set(out.extras["shortlist"])
    assert len(shortlist) == cfg.binding_header_budget + cfg.terminal_header_budget
    assert set(out.extras["pass2_indices"]) <= shortlist
    assert len(out.selected_terminal_indices) == 2
    assert set(out.selected_terminal_indices) <= shortlist


@torch.no_grad()
def test_c4_fresh_address_and_no_binding_control():
    model = build_model("c4_rtr", ModelConfig.tiny()).eval()
    sample = _sample()
    # The same terminal directory is available after either binding decision.
    branches = [replace(sample, memory=replace(sample.memory, pass1_candidate_indices=(i,)))
                for i in (0, 1)]
    original = [model.forward_sample(item) for item in branches]
    assert not torch.equal(original[0].pass2_probs, original[1].pass2_probs)
    for out in original:
        assert set(out.selected_terminal_indices).isdisjoint(out.extras["shortlist"])
    control = [model.forward_sample(item, ablation="no_binding") for item in branches]
    assert torch.equal(control[0].pass2_probs, control[1].pass2_probs)
    assert torch.equal(control[0].logits, control[1].logits)


@torch.no_grad()
def test_hard_header_budgets_and_label_blind_selection():
    cfg = ModelConfig.tiny()
    sample = _sample(19)
    # A large directory where records can serve as binding and terminal headers.
    records = tuple(replace(r, is_binding_header=True) for r in sample.memory.records)
    mem = replace(sample.memory, records=records)
    other = replace(mem, valid_binding_ids=("t7",), valid_terminal_ids=("t9",),
                    valid_paths=(("t7", "t9"),),
                    records=tuple(replace(r, is_valid_gt=False) for r in records))
    for arm in ("c4_rtr", "direct_ptr", "c2_fixed", "c1_sparse", "c1_diff"):
        model = build_model(arm, cfg).eval()
        out = model.forward_sample(replace(sample, memory=mem))
        twin = model.forward_sample(replace(sample, memory=other))
        assert torch.equal(out.logits, twin.logits)
        assert out.selected_terminal_indices == twin.selected_terminal_indices
        assert out.selected_binding_idx == twin.selected_binding_idx
        shortlist = out.extras["shortlist"]
        if arm == "c4_rtr":
            assert len(shortlist) == cfg.binding_header_budget
            assert len(out.extras["terminal_shortlist"]) == cfg.terminal_header_budget
        else:
            assert len(shortlist) == cfg.binding_header_budget + cfg.terminal_header_budget
        assert set(out.selected_terminal_indices) <= set(out.extras["terminal_shortlist"])


@pytest.mark.parametrize("arm", ALL_ARMS)
def test_all_9_arms_forward_backward_tiny(arm):
    cfg = ModelConfig.tiny()
    model = build_model(arm, cfg)
    assert model.count_params()["total"] == sum(p.numel() for p in model.parameters())
    sample = _sample()
    out = model.forward_sample(sample, force_expansion=True)
    assert out.logits.shape == (*sample.input_ids.shape, cfg.vocab_size)
    assert out.logits.isfinite().all()
    loss = F.cross_entropy(out.logits.transpose(1, 2), sample.target_ids)
    if arm in ("c1_sparse", "c1_diff", "direct_ptr", "c2_fixed", "c4_rtr"):
        assert len(out.selected_terminal_indices) == 1
        assert out.valid_logits.shape == (len(sample.memory.records),)
        assert out.valid_targets.tolist() == [1, 1, 1, 1, 1, 0]
        if arm in ("c1_sparse", "c1_diff", "direct_ptr"):
            p = _probs(out, 1)
            torch.testing.assert_close(out.route_loss, -(p[2] + p[3]).log())
        loss = loss + out.route_loss + F.binary_cross_entropy_with_logits(
            out.valid_logits, out.valid_targets
        )
    assert loss.isfinite()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert all(g.isfinite().all() for g in grads)
    assert sum(g.abs().sum() for g in grads) > 0


@torch.no_grad()
def test_all_c4_ablations_and_all_quarantined_safe():
    model = build_model("c4_rtr", ModelConfig.tiny()).eval()
    sample = _sample()
    for ablation in ("no_binding", "lww", "no_quarantine", "shuffle_proofs",
                     "force_k16", "oracle_route"):
        item = _sample(19) if ablation == "force_k16" else sample
        out = model.forward_sample(item, ablation=ablation)
        assert out.logits.isfinite().all()
        if ablation == "force_k16":
            assert len(out.selected_terminal_indices) == 16
        if ablation == "lww":
            assert out.selected_terminal_indices == (5,)
        if ablation == "no_quarantine":
            assert _probs(out, 2)[5] > 0 and out.valid_targets[5] == 0
        if ablation == "oracle_route":
            assert (out.selected_binding_idx, out.selected_terminal_indices[0]) in ((0, 2), (1, 3))
    assert len(model.forward_sample(sample, payload_budget=2).selected_terminal_indices) == 2
    blocked = replace(sample.memory, eligible_mask=(False,) * len(sample.memory.records))
    out = model.forward_sample(replace(sample, memory=blocked))
    assert out.selected_terminal_indices == ()
    assert out.selected_binding_idx is None
    assert out.logits.isfinite().all()
    assert out.valid_targets.sum() == 0
    for tensor in (out.route_loss, out.valid_logits, out.pass1_probs, out.pass2_probs):
        if tensor is not None:
            assert tensor.isfinite().all()
