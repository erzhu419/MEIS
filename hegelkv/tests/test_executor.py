"""End-to-end MEIS v3 execution, interventions and Wild Card B certificates."""

from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from hegelkv.baselines import build_b0_flat, build_b1_symtree
from hegelkv.bench_suite import REINSTATE, sample_batch
from hegelkv import bench_suite as syntax
from hegelkv.executor import (
    HegelKVExecutor, _Directory, _public_observations, circular_add, fit_compact,
    fit_seven, reverse_bound,
)
from hegelkv.interface import (
    REQUIRED_PEAK_KEYS,
    REQUIRED_TOTAL_KEYS,
    ROLES,
    Config,
    EdgeBank,
    FrozenStreams,
    Kind,
)
from hegelkv.reopen import certify_or_reopen, update_upper_bound
from hegelkv.testing import make_dummy_public_batch, make_tiny_config
from hegelkv.train_eval import _candidate_spans, _role_loss, build_arm


def _build_reopening(cfg):
    return HegelKVExecutor(cfg, allow_early_stop=True, use_reopen=True)


BUILDERS = [build_b0_flat, build_b1_symtree, _build_reopening]


@pytest.mark.parametrize("build", BUILDERS)
def test_forward_backward(build):
    torch.manual_seed(12)
    cfg = make_tiny_config()
    batch = make_dummy_public_batch(cfg, batch_size=2, seq_len=128, n_queries=4)
    model = build(cfg).train()
    out = model(batch, return_trace=True)
    out.check_shapes(batch, cfg)
    assert torch.isfinite(out.logits).all() and torch.isfinite(out.aux_loss)
    assert out.event_logits is not None and torch.isfinite(out.event_logits).all()
    assert out.route is not None and out.route.scores.requires_grad
    assert torch.isfinite(out.route.scores[out.route.valid]).all()
    assert not (out.route.chosen & ~out.route.valid).any()
    assert out.route.cost.size(-1) == batch.budget.size(-1)
    tel = out.telemetry
    for mapping, required in ((tel.totals, REQUIRED_TOTAL_KEYS), (tel.peaks, REQUIRED_PEAK_KEYS)):
        for key in required:
            x = mapping[key]
            assert x.shape == () and x.device == batch.cut.device and x.dtype == torch.int64, key
            assert x >= 0, key
    assert tel.totals["queries"] == batch.valid.sum()
    assert tel.peaks["joint_local"] == cfg.local_window

    # The answer loss itself must reach every role through hard path decisions.
    logits = out.logits.flatten(0, -2)
    F.cross_entropy(logits, torch.arange(logits.size(0)) % cfg.n_classes).backward()
    for name, param in model.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), name
    for role in ROLES:
        params = getattr(model, role).parameters()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in params), role


@pytest.mark.parametrize("build, widths", [(build_b0_flat, [16]), (build_b1_symtree, [4, 8])])
def test_directory_work(build, widths):
    cfg = make_tiny_config(beam=2, n_slots=1, n_classes=61)
    batch = make_dummy_public_batch(cfg, batch_size=1, seq_len=256, n_queries=1)
    batch = replace(batch, cut=torch.tensor([[256]]), archive_end=torch.tensor([256]),
                    budget=torch.full_like(batch.budget, 1024))
    out = build(cfg).eval()(batch, return_trace=True)
    out.check_shapes(batch, cfg)
    trace = out.route
    assert trace.valid.sum(-1).flatten().tolist() == widths
    assert not ((trace.kind == Kind.STOP) & trace.valid).any()
    assert ((trace.kind == Kind.LEAF) & trace.chosen).sum() == 1
    totals, peaks = out.telemetry.totals, out.telemetry.peaks
    assert totals["node_scores"] == sum(widths) and totals["edge_scores"] == 0
    assert totals["terminal_count"] == 1
    assert totals["terminal_depth_sum"] == len(widths)
    assert totals["terminal_depth_sq_sum"] == len(widths) ** 2
    assert peaks["joint_route"] == max(widths) and peaks["steps"] == len(widths)
    assert peaks["joint_remote"] == cfg.page


@pytest.mark.parametrize("build", [
    *BUILDERS,
    pytest.param(lambda cfg: build_arm("m2_hegel", cfg), id="m2_hegel"),
    pytest.param(lambda cfg: build_arm("m4_hegel", cfg), id="m4_hegel"),
])
def test_exclusive_cut_inside_page(build):
    torch.manual_seed(21)
    cfg = make_tiny_config()
    model = build(cfg).eval()
    batch = make_dummy_public_batch(cfg)
    # A partial third page, different query orders and complete future siblings.
    cut = torch.tensor([[99, 35, 128, 64], [35, 128, 35, 77]])
    batch = replace(batch, cut=cut, archive_end=torch.tensor([127, 112]))
    tokens = batch.tokens.clone()
    start = int(cut.min())
    tokens[:, start:] = (tokens[:, start:] + 1) % cfg.vocab_size
    before = model(batch, return_trace=True, return_snapshot=True)
    after = model(replace(batch, tokens=tokens), return_trace=True, return_snapshot=True)
    early = cut == start
    torch.testing.assert_close(before.logits[early], after.logits[early], atol=0, rtol=0)
    for name in ("ids", "kind", "valid", "scores", "chosen", "cost"):
        a, b = (getattr(out.route, name)[early] for out in (before, after))
        # Later paths can need different amounts of trace padding.
        assert torch.equal(a[before.route.valid[early]], b[after.route.valid[early]]), name
    for name, value in before.state_snapshot.memory.items():
        assert torch.equal(value[early.flatten()], after.state_snapshot.memory[name][early.flatten()])


@pytest.mark.parametrize("arm", ["m2_hegel", "m4_hegel"])
@torch.no_grad()
def test_lateral_routes_are_invariant_to_private_byte_bijection(arm):
    torch.manual_seed(201)
    cfg = Config(width=32, state_dim=16, top_pages=4)
    # With 32 archive pages the beam cannot cover all eight leaf parents.
    batch = make_dummy_public_batch(cfg, batch_size=1, seq_len=1024)
    private = batch.tokens >= 256
    assert private.any()
    other = replace(batch, tokens=torch.where(private, 256 + (511 - batch.tokens), batch.tokens))
    model = build_arm(arm, cfg).eval()
    before, after = (model(b, return_trace=True, return_snapshot=True) for b in (batch, other))
    assert (before.route.valid & (before.route.kind == Kind.EDGE)).any()
    for name in vars(before.route):
        assert torch.equal(getattr(before.route, name), getattr(after.route, name)), name
    for name, value in before.state_snapshot.edges.params.items():
        assert torch.equal(value, after.state_snapshot.edges.params[name]), name


@torch.no_grad()
def test_postings_overflow_is_per_query_and_independent_of_revisions():
    cfg = make_tiny_config()
    model = build_arm("m2_hegel", cfg).eval()
    model.topology.planes.zero_()  # Every complete node posts to the same bucket.
    batch = make_dummy_public_batch(cfg, batch_size=1, seq_len=256, n_queries=3)
    batch = replace(batch, cut=torch.tensor([[128, 144, 160]]))
    batch.tokens[:, 128:] = syntax.PAD
    before = model._prefill(batch)
    assert before.telemetry.totals["revision_population"] == 0
    batch.tokens[:, 128:160] = syntax.BIND_CLOSE
    after = model._prefill(batch)
    assert after.telemetry.totals["revision_population"] == 48
    assert before.telemetry.extra["postings_overflow"] == after.telemetry.extra["postings_overflow"] == 1


@pytest.mark.parametrize("arm, flags", [
    ("m2_hegel", {}), ("m4_hegel", {}), ("m4_hegel", {"euclidean_bridge": True}),
])
@torch.no_grad()
def test_compact_descent_and_trainable_lateral_prior(arm, flags):
    torch.manual_seed(201)
    cfg = Config(width=64, state_dim=32, top_pages=4)
    model = build_arm(arm, cfg, flags).eval()
    assert model.topology.edge_bias.item() == -0.75
    batch = sample_batch("r3", variant="compact", curriculum_phase="one_hop",
                         batch_pairs=4, seq_len=512, cfg=cfg, seed=201 << 32, split="train")
    out = model(batch.public, return_trace=True)
    route = out.route
    meta = batch.targets.meta
    spans = _candidate_spans(route, cfg, batch.public, arm)
    loss = _role_loss(route, meta["role_spans"], meta["role_required"], cfg.page, spans)
    assert 1 < loss < 2.5
    bought = route.chosen & (route.kind == Kind.LEAF)
    assert bought.sum() >= 0.95 * batch.public.valid.sum() * cfg.top_pages
    # Child and peer routes to the same destination cannot consume two slots.
    ids = route.ids.masked_fill(~route.chosen, -1).sort(-1).values
    assert not ((ids[..., 1:] >= 0) & (ids[..., 1:] == ids[..., :-1])).any()
    model.topology.edge_bias.fill_(10)
    preferred = model(batch.public)
    assert preferred.telemetry.totals["hops"] > out.telemetry.totals["hops"]


def test_frontend_receptive_field_and_isolated_page_pool():
    torch.manual_seed(7)
    cfg = make_tiny_config()
    model = build_b0_flat(cfg)
    x = torch.randn(1, 32, cfg.width, requires_grad=True)
    model.conv(x)[0, 20, 0].backward()
    assert (x.grad[0].abs().sum(1) > 0).nonzero().flatten().tolist() == list(range(6, 21))

    batch = make_dummy_public_batch(cfg, batch_size=1, seq_len=64, n_queries=1)
    changed = batch.tokens.clone()
    changed[:, :cfg.page] = 15
    a = model._prefill(batch).archive
    b = model._prefill(replace(batch, tokens=changed)).archive
    assert not torch.equal(a.bank.key[:, 0], b.bank.key[:, 0])
    assert torch.equal(a.bank.key[:, 1], b.bank.key[:, 1])
    assert torch.equal(a.redacted[:, cfg.page:], b.redacted[:, cfg.page:])


def test_tied_leaves_are_independent_of_future_beam_width():
    torch.manual_seed(468)
    cfg = Config(width=16, state_dim=8, beam=2, top_pages=2)
    model = build_arm("m1_vanilla", cfg).eval()
    batch = make_dummy_public_batch(cfg, 1, 128, 2)
    batch = replace(batch, cut=torch.tensor([[80, 128]]), archive_end=torch.tensor([80]))
    batch.tokens.fill_(40)
    batch.tokens[0, [0, 16, 32, 48]] = torch.arange(256, 260)
    batch.tokens[0, 64:80] = 45
    before = model(batch, return_trace=True)
    changed = batch.tokens.clone()
    changed[0, 127] = 20
    after = model(replace(batch, tokens=changed), return_trace=True)

    for route in (before.route, after.route):
        read = route.chosen[0, 0] & (route.kind[0, 0] == Kind.LEAF)
        assert route.ids[0, 0][read].tolist() == [0, 1]
    assert (before.logits[0, 0] - after.logits[0, 0]).abs().max().item() == 0.0


@pytest.mark.parametrize("arm", ["m4_hegel", "m6_unified"])
def test_r3_task_loss_trains_bridge_and_guard(arm):
    torch.manual_seed(1)
    cfg = Config(width=16, state_dim=8)
    batch = sample_batch("r3", batch_pairs=1, seq_len=1024, cfg=cfg, seed=1)
    model = build_arm(arm, cfg).train()
    out = model(batch.public)
    assert out.telemetry.totals["edge_scores"] > 0
    answers = batch.targets.answers[:, :, 0].flatten()
    F.cross_entropy(out.logits[:, :, 0].flatten(0, 1), answers).backward()
    bridge = model.geometry
    for param in (bridge.U_w, bridge.V_w, *bridge.gate.parameters()):
        assert param.grad is not None and torch.isfinite(param.grad).all()
        assert param.grad.abs().sum() > 0


def test_r2_reinstatement_restores_only_full_rollback_snapshot():
    cfg = Config(width=16, state_dim=8)
    batch = sample_batch("r2", batch_pairs=1, seq_len=256, cfg=cfg, seed=1).public
    # Probe immediately before the cue as well as the original shared-fact query.
    batch.cut[:, 0] = (batch.tokens == REINSTATE).long().argmax(1)

    def run(full_rollback):
        # A scope switch at the completed cue, with an intervening shared write.
        torch.manual_seed(4)
        model = build_arm("m1_hegel", cfg, {"full_rollback": full_rollback}).eval()
        with torch.no_grad():
            # Exercise both regime switches and shared writes during churn.
            model.memory.switch_head.bias.zero_()
            model.memory.shared_head.bias.fill_(1)
            model.mode_gate.bias.fill_(-8)
            return model(batch).logits

    scoped, rollback = run(False), run(True)
    assert torch.equal(scoped[:, 0], rollback[:, 0])
    assert not torch.equal(scoped[:, 1], rollback[:, 1])


@pytest.mark.parametrize("seed, expected", [
    # Removing the last exception affects only G2. A base edit affects G1 and G2.
    (1, {"versioned": 1, "full": 3, "predicate": 0}),
    (2, {"versioned": 2, "full": 3, "predicate": 2}),
])
def test_r5_dependency_invalidation_reuses_unaffected_views(monkeypatch, seed, expected):
    cfg = Config(width=16, state_dim=8, beam=2)
    batch = sample_batch("r5", batch_pairs=1, seq_len=256, cfg=cfg, seed=seed).public
    if seed == 2:
        # The two triples have identical goal order. Present the later cut first.
        batch = replace(batch, cut=batch.cut.roll(3, 1))
    for mode, invalidated in expected.items():
        torch.manual_seed(1)
        model = build_arm("m5_hegel", cfg, {"invalidation_mode": mode}).eval()
        # Observe the updated representation, even when the same DETAIL
        # tuple happens to be purchased at both cuts.
        with torch.no_grad():
            model.mode_gate.bias.fill_(-8)
        check = model.views.compute_invalidated_mask
        masks = []

        def record(stamps, changed_ids):
            mask = check(stamps, changed_ids)
            masks.append(mask)
            return mask

        monkeypatch.setattr(model.views, "compute_invalidated_mask", record)
        out = model(batch, return_trace=True)
        assert masks
        assert sum(int(mask.sum()) for mask in masks) == invalidated
        totals = out.telemetry.totals
        assert totals["edited"] == invalidated
        assert totals["verified"] == 6 - invalidated
        assert totals["inspected"] >= 6
        routed = out.route.valid.any(dim=(-2, -1))
        assert routed[batch.cut == batch.cut.max()].sum() == invalidated
        assert model.views.base_epoch == model.views.exception_epoch == 0
        # The MOD_B row contains a quoted edit. It cannot change any view.
        assert torch.equal(out.logits[0, :3], out.logits[0, 3:])
        cached = torch.eq(out.logits[1, :3], out.logits[1, 3:]).all(dim=(-2, -1))
        assert cached.tolist() == [True] * (3 - invalidated) + [False] * invalidated


def test_r5_changed_parent_invalidates_a_cached_leaf_decision(monkeypatch):
    torch.manual_seed(1)
    cfg = Config(width=16, state_dim=8, beam=1)
    model = build_arm("m5_hegel", cfg).eval()
    with torch.no_grad():
        model.mode_gate.bias.fill_(-8)
    batch = sample_batch("r5", batch_pairs=1, seq_len=256, cfg=cfg, seed=1).public
    route = model(batch, return_trace=True).route
    # Select a real dependency from the first descent, absent from the final
    # leaf allocation. The quoted row has no other cause for invalidation.
    path = route.chosen[0, 2]
    assert route.kind[0, 2][path].tolist() == [Kind.CHILD, Kind.LEAF]
    parent = route.ids[0, 2][path][0]
    depends = (route.chosen[0, :3, 0] & (route.ids[0, :3, 0] == parent)).any(-1)
    revise = model._revise_events

    def changed_parent(*args):
        edges, changed, diag = revise(*args)
        changed[3:6, 0] = parent
        return edges, changed, diag

    monkeypatch.setattr(model, "_revise_events", changed_parent)
    logits = model(batch).logits[0]
    assert torch.equal((logits[:3] != logits[3:]).any(dim=(-2, -1)), depends)


@pytest.mark.parametrize("arm", ["m5_hegel", "m6_unified"])
@torch.no_grad()
def test_future_prompt_cannot_change_earlier_multi_view_rounding(arm):
    torch.manual_seed(3)
    cfg = Config(width=16, state_dim=8, top_pages=2)
    model = build_arm(arm, cfg).eval()
    batch = sample_batch("r5", batch_pairs=1, seq_len=512, cfg=cfg, seed=19).public
    cut = int(batch.cut.min())
    future = replace(batch, tokens=batch.tokens.clone())
    future.tokens[:, cut:] = 130
    before, after = (model(b, return_trace=True) for b in (batch, future))
    early = batch.cut == cut
    assert torch.equal(before.logits[early], after.logits[early])
    for key in ("record_page", "type_private", "paid_pages"):
        assert torch.equal(before.telemetry.extra[key][early], after.telemetry.extra[key][early])
    for trace in (before.route, after.route):
        assert trace.valid[early].any()


def test_native_payload_rebinding_is_private(monkeypatch):
    torch.manual_seed(31)
    cfg = make_tiny_config(vocab_size=512, n_classes=256)
    model = build_b1_symtree(cfg).eval()
    batch = make_dummy_public_batch(cfg, batch_size=1, n_queries=1)
    # Native v2 records hold four bytes in slots 4..7 of each micro-page.
    tokens = batch.tokens % 256
    pages = tokens[:, :64].view(1, 4, cfg.page)
    pages[..., 4:8] = torch.arange(256, 272).view(1, 4, 4)
    batch = replace(batch, tokens=tokens, cut=torch.tensor([[128]]))
    rebound = tokens.clone()
    rebound[:, :64].view(1, 4, cfg.page)[..., 4:8] += 100
    attention, public, gate = [], [], []
    copy = model._copy_bytes

    def record(ids, weights, remote):
        attention.append(weights)
        return copy(ids, weights, remote)

    monkeypatch.setattr(model, "_copy_bytes", record)
    model.public.register_forward_hook(lambda _, args, output: public.append(output))
    model.mode_gate.register_forward_hook(lambda _, args, output: gate.append(output))
    before = model(batch, return_trace=True, return_snapshot=True)
    after = model(replace(batch, tokens=rebound), return_trace=True, return_snapshot=True)
    assert torch.equal(before.event_logits, after.event_logits)
    for name, field in before.state_snapshot.memory.items():
        assert torch.equal(field, after.state_snapshot.memory[name]), name
    assert torch.equal(before.route.scores, after.route.scores)
    assert torch.equal(before.route.chosen, after.route.chosen)
    assert torch.equal(before.route.ids, after.route.ids)
    for pair in (attention, public, gate):
        assert len(pair) == 2 and torch.equal(*pair)
    assert not torch.equal(before.logits, after.logits)


@pytest.mark.parametrize("vocab", [256, 512])
def test_pointer_copies_every_byte_and_uses_donor_ids(vocab):
    torch.manual_seed(4)
    cfg = make_tiny_config(vocab_size=vocab, n_classes=256)
    model = build_b0_flat(cfg).eval()
    batch = make_dummy_public_batch(cfg, batch_size=64, seq_len=32, n_queries=1)
    answers = torch.arange(256).reshape(64, 4)

    def encode(data):
        tokens = torch.full_like(batch.tokens, 40)
        if vocab == 512:
            tokens[:, 4:8] = data + 256
        else:
            tokens[:, 4:12:2] = data // 16 + 192
            tokens[:, 5:12:2] = data % 16 + 208
        return replace(batch, tokens=tokens)

    # Supply known alignments only. Neither embeddings nor the residual
    # projection have been trained on these 256 classes.
    with torch.no_grad():
        model.reader.weight.zero_()
        model.slot_bias.weight.zero_()
        model.mode_gate.weight.zero_()
        model.mode_gate.bias.fill_(8)
        model.slot.copy_(torch.eye(4, cfg.state_dim))
        repeat = 2 if vocab == 256 else 1
        model.position[4:4 + 4 * repeat] = 12 * model.slot.repeat_interleave(repeat, 0)
    host, donor = encode(answers), encode(255 - answers)
    result = model.compute_interchange(host, donor, mode="kv")
    assert torch.equal(result["host"][:, 0].argmax(-1), answers)
    assert torch.equal(result["kv"][:, 0].argmax(-1), 255 - answers)
    assert torch.equal(result["host"], result["state"])
    assert torch.equal(result["kv"], result["state+kv"])

    # A public prediction on the very same physical page cannot change.
    with torch.no_grad():
        model.mode_gate.bias.fill_(-8)
        assert torch.equal(model(host).logits[:, :, 0], model(donor).logits[:, :, 0])


def test_first_copy_loss_trains_redacted_keys_slots_and_gate():
    torch.manual_seed(21)
    cfg = make_tiny_config(vocab_size=512, n_classes=256)
    model = build_b0_flat(cfg).train()
    batch = make_dummy_public_batch(cfg, batch_size=2, seq_len=32, n_queries=1)
    batch.tokens.fill_(40)
    gold = torch.tensor([255, 1, 128, 1])
    batch.tokens[0, 5:9] = 256 + gold
    out = model(batch)
    assert torch.isfinite(out.logits).all()
    assert not out.logits[1, 0, 1:].count_nonzero()
    F.cross_entropy(out.logits[0, 0], gold).backward()
    for param in (model.reader.weight, model.slot, model.slot_bias.weight, model.position,
                  model.mode_gate.weight, model.copy_proj.weight):
        assert torch.isfinite(param.grad).all() and param.grad.norm() > 1e-6


def test_public_gather_masks_payload_and_counts_shared_positions_once():
    torch.manual_seed(7)
    cfg = make_tiny_config(local_window=3, top_pages=2, n_classes=256, vocab_size=512)
    batch = make_dummy_public_batch(cfg, batch_size=1, seq_len=64, n_queries=1)
    batch.tokens.fill_(40)
    batch.tokens[0, 3:7] = torch.tensor([256, 257, 258, 259])
    batch.tokens[0, 20] = 180
    model = build_b0_flat(cfg).eval()
    with torch.no_grad():
        model.mode_gate.weight.zero_()
        model.mode_gate.bias.fill_(-8)
    out = model(batch)
    out.logits[0, 0, 0].square().sum().backward()
    assert model.embedding.weight.grad[180].norm() > 0
    assert not model.embedding.weight.grad[192:].count_nonzero()
    assert model.public_q.weight.grad.norm() > 0
    peaks = out.telemetry.peaks
    assert peaks["joint_local"] == 3
    assert peaks["joint_route"] == 2
    assert peaks["joint_remote"] == peaks["executed_tile"] == 2 * cfg.page
    assert out.telemetry.totals["token_reads"] == 3 + 2 * cfg.page


def test_interchange_holds_host_request_fixed():
    torch.manual_seed(42)
    cfg = make_tiny_config()
    model = build_b1_symtree(cfg).eval()
    host = make_dummy_public_batch(cfg, seed=8)
    donor = make_dummy_public_batch(cfg, seed=9)
    original = {k: v.clone() for k, v in vars(host).items() if isinstance(v, torch.Tensor)}
    ref = model(host, return_snapshot=True)
    donor_state = model(donor, return_snapshot=True).state_snapshot
    assert donor_state.cut.data_ptr() != donor.cut.data_ptr()
    assert all(not t.requires_grad for t in donor_state.memory.values())
    expected = model(host, state_override=donor_state)
    results = model.compute_interchange(host, donor, mode="identity")
    torch.testing.assert_close(results["logits"], ref.logits, atol=1e-5, rtol=0)
    torch.testing.assert_close(results["host"], ref.logits)
    torch.testing.assert_close(results["state"], expected.logits)
    for mode in ("state", "kv", "state+kv", "edge", "zero", "sham"):
        actual = model.compute_interchange(host, donor, mode=mode)["logits"]
        assert actual.shape == ref.logits.shape and torch.isfinite(actual).all()
        if mode == "edge":  # B1 has no lateral edges.
            torch.testing.assert_close(actual, ref.logits)
        elif mode == "zero":
            zeros = {k: torch.zeros_like(v) for k, v in ref.state_snapshot.memory.items()}
            cleared = replace(ref.state_snapshot, memory=zeros)
            torch.testing.assert_close(actual, model(host, state_override=cleared).logits)
            assert not torch.allclose(actual, results["state"])
        elif mode != "sham":
            torch.testing.assert_close(actual, results[mode])
    for name, value in original.items():
        assert torch.equal(value, getattr(host, name)), name


@pytest.mark.parametrize("build", BUILDERS)
def test_empty_archive_fallback(build):
    cfg = make_tiny_config()
    batch = make_dummy_public_batch(cfg, seq_len=7, n_queries=2)
    batch = replace(batch, cut=torch.tensor([[0, 7], [5, 0]]), archive_end=torch.tensor([7, 0]))
    out = build(cfg)(batch, return_trace=True)
    out.check_shapes(batch, cfg)
    assert torch.isfinite(out.logits).all() and torch.isfinite(out.aux_loss)
    fallback = out.route.valid & out.route.chosen & (out.route.kind == Kind.FALLBACK)
    assert fallback.any(dim=(-2, -1)).all()
    assert out.telemetry.peaks["joint_remote"] == 0
    assert out.telemetry.peaks["joint_local"] == 7


def test_frozen_streams_and_exclusions():
    torch.manual_seed(11)
    cfg = make_tiny_config(page=64, n_slots=1, n_classes=61)
    model = build_b1_symtree(cfg).eval()
    batch = make_dummy_public_batch(cfg, seq_len=256, n_queries=2)
    frozen = FrozenStreams(
        writer=torch.randn(2, 256, 24),
        neutral_address=torch.randn(2, 128, 24),
        questions=torch.randn(2, 2, 3, 24),
        question_valid=torch.tensor([[[True, True, False], [True, False, False]]] * 2),
        excluded=torch.tensor([[True, False], [True, True]]),
    )
    batch = replace(batch, tokens=None, frozen=frozen)
    original = model._prefill(batch)
    changed = model._prefill(replace(batch, frozen=replace(frozen, writer=-frozen.writer)))
    assert not torch.equal(original.query, changed.query)
    assert torch.equal(original.archive.redacted, changed.archive.redacted)
    for key in ("key", "summary", "roles", "radius"):
        assert torch.equal(getattr(original.archive.bank, key), getattr(changed.archive.bank, key))
    out = model(batch, return_trace=True)
    out.check_shapes(batch, cfg)
    assert torch.isfinite(out.logits).all()
    chosen = out.route.chosen
    assert ((out.route.kind[0] == Kind.LEAF) & chosen[0]).any(dim=(-2, -1)).all()
    assert ((out.route.kind[1] == Kind.FALLBACK) & chosen[1]).any(dim=(-2, -1)).all()
    questions = frozen.questions.masked_fill(~frozen.question_valid[..., None], 1000)
    replay = model(replace(batch, frozen=replace(frozen, questions=questions)))
    torch.testing.assert_close(replay.logits, out.logits)
    out.logits.square().mean().backward()
    for param in (model.copy[0].weight, model.copy_proj.weight, model.public_value.weight):
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0


@pytest.mark.parametrize("block", [1, 16, 64])
def test_rival_bound_and_exact_winner(block):
    generator = torch.Generator().manual_seed(13 + block)
    scale, tau = 6.0, 0.15
    trials, pages, d = 512, 13, 6

    def sample(*shape):
        return torch.randn(trials, *shape, generator=generator, dtype=torch.float64)

    keys = sample(pages, block, d) * 0.4
    priors = sample(pages) * 0.2
    r_old, dr = sample(d) * 0.3, sample(d) * 0.2

    def dense_score(r):
        logits = (keys * r[:, None, None, :]).sum(-1)
        return scale * tau * torch.logsumexp(logits / tau, dim=-1) + priors

    old, new = dense_score(r_old), dense_score(r_old + dr)
    upper = update_upper_bound(
        old.amax(1), keys.amin((1, 2)), keys.amax((1, 2)), r_old + dr, dr,
        scale=scale, tau=tau, block_size=block, max_prior=priors.amax(1),
    )
    assert torch.isfinite(upper).all()
    assert (new.amax(1) <= upper + 1e-10).all()

    for i in range(trials):
        result = certify_or_reopen(
            keys[i, :, 0] if block == 1 else keys[i], priors[i], r_old[i], dr[i],
            int(old[i].argmax()), scale=scale, tau=tau,
        )
        assert result["certified"] ^ result["exact_fallback"]
        assert 0 <= result["reopened_count"] <= 4
        assert result["winner_idx"] == new[i].argmax()
        if result["certified"]:
            assert result["winner_score"] > result["max_rival_ub"]
        else:
            assert result["scored_count"] >= pages + 1
        torch.testing.assert_close(result["winner_score"], new[i].max())


def test_strict_certificate_and_tied_fallback():
    keys = torch.zeros(16, 3)
    priors = torch.zeros(16)
    r = torch.ones(3)
    tied = certify_or_reopen(keys, priors, r, -r, 0, scale=1.0, max_reopen_steps=0)
    assert not tied["certified"] and tied["exact_fallback"]
    assert tied["reopened_count"] == 0 and tied["scored_count"] >= len(keys)
    priors[0] = 1.0
    certain = certify_or_reopen(keys, priors, r, -r, 0, scale=1.0, max_reopen_steps=0)
    assert certain["certified"] and not certain["exact_fallback"]
    assert certain["reopened_count"] == 0 and certain["scored_count"] == 1


def test_causal_events_and_truncated_replay():
    torch.manual_seed(193)
    cfg = make_tiny_config()
    model = build_b1_symtree(cfg).eval()
    batch = make_dummy_public_batch(cfg, batch_size=1, seq_len=128)
    tokens = batch.tokens % 100
    # Two public writes inside one page, separated by a request.
    tokens[:, 64:73] = torch.tensor([6, 55, 136, 8, 55, 9, 6, 55, 132])
    cut = torch.tensor([[73, 67, 66, 128]])
    batch = replace(batch, tokens=tokens, cut=cut)
    ref = model(batch, return_snapshot=True)
    assert ref.event_pos[0, :6].tolist() == [15, 31, 47, 63, 66, 72]
    assert ref.state_snapshot.versions[0, :3].tolist() == [6, 5, 4]
    # The suffix changes the *number* of compacted events as well as tokens.
    later = tokens.clone()
    later[:, 67:] = 130
    changed = model(replace(batch, tokens=later), return_snapshot=True)
    assert torch.equal(ref.logits[:, 1:3], changed.logits[:, 1:3])
    for name, value in ref.state_snapshot.memory.items():
        assert torch.equal(value[1:3], changed.state_snapshot.memory[name][1:3])

    for j in range(3):
        length = int(cut[0, j])
        short = replace(batch, tokens=tokens[:, :length], cut=cut[:, j:j + 1],
                        valid=batch.valid[:, j:j + 1], goal_id=batch.goal_id[:, j:j + 1],
                        preference=batch.preference[:, j:j + 1], group_id=batch.group_id[:, j:j + 1])
        replay = model(short)
        torch.testing.assert_close(ref.logits[:, j:j + 1], replay.logits, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("arm", ["b0_flat", "m1_hegel", "m3_hegel"])
@torch.no_grad()
def test_event_compaction_cannot_change_earlier_rounding(arm):
    # CUDA may select different GEMMs for different event counts.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    cfg = Config(width=64, state_dim=32)
    batch = sample_batch("r2", batch_pairs=1, seq_len=256, cfg=cfg, seed=101, device=device).public
    model = build_arm(arm, cfg).to(device).eval()
    cut = int(batch.cut[0, 0])
    changed = batch.tokens.clone()
    changed[:, cut:] = 130
    a, b = (model(x, return_trace=True, return_snapshot=True)
            for x in (batch, replace(batch, tokens=changed)))
    assert b.event_pos.size(1) > a.event_pos.size(1)
    early = (a.event_pos >= 0) & (a.event_pos < cut)
    assert torch.equal(a.event_logits[early], b.event_logits[:, :early.size(1)][early])
    assert torch.equal(a.logits[:, 0], b.logits[:, 0])
    for name in ("ids", "chosen", "scores"):
        assert torch.equal(getattr(a.route, name)[:, 0], getattr(b.route, name)[:, 0])
    for name, value in a.state_snapshot.memory.items():
        stride = batch.cut.size(1)
        assert torch.equal(value[::stride], b.state_snapshot.memory[name][::stride])


def test_chunked_delta_matches_ordered_plugin_scan():
    torch.manual_seed(100)
    cfg = make_tiny_config(shells=1, state_dim=9)
    model = build_b0_flat(cfg)
    # Force the generic hook loop without changing the gate function.
    class OrderedTrigger(torch.nn.Module):
        def __init__(self, trigger):
            super().__init__()
            self.inner = trigger

        def init_state(self, batch_size, device, dtype):
            return self.inner.init_state(batch_size, device, dtype)

        def trigger(self, k, v, ctx, state, probes):
            assert probes.shape == (k.size(0), 4, cfg.state_dim)
            assert "memory.slow" in state
            return self.inner.trigger(k, v, ctx, state, probes)

    batch = make_dummy_public_batch(cfg, seq_len=1152, n_queries=6)
    cuts = torch.tensor([[0, 16, 511, 512, 528, 1152], [1152, 1024, 300, 64, 1, 0]])
    batch = replace(batch, archive_end=torch.full((2,), 1152), cut=cuts)
    fast = model(batch, return_snapshot=True)
    model.trigger = OrderedTrigger(model.trigger)
    ordered = model(batch, return_snapshot=True)
    for name, value in fast.state_snapshot.memory.items():
        torch.testing.assert_close(value, ordered.state_snapshot.memory[name], rtol=2e-5, atol=1e-6)
    torch.testing.assert_close(fast.logits, ordered.logits, rtol=2e-5, atol=1e-6)
    ordered.logits.square().mean().backward()
    assert model.trigger.inner.project.weight.grad.abs().sum() > 0


def test_m3_probe_windows_preserve_prefixes_and_gradients(monkeypatch):
    torch.manual_seed(5)
    cfg = make_tiny_config()
    model = build_arm("m3_hegel", cfg)
    events = tuple(torch.randn(2, 9, cfg.state_dim, requires_grad=True) for _ in range(3))
    counts = torch.tensor([[0, 5, 9, 5], [9, 3, 0, 2]])
    trigger = model.trigger.trigger
    seen = []

    def check(k, v, ctx, state, probes):
        step = len(seen)
        prefix = events[0][:, max(0, step - 4):step]
        assert torch.equal(probes, F.pad(prefix, (0, 0, 4 - prefix.size(1), 0)))
        seen.append(probes)
        return trigger(k, v, ctx, state, probes)

    monkeypatch.setattr(model.trigger, "trigger", check)
    memory, logits, gates, aux = model._write(events, counts, {})
    assert len(seen) == 9
    assert torch.equal(memory["memory.slow"][1], memory["memory.slow"][3])
    # The last window sees exactly four past keys, excluding the current key.
    grad, = torch.autograd.grad(seen[-1].sum(), events[0], retain_graph=True)
    assert torch.equal(grad, F.pad(torch.ones_like(seen[-1]), (0, 0, 4, 1)))
    (memory["memory.slow"].square().mean() + gates.mean() + logits.mean() + aux).backward()
    for x in events:
        assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


def test_score_bias_once_and_all_masked_plugin(monkeypatch):
    cfg = make_tiny_config()
    model = build_b0_flat(cfg)
    batch = make_dummy_public_batch(cfg, batch_size=1, n_queries=1)
    batch = replace(batch, cut=torch.tensor([[128]]))
    propose = model.topology.propose
    bias = torch.tensor([[0.25, -0.125, 0.75, 0.5]], requires_grad=True)

    def biased(*args):
        return replace(propose(*args), score_bias=bias)

    monkeypatch.setattr(model.topology, "propose", biased)
    with torch.no_grad():
        model.geometry.q_proj.weight.zero_()
    out = model(batch, return_trace=True)
    assert torch.equal(out.route.scores[0, 0], bias)
    assert out.route.chosen[0, 0, 0, 2]
    out.logits.square().sum().backward()
    assert bias.grad.abs().sum() > 0 and torch.isfinite(bias.grad).all()

    def masked(*args):
        slate = biased(*args)
        return replace(slate, valid=torch.zeros_like(slate.valid))

    monkeypatch.setattr(model.topology, "propose", masked)
    out = model(batch, return_trace=True)
    assert out.route.kind[out.route.chosen].tolist() == [Kind.FALLBACK]
    assert torch.isfinite(out.logits).all()
    assert out.telemetry.peaks["joint_remote"] == 0


def test_budget_group_is_local_to_row_and_cut():
    cfg = make_tiny_config()
    batch = make_dummy_public_batch(cfg, resource_dims=3)
    cut = torch.tensor([[128, 128, 64, 0], [128, 128, 64, 0]])
    batch = replace(batch, cut=cut, budget=torch.ones_like(batch.budget), valid=cut > 0)
    out = build_b0_flat(cfg)(batch, return_trace=True)
    route = out.route
    read = (route.chosen & (route.kind == Kind.LEAF)).sum((-1, -2))
    assert (read[:, :2].sum(1) == 1).all() and (read[:, 2] == 1).all()
    assert not route.valid[:, -1].any()
    assert out.telemetry.totals["queries"] == 6
    assert out.telemetry.totals["terminal_count"] == 6
    assert out.telemetry.totals["token_reads"] == 4 * cfg.page + 6 * cfg.local_window


@pytest.mark.parametrize("sharing, purchases", [(True, 1), (False, 2)])
def test_shared_page_charged_and_fetched_per_attachment_in_noshare(sharing, purchases):
    cfg = make_tiny_config(top_pages=2)
    model = build_b0_flat(cfg).eval()
    model.views.share_reads = sharing
    batch = make_dummy_public_batch(cfg, 1, 32, 2)
    batch = replace(batch, budget=torch.tensor([[[2., 32.]]]))
    out = model(batch, return_trace=True)
    paid = out.route.chosen & (out.route.kind == Kind.LEAF)
    assert paid.sum() == 2
    assert out.route.cost[paid].sum(0).tolist() == [purchases, cfg.page * purchases]
    assert out.telemetry.totals["token_reads"] == 2 * cfg.local_window + cfg.page * purchases


@pytest.mark.parametrize("eps_key", ["err_eps", "err"])
def test_two_hop_error_composes_before_admission(monkeypatch, eps_key):
    torch.manual_seed(1)
    cfg = make_tiny_config(beam=1, degree=1)
    model = HegelKVExecutor(cfg, enable_lateral_scaffold=True, allow_early_stop=False).eval()
    batch = make_dummy_public_batch(cfg, 1, 384, 1)
    batch = replace(batch, cut=torch.tensor([[384]]))
    propose = model.topology.propose

    def chain(bank, edges, frontier, q):
        # Twelve pages, three parents. Descend to the rightmost parent,
        # then prefer two causal lateral hops over its ordinary children.
        slate = propose(bank, edges, frontier, q)
        edge = slate.kinds == Kind.EDGE
        bias = slate.score_bias.masked_fill(edge, 100)
        bias[:, 2] += (slate.kinds[:, 2] == Kind.CHILD) * 50
        params = {eps_key: edge.float() * 0.1, "lip_L": torch.full_like(bias, 1.74)}
        return replace(slate, edge_params=params, score_bias=bias)

    monkeypatch.setattr(model.topology, "propose", chain)
    # Both one-hop bounds and the unweighted sum fit. The composed bound
    # 0.1 + 1.74 * 0.1 = 0.274 must exclude the second edge.
    for budget, expected in ((0.21, 1), (0.275, 2)):
        model.topology.err_budget = budget
        out = model(batch, return_trace=True)
        assert out.telemetry.totals["hops"] == expected
        assert out.telemetry.totals["truncations"] == 2 - expected
        assert (out.route.valid & (out.route.kind == Kind.EDGE)).sum() == expected


@pytest.mark.parametrize("cols", [0, 180])
def test_revision_and_allocation_work_are_metered(monkeypatch, cols):
    cfg = make_tiny_config()
    class InstrumentedDirectory(_Directory):
        def revise(self, *args):
            edges, changed, diag = super().revise(*args)
            return edges, changed, dict(diag, inspected_nodes=torch.tensor(95))

    model = HegelKVExecutor(cfg, topology=InstrumentedDirectory(cfg, False, False))
    batch = make_dummy_public_batch(cfg, 1, 128, 1)
    batch = replace(batch, cut=torch.tensor([[67]]))
    batch.tokens[0, 64:67] = torch.tensor([syntax.BIND_OPEN, syntax.ENTITY, syntax.BIND_CLOSE])
    allocate = model.views.allocate

    def joint_plan(*args):
        result = allocate(*args)
        model.views.last_alloc_cols = cols
        return result

    monkeypatch.setattr(model.views, "allocate", joint_plan)
    telemetry = model(batch).telemetry
    assert telemetry.totals["inspected"] == 96  # the event and 95 inspected nodes
    expected_peak = max(min(95, cfg.edge_proposals), cols)
    assert telemetry.peaks["joint_route"] == expected_peak
    assert telemetry.peaks["executed_tile"] >= cols


def test_forced_stop_is_public_only():
    cfg = make_tiny_config()
    model = HegelKVExecutor(cfg)
    with torch.no_grad():
        model.topology.stop.bias.fill_(100)
    batch = make_dummy_public_batch(cfg)
    out = model(batch, return_trace=True)
    assert out.telemetry.totals["stops"] == batch.valid.sum()
    assert out.telemetry.peaks["joint_remote"] == 0
    assert (out.route.kind[out.route.chosen] == Kind.STOP).all()
    assert torch.count_nonzero(out.logits[:, :, 1:]) == 0


def test_private_nibble_kv_interchange_keeps_host_query():
    torch.manual_seed(0)
    cfg = make_tiny_config()
    model = build_b0_flat(cfg).eval()
    batch = make_dummy_public_batch(cfg, batch_size=1, n_queries=1)
    tokens = batch.tokens % 128
    tokens[:, :64].view(1, 4, 16)[..., 4:12] = torch.arange(192, 200)
    host = replace(batch, tokens=tokens, cut=torch.tensor([[128]]))
    rebound = tokens.clone()
    rebound[:, :64].view(1, 4, 16)[..., 4:12] += 16
    expected = model(replace(host, tokens=rebound))
    donor_tokens = rebound.clone()
    donor_tokens[:, 64:] = 0
    donor = replace(host, tokens=donor_tokens, goal_id=torch.ones_like(host.goal_id))
    crossed = model.compute_interchange(host, donor, mode="kv")
    torch.testing.assert_close(crossed["kv"], expected.logits)
    assert not torch.allclose(crossed["kv"], crossed["host"])
    assert not torch.allclose(crossed["kv"], model(donor).logits)
    with pytest.raises(ValueError, match="unalignable"):
        model.compute_interchange(host, replace(donor, cut=donor.cut - 1))


def test_reopening_matches_flat_winner_at_4096():
    torch.manual_seed(215)
    cfg = make_tiny_config(beam=1)
    flat, tree = build_b0_flat(cfg), build_b1_symtree(cfg)
    tree.load_state_dict(flat.state_dict())
    tree.use_reopen = True
    batch = make_dummy_public_batch(cfg, seq_len=4096)
    batch = replace(batch, archive_end=torch.full((2,), 4096))
    expected, actual = (m.eval()(batch, return_trace=True) for m in (flat, tree))
    assert expected.telemetry.peaks["joint_route"] == 256

    def winner(route):
        leaves = route.chosen & (route.kind == Kind.LEAF)
        assert (leaves.sum((-1, -2)) == 1).all()
        return route.ids[leaves]

    assert torch.equal(winner(expected.route), winner(actual.route))
    extra = actual.telemetry.extra
    assert extra["certified"] + extra["exact_fallback"] == batch.valid.sum()
    assert extra["reopened_count"] > 0
    assert actual.telemetry.peaks["steps"] >= 5
    assert actual.telemetry.peaks["joint_remote"] == cfg.page


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_reduced_precision_writer(dtype):
    cfg = make_tiny_config()
    batch = make_dummy_public_batch(cfg)
    model = build_b1_symtree(cfg).to(dtype)
    out = model(batch, return_trace=True)
    assert out.logits.dtype == dtype and torch.isfinite(out.logits).all()
    out.logits.float().square().mean().backward()
    assert torch.isfinite(model.events.weight.grad).all()


def test_edge_only_swap_and_detached_ledger(monkeypatch):
    torch.manual_seed(241)
    cfg = make_tiny_config(beam=1, degree=1)
    model = build_b1_symtree(cfg).eval()
    index, propose = model.topology.index, model.topology.propose

    def with_links(pages, complete):
        bank, _, aux = index(pages, complete)
        node = bank.ids[..., None]
        edges = EdgeBank(
            endpoints=torch.stack((torch.zeros_like(node), node), -1),
            live=node >= 0, version=torch.ones_like(node),
            params={"delta_shift": bank.summary.unsqueeze(2)},
        )
        return bank, edges, aux

    def via_first_page(bank, edges, frontier, q):
        slate = propose(bank, edges, frontier, q)
        row, node = frontier.unbind(1)
        edge = slate.ids == 0
        shift = edges.params["delta_shift"][row, node]
        return replace(
            slate, kinds=torch.where(edge, int(Kind.EDGE), slate.kinds),
            valid=slate.valid & (~edge | edges.live[row, node]),
            score_bias=slate.score_bias + edge * 100,
            edge_params={"delta_shift": shift * edge[..., None]},
        )

    monkeypatch.setattr(model.topology, "index", with_links)
    monkeypatch.setattr(model.topology, "propose", via_first_page)
    host = make_dummy_public_batch(cfg, seed=5)
    donor = make_dummy_public_batch(cfg, seed=6)
    ref = model(host, return_snapshot=True)
    assert ref.telemetry.totals["hops"] == host.valid.sum()
    donor_edges = model(donor, return_snapshot=True).state_snapshot.edges
    assert not donor_edges.params["delta_shift"].requires_grad
    hybrid = replace(ref.state_snapshot, edges=donor_edges)
    expected = model(host, state_override=hybrid, return_snapshot=True)
    actual = model.compute_interchange(host, donor, mode="edge")["logits"]
    torch.testing.assert_close(actual, expected.logits)
    assert not torch.equal(actual, ref.logits)
    donor_edges.params["delta_shift"].zero_()
    assert expected.state_snapshot.edges.params["delta_shift"].abs().sum() > 0


@pytest.mark.parametrize("vocab", [256, 512])
def test_joint_record_copy_is_redacted_and_differentiable(vocab):
    torch.manual_seed(3)
    cfg = make_tiny_config(vocab_size=vocab, n_classes=256, top_pages=3)
    model = build_b0_flat(cfg)
    batch = make_dummy_public_batch(cfg, 1, 96, 1)
    batch = replace(batch, cut=torch.tensor([[96]]))
    # Each coordinate has a majority, but their joint mode is absent.
    data = torch.tensor([[0, 63, 64, 255], [0, 2, 1, 255], [3, 63, 1, 255]])

    def encode(values):
        ids = torch.full_like(batch.tokens, syntax.CALM)
        for page, offset in enumerate((2, 3, 4)):
            i = page * cfg.page + offset
            ids[0, i] = syntax.DETAIL
            if vocab == 512:
                ids[0, i+1:i+5] = 256 + values[page]
            else:
                ids[0, i+1:i+9:2] = 192 + values[page] // 16
                ids[0, i+2:i+9:2] = 208 + values[page] % 16
        return replace(batch, tokens=ids)

    original = encode(data)
    with torch.no_grad():
        model.mode_gate.weight.zero_()
        model.mode_gate.bias.fill_(8)
    train = model(original)
    F.cross_entropy(train.logits[0, 0], data[0]).backward()
    assert model.reader.weight.grad.norm() > 0
    with torch.no_grad():
        model.eval()
        # Equal public scores make independent marginal modes a hybrid.
        model.slot.zero_()
        model.slot_bias.weight.zero_()
        model.public_q.weight.zero_()
        model.public_q.bias.zero_()
        host = model(original, return_trace=True)
        donor = model(encode(255 - data), return_trace=True)
    winner = host.telemetry.extra["record_page"].item()
    assert winner >= 0
    assert torch.equal(host.logits[0, 0].argmax(-1), data[winner])
    assert torch.equal(donor.logits[0, 0].argmax(-1), 255 - data[winner])
    assert torch.equal(host.route.scores, donor.route.scores)
    assert torch.equal(host.route.chosen, donor.route.chosen)
    assert torch.equal(host.telemetry.extra["record_page"], donor.telemetry.extra["record_page"])


def test_reinstate_requires_the_closing_token():
    cfg = make_tiny_config()
    model = build_arm("m1_hegel", cfg)
    batch = make_dummy_public_batch(cfg, 1, 64, 1)
    batch.tokens.fill_(syntax.CALM)
    batch.tokens[0, 32:35] = torch.tensor([REINSTATE, syntax.ENTITY, syntax.BIND_CLOSE])
    h = torch.zeros(1, 64, cfg.width)
    for cut in (33, 34, 35):
        _, positions, _, resets = model._event_stream(batch, h, torch.tensor([[cut]]))
        assert resets == ({2: [0]} if cut == 35 else {})
        assert positions.tolist() == [[15, 31] + ([34] if cut == 35 else [])]


def test_revision_fold_orders_completions_and_preserves_cut_rows():
    cfg = make_tiny_config()

    class CountingTopology(_Directory):
        def revise(self, bank, edges, k, v, context, memory):
            self.events.append(k.detach().clone())
            return replace(edges, version=edges.version + 1), bank.ids[:, :1], {}

    topology = CountingTopology(cfg, False, False, lateral=True)
    topology.events = []
    model = HegelKVExecutor(cfg, topology=topology)
    batch = make_dummy_public_batch(cfg, 1, 128, 3)
    batch.tokens.fill_(syntax.CALM)
    tail = [syntax.LIVE_REF, 49, 48, syntax.COPY_SNAP, 50, 49,
            syntax.LOCAL, 49, 112, 158, syntax.LOCAL, 49, 112, 159,
            syntax.REVOKED, 51, syntax.BIND_OPEN, 52, 48, 112, 160, syntax.BIND_CLOSE]
    batch.tokens[0, 64:86] = torch.tensor(tail)
    batch = replace(batch, cut=torch.tensor([[86, 70, 85]]))
    h = model.conv(model._frontend(batch)[0])
    (keys, _, _), positions, _, _ = model._event_stream(batch, h, batch.cut)
    out = model._prefill(batch)
    assert len(topology.events) == 6
    for event, pos in zip(topology.events, [66, 69, 73, 77, 79, 85]):
        expected = keys[:, :positions.size(1)][positions == pos].expand(int((batch.cut > pos).sum()), -1)
        assert torch.equal(event, expected)
    assert (out.changed_ids >= 0).sum(1).tolist() == [6, 2, 5]
    assert out.state.edges.version.amax((1, 2)).tolist() == [7, 3, 6]


@pytest.mark.parametrize("inner_error,expected", [(.5, [1, 2]), (.8, [1])])
def test_gateway_purchase_and_reverse_bound(monkeypatch, inner_error, expected):
    outer = reverse_bound(0., 1., .1, 2.)
    offset, gain = reverse_bound(*outer, .8, 1.)
    assert offset == pytest.approx(1.7) and gain == 2.
    assert .1 + .8 <= 1.5 < offset
    cfg = Config(width=16, state_dim=8, beam=1, degree=1, top_pages=2)
    model = HegelKVExecutor(cfg, enable_lateral_scaffold=True, allow_early_stop=False).eval()
    batch = make_dummy_public_batch(cfg, 1, 128, 1)
    batch = replace(batch, cut=torch.tensor([[128]]), budget=torch.tensor([[[2., 32.]]]))
    propose = model.topology.propose

    def gateway(bank, edges, frontier, q):
        slate = propose(bank, edges, frontier, q)
        node = frontier[:, 1, None]
        root = node == 4
        ids = torch.where(root, 1, 2).expand_as(slate.ids)
        valid = (node != 2) & (torch.arange(ids.size(1)) == 0)
        params = {"err_eps": torch.where(root, .1, inner_error).expand_as(ids),
                  "lip_L": torch.where(root, 2., 1.).expand_as(ids)}
        return replace(slate, ids=ids, kinds=torch.full_like(ids, Kind.EDGE),
                       valid=valid, edge_params=params)

    monkeypatch.setattr(model.topology, "propose", gateway)
    out = model(batch, return_trace=True)
    leaves = out.route.chosen & (out.route.kind == Kind.LEAF)
    assert out.route.ids[leaves].tolist() == expected
    assert out.telemetry.extra["trunc_err"] == out.telemetry.totals["truncations"] == 2 - len(expected)
    assert out.route.cost[leaves].sum(0).tolist() == [len(expected), 16 * len(expected)]


def _compact_chain(cfg):
    batch = make_dummy_public_batch(cfg, 1, 128, 3)
    batch.tokens.zero_()
    a, b, e = 48, 49, 50

    def vec(*v):
        return [syntax.VALUE + 30 + x for x in v]

    # Both affine maps are identity. B has a unit initial residual.
    def edge(src, dst, residual):
        return [syntax.BIND_OPEN, src, dst, *vec(residual, 0, 0, 0),
                *vec(7, 7, 7, 7), *vec(8, 10, 12, 14), syntax.BIND_CLOSE]

    negative = vec(-7, -7, -7, -7)
    for page, packet in enumerate((
        edge(b, e, 0),
        [syntax.CALIBRATE, a, b, *negative, b, e, *negative, syntax.BIND_CLOSE],
        [syntax.REC_OPEN, a, *vec(1, 0, 0, 0), syntax.CALIBRATE, *vec(1, 3, 5, 7), syntax.REC_CLOSE],
        edge(a, b, 1),
    )):
        batch.tokens[0, page * 16:page * 16 + len(packet)] = torch.tensor(packet)
    query = [syntax.QUERY_OPEN, e, syntax.REL, syntax.QUERY_CLOSE]
    tail = [syntax.LIVE_REF, b, a, syntax.LIVE_REF, e, b, *query,
            syntax.LOCAL, b, syntax.REL, *vec(-1), *query,
            syntax.BIND_OPEN, 51, a, syntax.REL, *vec(2), syntax.BIND_CLOSE, *query]
    batch.tokens[0, 64:64 + len(tail)] = torch.tensor(tail)
    return replace(batch, cut=torch.tensor([[74, 82, 92]]), goal_id=torch.zeros_like(batch.goal_id))


@torch.no_grad()
def test_paid_compact_chain_witness_cut_and_interventions():
    torch.manual_seed(7)
    cfg = Config(width=16, state_dim=8, top_pages=4)
    batch = _compact_chain(cfg)
    model = build_arm("m4_hegel", cfg).eval()
    model.allow_early_stop = False
    model.public[-1].weight.zero_()
    model.public[-1].bias.zero_()

    def answers(logits):
        return (logits[0, :, 0].argmax(-1) - 30).tolist()

    host = model(batch, return_snapshot=True)
    assert answers(host.logits) == [2, 0, 1]
    changed = model.compute_edge_single(batch)
    assert answers(changed["ab"]) == [2, 0, 0]
    assert answers(changed["be"]) == [2, 2, 2]
    # Same request and edits, but the donor carries a downstream snapshot.
    donor = replace(batch, tokens=batch.tokens.clone())
    donor.tokens[0, 67] = syntax.COPY_SNAP
    assert torch.equal(model.compute_interchange(batch, donor, mode="edge")["edge"], changed["be"])
    assert torch.equal(model(donor, state_override=host.state_snapshot).logits, host.logits)
    donor.tokens[0, 3] += 1  # Donor E residual, retaining host BE permission for KV.
    crossed = model.compute_interchange(batch, donor, mode="kv")
    assert answers(crossed["kv"]) == [3, 1, 2]
    assert answers(crossed["state+kv"]) == [3, 3, 3]
    bad = replace(batch, tokens=batch.tokens.clone())
    bad.tokens[0, 16 + 9] += 3  # BE witness contradicts the support.
    assert not model(bad).logits[:, :, 0].count_nonzero()
    bad.tokens[0, 16 + 9] = 288  # A private token is never a witness.
    assert not model(bad).logits[:, :, 0].count_nonzero()
    future = replace(batch, tokens=batch.tokens.clone())
    future.tokens[:, 74:] = 130
    assert torch.equal(model(future).logits[:, 0], host.logits[:, 0])
    revoked = replace(batch, tokens=batch.tokens.clone())
    revoked.tokens[0, 82:88] = torch.tensor([syntax.REVOKED, 50, 0, 0, 0, 0])
    assert not model(revoked).logits[0, 2, 0].count_nonzero()
    # All four pages are required, independent of how the router ranks them.
    limited = replace(batch, budget=torch.tensor([[[3., 48.]]]))
    assert not model(limited).logits[:, :, 0].count_nonzero()


def test_seven_pair_support_requires_contiguous_purchases_and_good_witnesses():
    # The block starts at page offset 15. Six distinct pages are necessary.
    x = torch.cat((torch.zeros(1, 4), torch.eye(4), torch.ones(2, 4))).long()
    ids = torch.zeros(96, dtype=torch.long)
    ids[:7] = torch.tensor([syntax.REC_OPEN, 48, 159, 158, 158, 158, syntax.REC_CLOSE])
    edge = [syntax.BIND_OPEN, 48, 49, 158, 158, 158, 158]
    for i, point in enumerate((x + 158).tolist()):
        edge.extend([*point, syntax.SEP if i < 5 else syntax.CALIBRATE, *point])
    ids[15:86] = torch.tensor([*edge, syntax.BIND_CLOSE])
    tail = torch.tensor([[syntax.LIVE_REF, 49, 48, syntax.QUERY_OPEN, 49, syntax.REL, syntax.QUERY_CLOSE]])

    def decode(pages):
        tokens = ids.view(6, 16)[pages]
        return _public_observations(tokens[None], torch.tensor([pages]), tail, None, torch.zeros(1), 61)

    pages = [4, 2, 5, 1, 3, 0]
    assert decode(pages).argmax() == 31
    assert not decode(pages[1:]).count_nonzero()
    ids[84] += 1
    assert not decode(pages).count_nonzero()


@pytest.mark.parametrize("packed", [True, False])
def test_r5_public_arithmetic_with_quoted_and_operative_updates(packed):
    k = 2 if packed else 3
    cfg = Config(width=16, state_dim=8, top_pages=k)
    model = build_b0_flat(cfg).eval()
    batch = make_dummy_public_batch(cfg, 1, 128, 5)
    key = [52, 113]
    x, y, delta = 48, 20, 5
    base, other = [syntax.BASE, 128+x], [syntax.SHARED, 128+y]
    facts = [[*base, *other]] if packed else [base, other]
    batch.tokens.zero_()
    for i, fact in enumerate(facts):
        record = [syntax.REC_OPEN, *key, *fact, syntax.REC_CLOSE]
        batch.tokens[0, 16*i:16*i+len(record)] = torch.tensor(record)
    offset = (k-1)*16
    batch.tokens[0, offset:offset+5] = torch.tensor([syntax.EXCEP_OPEN, *key, 128+delta, syntax.EXCEP_CLOSE])
    query = [syntax.QUERY_OPEN, *key, syntax.QUERY_CLOSE]
    delete = [syntax.EXCEP_OPEN, *key, syntax.REVOKED, syntax.EXCEP_CLOSE]
    tail = [*query, syntax.MOD_B, *delete, *query, syntax.MOD_A, *delete, *query,
            syntax.MOD_A, syntax.BIND_OPEN, *key, syntax.BASE, 129, syntax.BIND_CLOSE, *query]
    batch.tokens[0, 64:64+len(tail)] = torch.tensor(tail)
    batch = replace(batch, cut=torch.tensor([[68, 68, 78, 88, 99]]),
                    goal_id=torch.tensor([[1, 2, 2, 2, 1]]), archive_end=torch.tensor([k * 16]),
                    budget=torch.tensor([[[6., 96.]]]))
    out = model(batch)
    assert out.logits[0, :, 0].argmax(-1).tolist() == [4, 41, 41, 4, 21]
    out.logits[:, :, 0].sum().backward()
    assert model.public[0].weight.grad.norm() > 0
    assert model.observation_gain.grad > 0


def test_observation_fits_and_modular_convolution_are_differentiable():
    steps = torch.tensor([[1., 3., 5., 7.]])
    y0 = torch.full((1, 4), 7., requires_grad=True)
    u, c, _ = fit_compact(steps, y0, y0.detach() + steps)
    torch.testing.assert_close(u[0], torch.eye(4), atol=1e-4, rtol=0)
    x = torch.cat((torch.zeros(1, 4), torch.eye(4), torch.ones(2, 4)))[None]
    y = x.clone().requires_grad_()
    v, bias, error = fit_seven(x, y, torch.tensor([[True] * 5 + [False] * 2]))
    assert error < 1e-5
    px = torch.eye(64)[62].requires_grad_()
    result = circular_add(px, torch.eye(64)[5])
    assert result.argmax() == 3
    (c.sum() + v.sum() + bias.sum() + result[3]).backward()
    for item in (y0, y, px):
        assert torch.isfinite(item.grad).all() and item.grad.norm() > 0
    assert not y.grad[:, 5:].count_nonzero()
