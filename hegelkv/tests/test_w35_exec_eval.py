"""Regression tests for public routing, physical read interventions and paired evaluation."""
from dataclasses import replace
import json

import pytest
import torch

from hegelkv import bench_suite as syntax, train_eval
from hegelkv.executor import HegelKVExecutor, _Trigger
from hegelkv.interface import Config, Kind
from hegelkv.metrics import TelemetryAccumulator, compute_summary_metrics
from hegelkv.testing import make_dummy_public_batch, make_tiny_config
from hegelkv.train_eval import _Evaluation, build_arm


@torch.no_grad()
def test_joint_route_before_peer_pruning_and_destination_dedup(monkeypatch):
    cfg = make_tiny_config(beam=2, top_pages=2)
    batch = replace(make_dummy_public_batch(cfg, 1, 256, 1), cut=torch.tensor([[256]]))
    model = HegelKVExecutor(cfg, enable_lateral_scaffold=True, allow_early_stop=False).eval()
    model.topology.err_budget = float("inf")
    propose = model.topology.propose

    def duplicate_leaf(*args):
        slate = propose(*args)
        ids = slate.ids.clone()
        ids[:, 1] = ids[:, 0]
        return replace(slate, ids=torch.where(slate.kinds == Kind.LEAF, ids, slate.ids))

    monkeypatch.setattr(model.topology, "propose", duplicate_leaf)
    out = model(batch, return_trace=True)
    # The two active parents each score four children and one peer. Both
    # peers and one duplicate child per parent disappear from the trace.
    assert out.route.valid.sum(-1).flatten().tolist() == [2, 6]
    assert out.telemetry.peaks["joint_route"] == 10


def test_standalone_transport_learns_without_changing_direct_scores(monkeypatch):
    torch.manual_seed(1)
    cfg = Config(width=16, state_dim=8, beam=1)
    batch = replace(make_dummy_public_batch(cfg, 1, 1024, 1), cut=torch.tensor([[1024]]))
    model = HegelKVExecutor(cfg, enable_lateral_scaffold=True, allow_early_stop=False)
    model.topology.err_budget = float("inf")
    with torch.no_grad():
        model.topology.edge_bias.fill_(-20)
    score = model.geometry.score
    transport = torch.zeros(cfg.state_dim, requires_grad=True)

    def direct(q, slate):
        scores, tq, guard, loss = score(q, slate)
        peer = slate.edge_params["standalone_peer"]
        assert torch.equal(peer & slate.valid, (slate.kinds == Kind.EDGE) & slate.valid)
        return scores, tq + peer[..., None] * transport, guard, loss

    monkeypatch.setattr(model.geometry, "score", direct)
    result = model(batch, return_trace=True)
    assert result.telemetry.totals["hops"] == 0 < result.telemetry.totals["edge_scores"]
    result.logits.sum().backward()
    assert torch.isfinite(transport.grad).all() and transport.grad.abs().sum() > 0
    with torch.no_grad():
        transport.fill_(5)
        changed = model(batch, return_trace=True)
    assert torch.equal(result.logits, changed.logits)
    assert torch.equal(result.route.scores, changed.route.scores)
    assert torch.equal(result.route.chosen, changed.route.chosen)


@torch.no_grad()
def test_default_trigger_and_effective_write_population_under_fp16():
    cfg = make_tiny_config()
    trigger = _Trigger(cfg).half()
    trigger.project.weight.zero_()
    trigger.project.weight[0, 0] = 1
    trigger.project.bias.zero_()
    x = torch.zeros(2, cfg.state_dim, dtype=torch.float16)
    x[:, 0] = torch.tensor([-57.5, -8.])
    with torch.autocast("cpu", dtype=torch.float16):
        gate, raw, _, _ = trigger.trigger(x, x, x, {}, None)
    assert gate.dtype == raw.dtype == torch.float32
    assert 0 < gate[0, 0] < 1e-4 < gate[1, 0]
    torch.testing.assert_close(gate[:, 0], x[:, 0].float().sigmoid() * .5, atol=0, rtol=0)

    model = build_arm("b0_flat", cfg).eval()
    model.trigger.project.weight.zero_()
    model.trigger.project.bias.zero_()
    batch = replace(make_dummy_public_batch(cfg, 1, 64, 1), archive_end=torch.tensor([48]))
    acc = TelemetryAccumulator()
    for logit, cut in [(-57.5, 16), (-8., 48)]:
        model.trigger.project.bias[0] = logit
        with torch.autocast("cpu", dtype=torch.float16):
            out = model(replace(batch, cut=torch.tensor([[cut]])))
        assert out.event_logits.dtype == torch.float32
        assert out.telemetry.extra["gate_mean"] > 0
        acc.update(out.telemetry)
    metrics = compute_summary_metrics(acc)
    assert acc.totals["eligible"] == 4
    assert metrics["write_rate"] == 1
    assert metrics["effective_write_rate_1e4"] == .75


@torch.no_grad()
def test_effective_write_threshold_is_strict_and_ignores_padding(monkeypatch):
    cfg = make_tiny_config()
    batch = replace(make_dummy_public_batch(cfg, 2, 128, 1), cut=torch.tensor([[16], [48]]))
    model = build_arm("b1_symtree", cfg).eval()
    write = model._write

    def boundary_gates(*args):
        memory, logits, gates, aux = write(*args)
        gates.fill_(1)
        gates[0, 0] = 1e-4
        gates[1, :3] = torch.tensor([[0., -2e-4], [1e-5, 0.], [0., 0.]])
        return memory, logits, gates, aux

    monkeypatch.setattr(model, "_write", boundary_gates)
    tel = model(batch).telemetry
    assert tel.totals["eligible"] == 4 and tel.totals["writes"] == 3
    assert tel.extra["effective_write_rate_1e4"] == .25


@pytest.mark.parametrize("share", [True, False])
@torch.no_grad()
def test_physical_page_counters_are_sums(share):
    torch.manual_seed(717)
    cfg = make_tiny_config()
    batch = make_dummy_public_batch(cfg, 1, 32, 3)
    model = build_arm("m5_hegel", cfg, {"share_reads": share}).eval()
    out = model(batch, return_trace=True)
    attachments = (out.route.chosen & (out.route.kind == Kind.LEAF)).sum().item()
    assert attachments > 1
    acc = TelemetryAccumulator()
    for _ in range(2):
        acc.update(out.telemetry)
    assert acc.extra["leaf_attachments"] == 2 * attachments
    assert acc.extra["distinct_group_pages"] == 2
    assert acc.extra["fetched_pages"] == 2 * (1 if share else attachments)


@pytest.mark.parametrize("arm", ["m2_hegel", "m4_hegel"])
@torch.no_grad()
def test_physical_edge_drop_replays_one_selected_slot_per_request(arm, monkeypatch):
    torch.manual_seed(7)
    cfg = Config(width=16, state_dim=8, top_pages=2)
    batch = syntax.sample_batch("r3", batch_pairs=1, seq_len=512, cfg=cfg, seed=7, split="test")
    model = build_arm(arm, cfg).eval()
    if arm == "m4_hegel":
        model.topology.edge_bias.fill_(10)
    cell = _Evaluation("r3")
    pred, labels = cell.update(batch.public, batch.targets, model(batch.public))
    read = model._read
    reads = []

    def observe(public, prefill, archive, state, *args, **kwargs):
        out = read(public, prefill, archive, state, *args, **kwargs)
        if len(reads) < 3:
            reads.append((prefill, state.edges, out))
        return out

    monkeypatch.setattr(model, "_read", observe)
    cell.interchange(model, batch.public, pred, labels, 1, seed=19, cfg=cfg, targets=batch.targets)
    summary = cell.summary()["physical_edge_drop"]
    (h, edges, base), (h1, single, dropped), (h2, off, disabled) = reads
    assert h is h1 is h2 and edges.params is single.params is off.params
    assert "relation_links" in edges.params
    assert ("standalone_peer" in edges.params) == (arm == "m4_hegel")
    assert not off.live.any() and not disabled.telemetry.totals["hops"]
    route = base.route
    hops = route.chosen & (route.kind == Kind.EDGE)
    first = base.telemetry.extra["first_edge"].flatten()
    assert torch.equal(first >= 0, hops.any((-1, -2)).flatten())
    assert 0 < summary["queries_with_hop"] == (first >= 0).sum() < first.numel()
    row, col = (edges.live != single.live).flatten(1).nonzero(as_tuple=True)
    assert torch.equal(row, (first >= 0).nonzero().flatten())
    assert torch.equal(col, first[row])
    # The disabled donor must be among the selected edges at the first hop.
    donor = edges.endpoints.flatten(1, 2)[row, col, 0]
    ids = torch.where(h.archive.leaf, h.archive.page, h.archive.bank.ids)[row, donor]
    step = hops.flatten(0, 1)[row].any(-1).long().argmax(-1)
    assert ((route.ids.flatten(0, 1)[row, step] == ids[:, None])
            & hops.flatten(0, 1)[row, step]).any(-1).all()
    assert summary["no_hop_flips"] == 0
    assert summary["delta_acc"] == summary["acc_before"] - summary["acc_after"]
    before, after, all_off = (r.logits[:, :, 0].argmax(-1) for r in (base, dropped, disabled))
    assert summary["pred_flips"] == before.ne(after).sum()
    assert summary["df_flips"] == (before.ne(after) & (batch.targets.slice_id >= 2)).sum()
    assert summary["all_off_flips"] == before.ne(all_off).sum()
    assert summary["all_off_acc"] == pytest.approx(all_off.eq(labels[..., 0]).float().mean().item())
    pages = [r.telemetry.extra["paid_pages"].sort(-1).values for r in (base, dropped)]
    assert summary["paid_changed"] == pages[0].ne(pages[1]).any(-1).sum()


def _address_batch(cfg):
    batch = make_dummy_public_batch(cfg, 1, 160, 1)
    e, r = syntax.ENTITY + 17, syntax.REL + 4
    tokens = batch.tokens
    tokens.fill_(syntax.CALM)
    tokens[0, :6] = torch.tensor([syntax.REC_OPEN, e, r + 1, syntax.MACRO, 145, syntax.REC_CLOSE])
    tokens[0, 16:18] = torch.tensor([e, r])  # Unmarked dense noise.
    tokens[0, 96:105] = torch.tensor([syntax.REC_OPEN, e, r, syntax.DETAIL, 257, 258, 259, 260, syntax.REC_CLOSE])
    tokens[0, 112:117] = torch.tensor([syntax.EXCEP_OPEN, e, r, syntax.REVOKED, syntax.EXCEP_CLOSE])
    tokens[0, 128:132] = torch.tensor([syntax.QUERY_OPEN, e, r, syntax.QUERY_CLOSE])
    return replace(batch, archive_end=torch.tensor([128]), cut=torch.tensor([[132]]),
                   budget=torch.full_like(batch.budget, 16.))


@pytest.mark.parametrize("arm", ["b0_flat", "b1_symtree", "m5_vanilla", "m5_hegel"])
@torch.no_grad()
def test_public_address_sketch_exact_bonus_and_private_invariance(arm):
    torch.manual_seed(2)
    cfg = Config(width=16, state_dim=8, top_pages=2)
    batch = _address_batch(cfg)
    model = build_arm(arm, cfg).eval()
    model.geometry.q_proj.weight.zero_()
    model.allow_early_stop = False
    assert not model.use_address_sketch
    assert model._prefill(batch).archive.address_sketch is None
    default = model(batch, return_trace=True)
    model.use_address_sketch = False
    disabled = model(batch, return_trace=True)
    assert torch.equal(default.logits, disabled.logits)
    assert not disabled.route.scores.any()
    model.use_address_sketch = True
    archive = model._prefill(batch).archive
    hashes = [(17 * 17 + 4) % 128, 128 + (17 + 31 * 4) % 127]
    assert archive.address_sketch[0, 6].nonzero().flatten().tolist() == hashes
    route = model(batch, return_trace=True).route
    match = ((route.kind == Kind.LEAF) & ((route.ids == 6) | (route.ids == 7)))
    if arm != "b0_flat":
        match |= (route.kind == Kind.CHILD) & (route.ids == 9)
    assert match.sum() == (2 if arm == "b0_flat" else 3)
    assert torch.equal(route.scores, 8. * match)
    other = batch.tokens.clone()
    private = syntax.payload_mask(other)
    other[private] = 511 - (other[private] - 256)
    changed = replace(batch, tokens=other)
    assert torch.equal(archive.address_sketch, model._prefill(changed).archive.address_sketch)
    rebound = model(changed, return_trace=True).route
    for name in vars(route):
        assert torch.equal(getattr(route, name), getattr(rebound, name))
    if arm == "b1_symtree":
        model.use_reopen = True
        assert model(batch, return_trace=True).telemetry.extra["paid_pages"][0, 0, 0] == 6


@pytest.mark.parametrize("arm", ["b1_symtree", "m2_vanilla", "m2_hegel"])
@torch.no_grad()
def test_address_sketch_masks_partial_pages_and_future_siblings(arm):
    cfg = Config(width=16, state_dim=8)
    batch = _address_batch(cfg)
    model = build_arm(arm, cfg, use_address_sketch=True).eval()
    # Page six already contains a full header but has not closed at this cut.
    early = replace(batch, cut=torch.tensor([[105]]))
    archive = model._prefill(early).archive
    assert not archive.address_sketch[..., (17 * 17 + 4) % 128].any()
    assert not archive.address_sketch[~archive.visible].any()
    full = model._prefill(batch).archive
    root = (full.bank.span[0, :, 1] - full.bank.span[0, :, 0]).argmax()
    assert full.address_sketch[0, root, (17 * 17 + 4) % 128]


@pytest.mark.parametrize("regime", ["r1", "r4", "r5"])
@torch.no_grad()
def test_native_public_headers_and_query_suffixes(regime):
    cfg = Config(width=16, state_dim=8, vocab_size=256, local_window=3)
    batch = syntax.sample_batch(regime, batch_pairs=1, seq_len=512, cfg=cfg, seed=11)
    model = build_arm("b0_flat", cfg, use_address_sketch=True).eval()
    model.geometry.q_proj.weight.zero_()
    route = model(batch.public, return_trace=True).route
    # The first world quotes the alias, keeping each requested address intact.
    for query, page in enumerate(batch.targets.gold_pages[0].tolist()):
        scores = route.scores[0, query]
        if page >= 0:
            assert scores[route.ids[0, query] == page].item() == 8
        elif regime == "r4":
            assert not scores.any()  # ROOT and MID have no relation field.


def test_r5_all_preferences_share_scenes_and_report_paired_hypervolume(monkeypatch):
    args = ["--arm", "m5_hegel", "--regime", "r5", "--variant", "packed", "--device", "cpu",
            "--width", "16", "--state-dim", "8", "--steps", "0", "--eval-lens", "256",
            "--eval-pairs", "2", "--batch-pairs", "2", "--diag-prefix-pairs", "1",
            "--interchange-pairs", "0", "--top-pages", "2"]
    defaults = train_eval._parse_args(args)
    assert not defaults.public_address_sketch and not defaults.r5_eval_all_prefs
    updates, reports = [], []
    update = _Evaluation.update

    def observe(cell, public, targets, result, first_row):
        updates.append((public, targets))
        return update(cell, public, targets, result, first_row)

    monkeypatch.setattr(_Evaluation, "update", observe)
    monkeypatch.setattr(train_eval, "_write_json", lambda path, data: reports.append(json.loads(json.dumps(data))))
    train_eval.main([*args, "--public-address-sketch", "--r5-eval-all-prefs"])
    expected = torch.tensor([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [.5, .5, 0.],
                             [.5, 0., .5], [0., .5, .5], [1/3, 1/3, 1/3]])
    assert len(updates) == 14
    assert len(reports) == 2
    for start in (0, 7):
        for (public, targets), pref in zip(updates[start:start + 7], expected):
            assert public.tokens is updates[start][0].tokens and targets is updates[start][1]
            assert torch.equal(public.preference, pref.expand_as(public.preference))
    for pairs, report in enumerate(reports, 1):
        assert report["public_address_sketch"] and report["r5_eval_all_prefs"]
        result = report["eval_results"]["256"]["r5"]
        assert result["pairs"] == pairs and result["pair_evaluations"] == 7 * pairs
        assert result["queries"] == 7 * pairs * 12
        points = [row["accuracy"] for row in result["by_preference"]]
        assert len(points) == 7
        assert 0 <= result["pareto_hypervolume_3d"] == train_eval.pareto_hypervolume_3d(points) <= 1
        assert result["worst_goal_floor"] == max(map(min, points))


def test_commit_sha_falls_back_to_environment(monkeypatch):
    def missing_git(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setenv("HEGELKV_COMMIT_SHA", "abc1234")
    monkeypatch.setattr(train_eval.subprocess, "check_output", missing_git)
    assert train_eval._commit_sha() == "abc1234"
