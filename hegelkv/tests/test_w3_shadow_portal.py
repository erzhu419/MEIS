"""CPU invariants for the standalone Wave 3 shadow portal and paired runner."""
from dataclasses import replace
import json
import math

import pytest
import torch

from hegelkv import bench_suite as syntax
from hegelkv import train_eval as te
from hegelkv.interface import Config, Kind
from hegelkv.v4.track3b_moe_curvature import build_track3b_arm
from hegelkv.v4.w3.contracts import assert_finite_json
from hegelkv.v4.w3.run_t8a_shadow import _parse_args, main
from hegelkv.v4.w3.shadow_portal import (
    ARMS, _permute, build_shadow_arm, chart_balance_loss, export_stripped_vertical, shadow_increment,
)


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        torch.set_num_threads(threads)


@pytest.fixture
def cfg():
    return Config(width=16, state_dim=8, top_pages=1)


@pytest.fixture
def batch(cfg):
    return syntax.sample_batch("r4", batch_pairs=1, seq_len=1024, cfg=cfg, seed=401 << 32)


def _model(arm, cfg, **kwargs):
    torch.manual_seed(401)
    return build_shadow_arm(arm, cfg, **kwargs)


def _run_gradients(model, batch):
    model.zero_grad(set_to_none=True)
    slates = []
    if model.shadow is None:
        result = model(batch.public, return_trace=True)
    else:
        with model.shadow.register_forward_hook(lambda _m, _args, out: slates.append(out)):
            result = model(batch.public, return_trace=True)
    spans = te._candidate_spans(result.route, model.cfg, batch.public, "balanced")
    loss = te.compute_total_loss(result, batch.targets, model.cfg, public=batch.public,
                                 candidate_spans=spans, lambda_route=1.)
    loss.backward()
    grads = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
    assert all(g.isfinite().all() for g in grads.values())
    return result, grads, slates


def test_counterfactual_only_differentiates_scores():
    torch.manual_seed(41)
    s = torch.randn(2, 3, requires_grad=True)
    e = torch.randn(2, 2, requires_grad=True)
    f = torch.randn(2, 3, 4, requires_grad=True)
    g = torch.randn(2, 2, 4, requires_grad=True)
    mask = torch.tensor([[True, False, True], [True, True, True]])
    legal = torch.tensor([[False, True], [False, False]])
    args = s, f, mask, e, g, legal
    delta = shadow_increment(*args, shadow_lambda=.7)
    assert delta.count_nonzero() == 0
    assert not shadow_increment(*args, shadow_mode="null").requires_grad
    ds, de, df, dg = torch.autograd.grad(delta.sum(), (s, e, f, g), allow_unused=True)
    assert df is dg is None
    assert ds[1].count_nonzero() == de[1].count_nonzero() == 0
    a, b = s[0, mask[0]], f[0, mask[0]].detach()
    ab = torch.cat((a, e[0, 1:])).softmax(0) @ torch.cat((b, g[0, 1:].detach()))
    expected = .7 * (ab - a.softmax(0) @ b)
    torch.testing.assert_close((ds, de), torch.autograd.grad(expected.sum(), (s, e)))


@pytest.mark.parametrize("arm", ARMS)
def test_seeded_backbone_and_rng(arm, cfg):
    torch.manual_seed(401)
    wave1 = build_track3b_arm("t3b_mixed_curv", cfg)
    rng = torch.get_rng_state()
    model = _model(arm, cfg)
    assert torch.equal(torch.get_rng_state(), rng)
    state = model.state_dict()
    for name, t in wave1.state_dict().items():
        if name == "geometry.raw_c" and arm.startswith("fixed_"):
            assert not model.geometry.raw_c.requires_grad
            assert model.geometry.curvatures_list() == [1.] * 4
            assert model.geometry.W_chart.out_features == 4
        else:
            assert torch.equal(t, state[name]), name


@pytest.mark.parametrize("arm", ["mixed_S", "mixed_Z", "mixed_B", "mixed_SB", "fixed_S"])
@pytest.mark.parametrize("training", [True, False])
def test_vertical_forward_and_zero_hard_hops(cfg, batch, arm, training):
    control = _model("fixed_V" if arm == "fixed_S" else "mixed_V", cfg).train(training)
    candidate = _model(arm, cfg).train(training)
    v = control(batch.public, return_trace=True)
    out = candidate(batch.public, return_trace=True, return_snapshot=True)
    assert (out.logits - v.logits).abs().max().item() == 0.
    for name, tensor in vars(v.route).items():
        assert torch.equal(tensor, getattr(out.route, name)), name
    assert out.state_snapshot.edges is None
    assert not (out.route.kind == Kind.EDGE).any()
    counts = out.telemetry.totals
    assert counts["hops"] == counts["edge_scores"] == 0
    assert bool(counts["shadow_proposals"]) == (training and arm != "mixed_B")
    assert counts["read_bytes"] == v.telemetry.totals["read_bytes"]
    assert out.telemetry.peaks == v.telemetry.peaks
    if not training or arm not in ("mixed_B", "mixed_SB"):
        assert torch.equal(out.aux_loss, v.aux_loss)


def test_active_surrogate_and_null_gradient_parity(cfg, batch):
    _, vertical, _ = _run_gradients(_model("mixed_V", cfg), batch)
    real, shadow, _ = _run_gradients(_model("mixed_S", cfg), batch)
    null, detached, _ = _run_gradients(_model("mixed_S", cfg, shadow_mode="null"), batch)
    assert real.telemetry.totals["shadow_active_rows"] == null.telemetry.totals["shadow_active_rows"] > 0
    assert (shadow["geometry.W_chart.weight"] - vertical["geometry.W_chart.weight"]).abs().max() > 1e-7
    assert detached.keys() == vertical.keys()
    for key in vertical:
        assert torch.equal(vertical[key], detached[key]), key


@pytest.mark.parametrize("arm", ["mixed_B", "mixed_SB"])
def test_balance_uses_actual_live_routing_logits(cfg, batch, arm):
    model = _model(arm, cfg)
    gates = []
    with model.geometry.W_chart.register_forward_hook(lambda _m, _args, logits: gates.append(logits)):
        result = model(batch.public)
    p = torch.cat(gates).softmax(-1)
    expected = .01 * (p.mean(0) * (4 * p.mean(0)).log()).sum()
    torch.testing.assert_close(chart_balance_loss(p), expected)
    extra = result.telemetry.extra
    torch.testing.assert_close(extra["kl_balance_loss"], expected)
    torch.testing.assert_close(extra["max_chart_mass"], p.mean(0).max())
    assert extra["chart_entropy"].numel() == batch.public.valid.sum()
    assert ((extra["chart_entropy"] >= 0) & (extra["chart_entropy"] <= math.log(4))).all()
    # The final gate cannot affect a later query or the radius penalty.
    actual = torch.autograd.grad(result.aux_loss, gates[-1], retain_graph=True)[0]
    assert actual.abs().max() > 0
    torch.testing.assert_close(actual, torch.autograd.grad(expected, gates[-1])[0])


def test_bridge_and_sham_match_actual_eligible_offers(cfg, batch):
    torch.manual_seed(401)
    wave1 = build_track3b_arm("t3b_mixed_curv_portal", cfg)(batch.public, return_trace=True)
    bridge = _model("mixed_H", cfg)(batch.public, return_trace=True)
    assert torch.equal(wave1.logits, bridge.logits)
    assert torch.equal(wave1.aux_loss, bridge.aux_loss)
    assert torch.equal(wave1.route.scores, bridge.route.scores)
    assert wave1.telemetry.totals["hops"] == bridge.telemetry.totals["hops"] == 0
    s, _, edges = _run_gradients(_model("mixed_S", cfg), batch)
    z, _, shams = _run_gradients(_model("mixed_Z", cfg), batch)
    offers = s.telemetry.totals["shadow_proposals"]
    assert offers == z.telemetry.totals["shadow_proposals"] == bridge.telemetry.totals["edge_scores"] > 0
    assert z.telemetry.totals["sham_degenerate"] < offers
    archive = _model("mixed_V", cfg)._prefill(batch.public).archive
    for step, (real, sham) in enumerate(zip(edges, shams, strict=True)):
        assert torch.equal(real.toll, sham.toll)
        assert torch.equal(real.parent, sham.parent)
        assert torch.equal(real.valid, sham.valid)
        for slate in (real, sham):
            i, j = slate.valid.nonzero(as_tuple=True)
            row, target = slate.active[i], slate.destination[i, j]
            assert archive.visible[row, target].all()
            assert (target != slate.parent[i, j]).all()
            assert torch.equal(slate.features[i, j], archive.bank.key[row, target])
        trace = bridge.route
        edge = trace.valid[:, :, step] & (trace.kind[:, :, step] == Kind.EDGE)
        assert torch.equal(real.destination[real.valid], trace.ids[:, :, step][edge])
        torch.testing.assert_close(real.scores[real.valid], trace.scores[:, :, step][edge])


def test_sham_permutation_reports_singletons_and_set_overlap():
    pool = torch.tensor([[1, 0, 1, 0], [0, 1, 0, 0], [1, 1, 1, 1]], dtype=torch.bool)
    donors = torch.tensor([[0, 2], [1, -1], [0, 1]])
    moved, degenerate = _permute(donors, donors >= 0, pool, torch.arange(3))
    assert moved.tolist() == [[2, 0], [1, -1], [2, 3]]
    assert degenerate == 3


def test_physical_hops_are_measured_and_never_taken_by_shadow(cfg):
    cfg = replace(cfg, beam=1)
    batch = syntax.sample_batch("r4", batch_pairs=1, seq_len=1024, cfg=cfg, seed=408 << 32)
    for training in (True, False):
        torch.manual_seed(408)
        physical = build_track3b_arm("t3b_mixed_curv_portal", cfg).train(training)(batch.public)
        assert physical.telemetry.totals["hops"] > 0
        for arm in ("mixed_H", "mixed_S"):
            torch.manual_seed(408)
            out = build_shadow_arm(arm, cfg).train(training)(batch.public, return_trace=True)
            measured = ((out.route.kind == Kind.EDGE) & out.route.chosen).sum()
            assert out.telemetry.totals["hops"] == measured
            if arm == "mixed_H":
                assert measured == physical.telemetry.totals["hops"]
                assert torch.equal(out.logits, physical.logits)
            else:
                assert measured == 0


@pytest.mark.parametrize("arm", ["mixed_S", "mixed_Z"])
def test_only_visited_parents_and_closed_destinations(cfg, batch, arm):
    model = _model(arm, cfg)
    cut = 608
    public = replace(batch.public, cut=torch.full_like(batch.public.cut, cut))
    tokens = public.tokens.clone()
    tokens[:, cut:] = syntax.ENTITY

    def collect(scene):
        observed = []

        def inspect(_module, inputs, slate):
            bank, index, rows, node, visited = inputs[:5]
            for i, j in slate.valid.nonzero().tolist():
                row, parent, target = slate.active[i], slate.parent[i, j], slate.destination[i, j]
                assert (node[rows == row] == parent).any()
                assert not (visited[rows == row] == target).any()
                assert index.level[parent] == index.level[target] and index.eligible[row, target]
                assert 0 < bank.span[row, target, 1] <= cut
            observed.append(slate)

        with model.shadow.register_forward_hook(inspect):
            result = model(scene)
        assert result.telemetry.totals["shadow_proposals"] > 0
        return observed

    for a, b in zip(collect(public), collect(replace(public, tokens=tokens)), strict=True):
        for k, t in vars(a).items():
            assert torch.equal(t, getattr(b, k)), k


def test_mutating_unpaid_donor_bytes_cannot_change_edges_or_gradients(cfg, batch):
    model = _model("mixed_S", cfg)
    result, before, slates = _run_gradients(model, batch)
    public = batch.public
    bank = model._prefill(public).archive.bank
    mutate = torch.zeros_like(public.tokens, dtype=torch.bool)
    for slate in slates:
        for i, j in slate.valid.nonzero().tolist():
            row = slate.active[i]
            start, end = bank.span[row, slate.destination[i, j]].tolist()
            mutate[row // public.cut.size(1), start:end] = True
    route = result.route
    for n, q, step, c in (route.chosen & (route.kind == Kind.LEAF)).nonzero().tolist():
        start = route.ids[n, q, step, c] * cfg.page
        mutate[n, start:start + cfg.page] = False
    mutate &= public.tokens >= syntax.NIBBLE
    assert mutate.any()
    tokens = public.tokens.clone()
    tokens[mutate] = syntax.BYTE + (tokens[mutate] - syntax.BYTE + 1) % 256
    assert (tokens[mutate] != public.tokens[mutate]).all()
    _, after, changed = _run_gradients(model, replace(batch, public=replace(public, tokens=tokens)))
    for orig, other in zip(slates, changed, strict=True):
        for k, t in vars(orig).items():
            assert torch.equal(t, getattr(other, k)), k
    assert before.keys() == after.keys()
    for k in before:
        assert torch.equal(before[k], after[k]), k


@pytest.mark.parametrize("arm", ["mixed_S", "mixed_Z", "mixed_SB", "fixed_S"])
def test_export_matches_vertical_width_and_removes_all_portal_state(cfg, batch, arm):
    model = _model(arm, cfg)
    _run_gradients(model, batch)
    torch.optim.AdamW(model.parameters(), lr=.002).step()
    exported = export_stripped_vertical(model)
    assert model.training and not exported.training
    assert not any(p.requires_grad for p in exported.parameters())
    base = build_track3b_arm("t3b_mixed_curv", cfg)
    assert exported.state_dict().keys() == base.state_dict().keys()
    assert dict(exported.named_buffers()).keys() == dict(base.named_buffers()).keys()
    assert not hasattr(exported, "shadow")
    assert exported.geometry.W_chart.weight.data_ptr() != model.geometry.W_chart.weight.data_ptr()
    with torch.inference_mode():
        orig = model.eval()(batch.public, return_trace=True)
        out = exported(batch.public, return_trace=True, return_snapshot=True)
    assert torch.equal(out.logits, orig.logits)
    assert out.state_snapshot.edges is None
    assert out.telemetry.peaks == orig.telemetry.peaks
    assert out.route.scores.shape == orig.route.scores.shape


def _cli(tmp_path, arm, train_seed=401, eval_seed=812, regime="r4"):
    path = tmp_path / f"{arm}-{train_seed}-{eval_seed}.json"
    main(["--arm", arm, "--regime", regime, "--steps", "2", "--batch-pairs", "1", "--eval-pairs", "1",
          "--train-len", "1024", "--eval-lens", "256", "--device", "cpu", "--amp", "none",
          "--train-seed", str(train_seed), "--eval-seed", str(eval_seed), "--output-json", str(path)])
    data = json.loads(path.read_text())
    assert_finite_json(data)
    assert data["train_seed"] == train_seed and data["eval_seed"] == eval_seed
    assert data["successful_steps"] == 2 and data["peak_vram_bytes"] == 0
    assert data["train_sec"] > 0 and data["eval_sec"] > 0
    train, cell = data["train_metrics"], data["eval_results"]["256"][regime]
    assert cell["shadow_proposals"] == 0
    assert {"accuracy", "public_accuracy", "private_accuracy", "pg_hit_rate"} <= cell.keys()
    for metrics in train, cell:
        assert metrics["hard_hops"] == metrics["hard_shadow_hops"] == 0
        assert 0 <= metrics["sham_degenerate_frac"] <= 1
        assert 0 <= metrics["active_shadow_row_frac"] <= 1
        assert metrics["kl_balance_loss"] > 0 and metrics["chart_entropy"] > 0
        assert .25 <= metrics["max_chart_mass"] <= 1
    return train, cell


def test_paired_cli_smoke_and_independent_seeds(tmp_path):
    runs = [_cli(tmp_path, arm) for arm in ("mixed_S", "mixed_Z", "mixed_B", "fixed_S")]
    assert len({t["scene_ids_hash"] for t, _ in runs}) == len({c["scene_ids_hash"] for _, c in runs}) == 1
    train, cell = runs[0]
    assert train["shadow_proposals"] > 0 and runs[2][0]["shadow_proposals"] == 0
    same_train, new_eval = _cli(tmp_path, "mixed_S", eval_seed=813)
    new_train, same_eval = _cli(tmp_path, "mixed_S", train_seed=402)
    assert train == same_train and train["scene_ids_hash"] != new_train["scene_ids_hash"]
    assert cell["scene_ids_hash"] == same_eval["scene_ids_hash"] != new_eval["scene_ids_hash"]


def test_r3_transfer_schedule_and_smoke(tmp_path):
    args = _parse_args(["--regime", "r3", "--arm", "mixed_S", "--output-json", str(tmp_path / "r3.json")])
    assert args.phases == [(300, 512, "direct"), (500, 1024, "one_hop"), (800, 4096, "crossed")]
    _, cell = _cli(tmp_path, "mixed_S", regime="r3")
    assert cell["private_accuracy"] is None
    assert cell["pg_hit_rate"] is None
    assert all(f"branch_{branch}" in cell for branch in "BEDF")
