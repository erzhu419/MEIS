"""CPU regressions for Track 4's physical quotient beam and affine fiber."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess

import pytest
import torch

from hegelkv import bench_suite
from hegelkv.executor import _Directory
from hegelkv.interface import Config, Kind
from hegelkv.modules.m4_vanilla import PoincareHierarchy
from hegelkv.quotient.m4_quotient import build_quotient_arm
from hegelkv.testing import make_dummy_public_batch, make_dummy_slate
from hegelkv.train_eval import _candidate_spans, _route_loss
from hegelkv.v4 import run_track4
from hegelkv.v4.track4_quotient_fiber import (
    TRACK4_ARMS, BaseFiberQuotientGeometry, QuotientContractedDirectory,
    build_track4_arm, scatter_class_max,
)


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def seeded():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        yield


@pytest.fixture
def cfg():
    return Config(width=16, state_dim=8, local_window=32, beam=2, fanout=2)


def test_scatter_max_exact_masked_ties_and_gradient():
    scores = torch.randint(-2, 3, (7, 19)).float()
    nodes = torch.stack([torch.randperm(19) for _ in scores])
    classes = (nodes // 3) * 100000
    valid = torch.rand(scores.shape) > .25
    valid[-1] = False
    scores[~valid] = torch.nan
    # Tie by ID, then by the first path to that ID. A masked larger score loses.
    nodes[0, :4] = torch.tensor([8, 5, 5, 1])
    classes[0, :4] = 83
    scores[0, :4] = torch.tensor([1., 1., 1., 100.])
    valid[0, :4] = torch.tensor([True, True, True, False])
    scores.requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        maxima, winners = scatter_class_max(scores, classes, nodes, valid)
    expected = torch.full_like(scores, -torch.inf)
    chosen = torch.zeros_like(valid)
    for i in range(len(scores)):
        for group in classes[i, valid[i]].unique():
            mask = valid[i] & (classes[i] == group)
            slots = mask.nonzero().flatten().tolist()
            j = min(slots, key=lambda k: (-scores.detach()[i, k].item(), nodes[i, k].item(), k))
            expected[i, mask] = scores.detach()[i, j]
            chosen[i, j] = True
    assert maxima.dtype == torch.float32
    assert torch.equal(maxima, expected) and torch.equal(winners, chosen)
    maxima[winners].sum().backward()
    assert torch.equal(scores.grad, chosen.float())


def test_cross_parent_beam_retains_winning_path_and_fills_second_slot(cfg):
    model = build_track4_arm("t4_contract_only", cfg)
    # The same class appears in two different fanout blocks. All three
    # contenders must survive until the packed parent rows have been joined.
    slate = make_dummy_slate(cfg, 1, 4)
    ids = torch.tensor([[9, 2, 11, 7]])
    stamp = replace(slate.provenance, ids=ids[..., None].expand_as(slate.provenance.ids))
    slate = replace(slate, ids=ids, kinds=torch.full_like(ids, Kind.CHILD), provenance=stamp,
                    edge_params={"class_id": torch.tensor([[9, 2, 9, 7]])})

    def allocate(raw):
        idx, live, dep, _ = model.views.allocate(
            slate, torch.tensor([raw]), torch.zeros(1, dtype=torch.long), torch.ones(1, 3),
            torch.zeros(1, dtype=torch.long), torch.full((1, 2), 10.))
        assert live.all()
        assert dep.ids.eq(ids[0, idx[0, 0]]).all()
        return ids.gather(1, idx).tolist()[0]

    assert allocate([9., 5., 10., 1.]) == [11, 2]
    stats = model.topology.quotient_override_stats()
    assert stats["duplicate_class_prevented_rate"] == .5
    assert stats["class_contraction_rate"] == .25
    assert stats["argmax_switch_rate"] == 1.
    assert allocate([10., 5., 10., 5.]) == [9, 2]
    assert allocate([10., 10., 10., 10.]) == [2, 7]
    assert slate.valid.all()


def test_same_target_paths_do_not_compete_or_fill_the_reference_beam(cfg):
    model = build_track4_arm("t4_contract_fiber_portal", cfg)
    slate = make_dummy_slate(cfg, 3, 5)
    ids = torch.tensor([[981, 980, 981, 981, 981]]).expand(3, -1)
    kinds = torch.tensor([[Kind.EDGE, Kind.CHILD, Kind.CHILD, Kind.STOP, Kind.LEAF]]).expand_as(ids)
    # The last offer is unaffordable. STOP is a separate purchase even at the same ID.
    slate.resource_cost[:, -1] = 11
    slate = replace(slate, ids=ids, kinds=kinds, edge_params={"class_id": ids})
    scores = torch.tensor([[-4.972, -6., -4.538, -7., 9.],
                           [-4., -6., -4., -7., 9.],
                           [-3., -6., -4., -2., 9.]])
    idx, live, _, _ = model.views.allocate(
        slate, scores, torch.zeros(3, dtype=torch.long), torch.ones(3, 3),
        torch.arange(3), torch.full((3, 2), 10.))
    # The better CHILD wins row one. An exact tie keeps the earlier EDGE.
    assert live.all() and idx.tolist() == [[2, 1], [0, 1], [3, 0]]
    assert slate.valid.all()
    rates = model.topology.rates
    assert rates.candidates == 6 and rates.beam_slots == 5
    assert rates.contests == rates.switches == rates.removed == rates.duplicates == 0


def _audit_replay(arm, regime, seed, length):
    args = run_track4._parse_args([
        "--arm", arm, "--regime", regime, "--device", "cpu", "--seed", str(seed),
        "--eval-lens", str(length),
    ])
    torch.manual_seed(seed)
    device = torch.device(args.device)
    cfg = Config(width=64, state_dim=32, top_pages=4 if args.task == "r3" else 1)
    model = build_track4_arm(arm, cfg)
    run_track4._train(model, args, device)
    batch = bench_suite.sample_batch(
        args.task, variant=args.variant, batch_pairs=args.eval_pairs, seq_len=length,
        cfg=cfg, seed=(seed << 32) + 1_000_000, split=args.eval_split, device=device,
    )
    model.topology.reset_quotient_stats()
    return model.eval(), batch.public


@pytest.mark.parametrize("seed,length,target,switches,contests", [
    (5, 4096, 212, 52, 89),
    (4, 16384, 981, 12, 50),
])
def test_r4_distinct_physical_contests(seed, length, target, switches, contests):
    model, public = _audit_replay("t4_contract_fiber_portal", "r4", seed, length)
    with torch.inference_mode():
        result = model(public, return_trace=True)
    # Both paths must remain visible to supervision, including the losing EDGE.
    trace = result.route
    same = trace.valid & (trace.ids == target)
    edge = same & (trace.kind == Kind.EDGE)
    child = same & (trace.kind == Kind.CHILD)
    both = edge.any(-1) & child.any(-1)
    assert both.any()
    # A terminal purchase can end the query before the winning path descends.
    assert (trace.scores[child & both[..., None]] > trace.scores[edge & both[..., None]]).all()
    assert not (trace.chosen & edge & both[..., None]).any()
    assert result.telemetry.peaks["joint_route"] == 23
    rates = model.topology.rates
    assert (rates.switches, rates.contests) == (switches, contests)
    assert model.topology.quotient_override_stats()["argmax_switch_rate"] == switches / contests


def _physical_scene(cfg, arm, beam=1):
    cfg = replace(cfg, degree=1, beam=beam)
    model = build_track4_arm(arm, cfg)
    model.prepare_direct_frozen_space()
    with torch.no_grad():
        model.topology.stop.weight.zero_()
        model.topology.stop.bias.fill_(-100)
        model.geometry.query_channels.weight.zero_()
        for head in (model.geometry.feature_radius, model.geometry.query_radius):
            head.weight.zero_()
            head.bias.zero_()
    batch = make_dummy_public_batch(cfg, batch_size=1, n_queries=1, seq_len=256)
    # Use native (purchases, tokens) ceilings instead of replicated units.
    batch = replace(batch, cut=batch.archive_end[:, None], budget=batch.budget * torch.tensor([1, cfg.page]))
    query, offset, noise = torch.eye(cfg.state_dim)[:3]
    peer = query + .25 * offset
    pages = torch.stack((query + 2 * noise, query - 2 * noise, query + .1 * offset,
                         query + .4 * offset, -query, -query, -peer, -peer))
    return model, batch, query, pages[None]


def test_two_parent_physical_purchases_with_contraction_on_and_off(cfg):
    cfg = replace(cfg, top_pages=2)
    with torch.random.fork_rng(devices=[]):
        matched, _, _, _ = _physical_scene(cfg, "t4_contract_off_matched", beam=2)
    model, batch, query, _ = _physical_scene(cfg, "t4_contract_only", beam=2)
    assert type(matched.geometry) is type(model.geometry)
    peer = query + .25 * torch.eye(cfg.state_dim)[1]
    pages = torch.stack((peer, -query, query, -peer))[None]
    args = batch, query[None, None], pages
    trace = model.forward_preencoded(*args, return_trace=True).route
    leaves = trace.chosen & (trace.kind == Kind.LEAF)
    assert trace.ids[trace.chosen & (trace.kind == Kind.CHILD)].tolist() == [4, 5]
    assert sorted(trace.ids[leaves].tolist()) == [1, 2]
    assert trace.cost[leaves].sum(0).tolist() == [2, 2 * cfg.page]
    assert model.topology.quotient_override_stats()["duplicate_class_prevented_rate"] == .25
    model.topology.set_quotient_off(True)
    off = model.forward_preencoded(*args, return_trace=True).route
    assert sorted(off.ids[off.chosen & (off.kind == Kind.LEAF)].tolist()) == [0, 2]
    control = matched.forward_preencoded(*args, return_trace=True).route
    for key in ("ids", "kind", "valid", "scores", "chosen", "cost"):
        assert torch.equal(getattr(control, key), getattr(off, key))


def test_physical_argmax_children_leaf_and_losing_anchor_supervision(cfg):
    model, batch, _, pages = _physical_scene(cfg, "t4_contract_only")
    trace = model.forward_preencoded(batch, pages[:, 3:4], pages, return_trace=True).route
    assert trace.ids[trace.chosen].tolist() == [12, 9, 3]
    assert trace.kind[trace.chosen].tolist() == [Kind.CHILD, Kind.CHILD, Kind.LEAF]
    assert trace.ids[0, 0, -1, :2].tolist() == [2, 3]  # children of 9, not 8
    assert trace.scores[0, 0, 1, 1] > trace.scores[0, 0, 1, 0]
    assert trace.scores[0, 0, 2, 1] > trace.scores[0, 0, 2, 0]
    assert model.topology.quotient_override_stats()["argmax_switch_rate"] == 1.
    # A losing member can still be gold. Verify a direct route-loss gradient
    # for page 2 and its physical sibling, with no labels supplied to forward.
    spans = _candidate_spans(trace, cfg, batch, "balanced")
    target = torch.tensor([[[[2 * cfg.page, 3 * cfg.page]]]])
    loss = _route_loss(trace, target, cfg.page, spans)
    grad = torch.autograd.grad(loss, trace.scores)[0][0, 0, -1]
    assert grad[0] < 0 < grad[1]


@pytest.mark.parametrize("portal", [False, True])
def test_vanilla_vertical_order_and_off_on_indexed_bank(cfg, portal):
    tree = QuotientContractedDirectory(cfg, use_portal=portal, allow_stop=True, share_base=True)
    pages = torch.randn(2, 8, cfg.state_dim).repeat_interleave(2, dim=1)
    complete = torch.ones(2, 16, dtype=torch.bool)
    complete[1, -3:] = False
    bank, edges, _ = tree.index(pages, complete)
    frontier = torch.tensor([[0, 16], [1, 18]])
    q = pages[:, 0]
    vanilla = _Directory.propose(tree, bank, None, frontier, q)
    live = tree.propose(bank, edges, frontier, q)
    assert live.ids.size(1) == cfg.fanout + 1 + (cfg.degree if portal else 0)
    for key in ("ids", "valid", "features", "kinds", "resource_cost", "score_bias"):
        assert torch.equal(getattr(live, key)[:, :cfg.fanout], getattr(vanilla, key)[:, :cfg.fanout])
    assert bank.peer_valid.any() and not live.edge_params["quotient_peer_valid"].any()
    tree.set_quotient_off(True)
    off = tree.propose(bank, edges, frontier, q)
    assert "class_id" not in off.edge_params and "base_features" not in off.edge_params
    assert not off.edge_params["quotient_peer_valid"].any()
    for key in ("ids", "valid", "features", "kinds", "resource_cost", "score_bias"):
        assert torch.equal(getattr(off, key), getattr(vanilla, key))
    tree.set_quotient_off(False)
    assert torch.equal(live.ids, tree.propose(bank, edges, frontier, q).ids)


def _assert_weighted_sham(pure, sham):
    assert not torch.equal(pure.peer_ids, sham.peer_ids)
    assert torch.equal(pure.peer_valid, sham.peer_valid)
    assert not torch.equal(pure.peer_weight, sham.peer_weight)
    rows, u, slot = sham.peer_valid.nonzero(as_tuple=True)
    v = sham.peer_ids[rows, u, slot]
    reverse = sham.peer_ids[rows, v] == u[:, None]
    assert (reverse.sum(-1) == 1).all()
    assert torch.equal(sham.peer_weight[rows, u, slot], sham.peer_weight[rows, v][reverse])
    for row in range(len(sham.ids)):
        for level in sham.node_level.unique():
            mask = (sham.node_level == level) & (sham.ids[row] >= 0)

            def sizes(bank):
                return sorted(bank.class_id[row, mask].unique(return_counts=True)[1].tolist())

            assert sizes(pure) == sizes(sham)
            assert torch.equal(pure.peer_weight[row, mask].sort(dim=0).values,
                               sham.peer_weight[row, mask].sort(dim=0).values)
            for node in mask.nonzero().flatten().tolist():
                members = {node, *sham.peer_ids[row, node, sham.peer_valid[row, node]].tolist()}
                assert len(members) <= 3 and sham.class_id[row, node] == min(members)
                for peer in members:
                    assert mask[peer] and sham.class_id[row, peer] == min(members)
                    assert {peer, *sham.peer_ids[row, peer, sham.peer_valid[row, peer]].tolist()} == members


def test_weighted_sham_r3_ood_512():
    model, public = _audit_replay("t4_contract_sham", "r3_compact_ood", 1, 512)
    with torch.inference_mode():
        sham = model._prefill(public).archive.bank
        model.topology.set_sham_quotient(False)
        pure = model._prefill(public).archive.bank
    assert sham.peer_valid.sum() == 720
    _assert_weighted_sham(pure, sham)


@pytest.mark.parametrize("degree", [1, 2])
def test_weight_preserving_mutual_sham_with_padding_and_edits(cfg, degree):
    tree = QuotientContractedDirectory(replace(cfg, degree=degree), use_portal=True)
    pages = torch.randn(3, 12, cfg.state_dim).repeat_interleave(degree + 1, dim=1)
    pages += .05 * torch.randn_like(pages)  # Distinct weights within and across cliques.
    complete = torch.ones(pages.shape[:2], dtype=torch.bool)
    complete[1, 2::5] = False
    complete[-1] = False
    pure, _, _ = tree.index(pages, complete)
    tree.set_sham_quotient(True)
    sham, edges, _ = tree.index(pages, complete)
    _assert_weighted_sham(pure, sham)
    assert torch.equal(edges.params["peer_weight"], sham.peer_weight)
    assert torch.equal(edges.params["peer_valid"], sham.peer_valid)
    assert torch.equal(edges.endpoints[..., 0], sham.peer_ids)
    assert torch.equal(sham.peer_ids, tree.index(pages, complete)[0].peer_ids)
    assert sham.peer_valid.sum(-1).max() == degree
    # Same dataclasses.replace operation as the executor's partial edit hook.
    subset = replace(sham, **{name: value[[1]] for name, value in vars(sham).items()})
    assert subset.node_level is sham.node_level
    assert torch.equal(subset.class_id, sham.class_id[1:2])
    sham.peer_weight.sum().backward()
    assert tree.partitioner.raw_tau.grad.abs() > 0


@pytest.mark.parametrize("c", [0., 1.])
def test_smooth_curvature_zero_fiber_and_training(cfg, c):
    # Differentiate with respect to c itself at the boundary, independently
    # of the softplus parameterization used for the learned curvature.
    class AtCurvature(BaseFiberQuotientGeometry):
        @property
        def curvature(self):
            return self.test_c

    geometry = AtCurvature(cfg)
    geometry.test_c = torch.tensor(c, requires_grad=True)
    slate = make_dummy_slate(cfg, 2, 4)
    q = torch.randn(2, cfg.state_dim, requires_grad=True)
    assert geometry.A.shape == (cfg.state_dim, 8)
    assert not geometry.A.any() and not geometry.t.any()
    scores, tq, _, aux = geometry.score(q, slate)
    vq = geometry._tangent(q, geometry.query_radius)
    vf = geometry._tangent(slate.features, geometry.feature_radius)
    if c == 0:
        expected = -(vq[:, None] - vf).square().sum(-1) / geometry.temperature
    else:
        expected = PoincareHierarchy.score(geometry, q, slate)[0]
    torch.testing.assert_close(scores, expected, atol=2e-6, rtol=2e-6)
    dq, dc = torch.autograd.grad(scores.sum() + tq.sum() + aux, (q, geometry.test_c))
    assert dq.isfinite().all() and dc.isfinite() and dc.abs() > 0

    before = geometry.fiber_gate_mean().item()
    optimizer = torch.optim.Adam(geometry.parameters(), lr=.01)
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        scores, _, _, aux = geometry.score(q, slate)
        (scores.square().mean() + aux).backward()
        assert all(p.grad.isfinite().all() for p in geometry.parameters() if p.grad is not None)
        optimizer.step()
    assert geometry.A.norm() > 0 and geometry.t.norm() > 0
    assert geometry.fiber_gate_mean().item() != before
    for head in (geometry.node_roles, geometry.query_roles):
        assert head.weight.grad.norm() > 0


def test_shared_base_and_per_member_role_state(cfg):
    model, _, query, pages = _physical_scene(cfg, "t4_contract_fiber")
    bank, _, _ = model.topology.index(pages, torch.ones(1, 8, dtype=torch.bool))
    slate = model.topology.propose(bank, None, torch.tensor([[0, 12]]), query[None])
    assert slate.ids[0, :2].tolist() == [8, 9]
    assert torch.equal(*slate.edge_params["base_features"][0, :2])
    assert not torch.equal(*slate.edge_params["node_roles"][0, :2])
    geo = model.geometry
    scores = geo.score(query[None], slate)[0]
    assert scores[0, 0] == scores[0, 1]
    with torch.no_grad():
        geo.node_roles.weight.zero_()
        geo.node_roles.weight[0, 1] = 1
        geo.query_roles.weight.zero_()
        geo.A[1, 0] = 2
    scores = geo.score(query[None], slate)[0]
    assert scores[0, 0] != scores[0, 1]
    scores.sum().backward()
    assert geo.raw_c.grad.isfinite() and geo.raw_c.grad.abs() > 0


def test_physical_portal_obeys_live_edges_and_zero_overrides(cfg):
    model, batch, query, pages = _physical_scene(cfg, "t4_contract_fiber_portal")
    tree = model.topology
    bank, edges, _ = tree.index(pages, torch.ones(1, 8, dtype=torch.bool))
    frontier = torch.tensor([[0, 8]])
    slate = tree.propose(bank, edges, frontier, query[None])
    assert not slate.edge_params["quotient_peer_valid"].any()
    assert slate.ids[slate.valid & (slate.kinds == Kind.EDGE)].tolist() == [9]
    dropped = replace(edges, live=torch.zeros_like(edges.live))
    no_edge = tree.propose(bank, dropped, frontier, query[None])
    assert not (no_edge.valid & (no_edge.kinds == Kind.EDGE)).any()
    args = batch, query[None, None], pages
    with torch.inference_mode():
        result = model.forward_preencoded(*args, return_trace=True)
    trace = result.route
    assert result.telemetry.totals["hops"] == 1
    assert tree.quotient_override_stats()["quotient_override_rate"] == 0.
    hop = trace.chosen & (trace.kind == Kind.EDGE)
    assert trace.ids[hop].tolist() == [9] and not trace.cost[hop].any()
    assert trace.ids[trace.chosen & (trace.kind == Kind.LEAF)].item() in (2, 3)
    # Resume training with the same counters after an inference-mode read.
    training = model.forward_preencoded(*args, return_trace=True).route
    training.scores[hop].sum().backward()
    assert tree.partitioner.raw_tau.grad.abs() > 0
    tree.set_quotient_off(True)
    off = model.forward_preencoded(*args, return_trace=True).route
    assert off.ids[off.chosen & (off.kind == Kind.LEAF)].item() in (0, 1)


def test_matched_initialization_and_glued_wrapper(cfg):
    torch.manual_seed(35)
    frozen = build_quotient_arm("m4_quotient_glued", cfg, {})
    state = frozen.state_dict()
    expected = torch.get_rng_state()
    for arm in TRACK4_ARMS:
        torch.manual_seed(35)
        model = build_track4_arm(arm, cfg)
        assert torch.equal(torch.get_rng_state(), expected)
        actual = model.state_dict()
        for key, value in state.items():
            assert torch.equal(actual[key], value), key
        if arm == "t4_glued_baseline":
            assert state.keys() == actual.keys()
            assert type(model.geometry) is type(frozen.geometry)
            assert type(model.topology) is type(frozen.topology)


@pytest.mark.parametrize("arm", TRACK4_ARMS)
@pytest.mark.parametrize("regime", ["r3_compact_ood", "r4"])
def test_two_optimizer_steps_and_separate_eval(arm, regime, monkeypatch):
    calls = []
    sample = bench_suite.sample_batch

    def observe(*args, **kwargs):
        calls.append((kwargs["split"], kwargs["seed"], torch.is_grad_enabled()))
        return sample(*args, **kwargs)

    monkeypatch.setattr(bench_suite, "sample_batch", observe)
    args = run_track4._parse_args([
        "--arm", arm, "--regime", regime, "--device", "cpu", "--steps", "2",
        "--train-len", "512", "--eval-lens", "512", "--batch-pairs", "1", "--eval-pairs", "1",
    ])
    metrics = run_track4._run(args)
    json.dumps(metrics, allow_nan=False)
    assert metrics["optimizer_steps"] == 2 and metrics["skipped_amp_steps"] == 0
    assert [(s, grad) for s, _, grad in calls] == [
        ("train", True), ("train", True), ("ood" if args.task == "r3" else "test", False)]
    assert len({seed for _, seed, _ in calls}) == 3
    assert metrics["param_count"] > 0 and metrics["peak_vram_bytes"] == 0
    assert metrics["train_sec"] > 0 and metrics["eval_sec"] > 0
    assert metrics["j_rt"] > 0 and metrics["learned_c"] >= 0 and metrics["hop_rate"] >= 0
    assert (metrics["fiber_gate_mean"] > 0) == ("fiber" in arm)
    if arm != "t4_glued_baseline":
        assert metrics["ovr"] == 0
    if arm == "t4_contract_off_matched":
        assert metrics["quotient_active_rate"] == metrics["class_contraction_rate"] == 0
        assert metrics["duplicate_class_prevented_rate"] == metrics["argmax_switch_rate"] == 0
    for key in ("accuracy", "quotient_active_rate", "class_contraction_rate",
                "duplicate_class_prevented_rate", "argmax_switch_rate", "ovr"):
        assert 0 <= metrics[key] <= 1
    labels = ("branch_B", "branch_E", "branch_D", "branch_F") if args.task == "r3" else (
        "slice_root", "slice_mid", "slice_leaf")
    assert all(metrics[key] == metrics["slice_accuracy"][str(i)] for i, key in enumerate(labels))
    if args.task == "r3":
        assert {"causal_contrast", "copy_spurious_rate"} <= metrics.keys()


def test_protected_paths():
    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").exists():
        pytest.skip("Protected-path comparisons require a Git checkout")

    def diff(revision, paths):
        return subprocess.check_output(
            ["git", "diff", "--name-only", revision, "--", *paths], cwd=root, text=True)

    frozen = [
        "remapkv/", "paper*", "phase*", "hegelkv/interface.py", "hegelkv/__init__.py",
        "hegelkv/modules/", "hegelkv/quotient/", "hegelkv/sota_bench/", "hegelkv/executor.py",
        "hegelkv/train_eval.py", "hegelkv/r6_qwen_adapter.py",
    ]
    assert diff("744ff24", frozen) == ""
    # Compare the two authorized Cell C files against 9727a15 and remaining Wave 1 files against d308264.
    cell_c = {"hegelkv/v4/run_track2.py", "hegelkv/v4/track2_recompress.py"}
    wave1 = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", "d308264", "--", "hegelkv/v4/"],
        cwd=root, text=True).splitlines()
    wave1_other = [p for p in wave1 if p not in cell_c]
    wave1_cell_c = [p for p in wave1 if p in cell_c]
    assert wave1_other and diff("d308264", wave1_other) == ""
    assert wave1_cell_c and diff("9727a15", wave1_cell_c) == ""
