"""Behavioral tests for the adaptive directory and answer-flow ledger."""
from dataclasses import replace
from itertools import permutations
from time import perf_counter
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from hegelkv.interface import Config, Kind, build_plugin
from hegelkv.modules.m2_hegel import ROLE, HegelWormholeTree, build
from hegelkv.testing import assert_plugin_contract, make_tiny_config


@pytest.fixture(autouse=True)
def deterministic_inputs():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        yield


def _index(model, pages):
    return model.index(pages, torch.ones(pages.shape[:2], dtype=torch.bool))


def _frontier(bank):
    return (bank.ids >= 0).nonzero()


def test_plugin_contract():
    cfg = make_tiny_config()
    assert ROLE == "topology"
    assert isinstance(build_plugin("m2_hegel", cfg), HegelWormholeTree)
    assert_plugin_contract(build(cfg), "topology", cfg)


class _RecordShapes(TorchDispatchMode):
    """Catch transient pairwise products, even when only top-k survives."""

    def __init__(self):
        super().__init__()
        self.shapes = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in out if isinstance(out, (list, tuple)) else (out,):
            if isinstance(t, torch.Tensor):
                self.shapes.add(tuple(t.shape))
        return out


def test_sparse_index_cpu_and_causal_degree_cap():
    cfg = Config()
    model = build(cfg)
    n, p = 2, 256
    pages = torch.randn(n, p, cfg.state_dim)
    pages[1] = 0  # Worst case for hashing, one posting list across all scales.
    start = perf_counter()
    bank, edges, _ = _index(model, pages)
    elapsed = perf_counter() - start
    assert elapsed < 2
    u = bank.ids.size(1)
    assert p < u < 2 * p
    assert edges.endpoints.shape == (n, u, cfg.degree, 2)
    assert edges.live.shape == edges.version.shape == (n, u, cfg.degree)
    assert all(t.shape[:3] == edges.live.shape for t in edges.params.values())
    assert edges.live.sum(-1).max() == cfg.degree
    b, i, j = edges.live.nonzero(as_tuple=True)
    donor, recipient = edges.endpoints[b, i, j].unbind(-1)
    assert torch.equal(i, recipient)
    assert (donor != recipient).all()
    assert (donor < recipient).any() and (donor > recipient).any()
    assert (bank.ids[b, donor] >= 0).all() and (bank.ids[b, recipient] >= 0).all()
    assert torch.unique(torch.stack((b, i, donor), 1), dim=0).size(0) == len(b)
    candidates, revision, overflow = model._candidates(bank, model._sketch(bank.roles))
    assert torch.equal(revision, bank.revision_candidates)
    assert revision.shape == (n, 8, cfg.edge_proposals)
    assert candidates.shape == (n, u, cfg.edge_proposals)
    assert (candidates != torch.arange(u)[:, None]).all()
    assert (candidates[~bank.postable] == -1).all()
    assert (candidates[1, p - 1] < p - 1).any() and (candidates[1, p - 1] > p - 1).any()
    assert torch.equal(edges.params["postings_overflow"].sum(-1), overflow)
    code = model._hash(model._sketch(bank.roles))
    for row in range(n):
        sizes = code[row, bank.postable[row]].bincount(minlength=8)
        assert overflow[row].sum() == (sizes > cfg.edge_proposals + 1).sum()
    assert overflow[1].sum() == 1
    with _RecordShapes() as record:
        _index(model, pages)
    assert not [s for s in record.shapes if s.count(u) > 1 or s.count(p) > 1]


@pytest.mark.parametrize("order", list(permutations("ABE")))
def test_matching_links_in_every_archive_order(order):
    cfg = make_tiny_config(degree=2, edge_proposals=4)
    model = build(cfg)
    # One crowded bucket. The three related public headers have nearby
    # signatures, separated in the archive by more than K decoys.
    with torch.no_grad():
        model.split_bias.fill_(-2)
        model.role_proj.weight.zero_()
        model.role_proj.bias.zero_()
        model.role_proj.weight[::model.slot_dim, 0] = 1
        model.role_proj.bias[1::model.slot_dim] = 1
        model.planes.zero_()  # Collapse all hash bits, including for the decoys.
    pages = torch.zeros(1, 29, cfg.state_dim)
    pages[..., 0] = 0.1
    pos = dict(zip(order, (3, 16, 24)))
    for i, name in enumerate("ABE"):
        pages[0, pos[name], 0] = 2 + 0.1 * i
        pages[0, pos[name], i + 1] = 1
    with _RecordShapes() as record:
        bank, edges, _ = _index(model, pages)
    u = bank.ids.size(1)
    assert not [s for s in record.shapes if s.count(u) > 1 or s.count(pages.size(1)) > 1]
    assert bank.ids.unique().numel() == u
    assert edges.live.sum(-1).max() <= cfg.degree
    links = set(map(tuple, edges.endpoints[edges.live].tolist()))
    for a, b in (("A", "B"), ("B", "E")):
        assert (pos[a], pos[b]) in links and (pos[b], pos[a]) in links


def test_two_posting_slots_cover_both_peers_across_scales():
    cfg = make_tiny_config(degree=2, edge_proposals=2)
    bank, edges, _ = _index(build(cfg), torch.randn(1, 2, cfg.state_dim))
    # Two leaves and their parent. Self must never consume a proposal.
    assert bank.ids.size(1) == 3
    assert set(map(tuple, edges.endpoints[edges.live].tolist())) == set(permutations(range(3), 2))
    assert not edges.params["postings_overflow"].any()


def test_close_peer_gets_the_last_slot_before_a_matching_ancestor():
    cfg = make_tiny_config(degree=1, edge_proposals=2)
    model = build(cfg)
    bank, _, _ = _index(model, torch.randn(1, 2, cfg.state_dim))
    roles = bank.roles.clone()
    roles[:, 2] = roles[:, 0]  # An exact match would just return to the root.
    roles[:, 1] = roles[:, 0] + 0.05
    edges, _, _ = model._edges(replace(bank, roles=roles))
    assert edges.endpoints[0, 0, 0].tolist() == [1, 0]


def test_postings_ignore_future_partial_and_excluded_pages():
    cfg = make_tiny_config()
    model = build(cfg)
    pages = torch.randn(2, 27, cfg.state_dim)
    cut = torch.tensor([18 * cfg.page + 5, 10 * cfg.page])
    complete = (torch.arange(pages.size(1)) + 1) * cfg.page <= cut[:, None]
    complete[:, 6] = False
    bank, edges, aux = model.index(pages, complete)
    changed = pages.masked_fill(~complete[..., None], torch.nan)
    same, replay, replay_aux = model.index(changed, complete)
    torch.testing.assert_close(aux, replay_aux, rtol=0, atol=0)
    for field in vars(bank):
        assert torch.equal(getattr(bank, field), getattr(same, field))
    assert torch.equal(edges.live, replay.live) and torch.equal(edges.endpoints, replay.endpoints)
    for name, value in edges.params.items():
        assert torch.equal(value, replay.params[name])
    assert edges.live.any()
    for row in range(len(pages)):
        hits = bank.revision_candidates[row]
        for node in torch.cat((hits[hits >= 0], edges.endpoints[row, edges.live[row]].flatten())).unique():
            lo, hi = bank.span[row, node]
            assert 0 <= lo < hi <= cut[row]
            assert complete[row, lo // cfg.page:hi // cfg.page].all()


def test_revision_inspects_only_bounded_bucket_entries():
    cfg = Config(width=64, state_dim=32)
    model = build(cfg)
    n, p = 3, 256
    # Split by the sign of the first coordinate, isolating the last leaf.
    with torch.no_grad():
        model.role_proj.bias.zero_()
        model.role_proj.weight[:, 0].fill_(1)
        model.planes.zero_()
        model.planes[0].fill_(1)
    pages = torch.zeros(n, p, cfg.state_dim)
    pages[..., 0] = 1
    pages[0, -1, 0] = -1
    complete = torch.arange(p) < torch.tensor([[p], [1], [0]])
    bank, edges, _ = model.index(pages, complete)
    assert bank.ids.size(1) > 400
    key = pages[:, -1]
    with patch.object(F, "cosine_similarity", wraps=F.cosine_similarity) as cosine:
        revised, changed, diag = model.revise(bank, edges, key, -2 * key, key, {})
    # Bound the shortlist, context polarity and incoming map comparisons.
    compared = sum(max(x.numel() for x in call.args[:2]) // cfg.state_dim
                   for call in cosine.call_args_list)
    assert compared <= n * (cfg.edge_proposals + 1 + cfg.degree)
    inspected = diag["inspected_nodes"]
    assert inspected <= n * cfg.edge_proposals * 2
    assert inspected == cfg.edge_proposals + 1  # Full shortlist, singleton, empty.
    assert revised.params["revoked"][0, p - 1].any()
    assert (changed[1:] == -1).all()


def test_asymmetric_cut_preserves_fallback_and_bounds_descendants():
    cfg = make_tiny_config(fanout=3)
    model = build(cfg)
    pages = torch.zeros(1, 73, cfg.state_dim)
    pages[:, 64::2], pages[:, 65::2] = 5, -5
    bank, edges, _ = _index(model, pages)
    u = bank.ids.size(1)
    assert bank.roles.shape == (1, u, cfg.roles, 4)
    assert bank.radius.shape == (1, u, 2)
    assert bank.ids.unique().numel() == u
    assert bank.span[0, -1].tolist() == [0, 73 * cfg.page]
    reached = set()

    def descend(node):
        assert node not in reached
        reached.add(node)
        kids = bank.children[0, node]
        kids = kids[kids >= 0]
        start, end = (bank.span[0, node] // cfg.page).tolist()
        if not len(kids):
            assert end - start == 1
            return
        assert 2 <= len(kids) <= cfg.fanout
        spans = bank.span[0, kids]
        assert (spans[:-1, 1] == spans[1:, 0]).all()
        assert spans[0, 0] == start * cfg.page and spans[-1, 1] == end * cfg.page
        for col, field in enumerate((bank.key, bank.summary)):
            distances = (field[0, start:end] - field[0, node]).norm(dim=-1)
            assert (distances <= bank.radius[0, node, col] + 1e-5).all()
        for child in kids.tolist():
            descend(child)

    descend(u - 1)
    assert len(reached) == u
    frontier = _frontier(bank)
    q = torch.randn(u, cfg.state_dim)
    slate = model.propose(bank, edges, frontier, q)
    stop = ((slate.kinds == Kind.STOP) & slate.valid).any(1)
    span = bank.span[0] // cfg.page
    lengths = span[:, 1] - span[:, 0]
    assert lengths[stop].max() == 32
    assert (lengths[stop & (span[:, 0] >= 64)] == 1).all()
    assert not stop[-1]
    calm = (lengths == 32) & stop
    assert calm.sum() == 2
    assert (((slate.kinds == Kind.CHILD) & slate.valid)[calm].sum(1) == 2).all()
    other = model.propose(bank, edges, frontier, -q)
    assert not torch.equal(slate.score_bias[calm, -1], other.score_bias[calm, -1])


def test_only_terminal_choices_charge_purchases_and_tokens():
    cfg = make_tiny_config(page=7)
    model = build(cfg)
    pages = torch.zeros(2, 8, cfg.state_dim)
    complete = torch.arange(8) < torch.tensor([[8], [1]])
    bank, edges, _ = model.index(pages, complete)
    frontier = _frontier(bank)
    slate = model.propose(bank, edges, frontier, torch.zeros(len(frontier), cfg.state_dim))
    leaf = (bank.children[frontier[:, :1], slate.ids.clamp_min(0)] < 0).all(-1)
    child = slate.valid & (slate.kinds == Kind.CHILD)
    edge = slate.valid & (slate.kinds == Kind.EDGE)
    stop = slate.valid & (slate.kinds == Kind.STOP)
    direct = slate.valid & (slate.kinds == Kind.LEAF)
    assert direct[-1, 0] and slate.ids[-1, 0] == 0  # Singleton root.
    assert (child & ~leaf).any() and (child & leaf).any()
    assert (edge & leaf).any() and (stop & ~leaf).any()
    assert not slate.resource_cost[(child & ~leaf) | edge].any()
    purchase = (child & leaf) | stop | direct
    assert (slate.resource_cost[purchase] == torch.tensor([1.0, float(cfg.page)])).all()


def test_prediction_disagreement_can_veto_an_otherwise_calm_merge():
    cfg = make_tiny_config()
    model = build(cfg)
    pages = torch.full((1, 2, cfg.state_dim), 0.02)
    pages[:, 0] *= -1
    with torch.no_grad():
        model.boundary[-1].weight.zero_()
        model.boundary[-1].bias.zero_()
        model.predictor.weight.zero_()
        model.predictor.bias.zero_()
        calm, _, _ = _index(model, pages)
        model.predictor.weight.copy_(100 * torch.eye(cfg.state_dim))
        split, _, _ = _index(model, pages)
    frontier = torch.tensor([[0, 2]])
    q = torch.zeros(1, cfg.state_dim)
    assert model.propose(calm, None, frontier, q).valid[0, -1]
    assert not model.propose(split, None, frontier, q).valid[0, -1]
    assert torch.equal(calm.children, split.children)


def test_zero_descriptors_and_holes_in_half_precision():
    cfg = make_tiny_config()
    model = build(cfg).half()
    mask = torch.tensor([[True, False, True, True, False, True]])
    pages = torch.zeros(1, 6, cfg.state_dim, dtype=torch.float16)
    pages[~mask] = torch.nan
    bank, edges, aux = model.index(pages.requires_grad_(), mask)
    leaves = (bank.children == -1).all(-1) & (bank.ids >= 0)
    assert torch.equal(bank.span[leaves][:, 0] // cfg.page, mask.nonzero()[:, 1])
    frontier = _frontier(bank)
    q = torch.randn(len(frontier), cfg.state_dim, dtype=pages.dtype)
    slate = model.propose(bank, edges, frontier, q)
    assert torch.isfinite(aux) and torch.isfinite(slate.score_bias).all()
    (aux + slate.score_bias[slate.valid].sum()).backward()
    assert pages.grad.isfinite().all() and not pages.grad[~mask].any()


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_postings_and_revised_maps_have_finite_gradients(device, dtype):
    if device == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA device lacks BF16 support")
    cfg = make_tiny_config()
    model = build(cfg, shuffle_gauge=True).to(device=device, dtype=dtype)
    pages = torch.randn(2, 17, cfg.state_dim, device=device, dtype=dtype, requires_grad=True)
    mask = torch.arange(17, device=device) < torch.tensor([[14], [0]], device=device)
    bank, edges, aux = model.index(pages, mask)
    key = pages[:, 0]
    revised, _, _ = model.revise(bank, edges, key, 2 * key, key, {})
    frontier = _frontier(bank)
    slate = model.propose(bank, revised, frontier, key[frontier[:, 0]])
    assert slate.edge_params["accum_err"].dtype == torch.float32
    assert not revised.live[1].any()
    loss = aux + slate.score_bias.float().square().mean()
    for name in ("scale", "perm", "shift", "out_bias", "delta_shift"):
        loss = loss + slate.edge_params[name].float().square().mean()
    loss.backward()
    assert torch.isfinite(loss) and pages.grad.isfinite().all() and not pages.grad[~mask].any()
    for param in model.parameters():
        if param.grad is not None:
            assert param.grad.isfinite().all()


@pytest.mark.parametrize("p", [0, 1, 2, 13, 65])
def test_cut_replay_and_empty_rows(p):
    cfg = make_tiny_config()
    model = build(cfg)
    pages = torch.randn(2, p + 5, cfg.state_dim)
    mask = torch.arange(p + 5) < torch.tensor([[p], [0]])
    cut, ce, _ = _index(model, pages[:1, :p])
    bank, edges, aux = model.index(pages.masked_fill(~mask[..., None], torch.nan), mask)
    assert torch.isfinite(aux)
    for field in vars(bank):
        torch.testing.assert_close(getattr(bank, field)[:1], getattr(cut, field))
    assert torch.equal(edges.endpoints[:1], ce.endpoints)
    assert torch.equal(edges.live[:1], ce.live)
    for key, t in edges.params.items():
        torch.testing.assert_close(t[:1], ce.params[key])
    assert (bank.ids[1] == -1).all() and not edges.live[1].any()
    slate = model.propose(bank, edges, torch.tensor([[1, 0]]), torch.zeros(1, cfg.state_dim))
    slate.check_shapes()
    assert not slate.valid.any()
    assert torch.isfinite(slate.features).all() and torch.isfinite(slate.score_bias).all()


@pytest.mark.parametrize("exact", [False, True])
def test_invariant_proposals_and_equivariant_slot_maps(exact):
    cfg = make_tiny_config()
    model = build(cfg, exact_permutations=exact)
    bank, edges, _ = _index(model, torch.randn(1, 24, cfg.state_dim))
    r = cfg.roles
    order = torch.rand(bank.roles.shape[:3]).argsort(-1)
    renamed = bank.roles.gather(2, order[..., None].expand_as(bank.roles))
    torch.testing.assert_close(model._sketch(renamed), model._sketch(bank.roles), atol=0, rtol=0)
    new, _, revision = model._edges(replace(bank, roles=renamed))
    assert torch.equal(revision, bank.revision_candidates)
    assert torch.equal(edges.endpoints, new.endpoints)
    live = edges.live
    torch.testing.assert_close(edges.params["score"][live], new.params["score"][live])
    perm = edges.params["perm"][live]
    for dim in (-2, -1):
        torch.testing.assert_close(perm.sum(dim), torch.ones_like(perm[..., 0]), atol=2e-4, rtol=0)
    a, b = edges.endpoints[live].unbind(-1)
    expected = perm.gather(1, order[0, a, :, None].expand(-1, -1, r))
    expected = expected.gather(2, order[0, b, None, :].expand(-1, r, -1))
    torch.testing.assert_close(new.params["perm"][live], expected)
    assert (edges.params["scale"].abs() <= 2.5).all()
    assert (edges.params["lip_L"] >= 1).all() and (edges.params["err_eps"] >= 0).all()
    assert (edges.params["lip_L"] <= 1.25 + 1e-6).all()


def test_slate_provenance_and_lipschitz_cutoff():
    cfg = make_tiny_config()
    model = build(cfg, err_budget=0.01)
    bank, edges, _ = _index(model, torch.randn(2, 12, cfg.state_dim))
    frontier = _frontier(bank)
    q = torch.randn(len(frontier), cfg.state_dim)
    slate = model.propose(bank, edges, frontier, q)
    slate.check_shapes()
    row, node = frontier.unbind(1)
    edge = slate.kinds == Kind.EDGE
    assert edge.any() and not slate.valid[edge].any()
    assert (slate.edge_params["err_eps"][edge] > model.err_budget).all()
    assert torch.equal(slate.edge_params["lip_truncated"], edge)
    assert not slate.provenance.valid[edge].any()
    p = edges.params
    # Raw epsilon fits, but amplification alone makes slot 1 inadmissible.
    p["err_eps"] = torch.full_like(p["err_eps"], 0.008)
    p["lip_L"] = torch.ones_like(p["lip_L"])
    p["lip_L"][..., 1] = 2
    slate = model.propose(bank, edges, frontier, q)
    f = cfg.fanout
    assert slate.valid[:, f].any() and not slate.valid[:, f + 1].any()
    assert (slate.edge_params["is_edge"] == edge).all()
    for name in ("scale", "shift", "perm", "err", "err_eps", "lip_L", "anchor_a", "anchor_b", "delta_shift"):
        assert slate.edge_params[name].shape[:2] == slate.ids.shape
    take = slate.valid[:, f]
    dep = slate.provenance
    assert (dep.valid[take, f].sum(1) == 4).all()
    assert not dep.overflow.any()
    b, i = row[take], node[take]
    a = edges.endpoints[b, i, 0, 0]
    assert torch.equal(dep.ids[take, f, 0], bank.ids[b, a])
    for col, versions in enumerate((p["src_version"], p["map_version"], edges.version), 1):
        assert torch.equal(dep.versions[take, f, col], versions[b, i, 0])
    torch.testing.assert_close(slate.edge_params["anchor_a"][take, f], bank.summary[b, i])
    torch.testing.assert_close(slate.edge_params["anchor_b"][take, f], bank.summary[b, a])
    short = build(replace(cfg, max_deps=2)).propose(bank, edges, frontier, q)
    assert short.provenance.overflow[take, f].all()


@pytest.mark.parametrize("answer_only", [False, True])
def test_gauge_shuffle_preserves_discovery_cost_and_scores(answer_only):
    cfg = make_tiny_config()
    pages = torch.randn(2, 19, cfg.state_dim)
    model = build(cfg)
    control = build(cfg, shuffle_gauge=not answer_only, shuffle_answer_gauge=answer_only)
    control.load_state_dict(model.state_dict())
    bank, edges, _ = _index(model, pages)
    same, shuffled, _ = _index(control, pages)
    assert torch.equal(edges.endpoints, shuffled.endpoints)
    assert torch.equal(edges.live, shuffled.live)
    frontier = _frontier(bank)
    q = torch.randn(len(frontier), cfg.state_dim)
    a = model.propose(bank, edges, frontier, q)
    b = control.propose(same, shuffled, frontier, q)
    for name in ("valid", "kinds", "ids", "features", "score_bias", "resource_cost"):
        assert torch.equal(getattr(a, name), getattr(b, name))
    for name in ("guard_logit", "err", "lip_L"):
        assert torch.equal(a.edge_params[name], b.edge_params[name])
    query = ("perm", "scale", "shift")
    for name in (*query, "out_low_rank_u", "out_low_rank_v", "out_bias"):
        for row, live in enumerate(edges.live):
            original = edges.params[name][row, live]
            moved = shuffled.params[name][row, live]
            if answer_only and name in query:
                assert torch.equal(original, moved)
            else:
                assert not torch.equal(original, moved)
                assert torch.equal(original.roll(-1, 0), moved)

    # Exercise actual executor inputs after an edit, when delta_shift is
    # nonzero and incoming links of the edited node have been withdrawn.
    small = pages[:1, :3]
    bank, edges, _ = _index(model, small)
    same, shuffled, _ = _index(control, small)
    key = bank.summary[:, edges.endpoints[0, 0, 0, 0]]
    edges, _, _ = model.revise(bank, edges, key, -2 * key, key, {})
    shuffled, _, _ = control.revise(same, shuffled, key, -2 * key, key, {})
    assert torch.equal(edges.live, shuffled.live)
    frontier = _frontier(bank)
    q = key.expand(len(frontier), -1)
    a = model.propose(bank, edges, frontier, q)
    b = control.propose(same, shuffled, frontier, q)
    edge = a.valid & (a.kinds == Kind.EDGE)
    assert torch.equal(a.valid, b.valid) and torch.equal(a.features, b.features)
    assert a.edge_params["delta_shift"][edge].abs().sum() > 0
    for name in (*query, "out_low_rank_u", "out_low_rank_v", "out_bias", "delta_shift"):
        original, moved = a.edge_params[name][edge], b.edge_params[name][edge]
        if answer_only and name in query:
            assert torch.equal(original, moved)
        else:
            assert not torch.equal(original, moved)
            torch.testing.assert_close(original.roll(-1, 0), moved)


@pytest.mark.parametrize("no_degree", [False, True])
def test_vertical_only_and_no_stop(no_degree):
    cfg = make_tiny_config(degree=0, edge_proposals=0) if no_degree else make_tiny_config()
    model = build(cfg, edges_off=not no_degree, allow_stop=False)
    bank, edges, _ = _index(model, torch.randn(2, 9, cfg.state_dim))
    frontier = _frontier(bank)
    slab = model.propose(bank, edges, frontier, torch.randn(len(frontier), cfg.state_dim))
    slab.check_shapes()
    assert edges is None
    assert slab.valid.any() and (slab.kinds[slab.valid] == Kind.CHILD).all()
    assert not slab.edge_params["is_edge"].any()
    event = torch.randn(2, cfg.state_dim)
    after, changed, diag = model.revise(bank, edges, event, event, event, {})
    assert after is None and (changed == -1).all()
    assert diag["inspected_nodes"] == 0
    assert all(v == 0 for v in diag.values())


def test_gradients_reach_active_gates_and_both_maps():
    cfg = make_tiny_config()
    model = build(cfg)
    x = torch.randn(2, 17, cfg.state_dim)
    x[0] *= 0.1
    bank, edges, aux = _index(model, x.requires_grad_())
    frontier = _frontier(bank)
    q = torch.randn(len(frontier), cfg.state_dim, requires_grad=True)
    slate = model.propose(bank, edges, frontier, q)
    selected = slate.valid & (slate.kinds == Kind.EDGE)
    assert selected.any()
    loss = slate.score_bias[slate.valid].square().mean() + aux
    # Include the executable affine return, independently of the fit loss.
    p = slate.edge_params
    u, v = p["out_low_rank_u"][selected], p["out_low_rank_v"][selected]
    donor = p["anchor_b"][selected].unsqueeze(-1)
    answer = donor + u @ (v.transpose(1, 2) @ donor)
    loss = loss + (answer.squeeze(-1) + p["out_bias"][selected]).square().mean()
    loss.backward()
    for param in (x, q, model.role_proj.weight, model.sinkhorn_scorer.weight, model.boundary[0].weight,
                  model.split_weights, model.predictor.weight, model.residual.weight, model.stop_guard.weight,
                  model.edge_bias, model.scope_guard.weight, model.input_gauge.weight, model.output_gauge.weight,
                  model.error_head.weight):
        assert param.grad is not None and param.grad.isfinite().all()
        assert param.grad.abs().sum() > 0
    for grad in model.output_gauge.weight.grad.split(
        (cfg.state_dim * model.rank, cfg.state_dim * model.rank, cfg.state_dim)
    ):
        assert grad.abs().sum() > 0


def _chain(**kwargs):
    """A -> B -> E and an independent X -> Y, with fixed noncommuting maps."""
    cfg = make_tiny_config(state_dim=6, degree=1, max_hops=2)
    model = build(cfg, **kwargs).double()
    eye = torch.eye(cfg.state_dim, dtype=torch.double)
    bank, raw, _ = _index(model, eye[:5][None])
    params = {k: v.detach().clone() for k, v in raw.params.items()}
    live = torch.zeros_like(raw.live)
    endpoints = torch.full_like(raw.endpoints, -1)
    for a, b in ((0, 1), (1, 2), (3, 4)):
        live[0, b, 0] = True
        endpoints[0, b, 0] = torch.tensor([a, b])
        params["anchor_a"][0, b, 0] = params["last_source"][0, b, 0] = eye[a]
        params["anchor_b"][0, b, 0] = eye[b]
    params["out_low_rank_u"].zero_()
    params["out_low_rank_v"].zero_()
    params["out_low_rank_u"][0, 1, 0, :, 0] = 0.75 * eye[1]
    params["out_low_rank_v"][0, 1, 0, :, 0] = eye[0]
    params["out_low_rank_u"][0, 2, 0, :, 0] = -eye[2]
    params["out_low_rank_v"][0, 2, 0, :, 0] = eye[1]
    params["out_bias"].fill_(0.25)
    params["guard_logit"].fill_(1)
    params["err_eps"].fill_(0.2)
    params["lip_L"].fill_(2)
    edges = replace(raw, endpoints=endpoints, live=live, params=params)
    return model, bank, edges


def test_propose_composes_path_error_per_frontier_row():
    model, bank, edges = _chain(err_budget=0.5)
    frontier = torch.tensor([[0, 2], [0, 1], [0, 4]])
    q = bank.key[:, 0].expand(len(frontier), -1)
    first = model.propose(bank, edges, frontier, q)
    edge = first.kinds == Kind.EDGE
    assert edge.sum() == 3 and first.valid[edge].all()
    eps = first.edge_params["err_eps"][edge]
    lip = first.edge_params["lip_L"][edge]
    torch.testing.assert_close(eps, torch.full_like(eps, 0.2))
    torch.testing.assert_close(lip, torch.full_like(lip, 2.0))
    torch.testing.assert_close(first.edge_params["err"][edge], eps)

    # The second row follows the first edge. The last row lands exactly on budget.
    prior = eps.new_tensor([0.0, eps[0], 0.15])
    error = model.compose_hop_error(prior, eps, lip)
    torch.testing.assert_close(error, eps.new_tensor([0.2, 0.6, 0.5]))
    torch.testing.assert_close(model.compose_hop_error(prior, eps, lip * 0.25), eps + prior)
    slate = model.propose(bank, edges, frontier, q, path_err=prior)
    assert slate.valid[edge].tolist() == [True, False, True]
    assert torch.equal(slate.edge_params["lip_truncated"], first.valid & ~slate.valid)
    assert torch.equal(slate.edge_params["trunc_path_err"], slate.edge_params["lip_truncated"])
    assert slate.edge_params["lip_truncated"].sum() == 1


def test_reverse_lookup_tracks_gain_and_disjoint_rejection_reasons():
    model, bank, edges = _chain()
    assert model.err_budget == 1.5 and Config().max_hops == 3
    p = edges.params
    # E <- B <- A. The outer map doubles the inner error.
    p["err_eps"][0, 2, 0], p["lip_L"][0, 2, 0] = 0.1, 2
    p["err_eps"][0, 1, 0], p["lip_L"][0, 1, 0] = 0.8, 1
    q, f = bank.key[:, 0], model.cfg.fanout
    first = model.propose(bank, edges, torch.tensor([[0, 2]]), q,
                          path_err=q.new_zeros(1), path_gain=q.new_ones(1))
    assert first.valid[0, f]
    second = model.propose(bank, edges, torch.tensor([[0, 1]]), q,
                           path_err=first.edge_params["path_err"][:, f],
                           path_gain=first.edge_params["path_gain"][:, f])
    assert second.edge_params["path_err"][0, f].item() == pytest.approx(1.7)
    assert second.edge_params["trunc_path_err"][0, f] and not second.valid[0, f]
    assert second.edge_params["path_gain"][0, -1] == 2
    assert second.edge_params["path_err"][0, -1].item() == pytest.approx(0.1)

    p["err_eps"][0, 2, 0] = 0.8
    p["accum_err"][0, 1:3, 0] = 2
    slate = model.propose(bank, edges, torch.tensor([[0, 1], [0, 2]]), q.expand(2, -1))
    assert slate.edge_params["trunc_local_amp"][:, f].tolist() == [False, True]
    assert slate.edge_params["trunc_rev_err"][:, f].tolist() == [True, False]
    assert slate.edge_params["lip_truncated"].sum() == 2


def test_malformed_revoked_and_self_links_are_padding_before_scoring():
    model, bank, edges = _chain()
    edges.endpoints[0, 1, 0, 0] = 1
    edges.endpoints[0, 2, 0, 0] = bank.ids.size(1)
    edges.params["revoked"][0, 4, 0] = True
    for key in ("score", "shift", "out_low_rank_u"):
        edges.params[key].fill_(torch.nan)
    right = edges.params["out_low_rank_v"].requires_grad_()
    frontier = torch.tensor([[0, 1], [0, 2], [0, 4]])
    slate = model.propose(bank, edges, frontier, bank.key[0, :3])
    f = model.cfg.fanout
    assert (slate.kinds[:, f] == Kind.PAD).all() and (slate.ids[:, f] == -1).all()
    assert not slate.valid[:, f].any() and not slate.provenance.valid[:, f].any()
    assert slate.edge_params["raw_offers"].sum() == 3
    assert slate.edge_params["trunc_cycle"].sum() == 1
    assert slate.edge_params["trunc_scope"].sum() == 2
    assert not slate.edge_params["lip_truncated"].any()
    assert not slate.score_bias[:, f].any() and not slate.features[:, f].any()
    assert all(t.isfinite().all() for t in slate.edge_params.values())
    slate.edge_params["out_bias"].sum().backward()
    assert torch.isfinite(right.grad).all() and not right.grad.any()


def test_reciprocal_revision_does_not_reenter_edited_source():
    model, bank, edges = _chain()
    edges.endpoints[0, 0, 0] = torch.tensor([1, 0])
    edges.live[0, 0, 0] = True
    key = bank.key[:, 0]
    revised, _, diag = model.revise(bank, edges, key, 2 * key, key, {})
    assert diag["edges_revoked"] == 0 and diag["edges_revised"] == 2
    assert revised.live[0, 0, 0] and not revised.params["revoked"][0, 0, 0]
    assert not revised.params["delta_cache"][0, 0, 0].any()


def test_revision_difference_two_hops_preserves_exceptions_and_is_idempotent():
    model, bank, edges = _chain()
    before = {k: v.clone() for k, v in vars(bank).items()}
    h_a, h_b, h_e = bank.summary[0, :3]
    value = (2 * h_a + 0.3 * h_e).unsqueeze(0).detach().requires_grad_()
    key = h_a[None]
    ctx = torch.zeros_like(key)
    frontier = torch.tensor([[0, 1], [0, 2], [0, 4]])
    old = model.propose(bank, edges, frontier, key.expand(3, -1))
    f = model.cfg.fanout
    assert old.valid[:, f].all()
    new, changed, diag = model.revise(bank, edges, key, value, ctx, {})
    p = new.params
    eye = torch.eye(6, dtype=value.dtype)
    ba = eye + 0.75 * torch.outer(h_b, h_a)
    eb = eye - torch.outer(h_e, h_b)
    r_b = h_b - ba @ h_a - 0.25
    r_e = h_e - eb @ h_b - 0.25
    assert r_b.norm() > 0 and r_e.norm() > 0
    expected_b = ba @ value[0] + 0.25 + r_b
    expected_e = eb @ expected_b + 0.25 + r_e
    cache = p["delta_cache"][0, :, 0]
    torch.testing.assert_close(h_b + cache[1], expected_b)
    torch.testing.assert_close(h_e + cache[2], expected_e)
    assert diag["edges_revised"] == 2 and diag["edges_revoked"] == diag["lip_truncated"] == 0
    assert diag["delta_transport_norm"] > 0 and diag["crossed_interaction_norm"] < 1e-12
    assert set(changed[changed >= 0].tolist()) == set(old.provenance.ids[:2, f, 3].tolist())
    assert (changed[0, 2:] == -1).all()
    assert torch.equal(new.version - edges.version, (p["src_version"] - edges.params["src_version"]))
    assert torch.equal(p["map_version"], edges.params["map_version"])
    updated = model.propose(bank, new, frontier, key.expand(3, -1))
    torch.testing.assert_close(updated.edge_params["delta_shift"][:2, f], cache[1:3])

    def push(row, answer):
        # Executor-style affine return on a terminal public feature.
        params = updated.edge_params
        u = params["out_low_rank_u"][row, f]
        v = params["out_low_rank_v"][row, f]
        bias = params["out_bias"][row, f] + params["delta_shift"][row, f]
        return answer + u @ (v.T @ answer) + bias

    returned_b = push(0, updated.features[0, f])
    torch.testing.assert_close(returned_b, expected_b)
    torch.testing.assert_close(push(1, returned_b), expected_e)
    torch.testing.assert_close(push(1, updated.features[1, f]), expected_e)
    for name, tensor in p.items():
        assert torch.equal(tensor[:, 3:], edges.params[name][:, 3:])
    assert not edges.params["delta_cache"].any()
    assert all(torch.equal(v, before[k]) for k, v in vars(bank).items())

    replay, ids, report = model.revise(bank, new, key, value, ctx, {})
    assert (ids == -1).all() and report["edges_revised"] == 0
    assert torch.equal(replay.version, new.version)
    torch.testing.assert_close(replay.params["delta_cache"], p["delta_cache"])
    later, _, _ = model.revise(bank, replay, key, value + 1, ctx, {"src_version": torch.tensor([9])})
    torch.testing.assert_close(later.params["delta_cache"][0, 2, 0], eb @ ba @ (value[0] + 1 - h_a))
    stale, ids, _ = model.revise(bank, later, key, value, ctx, {"src_version": torch.tensor([8])})
    assert (ids == -1).all() and torch.equal(stale.version, later.version)
    (cache[2].sum() + diag["crossed_interaction_norm"]).backward()
    assert torch.isfinite(value.grad).all() and value.grad.abs().sum() > 0


def test_absolute_control_and_accumulated_error_truncation():
    model, bank, edges = _chain(delta_transport=False)
    key = bank.key[:, 0]
    value = 2 * key
    absolute, _, diag = model.revise(bank, edges, key, value, key, {})
    predicted = bank.summary[:, 1] + absolute.params["delta_cache"][:, 1, 0]
    torch.testing.assert_close(predicted, value + 1.5 * bank.summary[:, 1] + 0.25)
    assert diag["crossed_interaction_norm"] > 0
    model, bank, edges = _chain(err_budget=0.5)
    new, _, diag = model.revise(bank, edges, key, value, key, {})
    # Both local checks cost 0.4. The second return incurs 0.2 + 2 * 0.2.
    assert diag["edges_revised"] == 1 and diag["lip_truncated"] == 1
    assert diag["trunc_rev_err"] == 1 and diag["trunc_local_amp"] == 0
    assert not new.params["delta_cache"][0, 2].any()
    slate = model.propose(bank, new, torch.tensor([[0, 1], [0, 2]]), key.expand(2, -1))
    f = model.cfg.fanout
    assert slate.valid[:, f].tolist() == [True, False]
    assert slate.edge_params["lip_truncated"][:, f].tolist() == [False, True]


def test_polarity_revokes_cached_chain_and_spares_independent_edge():
    model, bank, edges = _chain()
    key = bank.key[:, 0]
    revised, _, _ = model.revise(bank, edges, key, 2 * key, key, {})
    new, changed, diag = model.revise(bank, revised, key, 2 * key, -key, {})
    assert diag["edges_revoked"] == 2 and diag["edges_revised"] == 0
    assert (changed >= 0).sum() == 2
    assert new.params["revoked"][0, 1:3].all() and not new.live[0, 1:3].any()
    assert new.live[0, 4, 0] and not new.params["revoked"][0, 4, 0]
    assert torch.equal(new.params["src_version"], revised.params["src_version"])
    assert torch.equal(new.params["map_version"] - revised.params["map_version"],
                       new.params["revoked"].long())
    replay, ids, _ = model.revise(bank, new, key, 3 * key, key, {})
    assert (ids == -1).all() and torch.equal(replay.live, new.live)
    # A stale live bit alone must never reactivate a withdrawn guard.
    stale = replace(new, live=edges.live)
    slate = model.propose(bank, stale, torch.tensor([[0, 1], [0, 2], [0, 4]]), key.expand(3, -1))
    assert slate.valid[:, model.cfg.fanout].tolist() == [False, False, True]


def test_incoming_map_requires_negative_context_or_opposed_nontrivial_values():
    model, bank, edges = _chain()
    a, b = bank.key[:, 0], bank.key[:, 1]
    for current, value, context, revoke in (
        (b, b + 0.01 * a, b, False),
        (b, a - 0.5 * b, b, False),
        (b, a - b, b, True),
        (1e-4 * b, -b, b, False),
        (b, -1e-4 * b, b, False),
        (b, b, -b, True),
    ):
        edges.params["anchor_b"][:, 1, 0] = current
        updated, _, _ = model.revise(bank, edges, b, value, context, {})
        assert updated.params["revoked"][0, 1, 0] == revoke
        assert updated.live[0, 1, 0] != revoke


def test_local_override_reopens_incoming_map_and_changes_downstream_source():
    model, bank, edges = _chain()
    a, b = bank.key[:, 0], bank.key[:, 1]
    # This update predicts -b at B, so the local override contradicts the
    # cached value even though it agrees with the original anchor.
    revised, _, _ = model.revise(bank, edges, a, a - 2 * b, a, {})
    local, changed, diag = model.revise(bank, revised, b, 3 * b, b, {})
    assert diag["edges_revoked"] == 1 and diag["edges_revised"] == 1
    assert (changed >= 0).sum() == 2
    assert local.params["revoked"][0, 1, 0] and local.live[0, 2, 0]
    assert local.params["source_slot"][0, 2, 0] == -1
    torch.testing.assert_close(local.params["delta_cache"][:, 2, 0], 2 * b - 2 * bank.key[:, 2])
    after, ids, _ = model.revise(bank, local, a, 4 * a, a, {})
    assert (ids == -1).all()
    assert torch.equal(after.params["delta_cache"], local.params["delta_cache"])
