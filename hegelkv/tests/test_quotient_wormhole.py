"""Causal routing, quotient classes and matched ablations on small public fixtures."""
from dataclasses import replace
from io import BytesIO
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from hegelkv import r6_qwen_adapter as r6, train_eval
from hegelkv.bench_suite import sample_batch
from hegelkv.interface import Kind
from hegelkv.modules.m4_vanilla import PoincareHierarchy
from hegelkv.quotient.equivalence import EquivalencePartitioner
from hegelkv.quotient.m4_quotient import PoincareQuotientGeometry, QuotientDirectory
from hegelkv.testing import make_dummy_slate, make_tiny_config


ARMS = ("m4_quotient_glued", "m4_quotient_portal")
LENGTHS = {"r3": 336, "r4": 384, "r6": 288}  # Sixteen physical archive pages each.
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
DEVICES = ("cpu", pytest.param("cuda", marks=CUDA))


@pytest.fixture(scope="module", autouse=True)
def small_fixtures():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(23)
            yield
    finally:
        torch.set_num_threads(threads)


def _config(regime):
    return make_tiny_config(width=16, beam=4, top_pages=4 if regime == "r3" else 1,
                            vocab_size=512, n_classes=256)


def _public(regime, cfg, device):
    kwargs = dict(cfg=cfg, device=device, batch_pairs=1, seq_len=LENGTHS[regime], seed=7)
    if regime == "r6":
        return r6.make_synthetic_r6_batch(**kwargs)[0]
    return sample_batch(regime, variant="compact" if regime == "r3" else "native", **kwargs).public


def _route(model, public):
    if public.frozen is None:
        return model(public, return_trace=True)
    engine = r6._r6_frontend(model, "kvbind_hier", r6._SYNTHETIC_DIM, 1,
                             public.cut.device, grad_checkpoint=False).eval()
    query, pages, _ = engine(public)
    assert model.topology.normalize_interior_keys
    return model.forward_preencoded(public, query, pages, return_trace=True)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("regime", LENGTHS)
@pytest.mark.parametrize("arm", ARMS)
@torch.no_grad()
def test_off_matches_vanilla(arm, regime, device):
    cfg = _config(regime)
    public = _public(regime, cfg, device)
    vanilla = train_eval.build_arm("m4_vanilla", cfg).to(device).eval()
    vanilla.topology.stop.bias.fill_(-30)  # Exercise the whole descent, including STOP scores.
    model = train_eval.build_arm(arm, cfg, {"quotient_off": True}).to(device).eval()
    missing, unexpected = model.load_state_dict(vanilla.state_dict(), strict=False)
    assert not unexpected and all(k.startswith("topology.partitioner.") for k in missing)
    ref, out = _route(vanilla, public), _route(model, public)
    assert model.topology.partitioner.quotient_off
    torch.testing.assert_close(out.logits, ref.logits, atol=1e-5, rtol=0)
    torch.testing.assert_close(out.aux_loss, ref.aux_loss, atol=1e-5, rtol=0)
    # The controls retain their padded slots and R3 can prepend a purchase slot.
    a, b = out.route, ref.route
    assert torch.equal(a.valid.sum(-1), b.valid.sum(-1))
    for key in ("ids", "kind", "chosen", "scores"):
        torch.testing.assert_close(getattr(a, key)[a.valid], getattr(b, key)[b.valid],
                                   atol=1e-5, rtol=0)
    assert out.telemetry.totals["hops"] == 0


@pytest.mark.parametrize("arm", ARMS)
def test_r6_checkpoint_preserves_controls_and_direct_space(arm):
    cfg = _config("r6")
    flags = {"sham_quotient": True, "init_tau": .71}
    model = r6._r6_arm(arm, cfg, flags, "cpu")
    frontend = r6._r6_frontend(model, "kvbind_hier", r6._SYNTHETIC_DIM, 1, "cpu")
    with torch.no_grad():
        model.topology.partitioner.raw_tau.add_(.2)
    checkpoint = BytesIO()
    torch.save(dict(arm=arm, seed=1, ablation_flags=flags, cfg=r6._checkpoint_dims(cfg),
                    frozen_frontend="kvbind_hier", input_dim=r6._SYNTHETIC_DIM,
                    model_state=model.state_dict(), frontend_state=frontend.state_dict()), checkpoint)
    checkpoint.seek(0)
    restored, _, _, _ = r6.load_r6_checkpoint(checkpoint, "cpu")
    assert restored.topology.normalize_interior_keys and restored.topology.partitioner.sham_quotient
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), atol=0, rtol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("regime", LENGTHS)
@pytest.mark.parametrize("arm", ARMS)
@torch.no_grad()
def test_suffix_invariance(arm, regime, device):
    cfg = _config(regime)
    model = train_eval.build_arm(arm, cfg).to(device).eval()
    public = _public(regime, cfg, device)
    p = cfg.page
    # Cut inside the archive so the suffix includes an unfinished sibling and whole pages.
    cut = (8 + torch.arange(len(public.cut), device=device)) * p + 5
    public = replace(public, cut=cut[:, None].expand_as(public.cut))

    def suffix(x):
        return torch.arange(x.size(1), device=device) >= cut[:, None]

    if public.frozen is None:
        tokens = public.tokens.clone()
        tokens[:, p:3*p] = 35  # Guarantee at least one active pair.
        public = replace(public, tokens=tokens)
        changed = replace(public, tokens=torch.where(suffix(tokens), (tokens + 17) % 192, tokens))
    else:
        f = public.frozen
        neutral = f.neutral_address.clone()
        neutral[:, 2*p:3*p] = neutral[:, p:2*p]
        public = replace(public, frozen=replace(f, neutral_address=neutral))
        changed = replace(public, frozen=replace(
            f, writer=f.writer + 7 * suffix(f.writer)[..., None],
            neutral_address=neutral - 9 * suffix(neutral)[..., None]))
    peers = []
    with model.topology.partitioner.register_forward_hook(lambda m, args, out: peers.append(out)):
        before, after = _route(model, public), _route(model, changed)
    assert peers[0][1].any()
    torch.testing.assert_close(peers[0], peers[1], rtol=0, atol=0)
    torch.testing.assert_close(vars(before.route), vars(after.route), rtol=0, atol=0)
    torch.testing.assert_close(before.logits, after.logits, rtol=0, atol=0)
    torch.testing.assert_close(before.aux_loss, after.aux_loss, rtol=0, atol=0)
    if public.tokens is not None:
        torch.testing.assert_close(before.event_logits, after.event_logits, rtol=0, atol=0)
        assert torch.equal(before.event_pos, after.event_pos)


def _visible_peer_levels(tree, leaves, width, *, pad_value=0.):
    pages = F.pad(leaves, (0, 0, 0, width - leaves.size(1)), value=pad_value)
    bank, _, _ = tree.index(pages, torch.arange(width)[None] < leaves.size(1))
    levels = []
    for level in bank.node_level.unique():
        visible = (bank.node_level == level) & (bank.ids[0] >= 0)
        start = bank.ids[0, visible][0]
        peers = bank.peer_ids[0, visible]
        local = torch.where(peers >= 0, peers - start, peers)
        # Compare the raw FP32 bits, including the sign of zero in unused slots.
        bits = bank.peer_weight[0, visible].view(torch.int32)
        levels.append((local, bank.peer_valid[0, visible], bits))
    return levels


@torch.no_grad()
def test_masked_suffix_width_preserves_peers_and_weights_at_every_level():
    cfg = make_tiny_config()
    tree = QuotientDirectory(cfg)
    torch.nn.init.eye_(tree.key.weight)
    # Two open chains of three parents force greedy matching at level one.
    a, b = torch.eye(cfg.state_dim)[:2]
    parents = torch.stack([a, a - b, -b, -a, b - a, b])
    leaves = parents.repeat_interleave(cfg.fanout, 0)[None]

    first = _visible_peer_levels(tree, leaves, 25, pad_value=torch.nan)
    parent_peers, _, _ = first[1]
    assert len(first) == 4 and parent_peers[1, 0] >= 0
    second = _visible_peer_levels(tree, leaves, 26, pad_value=torch.nan)
    torch.testing.assert_close(first, second, rtol=0, atol=0)


@pytest.mark.parametrize("sham_quotient", [False, True])
@torch.no_grad()
def test_masked_suffix_near_tie_preserves_peers_at_every_level(sham_quotient):
    cfg = make_tiny_config(state_dim=16, degree=2)
    tree = QuotientDirectory(cfg)
    tree.set_sham_quotient(sham_quotient)
    torch.nn.init.eye_(tree.key.weight)
    # Four nearly identical parents expose FP32 mean drift at widths 25 and 29.
    parents = torch.randn(6, cfg.state_dim, generator=torch.Generator().manual_seed(51))
    parents[:4] = parents[0] + 1e-3 * parents[:4]
    leaves = parents.repeat_interleave(cfg.fanout, 0)[None]

    reference = _visible_peer_levels(tree, leaves, 25)
    _, parent_valid, _ = reference[1]
    assert len(reference) == 4 and parent_valid.any()
    for width in (24, 29):
        torch.testing.assert_close(_visible_peer_levels(tree, leaves, width), reference, rtol=0, atol=0)


@pytest.mark.parametrize("degree", [1, 2, 4])
def test_classes_centering_and_sham(degree):
    cfg = make_tiny_config(degree=degree)
    tree = QuotientDirectory(cfg)
    torch.nn.init.eye_(tree.key.weight)
    torch.testing.assert_close(tree.partitioner.equiv_proj.weight, torch.eye(cfg.state_dim))
    assert tree.partitioner.tau.item() == pytest.approx(.55)
    # Two tight triples about the shared background, then two exact mean keys.
    pages = torch.ones(3, 9, cfg.state_dim)
    triple = torch.tensor([[1., 0.], [.96, .28], [.96, -.28]])
    pages[0, :3, :2] += triple
    pages[0, 3:6, :2] -= triple
    pages[2, 0] = 7
    complete = torch.ones(3, 9, dtype=torch.bool)
    complete[:, -1] = False
    complete[2, 1:] = False
    pages[~complete] = torch.nan
    bank, edges, _ = tree.index(pages, complete)
    assert edges is None
    valid, ids = bank.peer_valid, bank.peer_ids
    assert valid.size(-1) == min(2, degree)
    assert valid[0, :6].any() and not valid[0, 6:9].any()
    assert not valid[1:].any() and not valid[:, -1].any()
    assert (ids[~valid] == -1).all() and (bank.peer_weight[~valid] == 0).all()
    assert ((bank.peer_weight[valid] > .5) & (bank.peer_weight[valid] <= 1)).all()
    assert (bank.peer_weight[..., 0] >= bank.peer_weight[..., -1]).all()
    if degree >= 2:
        assert (valid[0, :6].sum(-1) == 2).all()
    for row, u in (bank.ids >= 0).nonzero().tolist():
        group = {u, *ids[row, u, valid[row, u]].tolist()}
        assert len(group) == 1 + int(valid[row, u].sum()) <= 1 + min(2, degree)
        for v in group:
            assert bank.ids[row, v] == v and bank.node_level[u] == bank.node_level[v]
            assert {v, *ids[row, v, valid[row, v]].tolist()} == group
    rate = tree.partitioner.last_active_rate
    # Six eligible leaves and two eligible (opposite) pooled keys in the first row.
    assert rate == pytest.approx(int(valid.any(-1).sum()) / 8)
    tree.set_sham_quotient(True)
    sham, _, _ = tree.index(pages, complete)
    assert 0 < rate == tree.partitioner.last_active_rate
    assert torch.equal(valid.sum(-1), sham.peer_valid.sum(-1))
    i, u, slot = sham.peer_valid.nonzero(as_tuple=True)
    v = sham.peer_ids[i, u, slot]
    assert (v != u).all() and (bank.ids[i, v] >= 0).all()
    assert (bank.node_level[u] == bank.node_level[v]).all()
    assert not torch.equal(ids, sham.peer_ids)
    sham.peer_weight.sum().backward()
    for param in (tree.partitioner.raw_tau, tree.partitioner.equiv_proj.weight, tree.key.weight):
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0
    tree.set_quotient_off(True)
    off, _, _ = tree.index(pages, complete)
    assert (off.peer_ids == -1).all() and not off.peer_valid.any() and not off.peer_weight.any()
    assert tree.partitioner.last_active_count == tree.partitioner.last_eligible_count == 0


def test_quotient_rates_pool_node_and_candidate_counts():
    cfg = make_tiny_config()
    model = train_eval.build_arm("m4_quotient_glued", cfg)
    tree = model.topology
    torch.nn.init.eye_(tree.key.weight)
    # Two triples plus two opposing parents, then just two opposing leaves.
    pages = torch.zeros(1, 6, cfg.state_dim)
    pages[0, :3, 0], pages[0, 3:, 0] = 1, -1
    for batch, active, total, overrides in ((pages, 6, 8, 4), (pages[:, 2:4], 0, 2, 0)):
        tree.index(batch, torch.ones(batch.shape[:2], dtype=torch.bool))
        part = tree.partitioner
        assert (part.last_active_count, part.last_eligible_count) == (active, total)
        assert part.last_active_rate == active / total
        slate = make_dummy_slate(cfg, active_rows=1, cand_cap=total)
        valid = (slate.ids < overrides)[..., None]
        params = dict(quotient_peer_valid=valid, quotient_peer_weight=valid.float(),
                      quotient_peer_features=torch.zeros_like(slate.features[:, :, None]))
        model.geometry.score(torch.zeros(1, cfg.state_dim), replace(slate, edge_params=params))
        assert model.geometry.last_override_rate == overrides / total

    assert all(type(value) is int for value in vars(tree.rates).values())
    assert tree.quotient_active_rate() == .6
    assert tree.quotient_override_stats() == dict(quotient_active_rate=.6, quotient_override_rate=.4)
    saved = replace(tree.rates)
    tree.reset_quotient_stats()
    assert tree.rates is model.geometry.rates and not any(vars(tree.rates).values())
    tree.reset_quotient_stats(saved)
    assert model.geometry.rates == saved


@pytest.mark.parametrize("euclidean", [False, True])
def test_unit_weight_zero_distance_without_inflation_or_query_warp(euclidean):
    cfg = make_tiny_config()
    base = PoincareHierarchy(cfg, euclidean_limit=euclidean)
    geo = PoincareQuotientGeometry(cfg, euclidean_limit=euclidean)
    geo.load_state_dict(base.state_dict())
    slate = make_dummy_slate(cfg, active_rows=2, cand_cap=3)
    slate.features[1, 1] = slate.features[1, 0]
    q = slate.features[:, 0].clone().requires_grad_()
    raw, tq, _, aux = base.score(q, slate)
    pv = torch.tensor([[[True], [True], [False]]]).expand(2, -1, -1)
    pf = slate.features[:, [1, 0, 2], None].masked_fill(~pv[..., None], torch.nan)
    params = dict(quotient_peer_features=pf, quotient_peer_valid=pv, quotient_peer_weight=pv.float())
    scores, actual, guard, penalty = geo.score(q, replace(slate, edge_params=params))
    assert raw[0, 0] > raw[0, 1]
    torch.testing.assert_close(scores[:, 0], scores[:, 1], atol=1e-6, rtol=0)
    torch.testing.assert_close(scores[1], raw[1], atol=1e-6, rtol=0)
    torch.testing.assert_close((actual, penalty), (tq, aux), atol=0, rtol=0)
    assert (guard[:, -1] == 12).all() and (F.logsigmoid(guard[:, -1]) > -1e-4).all()
    assert not guard[:, :-1].any() and geo.last_override_rate == pytest.approx(1/6)
    scores.sum().backward()
    assert torch.isfinite(q.grad).all() and torch.isfinite(geo.feature_radius.weight.grad).all()
    glued = dict(params, glued_slot_valid=slate.valid, glued_slot_weight=torch.full_like(raw, .8))
    penalized = geo.score(q, replace(slate, edge_params=glued))[0]
    torch.testing.assert_close(penalized, scores + raw.new_tensor(.8).log())
    inactive = replace(slate, kinds=torch.full_like(slate.kinds, Kind.CHILD),
                       edge_params={key: torch.zeros_like(value) for key, value in glued.items()})
    torch.testing.assert_close(geo.score(q, inactive), base.score(q, inactive), rtol=0, atol=0)
    assert geo.last_override_rate == 0


@pytest.mark.parametrize("mode", ["glued", "portal"])
def test_reciprocal_offer_pays_one_log_weight(mode):
    cfg = make_tiny_config()
    tree = QuotientDirectory(cfg, mode=mode, allow_stop=True)
    torch.nn.init.eye_(tree.key.weight)
    # After centering, leaves 1 and 4 form a pair across two unpaired parents.
    pages = torch.zeros(1, 8, cfg.state_dim)
    pages[0, :, 0] = 2
    pages[0, 1, 0], pages[0, 4, 0] = 0, 1
    bank, edges, _ = tree.index(pages, torch.ones(1, 8, dtype=torch.bool))
    w = torch.tensor(.8, requires_grad=True)
    bank = replace(bank, peer_weight=w * bank.peer_valid)
    if edges is not None:
        edges = replace(edges, params=dict(edges.params, peer_weight=bank.peer_weight))
    node = 8 if mode == "glued" else 1
    q = torch.zeros(1, cfg.state_dim)
    slate = tree.propose(bank, edges, torch.tensor([[0, node]]), q)
    params = slate.edge_params
    extra = params["glued_slot_valid"]
    origin = params["glued_source_id"]
    assert origin.dtype == torch.int64 and origin.shape == slate.ids.shape
    assert (origin[~extra] == -1).all() and origin[extra].tolist() == [1]
    assert slate.ids[extra].tolist() == [4]
    assert params["quotient_peer_ids"][extra][0, 0] == 1

    geo = PoincareQuotientGeometry(cfg)
    torch.nn.init.zeros_(geo.feature_radius.weight)
    torch.nn.init.zeros_(geo.feature_radius.bias)
    raw = PoincareHierarchy.score(geo, q, slate)[0]
    assert raw[slate.valid & (slate.ids == 1)].item() == 0
    assert raw[extra].item() == pytest.approx(-1.)
    score = geo.score(q, slate)[0][extra]
    assert score.item() == pytest.approx(-.223144, abs=1e-6)
    score.backward()
    assert w.grad.item() == pytest.approx(1.25)


def test_small_sham_weights_keep_distinct_tolls_and_gradients():
    cfg = make_tiny_config()
    geo = PoincareQuotientGeometry(cfg)
    # Put both representatives below the peer even after the small weight.
    torch.nn.init.constant_(geo.raw_temp, -5.)
    slate = make_dummy_slate(cfg, active_rows=1, cand_cap=2)
    inner, outer = (torch.tensor(2.5e-7, requires_grad=True) for _ in range(2))
    # Slot zero mimics a zero-padded source ID. Slot one has a third-party peer.
    params = dict(
        quotient_peer_features=torch.zeros_like(slate.features[:, :, None]),
        quotient_peer_ids=torch.zeros(1, 2, 1, dtype=torch.long),
        quotient_peer_valid=torch.ones(1, 2, 1, dtype=torch.bool),
        quotient_peer_weight=inner.expand(1, 2, 1),
        glued_slot_valid=torch.tensor([[False, True]]),
        glued_source_id=torch.tensor([[0, 1]]),
        glued_slot_weight=outer.expand(1, 2),
    )
    scores = geo.score(torch.zeros(1, cfg.state_dim), replace(slate, edge_params=params))[0]
    torch.testing.assert_close(scores[0], torch.stack([inner.log(), inner.log() + outer.log()]))
    scores.sum().backward()
    assert inner.grad.item() == pytest.approx(8e6)
    assert outer.grad.item() == pytest.approx(4e6)


def _directions(cfg, device="cpu"):
    basis = torch.eye(cfg.state_dim, device=device)
    a, ortho = basis[0] - basis[1], basis[2] - basis[3]
    b = .8 * a + .6 * ortho
    return torch.stack([a, b, -a, -b])


@pytest.mark.parametrize("mode", ["glued", "portal"])
@pytest.mark.parametrize("count, parent", [(16, 16), (64, 80)])
def test_frontier_dedup_is_query_local(mode, count, parent):
    cfg = _config("r4")
    tree = QuotientDirectory(cfg, mode=mode)
    torch.nn.init.eye_(tree.key.weight)
    pages = _directions(cfg).repeat_interleave(count // 4, 0).expand(2, -1, -1)
    bank, edges, _ = tree.index(pages, torch.ones(2, count, dtype=torch.bool))
    assert bank.peer_ids[0, parent, 0] == parent + 1
    frontier = torch.tensor([[0, parent], [0, parent + 1], [1, parent]])
    slate = tree.propose(bank, edges, frontier, torch.zeros(3, cfg.state_dim))
    slate.check_shapes()
    f = cfg.fanout
    assert not slate.valid[:2, f:].any()
    assert torch.equal(slate.valid[:, f:], slate.edge_params["glued_slot_valid"][:, f:])
    assert (slate.edge_params["glued_source_id"][slate.edge_params["glued_slot_valid"]] == parent).all()
    assert not slate.score_bias.any()
    if mode == "glued":
        assert edges is None
        assert torch.equal(slate.ids[2, f:], bank.children[1, parent + 1])
        assert (slate.kinds[2, f:] == (Kind.LEAF if count == 16 else Kind.CHILD)).all()
    else:
        assert torch.equal(edges.live, bank.peer_valid) and torch.equal(edges.version, edges.live.long())
        assert slate.ids[2, f] == parent + 1 and slate.kinds[2, f] == Kind.EDGE
        assert not slate.edge_params["err_eps"].any() and (slate.edge_params["lip_L"] == 1).all()
    assert slate.edge_params["glued_slot_weight"][2, f] == bank.peer_weight[1, parent, 0]
    pv = slate.edge_params["quotient_peer_valid"]
    assert not pv[~slate.valid].any()
    i, j = slate.valid.nonzero(as_tuple=True)
    assert torch.equal(pv[i, j], bank.peer_valid[frontier[i, 0], slate.ids[i, j]])
    scores, _, _, _ = PoincareQuotientGeometry(cfg).score(torch.zeros(3, cfg.state_dim), slate)
    scores[2, f].backward()
    assert tree.partitioner.raw_tau.grad < 0
    assert tree.partitioner.equiv_proj.weight.grad.norm() > 0
    if edges is not None:
        dropped = replace(edges, live=torch.zeros_like(edges.live))
        after = tree.propose(bank, dropped, frontier, None)
        assert not after.edge_params["is_edge"].any()
        assert torch.equal(after.edge_params["quotient_peer_valid"][:, :f], pv[:, :f])
    tree.set_quotient_off(True)
    off = tree.propose(bank, edges, frontier, None)
    assert (off.ids[:, f:] == -1).all() and (off.kinds[:, f:] == Kind.PAD).all()
    assert not off.edge_params["quotient_peer_valid"].any()
    assert not off.edge_params["glued_slot_valid"].any()


def test_portal_triangle_keeps_best_live_offer_per_query():
    cfg = make_tiny_config()
    tree = QuotientDirectory(cfg, mode="portal")
    torch.nn.init.eye_(tree.key.weight)
    pages = torch.ones(2, 6, cfg.state_dim)
    pages[:, 3:] = -1
    bank, edges, _ = tree.index(pages, torch.ones(2, 6, dtype=torch.bool))
    # Both frontier nodes offer node 2. The later offer wins only in row 0.
    frontier = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
    weights = edges.params["peer_weight"].clone()
    weights[0, 0] = .7
    edges = replace(edges, params=dict(edges.params, peer_weight=weights))
    slate = tree.propose(bank, edges, frontier, None)
    assert slate.ids[:, cfg.fanout:].tolist() == [[-1, -1], [-1, 2], [-1, 2], [-1, -1]]
    live = slate.edge_params["glued_slot_valid"]
    assert slate.edge_params["glued_source_id"][live].tolist() == [1, 0]
    assert not slate.provenance.versions[~live].any()


def test_leaf_fallback_deduplicates_own_and_repeated_targets():
    cfg = _config("r4")
    tree = QuotientDirectory(cfg)
    bank, _, _ = tree.index(torch.zeros(1, 8, cfg.state_dim), torch.ones(1, 8, dtype=torch.bool))
    # A triple points twice to leaf 4. The pair (2, 3) is already visible locally.
    peers = bank.peer_ids.clone()
    peers[0, :5] = torch.tensor([[4, 1], [4, 0], [3, -1], [2, -1], [0, 1]])
    bank = replace(bank, peer_ids=peers, peer_valid=peers >= 0, peer_weight=.9 * (peers >= 0))
    slate = tree.propose(bank, None, torch.tensor([[0, 8]]), torch.zeros(1, cfg.state_dim))
    assert slate.ids[slate.valid].tolist() == [0, 1, 2, 3, 4]
    assert (slate.kinds[slate.valid] == Kind.LEAF).all()
    assert slate.edge_params["glued_slot_valid"].sum() == 1
    assert (slate.kinds[~slate.valid] == Kind.PAD).all()


@torch.no_grad()
def _controlled_inputs(model, regime, device):
    """Make the root's second child borrow the first's score with cosine 0.8."""
    cfg, geo = model.cfg, model.geometry
    public = _public(regime, cfg, device)
    directions = _directions(cfg, device)
    model.topology.stop.weight.zero_()
    model.topology.stop.bias.fill_(-30)
    for head in (geo.query_radius, geo.feature_radius):
        head.weight.zero_()
        head.bias.zero_()
    geo.query_channels.weight.zero_()
    if regime == "r6":
        model.prepare_direct_frozen_space()
        assert model.topology.normalize_interior_keys
        public = replace(public, cut=torch.full_like(public.cut, 16 * cfg.page))
        query = directions[0].expand(*public.cut.shape, -1)
        pages = directions.repeat_interleave(4, 0).expand(len(public.cut), -1, -1)
        return public, query, pages

    # Use real native page pooling. Four adjacent pages share one direction.
    tokens = public.tokens.clone()
    tokens[:, :16 * cfg.page] = torch.arange(35, 39, device=device).repeat_interleave(4 * cfg.page)
    model.embedding.weight[35:39].copy_(directions)
    for block in model.conv[:-1]:
        block.pointwise.weight.zero_()
        block.pointwise.bias.zero_()
    torch.nn.init.eye_(model.address.weight)
    torch.nn.init.eye_(model.topology.key.weight)
    model.views.conditioner.weight.zero_()
    model.views.conditioner.bias.copy_(directions[0])
    model.views.goals.weight.zero_()
    model.memory.mix.weight.zero_()
    return (replace(public, tokens=tokens),)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("regime", LENGTHS)
@pytest.mark.parametrize("arm", ARMS)
def test_route_loss_gradients_and_amp(arm, regime, device):
    if device == "cuda" and regime == "r6" and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unavailable")
    cfg = _config(regime)
    model = train_eval.build_arm(arm, cfg).to(device).train()
    inputs = _controlled_inputs(model, regime, device)
    public = inputs[0]
    dtype = torch.bfloat16 if regime == "r6" else torch.float16
    route = model.forward_preencoded if regime == "r6" else model
    with patch.object(model.geometry, "score", wraps=model.geometry.score) as score:
        with torch.autocast(device, dtype=dtype, enabled=device == "cuda"):
            result = route(*inputs, return_trace=True)
            trace = result.route
            spans = train_eval._candidate_spans(trace, cfg, public, arm)
            target = public.cut.new_tensor([4, 5]).expand(*public.cut.shape, 1, 2) * cfg.page
            loss = train_eval._route_loss(trace, target, cfg.page, spans)
    assert all(torch.isfinite(x).all() for x in (loss, result.logits, result.aux_loss, trace.scores))
    # All four parents reach this frontier together. No reverse hop can be offered.
    assert result.telemetry.extra["trunc_cycle"] == 0 and result.telemetry.totals["hops"] == 0
    assert score.call_count == 2
    if regime == "r3" and model.topology.lateral:
        second = score.call_args_list[1].args[1]
        assert second.kinds[:, 0].eq(Kind.PAD).all()
        for key in ("quotient_peer_valid", "glued_slot_valid",
                    "quotient_peer_weight", "glued_slot_weight"):
            assert not second.edge_params[key][:, 0].any()
    loss.backward()
    for name, param in model.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), name
    part = model.topology.partitioner
    for param in (part.equiv_proj.weight, part.raw_tau, model.topology.key.weight,
                  model.geometry.raw_c, model.geometry.raw_temp, model.geometry.feature_radius.weight):
        assert param.grad is not None and param.grad.abs().sum() > 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("regime", LENGTHS)
@pytest.mark.parametrize("arm", ARMS)
def test_automatic_off_readout_and_restoration(arm, regime, device, monkeypatch):
    if device == "cuda" and regime == "r6" and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unavailable")
    report = {}
    length = str(LENGTHS[regime])
    amp = ("bf16" if regime == "r6" else "fp16") if device == "cuda" else "none"
    args = ["--arm", arm, "--device", device, "--amp", amp, "--steps", "0",
            "--batch-pairs", "1", "--eval-pairs", "1", "--eval-lens", length]
    if regime == "r6":
        models = []
        build = r6._r6_arm

        def capture(*args):
            models.append(build(*args))
            return models[-1]

        monkeypatch.setattr(r6, "_r6_arm", capture)
        monkeypatch.setattr(r6, "_write_json", lambda path, data: report.update(data))
        r6.main([*args, "--synthetic", "--frozen-frontend", "kvbind_hier", "--width", "16",
                 "--state-dim", "16", "--page", "16", "--local-window", "32",
                 "--output-json", "unused.json"])
        model, = models
        metrics = report["eval_results"][length]
        name = "paired_route_acc"
    else:
        cfg = _config(regime)
        model = train_eval.build_arm(arm, cfg).to(device)
        monkeypatch.setattr(train_eval, "_write_json", lambda path, data: report.update(data))
        parsed = train_eval._parse_args([*args, "--regime", regime, "--interchange-pairs", "0",
                                         "--variant", "compact" if regime == "r3" else "native"])
        train_eval._evaluate(model, cfg, parsed, [regime], torch.device(device), amp, {})
        metrics = report["eval_results"][length][regime]
        name = "accuracy"
    assert not model.topology.partitioner.quotient_off
    assert 0 <= metrics["quotient_active_rate"] <= 1
    assert 0 <= metrics["quotient_override_rate"] <= 1
    assert metrics["quotient_drop"] == pytest.approx(metrics[name] - metrics["quotient_off_" + name])


def test_bounded_probe_shapes_and_local_rng():
    cfg = make_tiny_config()
    rng = torch.get_rng_state()
    first, second = EquivalencePartitioner(cfg), EquivalencePartitioner(cfg, init_tau=.7)
    assert torch.equal(torch.get_rng_state(), rng)
    assert second.tau.item() == pytest.approx(.7)
    assert torch.equal(first.planes, second.planes) and first.planes.shape == (cfg.state_dim, 4)
    assert torch.equal(first.rank_weights, second.rank_weights)
    shapes = set()

    class Capture(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            for x in out if isinstance(out, (list, tuple)) else (out,):
                if isinstance(x, torch.Tensor):
                    shapes.add(tuple(x.shape))
            return out

    # 192 + 48 + 12 + 3 + 1 = 256 total nodes. Also guard the leaf level alone.
    tree = QuotientDirectory(cfg)
    tree.partitioner.planes.zero_()  # All signatures collide in one bucket.
    for p in (192, 256):
        pages = torch.randn(2, p, cfg.state_dim)
        with Capture():
            bank, _, _ = tree.index(pages, torch.ones(2, p, dtype=torch.bool))
        assert all(shape.count(bank.ids.size(1)) < 2 and shape.count(p) < 2 for shape in shapes)
    assert (2, 256, 8) in shapes and first.K == 8
