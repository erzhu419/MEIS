"""Geometry, calibration, and ABI checks for the M4 lateral bridge."""
from dataclasses import replace
import math

import pytest
import torch
from torch.nn import functional as F

from hegelkv.interface import Kind, build_plugin
from hegelkv.modules.m4_hegel import (
    ROLE,
    PoincareWormholeBridge,
    _ridge_leverage,
    build,
    conformal_factor,
    exp_frame,
    log_frame,
    mobius_add,
    poincare_distance,
    project_ball,
)
from hegelkv.testing import assert_plugin_contract, make_dummy_slate, make_tiny_config


@pytest.mark.parametrize("options", [
    {}, {"euclidean_bridge": True}, {"scramble_tangent": True}, {"fixed_curvature": 3.0},
])
def test_plugin_contract(options):
    cfg = make_tiny_config()
    assert ROLE == "geometry"
    assert_plugin_contract(build(cfg, **options), "geometry", cfg)


def test_fixed_curvature():
    cfg = make_tiny_config()
    model = build_plugin("m4_hegel", cfg, fixed_curvature=0.05)
    assert isinstance(model, PoincareWormholeBridge)
    assert model.c.item() == pytest.approx(0.05)
    assert not model.c.requires_grad
    with pytest.raises(ValueError):
        build(cfg, fixed_curvature=0)


@pytest.mark.parametrize("dim", [8, 32, 64])
def test_bridge_controls_start_with_matched_distance_scale(dim):
    cfg = make_tiny_config(state_dim=dim)
    curved = build(cfg)
    flat = build(cfg, euclidean_bridge=True)
    assert 0.9 < curved.c.item() * dim < 1.1
    assert F.softplus(curved.raw_temp).item() == pytest.approx(2 * math.sqrt(dim), rel=1e-3)
    assert torch.equal(curved.raw_temp, flat.raw_temp)


@pytest.mark.parametrize("c", [0.05, 1.0, 3.0])
def test_frame_roundtrip(c):
    rng = torch.Generator().manual_seed(11)
    direction = F.normalize(torch.randn(3, 512, 8, generator=rng), dim=-1)
    radius = torch.rand(3, 512, 1, generator=rng) * (0.7 / math.sqrt(c))
    a, b, x = direction * radius
    z = log_frame(a, x, c)
    y = exp_frame(b, z, c)
    recovered = exp_frame(a, log_frame(b, y, c), c)
    assert y.dtype == recovered.dtype == torch.float32
    assert (math.sqrt(c) * y.norm(dim=-1) < 1).all()
    assert (x - recovered).abs().max() < 1e-5
    assert (x - exp_frame(a, z, c)).abs().max() < 1e-5
    torch.testing.assert_close(z.norm(dim=-1), poincare_distance(a, x, c))


def test_mobius_and_frame_against_direct_formula():
    a = torch.tensor([[0.2, 0.1], [-0.3, 0.1]])
    x = torch.tensor([[-0.1, 0.4], [0.15, 0.2]])
    c = 1.5
    aa = a.square().sum(-1, keepdim=True)
    xx = x.square().sum(-1, keepdim=True)
    ax = (a * x).sum(-1, keepdim=True)
    u = ((1 - c * aa) * x - (1 - 2 * c * ax + c * xx) * a) / (1 - 2 * c * ax + c**2 * aa * xx)
    r = math.sqrt(c) * u.norm(dim=-1, keepdim=True)
    torch.testing.assert_close(mobius_add(-a, x, c), u)
    torch.testing.assert_close(conformal_factor(a, c), 2 / (1 - c * aa))
    torch.testing.assert_close(log_frame(a, x, c), 2 * torch.atanh(r) * u / r)


def test_frame_derivatives_at_zero_displacement():
    a = torch.tensor([[0.25, -0.125]])
    x = a.clone().requires_grad_()
    v = torch.zeros_like(a, requires_grad=True)
    z = log_frame(a, x, 1.0)
    y = exp_frame(a, v, 1.0)
    torch.testing.assert_close(z, torch.zeros_like(z))
    torch.testing.assert_close(y, a)
    (z.sum() + y.sum()).backward()
    factor = conformal_factor(a, 1.0).expand_as(a)
    torch.testing.assert_close(x.grad, factor)
    torch.testing.assert_close(v.grad, 1 / factor)


def test_ball_boundary_and_long_displacements():
    x = torch.tensor([[1.0, 0.0], [0.0, 1e25]], requires_grad=True)
    a = -x.detach()
    z = log_frame(a, x, 1.0)
    d = poincare_distance(a, x, 1.0)
    y = exp_frame(a, z, 1.0)
    assert (y.norm(dim=-1) <= 1 - 1e-4).all()
    assert d.isfinite().all() and (d > 19).all()
    torch.testing.assert_close(z.norm(dim=-1), d)
    (z.sum() + y.sum() + d.sum()).backward()
    assert x.grad.isfinite().all()


def test_hyperbolic_score_transport_toll_and_bias():
    cfg = make_tiny_config(state_dim=5)
    model = build(cfg, fixed_curvature=1.0)
    slate = make_dummy_slate(cfg)
    q = torch.linspace(-0.5, 0.5, 20).reshape(4, 5)
    p = dict(slate.edge_params, scale=slate.features, shift=0.1 * slate.features,
             toll=torch.full_like(slate.score_bias, 0.4))
    slate = replace(slate, edge_params=p)
    scores, transformed, guard, _ = model.score(q, slate)
    edge = slate.kinds == Kind.EDGE
    origin = torch.zeros(5)
    query, features, a, b = [exp_frame(origin, t, 1.0) for t in
                             (q[:, None], slate.features, p["anchor_a"], p["anchor_b"])]
    z = log_frame(a, query, 1.0)
    tangent = z * p["scale"] + z @ (model.U_w @ model.V_w.T).T + p["shift"]
    point = torch.where(edge[..., None], exp_frame(b, tangent, 1.0), query)
    temp = F.softplus(model.raw_temp) + 1e-4
    expected = -poincare_distance(point, features, 1.0).square() / temp - 0.4 * edge
    torch.testing.assert_close(scores, expected)
    torch.testing.assert_close(transformed, log_frame(origin, point, 1.0))
    torch.testing.assert_close(transformed[:, 0], q)
    assert (guard[~edge] >= 0).all()
    biased = replace(slate, score_bias=100 * torch.ones_like(slate.score_bias))
    torch.testing.assert_close(model.score(q, biased)[0], scores, rtol=0, atol=0)


@pytest.mark.parametrize("euclidean", [False, True])
def test_permuted_affine_pullback_and_inverse_in_local_frames(euclidean):
    cfg = make_tiny_config(state_dim=6, roles=3)
    model = build(cfg, euclidean_bridge=euclidean)
    with torch.no_grad():
        model.U_w.zero_()  # Isolate the invertible affine gauge.
    slate = make_dummy_slate(cfg, active_rows=6, cand_cap=2)
    p = slate.edge_params
    a, b = p["anchor_a"], p["anchor_b"]
    # A three-cycle distinguishes left multiplication from the inverse or a double pullback.
    perm = torch.eye(3)[[2, 0, 1]].expand(*slate.ids.shape, 3, 3)
    order = torch.tensor([4, 5, 0, 1, 2, 3])
    scale = torch.tensor([0.5, -1.5, 1.0, 2.0, -1.0, 0.75]).expand_as(a)
    shift = 0.1 * slate.features

    def from_frame(anchor, z):
        if euclidean:
            return anchor + z
        origin = torch.zeros_like(anchor)
        base = exp_frame(origin, anchor, model.c)
        return log_frame(origin, exp_frame(base, z, model.c), model.c)

    z = 0.25 * torch.eye(6)
    q = from_frame(a[:, -1], z)
    forward = dict(p, perm=perm, scale=scale, shift=shift)
    moved = model.score(q, replace(slate, edge_params=forward))[1]
    expected = from_frame(b[:, -1], z[:, order] * scale[:, -1] + shift[:, -1])
    torch.testing.assert_close(moved[:, -1], expected)
    torch.testing.assert_close(moved[:, 0], q)

    undo = order.argsort()
    inverse = dict(p, anchor_a=b, anchor_b=a, perm=perm.mT,
                   scale=scale.reciprocal()[..., undo], shift=(-shift / scale)[..., undo])
    recovered = model.score(moved[:, -1], replace(slate, edge_params=inverse))[1]
    torch.testing.assert_close(recovered[:, -1], q)


def test_padded_role_slots_precede_low_rank_transport():
    cfg = make_tiny_config(state_dim=5, roles=3)
    model = build(cfg, euclidean_bridge=True)
    slate = make_dummy_slate(cfg)
    p = dict(slate.edge_params, perm=torch.eye(3)[[1, 2, 0]].expand(*slate.ids.shape, 3, 3))
    q = slate.features[:, 0]
    z = q[:, None] - p["anchor_a"]
    # [0,1] [2,3] [4,pad] becomes [2,3] [4,pad] [0,1], then crop to five.
    pulled = torch.cat((z[..., 2:], torch.zeros_like(z[..., :1]), z[..., :1]), -1)
    expected = p["anchor_b"] + pulled + (pulled @ model.V_w) @ model.U_w.T
    moved = model.score(q, replace(slate, edge_params=p))[1]
    torch.testing.assert_close(moved[:, -1], expected[:, -1])


def test_euclidean_affine_transport_and_bounded_gain():
    cfg = make_tiny_config(state_dim=3)
    model = build(cfg, euclidean_bridge=True)
    assert model.U_w.shape == model.V_w.shape == (3, 3)
    slate = make_dummy_slate(cfg)
    q = slate.features[:, 0]
    p = dict(slate.edge_params, scale=slate.features, shift=slate.features * 0.2)
    p["is_edge"] = torch.zeros_like(slate.valid)
    p["is_edge"][:, 1] = True  # Also exercise a Kind.EDGE with a false flag.
    moved = model.score(q, replace(slate, edge_params=p))[1]
    z = q[:, None] - p["anchor_a"]
    expected = p["anchor_b"] + p["scale"] * z + (z @ model.V_w) @ model.U_w.T + p["shift"]
    torch.testing.assert_close(moved[:, [1, -1]], expected[:, [1, -1]])
    torch.testing.assert_close(moved[:, 0], q)

    with torch.no_grad():
        model.U_w.mul_(1e5)
        model.V_w.mul_(1e5)
    p = dict(p, scale=p["scale"] * 1e5, shift=torch.zeros_like(p["shift"]))
    moved = model.score(q, replace(slate, edge_params=p))[1]
    gain_output = (moved[:, -1] - p["anchor_b"][:, -1]).norm(dim=-1)
    assert (gain_output <= 3 * z[:, -1].norm(dim=-1) + 1e-6).all()


def test_scramble_changes_directions_and_preserves_endpoints_and_guard():
    cfg = make_tiny_config()
    model, scrambled = build(cfg), build(cfg, scramble_tangent=True)
    scrambled.load_state_dict(model.state_dict())
    slate = make_dummy_slate(cfg)
    q = slate.features[:, 0]
    _, moved, gate, _ = model.score(q, slate)
    _, other, other_gate, _ = scrambled.score(q, slate)
    torch.testing.assert_close(model.c, scrambled.c)
    torch.testing.assert_close(gate, other_gate)
    torch.testing.assert_close(moved[:, :-1], other[:, :-1])
    assert not torch.allclose(moved[:, -1], other[:, -1])
    for plugin in (model, scrambled):
        at_anchor = plugin.score(slate.edge_params["anchor_a"][:, -1], slate)[1]
        torch.testing.assert_close(at_anchor[:, -1], slate.edge_params["anchor_b"][:, -1])


def test_noisy_edges_strictly_lose_acceptability():
    cfg = make_tiny_config()
    model, slate = build(cfg), make_dummy_slate(cfg)
    q = slate.features[:, 0]
    guards = []
    for err in (0.05, 0.2, 0.5, 1.0, 3.0):
        params = dict(slate.edge_params, err=torch.full_like(slate.score_bias, err))
        guards.append(model.score(q, replace(slate, edge_params=params))[2])
    guards = torch.stack(guards)
    edge = slate.kinds == Kind.EDGE
    assert (guards[1:, edge] < guards[:-1, edge]).all()
    assert (guards[0, edge] > 0).all() and (guards[-1, edge] < 0).all()
    assert (guards[:, ~edge] == 0).all()


def test_calibration_trains_every_gate_parameter_without_routing():
    cfg = make_tiny_config()
    model, slate = build(cfg), make_dummy_slate(cfg)
    # Equal read costs for all candidates. Exercise both sources of edge identity.
    slate.kinds[0, -1] = Kind.CHILD
    slate.edge_params["is_edge"][1, -1] = False
    slate.valid[3, -1] = False
    slate.edge_params["err"][:, -1] = torch.tensor([0.05, model.tau_cal, 0.8, math.nan])
    q = slate.features[:, 0]
    _, _, guard, aux = model.score(q, slate)
    params = tuple(model.gate.parameters())
    direction, *aux_grads = torch.autograd.grad(aux, (guard, *params), retain_graph=True)
    guard_grads = torch.autograd.grad(guard.sum(), params)
    for grad in (*aux_grads, *guard_grads):
        assert grad.isfinite().all() and (grad != 0).all()

    assert (direction[:2, -1] < 0).all() and direction[2, -1] > 0
    assert direction.count_nonzero() == 3
    slate.valid[:, -1] = False
    assert model.score(q, slate)[3] == 0


def test_ridge_leverage_matches_direct_solve():
    q = torch.tensor([[1.0, -0.25], [0.0, 0.0]])
    a = torch.tensor([[0.5, 0.25], [0.0, 0.0]])
    x = F.pad(q, (1, 0), value=1)
    design = F.pad(a, (1, 0), value=1)[:, None]
    gram = design.mT @ design + torch.eye(3)
    expected = (torch.linalg.solve(gram, x[..., None]).squeeze(-1) * x).sum(-1)
    torch.testing.assert_close(_ridge_leverage(q, a), expected)


def test_paired_evidence_uncertainty_and_relative_cost():
    cfg = make_tiny_config()
    model, slate = build(cfg), make_dummy_slate(cfg)

    def logits(deltas, extra_cost=0.0):
        costs = slate.resource_cost.clone()
        costs[:, -1] += extra_cost
        pairs = torch.tensor(deltas).expand(*slate.ids.shape, -1)
        params = dict(slate.edge_params, paired_deltas=pairs)
        revised = replace(slate, edge_params=params, resource_cost=costs)
        return model.score(slate.features[:, 0], revised)[2][:, -1]

    baseline = logits([0.5, 0.5])
    assert (logits([1.0, 1.0]) > baseline).all()
    assert (logits([0.0, 1.0]) < baseline).all()
    assert (logits([0.5, 0.5], extra_cost=1.0) < baseline).all()
    assert logits([0.5]).isfinite().all()


def test_missing_anchors_and_calibration_support():
    cfg = make_tiny_config()
    model = build(cfg)
    slate = replace(make_dummy_slate(cfg), edge_params={})
    q = torch.zeros(4, cfg.state_dim)
    _, moved, gate, aux = model.score(q, slate)
    torch.testing.assert_close(moved[:, -1], slate.features[:, -1])
    assert (gate[:, -1] < 0).all()
    assert aux == 0
    empty = replace(slate, edge_params={"paired_deltas": torch.empty(*slate.ids.shape, 0)})
    torch.testing.assert_close(model.score(q, empty)[2], gate)
    moved[:, -1].sum().backward()
    assert model.origin.grad.abs().sum() > 0


@pytest.mark.parametrize("size", [0.0, 1e-10, 1e25])
@pytest.mark.parametrize("euclidean", [False, True])
def test_norm_extremes_stay_finite(size, euclidean):
    cfg = make_tiny_config()
    model = build(cfg, euclidean_bridge=euclidean)
    slate = make_dummy_slate(cfg)
    q = (size * slate.features[:, 0]).requires_grad_()
    features = (size * slate.features).requires_grad_()
    p = dict(slate.edge_params)
    for key in ("anchor_a", "anchor_b"):
        p[key] = (size * p[key]).requires_grad_()
    outputs = model.score(q, replace(slate, features=features, edge_params=p))
    assert all(t.isfinite().all() for t in outputs)
    assert (model.c.sqrt() * project_ball(q, model.c).norm(dim=-1) <= 1 - 1e-4).all()
    sum(t.sum() for t in outputs).backward()
    for t in (q, features, p["anchor_a"], p["anchor_b"], model.U_w, model.V_w):
        assert t.grad is not None and t.grad.isfinite().all()
    if not euclidean:
        assert model.raw_c.grad is not None and model.raw_c.grad.isfinite()


def test_gradients_and_fp32_under_autocast():
    cfg = make_tiny_config()
    model, slate = build(cfg), make_dummy_slate(cfg, dtype=torch.bfloat16)
    slate.resource_cost[:, -1] += 1
    perm = torch.eye(cfg.roles, dtype=torch.bfloat16).roll(1, 0)
    perm = perm.expand(*slate.ids.shape, -1, -1).clone().requires_grad_()
    scale = slate.edge_params["scale"].requires_grad_()
    shift = slate.edge_params["shift"].requires_grad_()
    slate = replace(slate, edge_params=dict(slate.edge_params, perm=perm))
    q = slate.features[:, 0].clone().requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        outputs = model.score(q, slate)
    assert all(t.dtype == torch.float32 for t in outputs)
    torch.testing.assert_close(outputs, model.score(q, slate), rtol=0, atol=0)
    scores, moved, guard, aux = outputs
    (scores.sum() + moved.square().sum() + guard.sum() + aux).backward()
    for p in (q, perm, scale, shift, model.raw_c, model.U_w, model.V_w, *model.gate.parameters()):
        assert p.grad is not None and p.grad.isfinite().all()
        assert p.grad.abs().sum() > 0
