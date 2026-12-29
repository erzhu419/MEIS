"""Numerical and V3_ABI checks for the vanilla Poincaré hierarchy."""

import math
from dataclasses import replace

import pytest
import torch

from hegelkv.interface import build_plugin
from hegelkv.modules.m4_vanilla import build, expmap0, poincare_distance, project_ball
from hegelkv.testing import assert_plugin_contract, make_dummy_slate, make_tiny_config


@pytest.fixture
def cfg():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        yield make_tiny_config()


def test_geometry_contract(cfg):
    assert_plugin_contract(build(cfg), "geometry", cfg)


def test_vertical_only_slate_without_edge_bank(cfg):
    tree = build_plugin("m2_vanilla", cfg)
    pages = torch.randn(1, 8, cfg.state_dim)
    bank, edges, _ = tree.index(pages, torch.ones(1, 8, dtype=torch.bool))
    assert edges is None
    q = pages[:, 0]
    slate = tree.propose(bank, edges, torch.tensor([[0, 0]]), q)
    assert slate.valid.any() and not slate.edge_params
    scores, transformed, guard, aux = build(cfg).score(q, slate)
    assert scores.shape == guard.shape == slate.valid.shape
    assert transformed.shape == slate.features.shape
    assert all(t.isfinite().all() for t in (scores, transformed, guard, aux))
    assert not guard.any()


@pytest.mark.parametrize(
    "q_value, feature_value", [(0.0, 0.0), (0.0, 1e3), (1e3, 0.0), (1e3, -1e3)]
)
def test_finite_forward_and_backward(cfg, q_value, feature_value):
    model = build(cfg)
    slate = make_dummy_slate(cfg)
    q = torch.full((4, cfg.state_dim), q_value, requires_grad=True)
    features = torch.full_like(slate.features, feature_value, requires_grad=True)
    scores, tq, guard, aux = model.score(q, replace(slate, features=features))
    for result in (scores, tq, guard, aux):
        assert torch.isfinite(result).all()
    (scores.sum() + tq.square().mean() + aux).backward()
    for tensor in (q, features, *model.parameters()):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all()


def test_fp32_under_autocast(cfg):
    model = build(cfg)
    q = torch.randn(4, cfg.state_dim, dtype=torch.bfloat16)
    slate = make_dummy_slate(cfg, dtype=torch.bfloat16)
    reference = model.score(q.float(), replace(slate, features=slate.features.float()))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = model.score(q, slate)
    assert all(t.dtype == torch.float32 for t in actual)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)


def test_curvature_bounds_and_scale_regularization(cfg):
    model = build(cfg)
    with torch.no_grad():
        for raw, expected in ((-100.0, 1e-3), (100.0, 10.0)):
            model.raw_c.fill_(raw)
            torch.testing.assert_close(model.curvature, torch.tensor(expected))
        model.raw_c.fill_(-1.0)
        model.raw_temp.fill_(-1.0)
    _, _, _, aux = model.score(torch.ones(4, cfg.state_dim), make_dummy_slate(cfg))
    aux.backward()
    # Gradient descent should lift both sub-unit scales.
    assert model.raw_c.grad < 0 and model.raw_temp.grad < 0
    for head in (model.query_radius, model.feature_radius):
        assert head.weight.grad.norm() > 0


def test_origin_map_and_projection():
    c = torch.tensor(0.25)
    v = torch.tensor([[0.0, 0.0], [1e-7, 0.0], [0.0, 2.0]], requires_grad=True)
    x = expmap0(v, c)
    torch.testing.assert_close(x[:2], v[:2] / 2, atol=0, rtol=1e-6)
    torch.testing.assert_close(x[2], torch.tensor([0.0, 2 * math.tanh(0.5)]))
    torch.testing.assert_close(poincare_distance(x[0], x, c), v.norm(dim=-1))
    x.sum().backward()
    torch.testing.assert_close(v.grad[:2], torch.full((2, 2), 0.5))

    large = torch.tensor([[3000.0, 4000.0]])
    expected = (1 - 1e-4) * torch.tensor([[1.2, 1.6]])
    torch.testing.assert_close(project_ball(large, c), expected)
    torch.testing.assert_close(expmap0(large, c), expected)


def test_poincare_metric():
    c = torch.tensor(0.25)
    # Orthogonal unit points have boundary factors 3/4 at this curvature.
    a, b = torch.eye(2)
    expected = 4 * math.asinh(2 * math.sqrt(2) / 3)
    torch.testing.assert_close(poincare_distance(a, b, c), torch.tensor(expected))

    points = torch.randn(3, 64, 8, generator=torch.Generator().manual_seed(11))
    x, y, z = expmap0(points, c)
    xy = poincare_distance(x, y, c)
    assert torch.equal(poincare_distance(x, x, c), torch.zeros_like(xy))
    assert torch.equal(xy, poincare_distance(y, x, c))
    assert (xy > 0).all()
    assert (xy <= poincare_distance(x, z, c) + poincare_distance(z, y, c) + 1e-6).all()


def test_ordered_timescales_drive_transformed_query(cfg):
    model = build(cfg)
    tau = model.log_timescales().exp()
    assert tau.shape == (4,)
    assert (tau[1:] > tau[:-1]).all()
    _, tq, _, _ = model.score(torch.randn(4, cfg.state_dim), make_dummy_slate(cfg))
    tq.square().mean().backward()
    grad = model.raw_steps.grad
    assert grad is not None and torch.isfinite(grad).all() and (grad != 0).all()


def test_depth_controls_distance_and_channel_mixture(cfg):
    model = build(cfg)
    # Zero depth residuals and route each channel into a distinct coordinate.
    with torch.no_grad():
        for head in (model.query_radius, model.feature_radius):
            head.weight.zero_()
            head.bias.zero_()
        channels = model.query_channels.weight.view(4, cfg.state_dim, cfg.state_dim)
        channels.zero_()
        channels[:, :4, 0] = torch.eye(4)
        model.raw_widths.fill_(math.log(math.expm1(1.0)))
    q = torch.eye(1, cfg.state_dim)
    slate = make_dummy_slate(cfg, active_rows=1, cand_cap=3)
    features = q * torch.tensor([0.0, 1.0, 3.0]).view(1, 3, 1)
    scores, tq, _, _ = model.score(q, replace(slate, features=features))

    # Along a single ray, the distance is the difference in geodesic radii.
    radii = torch.tensor([0.0, 1.0, 1.5])
    torch.testing.assert_close(scores[0], -(radii - 1.0).square())
    weights = torch.softmax(-(radii[:, None] - model.centers).square(), dim=1)
    response = 1.0 - torch.exp(-1.0 / torch.tensor([1.0, 2.0, 4.0, 8.0]))
    torch.testing.assert_close((tq[0] - q)[:, :4], weights * response)


def test_no_proposer_bias_or_edge_transport(cfg):
    model = build(cfg)
    q = torch.randn(4, cfg.state_dim)
    slate = make_dummy_slate(cfg, cand_cap=2)
    # Give the child and the edge identical content.
    slate = replace(slate, features=slate.features[:, :1].expand_as(slate.features))
    scores, tq, guard, aux = model.score(q, slate)
    torch.testing.assert_close(scores[:, 0], scores[:, 1])
    torch.testing.assert_close(tq[:, 0], tq[:, 1])
    assert torch.count_nonzero(guard) == 0
    changed = replace(slate, score_bias=torch.randn_like(scores), edge_params={})
    torch.testing.assert_close(model.score(q, changed), (scores, tq, guard, aux))


def test_euclidean_limit_and_fixed_curvature(cfg):
    ball = build_plugin("m4_vanilla", cfg, fixed_curvature=0.25)
    flat = build(cfg, fixed_curvature=0.25, euclidean_limit=True)
    assert ball.curvature == 0.25 and not ball.curvature.requires_grad
    assert sum(p.numel() for p in ball.parameters()) == sum(p.numel() for p in flat.parameters())
    flat.load_state_dict(ball.state_dict())
    q = torch.zeros(4, cfg.state_dim)
    slate = make_dummy_slate(cfg)
    hyper_scores, *rest = ball.score(q, slate)
    flat_scores, *flat_rest = flat.score(q, slate)
    assert torch.isfinite(flat_scores).all() and not torch.allclose(flat_scores, hyper_scores)
    torch.testing.assert_close(flat_rest, rest)
    # At the origin, recover the geodesic radius and check the Euclidean factor of two.
    c, temp = ball.curvature, ball.temperature
    r = (-temp * hyper_scores).sqrt()
    norm = torch.tanh(c.sqrt() * r / 2) / c.sqrt()
    torch.testing.assert_close(flat_scores, -4 * norm.square() / temp)
