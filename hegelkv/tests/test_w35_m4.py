"""Standalone M4 peers rank donors independently of next-hop transport."""
from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from hegelkv.interface import Kind
from hegelkv.modules.m4_hegel import build, exp_frame, poincare_distance
from hegelkv.testing import make_dummy_slate, make_tiny_config


@pytest.mark.parametrize("euclidean", [False, True])
def test_standalone_peer_ranks_donors_and_preserves_transport(euclidean):
    cfg = make_tiny_config(state_dim=2)
    model = build(cfg, euclidean_bridge=euclidean)
    with torch.no_grad():
        model.U_w.zero_()  # Identity transport with the dummy unit scale and zero shift.
    slate = make_dummy_slate(cfg, active_rows=1, cand_cap=3)
    slate.kinds[:, 1:] = Kind.EDGE
    slate.score_bias.fill_(0.75)  # The executor adds bias and log-sigmoid after geometry.
    q = torch.tensor([[0.5, -0.25]])
    x = torch.tensor([[[0.0, 0.25], [0.5, -0.125], [-1.0, 0.75]]])
    edge = slate.kinds == Kind.EDGE
    params = dict(slate.edge_params, is_edge=edge, anchor_b=x,
                  anchor_a=torch.tensor([0.125, 0.25]).expand_as(x),
                  toll=torch.full_like(slate.score_bias, 0.4))
    slate = replace(slate, features=x, edge_params=params)
    legacy = model.score(q, replace(slate, edge_params=dict(params, standalone_peer=False)))
    direct = model.score(q, replace(slate, edge_params=dict(params, standalone_peer=True)))

    torch.testing.assert_close(legacy[0][0, 1], legacy[0][0, 2])
    scores, tq, guard, aux = direct
    assert scores[0, 1] > scores[0, 2]
    if euclidean:
        distance2 = (q[:, None] - x).square().sum(-1)
    else:
        origin = torch.zeros_like(q)
        query = exp_frame(origin, q[:, None], model.c)
        donors = exp_frame(origin, x, model.c)
        distance2 = poincare_distance(query, donors, model.c).square()
    temp = F.softplus(model.raw_temp) + 1e-4
    torch.testing.assert_close(scores, -distance2 / temp - edge * 0.4)
    assert torch.equal(scores[:, 0], legacy[0][:, 0])
    assert torch.equal(tq, legacy[1]) and not torch.equal(tq[:, 1], q)
    assert torch.equal(guard, legacy[2]) and torch.equal(aux, legacy[3])


@pytest.mark.parametrize("euclidean", [False, True])
def test_unmarked_affine_bridges_keep_legacy_outputs(euclidean):
    cfg = make_tiny_config()
    model = build(cfg, euclidean_bridge=euclidean)
    slate = make_dummy_slate(cfg, active_rows=2, cand_cap=3)
    params = dict(slate.edge_params, scale=slate.features, shift=0.2 * slate.features)
    slate = replace(slate, edge_params=params)
    q = slate.features[:, 0]
    legacy = model.score(q, slate)

    def marked(flag):
        return model.score(q, replace(slate, edge_params=dict(params, standalone_peer=flag)))

    def transport_grads(outputs):
        return torch.autograd.grad(sum(t.sum() for t in outputs), (model.U_w, model.V_w))

    legacy_grads = transport_grads(legacy)
    for flag in (False, torch.tensor(False), torch.zeros_like(slate.valid)):
        outputs = marked(flag)
        assert all(torch.equal(a, b) for a, b in zip(outputs, legacy))
        assert all(torch.equal(a, b) for a, b in zip(transport_grads(outputs), legacy_grads))

    # A marked edge uses the same feature distance as a child, plus the toll.
    mask = torch.tensor([[False, False, True], [False, False, False]])
    mixed = marked(mask)
    children = replace(slate, kinds=torch.full_like(slate.kinds, Kind.CHILD), edge_params={})
    direct = model.score(q, children)[0] - F.softplus(model.raw_toll)
    assert torch.equal(mixed[0], torch.where(mask, direct, legacy[0]))
    assert all(torch.equal(a, b) for a, b in zip(mixed[1:], legacy[1:]))


@pytest.mark.parametrize("euclidean", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_standalone_peer_finite_forward_backward(euclidean, dtype):
    cfg = make_tiny_config()
    model = build(cfg, euclidean_bridge=euclidean)
    slate = make_dummy_slate(cfg, active_rows=3, cand_cap=2, dtype=dtype)
    q = slate.features[:, 0].clone().requires_grad_()
    x = slate.features
    x[0, -1] = q[0].detach()  # Coincident, ordinary and extreme donors.
    x[2, -1] *= 1e25
    x.requires_grad_()
    params = dict(slate.edge_params, anchor_b=x, standalone_peer=slate.kinds == Kind.EDGE)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        outputs = model.score(q, replace(slate, edge_params=params))
    assert all(t.dtype == torch.float32 and t.isfinite().all() for t in outputs)
    sum(t.sum() for t in outputs).backward()
    for t in (q, x, model.U_w, model.V_w, model.raw_temp, model.raw_toll, *model.gate.parameters()):
        assert t.grad is not None and t.grad.isfinite().all()
    if not euclidean:
        assert model.raw_c.grad is not None and model.raw_c.grad.isfinite()
