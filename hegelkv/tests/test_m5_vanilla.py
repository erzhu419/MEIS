"""Contract, conditioning and resource accounting for the vanilla M5 router."""
from __future__ import annotations

import pytest
import torch

from hegelkv.interface import Kind, build_plugin
from hegelkv.modules.m5_vanilla import ROLE, build
from hegelkv.testing import assert_plugin_contract, make_dummy_slate, make_tiny_config


@pytest.fixture(autouse=True)
def seeded_rng():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        yield


def test_views_contract() -> None:
    cfg = make_tiny_config()
    assert ROLE == "views"
    assert_plugin_contract(build(cfg), "views", cfg)


def test_preference_and_goal_conditioning() -> None:
    cfg = make_tiny_config(state_dim=24)
    router = build(cfg)
    x = torch.randn(1, cfg.state_dim).expand(3, -1)
    goals = torch.arange(3)
    first = torch.tensor([[1.0, 0.0, 0.0]]).expand(3, -1)
    last = first.flip(-1)
    for hook in (router.condition, router.adapt):
        out = hook(x, goals, first)
        assert (out - hook(x, goals, last)).norm() > 1e-4
        assert (out[0] - out[1]).norm() > 1e-4


def test_preference_changes_kind_ranking() -> None:
    cfg = make_tiny_config(state_dim=1, beam=1)
    router = build(cfg)
    # Give EDGE a bias of tanh(pref[0] - pref[2]) and CHILD a bias of zero.
    with torch.no_grad():
        router.goal.weight.fill_(1)
        router.hypernet[0].weight.copy_(torch.tensor([[0.0, 1.0, 0.0, -1.0]]))
        router.hypernet[0].bias.zero_()
        router.depth.base.weight.zero_()
        router.depth.V.weight.fill_(1)
        router.depth.U.weight.zero_()
        router.depth.U.weight[Kind.EDGE].fill_(1)

    slate = make_dummy_slate(cfg, active_rows=2, cand_cap=2)
    slate.score_bias[:, 0] = 10  # The executor has already included proposer logits.
    idx, mask, _, _ = router.allocate(
        slate, torch.zeros(2, 2), torch.zeros(2, dtype=torch.long),
        torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]), torch.arange(2), torch.ones(2, 2),
    )
    assert mask.all()
    assert idx.tolist() == [[1], [0]]


def test_no_preference_matches_uniform_across_hooks() -> None:
    cfg = make_tiny_config()
    router = build(cfg)
    ablated = build_plugin("m5_vanilla", cfg, no_preference=True)
    ablated.load_state_dict(router.state_dict())
    goals = torch.arange(3)
    prefs = torch.eye(3)
    uniform = torch.full_like(prefs, 1 / 3)
    x = torch.randn(3, cfg.state_dim)
    for name in ("condition", "adapt"):
        expected = getattr(router, name)(x, goals, uniform)
        torch.testing.assert_close(getattr(ablated, name)(x, goals, prefs), expected)

    slate = make_dummy_slate(cfg, active_rows=3)
    scores = torch.randn_like(slate.score_bias)
    remaining = torch.full((3, 2), 2.0)
    idx, mask, _, aux = router.allocate(slate, scores, goals, uniform, goals, remaining)
    result = ablated.allocate(slate, scores, goals, prefs, goals, remaining)
    torch.testing.assert_close((result[0], result[1], result[3]), (idx, mask, aux))


def test_unit_cost_is_charged_per_query_against_shared_group_cap() -> None:
    cfg = make_tiny_config()
    slate = make_dummy_slate(cfg)
    slate.kinds.fill_(Kind.LEAF)
    groups = torch.tensor([11, 42, 11, 42])
    goals = torch.tensor([0, 1, 2, 0])
    remaining = torch.ones(4, 2)
    scores = torch.zeros_like(slate.score_bias)
    scores[:, 0] = 100.0  # All goals prefer the same candidate ID.
    idx, mask, stamps, _ = build(cfg).allocate(
        slate, scores, goals, torch.full((4, 3), 1 / 3), groups, remaining
    )
    assert idx.shape == mask.shape == (4, cfg.beam)
    assert idx.dtype == torch.int64
    rows, slots = mask.nonzero(as_tuple=True)
    assert (idx[rows, slots] == 0).all()
    spent = slate.resource_cost[rows, idx[rows, slots]]
    for group in groups.unique():
        torch.testing.assert_close(spent[groups[rows] == group].sum(0), torch.ones(2))
    assert torch.equal(remaining, torch.ones_like(remaining))
    assert not stamps.overflow.any()
    assert (stamps.valid[rows].sum(-1) == 1).all()
    assert (stamps.versions[stamps.valid] == 1).all()
    assert stamps.ids[stamps.valid].unique().numel() == 1


@pytest.mark.parametrize("tokens", [1, 16])
def test_r5_two_distinct_leaves_fit_exactly(tokens) -> None:
    cfg = make_tiny_config(page=16, top_pages=2)
    router = build(cfg).eval()
    slate = make_dummy_slate(cfg, active_rows=3, cand_cap=1)
    slate.kinds.fill_(Kind.LEAF)
    slate.ids[:, 0] = torch.tensor([10, 20, 30])  # D, B, O
    slate.resource_cost[..., 1] = tokens
    goals = torch.arange(3)
    groups = torch.zeros_like(goals)
    prefs = torch.tensor([1., 0., 0.]).expand(3, 3)
    scores = torch.tensor([[100.], [50.], [0.]])
    budget = torch.tensor([2., 32.]).expand(3, 2)

    idx, mask, _, _ = router.allocate(slate, scores, goals, prefs, groups, budget)
    chosen = slate.ids.gather(1, idx)[mask]
    assert chosen.tolist() == [10, 20]
    assert [chosen.numel(), cfg.page * chosen.numel()] == budget[0].tolist()

    # One fewer token rules out the pair, even with both purchase slots.
    _, mask, _, _ = router.allocate(slate, scores, goals, prefs, groups, budget - torch.tensor([0., 1.]))
    assert mask[:, 0].tolist() == [True, False, False]
    assert (slate.resource_cost[..., 1] == tokens).all()


@pytest.mark.parametrize("top_pages, expected", [(1, [10, 30]), (2, [10, 20])])
def test_r5_duplicate_paths_and_view_limits_do_not_waste_the_second_purchase(top_pages, expected):
    cfg = make_tiny_config(beam=3, top_pages=top_pages)
    slate = make_dummy_slate(cfg, active_rows=2, cand_cap=3)
    slate.kinds.fill_(Kind.LEAF)
    slate.ids.copy_(torch.tensor([[10, 10, 20], [30, 40, 50]]))
    slate.resource_cost[..., 1] = cfg.page
    idx, mask, _, _ = build(cfg).allocate(
        slate, torch.tensor([[100., 90., 80.], [60., 50., 40.]]),
        torch.arange(2), torch.full((2, 3), 1 / 3), torch.zeros(2, dtype=torch.long),
        torch.tensor([2., 32.]).expand(2, 2),
    )
    assert slate.ids.gather(1, idx)[mask].tolist() == expected


def test_free_navigation_and_already_paid_page_survive_exhausted_budget() -> None:
    cfg = make_tiny_config(beam=3)
    slate = make_dummy_slate(cfg, active_rows=1, cand_cap=4)
    slate.kinds[0] = torch.tensor([Kind.CHILD, Kind.EDGE, Kind.LEAF, Kind.STOP])
    slate.resource_cost[0, 2].zero_()
    idx, mask, _, _ = build(cfg).allocate(
        slate, slate.score_bias, torch.tensor([0]), torch.full((1, 3), 1 / 3),
        torch.tensor([0]), torch.zeros(1, 2),
    )
    assert idx[mask].sort().values.tolist() == [0, 1, 2]


def test_greedy_skips_invalid_and_unaffordable_candidates() -> None:
    cfg = make_tiny_config(beam=1, top_pages=2, page=1)
    slate = make_dummy_slate(cfg, active_rows=1)
    slate.kinds.fill_(Kind.LEAF)
    slate.valid[0, 0] = False
    slate.resource_cost[0] = torch.tensor([[0, 0], [0, 3], [1, 1], [0, 2], [0, 1], [1, 0]])
    scores = torch.tensor([[6.0, 5.0, 4.0, 3.0, 2.0, 1.0]])
    idx, mask, _, _ = build(cfg).allocate(
        slate, scores, torch.tensor([0]), torch.full((1, 3), 1 / 3),
        torch.tensor([0]), torch.tensor([[1.0, 2.0]]),
    )
    assert mask.all()
    assert idx.tolist() == [[2, 4]]


def test_all_invalid_slate() -> None:
    cfg = make_tiny_config()
    slate = make_dummy_slate(cfg, cand_cap=1)
    slate.valid.zero_()
    scores = torch.full((4, 1), -torch.inf, requires_grad=True)
    idx, mask, _, aux = build(cfg).allocate(
        slate, scores, torch.zeros(4, dtype=torch.long),
        torch.full((4, 3), 1 / 3), torch.arange(4), torch.ones(4, 2),
    )
    assert idx.shape == mask.shape == (4, 1)
    assert not mask.any()
    assert torch.isfinite(aux)
    aux.backward()
    torch.testing.assert_close(scores.grad, torch.zeros_like(scores))


def test_hypernetwork_gradients() -> None:
    cfg = make_tiny_config()
    router = build(cfg)
    x = torch.randn(3, cfg.state_dim)
    goals = torch.arange(3)
    prefs = torch.eye(3, requires_grad=True)
    slate = make_dummy_slate(cfg, active_rows=3)
    scores = torch.randn_like(slate.score_bias, requires_grad=True)
    _, _, _, aux = router.allocate(slate, scores, goals, prefs, goals, torch.ones(3, 2))
    query = router.condition(x, goals, prefs)
    features = router.adapt(x, goals, prefs)
    (query.square().mean() + features.square().mean() + aux).backward()

    params = [prefs, scores, *router.hypernet.parameters()]
    for head in (router.cond, router.depth, router.readout):
        params.extend([head.U.weight, head.V.weight])
    for tensor in params:
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()
        assert tensor.grad.abs().sum() > 0
