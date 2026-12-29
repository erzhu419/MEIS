"""Typed admission, shared resource accounting and versioned reuse for M5."""

import pytest
import torch

from hegelkv.interface import Kind, build_plugin
from hegelkv.modules.m5_hegel import (
    ALLOC_EPOCH,
    BASE_EPOCH,
    CONTRACT_EPOCH,
    EXCEP_EPOCH,
    ROLE,
    TypedViewContractRouter,
    build,
)
from hegelkv.testing import assert_plugin_contract, make_dummy_slate, make_tiny_config


def _slate(cfg, ids, resources=1, dtype=torch.float32):
    slate = make_dummy_slate(cfg, len(ids), len(ids[0]), resources, dtype=dtype)
    slate.ids.copy_(torch.tensor(ids))
    slate.kinds.fill_(Kind.CHILD)
    slate.features.zero_()
    # The factory fills every slot. Reserve room for the contract dependencies.
    slate.provenance.valid.zero_()
    return slate


def _allocate(router, slate, *, scores=None, prefs=(1 / 3,) * 3, groups=None, budget=8.0):
    rows, _, resources = slate.resource_cost.shape
    return router.allocate(
        slate,
        torch.zeros_like(slate.score_bias) if scores is None else scores,
        torch.arange(rows),
        torch.tensor(prefs, dtype=slate.features.dtype).expand(rows, 3),
        torch.zeros(rows, dtype=torch.long) if groups is None else torch.tensor(groups),
        torch.as_tensor(budget, dtype=slate.resource_cost.dtype).expand(rows, resources),
    )


def test_plugin_contract_and_loader():
    cfg = make_tiny_config()
    assert ROLE == "views"
    assert_plugin_contract(build(cfg), "views", cfg)
    assert isinstance(build_plugin("m5_hegel", cfg, share_reads=False), TypedViewContractRouter)


def test_goal_specific_query_and_decoder_are_isolated():
    cfg = make_tiny_config(n_goals=4)
    router = build(cfg)
    goals = torch.tensor([2, 1, 0, 3, 2, 0])
    x = torch.ones(len(goals), cfg.state_dim)
    prefs = torch.full((len(goals), 3), 1 / 3)
    for project, weights in [(router.condition, router.W_cond), (router.adapt, router.W_adapt)]:
        before = project(x, goals, prefs)
        with torch.no_grad():
            weights[2].weight.add_(1.0)
        after = project(x, goals, prefs)
        assert torch.equal(before[goals != 2], after[goals != 2])
        assert not torch.equal(before[goals == 2], after[goals == 2])


@pytest.mark.parametrize("no_typing, expected", [(False, [1, 1, 1]), (True, [0, 1, 0])])
def test_typed_admission_and_ablation(no_typing, expected):
    cfg = make_tiny_config(beam=1)
    slate = _slate(cfg, [[10, 11, 12]] * 3)
    slate.kinds[:] = torch.tensor([Kind.STOP, Kind.EDGE, Kind.LEAF])
    scores = torch.tensor([[20.0, 10.0, 1.0], [10.0, 20.0, 1.0], [20.0, 10.0, 1.0]])
    router = build(cfg, no_typing=no_typing).eval()
    idx, mask, _, _ = _allocate(router, slate, scores=scores, groups=[0, 1, 2])
    assert mask.all()
    assert idx[:, 0].tolist() == expected


def test_kind_priorities_with_equal_scores():
    cfg = make_tiny_config(beam=1)
    slate = _slate(cfg, [[1, 2, 3, 4]] * 3)
    slate.kinds[:] = torch.tensor([Kind.CHILD, Kind.LEAF, Kind.STOP, Kind.EDGE])
    router = build(cfg).eval()
    idx, mask, _, _ = _allocate(router, slate, groups=[0, 1, 2])
    assert mask.all()
    assert idx[:, 0].tolist() == [1, 2, 3]
    assert router.kind_bonus[2, Kind.EDGE] > router.kind_bonus[:2, Kind.EDGE].max()
    assert router.kind_bonus[1, Kind.STOP] > router.kind_bonus[[0, 2], Kind.STOP].max()


@pytest.mark.parametrize("tokens", [1.0, 16.0])
def test_three_goals_share_page_9_under_r5_token_ceiling(tokens):
    cfg = make_tiny_config(beam=1, page=16)
    router = build(cfg).eval()
    slate = _slate(cfg, [[9]] * 3, resources=2)
    slate.kinds.fill_(Kind.LEAF)
    # Cover both a broadcast directory unit price and an explicit page price.
    slate.resource_cost[..., 1] = tokens
    idx, mask, _, _ = _allocate(router, slate, budget=(2.0, 32.0))
    assert mask.all() and slate.ids.gather(1, idx).flatten().tolist() == [9, 9, 9]
    assert router.last_shared_dedup_count == 2
    assert router.last_unique_phys_cost.tolist() == [[1.0, 16.0]]
    assert router.last_unique_phys_cost[0, 1] <= 32

    _, mask, _, _ = _allocate(router, slate, budget=(2.0, 15.0))
    assert not mask.any()
    assert router.last_shared_dedup_count == 0 and not router.last_unique_phys_cost.any()


def test_token_budget_limits_distinct_pages_even_with_spare_purchases():
    cfg = make_tiny_config(beam=3, page=16, top_pages=2)
    router = build(cfg).eval()
    slate = _slate(cfg, [[9, 10, 11]] * 3, resources=2)
    slate.kinds.fill_(Kind.LEAF)
    slate.resource_cost[..., 1] = cfg.page
    idx, mask, _, _ = _allocate(router, slate, budget=(8.0, 40.0))
    selected = slate.ids.gather(1, idx)[mask]
    assert selected.numel() == 6 and selected.unique().numel() == 2
    assert router.last_shared_dedup_count == 4
    assert router.last_unique_phys_cost.tolist() == [[2.0, 32.0]]


def test_r5_complementary_pairs_follow_preference_and_fit_exactly():
    cfg = make_tiny_config(beam=2, page=16, top_pages=2)
    router = build(cfg).eval()
    # D, B and O have public keys (1,0), (1,1), (0,1). Set a known
    # interaction-only head: D*B earns G0, B*O earns G2. No singleton
    # earns either payoff, even though O has the highest individual bid.
    slate = _slate(cfg, [[10], [20], [30]], resources=2)
    slate.kinds.fill_(Kind.LEAF)
    slate.resource_cost[..., 1] = cfg.page
    slate.features[:, 0, :2] = torch.tensor([[1., 0.], [1., 1.], [0., 1.]])
    scores = torch.tensor([[2.], [1.], [10.]])
    with torch.no_grad():
        for layer in [*router.W_cond, *router.W_adapt]:
            layer.weight.zero_()
        router.set_payoff.weight.zero_()
        router.set_payoff.weight[0, cfg.state_dim] = 1
        router.set_payoff.weight[2, cfg.state_dim + 1] = 1

    for pref, expected in [((1, 0, 0), [10, 20]), ((0, 0, 1), [20, 30])]:
        idx, mask, _, _ = _allocate(router, slate, scores=scores, prefs=pref, budget=(2, 32))
        assert slate.ids.gather(1, idx)[mask].tolist() == expected
        assert router.last_unique_phys_cost.tolist() == [[2, 32]]
        # Three singles and three pairs. Abstention and padding are masked.
        assert router.last_feasible_cols == 6


@pytest.mark.parametrize("detail_weight", [0., 0.001, 0.1, 1.])
@pytest.mark.parametrize("remaining", [1, 2])
def test_positive_detail_weight_keeps_top_leaf_in_joint_plan(detail_weight, remaining):
    cfg = make_tiny_config(beam=4, page=16, top_pages=2)
    router = build(cfg).eval()
    slate = _slate(cfg, [[10, 11], [20, 21], [20, 30]], resources=2)
    slate.kinds.fill_(Kind.LEAF)
    scores = torch.tensor([[1., 2.], [10., 3.], [10., 9.]])
    prefs = (detail_weight, 0., 1. - detail_weight)
    budget = [remaining, remaining * cfg.page]
    idx, mask, _, _ = _allocate(router, slate, scores=scores, prefs=prefs, budget=budget)
    pages = slate.ids.gather(1, idx)[mask].unique().tolist()
    expected = [11, 20] if detail_weight else [20, 30]
    assert pages == expected[:remaining]
    assert router.last_unique_phys_cost.tolist() == [budget]


@pytest.mark.parametrize("sharing", [True, False])
def test_r5_set_width_and_feasible_count(sharing):
    cfg = make_tiny_config(beam=4, top_pages=2)
    router = build(cfg, share_reads=sharing).eval()
    slate = _slate(cfg, [list(range(i, i + 20)) for i in (0, 20, 40)], resources=2)
    slate.kinds.fill_(Kind.LEAF)
    slate.valid[:, 0] = False
    slate.ids[:, 2] = slate.ids[:, 1]  # repeated path to the same physical item
    scores = -torch.arange(20.).expand(3, -1)
    shapes = []
    router.set_payoff.register_forward_hook(lambda _, args, out: shapes.append(out.shape))
    idx, mask, _, _ = _allocate(router, slate, scores=scores, budget=(2, 32))
    assert shapes == [(1, 22, 3)]
    assert mask.sum() == 2 and set(idx[mask].tolist()) <= {1, 3}
    assert type(router.last_alloc_cols) is int and router.last_alloc_cols == 22
    assert type(router.last_feasible_cols) is int and router.last_feasible_cols == 21
    # Six affordable singles, or only the empty set after exhaustion.
    for budget, expected in [((2, 31), 6), ((1, 32), 6), ((0, 0), 1)]:
        _allocate(router, slate, scores=scores, budget=budget)
        assert router.last_feasible_cols == expected

    _allocate(router, make_dummy_slate(cfg, active_rows=3, cand_cap=0))
    assert router.last_alloc_cols == router.last_feasible_cols == 0


@pytest.mark.parametrize("variant", ["native", "packed"])
@torch.no_grad()
def test_r5_child_descent_and_joint_route_peak(variant):
    from hegelkv.bench_suite import sample_batch
    from hegelkv.train_eval import build_arm

    cfg = make_tiny_config(beam=4, top_pages=2, vocab_size=512, n_classes=256)
    batch = sample_batch("r5", batch_pairs=1, seq_len=512, cfg=cfg, seed=101, variant=variant).public
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        model = build_arm("m5_hegel", cfg).eval()
    result = model(batch, return_trace=True)
    assert model.views.last_alloc_cols == 22
    assert 22 <= result.telemetry.peaks["joint_route"] <= 28
    # First cold triple, before any incremental reuse. Inspect the executor's
    # actual charges as well as the allocator's width.
    trace = result.route
    picked = trace.chosen[0, :3]
    leaves = picked & (trace.kind[0, :3] == Kind.LEAF)
    detail = trace.kind[0, 0]
    assert (picked[0, :2] & (detail[:2] == Kind.CHILD)).any(-1).all()
    assert leaves[0, 2].any()
    assert trace.ids[0, :3][leaves].unique().numel() == 2
    assert trace.cost[0, :3][picked].sum(0).tolist() == [2, 32]


def test_large_group_is_capped_by_utility_after_deduplication():
    cfg = make_tiny_config(beam=2, top_pages=2)
    router = build(cfg, no_typing=True).eval()
    rows = 32
    slate = _slate(cfg, [[i, 100] for i in range(rows)], resources=2)
    slate.kinds.fill_(Kind.LEAF)
    scores = torch.stack((torch.arange(rows, dtype=torch.float32), torch.full((rows,), 2.)), 1)
    idx, mask, _, _ = router.allocate(
        slate, scores, torch.arange(rows) % 3, torch.full((rows, 3), 1 / 3),
        torch.zeros(rows, dtype=torch.long), torch.tensor([2., 32.]).expand(rows, 2),
    )
    # ID 100 has the best aggregate bid. Keep the last row's high bid too.
    assert slate.ids.gather(1, idx)[mask].unique().tolist() == [31, 100]
    assert router.last_alloc_cols == 22 and router.last_feasible_cols == 21
    assert router.last_shared_dedup_count == rows - 1
    assert router.last_unique_phys_cost.tolist() == [[2, 32]]


def test_navigation_is_local_and_free_even_after_exhaustion():
    cfg = make_tiny_config(beam=2)
    router = build(cfg, no_typing=True).eval()
    slate = _slate(cfg, [[8, 7, 6, 5]] * 3, resources=2)
    slate.kinds[:] = torch.tensor([Kind.LEAF, Kind.CHILD, Kind.EDGE, Kind.CHILD])
    scores = torch.tensor([[10., 2., 3., 1.]]).expand(3, 4)
    idx, mask, _, _ = _allocate(router, slate, scores=scores, budget=(0, 0))
    assert mask.all() and idx.tolist() == [[2, 1]] * 3
    assert not router.last_unique_phys_cost.any() and router.last_shared_dedup_count == 0
    slate.kinds[:, 0] = Kind.CHILD
    _allocate(router, slate, scores=scores, budget=(0, 0))
    assert router.last_alloc_cols == router.last_feasible_cols == 0


def test_unaffordable_terminal_group_can_abstain_without_training_loss():
    cfg = make_tiny_config()
    slate = _slate(cfg, [[5], [6]], resources=2)
    slate.kinds.fill_(Kind.LEAF)
    scores = torch.ones(2, 1, requires_grad=True)
    router = build(cfg).train()
    _, mask, _, aux = _allocate(router, slate, scores=scores, budget=(0, 0))
    assert not mask.any() and router.last_feasible_cols == 1
    assert aux.item() == 0
    aux.backward()
    assert torch.equal(scores.grad, torch.zeros_like(scores))


def test_negative_payoff_cannot_make_a_feasible_group_abstain():
    cfg = make_tiny_config(page=16)
    router = build(cfg).eval()
    slate = _slate(cfg, [[5], [6]], resources=2)
    slate.kinds.fill_(Kind.LEAF)
    with torch.no_grad():
        router.set_payoff.weight.zero_()
        router.set_payoff.weight[:, -cfg.n_goals:] = -2
    _, mask, _, _ = _allocate(router, slate, groups=[0, 1], budget=[[1, 16], [0, 0]])
    assert mask.any(1).tolist() == [True, False]
    assert router.last_unique_phys_cost.tolist() == [[1, 16], [0, 0]]


def test_zero_residual_buys_highest_bids_and_proxy_ignores_price_units():
    cfg = make_tiny_config(beam=4, page=16, top_pages=2)
    router = build(cfg).train()
    with torch.no_grad():
        router.set_payoff.weight.zero_()
    slate = _slate(cfg, [[10, 11, 12]], resources=2)
    slate.kinds.fill_(Kind.LEAF)
    scores = torch.tensor([[1., 3., 2.]], requires_grad=True)
    results = []
    for price in (8, 16):
        slate.resource_cost[..., 1] = price
        idx, mask, _, loss = _allocate(router, slate, scores=scores, budget=(2, 32))
        assert idx[mask].tolist() == [1, 2]
        assert router.last_unique_phys_cost.tolist() == [[2, 2 * price]]
        results.append((loss, *torch.autograd.grad(loss, (scores, router.set_payoff.weight))))
    torch.testing.assert_close(*results, atol=0, rtol=0)


def test_set_proxy_reaches_payoff_preferences_and_both_view_projections():
    cfg = make_tiny_config(beam=2, top_pages=2)
    router = build(cfg).train()
    slate = make_dummy_slate(cfg, 3, 2, 2)
    slate.kinds.fill_(Kind.LEAF)
    slate.ids.copy_(torch.tensor([[10, 20], [20, 10], [20, 30]]))
    prefs = torch.tensor([[0.2, 0.3, 0.5]], requires_grad=True)
    scores = torch.zeros(3, 2, requires_grad=True)
    _, _, _, aux = router.allocate(
        slate, scores, torch.arange(3), prefs.expand(3, 3), torch.zeros(3, dtype=torch.long),
        torch.tensor([2., 32.]).expand(3, 2),
    )
    aux.backward()
    for param in (prefs, scores, router.benefit_weight, *router.set_payoff.parameters(),
                  *router.preference_conditioner.parameters(),
                  *router.W_cond.parameters(), *router.W_adapt.parameters()):
        assert param.grad is not None and torch.isfinite(param.grad).all()
        assert param.grad.abs().sum() > 0
    interaction = router.set_payoff.weight.grad[:, cfg.state_dim:2 * cfg.state_dim]
    assert interaction.abs().sum() > 0


def test_single_view_prices_match_joint_solver_with_inactive_peer():
    cfg = make_tiny_config(beam=3, top_pages=2)
    router = build(cfg).train()
    scores = torch.tensor([[1.5, 2.0, 3.0, 0.5]], requires_grad=True)
    solo = _slate(cfg, [[4, 2, 2, 3]])
    joint = _slate(cfg, [[4, 2, 2, 3]] * 2)
    joint.valid[1] = False
    for slate in (solo, joint):
        slate.kinds.fill_(Kind.LEAF)
        slate.resource_cost[..., 0] = torch.tensor([0.5, 0.3, 0.3, 0.9])
    idx, mask, _, loss = _allocate(router, solo, scores=scores, budget=1.5)
    ref_idx, ref_mask, _, ref_loss = _allocate(
        router, joint, scores=scores.expand(2, -1), budget=1.5
    )
    assert torch.equal(idx, ref_idx[:1]) and torch.equal(mask, ref_mask[:1])
    # The joint solver averages the same active view over two input rows.
    torch.testing.assert_close(loss, 2 * ref_loss)
    torch.testing.assert_close(torch.autograd.grad(loss, scores), torch.autograd.grad(2 * ref_loss, scores))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA for plan and gradient parity")
def test_cpu_cuda_parity_for_two_purchases_before_backward():
    cfg = make_tiny_config(beam=2)

    def run(device):
        torch.manual_seed(11)
        router = build(cfg, no_typing=True).to(device).train()
        slate = make_dummy_slate(cfg, 3, 4, 1, device=device)
        slate.kinds.fill_(Kind.LEAF)
        slate.features.zero_()
        slate.provenance.valid.zero_()
        scores = torch.tensor([[3., 1., 4., 2.], [4., 3., 1., 2.], [2., 3., 4., 1.]],
                              device=device, requires_grad=True)
        losses, choices = [], []
        for bids in (scores, scores.flip((0, 1))):
            idx, mask, _, loss = router.allocate(
                slate, bids, torch.arange(3, device=device), scores.new_full((3, 3), 1 / 3),
                torch.zeros(3, dtype=torch.long, device=device), scores.new_full((3, 1), 2.6),
            )
            losses.append(loss)
            choices.append(idx.masked_fill(~mask, -1))
        grad, = torch.autograd.grad(losses[0] + 2 * losses[1], scores)
        return torch.stack(choices).cpu(), torch.stack(losses).cpu(), grad.cpu()

    reference = run("cpu")
    assert not torch.equal(*reference[0].unbind())
    torch.testing.assert_close(run("cuda"), reference, atol=1e-5, rtol=0)


@pytest.mark.parametrize("sharing, cap, served, cost", [
    (True, (1, 16), 2, [1, 16]),
    (False, (1, 16), 1, [1, 16]),
    (False, (2, 32), 2, [2, 32]),
])
def test_duplicate_physical_read_is_charged_per_attachment_only_in_noshare(sharing, cap, served, cost):
    cfg = make_tiny_config(beam=1)
    router = build(cfg, share_reads=sharing).eval()
    slate = _slate(cfg, [[0], [0]], resources=2)
    slate.kinds.fill_(Kind.LEAF)
    idx, mask, _, _ = _allocate(router, slate, budget=cap)
    assert idx[mask].tolist() == [0] * served
    assert router.last_unique_phys_cost.tolist() == [cost]
    assert router.last_shared_dedup_count == served - cost[0]


@pytest.mark.parametrize("sharing", [True, False])
def test_paid_page_does_not_regain_a_token_charge_in_shared_mode(sharing):
    cfg = make_tiny_config(beam=1, top_pages=2)
    slate = _slate(cfg, [[4, 5]], resources=2)
    slate.kinds.fill_(Kind.LEAF)
    slate.resource_cost[0, 0].zero_()  # executor has already paid for ID 4
    router = build(cfg, share_reads=sharing).eval()
    idx, mask, _, _ = _allocate(router, slate, budget=(1, 16))
    assert mask.sum() == (2 if sharing else 1)
    assert router.last_unique_phys_cost.tolist() == [[1, 16]]
    idx, mask, _, _ = _allocate(router, slate, budget=(0, 0))
    assert idx[mask].tolist() == ([0] if sharing else [])
    assert not router.last_unique_phys_cost.any()


def test_stop_and_leaf_with_same_id_pay_separately_and_stop_is_exclusive():
    cfg = make_tiny_config(beam=2, top_pages=2)
    slate = _slate(cfg, [[7, 1], [7, 2]], resources=2)
    slate.kinds[:, 0] = torch.tensor([Kind.LEAF, Kind.STOP])
    router = build(cfg).eval()
    idx, mask, _, _ = _allocate(router, slate, budget=(2, 32))
    assert idx[0, mask[0]].tolist() == [0, 1]
    assert idx[1, mask[1]].tolist() == [0]
    assert router.last_unique_phys_cost.tolist() == [[2, 32]]
    assert router.last_shared_dedup_count == 0
    assert router.last_feasible_cols == 3


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_physical_pricing_preserves_budget_precision(dtype):
    cfg = make_tiny_config(beam=1)
    slate = _slate(cfg, [[0], [0]], dtype=dtype)
    slate.kinds.fill_(Kind.LEAF)
    goals = torch.zeros(2, dtype=torch.long)
    cap = torch.tensor([[0.99999], [1.0]], dtype=torch.float32)
    _, mask, _, _ = build(cfg).eval().allocate(
        slate, slate.score_bias, goals, torch.full((2, 3), 1 / 3), torch.arange(2), cap
    )
    assert mask[:, 0].tolist() == [False, True]


def test_union_benefit_and_preference_change_the_winner():
    cfg = make_tiny_config(beam=1)
    router = build(cfg).eval()
    # Neither column alignment nor the best individual score identifies the shared read.
    slate = _slate(cfg, [[11, 12], [13, 11]])
    slate.kinds.fill_(Kind.LEAF)
    scores = torch.tensor([[7.0, 10.0], [2.0, 7.0]])
    idx, mask, _, _ = _allocate(router, slate, scores=scores, prefs=(0.5, 0.5, 0.0), budget=1.5)
    assert mask.all() and idx.tolist() == [[0], [1]]
    idx, mask, _, _ = _allocate(router, slate, scores=scores, prefs=(0.95, 0.05, 0.0), budget=1.5)
    assert mask.tolist() == [[True], [False]]
    assert idx[0, 0].item() == 1


def test_budget_is_componentwise_and_reads_do_not_cross_groups():
    cfg = make_tiny_config(beam=2, top_pages=2)
    router = build(cfg).eval()
    slate = _slate(cfg, [[5, 6, 7], [5, 6, 7]], resources=2)
    slate.kinds.fill_(Kind.LEAF)
    slate.resource_cost[:] = torch.tensor([[0.5, 1.1], [0.8, 0.4], [0.4, 0.3]])
    scores = torch.tensor([[100.0, 9.0, 1.0], [100.0, 9.0, 1.0]])
    # The first item exceeds the token limit. Identical IDs in the second
    # group do not get access to the first group's purchases.
    budget = torch.tensor([[1.5, 1.0], [0.3, 0.3]])
    idx, mask, _, _ = _allocate(router, slate, scores=scores, groups=[0, 1], budget=budget)
    assert idx[0, mask[0]].tolist() == [1, 2]
    assert not mask[1].any()
    for row in range(2):
        used = slate.resource_cost[row, idx[row, mask[row]]].sum(0)
        assert (used <= budget[row]).all()
        torch.testing.assert_close(used, router.last_unique_phys_cost[row])


def test_interleaved_groups_keep_their_budgets_and_epochs():
    cfg = make_tiny_config(beam=1)
    router = build(cfg).eval()
    slate = _slate(cfg, [[0]] * 6)
    slate.kinds.fill_(Kind.LEAF)
    groups = torch.tensor([4, 2, 1, 4, 2, 4])
    goals = torch.tensor([2, 1, 0, 1, 0, 0])
    prefs = torch.tensor([0.1, 0.8, 0.1]).expand(6, 3)
    cap = torch.tensor([1.3, 1.15, 0.99, 1.3, 1.15, 1.3])
    _, mask, stamps, _ = router.allocate(slate, slate.score_bias, goals, prefs, groups, cap[:, None])
    assert mask[:, 0].tolist() == [True, True, False, True, True, True]
    assert router.last_unique_phys_cost.tolist() == [[0.0], [1.0], [1.0]]
    assert router.last_shared_dedup_count == 3
    changed = torch.tensor([ALLOC_EPOCH + 4])
    assert torch.equal(router.compute_invalidated_mask(stamps, changed), groups == 4)
    router.bump_alloc_epoch()
    assert router.compute_invalidated_mask(stamps, torch.empty(0, dtype=torch.long)).all()


def test_duplicate_ids_consume_one_slot_and_only_chosen_support_is_stamped():
    cfg = make_tiny_config(beam=2)
    slate = _slate(cfg, [[5, 5, 7, 8]])
    dep = slate.provenance
    dep.ids[0, :, 0] = torch.tensor([80, 81, 82, 83])
    dep.versions[0, :, 0] = torch.tensor([4, 5, 6, 7])
    dep.valid[:, :, 0] = True
    scores = torch.tensor([[9.0, 10.0, 4.0, 1.0]])
    idx, mask, stamp, _ = _allocate(build(cfg).eval(), slate, scores=scores)
    assert idx[mask].tolist() == [1, 2]
    support = dict(zip(stamp.ids[stamp.valid].tolist(), stamp.versions[stamp.valid].tolist()))
    assert support[81] == 5 and support[82] == 6
    assert 80 not in support and 83 not in support


def test_shared_premise_uses_one_dependency_slot():
    cfg = make_tiny_config(beam=2, max_deps=3)
    slate = _slate(cfg, [[5, 7]])
    slate.provenance.ids[0, :, 0] = 17
    slate.provenance.valid[0, :, 0] = True
    _, mask, stamp, _ = _allocate(build(cfg).eval(), slate)
    assert mask.all() and not stamp.overflow.any()
    assert set(stamp.ids[stamp.valid].tolist()) == {17, CONTRACT_EPOCH, ALLOC_EPOCH}


def test_selective_invalidation_by_namespace_and_premise():
    cfg = make_tiny_config()
    router = build(cfg).eval()
    slate = _slate(cfg, [[10], [11], [12]])
    dep = slate.provenance
    dep.ids[:, 0, 0] = torch.tensor([101, 102, 103])
    dep.valid[:, 0, 0] = True
    _, mask, stamp, _ = _allocate(router, slate, groups=[7, 7, 7])
    assert mask.any(1).all()
    assert stamp.ids.shape == stamp.versions.shape == stamp.valid.shape == (3, cfg.max_deps)
    assert not stamp.overflow.any()

    def invalid(*ids):
        return router.compute_invalidated_mask(stamp, torch.tensor(ids, dtype=torch.long)).tolist()

    assert invalid(EXCEP_EPOCH) == [False, False, True]
    assert invalid(BASE_EPOCH) == [False, True, True]
    assert invalid(ALLOC_EPOCH + 7) == [True, True, True]
    assert invalid(CONTRACT_EPOCH + 1) == [False, True, False]
    assert invalid(101, 103, -1) == [True, False, True]
    assert invalid(ALLOC_EPOCH + 8, -1) == [False, False, False]
    per_row = torch.tensor([[101, -1], [103, -1], [102, -1]])
    assert router.compute_invalidated_mask(stamp, per_row).tolist() == [True, False, False]


@pytest.mark.parametrize(
    "edit, expected",
    [
        ("exception", [False, False, True]),
        ("base", [False, True, True]),
        ("contract", [True, False, False]),
    ],
)
def test_epoch_bump_invalidates_old_views_and_replay_is_fresh(edit, expected):
    cfg = make_tiny_config()
    router = build(cfg).eval()
    slate = _slate(cfg, [[10], [11], [12]])  # no exception exists yet
    old = _allocate(router, slate)[2]
    if edit == "exception":
        router.bump_exception_epoch()
    elif edit == "base":
        router.bump_base_epoch()
    else:
        router.bump_contract_epoch(0)
    fresh = _allocate(router, slate)[2]
    empty = torch.empty(0, dtype=torch.long)
    assert router.compute_invalidated_mask(old, empty).tolist() == expected
    assert not router.compute_invalidated_mask(fresh, empty).any()
    assert (old.versions != fresh.versions).any(1).tolist() == expected


@pytest.mark.parametrize("mode, expected", [("predicate", [False] * 3), ("full", [True] * 3)])
def test_invalidation_ablations(mode, expected):
    cfg = make_tiny_config()
    router = build(cfg, invalidation_mode=mode).eval()
    stamp = _allocate(router, _slate(cfg, [[10], [11], [12]]))[2]
    router.bump_exception_epoch()
    assert router.compute_invalidated_mask(stamp, torch.tensor([EXCEP_EPOCH])).tolist() == expected


def test_provenance_overflow_and_local_truncation_force_rebuild():
    cfg = make_tiny_config(max_deps=3)
    router = build(cfg).eval()
    slate = _slate(cfg, [[10], [11], [12]])
    slate.provenance.overflow[0, 0] = True
    # G1 has exactly three epochs, G2 also needs the exception collection.
    stamp = _allocate(router, slate)[2]
    assert stamp.overflow.tolist() == [True, False, True]
    assert router.compute_invalidated_mask(stamp, torch.tensor([-1])).tolist() == [True, False, True]


def test_all_invalid_slate_is_finite_and_selects_nothing():
    cfg = make_tiny_config()
    slate = _slate(cfg, [[0, 1], [0, 1]])
    slate.valid.zero_()
    scores = torch.full_like(slate.score_bias, -torch.inf, requires_grad=True)
    _, mask, _, aux = _allocate(build(cfg).train(), slate, scores=scores)
    assert not mask.any()
    assert aux.shape == () and aux.item() == 0.0
    aux.backward()
    assert torch.equal(scores.grad, torch.zeros_like(scores))


def test_empty_collection_is_stamped_even_without_a_purchase():
    cfg = make_tiny_config()
    router = build(cfg).eval()
    slate = make_dummy_slate(cfg, active_rows=3, cand_cap=0)
    _, mask, stamps, aux = _allocate(router, slate)
    assert not mask.any() and aux.item() == 0.0
    assert stamps.valid.sum(1).tolist() == [2, 3, 4]
    router.bump_exception_epoch()
    assert router.compute_invalidated_mask(stamps, torch.tensor([-1])).tolist() == [False, False, True]


@pytest.mark.parametrize("sharing", [True, False])
def test_bad_proposals_are_excluded_before_differentiable_scoring(sharing):
    cfg = make_tiny_config(top_pages=2)
    router = build(cfg, share_reads=sharing).train()
    slate = _slate(cfg, [[0, 1, 2, 3], [0, 1, 2, 3]])
    slate.kinds.fill_(Kind.LEAF)
    slate.features[:, 2] = torch.nan
    slate.resource_cost[:, 3] = torch.nan
    slate.resource_cost.requires_grad_()
    slate.features.requires_grad_()
    scores = torch.tensor([[3.0, 1.0, 9.0, 8.0], [1.0, 3.0, 9.0, 8.0]], requires_grad=True)
    idx, mask, _, aux = _allocate(router, slate, scores=scores)
    assert mask.any(1).all() and (idx[mask] < 2).all() and torch.isfinite(aux)
    aux.backward()
    for t in (slate.features, scores):
        assert torch.isfinite(t.grad).all() and not t.grad[:, 2:].any()
    assert slate.resource_cost.grad is None


def test_training_proxy_backpropagates_through_feasible_bids_only():
    cfg = make_tiny_config(beam=1)
    router = build(cfg).train()
    slate = make_dummy_slate(cfg, active_rows=2, cand_cap=4, resource_dims=1)
    slate.kinds.fill_(Kind.LEAF)
    slate.resource_cost[:, 2] = 10.0
    slate.valid[:, 3] = False
    scores = torch.tensor([[1.0, 2.0, 3.0, 4.0], [2.0, 1.0, 3.0, 4.0]], requires_grad=True)
    idx, mask, _, aux = _allocate(router, slate, scores=scores, budget=1.5)
    assert (idx[mask] < 2).all() and mask.any()
    assert aux.ndim == 0 and torch.isfinite(aux)
    aux.backward()
    assert torch.isfinite(scores.grad).all() and scores.grad[:, :2].abs().sum() > 0
    assert not scores.grad[:, 2:].any()
    grads = [p.grad for p in router.parameters() if p.grad is not None]
    assert all(torch.isfinite(g).all() for g in grads) and any(g.abs().sum() > 0 for g in grads)
