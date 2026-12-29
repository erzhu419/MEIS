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
    cfg = make_tiny_config(beam=3, page=16)
    router = build(cfg).eval()
    slate = _slate(cfg, [[9, 10, 11]] * 3, resources=2)
    slate.kinds.fill_(Kind.LEAF)
    slate.resource_cost[..., 1] = cfg.page
    idx, mask, _, _ = _allocate(router, slate, budget=(8.0, 40.0))
    selected = slate.ids.gather(1, idx)[mask]
    assert selected.numel() == 6 and selected.unique().numel() == 2
    assert router.last_shared_dedup_count == 4
    assert router.last_unique_phys_cost.tolist() == [[2.0, 32.0]]


def test_joint_width_packs_attachment_prefixes_into_one_slot_per_proposal():
    cfg = make_tiny_config(beam=1)
    router = build(cfg).eval()
    slate = _slate(cfg, [list(range(20))] * 3)
    slate.valid[0, :2] = False
    slate.resource_cost[:, 2:4] = 10.0
    _allocate(router, slate, budget=8.0)
    # The old dense reduction had 3 * 60 columns. The packed reduction has
    # 60, of which 16 IDs admit three prefixes, two admit two and two fail.
    assert type(router.last_alloc_cols) is int and router.last_alloc_cols == 60
    assert type(router.last_feasible_cols) is int and router.last_feasible_cols == 52

    _allocate(router, slate, groups=[0, 1, 2], budget=8.0)
    assert router.last_alloc_cols == 20 and router.last_feasible_cols == 18
    _allocate(router, make_dummy_slate(cfg, active_rows=3, cand_cap=0))
    assert router.last_alloc_cols == router.last_feasible_cols == 0


@pytest.mark.parametrize("sharing", [True, False])
def test_disjoint_views_keep_all_columns_with_linear_joint_width(sharing):
    cfg = make_tiny_config(beam=1)
    router = build(cfg, share_reads=sharing, no_typing=True).eval()
    # No overlap, so the full union has 60 IDs and one option per ID.
    slate = _slate(cfg, [list(range(i + 19, i - 1, -1)) for i in (0, 20, 40)])
    idx, mask, _, _ = _allocate(router, slate, budget=8.0)
    assert router.last_alloc_cols == router.last_feasible_cols == 60
    # Equal returns still break ties by increasing ID.
    assert mask.all() and idx[:, 0].tolist() == [19, 19, 19]


def test_compact_shared_prefix_loss_and_gradient_match_all_feasible_options():
    cfg = make_tiny_config(beam=1)
    router = build(cfg, no_typing=True).train()
    slate = _slate(cfg, [[1, 3], [3, 2]])
    scores = torch.tensor([[0.0, 1.0], [1.0, 0.0]], requires_grad=True)
    idx, mask, _, aux = _allocate(router, slate, scores=scores, budget=1.25)
    assert mask.all() and idx.tolist() == [[1], [0]]
    assert router.last_alloc_cols == router.last_feasible_cols == 4
    # Single adapters on IDs 1, 2 and 3, then both adapters on ID 3.
    # Stable sorting gives the first row the single-adapter tie on ID 3.
    b = torch.nn.functional.softplus(scores) / 3
    gain = torch.stack((b[0, 0], b[1, 1], b[0, 1], b[0, 1] + b[1, 0]))
    roi = gain / (scores.new_tensor([1.1, 1.1, 1.1, 1.2]) + 1e-8)
    expected = (roi.softmax(0) * torch.nn.functional.softplus(-gain)).sum() / 2
    torch.testing.assert_close(aux, expected)
    torch.testing.assert_close(torch.autograd.grad(aux, scores), torch.autograd.grad(expected, scores))


def test_single_view_prices_match_joint_solver_with_inactive_peer():
    cfg = make_tiny_config(beam=3)
    router = build(cfg).train()
    scores = torch.tensor([[1.5, 2.0, 3.0, 0.5]], requires_grad=True)
    solo = _slate(cfg, [[4, 2, 2, 3]])
    joint = _slate(cfg, [[4, 2, 2, 3]] * 2)
    joint.valid[1] = False
    for slate in (solo, joint):
        slate.resource_cost[..., 0] = torch.tensor([0.5, 0.3, 0.3, 0.9])
    idx, mask, _, loss = _allocate(router, solo, scores=scores, budget=1.5)
    ref_idx, ref_mask, _, ref_loss = _allocate(
        router, joint, scores=scores.expand(2, -1), budget=1.5
    )
    assert torch.equal(idx, ref_idx[:1]) and torch.equal(mask, ref_mask[:1])
    # The joint solver averages the same active view over two input rows.
    torch.testing.assert_close(loss, 2 * ref_loss)
    torch.testing.assert_close(torch.autograd.grad(loss, scores), torch.autograd.grad(2 * ref_loss, scores))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph replay")
def test_replaying_different_purchases_before_backward_preserves_both_plans():
    cfg = make_tiny_config(beam=2)

    def run(device):
        router = build(cfg, no_typing=True).to(device).train()
        slate = make_dummy_slate(cfg, 3, 4, 1, device=device)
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


@pytest.mark.parametrize("sharing, budget, served", [(True, 1.5, 2), (False, 1.5, 1), (True, 1.15, 1)])
def test_shared_read_charges_each_adapter(sharing, budget, served):
    cfg = make_tiny_config()
    router = build(cfg, share_reads=sharing).eval()
    slate = _slate(cfg, [[0], [0]])
    idx, mask, _, _ = _allocate(router, slate, budget=budget)
    assert mask.any(dim=1).sum().item() == served
    assert idx[mask].tolist() == [0] * served
    selected = slate.ids[mask.nonzero()[:, 0], idx[mask]]
    reads = selected.unique().numel() if sharing else selected.numel()
    assert reads == 1
    assert reads * 1.0 + selected.numel() * 0.1 <= budget
    assert router.last_shared_dedup_count == served - reads
    assert router.last_unique_phys_cost.item() == reads


@pytest.mark.parametrize("budget, served", [(1.1, [False, True]), (1.2, [True, True])])
def test_later_attachment_pays_only_its_adapter_at_exact_budget(budget, served):
    cfg = make_tiny_config(beam=1)
    slate = _slate(cfg, [[0], [0]], dtype=torch.float64)
    # At these preferences G1 alone wins the first round on ROI. At 1.2
    # exactly one adapter is affordable in round two, with no new read.
    router = build(cfg).double().eval()
    _, mask, _, _ = _allocate(router, slate, prefs=(0.01, 0.99, 0.0), budget=budget)
    assert mask[:, 0].tolist() == served
    assert router.last_unique_phys_cost.item() == 1.0
    assert router.last_shared_dedup_count == sum(served) - 1


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_adapter_pricing_preserves_budget_precision(dtype):
    cfg = make_tiny_config(beam=1)
    slate = _slate(cfg, [[0], [0]], dtype=dtype)
    goals = torch.zeros(2, dtype=torch.long)
    cap = torch.tensor([[1.09999], [1.1]], dtype=torch.float32)
    _, mask, _, _ = build(cfg).eval().allocate(
        slate, slate.score_bias, goals, torch.full((2, 3), 1 / 3), torch.arange(2), cap
    )
    assert mask[:, 0].tolist() == [False, True]


def test_union_benefit_and_preference_change_the_winner():
    cfg = make_tiny_config(beam=1)
    router = build(cfg).eval()
    # Neither column alignment nor the best individual score identifies the shared read.
    slate = _slate(cfg, [[11, 12], [13, 11]])
    scores = torch.tensor([[7.0, 10.0], [2.0, 7.0]])
    idx, mask, _, _ = _allocate(router, slate, scores=scores, prefs=(0.5, 0.5, 0.0), budget=1.5)
    assert mask.all() and idx.tolist() == [[0], [1]]
    idx, mask, _, _ = _allocate(router, slate, scores=scores, prefs=(0.95, 0.05, 0.0), budget=1.5)
    assert mask.tolist() == [[True], [False]]
    assert idx[0, 0].item() == 1


def test_greedy_rechecks_budget_after_best_return_per_cost():
    cfg = make_tiny_config(beam=2)
    slate = _slate(cfg, [[4, 5, 6]])
    slate.resource_cost[0, :, 0] = torch.tensor([1.4, 0.5, 0.3])
    scores = torch.tensor([[9.0, 6.0, 3.0]])
    idx, mask, _, _ = _allocate(build(cfg).eval(), slate, scores=scores, budget=1.55)
    # All three initially fit. The highest raw score becomes infeasible after the first buy.
    assert idx[mask].tolist() == [1, 2]


def test_budget_is_componentwise_and_reads_do_not_cross_groups():
    cfg = make_tiny_config(beam=2)
    router = build(cfg).eval()
    slate = _slate(cfg, [[5, 6, 7], [5, 6, 7]], resources=2)
    slate.resource_cost[:] = torch.tensor([[0.5, 1.0], [0.8, 0.4], [0.4, 0.3]])
    scores = torch.tensor([[100.0, 9.0, 1.0], [100.0, 9.0, 1.0]])
    # The first item cannot fit after adaptation. Group 1 cannot afford
    # group 0's purchases even though their IDs are identical.
    budget = torch.tensor([[1.5, 1.0], [0.3, 0.3]])
    idx, mask, _, _ = _allocate(router, slate, scores=scores, groups=[0, 1], budget=budget)
    assert idx[0, mask[0]].tolist() == [1, 2]
    assert not mask[1].any()
    for row in range(2):
        used = (slate.resource_cost[row, idx[row, mask[row]]] + 0.1).sum(0)
        assert (used <= budget[row]).all()


def test_interleaved_groups_keep_their_budgets_and_epochs():
    cfg = make_tiny_config(beam=1)
    router = build(cfg).eval()
    slate = _slate(cfg, [[0]] * 6)
    groups = torch.tensor([4, 2, 1, 4, 2, 4])
    goals = torch.tensor([2, 1, 0, 1, 0, 0])
    prefs = torch.tensor([0.1, 0.8, 0.1]).expand(6, 3)
    cap = torch.tensor([1.3, 1.15, 1.0, 1.3, 1.15, 1.3])
    _, mask, stamps, _ = router.allocate(slate, slate.score_bias, goals, prefs, groups, cap[:, None])
    assert mask[:, 0].tolist() == [True, True, False, True, False, True]
    assert router.last_unique_phys_cost.tolist() == [[0.0], [1.0], [1.0]]
    assert router.last_shared_dedup_count == 2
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
    cfg = make_tiny_config()
    router = build(cfg, share_reads=sharing).train()
    slate = _slate(cfg, [[0, 1, 2, 3], [0, 1, 2, 3]])
    slate.features[:, 2] = torch.nan
    slate.resource_cost[:, 3] = torch.nan
    slate.resource_cost.requires_grad_()
    slate.features.requires_grad_()
    scores = torch.tensor([[3.0, 1.0, 9.0, 8.0], [1.0, 3.0, 9.0, 8.0]], requires_grad=True)
    idx, mask, _, aux = _allocate(router, slate, scores=scores)
    assert mask.all() and (idx < 2).all() and torch.isfinite(aux)
    aux.backward()
    for t in (slate.resource_cost, slate.features, scores):
        assert torch.isfinite(t.grad).all() and not t.grad[:, 2:].any()
    assert slate.resource_cost.grad[:, :2].abs().sum() > 0


def test_training_proxy_backpropagates_through_feasible_bids_only():
    cfg = make_tiny_config(beam=1)
    router = build(cfg).train()
    slate = make_dummy_slate(cfg, active_rows=2, cand_cap=4, resource_dims=1)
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
