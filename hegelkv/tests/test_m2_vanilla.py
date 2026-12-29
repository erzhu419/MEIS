"""Structural, causal, and gradient checks for the vertical M2 topology."""

from time import perf_counter

import pytest
import torch

from hegelkv.interface import Kind, NodeBank, build_plugin
from hegelkv.modules.m2_vanilla import ROLE, build
from hegelkv.testing import assert_plugin_contract, make_tiny_config


def test_plugin_contract() -> None:
    cfg = make_tiny_config()
    assert ROLE == "topology"
    assert_plugin_contract(build(cfg), "topology", cfg)


def _cover(tree, bank: NodeBank, row: int = 0) -> list[tuple[int, int, int]]:
    """Visit the first eligible summary or leaf on each path before query scoring."""
    nodes = torch.arange(bank.ids.size(1))
    frontier = torch.stack((torch.full_like(nodes, row), nodes), dim=1)
    slate = tree.propose(bank, None, frontier, torch.zeros_like(bank.key[row]))
    stop = (slate.valid & (slate.kinds == Kind.STOP)).any(dim=1)
    cover = []

    def visit(node: int, depth: int) -> None:
        children = bank.children[row, node]
        if stop[node] or (children < 0).all():
            cover.append((*bank.span[row, node].tolist(), depth))
        else:
            for child in children[children >= 0].tolist():
                visit(child, depth + 1)

    visit(0, 0)
    return cover


def test_calm_prefix_and_dense_tail_have_different_cover_depths() -> None:
    cfg = make_tiny_config()
    pages = torch.ones(1, 12, cfg.state_dim)
    pages[:, 8::2] = -4
    pages[:, 9::2] = 4
    complete = torch.ones(1, 12, dtype=torch.bool)
    tree = build(cfg)
    bank, _, _ = tree.index(pages, complete)
    cover = _cover(tree, bank)
    assert cover == [(0, 8, 1), (8, 9, 2), (9, 10, 2), (10, 11, 2), (11, 12, 2)]

    uniform = build_plugin("m2_vanilla", cfg, force_uniform=True)
    fixed, _, _ = uniform.index(pages, complete)
    assert _cover(uniform, fixed) == [(0, 4, 1), (4, 8, 1), (8, 12, 1)]

    # Appending completed pages cannot change an existing prefix summary.
    prefix, _, _ = tree.index(pages[:, :8], complete[:, :8])
    match = bank.ids[0] == prefix.ids[0, 0]
    assert match.sum() == 1
    torch.testing.assert_close(bank.summary[0, match], prefix.summary[0, :1])
    torch.testing.assert_close(bank.key[0, match], prefix.key[0, :1])
    q = pages[:, 0]
    full_route = tree.propose(bank, None, (bank.ids == prefix.ids[0, 0]).nonzero(), q)
    replay = tree.propose(prefix, None, torch.tensor([[0, 0]]), q)
    torch.testing.assert_close(full_route.ids, replay.ids)
    torch.testing.assert_close(full_route.score_bias, replay.score_bias)


def test_single_boundary_between_two_calm_spans_blocks_the_larger_merge() -> None:
    cfg = make_tiny_config()
    tree = build(cfg)
    pages = torch.full((1, 32, cfg.state_dim), 0.01)
    pages[:, 16:] *= -1
    complete = torch.ones(1, 32, dtype=torch.bool)
    bank, _, _ = tree.index(pages, complete)
    assert _cover(tree, bank) == [(0, 16, 1), (16, 32, 1)]
    # A learned change to the gate must affect the actual tree.
    with torch.no_grad():
        tree.merge_gate.bias.fill_(-5)
    merged, _, _ = tree.index(pages, complete)
    assert _cover(tree, merged) == [(0, 32, 0)]


def test_semantic_cap_and_all_dense_directory() -> None:
    cfg = make_tiny_config()
    tree = build(cfg)
    pages = torch.ones(2, 64, cfg.state_dim)
    pages[1, ::2] = -1
    bank, _, _ = tree.index(pages, torch.ones(2, 64, dtype=torch.bool))
    assert _cover(tree, bank, 0) == [(0, 32, 1), (32, 64, 1)]
    assert [(a, b) for a, b, _ in _cover(tree, bank, 1)] == [(i, i + 1) for i in range(64)]


def test_long_half_precision_prefix_has_finite_radii() -> None:
    cfg = make_tiny_config(state_dim=64)
    tree = build(cfg).half()
    pages = torch.ones(1, 1024, cfg.state_dim, dtype=torch.float16)
    bank, _, _ = tree.index(pages, torch.ones(1, 1024, dtype=torch.bool))
    assert torch.isfinite(bank.radius).all()
    assert (bank.radius[..., 1] == 0).all()
    torch.testing.assert_close(bank.summary[:, 0], pages[:, 0])


@pytest.mark.parametrize("p,fanout", [(2, 2), (8, 3), (256, 4), (1024, 4)])
def test_bounded_directory_and_scale(p: int, fanout: int) -> None:
    cfg = make_tiny_config(fanout=fanout)
    tree = build(cfg)
    pages = torch.randn(2, p, cfg.state_dim)
    complete = torch.ones(2, p, dtype=torch.bool)
    start = perf_counter()
    bank, edges, aux = tree.index(pages, complete)
    slate = tree.propose(bank, edges, torch.tensor([[0, 0], [1, 0]]), pages[:, 0])
    elapsed = perf_counter() - start
    if p == 256:
        assert elapsed < 1.0
    assert edges is None
    assert aux.ndim == 0
    assert bank.children.shape == (*bank.ids.shape, fanout)
    assert bank.key.shape == bank.summary.shape == (*bank.ids.shape, cfg.state_dim)
    assert bank.roles.shape[:3] == (*bank.ids.shape, cfg.roles)
    assert bank.radius.shape == (*bank.ids.shape, 2)
    assert bank.span[:, 0].tolist() == [[0, p], [0, p]]
    for tensor in (bank.key, bank.summary, bank.roles, bank.radius, aux, slate.score_bias, slate.features):
        assert torch.isfinite(tensor).all()
    for ids, children in zip(bank.ids, bank.children):
        # Every live node except the root has exactly one parent.
        incoming = torch.bincount(children[children >= 0], minlength=ids.numel())
        expected = (ids >= 0).long()
        expected[0] = 0
        assert torch.equal(incoming, expected)
        assert ids[ids >= 0].unique().numel() == (ids >= 0).sum()


@pytest.mark.parametrize("p", [16, 256])
def test_stable_child_ids_resolve_to_exact_spans(p: int) -> None:
    cfg = make_tiny_config()
    tree = build(cfg)
    # Dense pages 4–7 split two calm runs. The 14-page prefix reproduces
    # the R1 sibling collision, while the odd prefix carries a singleton.
    lengths = torch.tensor([p, p - 1, 14])
    pages = torch.ones(len(lengths), p, cfg.state_dim)
    pages[:, 4:8:2] = -1
    bank, _, _ = tree.index(pages, torch.arange(p) < lengths[:, None])
    for row, length in enumerate(lengths.tolist()):
        live = bank.ids[row] >= 0
        ids = bank.ids[row, live]
        assert ids.unique().numel() == live.sum()
        assert bank.span[row, 0].tolist() == [0, length]
        nodes = live.nonzero().flatten()
        frontier = torch.stack((torch.full_like(nodes, row), nodes), 1)
        slate = tree.propose(bank, None, frontier, bank.key[row, nodes])
        for i, node in enumerate(nodes.tolist()):
            start, end = bank.span[row, node].tolist()
            kids = [k for k in bank.children[row, node].tolist() if k >= 0]
            if not kids:
                assert end == start + 1
                continue
            stable = slate.ids[i, slate.kinds[i] == Kind.CHILD].tolist()
            assert stable == bank.ids[row, kids].tolist()
            if length == 14 and (start, end) == (0, 4):
                assert stable == [1, 8]
            # The executor gives direct local pointers priority over stable
            # IDs. A candidate must never alias a different sibling.
            cursor = start
            for candidate, child in zip(stable, kids):
                assert candidate not in kids or candidate == child
                left, right = bank.span[row, child].tolist()
                assert candidate == right * (right - 1) // 2 + left
                assert cursor == left < right
                cursor = right
            assert cursor == end


@pytest.mark.parametrize("p", [1, 5, 7])
def test_partial_and_empty_rows_exclude_incomplete_pages(p: int) -> None:
    cfg = make_tiny_config()
    tree = build(cfg)
    pages = torch.ones(3, p, cfg.state_dim, requires_grad=True)
    complete = torch.ones(3, p, dtype=torch.bool)
    complete[1, p // 2] = False
    complete[1, -1] = False
    complete[2] = False
    bank, _, aux = tree.index(pages, complete)
    masked, _, masked_aux = tree.index(pages.masked_fill(~complete[..., None], float("nan")), complete)
    torch.testing.assert_close(aux, masked_aux)
    for field in ("ids", "span", "children", "key", "summary", "roles", "radius"):
        torch.testing.assert_close(getattr(bank, field), getattr(masked, field))
    leaves = (bank.ids >= 0) & (bank.children < 0).all(dim=-1)
    for row, mask in enumerate(complete):
        starts = mask.nonzero().flatten().tolist()
        assert sorted(bank.span[row, leaves[row]].tolist()) == [[i, i + 1] for i in starts]
        if starts:
            assert [i for a, b, _ in _cover(tree, bank, row) for i in range(a, b)] == starts
    assert (bank.ids[2] == -1).all()
    empty = tree.propose(bank, None, torch.tensor([[2, 0]]), pages[2, :1])
    assert not empty.valid.any()
    assert (empty.kinds == Kind.PAD).all()
    (bank.summary.square().sum() + aux).backward()
    assert (pages.grad[~complete] == 0).all()


@pytest.mark.parametrize("allow_stop", [False, True])
def test_vertical_candidates_stamps_and_no_revision(allow_stop: bool) -> None:
    cfg = make_tiny_config()
    tree = build(cfg, allow_stop=allow_stop)
    pages = torch.ones(2, 8, cfg.state_dim)
    bank, edges, _ = tree.index(pages, torch.ones(2, 8, dtype=torch.bool))
    assert edges is None
    frontier = (bank.ids >= 0).nonzero().flip(0)
    row, node = frontier.unbind(dim=1)
    slate = tree.propose(bank, edges, frontier, torch.randn(len(row), cfg.state_dim))
    slate.check_shapes()
    assert not (slate.kinds == Kind.EDGE).any()
    children = bank.children[row, node]
    child = slate.valid & (slate.kinds == Kind.CHILD)
    stop = slate.valid & (slate.kinds == Kind.STOP)
    assert torch.equal(child | stop, slate.valid)
    assert torch.equal(child.sum(1), (children >= 0).sum(1))
    assert torch.equal(slate.ids[child], bank.ids[row[:, None], children][children >= 0])
    assert torch.equal(stop.sum(1), (child.any(1) & allow_stop).long())
    assert torch.equal(slate.ids[stop], bank.ids[row, node][stop.any(1)])
    leaf = (bank.children[row[:, None], children] < 0).all(-1) & (children >= 0)
    assert leaf.any() and ((children >= 0) & ~leaf).any()
    paid = stop.clone()
    paid[:, :cfg.fanout] |= leaf
    assert (slate.resource_cost[~paid] == 0).all()
    assert (slate.resource_cost[paid] == torch.tensor([1.0, float(cfg.page)])).all()
    dep = slate.provenance
    assert torch.equal(dep.valid.sum(-1), slate.valid.long())
    assert torch.equal(dep.ids[dep.valid], slate.ids[slate.valid])
    assert (dep.versions[dep.valid] == 1).all()
    assert not dep.overflow.any()

    event = pages[:, 0]
    revised, changed, diag = tree.revise(bank, edges, event, event, event, {})
    assert revised is None and diag == {"lateral_edits": 0.0}
    torch.testing.assert_close(changed, torch.full((2, 1), -1, dtype=torch.int64))


@pytest.mark.parametrize("ordinal", [0, 3, 5])
def test_singleton_root_purchases_one_page(ordinal: int) -> None:
    cfg = make_tiny_config(page=32)
    tree = build(cfg)
    pages = torch.ones(1, ordinal + 1, cfg.state_dim)
    bank, edges, _ = tree.index(pages, torch.arange(ordinal + 1)[None] == ordinal)
    slate = tree.propose(bank, edges, torch.tensor([[0, 0]]), pages[:, 0])
    assert bank.span[0, 0].tolist() == [ordinal, ordinal + 1]
    assert slate.kinds[slate.valid].tolist() == [Kind.LEAF]
    assert slate.ids[slate.valid].tolist() == [0]
    assert torch.equal(slate.provenance.ids[slate.provenance.valid], bank.ids[0])
    assert slate.resource_cost[slate.valid].tolist() == [[1.0, float(cfg.page)]]


def test_route_scores_train_both_gates_without_auxiliary_loss() -> None:
    torch.manual_seed(19)
    cfg = make_tiny_config()
    tree = build(cfg)
    pages = torch.randn(2, 8, cfg.state_dim)
    pages[0] = 1 + 0.01 * pages[0]
    pages.requires_grad_()
    bank, edges, aux = tree.index(pages, torch.ones(2, 8, dtype=torch.bool))
    q = torch.randn(2, cfg.state_dim, requires_grad=True)
    slate = tree.propose(bank, edges, torch.tensor([[0, 0], [1, 0]]), q)
    params = [*tree.boundary_net.parameters(), *tree.merge_gate.parameters()]
    direct = torch.autograd.grad(slate.score_bias.sum(), [*params, q], retain_graph=True)
    loss = slate.score_bias.sum() + slate.features.pow(2).sum() + aux
    loss.backward()
    for grad in [*direct, *(param.grad for param in params), pages.grad]:
        assert grad is not None and torch.isfinite(grad).all() and grad.count_nonzero() > 0
