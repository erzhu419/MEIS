"""Numerical, privacy, allocation and end-to-end checks for MEIS Track 3B."""

from collections.abc import Iterator
from dataclasses import replace
from math import sqrt
from pathlib import Path
import sys

import pytest
import torch
from torch import Tensor

# The standalone pytest entry point only adds the tests directory to sys.path.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hegelkv import bench_suite as syntax
from hegelkv.interface import Config, Kind
from hegelkv.modules.m4_vanilla import expmap0, poincare_distance
from hegelkv.testing import make_dummy_slate
from hegelkv.train_eval import _candidate_spans, build_arm, compute_total_loss
from hegelkv.v4.run_track3b import _moe_metrics, _parse_args, compute_hv2_falsifier
from hegelkv.v4.track3b_moe_curvature import (
    GEOMETRY_ARMS, MOE_ARMS, MultiCenterMoEViewRouter, NeuralBloomSketch,
    build_track3b_arm, expmap0_smooth, poincare_distance_smooth, project_ball_smooth,
)


@pytest.fixture(scope="module", autouse=True)
def _single_thread() -> Iterator[None]:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


@pytest.fixture
def cfg() -> Iterator[Config]:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        yield Config(width=16, state_dim=8, beam=2, top_pages=2, local_window=32)


def _batch(cfg: Config, regime: str) -> syntax.BenchmarkBatch:
    name, variant = regime.split("_")
    return syntax.sample_batch(name, variant=variant, batch_pairs=1, seq_len=256, cfg=cfg, seed=7)


def test_taylor_smooth_curvature_continuity() -> None:
    x = torch.tensor([[0., 0.], [.2, -.15]], requires_grad=True)
    y = torch.tensor([[0., 0.], [-.1, .17]], requires_grad=True)
    chord = (x - y).norm(dim=-1)
    for curvature in (0., 1e-10, 1e-8, 1e-6, 1e-5, 1e-3, .1, 1., 3.):
        c = torch.tensor(curvature, requires_grad=True)
        mapped = expmap0_smooth(x, c)
        dist = poincare_distance_smooth(x, y, c)
        dv, dc = torch.autograd.grad(mapped.sum(), (x, c))
        dx, dy, dc_dist = torch.autograd.grad(dist.sum(), (x, y, c))
        assert all(t.isfinite().all() for t in (mapped, dist, dv, dc, dx, dy, dc_dist))
        if curvature <= 1e-8:
            # A clamped square root can hide an incorrect zero curvature derivative.
            torch.testing.assert_close(dc, -(x.sum(-1) * x.square().sum(-1)).sum() / 24)
            slope = chord * (x.square().sum(-1) + y.square().sum(-1) - chord.square() / 3)
            torch.testing.assert_close(dc_dist, slope.sum())
        if curvature == 0:
            assert torch.equal(mapped, x / 2)
            assert torch.equal(dist, 2 * chord)
        if curvature == 1:
            torch.testing.assert_close(mapped, expmap0(x, c))
            torch.testing.assert_close(dist, poincare_distance(x, y, c))

    outside = torch.tensor([[3., 4.]])
    for c in (-1., 0.):
        assert torch.equal(project_ball_smooth(outside, c), outside)
    assert project_ball_smooth(outside, 3.).norm() <= (1 - 1e-4) / sqrt(3.)

    # For x = 0 and c = 1, r = u / sqrt(1 + u^2) targets the distance switch.
    sides = []
    for u in (1e-3 - 1e-7, 1e-3 + 1e-7):
        v = torch.tensor([2 * u], requires_grad=True)
        r = torch.tensor([u / sqrt(1 + u * u)], requires_grad=True)
        origin = torch.zeros_like(r, requires_grad=True)
        c = torch.tensor(1., requires_grad=True)
        mapped = expmap0_smooth(v, c).sum()
        dist = poincare_distance_smooth(origin, r, c)
        grads = (*torch.autograd.grad(mapped, (v, c)), *torch.autograd.grad(dist, (origin, r, c)))
        sides.append(torch.cat([t.reshape(1) for t in (mapped, dist, *grads)]))
    torch.testing.assert_close(*sides, atol=1e-5, rtol=0)

    # At fixed unit chord the curvature gradient is large enough to expose
    # cancellation in a naive FP32 derivative of the hyperbolic ratios.
    for value in (0.99999e-6, 1e-6, 1.00001e-6):
        c = torch.tensor(value, requires_grad=True)
        unit = torch.ones(1)
        mapped = expmap0_smooth(2 * unit, c)
        dist = poincare_distance_smooth(unit, torch.zeros_like(unit), c)
        assert torch.autograd.grad(mapped, c)[0].item() == pytest.approx(-1 / 3, abs=1e-5)
        assert torch.autograd.grad(dist, c)[0].item() == pytest.approx(2 / 3, abs=1e-5)


@pytest.mark.parametrize("regime", ["r3_compact", "r4_native"])
def test_mixed_curv_specialization_and_portal_zero_ovr(cfg: Config, regime: str) -> None:
    public = _batch(cfg, regime).public
    model = build_track3b_arm("t3b_mixed_curv_portal", cfg)
    geo = model.geometry
    assert geo.curvatures_list() == pytest.approx([1e-4, .1, 1., 3.])
    trace = model(public, return_trace=True).route
    trace.scores[trace.valid].square().mean().backward()
    for grad in (geo.raw_c.grad, geo.W_chart.weight.grad):
        assert grad.isfinite().all() and (grad.reshape(4, -1).abs().sum(1) > 0).all()
    weights = geo.last_chart_weights
    torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[:, 0]))
    tree = model.topology
    assert tree.quotient_override_stats()["quotient_override_rate"] == 0.
    # Force a mutual peer so an empty edge bank cannot pass this check.
    pages = torch.ones(1, 4, cfg.state_dim)
    pages[:, 2:].neg_()
    bank, edges, _ = tree.index(pages, torch.ones(1, 4, dtype=torch.bool))
    slate = tree.propose(bank, edges, torch.tensor([[0, 0]]), pages[:, 0])
    assert (slate.valid & (slate.kinds == Kind.EDGE)).any()
    assert not slate.edge_params["quotient_peer_valid"].any()


def test_vak_initialization(cfg: Config) -> None:
    initial = torch.get_rng_state()
    vanilla = build_arm("m4_vanilla", cfg)
    expected = torch.get_rng_state()
    for arm in GEOMETRY_ARMS:
        torch.set_rng_state(initial)
        model = build_track3b_arm(arm, cfg)
        assert torch.equal(torch.get_rng_state(), expected)
        assert torch.equal(model.address.weight, model.context.weight)
        assert torch.equal(model.topology.key.weight, torch.eye(cfg.state_dim))
        state = model.state_dict()
        for key, value in vanilla.state_dict().items():
            if not key.startswith("geometry.") and key not in {"address.weight", "topology.key.weight"}:
                assert torch.equal(value, state[key]), key


@pytest.mark.parametrize("vocab", [256, 512])
def test_neural_bloom_strict_redaction(cfg: Config, vocab: int) -> None:
    cfg = replace(cfg, vocab_size=vocab)
    public = _batch(cfg, "r5_packed").public
    tokens = public.tokens
    private = tokens >= syntax.NIBBLE
    assert private.any()
    mutated = tokens.masked_fill(private, syntax.NIBBLE)
    mutated[tokens == syntax.NIBBLE] = cfg.vocab_size - 1
    sketch = NeuralBloomSketch(cfg)
    original = sketch(tokens)
    assert original.shape == (len(tokens), tokens.size(1) // cfg.page, 128)
    assert torch.equal(original, sketch(mutated))
    assert not sketch(torch.full_like(tokens, syntax.NIBBLE)).any()
    assert not torch.equal(original, sketch(torch.full_like(tokens, syntax.ENTITY)))
    model = build_track3b_arm("t3b_moe_learned_bloom", cfg)
    cut = public.cut.clone()
    cut[:, 0] = cfg.page
    public = replace(public, cut=cut)
    before = model._prefill(public).archive
    after = model._prefill(replace(public, tokens=mutated)).archive
    assert before.address_sketch.shape == (*before.visible.shape, 128)
    assert torch.equal(before.address_sketch, after.address_sketch)
    assert (~before.visible).any() and before.address_sketch[before.visible].any()
    assert not before.address_sketch[~before.visible].any()
    # Row zero can see only one physical page. No later sibling enters its root.
    assert torch.equal(before.address_sketch[0, -1], before.address_sketch[0, 0])


def test_moe_diversity_and_budget_decoupling(cfg: Config) -> None:
    router = MultiCenterMoEViewRouter(cfg, decouple_budget=True)
    before = router.pairwise_center_cos()
    optimizer = torch.optim.SGD(router.parameters(), lr=.1)
    for _ in range(12):
        optimizer.zero_grad()
        router.diversity_loss().backward()
        optimizer.step()
    assert router.pairwise_center_cos() < before
    router.eval()
    q = torch.ones(3, cfg.state_dim)
    conditioned = router.condition(q, torch.zeros(3, dtype=torch.long), torch.eye(3))
    assert not torch.equal(conditioned[0], conditioned[1])
    usage = router.center_utilization()
    assert sum(usage["usage"]) == pytest.approx(1.)
    assert usage["effective_centers"] > 1.

    slate = make_dummy_slate(cfg, 3, 2)
    slate.ids[:] = torch.tensor([[10, 11], [20, 21], [30, 31]])
    slate.kinds.fill_(Kind.LEAF)
    slate.provenance.valid.zero_()
    slate.resource_cost[..., 1] = cfg.page
    scores = torch.tensor([[1., 3.], [80., 0.], [90., 0.]])
    goals, groups = torch.arange(3), torch.zeros(3, dtype=torch.long)

    def allocate(decouple: bool, detail: float, slots: int = 2) -> Tensor:
        router.decouple_budget = decouple
        prefs = torch.tensor([detail, .5, .5 - detail]).expand(3, -1)
        remaining = torch.tensor([slots, slots * cfg.page], dtype=torch.float).expand(3, -1)
        idx, mask, stamps, aux = router.allocate(slate, scores, goals, prefs, groups, remaining)
        assert torch.isfinite(aux) and not stamps.overflow.any()
        assert (router.last_unique_phys_cost <= remaining[0]).all()
        return slate.ids.gather(1, idx).masked_fill(~mask, -1)

    assert (allocate(False, .001)[0] == -1).all()
    assert (allocate(True, 0.)[0] == -1).all()
    for slots in (1, 2):
        chosen = allocate(True, .001, slots)
        assert 11 in chosen[0] and chosen[chosen >= 0].unique().numel() == slots
    # A public STOP one level earlier must leave room for the future DETAIL.
    slate.kinds[0] = Kind.CHILD
    slate.resource_cost[0].zero_()
    slate.kinds[1] = Kind.STOP
    chosen = allocate(True, .001, 1)
    assert (chosen[0] >= 0).any() and (chosen[1:] == -1).all()
    caps = torch.tensor([[2., 32.], [1., 16.], [2., 32.]])
    _, mask, _, _ = router.allocate(slate, scores, goals, torch.full((3, 3), 1 / 3), groups, caps)
    assert mask[0].any() and not mask[1:].any()


def test_shared_page_and_versioned_stamps(cfg: Config) -> None:
    router = MultiCenterMoEViewRouter(cfg).eval()
    slate = make_dummy_slate(cfg, 3, 1)
    slate.kinds.fill_(Kind.LEAF)
    slate.provenance.valid.zero_()
    args = (slate, torch.ones(3, 1), torch.arange(3), torch.full((3, 3), 1 / 3), torch.zeros(3, dtype=torch.long))
    budget = torch.tensor([1., cfg.page]).expand(3, -1)
    _, mask, stamps, _ = router.allocate(*args, budget)
    assert mask.sum(1).tolist() == [1, 1, 1]
    assert torch.equal(router.last_unique_phys_cost, budget[:1])
    assert router.last_shared_dedup_count == 2
    router.bump_exception_epoch()
    assert router.compute_invalidated_mask(stamps, torch.empty(0, dtype=torch.long)).tolist() == [False, False, True]
    _, mask, _, _ = router.allocate(*args, budget - torch.tensor([0., 1.]))
    assert not mask.any()


def test_hv2_falsifier_exact() -> None:
    x, y, z = (.75, .5, .5), (.5, 1., .5), (.5, .5, 1.)
    two = compute_hv2_falsifier([y, y, z, z, y, y, z])
    assert two["HV_7"] == two["HV_2"] == .375 and two["delta_H"] == 0.
    three = compute_hv2_falsifier([x, x, x, y, x, x, z])
    assert three["HV_7"] == .4375 and three["HV_2"] == .375
    assert three["delta_H"] == .0625


@torch.inference_mode()
def test_paired_moe_sweep(cfg: Config) -> None:
    initial = torch.get_rng_state()
    coupled = build_track3b_arm("t3b_moe_learned_bloom", cfg)
    torch.set_rng_state(initial)
    model = build_track3b_arm("t3b_moe_decoupled_full", cfg).eval()
    assert model.views.decouple_budget and not coupled.views.decouple_budget
    torch.testing.assert_close(model.state_dict(), coupled.state_dict(), rtol=0, atol=0)
    args = _parse_args(["--regime", "r5_packed", "--arm", "t3b_moe_decoupled_full",
                        "--eval-pairs", "1", "--output-json", "unused.json"])
    results = _moe_metrics(model, args, 256, torch.device("cpu"))
    standard, fine = results["by_preference"], results["by_preference_15"]
    assert len(standard) == 7 and fine[:7] == standard
    assert len({tuple(row["preference"]) for row in fine}) == 15
    assert results["HV_2"] <= results["HV_7"] <= results["HV_15"] + 1e-12
    assert 0 < results["effective_bits"] <= 128


@pytest.mark.parametrize("arm,regime", [
    *((arm, regime) for arm in GEOMETRY_ARMS for regime in ("r3_compact", "r4_native")),
    *((arm, "r5_packed") for arm in MOE_ARMS),
])
def test_all_arms_micro_smoke(cfg: Config, arm: str, regime: str) -> None:
    batch = _batch(cfg, regime)
    model = build_track3b_arm(arm, cfg)
    result = model(batch.public, return_trace=True)
    spans = _candidate_spans(result.route, cfg, batch.public, "balanced")
    loss = compute_total_loss(result, batch.targets, cfg, candidate_spans=spans,
                              public=batch.public, use_r5_goal_loss=regime == "r5_packed")
    assert loss.isfinite() and result.logits.isfinite().all()
    if arm in ("t3b_moe_learned_bloom", "t3b_moe_decoupled_full"):
        # The sketch must influence routing itself, even without auxiliary losses.
        grads = torch.autograd.grad(result.route.scores.square().sum(), tuple(model.bloom.parameters()),
                                    retain_graph=True, allow_unused=True)
        assert any(g is not None and g.abs().sum() > 0 for g in grads)
    loss.backward()
    assert all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None)
    with torch.inference_mode():
        result = model.eval()(batch.public, return_trace=True)
        result.route.check_shapes(*batch.public.cut.shape)
        assert result.logits.isfinite().all() and result.aux_loss.isfinite()
        assert result.route.scores[result.route.valid].isfinite().all()
