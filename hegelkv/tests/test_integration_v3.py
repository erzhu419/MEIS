"""End-to-end integration and redaction parity tests across all 13 MEIS v3 arms."""
from __future__ import annotations

import pytest
import torch

from hegelkv import bench_suite
from hegelkv.executor import _align_interchange
from hegelkv.interface import Config, Kind, SLUGS
from hegelkv.testing import make_tiny_config
from hegelkv.train_eval import _Evaluation, build_arm, compute_total_loss

ALL_ARMS: tuple[str, ...] = ("b0_flat", "b1_symtree", *SLUGS, "m6_unified")


@pytest.mark.parametrize("regime", bench_suite.REGIMES)
def test_interchange_donors_match_public_schedule_in_different_scenes(regime: str) -> None:
    args = dict(batch_pairs=2, seq_len=512, cfg=Config(), split="test")
    host = bench_suite.sample_batch(regime, seed=1, **args).public
    donor = bench_suite.sample_batch(regime, seed=2, align_to=host, **args).public
    assert torch.equal(host.cut, donor.cut)
    assert torch.equal(host.goal_id, donor.goal_id)
    assert torch.equal(host.preference, donor.preference)
    assert torch.equal(host.archive_end, donor.archive_end)
    archive = torch.arange(host.tokens.size(1)) < host.archive_end[:, None]
    assert ((host.tokens != donor.tokens) & archive).any(1).all()
    assert (donor.tokens.gather(1, donor.cut - 1) == bench_suite.QUERY_CLOSE).all()


@pytest.mark.parametrize("arm,reopen", [(arm, False) for arm in ALL_ARMS] + [("m5_hegel", True)])
@torch.no_grad()
def test_r5_joint_budget_charges_only_unique_terminal_purchases(arm: str, reopen: bool) -> None:
    torch.manual_seed(1)
    if reopen:
        # A shared nominee would reopen as three distinct winners.
        cfg = Config(width=16, state_dim=8)
        public = bench_suite.sample_batch("r5", batch_pairs=4, seq_len=512, cfg=cfg, seed=10).public
    else:
        cfg = Config(width=64, state_dim=32)
        public = bench_suite.sample_batch(
            "r5", batch_pairs=1, seq_len=4096, cfg=cfg, seed=30 if arm == "m5_hegel" else 1,
        ).public
    model = build_arm(arm, cfg, use_reopen=reopen).eval()
    projected = []
    model.reader.register_forward_pre_hook(lambda _, inputs: projected.append(inputs[0].numel() // cfg.width))
    result = model(public, return_trace=True)
    route = result.route
    leaves = route.chosen & (route.kind == Kind.LEAF)
    stops = route.chosen & (route.kind == Kind.STOP)
    assert (leaves | stops).any(), "all requests fell back"
    assert not route.cost[(route.kind == Kind.CHILD) | (route.kind == Kind.EDGE)].any()

    remote = 0
    for row, cuts in enumerate(public.cut):
        for cut in cuts.unique():
            group = cuts == cut  # All three R5 goals share group zero at each cut.
            pages = route.ids[row, group][leaves[row, group]].unique()
            tokens = pages.numel() * cfg.page
            assert tokens <= 32
            charges = route.cost[row, group]
            assert charges[leaves[row, group]].sum(0).tolist() == [pages.numel(), tokens]
            assert (charges[route.chosen[row, group]].sum(0) <= public.budget[row, 0]).all()
            remote += tokens
    if arm == "m5_hegel" and not reopen:
        # Audit seed 30 requests one page from multiple goals.
        assert leaves.sum() * cfg.page > remote
    assert sum(projected) == remote
    local = public.cut.clamp_max(cfg.local_window).sum()
    assert result.telemetry.totals["token_reads"] == local + remote


@torch.no_grad()
def test_cross_scene_interchange_reindexes_adaptive_edges() -> None:
    torch.manual_seed(1)
    cfg = Config(width=16, state_dim=8)
    model = build_arm("m2_hegel", cfg).eval()
    args = dict(batch_pairs=2, seq_len=512, cfg=cfg, split="test")
    host = bench_suite.sample_batch("r1", seed=1, **args).public
    donor = bench_suite.sample_batch("r1", seed=71, align_to=host, **args).public
    h, d = (model(batch, return_snapshot=True).state_snapshot for batch in (host, donor))
    assert not torch.equal(h.stable_ids, d.stable_ids)
    aligned = _align_interchange(h, d)
    rows, recipients, slots = aligned.edges.live.nonzero(as_tuple=True)
    assert rows.numel() > 0
    endpoints = aligned.edges.endpoints[rows, recipients, slots]
    assert torch.equal(endpoints[:, 1], recipients)
    source = (d.stable_ids[rows] == h.stable_ids[rows, recipients, None]).long().argmax(1)
    original = d.edges.endpoints[rows, source, slots]
    assert torch.equal(h.stable_ids[rows[:, None], endpoints], d.stable_ids[rows[:, None], original])
    result = model.compute_interchange(host, donor, mode="kv")
    assert not torch.equal(result["kv"], result["identity"])
    assert not torch.equal(result["state+kv"], result["state"])


@pytest.mark.parametrize("arm", ["m2_hegel", "m4_hegel", "m4_vanilla"])
@torch.no_grad()
def test_r3_single_edge_interchange_keeps_historical_donor_metric(arm: str) -> None:
    torch.manual_seed(7)
    cfg = Config(width=16, state_dim=8, top_pages=2)
    host = bench_suite.sample_batch("r3", batch_pairs=1, seq_len=512, cfg=cfg, seed=7, split="test")
    model = build_arm(arm, cfg).eval()
    original = host.public.tokens.clone()
    cell = _Evaluation("r3")
    pred, labels = cell.update(host.public, host.targets, model(host.public))
    cell.interchange(model, host.public, pred, labels, 1, seed=19, cfg=cfg, targets=host.targets)
    metrics = cell.summary()
    assert torch.equal(host.public.tokens, original)
    assert "edge" in metrics["interchange"]
    if arm == "m4_vanilla":
        assert metrics.get("ic_edge_single") is None
        return
    single = metrics["ic_edge_single"]
    # AB changes four B answers and two E answers. BE changes four or five
    # E answers, depending on cancellation of the local and source edits.
    assert single["ab"]["eligible_changed"] == 6
    assert single["be"]["eligible_changed"] in (4, 5)
    assert single["eligible_changed"] == 6 + single["be"]["eligible_changed"]
    for key in ("redirect_rate", "df_collateral_flip_rate"):
        assert 0 <= single[key] <= 1


@pytest.mark.parametrize("arm", ALL_ARMS)
def test_all_13_arms_forward_backward_and_interchange(arm: str) -> None:
    cfg = make_tiny_config(width=32, state_dim=16, page=16, vocab_size=512, n_slots=4, n_classes=256)
    regime = "r3" if arm in ("m2_hegel", "m4_hegel", "m6_unified") else ("r5" if arm.startswith("m5_") else "r2")
    batch = bench_suite.sample_batch(regime, batch_pairs=1, seq_len=256, cfg=cfg, seed=101, split="train")
    batch.public.check_shapes()

    model = build_arm(arm, cfg)
    model.train()
    res = model(batch.public, return_snapshot=True, return_trace=True)
    res.check_shapes(batch.public, cfg)
    loss = compute_total_loss(res, batch.targets, cfg)
    assert torch.isfinite(loss), f"{arm} produced non-finite loss"
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads), f"{arm} has non-finite grads"

    model.eval()
    host = batch.public
    from dataclasses import replace
    donor = replace(
        host,
        tokens=host.tokens.flip(0) if host.tokens is not None else None,
        cut=host.cut.flip(0),
        valid=host.valid.flip(0),
        goal_id=host.goal_id.flip(0),
        preference=host.preference.flip(0),
        group_id=host.group_id.flip(0),
        budget=host.budget.flip(0),
        archive_end=host.archive_end.flip(0),
    )
    with torch.no_grad():
        base_out = model(host).logits
        try:
            id_out = model.compute_interchange(host, donor, mode="identity")
            st_out = model.compute_interchange(host, donor, mode="state")
            zr_out = model.compute_interchange(host, donor, mode="zero")
        except ValueError as exc:
            # Adaptive asymmetric trees (M2/M6) can produce different layouts when
            # paired rows diverge before the cut; verify self-interchange works.
            assert "unalignable" in str(exc)
            id_out = model.compute_interchange(host, host, mode="identity")
            st_out = model.compute_interchange(host, host, mode="state")
            zr_out = model.compute_interchange(host, host, mode="zero")
    assert torch.allclose(id_out["logits"], base_out, atol=1e-4), f"{arm} identity swap mismatch"
    assert torch.isfinite(st_out["logits"]).all()
    assert torch.isfinite(zr_out["logits"]).all()


@pytest.mark.parametrize("regime", bench_suite.REGIMES)
def test_payload_redaction_parity_leaves_upstream_routing_unchanged(regime: str) -> None:
    cfg = make_tiny_config(width=32, state_dim=16, page=16, vocab_size=512, n_slots=4, n_classes=256)
    b1 = bench_suite.sample_batch(regime, batch_pairs=2, seq_len=256, cfg=cfg, seed=77, split="dev")
    pmask = bench_suite.payload_mask(b1.public.tokens)
    if not pmask.any():
        return  # e.g. pure-public R3
    perm_tokens = b1.public.tokens.clone()
    perm_tokens[pmask] = 256 + (255 - (perm_tokens[pmask] - 256))
    # Build executor and check redacted embeddings match identically
    model = build_arm("m2_hegel", cfg)
    model.eval()
    with torch.no_grad():
        r1 = model(b1.public, return_trace=True)
        from dataclasses import replace
        p2 = replace(b1.public, tokens=perm_tokens)
        r2 = model(p2, return_trace=True)
    # Scores inside route trace must be unaffected by private payload byte values!
    if r1.route is not None and r2.route is not None:
        torch.testing.assert_close(r1.route.scores, r2.route.scores, atol=0, rtol=0)
        assert torch.equal(r1.route.ids, r2.route.ids)
        assert torch.equal(r1.route.chosen, r2.route.chosen)
