"""End-to-end integration and redaction parity tests across all 13 MEIS v3 arms."""
from __future__ import annotations

import pytest
import torch

from hegelkv import bench_suite
from hegelkv.executor import HegelKVExecutor
from hegelkv.interface import Config, SLUGS
from hegelkv.testing import make_tiny_config
from hegelkv.train_eval import build_arm, compute_total_loss

ALL_ARMS: tuple[str, ...] = ("b0_flat", "b1_symtree", *SLUGS, "m6_unified")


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
        torch.testing.assert_close(r1.route.scores, r2.route.scores, atol=1e-6, rtol=1e-6)
        assert torch.equal(r1.route.ids, r2.route.ids)
