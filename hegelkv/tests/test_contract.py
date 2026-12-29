"""Contract and mathematical reference tests for MEIS v3 V3_ABI.

Ports the executable checks from Wave-0 MEIS_v3_checks.py into pytest and
verifies hegelkv/interface.py + hegelkv/testing.py invariants.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from hegelkv.interface import Config, DependencyStamp, ForwardResult, PublicBatch, Trace
from hegelkv.testing import (
    make_dummy_bank_and_edges,
    make_dummy_public_batch,
    make_dummy_slate,
    make_tiny_config,
    make_zero_telemetry,
)


def _mobius_add(x: np.ndarray, y: np.ndarray, c: float) -> np.ndarray:
    xy = np.sum(x * y, axis=-1, keepdims=True)
    x2 = np.sum(x * x, axis=-1, keepdims=True)
    y2 = np.sum(y * y, axis=-1, keepdims=True)
    return ((1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y) / (1 + 2 * c * xy + c * c * x2 * y2)


def _log_map(a: np.ndarray, x: np.ndarray, c: float) -> np.ndarray:
    u = _mobius_add(-a, x, c)
    n = np.linalg.norm(u, axis=-1, keepdims=True)
    lam = 2.0 / (1.0 - c * np.sum(a * a, axis=-1, keepdims=True))
    s = np.sqrt(c) * n
    return (2.0 / (np.sqrt(c) * lam)) * np.arctanh(np.clip(s, 0.0, 1.0 - 1e-12)) * u / np.maximum(n, 1e-15)


def _exp_map(a: np.ndarray, v: np.ndarray, c: float) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    lam = 2.0 / (1.0 - c * np.sum(a * a, axis=-1, keepdims=True))
    u = np.tanh(np.sqrt(c) * lam * n / 2.0) * v / np.maximum(np.sqrt(c) * n, 1e-15)
    return _mobius_add(a, u, c)


def _conformal_factor(x: np.ndarray, c: float) -> np.ndarray:
    return 2.0 / (1.0 - c * np.sum(x * x, axis=-1, keepdims=True))


def _support(lo: np.ndarray, hi: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.maximum(lo * x, hi * x).sum(axis=-1)


def _lse_page_score(a: np.ndarray, r: np.ndarray, bias: float, scale: float, tau: float) -> float:
    logits = (a @ r) / tau
    m = float(logits.max())
    return scale * tau * (m + float(np.log(np.exp(logits - m).sum()))) + bias


def _chunk_gate_replay(order: str) -> list[float]:
    x = 1.0
    out = [x]
    for target in (-1.0, 1.0):
        ref = x if order == "ordered" else 1.0
        gate = float(abs(target - ref) > 1.0)
        x += gate * (target - x)
        out.append(x)
    return out


def test_config_and_contract_shapes() -> None:
    cfg = make_tiny_config()
    batch = make_dummy_public_batch(cfg, batch_size=2, seq_len=128, n_queries=4)
    batch.check_shapes()

    bank, edges = make_dummy_bank_and_edges(cfg, batch_size=2, n_pages=8)
    assert bank.key.shape == (2, 8, cfg.state_dim)
    assert edges.endpoints.shape == (2, 8, cfg.degree, 2)

    slate = make_dummy_slate(cfg, active_rows=4, cand_cap=6)
    slate.check_shapes()

    tel = make_zero_telemetry()
    tel.check_keys()
    trace = Trace(
        ids=torch.zeros(2, 4, 2, 6, dtype=torch.int64),
        kind=torch.zeros(2, 4, 2, 6, dtype=torch.int64),
        valid=torch.ones(2, 4, 2, 6, dtype=torch.bool),
        scores=torch.zeros(2, 4, 2, 6),
        chosen=torch.zeros(2, 4, 2, 6, dtype=torch.bool),
        cost=torch.zeros(2, 4, 2, 6, 2),
    )
    res = ForwardResult(
        logits=torch.zeros(2, 4, cfg.n_slots, cfg.n_classes),
        route=trace,
        event_logits=torch.zeros(2, 128),
        event_pos=None,
        aux_loss=torch.zeros(()),
        telemetry=tel,
    )
    res.check_shapes(batch, cfg)
    assert res.route_logits is trace.scores

    with pytest.raises(ValueError):
        Config(fanout=1)
    with pytest.raises(ValueError):
        PublicBatch(
            tokens=None,
            cut=batch.cut,
            valid=batch.valid,
            goal_id=batch.goal_id,
            preference=batch.preference,
            group_id=batch.group_id,
            budget=batch.budget,
            archive_end=batch.archive_end,
            frozen=None,
        ).check_shapes()
    with pytest.raises(ValueError):
        DependencyStamp(
            ids=torch.zeros(2, 3, 4, dtype=torch.int64),
            versions=torch.zeros(2, 3, 4, dtype=torch.int64),
            valid=torch.ones(2, 3, 4, dtype=torch.bool),
            overflow=torch.zeros(2, 3, dtype=torch.bool),
        )
        # Mismatched event_pos without event_logits
        ForwardResult(
            logits=torch.zeros(2, 4, cfg.n_slots, cfg.n_classes),
            route=None,
            event_logits=None,
            event_pos=torch.zeros(2, 2, dtype=torch.int64),
            aux_loss=torch.zeros(()),
            telemetry=tel,
        ).check_shapes(batch, cfg)


def test_two_hop_delta_transport_identity() -> None:
    rng = np.random.default_rng(7)
    max_err = 0.0
    for _ in range(2048):
        ha0 = rng.normal(size=4)
        delta_a = rng.normal(size=4)
        ha1 = ha0 + delta_a
        uba = rng.normal(size=(4, 4))
        ueb = rng.normal(size=(4, 4))
        rb = rng.normal(size=4) * 5.0
        re = rng.normal(size=4) * 5.0
        hb0 = uba @ ha0 + rb
        hb1 = uba @ ha1 + rb
        he0 = ueb @ hb0 + re
        he1 = ueb @ hb1 + re
        pred = he0 + (ueb @ uba) @ (ha1 - ha0)
        max_err = max(max_err, float(np.max(np.abs(pred - he1))))
    assert max_err < 1e-12


def test_hyperbolic_tangent_frame_roundtrips() -> None:
    rng = np.random.default_rng(11)
    max_err = 0.0
    for c in (0.05, 0.25, 1.0):
        for _ in range(256):
            a = rng.normal(size=8)
            a = a * rng.uniform(0.0, 0.7 / np.sqrt(c)) / max(np.linalg.norm(a), 1e-12)
            q = rng.normal(size=8)
            q = q * rng.uniform(0.0, 0.7 / np.sqrt(c)) / max(np.linalg.norm(q), 1e-12)
            z = _conformal_factor(a, c) * _log_map(a, q, c)
            q_rec = _exp_map(a, z / _conformal_factor(a, c), c)
            max_err = max(max_err, float(np.max(np.abs(q_rec - q))))
    assert max_err < 1e-10


@pytest.mark.parametrize("block", [1, 64])
def test_support_function_rival_bounds(block: int) -> None:
    rng = np.random.default_rng(13 + block)
    scale, tau = 6.0, 0.15
    violations = 0
    for _ in range(1024):
        d = 12
        pages = [rng.normal(size=(block, d)) * 0.4 for _ in range(4)]
        priors = rng.normal(size=4) * 0.2
        r0 = rng.normal(size=d) * 0.3
        dr = rng.normal(size=d) * 0.2
        r1 = r0 + dr
        all_a = np.concatenate(pages, axis=0)
        lo, hi = all_a.min(axis=0), all_a.max(axis=0)
        old_max = max(_lse_page_score(a, r0, b, scale, tau) for a, b in zip(pages, priors))
        new_max = max(_lse_page_score(a, r1, b, scale, tau) for a, b in zip(pages, priors))
        bound_inc = old_max + scale * float(_support(lo, hi, dr))
        bound_cold = scale * (float(_support(lo, hi, r1)) + tau * np.log(block)) + max(priors)
        upper = min(bound_inc, bound_cold)
        if new_max > upper + 1e-10:
            violations += 1
    assert violations == 0


def test_ordered_vs_stale_chunk_gate_counterexample() -> None:
    assert _chunk_gate_replay("ordered") == [1.0, -1.0, 1.0]
    assert _chunk_gate_replay("stale") == [1.0, -1.0, -1.0]
