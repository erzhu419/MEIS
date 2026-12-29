"""Deterministic mock factories and ABI contract validator for MEIS v3 plugins.

Allows all 10 parallel module workers to test their plugin standalone against
V3_ABI without importing executor.py or bench_suite.py.
"""
from __future__ import annotations

import torch
from torch import Tensor

from .interface import (
    Config,
    DependencyStamp,
    EdgeBank,
    Kind,
    NodeBank,
    PublicBatch,
    Slate,
    REQUIRED_PEAK_KEYS,
    REQUIRED_TOTAL_KEYS,
    Telemetry,
)


def make_tiny_config(**overrides) -> Config:
    defaults = dict(
        width=32,
        state_dim=16,
        roles=4,
        fanout=4,
        beam=2,
        degree=2,
        edge_proposals=4,
        max_hops=2,
        page=16,
        top_pages=1,
        max_deps=8,
        n_slots=4,
        n_classes=64,
        local_window=32,
        shells=2,
        n_goals=3,
        vocab_size=256,
    )
    defaults.update(overrides)
    return Config(**defaults)


def make_dummy_public_batch(
    cfg: Config,
    batch_size: int = 2,
    seq_len: int = 128,
    n_queries: int = 4,
    resource_dims: int = 2,
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> PublicBatch:
    g = torch.Generator(device="cpu").manual_seed(seed)
    tokens = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), generator=g).to(device)
    cut = torch.linspace(cfg.page * 2, seq_len, n_queries).long().clamp(1, seq_len)
    cut = cut.unsqueeze(0).expand(batch_size, n_queries).contiguous().to(device)
    valid = torch.ones((batch_size, n_queries), dtype=torch.bool, device=device)
    goal_id = torch.arange(n_queries, device=device).remainder(cfg.n_goals).unsqueeze(0).expand(batch_size, -1).contiguous()
    pref = torch.full((batch_size, n_queries, 3), 1.0 / 3.0, dtype=torch.float32, device=device)
    group_id = torch.zeros((batch_size, n_queries), dtype=torch.int64, device=device)
    budget = torch.full((batch_size, 1, resource_dims), 4.0, dtype=torch.float32, device=device)
    archive_end = torch.full((batch_size,), seq_len // 2, dtype=torch.int64, device=device)
    return PublicBatch(
        tokens=tokens,
        cut=cut,
        valid=valid,
        goal_id=goal_id,
        preference=pref,
        group_id=group_id,
        budget=budget,
        archive_end=archive_end,
    )


def make_dummy_bank_and_edges(
    cfg: Config,
    batch_size: int = 2,
    n_pages: int = 8,
    seed: int = 1,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[NodeBank, EdgeBank]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    d = cfg.state_dim
    h = max(4, d // cfg.roles)
    ids = torch.arange(n_pages, device=device).unsqueeze(0).expand(batch_size, -1).contiguous()
    starts = torch.arange(n_pages, device=device) * cfg.page
    span = torch.stack((starts, starts + cfg.page), dim=-1).unsqueeze(0).expand(batch_size, -1, -1).contiguous()
    children = torch.full((batch_size, n_pages, cfg.fanout), -1, dtype=torch.int64, device=device)
    key = torch.randn((batch_size, n_pages, d), generator=g).to(device=device, dtype=dtype)
    key = key / key.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    summary = torch.randn((batch_size, n_pages, d), generator=g).to(device=device, dtype=dtype)
    roles = torch.randn((batch_size, n_pages, cfg.roles, h), generator=g).to(device=device, dtype=dtype)
    radius = torch.rand((batch_size, n_pages, 2), generator=g).to(device=device, dtype=dtype) * 0.5
    bank = NodeBank(ids=ids, span=span, children=children, key=key, summary=summary, roles=roles, radius=radius)

    u = n_pages
    deg = cfg.degree
    endpoints = torch.zeros((batch_size, u, deg, 2), dtype=torch.int64, device=device)
    for node_i in range(u):
        for edge_j in range(deg):
            donor = (node_i + edge_j + 1) % u
            endpoints[:, node_i, edge_j, 0] = donor
            endpoints[:, node_i, edge_j, 1] = node_i
    live = torch.ones((batch_size, u, deg), dtype=torch.bool, device=device)
    version = torch.ones((batch_size, u, deg), dtype=torch.int64, device=device)
    scale = torch.ones((batch_size, u, deg, d), dtype=dtype, device=device)
    shift = torch.zeros((batch_size, u, deg, d), dtype=dtype, device=device)
    err = torch.full((batch_size, u, deg), 0.1, dtype=dtype, device=device)
    edges = EdgeBank(endpoints=endpoints, live=live, version=version, params={"scale": scale, "shift": shift, "err": err})
    return bank, edges


def make_dummy_slate(
    cfg: Config,
    active_rows: int = 4,
    cand_cap: int = 6,
    resource_dims: int = 2,
    seed: int = 2,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Slate:
    g = torch.Generator(device="cpu").manual_seed(seed)
    d = cfg.state_dim
    ids = torch.arange(cand_cap, device=device).unsqueeze(0).expand(active_rows, -1).contiguous()
    kinds = torch.full((active_rows, cand_cap), int(Kind.CHILD), dtype=torch.int64, device=device)
    if cand_cap >= 2:
        kinds[:, -1] = int(Kind.EDGE)
    valid = torch.ones((active_rows, cand_cap), dtype=torch.bool, device=device)
    features = torch.randn((active_rows, cand_cap, d), generator=g).to(device=device, dtype=dtype)
    features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    resource_cost = torch.ones((active_rows, cand_cap, resource_dims), dtype=dtype, device=device)
    h = cfg.max_deps
    dep = DependencyStamp(
        ids=torch.arange(h, device=device).view(1, 1, h).expand(active_rows, cand_cap, h).contiguous(),
        versions=torch.ones((active_rows, cand_cap, h), dtype=torch.int64, device=device),
        valid=torch.ones((active_rows, cand_cap, h), dtype=torch.bool, device=device),
        overflow=torch.zeros((active_rows, cand_cap), dtype=torch.bool, device=device),
    )
    score_bias = torch.zeros((active_rows, cand_cap), dtype=dtype, device=device)
    edge_params = {
        "anchor_a": torch.randn((active_rows, cand_cap, d), generator=g).to(device=device, dtype=dtype) * 0.2,
        "anchor_b": torch.randn((active_rows, cand_cap, d), generator=g).to(device=device, dtype=dtype) * 0.2,
        "scale": torch.ones((active_rows, cand_cap, d), dtype=dtype, device=device),
        "shift": torch.zeros((active_rows, cand_cap, d), dtype=dtype, device=device),
        "is_edge": (kinds == int(Kind.EDGE)),
        "err": torch.full((active_rows, cand_cap), 0.1, dtype=dtype, device=device),
    }
    return Slate(
        ids=ids,
        kinds=kinds,
        valid=valid,
        features=features,
        resource_cost=resource_cost,
        edge_params=edge_params,
        provenance=dep,
        score_bias=score_bias,
    )


def make_zero_telemetry(device: torch.device | str = "cpu") -> Telemetry:
    totals = {k: torch.zeros((), dtype=torch.int64, device=device) for k in REQUIRED_TOTAL_KEYS}
    peaks = {k: torch.zeros((), dtype=torch.int64, device=device) for k in REQUIRED_PEAK_KEYS}
    return Telemetry(totals=totals, peaks=peaks, extra={})


def assert_finite(t: Tensor, name: str) -> None:
    if not torch.isfinite(t).all():
        raise AssertionError(f"Non-finite values detected in {name}")


def assert_plugin_contract(plugin, role: str, cfg: Config, *, device: str = "cpu") -> None:
    """Run a fast shape, finiteness, and autograd sanity check for any V3_ABI plugin."""
    a, d = 4, cfg.state_dim
    dtype = torch.float32
    torch.manual_seed(0)

    if role == "memory":
        st = plugin.init_state(a, torch.device(device), dtype)
        assert "memory.fast" in st and "memory.slow" in st
        ek = torch.randn(a, d, device=device, dtype=dtype, requires_grad=True)
        ev = torch.randn(a, d, device=device, dtype=dtype, requires_grad=True)
        ec = torch.randn(a, d, device=device, dtype=dtype, requires_grad=True)
        gate = torch.full((a, cfg.shells), 0.5, device=device, dtype=dtype, requires_grad=True)
        st2, aux, diag = plugin.update(st, ek, ev, ec, gate)
        assert st2["memory.fast"].shape == (a, d, d)
        assert st2["memory.slow"].shape == (a, d, d)
        assert aux.shape == ()
        q = torch.randn(a, d, device=device, dtype=dtype, requires_grad=True)
        qr, rdiag = plugin.remap(st2, q)
        assert qr.shape == (a, d)
        assert_finite(qr, "memory.remap")
        assert_finite(aux, "memory.aux_loss")
        (qr.pow(2).sum() + aux).backward()
        assert ek.grad is not None and torch.isfinite(ek.grad).all()
        assert q.grad is not None and torch.isfinite(q.grad).all()
        assert isinstance(diag, dict) and isinstance(rdiag, dict)

    elif role == "topology":
        n, p = 2, 8
        pages = torch.randn(n, p, d, device=device, dtype=dtype, requires_grad=True)
        complete = torch.ones(n, p, dtype=torch.bool, device=device)
        bank, edges, aux = plugin.index(pages, complete)
        assert bank.ids.shape[0] == n and bank.key.shape[-1] == d
        assert aux.shape == ()
        frontier = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=torch.int64, device=device)
        q = torch.randn(a, d, device=device, dtype=dtype, requires_grad=True)
        slate = plugin.propose(bank, edges, frontier, q)
        slate.check_shapes()
        assert_finite(slate.features, "topology.slate.features")
        assert_finite(slate.score_bias, "topology.slate.score_bias")
        ek = torch.randn(n, d, device=device, dtype=dtype)
        ev = torch.randn(n, d, device=device, dtype=dtype)
        ec = torch.randn(n, d, device=device, dtype=dtype)
        st = {
            "memory.fast": torch.zeros(n, d, d, device=device, dtype=dtype),
            "memory.slow": torch.zeros(n, d, d, device=device, dtype=dtype),
        }
        new_edges, changed_ids, rdiag = plugin.revise(bank, edges, ek, ev, ec, st)
        assert changed_ids.ndim == 2 and changed_ids.shape[0] == n
        assert isinstance(rdiag, dict)
        loss = slate.score_bias.sum() + slate.features.pow(2).sum() + aux
        loss.backward()
        assert pages.grad is not None and torch.isfinite(pages.grad).all()

    elif role == "trigger":
        st = plugin.init_state(a, torch.device(device), dtype)
        ek = torch.randn(a, d, device=device, dtype=dtype, requires_grad=True)
        ev = torch.randn(a, d, device=device, dtype=dtype, requires_grad=True)
        ec = torch.randn(a, d, device=device, dtype=dtype, requires_grad=True)
        probes = torch.randn(a, 4, d, device=device, dtype=dtype)
        gate, elig, st2, aux = plugin.trigger(ek, ev, ec, st, probes)
        assert gate.shape == (a, cfg.shells)
        assert elig.shape == (a,)
        assert aux.shape == ()
        assert (gate >= -1e-6).all() and (gate <= 1.0 + 1e-6).all()
        assert_finite(gate, "trigger.gate")
        assert_finite(elig, "trigger.elig")
        (gate.sum() + elig.sum() + aux).backward()
        assert ek.grad is not None and torch.isfinite(ek.grad).all()
        assert isinstance(st2, dict)

    elif role == "geometry":
        slate = make_dummy_slate(cfg, active_rows=a, cand_cap=6, device=device, dtype=dtype)
        q = torch.randn(a, d, device=device, dtype=dtype, requires_grad=True)
        geo, tq, guard, aux = plugin.score(q, slate)
        assert geo.shape == (a, 6)
        assert tq.shape == (a, 6, d)
        assert guard.shape == (a, 6)
        assert aux.shape == ()
        assert_finite(geo, "geometry.geo_scores")
        assert_finite(tq, "geometry.transformed_q")
        assert_finite(guard, "geometry.guard_logits")
        (geo.sum() + tq.pow(2).sum() + guard.sum() + aux).backward()
        assert q.grad is not None and torch.isfinite(q.grad).all()

    elif role == "views":
        slate = make_dummy_slate(cfg, active_rows=a, cand_cap=6, resource_dims=2, device=device, dtype=dtype)
        q = torch.randn(a, d, device=device, dtype=dtype, requires_grad=True)
        goals = torch.tensor([0, 1, 2, 0], dtype=torch.int64, device=device)
        prefs = torch.full((a, 3), 1.0 / 3.0, dtype=dtype, device=device)
        groups = torch.tensor([0, 0, 1, 1], dtype=torch.int64, device=device)
        rem = torch.full((a, 2), 4.0, dtype=dtype, device=device)
        scores = torch.randn(a, 6, device=device, dtype=dtype, requires_grad=True)
        qc = plugin.condition(q, goals, prefs)
        assert qc.shape == (a, d)
        idx, mask, stamps, aux = plugin.allocate(slate, scores, goals, prefs, groups, rem)
        assert idx.ndim == 2 and idx.shape[0] == a and mask.shape == idx.shape
        assert mask.dtype == torch.bool
        assert stamps.ids.ndim == 2 and stamps.ids.shape[0] == a
        assert aux.shape == ()
        feat = torch.randn(a, d, device=device, dtype=dtype, requires_grad=True)
        af = plugin.adapt(feat, goals, prefs)
        assert af.shape == (a, d)
        assert_finite(qc, "views.condition")
        assert_finite(af, "views.adapt")
        (qc.pow(2).sum() + af.pow(2).sum() + aux).backward()
        assert q.grad is not None and torch.isfinite(q.grad).all()
        assert feat.grad is not None and torch.isfinite(feat.grad).all()

    else:
        raise ValueError(f"unknown role {role!r}")
