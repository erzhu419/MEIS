"""Numerical, causal and paired-control checks for MEIS v4 Track 3A."""

import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from torch import Tensor
from torch.nn import functional as F

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hegelkv.v4.track3a_pde_multishell import (
    ARMS, ASK, CUE, FILL, KEY, N_CLASSES, RULE, SCOPE, SET, SLICES, VALUE,
    AufhebungRing, Bindings, ContinuousRadialPDEMemory, Track3AConfig,
    _pack_writes, binding_evidence, bounded_top_down, build_track3a_model,
    chunk_wy_multishell_scan, sample_gate3_batch,
)


@pytest.fixture(scope="module", autouse=True)
def _small_cpu_ops() -> Iterator[None]:
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            yield
    finally:
        torch.set_num_threads(before)


@pytest.mark.parametrize("shells", [1, 2, 4, 8])
@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-10), (torch.float32, 1e-5)])
def test_chunk_wy_multishell_parity(shells: int, dtype: torch.dtype, tol: float) -> None:
    n, d, c = 3, 7, 19
    state = torch.randn(n, shells, d, d, dtype=dtype)
    decay = torch.linspace(0, 0.2, shells, dtype=dtype)
    for shared in (True, False):
        shape = (n, 1 if shared else shells, d, c)
        k = F.normalize(torch.randn(shape, dtype=dtype), dim=-2)
        k[..., 4:8] = k[..., 1:2]
        v = F.normalize(torch.randn(shape, dtype=dtype), dim=-2)
        a = torch.rand(n, shells, c, dtype=dtype)
        a[0, ::2] = 0
        a[..., ::3] = 0
        a[-1, :, 4:7] = 1
        expected = state * (1 - decay * a.mean(-1))[..., None, None]
        for i in range(c):
            key = k[..., i:i + 1]
            residual = v[..., i:i + 1] - expected @ key
            expected = expected + a[..., i, None, None] * residual @ key.mT
        with torch.autocast("cpu", dtype=torch.bfloat16):
            result = chunk_wy_multishell_scan(state, k.squeeze(1) if shared else k,
                                              v.squeeze(1) if shared else v, a, decay)
        assert result.dtype == dtype
        assert (expected - result).abs().max() < tol
        assert torch.equal(result[0, ::2], state[0, ::2])
        state = result


@torch.no_grad()
def test_zero_gate_bitwise_clock_invariance() -> None:
    cfg = Track3AConfig(d_state=4, chunk_size=4)
    model = ContinuousRadialPDEMemory(cfg, shells=8, use_aufhebung=False)
    codes = F.normalize(torch.randn(24, 4), dim=-1)
    keys = torch.tensor([[2, 3, 2, 3]])
    values = torch.tensor([[4, 5, 4, 5]])

    def scan(filler_chunks: int) -> tuple[Tensor, Tensor]:
        def pad(field: Tensor) -> Tensor:
            return F.pad(field, (0, filler_chunks * cfg.chunk_size))

        events = Bindings(pad(torch.arange(1, 5)[None]), pad(keys), pad(keys), pad(values), pad(keys))
        state, clock, *_ = model._event_scan(
            events, codes[events.key].mT, codes[events.value].mT, codes, codes[:1],
        )
        return state, clock

    before, clock = scan(0)
    after, later = scan(1000)
    assert (clock > 0).all()
    assert torch.equal(before, after)
    assert torch.equal(later - clock, torch.zeros_like(clock))
    # Projection and signed zero must also leave an inactive row untouched.
    before[0, 0, 0, 0] = -0.0
    projected = chunk_wy_multishell_scan(before, codes[keys].mT, codes[values].mT,
                                         torch.zeros(1, 8, 4), b_max=0.0)
    assert torch.equal(before.view(torch.int32), projected.view(torch.int32))


def test_bounded_top_down_jacobian_floor() -> None:
    q = torch.tensor([1., 0.], dtype=torch.float64)
    opposite = (-q / 2).atanh()
    z, denom = bounded_top_down(q, opposite, 2.)
    assert z.abs().max() < 1e-14 and denom.item() == 0.25
    jac = torch.autograd.functional.jacobian(lambda x: bounded_top_down(x, opposite, 2.)[0], q)
    assert jac.isfinite().all() and torch.linalg.matrix_norm(jac, ord=2) <= 4
    torch.testing.assert_close(jac, 4 * torch.eye(2, dtype=q.dtype))


def test_aufhebung_archive_and_restore() -> None:
    a, b = torch.eye(5)[:2]
    core = torch.eye(5).repeat(2, 1, 1).requires_grad_()
    ring = AufhebungRing.empty(core).archive(core, a.expand(2, -1), torch.tensor([True, False]))
    active = chunk_wy_multishell_scan(
        core[:, None], core, -core, torch.ones(2, 1, 5),
    )[:, 0]
    assert torch.equal(active, -core)
    assert ring.valid.sum(1).tolist() == [1, 0]
    unchanged = ring.archive(active, a.expand(2, -1), torch.zeros(2, dtype=torch.bool))
    assert torch.equal(unchanged.M_arch, ring.M_arch)
    query = a.repeat(2, 1).requires_grad_()
    restored, hit = ring.recall(active, b.expand(2, -1), query, training=True)
    assert hit.tolist() == [True, False]
    assert torch.equal(restored[0], core[0]) and torch.equal(restored[1], active[1])
    restored.sum().backward()
    assert query.grad[0].norm() > 0 and core.grad[0].norm() > 0
    current, hit = ring.recall(active, b.expand(2, -1), b.expand(2, -1))
    assert not hit.any() and torch.equal(current, active)
    for guard in torch.eye(5)[1:]:
        ring = ring.archive(active, guard.expand(2, -1), torch.tensor([True, False]))
    assert ring.valid.sum(1).tolist() == [4, 0]
    assert torch.equal(ring.k_scope[0, 0], torch.eye(5)[-1])


def test_snapshot_includes_earlier_writes_in_flip_chunk() -> None:
    model = ContinuousRadialPDEMemory(Track3AConfig(d_state=8, chunk_size=8))
    codes = F.normalize(model.project(model.embedding.weight), dim=-1)
    initial = [SCOPE, CUE] + [RULE, KEY, VALUE] * 3
    unrelated = [SCOPE, CUE + 1] + [SET, KEY + 1, VALUE + 1] * 2
    replacement = [RULE, KEY, VALUE + 2] * 3

    def read_core(writes: list[int]) -> Tensor:
        tokens = torch.tensor([writes + [SCOPE, CUE] + [ASK, KEY] * 4])
        e = _pack_writes(tokens, model.cfg.chunk_size)
        return model._event_scan(e, codes[e.key].mT, codes[e.value].mT, codes, codes[CUE:CUE + 1])[0][:, -1]

    prefix = read_core(initial + unrelated)
    assert not torch.allclose(prefix, read_core(initial))
    torch.testing.assert_close(read_core(initial + unrelated + replacement), prefix)


def test_no_salience_blocks_surface_shortcuts() -> None:
    model = ContinuousRadialPDEMemory(Track3AConfig(d_state=4), no_salience=True)
    k = torch.eye(4)[None]
    valid = torch.ones(1, 4, dtype=torch.bool)
    args = (torch.zeros(1, 4, 4, 4), torch.zeros(1, 4, 4), k, k, valid.long() * 2, valid)
    cues = torch.arange(CUE, CUE + 4)[None]
    theta = model.spectrum()[1]
    gates = model.event_gates(*args, model.embedding(cues), theta)
    swapped = model.event_gates(*args, model.embedding(cues.flip(1)), theta)
    assert torch.equal(gates, swapped) and (gates > 0).all()
    batch = sample_gate3_batch("dev", 512, 4, 11, "regime_return_aufhebung")
    other = batch.tokens.clone()
    other[other >= CUE] = CUE + (other[other >= CUE] - CUE + 1) % 16
    other[other == RULE] = SET
    assert torch.equal(model(batch.tokens)[1]["event_clock"], model(other)[1]["event_clock"])


def test_surface_cannot_shut_confirmed_gates_at_initial_evidence_weights() -> None:
    model = ContinuousRadialPDEMemory(Track3AConfig(d_state=4), shells=8)
    with torch.no_grad():
        model.salience.weight.fill_(-100)
    k = torch.eye(4)[None]
    count = torch.full((1, 4), 2)
    gates = model.event_gates(
        torch.zeros(1, 8, 4, 4), torch.zeros(1, 8, 4), k, k, count, count > 0,
        torch.ones(1, 4, model.cfg.d_model), model.spectrum()[1],
    )
    assert (gates > 0).all()


def test_spectrum_deadzone_and_consolidation() -> None:
    model = ContinuousRadialPDEMemory(Track3AConfig(d_state=4), shells=4, no_salience=True)
    tau, theta, eta = model.spectrum()
    assert (tau.diff() > 0).all() and (theta.diff() > 0).all() and (eta.diff() < 0).all()
    torch.testing.assert_close(tau.log().diff(), tau.log()[1].expand(3))
    keys = torch.tensor([[1, 2, 1, 1, 2, 1, 1]])
    vals = torch.tensor([[7, 4, 7, 8, 4, 8, 8]])
    count, conflict = binding_evidence(keys, vals, 2)
    assert count.tolist() == [[1, 1, 2, 1, 2, 2, 3]]
    assert conflict.tolist() == [[False, False, False, True, False, True, True]]
    k = F.normalize(torch.randn(1, 4, 7), dim=1)
    args = (torch.zeros(1, 4, 4, 4), torch.zeros(1, 4, 4), k, k, count, count > 0, None)
    gate = model.event_gates(*args, theta)
    assert (gate[:, 0] > 0).all()
    assert torch.equal(gate[:, 1:] > 0, (count[:, None] >= 2).expand(-1, 3, -1))
    with torch.no_grad():
        model.gate_bias.zero_()
        model.signal_weight.zero_()
    assert model.event_gates(*args, torch.full_like(theta, 0.5)).count_nonzero() == 0


@pytest.mark.parametrize("arm", ARMS)
def test_all_arms_forward_backward_smoke(arm: str) -> None:
    torch.manual_seed(2026)
    cfg = Track3AConfig(d_model=24, d_state=12, chunk_size=8)
    model = build_track3a_model(arm, cfg)
    batch = sample_gate3_batch("train", 512, 6, 0)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits, stats = model(batch.tokens)
        loss = F.cross_entropy(logits.flatten(0, 1), batch.targets.flatten())
    assert logits.shape == (6, 4, N_CLASSES) and torch.isfinite(loss)
    assert stats["event_clock"].shape == (6, model.shells)
    assert all(t.isfinite().all() for t in stats.values())
    loss.backward()
    for p in model.parameters():
        if p.numel():
            assert p.grad is not None and p.grad.isfinite().all()
    assert model.embedding.weight.grad.norm() > 0
    gate = model.magnitude if model.periodic else model.gate_bias
    assert (gate.grad.abs() > 0).all()
    if model.shells > 1:
        assert (model.mix.weight.grad.norm(dim=1) > 0).all()
        assert all(layer.weight.grad.norm() > 0 for layer in model.spokes)


def test_periodic_clock_matches_token_time_decay() -> None:
    model = build_track3a_model("cms_periodic_clock", Track3AConfig(chunk_size=3))
    times = torch.tensor([[3, 7, 8, 16, 23], [2, 8, 9, 12, 0]])
    k, v = F.normalize(torch.randn(2, 2, 6, 5), dim=-2)
    state, clock = model._periodic_scan(times, k, v, 1024)
    expected = torch.zeros_like(state)
    for i in range(1, 1025):
        scheduled = i % model.periods == 0
        expected = expected * (-scheduled.float() / 4096).exp()[:, None, None]
        if i <= 23:
            match = (times == i).float().unsqueeze(-1)
            key, value = (k @ match)[:, None], (v @ match)[:, None]
            rate = (model.magnitude.sigmoid() * scheduled)[:, None, None]
            expected = expected + rate * (value - expected @ key) @ key.mT
    torch.testing.assert_close(state, expected, atol=2e-5, rtol=2e-5)
    assert torch.equal(clock, (1024 // model.periods).expand_as(clock))


def test_gate3_splits_chance_and_probe_causality() -> None:
    batches = [sample_gate3_batch(split, 256, 384, 17) for split in ("train", "dev", "test")]
    for batch in batches:
        assert batch.slice_ids.bincount().tolist() == [64] * len(SLICES)
        assert (batch.tokens[:, -8::2] == ASK).all()
        assert ((batch.tokens[:, -7::2] >= KEY) & (batch.tokens[:, -7::2] < VALUE)).all()
        frequency = batch.targets.flatten().bincount(minlength=N_CLASSES) / batch.targets.numel()
        assert N_CLASSES == 16 and (frequency - 1 / 16).abs().max() < 0.03
    assert torch.equal(batches[0].tokens, sample_gate3_batch("train", 256, 384, 17).tokens)
    for left, right in zip(batches, batches[1:]):
        assert not (left.tokens == right.tokens).all(1).any()
        assert not torch.equal(left.targets, right.targets)
    tokens = batches[0].tokens[:6]
    changed = tokens.clone()
    changed[:, -1] = KEY + (changed[:, -1] - KEY + 1) % (VALUE - KEY)
    model = build_track3a_model("pde_4shell_aufhebung", Track3AConfig()).eval()
    logits, _ = model(tokens)
    other, _ = model(changed)
    assert torch.equal(logits[:, :-1], other[:, :-1])


@pytest.mark.parametrize("length,churn", [(4096, 50), (16384, 200), (32768, 400)])
def test_gate3_churn_and_raw_targets(length: int, churn: int) -> None:
    global_batch = sample_gate3_batch("test", length, 2, 123, "global_plus_churn")
    local_batch = sample_gate3_batch("test", length, 2, 123, "local_churn")
    assert torch.equal(global_batch.tokens[:, :-8], local_batch.tokens[:, :-8])
    for i, row in enumerate(global_batch.tokens):
        updates = (row == SET).nonzero().flatten()
        rules = (row == RULE).nonzero().flatten()
        assert len(updates) == churn and rules.max() < updates.min()
        assert len(set(row[rules + 1].tolist())) == 4
        assert not set(row[rules + 1].tolist()) & set(row[updates + 1].tolist())
        for batch, indices in ((global_batch, rules), (local_batch, updates)):
            facts = dict(zip(row[indices + 1].tolist(), (row[indices + 2] - VALUE).tolist()))
            assert [facts[k] for k in batch.tokens[i, -7::2].tolist()] == batch.targets[i].tolist()


def test_no_salience_requires_consensus() -> None:
    batch = sample_gate3_batch("test", 4096, 12, 37, "no_salience_conflict")
    assert not (batch.tokens == RULE).any()
    outliers = set()
    for row, targets in zip(batch.tokens, batch.targets):
        observations = defaultdict(list)
        for t in (row == SET).nonzero().flatten().tolist():
            observations[int(row[t + 1])].append(int(row[t + 2]) - VALUE)
        rules = dict(zip(row[-7::2].tolist(), targets.tolist()))
        for key, values in observations.items():
            assert len(values) == 4
            if key in rules:
                assert Counter(values)[rules[key]] == 3
                outliers.update(i for i, v in enumerate(values) if v != rules[key])
            else:
                assert len(set(values)) == 4
    assert outliers == set(range(4))


@torch.no_grad()
def test_paired_regime_recovery_and_collateral() -> None:
    def sample(name: str):
        return sample_gate3_batch("test", 8192, 4, 77, name)

    returned, stayed = sample("regime_return_aufhebung"), sample("stay_in_b")
    difference = returned.tokens != stayed.tokens
    assert difference[:, -9].all() and difference.sum() == 4
    assert (returned.targets != stayed.targets).all()
    for i, row in enumerate(returned.tokens):
        start, switch, final = (row == SCOPE).nonzero().flatten()
        assert row[start + 1] == row[final + 1] != row[switch + 1]
        for lo, hi, batch in ((start, switch, returned), (switch, final, stayed)):
            assert 1024 <= hi - lo <= 4096
            writes = (row[lo:hi] == RULE).nonzero().flatten() + lo
            rules = dict(zip(row[writes + 1].tolist(), (row[writes + 2] - VALUE).tolist()))
            assert [rules[k] for k in row[-7::2].tolist()] == batch.targets[i].tolist()
    collateral, control = sample("collateral_unrelated"), sample("collateral_control")
    assert torch.equal(collateral.targets, control.targets)
    assert torch.equal(collateral.tokens[:, -10:], control.tokens[:, -10:])
    for row in collateral.tokens:
        switch = (row == SCOPE).nonzero().flatten()[1]
        later = row[switch:-10]
        assert not torch.isin(row[-7::2], later).any()

    model = build_track3a_model("pde_4shell_aufhebung", Track3AConfig(chunk_size=64)).eval()
    for batch, archives, recalls in ((returned, 1, True), (stayed, 1, False),
                                     (collateral, 1, False), (control, 0, False)):
        _, telemetry = model(batch.tokens)
        assert (telemetry["aufhebung_archive_count"] == archives).all()
        assert (telemetry["aufhebung_recall"] == recalls).all()
    # The recovered core must equal a run stopped immediately before the flip.
    codes = F.normalize(model.project(model.embedding.weight), dim=-1)

    def core(tokens: Tensor) -> Tensor:
        e = _pack_writes(tokens, model.cfg.chunk_size)
        return model._event_scan(e, codes[e.key].mT, codes[e.value].mT, codes,
                                 codes[tokens[:, -9]])[0][:, -1]

    switch = int((returned.tokens[0] == SCOPE).nonzero().flatten()[1])
    prefix = torch.cat((returned.tokens[:, :switch], returned.tokens[:, -10:]), dim=1)
    torch.testing.assert_close(core(returned.tokens), core(prefix), atol=1e-6, rtol=1e-6)
    assert not torch.allclose(core(returned.tokens), core(stayed.tokens))


def test_only_periodic_clock_advances_during_raw_filler() -> None:
    batch = sample_gate3_batch("dev", 512, 2, 5, "global_plus_churn")
    filler = torch.full((2, 32768 - 512), FILL)
    longer = torch.cat((batch.tokens[:, :2], filler, batch.tokens[:, 2:]), dim=1)
    for name in ("cms_periodic_clock", "pde_4shell_aufhebung"):
        model = build_track3a_model(name, Track3AConfig())
        logits, info = model(batch.tokens)
        shifted, other = model(longer)
        if model.periodic:
            assert (other["event_clock"] > info["event_clock"]).all()
        else:
            assert torch.equal(info["event_clock"], other["event_clock"])
            assert torch.equal(logits, shifted)
