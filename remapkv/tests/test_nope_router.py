"""Correctness and isolation checks for the dedicated layer-12 router."""

from copy import deepcopy
from dataclasses import replace
import hashlib
from itertools import islice, permutations
import json
import math
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from remapkv import core
from remapkv.regime2 import nope_router as nr
from remapkv.regime2 import nope_router_runner as runner
from remapkv.regime2 import stage0a_benchmark as bench


ARMS = ("c0_static", "query_blind", "slot_memory", "a2_gdn", "a4_wy", "a4_innov", "a3_residual")


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def deterministic_inputs():
    devices = range(torch.cuda.device_count()) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(81)
        yield


@pytest.fixture(params=["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def device(request):
    return torch.device(request.param)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("with_init", [False, True])
def test_causal_key_latch_forward_and_all_gradients(device, dtype, with_init):
    # Two full chunks and a tail. The nearly closed row carries state across
    # both boundaries, and the open row exercises the minimum keep factor.
    raw = torch.rand(4, 137, 7, device=device, dtype=dtype) - .5
    lam = .05 + .6 * torch.rand_like(raw[..., 0])
    lam[0] = 1e-7
    lam[1] = 1 - 1e-7
    lam[2, 63:65] = 1e-7
    lam[2, 127:129] = 1 - 1e-7
    lam[3] = 1 - 2e-6  # Nearly open, but d(keep)/d(lam) is still -1.
    args = (raw.requires_grad_(), lam.requires_grad_())
    if with_init:
        args += ((torch.rand_like(raw[:, 0]) - .5).requires_grad_(),)
    actual = nr.causal_key_latch(*args)

    state = args[2].double() if with_init else torch.zeros_like(raw[:, 0], dtype=torch.float64)
    history = []
    for token, rate in zip(raw.double().unbind(1), lam.double().unsqueeze(-1).unbind(1), strict=True):
        state = (1 - rate).clamp_min(1e-6) * state + rate * token
        history.append(state)
    expected = torch.stack(history, dim=1).to(dtype), state.to(dtype)
    cotangent = tuple(torch.rand_like(t) - .5 for t in expected)
    tol = 1e-12 if dtype == torch.float64 else 1e-5
    for out, ref in zip(actual, expected, strict=True):
        assert out.shape == ref.shape and out.dtype == dtype
        assert (out - ref).abs().max().item() < tol
    grads = torch.autograd.grad(actual, args, cotangent)
    ref_grads = torch.autograd.grad(expected, args, cotangent)
    for grad, ref in zip(grads, ref_grads, strict=True):
        assert (grad - ref).abs().max().item() < tol


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("length,radius", [(1, None), (17, .35), (64, None)])
def test_exact_gdn_forward_and_all_gradients(device, dtype, length, radius):
    # Exercise a fully closed row (including its derivative w.r.t. alpha),
    # unit decay, mixed gates, a clamped decay, and multiple batch axes.
    def rand(*shape):
        return torch.rand(2, 2, *shape, dtype=dtype, device=device)

    d = 11
    m = (rand(d, d) - .5) / math.sqrt(d)
    k, v = (F.normalize(rand(d, length) - .5, dim=-2) for _ in range(2))
    alpha, decay = rand(length), .9 + .1 * rand(length)
    alpha[0, 0] = 0
    alpha[1, 0, ::2] = 1
    decay[0, 1] = 1
    decay[1, 1, length // 2] = 1e-9
    args = tuple(t.requires_grad_() for t in (m, m.mT @ m, k, v, alpha, decay))
    expected = nr.exact_gdn_sequential_ref(*args, max_frob_norm=radius)
    actual = nr.exact_gdn_chunk_wy(*args, max_frob_norm=radius)
    cotangent = (rand(d, d) - .5, rand(d, d) - .5)
    forward_tol, grad_tol = (1e-12, 1e-10) if dtype == torch.float64 else (1e-5, 1e-4)
    for out, ref in zip(actual, expected, strict=True):
        assert (out - ref).abs().max().item() < forward_tol
    ref_grad = torch.autograd.grad(expected, args, cotangent)
    actual_grad = torch.autograd.grad(actual, args, cotangent)
    for grad, ref in zip(actual_grad, ref_grad, strict=True):
        assert (grad - ref).abs().max().item() < grad_tol


def test_exact_gdn_fp32_correlated_keys_and_decay_gradient(device):
    # Every write adds to the same large Gram entry, amplifying FP32 rounding.
    k = torch.zeros(64, 64, dtype=torch.float32, device=device)
    k[0] = 1
    m0, g0 = torch.zeros_like(k), torch.zeros_like(k)
    g0[0, 0] = 64
    alpha = k.new_full((64,), .9)
    decay = k.new_full((64,), 9.5).sigmoid().requires_grad_()

    def run(update):
        m, g = update(m0, g0, k, k, alpha, decay, max_frob_norm=16.)
        assert m.dtype == g.dtype == torch.float32
        grad, = torch.autograd.grad(m[0, 0] + g[0, 0], decay)
        return m, g, grad

    expected = run(nr.exact_gdn_sequential_ref)
    actual = run(nr.exact_gdn_chunk_wy)
    for out, ref, tol in zip(actual, expected, (1e-5, 1e-5, 1e-4), strict=True):
        assert (out - ref).abs().max().item() < tol


def test_gdn_each_write_decays_only_on_subsequent_tokens(device):
    eye = torch.eye(3, dtype=torch.float64, device=device)
    alpha = eye.new_tensor([.8, .4, 1.])
    decay = eye.new_tensor([.5, .7, .2])
    writes = alpha * eye.new_tensor([.14, .2, 1.])
    for update in (nr.exact_gdn_sequential_ref, nr.exact_gdn_chunk_wy):
        m, g = update(eye, eye, eye, eye, alpha, decay)
        torch.testing.assert_close(m, torch.diag(.07 * (1 - alpha) + writes))
        torch.testing.assert_close(g, torch.diag(.07 + writes))


def test_shared_master_init_and_accounting(device):
    assert nr.ROUTER_ARMS == ARMS
    shared = ("W_ent", "W_addr", "k_res", "v_res", "gate_net", "gate_bias",
              "q_pool", "q_res", "log_scale", "static_q", "latch_net", "latch_bias")
    assert nr.SHARED_PREFIXES == shared
    torch.manual_seed(87)
    master = nr.NoPEPageRouter(24, d_state=8).to(device)
    digest = nr.shared_init_sha256(master)
    assert re.fullmatch(r"[0-9a-f]{64}", digest)
    assert master.W_addr is master.W_addr_write
    assert master.key_latch and master.latch_bias.item() == -2.
    assert master.gate_bias.item() == -3.
    assert master.latch_net[0].weight.shape == (32, 24)
    assert master.latch_net[-1].weight.shape == (1, 32)
    for proj in (master.W_ent, master.W_addr):
        torch.testing.assert_close(proj.weight @ proj.weight.mT, torch.eye(8, device=device))
    for linear in (master.k_res[-1], master.v_res[-1], master.q_res[-1], master.static_q):
        assert not torch.count_nonzero(linear.weight)
    for arm in ARMS:
        torch.manual_seed(87)
        router = nr.NoPEPageRouter(24, d_state=8, arm=arm, key_latch=True).to(device)
        assert nr.shared_init_sha256(router) == digest
        if arm == "a2_gdn":
            assert not torch.equal(router.latch_net[0].weight, router.decay_net[0].weight)
        total = sum(p.numel() for p in router.parameters())
        common = sum(p.numel() for name, p in router.named_parameters() if name.split(".")[0] in shared)
        assert nr.param_count_breakdown(router) == dict(total=total, shared=common, arm_extra=total - common)
        with torch.no_grad():
            for name, param in router.named_parameters():
                if name.split(".")[0] in shared:
                    param.add_(.01)
        assert nr.shared_init_sha256(router) != digest
        nr.copy_shared_init(master, router)
        assert nr.shared_init_sha256(router) == digest
        for name, param in master.named_parameters():
            clone = router.get_parameter(name)
            assert param.data_ptr() != clone.data_ptr()
            assert torch.equal(param, clone)


@torch.no_grad()
def test_untied_address_changes_writes_only(device):
    router = nr.NoPEPageRouter(16, d_state=8, tie_addr=False).to(device).eval()
    assert router.W_addr.weight.data_ptr() != router.W_addr_write.weight.data_ptr()
    assert torch.equal(router.W_addr.weight, router.W_addr_write.weight)
    h = torch.randn(2, 11, 16, device=device)
    before, _ = router.build_state(h)
    addr = router.encode_archive_addresses(h)
    router.W_addr_write.weight.neg_()
    assert torch.equal(addr, router.encode_archive_addresses(h))
    torch.testing.assert_close(router.build_state(h)[0], -before)


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@torch.no_grad()
def test_state_cuts_are_causal_and_leave_chunk_schedule_intact(arm, dtype, device):
    router = nr.NoPEPageRouter(16, d_state=8, chunk_size=16, arm=arm, init_bias=-.5,
                               key_latch=True).to(device, dtype).eval()
    if arm == "a4_innov":
        # Recomputing pre-chunk statistics at each diagnostic cut would
        # otherwise go undetected with the zero-initialized statistics layer.
        router.stats.weight.fill_(.8)
    h = torch.randn(2, 93, 16, dtype=dtype, device=device)
    points = {"M_F": 93, "M_B": 64, "M_I": 51, "M_D": 77, "alias": 77, "early": 4, "start": 0}
    cuts, lam = router.build_state_with_cuts(h, points, return_latch=True)
    assert set(cuts) == set(points)
    if arm == "c0_static":
        assert lam is None and all(not state.count_nonzero() for state in cuts.values())
    else:
        expected_rates = (router.latch_net(_rms(h)).squeeze(-1) + router.latch_bias).sigmoid()
        torch.testing.assert_close(lam, expected_rates)
    tol = 1e-12 if dtype == torch.float64 else 1e-5
    for name, pos in points.items():
        if pos:
            expected = router.build_state(h[:, :pos])[0]
            assert (cuts[name] - expected).abs().max().item() < tol
        mutated = h.clone()
        mutated[:, pos:] = torch.randn_like(mutated[:, pos:])
        revised = router.build_state_with_cuts(mutated, points)[name]
        assert torch.equal(cuts[name].contiguous().view(torch.uint8), revised.contiguous().view(torch.uint8))


@pytest.mark.parametrize("arm", ARMS)
def test_writer_and_read_gradients_across_checkpoint_boundaries(arm, device):
    router = nr.NoPEPageRouter(16, d_state=8, chunk_size=4, arm=arm).to(device).train()
    if arm == "a3_residual":
        # Open the residual bottleneck for this gradient check.
        for p in router.res_up.parameters():
            torch.nn.init.normal_(p, std=.1)
    h = torch.randn(2, 41, 16, device=device, requires_grad=True)
    q = torch.randn(2, 7, 16, device=device, requires_grad=True)
    addr = router.encode_archive_addresses(h.detach())
    state, alphas = router.build_state(h)
    assert alphas.shape == h.shape[:2]
    assert ((alphas >= 0) & (alphas <= 1)).all()
    logits = router.score_pages(q, state, addr, 4, 10, 3)
    logits[:, 2].sum().backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in router.parameters())
    if arm == "c0_static":
        assert not (state.count_nonzero() or alphas.count_nonzero())
        assert h.grad is None
        assert router.static_q.weight.grad.abs().sum() > 0
    else:
        assert h.grad[:, :4].abs().sum() > 0
        assert router.gate_bias.grad.abs() > 0
        assert router.latch_bias.grad.abs() > 0
        assert all(p.grad.abs().sum() > 0 for p in router.latch_net.parameters())
    if arm == "query_blind":
        assert q.grad is None and router.q_const.grad.abs().sum() > 0
    elif arm != "c0_static":
        assert q.grad.abs().sum() > 0
    if arm == "slot_memory":
        assert router.K_slot.grad.abs().sum() > 0 and router.V_slot.grad.abs().sum() > 0


@torch.no_grad()
def test_normalized_static_read_keeps_near_zero_scores_tied(device):
    router = nr.NoPEPageRouter(16, d_state=8, arm="c0_static", normalize_read=True).to(device).eval()
    h = torch.randn(2, 16, 16, device=device)
    addr = router.encode_archive_addresses(h)
    for scale in (0., 1e-8):
        router.static_q.weight.copy_(torch.eye(8, device=device) * scale)
        logits = router.score_pages(h, torch.randn(2, 8, 8, device=device), addr, 4, 4)
        assert logits.isfinite().all()
        assert torch.equal(logits[:, 1:], logits[:, 1:2].expand(-1, 3))


@pytest.mark.parametrize("score_mode", ["lse", "amax"])
@pytest.mark.parametrize("normalize_read", [False, True])
@torch.no_grad()
def test_score_pooling_masks_query_blind_and_raw_norm(score_mode, normalize_read, device):
    router = nr.NoPEPageRouter(16, d_state=8, arm="query_blind", score_mode=score_mode,
                               normalize_read=normalize_read).to(device).eval()
    q = torch.randn(2, 5, 16, device=device)
    m = torch.randn(2, 8, 8, device=device)
    addr = F.normalize(torch.randn(2, 20, 8, device=device), dim=-1)
    logits, norm = router.score_pages(q, m, addr, 4, 5, (1, 4), return_read_norm=True)
    read = m[:, :, 0]
    torch.testing.assert_close(norm, read.norm(dim=-1))
    if normalize_read:
        read = F.normalize(read, dim=-1)
    tokens = (addr @ read.unsqueeze(-1)).reshape(2, 5, 4)
    pooled = .08 * torch.logsumexp(tokens / .08, -1) if score_mode == "lse" else tokens.amax(-1)
    expected = pooled * 16
    expected[:, [0, 1, 4]] = -1e9
    torch.testing.assert_close(logits, expected)
    blind = router.score_pages(torch.full_like(q, float("nan")), m, addr, 4, 5, (1, 4))
    assert torch.equal(logits, blind)
    single = router.score_pages(q, m, addr, 4, 5, 1)
    assert torch.equal(single[:, :4], logits[:, :4])
    assert (single[:, 4] > -1e9).all()


def _rms(x):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6)


@pytest.mark.parametrize("zero_state", [True, False])
@torch.no_grad()
def test_residual_projects_after_memory_injection(zero_state, device):
    router = nr.NoPEPageRouter(16, d_state=8, arm="a3_residual", score_mode="amax").to(device).eval()
    for p in router.res_up.parameters():
        torch.nn.init.normal_(p, std=.1)
    q = torch.randn(2, 7, 16, device=device)
    m = torch.randn(2, 8, 8, device=device)
    addr = F.normalize(torch.randn(2, 16, 8, device=device), dim=-1)
    h = _rms(q)
    pooled = (router.q_pool(h).softmax(-2) * h).sum(-2)
    query = F.normalize(router.W_ent(pooled) + router.q_res(pooled), dim=-1)
    memory = (m @ query.unsqueeze(-1)).squeeze(-1)
    residual = pooled if zero_state else pooled + router.res_up(memory)
    read = router.W_addr(_rms(residual))
    expected = (addr @ read.unsqueeze(-1)).reshape(2, 4, 4).amax(-1) * 16
    logits, norm = router.score_pages(q, m, addr, 4, 4, zero_state=zero_state, return_read_norm=True)
    torch.testing.assert_close(logits[:, 1:], expected[:, 1:])
    torch.testing.assert_close(norm, read.norm(dim=-1))


@pytest.mark.parametrize("arm", ["a2_gdn", "a4_wy", "a4_innov"])
@pytest.mark.parametrize("key_latch", [True, False])
@torch.no_grad()
def test_router_uses_token_decay_and_prechunk_innovation(arm, key_latch, device):
    router = nr.NoPEPageRouter(16, d_state=8, arm=arm, chunk_size=5, init_bias=-.4,
                               gdn_decay_bias=1.2, key_latch=key_latch).to(device, torch.float64).eval()
    router.k_res[-1].weight.normal_(std=.1)
    if arm == "a4_innov":
        router.stats.weight.copy_(router.stats.weight.new_tensor([[.3, -.8, 1.3]]))
    raw = torch.randn(2, 14, 16, dtype=torch.float64, device=device)
    raw[:, 7] = 0
    state, gates = router.build_state(raw)
    m, g = torch.zeros_like(state), torch.zeros_like(state)
    carry = torch.zeros_like(m[:, 0])
    for i in range(0, raw.size(1), 5):
        h = _rms(raw[:, i:i+5])
        e = router.W_ent(h) + router.k_res(h)
        if key_latch:
            traces = []
            rates = (router.latch_net(h) + router.latch_bias).sigmoid()
            for token, rate in zip(e.unbind(1), rates.unbind(1), strict=True):
                carry = (1 - rate) * carry + rate * token
                traces.append(carry)
            e = torch.stack(traces, dim=1)
        k, v = F.normalize(e, dim=-1), F.normalize(router.W_addr(h), dim=-1)
        logits = router.gate_net(h).squeeze(-1) + router.gate_bias
        if arm == "a4_innov":
            signals = core.admission_signals(m, g, k.mT, v.mT, support="diagonal")
            logits += router.stats(torch.stack(signals, -1)).squeeze(-1)
        alpha = logits.sigmoid().masked_fill((k.norm(dim=-1) == 0) | (v.norm(dim=-1) == 0), 0)
        torch.testing.assert_close(gates[:, i:i+5], alpha)
        decay = torch.ones_like(alpha)
        if arm == "a2_gdn":
            decay = (router.decay_net(h).squeeze(-1) + router.decay_bias).sigmoid()
        m, g = nr.exact_gdn_sequential_ref(m, g, k.mT, v.mT, alpha, decay, max_frob_norm=16.)
    torch.testing.assert_close(state, m, rtol=0, atol=1e-12)


@pytest.fixture(scope="module")
def tok():
    return runner.TinyTokenizer()


@pytest.mark.parametrize("protocol", ["exchangeable", "legacy"])
def test_latch_metrics_only_label_binding_tokens(tok, protocol):
    reader = SimpleNamespace(page_size=32, local_window=64)
    pair = runner._pair(SimpleNamespace(protocol=protocol), reader, tok, 512, "dev", 81, 0)
    manifest = (runner.build_legacy_manifests(tok) if protocol == "legacy" else runner.build_manifests(tok))["dev"]
    c = pair.control_doc
    rates = torch.zeros(2, len(c.prefix_ids))
    rates[:, :c.initial_span[0]] = .9  # Archive vault mentions must be excluded.
    roles = {c.entity: .6, c.unrelated_entity: .6, **dict.fromkeys(bench._VAULTS["dev"], .2)}
    for i in range(c.initial_span[0], c.directive_end):
        rates[0, i] = roles.get(tok.decode([c.prefix_ids[i]]).strip(), 0.)
    rates[:, c.directive_end:] = .1
    metrics = runner._latch_metrics(rates, pair, manifest)
    assert metrics["latch_project"] == pytest.approx(.3)
    assert metrics["latch_vault"] == pytest.approx(.1)
    assert metrics["latch_post_filler"] == pytest.approx(.1)
    assert metrics["latch_directive"] == pytest.approx(.5 / (c.directive_end - c.directive_start))


def test_broad_vocabulary_is_single_token_and_split_disjoint(tok):
    manifests = runner.build_manifests(tok)
    assert manifests == runner.build_manifests(runner.TinyTokenizer())
    forbidden = " ".join(t for t, _ in bench._filler_bank(tok)) + " " + bench._HEADER + bench._QUESTION
    forbidden_words = set(re.findall(r"[a-zA-Z]+", forbidden))
    forbidden_ids = set(bench._encode(tok, forbidden))
    families = set()
    for split in ("dev", "test", "train"):
        manifest = manifests[split]
        payload = {k: v for k, v in manifest.items() if k != "sha256"}
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        assert hashlib.sha256(canonical).hexdigest() == manifest["sha256"]
        templates = manifest["templates"]
        assert len(templates) == (8 if split == "train" else 2)
        assert families.isdisjoint(templates)
        families.update(templates)
        if split != "train":
            assert list(manifest["projects"]) == bench._SPLITS[split][0].split()
            assert list(manifest["vaults"]) == bench._VAULTS[split]
            assert list(manifest["containers"]) == [bench._SPLITS[split][1]]
            assert tuple(map(tuple, manifest["verbs"])) == bench._VERBS[split]
        else:
            assert len(manifest["projects"]) >= 110 and len(manifest["vaults"]) >= 180
            assert len(manifest["containers"]) >= 8 and len(manifest["verbs"]) >= 10
        words = [*manifest["projects"], *manifest["vaults"], *manifest["containers"],
                 *(word for pair in manifest["verbs"] for word in pair)]
        for word in words:
            ids = bench._encode(tok, " " + word)
            assert ids == (manifest["token_ids"][word],)
            if split == "train":
                assert word not in forbidden_words and ids[0] not in forbidden_ids
            forbidden_words.add(word)
            forbidden_ids.update(ids)


@pytest.mark.parametrize("split", ["train", "dev", "test"])
def test_exchangeable_pair_and_frozen_helpers(tok, split):
    original = deepcopy((bench._SPLITS, bench._VAULTS, bench._VERBS, bench._NOTICES))
    orders = {}
    for i in range(32):
        pair = runner.make_exchangeable_pair(tok, 512, split, 81, i, page_size=32, local_window=64)
        assert isinstance(pair, bench.Pair)
        left, right = pair.control_doc, pair.revision_doc
        assert left.gold_page != right.gold_page and left.archive == right.archive
        initial = tok.decode(left.prefix_ids[slice(*left.initial_span)])
        clauses = re.findall(r"Project (\w+) (\w+) (\w+) (\w+)\.", initial)
        assert len(clauses) == 2 and clauses[0][1:3] == clauses[1][1:3]
        assert {c[0] for c in clauses} == {left.entity, left.unrelated_entity}
        title = initial.partition(":")[0]
        orders.setdefault(title, []).append(clauses[0][0] == left.entity)
        safe = bench.make_neutral_directive_pair(pair, tok)
        assert safe.control_doc.prefix_ids == safe.revision_doc.prefix_ids
        fresh = bench.rebind_archive_payloads(pair, tok, i)
        assert fresh.payload_positions == pair.payload_positions
        assert bench.redact_archive_payloads_for_writer(pair, tok).control_doc.prefix_ids == (
            bench.redact_archive_payloads_for_writer(fresh, tok).control_doc.prefix_ids)
    assert len(orders) == (8 if split == "train" else 2)
    assert all(sum(order) * 2 == len(order) for order in orders.values())
    assert (bench._SPLITS, bench._VAULTS, bench._VERBS, bench._NOTICES) == original


@pytest.mark.parametrize("length", [4096, 16384])
def test_long_exchangeable_layout_and_crossed_exclusions(tok, length):
    pair = runner.make_exchangeable_pair(tok, length, "dev", 81)
    c, r = runner._worlds(pair)
    assert len(c.prefix_ids) == len(r.prefix_ids) == length
    assert max(c.archive_record_pages) < c.init_page < c.directive_page
    assert c.directive_end <= length - 512
    assert pair.page_size == 64
    assert len(pair.payload_positions) == min(32, length // 256)
    assert bench._encode(tok, c.archive + c.suffix) == c.prefix_ids
    q = runner.make_crossed_quartet(tok, length, "test", 81)
    assert len(set(q.directive_pages)) == 2
    assert q.init_page < min(q.directive_pages) < max(q.directive_pages) < (length - 512) // 64
    for w in q.worlds:
        assert len(w.prefix_ids) == length
        assert all(0 < p < q.init_page for p in w.gold_pages)


def test_crossed_quartet_factorial_design(tok):
    orders, update_orders = set(), set()
    for index in range(48):
        quartet = runner.make_crossed_quartet(tok, 512, "dev", 81, index, page_size=32, local_window=64)
        assert len(quartet.payload_positions) == 9
        archive_pages = {p // 32 for p in quartet.payload_positions}
        assert len(archive_pages) == 9 and 0 < min(archive_pages) <= max(archive_pages) < quartet.init_page
        d0, d1 = quartet.directive_pages
        assert quartet.init_page < min(d0, d1) < max(d0, d1) < 14
        update_orders.add(d0 < d1)
        base, p0, p1, both = quartet.worlds
        assert len(set(base.entities)) == 3
        init = tok.decode(base.prefix_ids[32 * quartet.init_page:32 * (quartet.init_page+1)])
        order = tuple(base.entities.index(name) for name in re.findall(r"Project (\w+)", init))
        orders.add(order)
        assert p0.gold_pages[0] != base.gold_pages[0] and p1.gold_pages[1] != base.gold_pages[1]
        for world, a, b in ((base, 0, 0), (p0, 1, 0), (p1, 0, 1), (both, 1, 1)):
            assert world.question_ids == base.question_ids and len(world.question_ids) == 3
            changed = {j // 32 for j, (x, y) in enumerate(zip(base.prefix_ids, world.prefix_ids)) if x != y}
            assert changed == {d for d, bit in ((d0, a), (d1, b)) if bit}
            assert tuple(world.gold_pages) == ((p0 if a else base).gold_pages[0],
                                               (p1 if b else base).gold_pages[1], base.gold_pages[2])
            assert len(set(world.gold_pages)) == 3 and set(world.gold_pages) <= archive_pages
            for page, code in zip(world.gold_pages, world.answers, strict=True):
                assert f" -> {code}\n" in tok.decode(world.prefix_ids[page*32:(page+1)*32])
    assert orders == set(permutations(range(3)))
    assert update_orders == {False, True}


@pytest.mark.parametrize("length", [4096, 16384])
def test_crossed_vault_only_shortcut_is_ambiguous(tok, length):
    # Give the adversary the archive, initial bindings, query and chronological
    # directive pages, stripping each directive down to its unordered vaults.
    for index in range(8):
        quartet = runner.make_crossed_quartet(tok, length, "dev", 81, index)
        size = quartet.page_size

        def page_text(world, page):
            return tok.decode(world.prefix_ids[page * size:(page + 1) * size])

        def vaults(world, page):
            return frozenset(re.findall(r"Locker (\w+)", page_text(world, page)))

        initial = vaults(quartet.worlds[0], quartet.init_page)
        assert len(initial) == 3
        views = {tuple(vaults(world, p) for p in sorted(quartet.directive_pages))
                 for world in quartet.worlds}
        assert len(views) == 1
        assert all(len(pair) == 2 and initial.isdisjoint(pair) for pair in views.pop())

        # With identical observations, the optimal fixed answer for each
        # updated project is its most frequent gold page. P2 never changes.
        for j, page in enumerate(quartet.directive_pages):
            gold = [world.gold_pages[j] for world in quartet.worlds]
            assert max(gold.count(p) for p in set(gold)) / len(gold) == .5
            # Restore polarity only to verify that each label tracks approval.
            for world in quartet.worlds:
                approved, = re.findall(r"(?:selects|approves) Locker (\w+)", page_text(world, page))
                assert vaults(world, world.gold_pages[j]) == {approved}


@torch.no_grad()
def test_crossed_writer_is_blind_to_all_payloads_and_shares_future(tok):
    model, _, options = runner._load("tiny", "cpu", torch.float32)
    model.resize_token_embeddings(tok.vocab_size, mean_resizing=False)
    reader = runner.RopeAdapter(model, "oracle_evidence", **options).eval()
    quartet = runner.make_crossed_quartet(tok, 512, "dev", 81, 0, page_size=32, local_window=64)
    host, writers = runner._prefill_crossed(reader, tok, quartet)
    assert writers.shape == (4, 512, model.config.hidden_size)
    non_directive = torch.ones(512, dtype=torch.bool)
    for entity, page in enumerate(quartet.directive_pages):
        sl = slice(page * 32, (page + 1) * 32)
        non_directive[sl] = False
        chunk = writers[:, sl].contiguous().view(torch.uint8)
        assert not torch.equal(chunk[0], chunk[entity + 1])
        assert torch.equal(chunk[0], chunk[2 - entity])
        assert torch.equal(chunk[3], chunk[entity + 1])
    common = writers[:, non_directive].contiguous().view(torch.uint8)
    assert torch.equal(common, common[:1].expand_as(common))

    # Rotate all nine codes, including the decoys, while preserving placement.
    positions = quartet.payload_positions
    ids = quartet.worlds[0].prefix_ids
    rotated = {p: ids[q:q+4] for p, q in zip(positions, positions[1:] + positions[:1])}
    labels = {p // 32: tok.decode(code) for p, code in rotated.items()}
    worlds = []
    for world in quartet.worlds:
        prefix = list(world.prefix_ids)
        for p, code in rotated.items():
            prefix[p:p+4] = code
        worlds.append(replace(world, prefix_ids=tuple(prefix), answers=tuple(labels[p] for p in world.gold_pages)))
    rebound, masked = runner._prefill_crossed(reader, tok, replace(quartet, worlds=tuple(worlds)))
    assert runner.hash_prefix_kv(host.prefix_kv) != runner.hash_prefix_kv(rebound.prefix_kv)
    assert torch.equal(writers.contiguous().view(torch.uint8), masked.contiguous().view(torch.uint8))


def test_crossed_metrics_pair_each_target_with_the_other_update_fixed():
    hits = [[True] * 3 for _ in range(4)]
    assert runner._crossed_metrics(hits)["crossed_all3_quartet"] == 1
    hits[1][2] = False
    result = runner._crossed_metrics(hits)
    assert result["crossed_both_targets_quartet"] == 1 and result["crossed_all3_quartet"] == 0
    assert result["crossed_p2_unchanged"] == .75
    # P0 misses both worlds for P1=0. P1 misses one of each P0 pair.
    hits[0][0] = hits[1][0] = hits[0][1] = hits[1][1] = False
    result = runner._crossed_metrics(hits)
    assert result["crossed_p0_paired"] == .5 and result["crossed_p1_paired"] == 0
    assert result["crossed_both_targets_quartet"] == 0


def test_namespace_isolation_and_epoch_coverage():
    names = ("cache", "train_order", "copy_reader", "eval_4k", "eval_16k", "crossed", "rebind")
    seeds = {name: runner.namespace_seed(81, name) for name in names}
    assert len(set(seeds.values())) == len(names)
    order = runner.epoch_indices(7, seeds["train_order"])
    epochs = [list(islice(order, 7)) for _ in range(3)]
    assert all(sorted(epoch) == list(range(7)) for epoch in epochs)
    assert epochs[0] != epochs[1]
    assert list(islice(runner.epoch_indices(7, seeds["train_order"]), 21)) == sum(epochs, [])


def test_sparsity_is_charged_once_per_world(device):
    target = torch.randn(2, 6, device=device)
    unrelated = torch.randn_like(target)
    gates = torch.rand(2, 7, device=device, requires_grad=True)
    item = SimpleNamespace(gold=(1, 4), unrelated=2)
    expected = -(.5 * target.log_softmax(-1)[[0, 1], [1, 4]] + .5 * unrelated.log_softmax(-1)[:, 2]).mean()
    for arm in ARMS:
        loss, ce = runner._objective(target, unrelated, gates, item, arm, .3)
        torch.testing.assert_close(ce, expected)
        if arm == "c0_static":
            torch.testing.assert_close(loss, expected)
        else:
            torch.testing.assert_close(loss, expected + .3 * gates.mean())
            grad, = torch.autograd.grad(loss, gates)
            torch.testing.assert_close(grad, torch.full_like(gates, .3 / gates.numel()))


def _training_example():
    return runner._Features(torch.randn(1, 10, 8), torch.randn(1, 12, 8), torch.randn(1, 2, 8),
                            (torch.randn(1, 4, 8), torch.randn(1, 4, 8)), 4, (1, 2), 3)


@pytest.mark.parametrize("steps,expected", [(0, [.03] * 4), (3, [.01, .02, .03, .03])])
def test_sparsity_warmup_per_optimizer_step(monkeypatch, steps, expected):
    args = runner._arguments(["--out-json", "tiny.json", "--steps", "4", "--batch-size", "2",
                              "--lambda-sparse", ".03", "--sparse-warmup-steps", str(steps)])
    weights = []
    objective = runner._objective

    def capture(*inputs):
        weights.append(inputs[-1])
        return objective(*inputs)

    monkeypatch.setattr(runner, "_objective", capture)
    router = nr.NoPEPageRouter(8, d_state=4, arm="a4_innov")
    record, _ = runner._train(args, router, [_training_example()], [_training_example()], 2, 81)
    assert weights == pytest.approx([w for w in expected for _ in range(args.batch_size)])
    assert [row["lambda_sparse"] for row in record["train"]] == pytest.approx(expected)


def test_presentation_order_hash_tracks_actual_draws():
    args = SimpleNamespace(steps=4, batch_size=2, lr=.001, lambda_sparse=.03, sparse_warmup_steps=250)

    def train(seed):
        draws = []

        class Cache(list):
            def __getitem__(self, index):
                draws.append((len(draws) // args.batch_size + 1, index))
                return super().__getitem__(index)

        cache = Cache(_training_example() for _ in range(5))
        router = nr.NoPEPageRouter(8, d_state=4, arm="c0_static")
        record, _ = runner._train(args, router, cache, [_training_example()], 2, seed)
        assert len(draws) == args.batch_size * args.steps
        canonical = json.dumps(draws, separators=(",", ":")).encode()
        assert record["presentation_order_sha256"] == hashlib.sha256(canonical).hexdigest()
        return record["presentation_order_sha256"]

    assert train(81) == train(81) != train(82)


def test_validation_ce_and_per_world_preservation(monkeypatch):
    def forward(router, item, size):
        target = torch.tensor([[.9, .1], [.2, .8]]).log()
        p = item.rev_probability
        unrelated = torch.tensor([[.25, .75], [1 - p, p]]).log()
        return target, unrelated, None

    monkeypatch.setattr(runner, "_forward", forward)
    val = [SimpleNamespace(gold=(0, 1), unrelated=1, rev_probability=p)
           for p in (.6, .6, .3, .3, .3)]
    result = runner._validate(torch.nn.Identity(), val, 2)
    target = -(math.log(.9) + math.log(.8)) / 2
    unrelated = -(5 * math.log(.75) + 2 * math.log(.6) + 3 * math.log(.3)) / 10
    assert result["val_target_ce"] == pytest.approx(target)
    assert result["val_unrelated_ce"] == pytest.approx(unrelated)
    assert result["val_ce"] == pytest.approx((target + unrelated) / 2)
    assert result["val_target_paired"] == result["val_unrelated_ctrl"] == 1.
    assert result["val_unrelated_rev"] == result["val_joint4"] == .4
    assert result["val_unrelated"] == .7


def test_validation_schedule_and_moving_ce():
    router = nr.NoPEPageRouter(8, d_state=4, arm="c0_static")
    args = SimpleNamespace(steps=251, batch_size=1, lr=.001, lambda_sparse=.03, sparse_warmup_steps=250)
    cache = [_training_example() for _ in range(3)]
    record, best = runner._train(args, router, cache, [_training_example()], 2, 81)
    assert [row["step"] for row in record["validation"]] == [250, 251]
    for row in record["validation"]:
        assert row["val_ce"] == .5 * (row["val_target_ce"] + row["val_unrelated_ce"])
        assert row["val_unrelated"] == .5 * (row["val_unrelated_ctrl"] + row["val_unrelated_rev"])
    assert record["final"]["step"] == args.steps
    assert record["final"]["sha256"] == runner._weights_sha(router)
    router.load_state_dict(best)
    assert record["best_val_joint4"]["sha256"] == runner._weights_sha(router)
    assert record["cache_usage_min"] == 83 and record["cache_usage_max"] == 84
    assert record["ma100_ce"] == pytest.approx(sum(x["ce"] for x in record["train"][-100:]) / 100)


@pytest.mark.parametrize("first_joint,expected_step", [(0., 251), (.5, 250)])
def test_best_val_prefers_joint4_then_lower_ce(monkeypatch, first_joint, expected_step):
    results = iter([dict(val_joint4=first_joint, val_ce=2.785), dict(val_joint4=0., val_ce=1.646)])
    monkeypatch.setattr(runner, "_validate", lambda *_: next(results))
    args = runner._arguments(["--out-json", "tiny.json", "--steps", "251"])
    router = nr.NoPEPageRouter(8, d_state=4, arm="c0_static")
    record, best = runner._train(args, router, [_training_example()], [], 2, 81)
    assert record["best_val_joint4"]["step"] == expected_step
    assert record["validation"][0]["sha256"] != record["final"]["sha256"]
    router.load_state_dict(best)
    assert runner._weights_sha(router) == record["best_val_joint4"]["sha256"]


def test_prefix_audit_and_exclusions_fail_closed():
    k = torch.zeros(1, 1, 8, 4)
    host = runner.Prefix(((k, k.clone()),), torch.zeros(1, 8, 16), torch.tensor([[8]]))
    with pytest.raises(AssertionError):
        with runner._audit(host):
            k[0, 0, 0, 0] = 1
    reader = SimpleNamespace(page_size=2, local_window=2, top_k=1, arm="oracle_evidence")
    with pytest.raises(AssertionError):
        runner._access(reader, host, 2, (2,))


def test_legacy_protocol_preserves_original_pair_and_question(tok):
    reader = SimpleNamespace(page_size=32, local_window=64)
    original = bench.TinyTokenizer()
    assert bench._filler_bank(original) == bench._filler_bank(tok)
    for split in ("train", "dev", "test"):
        pair = runner._pair(SimpleNamespace(protocol="legacy"), reader, tok, 512, split, 81, 10)
        assert pair == bench.make_pair(original, 512, split, 81, index=10, page_size=32, local_window=64)
    world = pair.control_doc
    assert runner._question(tok, world) == world.question_ids
    prompt = tok.decode(runner._question(tok, world, prompt=True))
    assert prompt == world.question.replace(" Code: ", " " + runner._COPY_INSTRUCTION + " Code: ")


def test_oracle_histogram_categories_are_exclusive():
    archive = {"1234", "2345", "3456"}
    errors = ["1234", "2345", "3456", "34x6", "0008"]
    assert [runner._error_category(code, "2345", archive) for code in errors] == [
        "1234", "stale_code", "other_archive_code", "non_4_digit", "other",
    ]


def test_legacy_prompt_reader_and_controlled_ablations(monkeypatch):
    monkeypatch.setattr(Path, "write_text", lambda self, data, **kw: len(data))
    report = runner.main(["--model-path", "tiny", "--protocol", "legacy", "--reader-mode", "prompt",
                          "--arms", "a4_wy", "--normalize-read", "--no-tie-addr", "--score-mode", "amax",
                          "--n-cache", "1", "--split", "test", "--out-json", "legacy.json",
                          "--no-key-latch", "--init-bias", "-4.5", "--sparse-warmup-steps", "0"])
    assert report["manifests"] == runner.build_legacy_manifests(bench.TinyTokenizer())
    assert report["settings"]["key_latch"] is False
    assert report["settings"]["sparse_warmup_steps"] == 0
    assert report["settings"]["init_bias"] == -4.5
    assert not any(k.startswith("latch_") for k in report["arms"]["a4_wy"]["eval"])
    assert not report["copy_reader_losses"]
    assert report["arms"]["a4_wy"]["param_count"]["arm_extra"] == 64 * 64
    assert report["arms"]["a4_wy"]["eval"]["copy_gen_pred_exchange_rate"] == 1


def test_joint_exchange_genuine_redirect_and_conditional_retention():
    metrics = runner._paired_metrics([5, 7], [5, 5], [7, 5], [11, 3], [5, 7], [11, 11])
    assert metrics["paired"] == 1 and metrics["unrelated"] == .5 and metrics["joint4"] == 0
    assert metrics["pred_exchange_rate"] == metrics["genuine_donor_redirect"] == 1
    static = runner._paired_metrics([5, 5], [5, 5], [5, 5], [11, 11], [5, 7], [11, 11])
    assert static["pred_exchange_rate"] == 1 and static["genuine_donor_redirect"] == 0
    assert static["informative_pairs"] == 0 and static["pred_exchange_rate_informative"] is None
    with pytest.raises(AssertionError):
        runner._paired_metrics([5, 7], [5, 5], [7, 7], [11, 3], [5, 7], [11, 11])
    assert runner._retention([True, False, True], [True, True, False]) == .5
    assert runner._retention([False], [True]) is None


def test_informative_exchange_and_asymmetric_unrelated_preservation():
    counts = {"route": 0, "frozen_gen": 2, "copy_gen": 5}
    rows = []
    for i in range(5):
        metrics = {}
        for endpoint, count in counts.items():
            nat = [5, 7] if i < count else [5, 5]
            unrel = [11, 11] if i < 2 else [11, 3]
            pair = runner._paired_metrics(nat, [5, 5], nat[::-1], unrel, [5, 7], [11, 11])
            metrics.update({f"{endpoint}_{key}": value for key, value in pair.items()})
            if endpoint != "route":
                for mode in ("fixed_page", "rerouted"):
                    metrics[f"{endpoint}_{mode}_rebind_paired"] = 0.
        rows.append(dict(metrics=metrics, m_U_cuts={}, seq_len=4096))
    summary = runner._summarize(rows)
    for endpoint, count in counts.items():
        assert summary[f"{endpoint}_pred_exchange_rate"] == 1.
        assert summary[f"{endpoint}_informative_pairs"] == count
        assert summary[f"{endpoint}_pred_exchange_rate_informative"] == (1. if count else None)
        assert summary[f"{endpoint}_unrelated_ctrl"] == 1.
        assert summary[f"{endpoint}_unrelated_rev"] == .4
        assert summary[f"{endpoint}_unrelated"] == .7


def test_reporting_panels_share_reader_and_both_checkpoints(monkeypatch):
    argv = ["--out-json", "tiny.json", "--eval-legacy", "--crossed-eval",
            "--crossed-pairs", "3", "--eval-16k-pairs", "2"]
    args = runner._arguments(argv)
    assert args.crossed_16k_pairs == 2
    assert runner._arguments(argv + ["--crossed-16k-pairs", "1"]).crossed_16k_pairs == 1
    seeds = {ns: runner.namespace_seed(args.seed, ns) for ns in runner._NAMESPACES}
    copy = object()
    routers = {("query_blind", k): torch.nn.Linear(2, 2) for k in ("final", "best")}
    record = dict(train_sec=1., final=dict(sha256=runner._weights_sha(routers["query_blind", "final"])),
                  best_val_joint4=dict(sha256=runner._weights_sha(routers["query_blind", "best"])))
    report = dict(arms={"query_blind": record})

    # Test panel selection without allocating 16K attention matrices in the CPU suite.
    def panel(config, reader, decoder, tok, models, seed, length, count, examples):
        assert decoder is copy and models is routers
        return {key: dict(protocol=config.protocol, seq_len=length, count=count,
                          seed=seed, eval_sec=.25) for key in models}

    monkeypatch.setattr(runner, "_evaluate", panel)
    monkeypatch.setattr(runner, "_crossed", panel)
    runner._eval_panels(args, None, copy, None, routers, seeds, report, [])
    assert args.protocol == "exchangeable"
    for prefix, checkpoint in (("", "final"), ("best_", "best_val_joint4")):
        for name in ("eval", "eval_4k_legacy", "eval_16k", "crossed", "eval_16k_crossed"):
            assert record[prefix + name]["checkpoint_sha256"] == record[checkpoint]["sha256"]
        assert record[prefix + "eval"]["protocol"] == "exchangeable"
        legacy = record[prefix + "eval_4k_legacy"]
        assert legacy["protocol"] == "legacy" and legacy["seq_len"] == 4096
        crossed = record[prefix + "eval_16k_crossed"]
        assert crossed["seq_len"] == 16384 and crossed["count"] == 2
        assert crossed["seed"] != record[prefix + "crossed"]["seed"]
    assert record["eval_4k_sec"] == record["eval_16k_sec"] == record["eval_legacy_sec"] == .5
    assert record["eval_crossed_sec"] == 1. and record["total_arm_sec"] == 3.5


def test_offline_all_arm_ledger(monkeypatch):
    # Exercise both serializers without writing a run into the working tree.
    outputs = {}

    def capture(path, data, **kwargs):
        outputs[path.name] = data
        return len(data)

    monkeypatch.setattr(Path, "write_text", capture)
    runner.main(["--model-path", "tiny", "--seq-len", "512", "--n-cache", "2", "--steps", "1",
                 "--copy-steps", "1", "--eval-pairs", "1", "--val-pairs", "1", "--protocol", "exchangeable",
                 "--check-prompt-oracle", "--crossed-eval", "--arms", ",".join(ARMS), "--out-json", "tiny.json"])
    report = json.loads(outputs["tiny.json"])
    rows = [json.loads(line) for line in outputs["tiny_examples.jsonl"].splitlines()]
    assert report["example_count"] == len(rows) == 2 + 2 * len(ARMS)
    assert report["examples_sha256"] == hashlib.sha256(outputs["tiny_examples.jsonl"].encode()).hexdigest()
    assert len({row["prefix_sha256"] for row in rows if row["kind"] == "pair"}) == 1
    assert report["prefix_kv_immutable"] is True
    assert re.fullmatch(r"[0-9a-f]{64}", report["cache_sha256"])
    assert re.fullmatch(r"[0-9a-f]{64}", report["copy_reader_sha256"])
    assert report["cache_sha256"] != report["validation_sha256"]
    assert not report["settings"]["eval_legacy"]
    assert report["settings"]["key_latch"] is True
    assert report["settings"]["sparse_warmup_steps"] == 250
    assert report["settings"]["init_bias"] == -3.
    assert report["crossed_isolation_granularity"] == "page_granular_outside_excluded_directive_pages"
    assert re.fullmatch(r"[0-9a-f]{64}", report["presentation_order_sha256"])
    assert set(report["arms"]) == set(ARMS)
    assert len({row["shared_init_sha256"] for row in report["arms"].values()}) == 1
    for prompt in ("original", "neutral"):
        stats = report["prompt_oracle"][prompt]
        assert sum(stats["error_histogram"].values()) == 4 - stats["ctrl"] - stats["rev"] - 2 * stats["unrelated"]
    for arm, record in report["arms"].items():
        assert record["presentation_order_sha256"] == report["presentation_order_sha256"]
        assert record["train_sec"] > 0 and record["eval_4k_sec"] > 0 and record["eval_crossed_sec"] > 0
        assert record["eval_legacy_sec"] == record["eval_16k_sec"] == 0.
        assert "eval_4k_legacy" not in record and "eval_16k_crossed" not in record
        assert record["total_arm_sec"] == pytest.approx(
            record["train_sec"] + record["eval_4k_sec"] + record["eval_crossed_sec"])
        assert record["cache_usage_max"] == 1 and record["cache_distinct_count"] == 1
        assert record["cache_usage_min"] == 0
        assert record["final"] and record["best_val_joint4"]
        weight = 0. if arm == "c0_static" else .01 / 250
        assert record["train"][0]["lambda_sparse"] == pytest.approx(weight)
        metrics = record["eval"]
        assert metrics["prefix_kv_immutable"] is True
        assert set(metrics["cuts"]) == {"M_I", "M_B", "M_D", "M_F"}
        assert metrics["cuts"]["M_F"]["accuracy"] == metrics["route_unrelated"]
        for prefix in ("route", "copy_gen", "frozen_gen"):
            assert metrics[f"{prefix}_pred_exchange_rate"] == 1
            count = metrics[f"{prefix}_informative_pairs"]
            assert count == metrics[f"{prefix}_pred_flips"]  # one pair
            assert metrics[f"{prefix}_pred_exchange_rate_informative"] == (1. if count else None)
            assert metrics[f"{prefix}_unrelated"] == .5 * (
                metrics[f"{prefix}_unrelated_ctrl"] + metrics[f"{prefix}_unrelated_rev"])
            if arm == "c0_static":
                assert metrics[f"{prefix}_genuine_donor_redirect"] == 0
        if arm == "query_blind":
            assert record["crossed"]["crossed_both_targets_quartet"] == 0
        examples = [row for row in rows if row["kind"] == "pair" and row["arm"] == arm]
        assert len(examples) == 1
        assert {"gold_pages", "p_nat", "p_zero", "p_swap", "p_unrel", "gen_nat", "gen_swap",
                "gen_fresh_fixed", "gen_fresh_rerouted", "m_U_cuts"} <= examples[0].keys()
        pair = examples[0]
        for key in ("latch_project", "latch_vault", "latch_init_page", "latch_directive", "latch_post_filler"):
            if arm == "c0_static":
                assert key not in metrics
            else:
                assert 0 < metrics[key] == pair["metrics"][key] < 1
        assert pair["p_swap"] == pair["p_nat"][::-1]
        assert pair["prefix_sha256"] != pair["fresh_prefix_sha256"]
        assert set(pair["answers"]).isdisjoint(pair["fresh_answers"])
        for endpoint in ("copy", "frozen"):
            assert pair["gen_swap"][endpoint] == pair["gen_nat"][endpoint][::-1]
            for mode in ("fixed_page", "rerouted"):
                key = f"{endpoint}_gen_{mode}_rebind"
                expected = metrics[key + "_paired"] if metrics[endpoint + "_gen_paired"] else None
                assert metrics[key + "_retain"] == expected
