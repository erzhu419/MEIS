"""End-to-end MEIS v3 execution, interventions and Wild Card B certificates."""

from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from hegelkv.baselines import build_b0_flat, build_b1_symtree
from hegelkv.executor import HegelKVExecutor
from hegelkv.interface import (
    REQUIRED_PEAK_KEYS,
    REQUIRED_TOTAL_KEYS,
    ROLES,
    EdgeBank,
    FrozenStreams,
    Kind,
)
from hegelkv.reopen import certify_or_reopen, update_upper_bound
from hegelkv.testing import make_dummy_public_batch, make_tiny_config


def _build_reopening(cfg):
    return HegelKVExecutor(cfg, allow_early_stop=True, use_reopen=True)


BUILDERS = [build_b0_flat, build_b1_symtree, _build_reopening]


@pytest.mark.parametrize("build", BUILDERS)
def test_forward_backward(build):
    torch.manual_seed(12)
    cfg = make_tiny_config()
    batch = make_dummy_public_batch(cfg, batch_size=2, seq_len=128, n_queries=4)
    model = build(cfg).train()
    out = model(batch, return_trace=True)
    out.check_shapes(batch, cfg)
    assert torch.isfinite(out.logits).all() and torch.isfinite(out.aux_loss)
    assert out.event_logits is not None and torch.isfinite(out.event_logits).all()
    assert out.route is not None and out.route.scores.requires_grad
    assert torch.isfinite(out.route.scores[out.route.valid]).all()
    assert not (out.route.chosen & ~out.route.valid).any()
    assert out.route.cost.size(-1) == batch.budget.size(-1)
    tel = out.telemetry
    for mapping, required in ((tel.totals, REQUIRED_TOTAL_KEYS), (tel.peaks, REQUIRED_PEAK_KEYS)):
        for key in required:
            x = mapping[key]
            assert x.shape == () and x.device == batch.cut.device and x.dtype == torch.int64, key
            assert x >= 0, key
    assert tel.totals["queries"] == batch.valid.sum()
    assert tel.peaks["joint_local"] == cfg.local_window

    # The answer loss itself must reach every role through hard path decisions.
    logits = out.logits.flatten(0, -2)
    F.cross_entropy(logits, torch.arange(logits.size(0)) % cfg.n_classes).backward()
    for name, param in model.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), name
    for role in ROLES:
        params = getattr(model, role).parameters()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in params), role


@pytest.mark.parametrize("build, widths", [(build_b0_flat, [16]), (build_b1_symtree, [4, 8])])
def test_directory_work(build, widths):
    cfg = make_tiny_config(beam=2, n_slots=1, n_classes=61)
    batch = make_dummy_public_batch(cfg, batch_size=1, seq_len=256, n_queries=1)
    batch = replace(batch, cut=torch.tensor([[256]]), archive_end=torch.tensor([256]),
                    budget=torch.full_like(batch.budget, 1024))
    out = build(cfg).eval()(batch, return_trace=True)
    out.check_shapes(batch, cfg)
    trace = out.route
    assert trace.valid.sum(-1).flatten().tolist() == widths
    assert not ((trace.kind == Kind.STOP) & trace.valid).any()
    assert ((trace.kind == Kind.LEAF) & trace.chosen).sum() == 1
    totals, peaks = out.telemetry.totals, out.telemetry.peaks
    assert totals["node_scores"] == sum(widths) and totals["edge_scores"] == 0
    assert totals["terminal_count"] == 1
    assert totals["terminal_depth_sum"] == len(widths)
    assert totals["terminal_depth_sq_sum"] == len(widths) ** 2
    assert peaks["joint_route"] == max(widths) and peaks["steps"] == len(widths)
    assert peaks["joint_remote"] == cfg.page


@pytest.mark.parametrize("build", BUILDERS)
def test_exclusive_cut_inside_page(build):
    torch.manual_seed(21)
    cfg = make_tiny_config()
    model = build(cfg).eval()
    batch = make_dummy_public_batch(cfg)
    # A partial third page, different query orders and complete future siblings.
    cut = torch.tensor([[99, 35, 128, 64], [35, 128, 35, 77]])
    batch = replace(batch, cut=cut, archive_end=torch.tensor([127, 112]))
    tokens = batch.tokens.clone()
    start = int(cut.min())
    tokens[:, start:] = (tokens[:, start:] + 1) % cfg.vocab_size
    before = model(batch)
    after = model(replace(batch, tokens=tokens))
    early = cut == start
    torch.testing.assert_close(before.logits[early], after.logits[early], atol=0, rtol=0)


def test_native_payload_rebinding_is_private():
    torch.manual_seed(31)
    cfg = make_tiny_config(vocab_size=512, n_classes=256)
    model = build_b1_symtree(cfg).eval()
    batch = make_dummy_public_batch(cfg, batch_size=1, n_queries=1)
    # Native v2 records hold four bytes in slots 4..7 of each micro-page.
    tokens = batch.tokens % 256
    pages = tokens[:, :64].view(1, 4, cfg.page)
    pages[..., 4:8] = torch.arange(256, 272).view(1, 4, 4)
    batch = replace(batch, tokens=tokens, cut=torch.tensor([[128]]))
    rebound = tokens.clone()
    rebound[:, :64].view(1, 4, cfg.page)[..., 4:8] += 100
    before = model(batch, return_trace=True, return_snapshot=True)
    after = model(replace(batch, tokens=rebound), return_trace=True, return_snapshot=True)
    assert torch.equal(before.event_logits, after.event_logits)
    for name, field in before.state_snapshot.memory.items():
        assert torch.equal(field, after.state_snapshot.memory[name]), name
    assert torch.equal(before.route.scores, after.route.scores)
    assert torch.equal(before.route.chosen, after.route.chosen)
    assert not torch.equal(before.logits, after.logits)


def test_interchange_holds_host_request_fixed():
    torch.manual_seed(42)
    cfg = make_tiny_config()
    model = build_b1_symtree(cfg).eval()
    host = make_dummy_public_batch(cfg, seed=8)
    donor = make_dummy_public_batch(cfg, seed=9)
    original = {k: v.clone() for k, v in vars(host).items() if isinstance(v, torch.Tensor)}
    ref = model(host, return_snapshot=True)
    donor_state = model(donor, return_snapshot=True).state_snapshot
    assert donor_state.cut.data_ptr() != donor.cut.data_ptr()
    assert all(not t.requires_grad for t in donor_state.memory.values())
    expected = model(host, state_override=donor_state)
    results = model.compute_interchange(host, donor, mode="identity")
    torch.testing.assert_close(results["logits"], ref.logits, atol=1e-5, rtol=0)
    torch.testing.assert_close(results["host"], ref.logits)
    torch.testing.assert_close(results["state"], expected.logits)
    for mode in ("state", "kv", "state+kv", "edge", "zero", "sham"):
        actual = model.compute_interchange(host, donor, mode=mode)["logits"]
        assert actual.shape == ref.logits.shape and torch.isfinite(actual).all()
        if mode == "edge":  # B1 has no lateral edges.
            torch.testing.assert_close(actual, ref.logits)
        elif mode == "zero":
            zeros = {k: torch.zeros_like(v) for k, v in ref.state_snapshot.memory.items()}
            cleared = replace(ref.state_snapshot, memory=zeros)
            torch.testing.assert_close(actual, model(host, state_override=cleared).logits)
            assert not torch.allclose(actual, results["state"])
        elif mode != "sham":
            torch.testing.assert_close(actual, results[mode])
    for name, value in original.items():
        assert torch.equal(value, getattr(host, name)), name


@pytest.mark.parametrize("build", BUILDERS)
def test_empty_archive_fallback(build):
    cfg = make_tiny_config()
    batch = make_dummy_public_batch(cfg, seq_len=7, n_queries=2)
    batch = replace(batch, cut=torch.tensor([[0, 7], [5, 0]]), archive_end=torch.tensor([7, 0]))
    out = build(cfg)(batch, return_trace=True)
    out.check_shapes(batch, cfg)
    assert torch.isfinite(out.logits).all() and torch.isfinite(out.aux_loss)
    fallback = out.route.valid & out.route.chosen & (out.route.kind == Kind.FALLBACK)
    assert fallback.any(dim=(-2, -1)).all()
    assert out.telemetry.peaks["joint_remote"] == 0
    assert out.telemetry.peaks["joint_local"] == 7


def test_frozen_streams_and_exclusions():
    torch.manual_seed(11)
    cfg = make_tiny_config(page=64, n_slots=1, n_classes=61)
    model = build_b1_symtree(cfg).eval()
    batch = make_dummy_public_batch(cfg, seq_len=256, n_queries=2)
    frozen = FrozenStreams(
        writer=torch.randn(2, 256, 24),
        neutral_address=torch.randn(2, 128, 24),
        questions=torch.randn(2, 2, 3, 24),
        question_valid=torch.tensor([[[True, True, False], [True, False, False]]] * 2),
        excluded=torch.tensor([[True, False], [True, True]]),
    )
    batch = replace(batch, tokens=None, frozen=frozen)
    out = model(batch, return_trace=True)
    out.check_shapes(batch, cfg)
    assert torch.isfinite(out.logits).all()
    chosen = out.route.chosen
    assert ((out.route.kind[0] == Kind.LEAF) & chosen[0]).any(dim=(-2, -1)).all()
    assert ((out.route.kind[1] == Kind.FALLBACK) & chosen[1]).any(dim=(-2, -1)).all()
    questions = frozen.questions.masked_fill(~frozen.question_valid[..., None], 1000)
    replay = model(replace(batch, frozen=replace(frozen, questions=questions)))
    torch.testing.assert_close(replay.logits, out.logits)


@pytest.mark.parametrize("block", [1, 16, 64])
def test_rival_bound_and_exact_winner(block):
    generator = torch.Generator().manual_seed(13 + block)
    scale, tau = 6.0, 0.15
    trials, pages, d = 512, 13, 6

    def sample(*shape):
        return torch.randn(trials, *shape, generator=generator, dtype=torch.float64)

    keys = sample(pages, block, d) * 0.4
    priors = sample(pages) * 0.2
    r_old, dr = sample(d) * 0.3, sample(d) * 0.2

    def dense_score(r):
        logits = (keys * r[:, None, None, :]).sum(-1)
        return scale * tau * torch.logsumexp(logits / tau, dim=-1) + priors

    old, new = dense_score(r_old), dense_score(r_old + dr)
    upper = update_upper_bound(
        old.amax(1), keys.amin((1, 2)), keys.amax((1, 2)), r_old + dr, dr,
        scale=scale, tau=tau, block_size=block, max_prior=priors.amax(1),
    )
    assert torch.isfinite(upper).all()
    assert (new.amax(1) <= upper + 1e-10).all()

    for i in range(trials):
        result = certify_or_reopen(
            keys[i, :, 0] if block == 1 else keys[i], priors[i], r_old[i], dr[i],
            int(old[i].argmax()), scale=scale, tau=tau,
        )
        assert result["certified"] ^ result["exact_fallback"]
        assert 0 <= result["reopened_count"] <= 4
        assert result["winner_idx"] == new[i].argmax()
        if result["certified"]:
            assert result["winner_score"] > result["max_rival_ub"]
        else:
            assert result["scored_count"] >= pages + 1
        torch.testing.assert_close(result["winner_score"], new[i].max())


def test_strict_certificate_and_tied_fallback():
    keys = torch.zeros(16, 3)
    priors = torch.zeros(16)
    r = torch.ones(3)
    tied = certify_or_reopen(keys, priors, r, -r, 0, scale=1.0, max_reopen_steps=0)
    assert not tied["certified"] and tied["exact_fallback"]
    assert tied["reopened_count"] == 0 and tied["scored_count"] >= len(keys)
    priors[0] = 1.0
    certain = certify_or_reopen(keys, priors, r, -r, 0, scale=1.0, max_reopen_steps=0)
    assert certain["certified"] and not certain["exact_fallback"]
    assert certain["reopened_count"] == 0 and certain["scored_count"] == 1


def test_causal_events_and_truncated_replay():
    torch.manual_seed(193)
    cfg = make_tiny_config()
    model = build_b1_symtree(cfg).eval()
    batch = make_dummy_public_batch(cfg, batch_size=1, seq_len=128)
    tokens = batch.tokens % 100
    # Two public writes inside one page, separated by a request.
    tokens[:, 64:73] = torch.tensor([6, 55, 136, 8, 55, 9, 6, 55, 132])
    cut = torch.tensor([[73, 67, 66, 128]])
    batch = replace(batch, tokens=tokens, cut=cut)
    ref = model(batch, return_snapshot=True)
    assert ref.event_pos[0, :6].tolist() == [15, 31, 47, 63, 66, 72]
    assert ref.state_snapshot.versions[0, :3].tolist() == [6, 5, 4]
    # The suffix changes the *number* of compacted events as well as tokens.
    later = tokens.clone()
    later[:, 67:] = 130
    changed = model(replace(batch, tokens=later), return_snapshot=True)
    assert torch.equal(ref.logits[:, 1:3], changed.logits[:, 1:3])
    for name, value in ref.state_snapshot.memory.items():
        assert torch.equal(value[1:3], changed.state_snapshot.memory[name][1:3])

    for j in range(3):
        length = int(cut[0, j])
        short = replace(batch, tokens=tokens[:, :length], cut=cut[:, j:j + 1],
                        valid=batch.valid[:, j:j + 1], goal_id=batch.goal_id[:, j:j + 1],
                        preference=batch.preference[:, j:j + 1], group_id=batch.group_id[:, j:j + 1])
        replay = model(short)
        torch.testing.assert_close(ref.logits[:, j:j + 1], replay.logits, atol=1e-6, rtol=1e-6)


def test_chunked_delta_matches_ordered_plugin_scan():
    torch.manual_seed(100)
    cfg = make_tiny_config(shells=1, state_dim=9)
    model = build_b0_flat(cfg)
    # Force the generic hook loop without changing the gate function.
    class OrderedTrigger(torch.nn.Module):
        def __init__(self, trigger):
            super().__init__()
            self.inner = trigger

        def init_state(self, batch_size, device, dtype):
            return self.inner.init_state(batch_size, device, dtype)

        def trigger(self, k, v, ctx, state, probes):
            assert probes.shape == (k.size(0), 4, cfg.state_dim)
            assert "memory.slow" in state
            return self.inner.trigger(k, v, ctx, state, probes)

    batch = make_dummy_public_batch(cfg, seq_len=1152, n_queries=6)
    cuts = torch.tensor([[0, 16, 511, 512, 528, 1152], [1152, 1024, 300, 64, 1, 0]])
    batch = replace(batch, archive_end=torch.full((2,), 1152), cut=cuts)
    fast = model(batch, return_snapshot=True)
    model.trigger = OrderedTrigger(model.trigger)
    ordered = model(batch, return_snapshot=True)
    for name, value in fast.state_snapshot.memory.items():
        torch.testing.assert_close(value, ordered.state_snapshot.memory[name], rtol=2e-5, atol=1e-6)
    torch.testing.assert_close(fast.logits, ordered.logits, rtol=2e-5, atol=1e-6)
    ordered.logits.square().mean().backward()
    assert model.trigger.inner.project.weight.grad.abs().sum() > 0


def test_score_bias_once_and_all_masked_plugin(monkeypatch):
    cfg = make_tiny_config()
    model = build_b0_flat(cfg)
    batch = make_dummy_public_batch(cfg, batch_size=1, n_queries=1)
    batch = replace(batch, cut=torch.tensor([[128]]))
    propose = model.topology.propose
    bias = torch.tensor([[0.25, -0.125, 0.75, 0.5]], requires_grad=True)

    def biased(*args):
        return replace(propose(*args), score_bias=bias)

    monkeypatch.setattr(model.topology, "propose", biased)
    with torch.no_grad():
        model.geometry.q_proj.weight.zero_()
    out = model(batch, return_trace=True)
    assert torch.equal(out.route.scores[0, 0], bias)
    assert out.route.chosen[0, 0, 0, 2]
    out.logits.square().sum().backward()
    assert bias.grad.abs().sum() > 0 and torch.isfinite(bias.grad).all()

    def masked(*args):
        slate = biased(*args)
        return replace(slate, valid=torch.zeros_like(slate.valid))

    monkeypatch.setattr(model.topology, "propose", masked)
    out = model(batch, return_trace=True)
    assert out.route.kind[out.route.chosen].tolist() == [Kind.FALLBACK]
    assert torch.isfinite(out.logits).all()
    assert out.telemetry.peaks["joint_remote"] == 0


def test_budget_group_is_local_to_row_and_cut():
    cfg = make_tiny_config()
    batch = make_dummy_public_batch(cfg, resource_dims=3)
    cut = torch.tensor([[128, 128, 64, 0], [128, 128, 64, 0]])
    batch = replace(batch, cut=cut, budget=torch.ones_like(batch.budget), valid=cut > 0)
    out = build_b0_flat(cfg)(batch, return_trace=True)
    route = out.route
    read = (route.chosen & (route.kind == Kind.LEAF)).sum((-1, -2))
    assert (read[:, :2].sum(1) == 1).all() and (read[:, 2] == 1).all()
    assert not route.valid[:, -1].any()
    assert out.telemetry.totals["queries"] == 6
    assert out.telemetry.totals["terminal_count"] == 6
    assert out.telemetry.totals["token_reads"] == 4 * cfg.page + 6 * cfg.local_window


def test_forced_stop_is_public_only():
    cfg = make_tiny_config()
    model = HegelKVExecutor(cfg)
    with torch.no_grad():
        model.topology.stop.bias.fill_(100)
    batch = make_dummy_public_batch(cfg)
    out = model(batch, return_trace=True)
    assert out.telemetry.totals["stops"] == batch.valid.sum()
    assert out.telemetry.peaks["joint_remote"] == 0
    assert (out.route.kind[out.route.chosen] == Kind.STOP).all()
    assert torch.count_nonzero(out.logits[:, :, 1:]) == 0


def test_private_nibble_kv_interchange_keeps_host_query():
    torch.manual_seed(0)
    cfg = make_tiny_config()
    model = build_b0_flat(cfg).eval()
    batch = make_dummy_public_batch(cfg, batch_size=1, n_queries=1)
    tokens = batch.tokens % 128
    tokens[:, :64].view(1, 4, 16)[..., 4:12] = torch.arange(192, 200)
    host = replace(batch, tokens=tokens, cut=torch.tensor([[128]]))
    rebound = tokens.clone()
    rebound[:, :64].view(1, 4, 16)[..., 4:12] += 16
    expected = model(replace(host, tokens=rebound))
    donor_tokens = rebound.clone()
    donor_tokens[:, 64:] = 0
    donor = replace(host, tokens=donor_tokens, goal_id=torch.ones_like(host.goal_id))
    crossed = model.compute_interchange(host, donor, mode="kv")
    torch.testing.assert_close(crossed["kv"], expected.logits)
    assert not torch.allclose(crossed["kv"], crossed["host"])
    assert not torch.allclose(crossed["kv"], model(donor).logits)
    with pytest.raises(ValueError, match="unalignable"):
        model.compute_interchange(host, replace(donor, cut=donor.cut - 1))


def test_reopening_matches_flat_winner_at_4096():
    torch.manual_seed(215)
    cfg = make_tiny_config(beam=1)
    flat, tree = build_b0_flat(cfg), build_b1_symtree(cfg)
    tree.load_state_dict(flat.state_dict())
    tree.use_reopen = True
    batch = make_dummy_public_batch(cfg, seq_len=4096)
    batch = replace(batch, archive_end=torch.full((2,), 4096))
    expected, actual = (m.eval()(batch, return_trace=True) for m in (flat, tree))
    assert expected.telemetry.peaks["joint_route"] == 256

    def winner(route):
        leaves = route.chosen & (route.kind == Kind.LEAF)
        assert (leaves.sum((-1, -2)) == 1).all()
        return route.ids[leaves]

    assert torch.equal(winner(expected.route), winner(actual.route))
    extra = actual.telemetry.extra
    assert extra["certified"] + extra["exact_fallback"] == batch.valid.sum()
    assert extra["reopened_count"] > 0
    assert actual.telemetry.peaks["steps"] >= 5
    assert actual.telemetry.peaks["joint_remote"] == cfg.page


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_reduced_precision_writer(dtype):
    cfg = make_tiny_config()
    batch = make_dummy_public_batch(cfg)
    model = build_b1_symtree(cfg).to(dtype)
    out = model(batch, return_trace=True)
    assert out.logits.dtype == dtype and torch.isfinite(out.logits).all()
    out.logits.float().square().mean().backward()
    assert torch.isfinite(model.events.weight.grad).all()


def test_edge_only_swap_and_detached_ledger(monkeypatch):
    torch.manual_seed(241)
    cfg = make_tiny_config(beam=1, degree=1)
    model = build_b1_symtree(cfg).eval()
    index, propose = model.topology.index, model.topology.propose

    def with_links(pages, complete):
        bank, _, aux = index(pages, complete)
        node = bank.ids[..., None]
        edges = EdgeBank(
            endpoints=torch.stack((torch.zeros_like(node), node), -1),
            live=node >= 0, version=torch.ones_like(node),
            params={"delta_shift": bank.summary.unsqueeze(2)},
        )
        return bank, edges, aux

    def via_first_page(bank, edges, frontier, q):
        slate = propose(bank, edges, frontier, q)
        row, node = frontier.unbind(1)
        edge = slate.ids == 0
        shift = edges.params["delta_shift"][row, node]
        return replace(
            slate, kinds=torch.where(edge, int(Kind.EDGE), slate.kinds),
            valid=slate.valid & (~edge | edges.live[row, node]),
            score_bias=slate.score_bias + edge * 100,
            edge_params={"delta_shift": shift * edge[..., None]},
        )

    monkeypatch.setattr(model.topology, "index", with_links)
    monkeypatch.setattr(model.topology, "propose", via_first_page)
    host = make_dummy_public_batch(cfg, seed=5)
    donor = make_dummy_public_batch(cfg, seed=6)
    ref = model(host, return_snapshot=True)
    assert ref.telemetry.totals["hops"] == host.valid.sum()
    donor_edges = model(donor, return_snapshot=True).state_snapshot.edges
    assert not donor_edges.params["delta_shift"].requires_grad
    hybrid = replace(ref.state_snapshot, edges=donor_edges)
    expected = model(host, state_override=hybrid, return_snapshot=True)
    actual = model.compute_interchange(host, donor, mode="edge")["logits"]
    torch.testing.assert_close(actual, expected.logits)
    assert not torch.equal(actual, ref.logits)
    donor_edges.params["delta_shift"].zero_()
    assert expected.state_snapshot.edges.params["delta_shift"].abs().sum() > 0
