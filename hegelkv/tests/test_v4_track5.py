"""CPU contracts for the Track 5 state transition, metric and paired evaluation."""

from dataclasses import fields, replace
import json
import math
from pathlib import Path
import subprocess

import pytest
import torch

from hegelkv.v4 import run_track5 as runner
from hegelkv.v4.track5_multihead_metric import (
    ARMS, MultiHeadMetricReMapKV, effective_metric_rank, metric_delta,
)
from remapkv.benchmark import BenchmarkConfig, ROUTE_SCALE, generate_pair_batch
from remapkv.core import mode_w_chunk_sequential_ref, signed_norm


CFG = BenchmarkConfig(seq_len=320, num_pages=16, dim=24)
COND = "global_rule_incompatible_perm"
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def deterministic():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        yield


def _fitted_model(arm, config=CFG):
    """Fit the surface on a separate local task so checks exercise live gates."""
    model = MultiHeadMetricReMapKV(config, arm)
    training = generate_pair_batch(config, 8, "single_alias_flip", seed=42)
    optimizer = torch.optim.SGD(model.admission.parameters(), lr=0.25)
    runner.training_loss(model(training.inputs, training.archive.addresses), training).backward()
    optimizer.step()
    model.zero_grad(set_to_none=True)
    return model.eval()


def test_translation_ceiling_and_constructive_two_head_involution():
    loc, r0, r1, alias = torch.eye(4, dtype=torch.float64)
    scale = ROUTE_SCALE * math.sqrt(loc.numel())
    raw = scale * torch.stack((loc, loc + r1 - r0))
    pages = torch.stack((loc + r0, loc + r1)) / math.sqrt(2)
    gap = pages[1] - pages[0]

    # For ANY common shift u, the desired signed margins sum to the
    # strictly negative constant (raw[0]-raw[1]) @ gap. The u terms cancel.
    assert (raw[0] - raw[1]) @ gap < 0
    single = r0.outer(alias)
    delta = (r1 - single @ alias).outer(alias)
    assert torch.linalg.matrix_rank(delta) == 1
    for strength in (0.0, 0.5, 1.0, 5.0):
        shifted = raw + scale * ((single + strength * delta) @ alias)
        margins = (shifted @ gap) * torch.tensor([1, -1])
        torch.testing.assert_close(margins.sum(), (raw[0] - raw[1]) @ gap)
        assert margins.min() < 0

    # Two elementary writes, one for each semantic direction of the same
    # rebind. The first head also carries the old additive alias binding.
    initial = torch.stack((single, torch.zeros_like(single)))
    keys = torch.stack((r0, r1))
    residual = keys - (initial @ keys.unsqueeze(-1)).squeeze(-1)
    writes = residual.unsqueeze(-1) * keys.unsqueeze(-2)
    eye = torch.eye(4, dtype=raw.dtype)
    proj = eye.expand(2, -1, -1)
    gamma = raw.new_tensor([-2, -2])
    op = metric_delta(writes, proj, proj, gamma)
    torch.testing.assert_close((eye + op) @ (eye + op), eye)
    assert 1.9 <= effective_metric_rank(op) <= 2
    q_hat = torch.stack(((alias - r0) / math.sqrt(2), r1))
    beta = scale * raw.new_tensor([math.sqrt(2), 1])
    for state, target in ((initial, [0, 1]), (initial + writes, [1, 0])):
        additive = (state @ q_hat.unsqueeze(-1)).squeeze(-1)
        q = raw + raw @ metric_delta(state, proj, proj, gamma).T + beta @ additive
        scores = q @ pages.T / math.sqrt(loc.numel())
        assert scores.argmax(-1).tolist() == target
        margin = scores[range(2), target] - scores[range(2), target[::-1]]
        assert (margin > 0).all()
        torch.testing.assert_close(margin, torch.full_like(margin, ROUTE_SCALE / math.sqrt(2)))


@torch.no_grad()
def _predict(model, pair):
    return model(pair.inputs, pair.archive.addresses)


def test_predictions_ignore_labels_payloads_and_bookkeeping():
    model = _fitted_model("t5_metric_tensor_h4")
    pair = generate_pair_batch(CFG, 5, COND, seed=17)
    expected = _predict(model, pair)
    assert expected.alpha.any() and torch.equal(expected.indices, pair.gold_pages)
    poisoned = replace(
        pair, gold_pages=(pair.gold_pages + 1) % CFG.num_pages, event_labels=~pair.event_labels,
        archive=replace(pair.archive, payloads=torch.zeros_like(pair.archive.payloads)),
        inputs=replace(pair.inputs, template=-1 - pair.inputs.template, context=-1 - pair.inputs.context),
        initial_pages=pair.initial_pages.flip(-1), fork=pair.fork + 1,
    )
    observed = _predict(model, poisoned)
    for field in fields(expected):
        assert torch.equal(getattr(expected, field.name), getattr(observed, field.name)), field.name


def test_same_chunk_rebinding_and_read_before_write():
    config = replace(CFG, chunk_size=CFG.stream_len)
    model = _fitted_model("t5_metric_tensor_h4", config)
    # Force a small nonzero cross-key response on a first-time symbol.
    with torch.no_grad():
        model.W_K[1, 0].mul_(1.08)
    pair = generate_pair_batch(config, 5, COND, lag=1, seed=101)
    out = _predict(model, pair)
    assert torch.equal(out.indices, pair.gold_pages)
    assert not out.alpha[0, :, 2:].any()
    assert (out.alpha[1, :, 2:].count_nonzero(dim=-1) == 1).all()
    x = pair.inputs
    future = torch.arange(config.stream_len) >= x.query_at[:, None]
    changed = replace(
        x, key_id=x.key_id.masked_fill(future, 0), value_id=x.value_id.masked_fill(future, 0),
        utterance_features=x.utterance_features.masked_fill(future[..., None], 5.0),
    )
    after = _predict(model, replace(pair, inputs=changed))
    for name in ("M", "G", "scores", "indices", "alpha"):
        assert torch.equal(getattr(out, name), getattr(after, name)), name
    # The stream state must also be independent of the eventual probes.
    other = _predict(model, replace(pair, inputs=replace(x, raw_q=-x.raw_q, probe_id=x.probe_id.flip(-1))))
    assert torch.equal(other.M, out.M) and torch.equal(other.G, out.G)


@pytest.mark.parametrize("arm", ("t5_metric_tensor_h4", "t5_metric_tensor_h4_diag"))
def test_bitwise_noop_and_projection(arm):
    model = MultiHeadMetricReMapKV(CFG, arm, max_frob_norm=0.3)
    M = torch.randn(2, 4, CFG.dim, CFG.dim) * 0.005
    M[..., 0, 0] = -0.0
    G = torch.eye(CFG.dim).repeat(2, 4, 1, 1)
    if model.diagonal:
        G = G.diagonal(dim1=-2, dim2=-1).clone()
    k, valid = signed_norm(torch.randn(2, 4, 1, CFG.dim))
    v, _ = signed_norm(torch.randn_like(k))
    closed = model._chunk(M, G, k, v, torch.full((2, 1), -100.0), valid)
    assert not closed.alpha.any()
    for prior, current in ((M, closed.M), (G, closed.G)):
        assert torch.equal(prior.view(torch.int32), current.view(torch.int32))
    opened = model._chunk(M, G, k, v, torch.full((2, 1), 100.0), valid)
    assert (opened.alpha == 1).all() and not torch.equal(opened.G, G)
    assert torch.linalg.matrix_norm(opened.M).max() <= model.max_frob_norm + 1e-6


def test_chunk_matches_chronological_writes_and_pre_write_reads():
    model = MultiHeadMetricReMapKV(CFG, "t5_metric_tensor_h4")
    M = torch.randn(2, 4, CFG.dim, CFG.dim) * 0.01
    G = torch.zeros_like(M)
    k, valid = signed_norm(torch.randn(2, 4, 7, CFG.dim))
    k[..., 3, :] = k[..., 0, :]
    v, _ = signed_norm(torch.randn_like(k))
    result = model._chunk(M, G, k, v, torch.randn(2, 7) + 1, valid)
    for t in range(k.size(-2)):
        key, value = k[..., t:t+1, :].mT, v[..., t:t+1, :].mT
        torch.testing.assert_close(result.before[..., t, :], (M @ key).squeeze(-1))
        M, G = mode_w_chunk_sequential_ref(M, G, key, value, result.alpha[..., t:t+1])
    torch.testing.assert_close(result.M, M)
    torch.testing.assert_close(result.G, G)


def test_diagonal_parity_on_coordinate_keys_and_divergence_with_correlation():
    full = MultiHeadMetricReMapKV(CFG, "t5_metric_tensor_h4")
    diag = MultiHeadMetricReMapKV(CFG, "t5_metric_tensor_h4_diag")
    for model in (full, diag):
        with torch.no_grad():
            model.admission.feedback.weight[0, 0] = 1
    axes = torch.eye(CFG.dim)[:2]
    query = axes[None, None]

    def support(model, written):
        gram = (written.T @ written)[None, None]
        state = gram.diagonal(dim1=-2, dim2=-1) if model.diagonal else gram
        return model._chunk(torch.zeros_like(gram), state, query, query,
                            torch.zeros(1, 2), torch.ones(1, 1, 2, dtype=torch.bool)).logits

    torch.testing.assert_close(support(full, axes), support(diag, axes))
    correlated = torch.stack((axes[0], axes.sum(0) / math.sqrt(2)))
    assert (support(full, correlated) - support(diag, correlated)).abs().max() > 0.03


def test_entropy_rank_uses_singular_values_and_handles_closed_writes():
    matrices = torch.diag_embed(torch.tensor([[0., 0.], [1., 0.], [1., -1.], [3., 1.]]))
    matrices.requires_grad_()
    ranks = effective_metric_rank(matrices)
    expected = math.exp(-0.75 * math.log(0.75) - 0.25 * math.log(0.25))
    torch.testing.assert_close(ranks, ranks.new_tensor([0, 1, 2, expected]))
    ranks.sum().backward()
    assert torch.isfinite(matrices.grad).all()


@pytest.mark.parametrize("arm", ARMS)
def test_real_fork_operator_and_finite_gradients(arm):
    model = _fitted_model(arm)
    pair = generate_pair_batch(CFG, 3, COND, seed=13)
    out = model(pair.inputs, pair.archive.addresses)
    runner.training_loss(out, pair).backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
    assert model.W_K.grad.abs().sum() > 0
    rank = model.effective_metric_rank(out, pair.fork)
    assert rank.shape == (3,) and ((rank >= 0) & (rank <= model.num_heads + 1e-6)).all()
    if model.metric:
        # Independently replay through both sides of the actual write.
        def state_at(offset):
            inputs = replace(pair.inputs, query_at=pair.fork + offset)
            return _predict(model, replace(pair, inputs=inputs)).M[1].double()

        delta = state_at(1) - state_at(0)
        op = metric_delta(delta, model.P_Q.double(), model.W_Q.double(), model.gamma.double())
        torch.testing.assert_close(rank, effective_metric_rank(op), rtol=1e-5, atol=1e-5)
        assert (rank >= 1.9).all()
    else:
        assert not rank.any()
    # Remove the raw query. Only a metric arm may change the learned
    # correction when the untransported score contribution is subtracted.
    x = pair.inputs
    neutral = _predict(model, replace(pair, inputs=replace(x, raw_q=torch.zeros_like(x.raw_q))))
    raw = x.raw_q @ pair.archive.addresses.mT / math.sqrt(CFG.dim)
    difference = out.scores - neutral.scores - raw
    if model.metric:
        assert (difference[1, :, 1].abs().amax(-1) > 1).all()
    else:
        torch.testing.assert_close(difference, torch.zeros_like(difference), atol=5e-6, rtol=0)


def test_held_out_hemisphere_and_native_ood_templates():
    assert COND not in runner.TRAIN_CONDITIONS and runner.OOD not in runner.TRAIN_CONDITIONS
    for condition in runner.CONDITIONS:
        config = replace(CFG, seq_len=512)
        reference = generate_pair_batch(config, 2, condition, seed=33)
        held = runner.evaluation_batch(config, 2, condition, seed=33, device="cpu")
        x, original = held.inputs, reference.inputs
        sign = 1 if condition == runner.OOD else -1
        assert torch.equal(x.entity, sign * original.entity)
        assert torch.equal(x.relation, sign * original.relation)
        assert torch.equal(x.objects[:, :16], original.objects[:, :16])
        assert torch.equal(x.template, original.template)
        assert bool((x.template >= 4).all()) == (condition == runner.OOD)
        if condition == "two_hop_chain":
            assert torch.equal(x.objects[:, 16:], -original.objects[:, 16:])
        else:
            assert torch.equal(x.objects, original.objects)


@pytest.mark.parametrize("arm", ARMS)
def test_two_step_cpu_cli_all_arms(arm, capsys):
    # Nine pairs exercise the partial final batch and count aggregation.
    runner.main([
        "--arm", arm, "--conditions", COND, "single_alias_flip", "--steps", "2",
        "--batch-size", "8", "--eval-pairs", "9", "--seq-len", "512",
        "--num-pages", "16", "--device", "cpu",
    ])
    report = json.loads(capsys.readouterr().out)
    json.dumps(report, allow_nan=False)
    assert math.isfinite(report["last_train_loss"])
    counts = {"t5_rank1_single_head": 3333, "t5_metric_tensor_h8": 33044}
    assert report["param_count"] == counts.get(arm, 16652)
    results = report["eval_results"]
    assert set(results) == {COND, "single_alias_flip"}
    for metrics in results.values():
        assert metrics["param_count"] == report["param_count"]
        assert metrics["train_sec"] > 0 and metrics["eval_sec"] > 0
        assert metrics["peak_vram_bytes"] == 0
        assert 0 < metrics["max_state_frob_norm"] <= 8 + 1e-6
        assert 0 < metrics["write_sparsity"] < 1
        assert metrics["revision_recall"] == 1 and metrics["false_write_rate"] == 0
        assert metrics["unrelated_acc"] == 1
    assert results["single_alias_flip"]["paired_both_world_acc"] == 1
    swap = results[COND]
    metric = arm.startswith("t5_metric_tensor")
    assert swap["target_acc"] == (1.0 if metric else 0.5)
    assert swap["paired_both_world_acc"] == swap["cond10b_both_probes_exact"] == int(metric)
    assert swap["effective_metric_rank"] == pytest.approx(2.0 if metric else 0.0, abs=1e-4)


def test_protected_paths_unchanged():
    original = [
        "remapkv", "paper*", "phase*", "hegelkv/interface.py", "hegelkv/__init__.py",
        "hegelkv/modules", "hegelkv/quotient", "hegelkv/sota_bench", "hegelkv/executor.py",
        "hegelkv/train_eval.py", "hegelkv/r6_qwen_adapter.py",
    ]
    # Wave 1 was added *after* 744ff24. Check those siblings against the
    # Track 5 branch point as well as protecting all original paths.
    siblings = ["hegelkv/v4", ":(exclude)hegelkv/v4/run_track5.py",
                ":(exclude)hegelkv/v4/track5_multihead_metric.py"]
    for base, paths in (("744ff24", original), ("d308264", siblings)):
        for flags in ([], ["--cached"]):
            subprocess.run(["git", "diff", "--exit-code", *flags, base, "--", *paths],
                           check=True, cwd=ROOT)
        assert not subprocess.check_output(
            ["git", "ls-files", "--others", "--exclude-standard", "--", *paths], cwd=ROOT,
        )
