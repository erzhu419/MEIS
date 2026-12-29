"""Offline tests for R6 early exit, KVBind16 and the paired training CLI."""

from dataclasses import replace
import json
import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from hegelkv import r6_qwen_adapter as r6
from hegelkv.interface import Config


CFG = Config(width=64, state_dim=32, page=64, local_window=512)


@pytest.fixture(scope="module", autouse=True)
def _single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("as_tuple", [False, True])
@torch.no_grad()
def test_early_exit_matches_full_causal_forward(as_tuple):
    class Block(nn.Module):
        def forward(self, x):
            x = x + x.cumsum(1) / 16
            return (x,) if as_tuple else x

    class Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(32, 8)
            self.layers = nn.ModuleList(Block() for _ in range(28))
            self.norm = nn.LayerNorm(8)

        def get_input_embeddings(self):
            return self.embedding

        def forward(self, input_ids, use_cache=False, output_hidden_states=False):
            self.visited = []
            x = self.embedding(input_ids)
            for i, layer in enumerate(self.layers):
                self.visited.append(i)
                out = layer(x)
                x = out[0] if as_tuple else out
                if i == 12:
                    self.h12 = x.clone()
            return self.norm(x)

    model = Backbone().eval()
    context = torch.arange(12).view(2, 6)
    lexical = context + 12
    model(context)
    assert model.visited == list(range(28))
    expected = torch.cat((model.h12, model.embedding(lexical)), -1)
    actual = r6._encode(context, lexical, model, None)
    assert (actual - expected).abs().max().item() == 0.0
    assert model.visited == list(range(13))
    assert not model.layers[12]._forward_hooks
    with pytest.raises(IndexError):
        r6._encode(context + 32, lexical, model, None)
    assert not model.layers[12]._forward_hooks


def test_exact_single_page_budget():
    cfg = replace(CFG, page=32, beam=8)
    batch, _ = r6.make_synthetic_r6_batch(cfg=cfg, batch_pairs=2)
    expected = torch.tensor([1., float(cfg.page)]).expand_as(batch.budget)
    assert torch.equal(batch.budget, expected)


def test_kvbind16_directive_reaches_endpoint_within_its_page():
    raw = r6.make_synthetic_r6_batch(cfg=CFG)[0].frozen
    front = r6.KVBind16Frontend(input_dim=16, cfg=CFG, seed=9)
    # Hold even the later backbone states fixed to isolate the frontend.
    packed = raw.writer[:1, :128].repeat(2, 1, 1)
    packed[1, 8].neg_()
    packed.requires_grad_()
    writer = front._writer(packed)
    assert torch.equal(writer[0, :8], writer[1, :8])
    assert torch.equal(writer[0, 64:128], writer[1, 64:128])
    assert (writer[0, 63] - writer[1, 63]).abs().max() > 0

    grad, = torch.autograd.grad(writer[:, 63].sum(), packed)
    assert torch.isfinite(grad).all()
    assert (grad[:, 8].norm(dim=-1) > 0).all()
    assert not grad[:, 64:].count_nonzero()


@torch.no_grad()
def test_kvbind16_notice_gate_pools_each_visible_page_prefix():
    front = r6.KVBind16Frontend(16, CFG).eval()
    front.binding_out.weight.zero_()  # isolate the contextual notice residual
    front.notice_gate.weight.fill_(0.125)
    packed = r6.make_synthetic_r6_batch(cfg=CFG)[0].frozen.writer[:, :67]
    writer = front._writer(packed)
    context = front.control(front._split(packed)[0])
    assert writer.shape == context.shape
    for t in (0, 8, 63, 64, 66):
        prefix = context[:, t - t % CFG.page:t + 1]
        weights = front.notice_gate(prefix).softmax(1)
        expected = context[:, t] + front.notice_out((weights * prefix).sum(1))
        torch.testing.assert_close(writer[:, t], expected)


@torch.no_grad()
def test_kvbind16_causal_attention_and_question_mask():
    raw = r6.make_synthetic_r6_batch(cfg=CFG)[0].frozen
    front = r6.KVBind16Frontend(input_dim=16, cfg=CFG, seed=9).eval()
    # Verify the binding heads span the page even without the notice residual.
    front.notice_out.weight.zero_()
    features = front(raw)
    for name in ("writer", "neutral_address", "questions"):
        assert getattr(features, name).size(-1) == CFG.width
    assert features.questions.shape == (2, 9, 1, CFG.width)
    assert features.question_valid.shape == (2, 9, 1) and features.question_valid.all()

    t = CFG.page + 10
    end = 2 * CFG.page
    writer = raw.writer.clone()
    writer[:, t] *= -1
    other = front(replace(raw, writer=writer))
    assert torch.equal(features.writer[:, :t], other.writer[:, :t])
    assert not torch.equal(features.writer[:, end - 1], other.writer[:, end - 1])
    assert torch.equal(features.writer[:, end:], other.writer[:, end:])
    assert torch.equal(features.neutral_address, other.neutral_address)
    suffix = raw.writer.clone()
    suffix[:, t + 1:] *= -1
    changed = front(replace(raw, writer=suffix))
    assert torch.equal(features.writer[:, :t + 1], changed.writer[:, :t + 1])

    padding = torch.randn_like(raw.questions)
    padded = replace(raw, questions=torch.cat((raw.questions, padding), 2),
                     question_valid=torch.cat((raw.question_valid, ~raw.question_valid), 2))
    torch.testing.assert_close(front(padded).questions, features.questions)
    empty = front(replace(raw, question_valid=torch.zeros_like(raw.question_valid)))
    assert torch.equal(empty.questions, torch.zeros_like(empty.questions))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_kvbind16_neutral_salience_is_page_local_and_writer_independent(dtype):
    raw = r6.make_synthetic_r6_batch(cfg=CFG)[0].frozen
    front = r6.KVBind16Frontend(16, CFG).to(dtype).eval()
    # One salient header, then a short page with uniform scores. Padding
    # must take no mass even when every valid logit on the tail is negative.
    neutral = raw.neutral_address[:, :CFG.page + 3].to(dtype).clone()
    neutral[..., :16] = 0
    neutral[:, 1, 0] = 1
    front.address_gate.weight.zero_()
    front.address_gate.weight[0, 0] = 2
    front.address_gate.bias.fill_(-10)
    raw = replace(raw, writer=raw.writer.to(dtype), neutral_address=neutral,
                  questions=raw.questions.to(dtype))
    actual = front(raw).neutral_address
    assert torch.isfinite(actual).all()
    assert torch.equal(actual, front(replace(raw, writer=-raw.writer)).neutral_address)

    ctrl, lex = front._split(neutral)
    values = nn.functional.linear(lex, front.address)
    logits = front.address_gate(ctrl).double()
    scales = torch.cat([p.softmax(1) * p.size(1) for p in logits.split(CFG.page, 1)], 1)
    assert (scales[:, 1] > 0.9 * CFG.page).all()
    torch.testing.assert_close(actual, (scales * values).to(dtype))


@torch.no_grad()
def test_kvbind16_shared_prompt_token_cannot_saturate_question_pool():
    raw = r6.make_synthetic_r6_batch(cfg=CFG)[0].frozen
    front = r6.KVBind16Frontend(16, CFG).eval()
    # The first token is common to both prompts. A logit gap of 32 would
    # erase the distinct second tokens even with an FP32 softmax.
    questions = raw.questions.clone()
    questions[:, :, 0, :16] = 1
    questions[:, :, 1, :16] = -1
    front.question_gate.weight.fill_(1)
    out = front(replace(raw, questions=questions))
    cosine = r6._question_cosine(out.questions, out.question_valid)
    assert torch.isfinite(cosine).all() and (cosine < 1).all()


@torch.no_grad()
def test_kvbind16_seed_redaction_directive_and_gold_isolation():
    pair = r6.make_synthetic_r6_pair(cfg=CFG)
    front = r6.KVBind16Frontend(input_dim=16, cfg=CFG, seed=19).eval()
    torch.randn(17)  # simulate different arm initialization costs
    replica = r6.KVBind16Frontend(input_dim=16, cfg=CFG, seed=19).eval()
    torch.testing.assert_close(front.state_dict(), replica.state_dict(), rtol=0, atol=0)
    for projection in (front.entity, front.address):
        assert not projection.requires_grad
        torch.testing.assert_close(projection.T @ projection, torch.eye(16))

    batch, meta = r6.build_r6_public_batch([pair], CFG)
    ref = front(batch.frozen)
    assert torch.equal(ref.neutral_address[0], ref.neutral_address[1])
    changed = (ref.writer[0] != ref.writer[1]).any(-1).nonzero().flatten()
    assert changed.numel() and (changed // CFG.page == pair.directive_start // CFG.page).all()

    ids = pair.prefix_ids.clone()
    ids[pair.payload_positions[:, None] + torch.arange(4)] = pair.fresh_payloads
    initial, revision, control = pair.gold_pages
    for modified in (replace(pair, prefix_ids=ids), replace(pair, gold_pages=(revision, initial, control))):
        other, changed_meta = r6.build_r6_public_batch([modified], CFG)
        if modified.gold_pages != pair.gold_pages:
            assert not torch.equal(meta["gold_pages"], changed_meta["gold_pages"])
        replay = front(other.frozen)
        for name, value in vars(ref).items():
            assert torch.equal(value, getattr(replay, name)), name


def test_pair_loss_switches_scores_through_writer_memory_and_trigger():
    torch.manual_seed(13)
    # Leave a full page between the directive and the final local window,
    # beyond the causal convolution's reach. Only memory can carry the edit.
    cfg = replace(CFG, local_window=64)
    pair = r6.make_synthetic_r6_pair(cfg=cfg, seed=1)
    batch, meta = r6.build_r6_public_batch([pair], cfg)
    front = r6.KVBind16Frontend(16, cfg)
    streams = front(batch.frozen)
    public = replace(batch, frozen=streams)
    assert torch.equal(streams.questions[0], streams.questions[1])
    assert torch.equal(streams.neutral_address[0], streams.neutral_address[1])
    directive = pair.directive_start // cfg.page
    changed = (streams.writer[0] != streams.writer[1]).any(-1).nonzero().flatten()
    assert changed.numel() and (changed // cfg.page == directive).all()
    assert (directive + 2) * cfg.page <= public.cut[0, 3] - cfg.local_window

    model = r6.build_arm("b0_flat", cfg).train()
    args = SimpleNamespace(page=cfg.page, lambda_final_ce=0., lambda_pair=1., lambda_qdiv=0.)
    with r6._capture_live_memory(model, public, args) as captured:
        model(public)
    assert "remap" not in vars(model.memory)
    assert not model.page_norm._forward_hooks
    assert torch.equal(captured.pages[0], captured.pages[1])
    eligible = r6._live_eligible(public, cfg.page)
    scores = r6._live_page_scores_from_memory(captured.live_remapped, captured.pages, eligible)
    # Exclude masked -inf entries before taking differences.
    scores = scores[:, eligible[0]]
    assert (scores[0] - scores[1]).abs().max() > 0

    # No route, cross-entropy or question-diversity gradients can contribute.
    loss = r6._frontend_loss(public, meta["gold_pages"], args, captured)
    loss.backward()
    for layer in (front.binding_qk, front.binding_out, front.notice_gate, front.notice_out,
                  model.memory.mix, model.trigger.project,
                  model.address, model.page_norm, front.address_gate, front.question_gate):
        assert layer.weight.grad is not None
        assert 0 < layer.weight.grad.norm() < math.inf


def test_training_scores_mask_partial_and_excluded_pages_across_pairs():
    batch, meta = r6.make_synthetic_r6_batch(cfg=CFG, batch_pairs=2)
    front = r6.KVBind16Frontend(16, CFG)
    streams = front(batch.frozen)
    # Leave one partly visible page after the three eligible record pages.
    cut = batch.cut.clone()
    cut[:, 3] = 5 * CFG.page - 1
    public = replace(batch, frozen=streams, cut=cut)
    model = r6.build_arm("b0_flat", CFG).train()
    remap = model.memory.remap
    queries = []

    def record_remap(*inputs):
        result = remap(*inputs)
        queries.append(result[0])
        return result

    model.memory.remap = record_remap
    args = SimpleNamespace(page=CFG.page, lambda_final_ce=0.5, lambda_pair=0.25, lambda_qdiv=0.1)
    with r6._capture_live_memory(model, public, args) as captured:
        model(public)
    all_queries, = queries
    torch.testing.assert_close(captured.live_remapped, all_queries[3::9])
    assert captured.live_remapped.shape == (4, CFG.state_dim)
    assert captured.pages.shape == (4, 6, CFG.state_dim)
    eligible = r6._live_eligible(public, CFG.page)
    scores = r6._live_page_scores_from_memory(captured.live_remapped, captured.pages, eligible)
    assert scores[:, [0, 4, 5]].isneginf().all()
    wanted = 10 * torch.cosine_similarity(captured.live_remapped[:, None], captured.pages[:, 1:4], dim=-1)
    torch.testing.assert_close(scores[:, 1:4], wanted)

    gold = meta["gold_pages"]
    loss = r6._frontend_loss(public, gold, args, captured)
    live = gold[:, 3]
    margins = torch.stack([scores[i, live[i]] - scores[i, live[i ^ 1]] for i in range(4)])
    ce = nn.functional.cross_entropy(wanted, live - 1)
    cosine = torch.cosine_similarity(streams.questions[:, 3], streams.questions[:, 7], dim=-1)
    expected = 0.5 * ce + 0.25 * nn.functional.softplus(1 - margins).mean()
    torch.testing.assert_close(loss, expected + 0.1 * cosine.relu().square().mean())

    # The same-entity snapshot does not participate in question diversity.
    questions = streams.questions.clone()
    questions[:, 8] = -questions[:, 3]
    changed = replace(public, frozen=replace(streams, questions=questions))
    assert torch.equal(loss, r6._frontend_loss(changed, gold, args, captured))


def test_memory_capture_restores_existing_remap_on_forward_error():
    batch, _ = r6.make_synthetic_r6_batch(cfg=CFG)
    model = r6.build_arm("b0_flat", CFG).train()
    args = SimpleNamespace(lambda_final_ce=1., lambda_pair=0.)

    def fail(*inputs):
        assert model.page_norm._forward_hooks
        raise RuntimeError("remap failed")

    model.memory.remap = fail
    with pytest.raises(RuntimeError, match="remap failed"):
        with r6._capture_live_memory(model, batch, args):
            assert model.memory.remap is not fail
            model(batch)
    assert model.memory.remap is fail
    assert not model.page_norm._forward_hooks


@pytest.mark.parametrize("training, weight", [(False, 1.), (True, 0.)])
def test_memory_capture_skips_eval_and_qdiv_only(training, weight):
    batch, _ = r6.make_synthetic_r6_batch(cfg=CFG)
    model = r6.build_arm("b0_flat", CFG).train(training)
    args = SimpleNamespace(lambda_final_ce=weight, lambda_pair=weight, lambda_qdiv=1.)
    with r6._capture_live_memory(model, batch, args) as captured:
        assert captured is None
        assert "remap" not in vars(model.memory)
        assert not model.page_norm._forward_hooks


def test_zero_capacity_skips_page_loss():
    batch, meta = r6.make_synthetic_r6_batch(cfg=CFG)
    public = replace(batch, archive_end=torch.zeros_like(batch.archive_end))
    model = r6.build_arm("b0_flat", CFG).train()
    args = SimpleNamespace(page=CFG.page, lambda_final_ce=1., lambda_pair=1., lambda_qdiv=0.)
    with r6._capture_live_memory(model, public, args) as captured:
        model(public)
    assert captured.pages is None
    assert r6._frontend_loss(public, meta["gold_pages"], args, captured).item() == 0.


def test_curriculum_and_lr_schedule():
    assert r6._curriculum("100:2048,300:4096") == [(100, 2048), (300, 4096)]
    assert [r6._step_lr(i, 4, 2, 1.) for i in range(1, 5)] == pytest.approx([0.5, 1., 0.55, 0.1])
    assert all(r6._step_lr(i, 4, 0, 1.) == 1. for i in range(1, 5))
    with pytest.raises(SystemExit):
        r6.main(["--synthetic", "--steps", "2", "--curriculum", "1:512"])


@pytest.mark.parametrize("arm", ["b0_flat", "b1_symtree", "m2_hegel", "m4_hegel"])
def test_kvbind16_training_smoke(arm, capsys, monkeypatch):
    captured_lengths = []
    original = r6._capture_live_memory

    def capture(model, public, args):
        assert model.training and torch.is_grad_enabled()
        captured_lengths.append(public.frozen.writer.size(1))
        return original(model, public, args)

    monkeypatch.setattr(r6, "_capture_live_memory", capture)
    r6.main([
        "--synthetic", "--device", "cpu", "--arm", arm, "--steps", "2",
        "--train-len", "640", "--curriculum", "1:512,1:640", "--eval-lens", "512",
        "--eval-pairs", "3", "--batch-pairs", "2", "--frozen-frontend", "kvbind16",
        "--lambda-final-ce", "0.5", "--lambda-pair", "0.25", "--lambda-qdiv", "0.1",
        "--warmup-steps", "1", "--grad-clip", "1.0", "--weight-decay", "0.0001",
    ])
    assert captured_lengths == [512, 640]
    report = json.loads(capsys.readouterr().out)
    assert report["arm"] == arm and report["steps"] == 2
    assert math.isfinite(report["last_loss"])
    assert 0 < report["grad_norm"] < math.inf
    cell = report["eval_results"]["512"]
    for key in ("h12_rms_pre", "h0_rms_pre", "extract_sec", "route_sec"):
        assert 0 < cell[key] < math.inf
    assert -1.00001 <= cell["live_vs_unrel_q_cos"] < 1.
    margin = cell["correct_vs_stale_margin"]
    assert margin is None or math.isfinite(margin)
    assert cell["uniform_record_baseline"] == pytest.approx(1 / 3)
    for key in ("paired_switch_rate", "reaffirm_final_acc", "revise_final_acc"):
        assert cell["paired_route_acc"] <= cell[key] <= 1
    live = (cell["reaffirm_final_acc"] + cell["revise_final_acc"]) / 2
    assert cell["fresh_page_hit_rate"] == pytest.approx(live)


def test_legacy_uniform_record_baseline(capsys):
    r6.main(["--synthetic", "--device", "cpu", "--steps", "0",
             "--eval-lens", "4096", "16384", "--eval-pairs", "1"])
    results = json.loads(capsys.readouterr().out)["eval_results"]
    assert results["4096"]["uniform_record_baseline"] == 1 / 16
    assert results["16384"]["uniform_record_baseline"] == 1 / 32
