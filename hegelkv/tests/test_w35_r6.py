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


@torch.no_grad()
def test_kvbind16_causal_window_and_question_mask():
    raw = r6.make_synthetic_r6_batch(cfg=CFG)[0].frozen
    front = r6.KVBind16Frontend(input_dim=16, cfg=CFG, seed=9).eval()
    features = front(raw)
    for name in ("writer", "neutral_address", "questions"):
        assert getattr(features, name).size(-1) == CFG.width
    assert features.questions.shape == (2, 9, 1, CFG.width)
    assert features.question_valid.shape == (2, 9, 1) and features.question_valid.all()

    # Perturb one raw token inside a page. Later contextual backbone states
    # are held fixed here to isolate the frontend's own receptive field.
    t = CFG.page + 10
    writer = raw.writer.clone()
    writer[:, t] *= -1
    other = front(replace(raw, writer=writer))
    assert torch.equal(features.writer[:, :t], other.writer[:, :t])
    assert not torch.equal(features.writer[:, t + 1:t + 16], other.writer[:, t + 1:t + 16])
    assert torch.equal(features.writer[:, t + 16:], other.writer[:, t + 16:])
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


def test_training_scores_use_only_eligible_neutral_pages_and_pooled_questions():
    batch, meta = r6.make_synthetic_r6_batch(cfg=CFG, batch_pairs=2)
    front = r6.KVBind16Frontend(16, CFG)
    streams = front(batch.frozen)
    # Leave one partly visible page after the three eligible record pages.
    cut = batch.cut.clone()
    cut[:, 3] = 5 * CFG.page - 1
    public = replace(batch, frozen=streams, cut=cut)
    scores = r6._live_page_scores(public, CFG.page)
    assert scores[:, [0, 4, 5]].isneginf().all()
    assert torch.equal(scores[::2], scores[1::2])
    addresses = streams.neutral_address.view(4, 6, CFG.page, -1).mean(2)
    wanted = 10 * torch.cosine_similarity(streams.questions[:, 3], addresses[:, 1:4], dim=-1)
    torch.testing.assert_close(scores[:, 1:4], wanted)

    gold = meta["gold_pages"]
    args = SimpleNamespace(page=CFG.page, lambda_final_ce=0.5, lambda_pair=0.25, lambda_qdiv=0.1)
    loss = r6._frontend_loss(public, gold, args)
    live = gold[:, 3]
    margins = torch.stack([scores[i, live[i]] - scores[i, live[i ^ 1]] for i in range(4)])
    ce = nn.functional.cross_entropy(wanted, live - 1)
    cosine = torch.cosine_similarity(streams.questions[:, 3], streams.questions[:, 7], dim=-1)
    expected = 0.5 * ce + 0.25 * nn.functional.softplus(1 - margins).mean()
    torch.testing.assert_close(loss, expected + 0.1 * cosine.relu().square().mean())

    # Neither the writer (including notices) nor the same-entity snapshot
    # participates in the auxiliary scores or the diversity penalty.
    questions = streams.questions.clone()
    questions[:, 8] = -questions[:, 3]
    changed = replace(streams, questions=questions, writer=-streams.writer)
    assert torch.equal(loss, r6._frontend_loss(replace(public, frozen=changed), gold, args))
    loss.backward()
    assert front.binding_qk.weight.grad is None
    for gate in (front.address_gate, front.question_gate):
        assert 0 < gate.weight.grad.norm() < math.inf


def test_curriculum_and_lr_schedule():
    assert r6._curriculum("100:2048,300:4096") == [(100, 2048), (300, 4096)]
    assert [r6._step_lr(i, 4, 2, 1.) for i in range(1, 5)] == pytest.approx([0.5, 1., 0.55, 0.1])
    assert all(r6._step_lr(i, 4, 0, 1.) == 1. for i in range(1, 5))
    with pytest.raises(SystemExit):
        r6.main(["--synthetic", "--steps", "2", "--curriculum", "1:512"])


@pytest.mark.parametrize("arm", ["b0_flat", "b1_symtree", "m2_hegel", "m4_hegel"])
def test_kvbind16_training_smoke(arm, capsys, monkeypatch):
    scored_lengths = []
    original = r6._live_page_scores

    def score(public, page):
        assert torch.is_grad_enabled()
        scored_lengths.append(public.frozen.writer.size(1))
        return original(public, page)

    monkeypatch.setattr(r6, "_live_page_scores", score)
    r6.main([
        "--synthetic", "--device", "cpu", "--arm", arm, "--steps", "2",
        "--train-len", "640", "--curriculum", "1:512,1:640", "--eval-lens", "512",
        "--eval-pairs", "3", "--batch-pairs", "2", "--frozen-frontend", "kvbind16",
        "--lambda-final-ce", "0.5", "--lambda-pair", "0.25", "--lambda-qdiv", "0.1",
        "--warmup-steps", "1", "--grad-clip", "1.0", "--weight-decay", "0.0001",
    ])
    assert scored_lengths == [512, 640]
    report = json.loads(capsys.readouterr().out)
    assert report["arm"] == arm and report["steps"] == 2
    assert math.isfinite(report["last_loss"])
    assert 0 < report["grad_norm"] < math.inf
    cell = report["eval_results"]["512"]
    for key in ("h12_rms_pre", "h0_rms_pre", "extract_sec", "route_sec"):
        assert 0 < cell[key] < math.inf
    assert -1.00001 <= cell["live_vs_unrel_q_cos"] <= 1.00001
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
