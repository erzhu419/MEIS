"""Offline contract tests for the R6 frozen feature bridge."""

from dataclasses import replace
import json
import math
import subprocess
import sys

import pytest
import torch

from hegelkv.interface import Config, FrozenStreams, Kind, PublicBatch
from hegelkv.r6_qwen_adapter import (
    _qwen_pair,
    build_r6_public_batch,
    make_synthetic_r6_batch,
    make_synthetic_r6_pair,
)
from hegelkv.train_eval import _candidate_spans, build_arm, compute_total_loss


CFG = Config(width=32, state_dim=16, page=64, local_window=512)


@pytest.fixture(scope="module", autouse=True)
def _single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@torch.no_grad()
def test_redact_before_encoding_and_exclude_from_every_slate():
    torch.manual_seed(12)
    pair = make_synthetic_r6_pair(cfg=CFG, seq_len=4096, seed=2)
    public, meta = build_r6_public_batch([pair], cfg=CFG)
    f = public.frozen
    page = CFG.page
    directive = pair.directive_start // page
    assert public.archive_end.tolist() == [4096 - CFG.local_window] * 2
    assert f.excluded[:, [0, directive]].all()
    assert torch.equal(f.neutral_address[0], f.neutral_address[1])
    changed = (f.writer[0] != f.writer[1]).any(-1).nonzero().flatten()
    assert changed.numel() and (changed // page == directive).all()

    # Change every private record, including distractors, and both barred
    # physical pages. The separate public directives remain unchanged.
    ids = pair.prefix_ids.clone()
    slots = pair.payload_positions[:, None] + torch.arange(4)
    assert (ids[slots] != pair.fresh_payloads).any(-1).all()
    ids[slots] = pair.fresh_payloads
    for p in (0, directive):
        span = slice(p * page, (p + 1) * page)
        ids[span] = (ids[span] + 1) % 128
    fresh = replace(pair, prefix_ids=ids)
    rebound, _ = build_r6_public_batch([fresh], cfg=CFG)
    assert torch.equal(f.writer, rebound.frozen.writer)
    assert torch.equal(f.neutral_address, rebound.frozen.neutral_address)

    model = build_arm("b0_flat", CFG).eval()
    complete = model._prefill(public).archive.complete.view(*public.cut.shape, -1)
    assert not complete[:, :, [0, directive]].any()
    assert complete.gather(2, meta["gold_pages"].unsqueeze(-1)).all()
    trace = model(public, return_trace=True).route
    replay = model(rebound, return_trace=True).route
    for field, value in vars(trace).items():
        assert torch.equal(value, getattr(replay, field)), field
    leaves = trace.valid & (trace.kind == Kind.LEAF)
    assert ((leaves & trace.chosen).sum((-1, -2)) == 1).all()
    assert not torch.isin(trace.ids[leaves], torch.tensor([0, directive])).any()


@pytest.mark.parametrize("length", [1024, 4096])
def test_qwen_block_and_lexical_masks_without_downloads(length):
    from remapkv.regime2.stage0a_benchmark import TinyTokenizer

    class Block(torch.nn.Module):
        def forward(self, x):
            return (x + 1,)

    class Backbone(torch.nn.Module):
        # Identity lexical values and distinct block outputs make an off-by-one
        # capture visible, including accidental use of the final hidden state.
        def __init__(self):
            super().__init__()
            ids = torch.arange(TinyTokenizer.vocab_size, dtype=torch.float32)
            self.embedding = torch.nn.Embedding.from_pretrained(ids[:, None])
            self.layers = torch.nn.ModuleList(Block() for _ in range(14))

        def get_input_embeddings(self):
            return self.embedding

        def forward(self, input_ids, use_cache, output_hidden_states):
            assert not use_cache and not output_hidden_states and not torch.is_grad_enabled()
            x = self.embedding(input_ids)
            for layer in self.layers:
                x, = layer(x)
            return x

    tokenizer = TinyTokenizer()
    pair = _qwen_pair(tokenizer, length, CFG, "dev", 11, 0)
    assert len(set(pair.gold_pages)) == 3
    batch, _ = build_r6_public_batch([pair], cfg=CFG, backbone=Backbone())
    f = batch.frozen
    slots = pair.payload_positions[:, None] + torch.arange(4)
    for stream in (f.writer, f.neutral_address):
        assert (stream[:, slots, 0] == tokenizer.encode("0")[0] + 13).all()
        assert (stream[:, slots, 1] == tokenizer.encode("X")[0]).all()
    for query, prompt in zip((3, 7, 8), pair.questions):
        features = f.questions[0, query, f.question_valid[0, query]]
        assert features[:, 1].tolist() == list(prompt)
        assert torch.equal(features[:, 0], features[:, 1] + 13)


@pytest.mark.parametrize("cut_name", ["M_I", "M_B", "M_D"])
@torch.no_grad()
def test_exclusive_cut_isolates_suffix(cut_name):
    torch.manual_seed(4)
    pair = make_synthetic_r6_pair(cfg=CFG, seq_len=1024, seed=7)
    cut = {
        "M_I": pair.initial_end,
        "M_B": pair.directive_start,
        "M_D": pair.directive_start + pair.directives.size(1),
    }[cut_name]
    ids = pair.prefix_ids.clone()
    ids[cut:] = (ids[cut:] + 1) % 128
    directives = pair.directives if cut_name == "M_D" else pair.directives.flip(0)
    other = replace(pair, prefix_ids=ids, directives=directives)
    batch, _ = build_r6_public_batch([pair], cfg=CFG)
    replay, _ = build_r6_public_batch([other], cfg=CFG)
    early = batch.cut <= cut
    assert (batch.cut == cut).any()
    a, b = batch.frozen, replay.frozen
    assert torch.equal(a.writer[:, :cut], b.writer[:, :cut])
    assert torch.equal(a.neutral_address[:, :cut], b.neutral_address[:, :cut])
    assert torch.equal(a.questions, b.questions)
    assert not torch.equal(a.writer[:, cut:], b.writer[:, cut:])
    for arm in ("b1_symtree", "m6_unified"):
        model = build_arm(arm, CFG).eval()
        assert torch.equal(model(batch).logits[early], model(replay).logits[early])


def test_matched_worlds_and_private_targets():
    pair = make_synthetic_r6_pair(cfg=CFG, seed=3)
    batch, meta = build_r6_public_batch([pair], cfg=CFG)
    batch.check_shapes()
    assert isinstance(batch, PublicBatch) and isinstance(batch.frozen, FrozenStreams)
    assert batch.tokens is None
    assert set(vars(batch)) == set(PublicBatch.__dataclass_fields__)
    assert set(vars(batch.frozen)) == set(FrozenStreams.__dataclass_fields__)
    cuts = [
        pair.initial_end, pair.directive_start,
        pair.directive_start + pair.directives.size(1), pair.prefix_ids.numel(),
    ]
    assert batch.cut.tolist() == [cuts * 2 + [cuts[-1]]] * 2
    initial, revision, unrelated = pair.gold_pages
    assert len(set(pair.gold_pages)) == 3
    assert meta["gold_pages"].tolist() == [
        [initial, initial, live, live, *([unrelated] * 4), initial]
        for live in (initial, revision)
    ]
    # Permuting gold pages must leave *all* public tensors unchanged,
    # including auxiliary fields like group IDs and preferences.
    permuted = replace(pair, gold_pages=(revision, initial, unrelated))
    other, changed = build_r6_public_batch([permuted], cfg=CFG)
    assert not torch.equal(meta["gold_pages"], changed["gold_pages"])
    for left, right in ((batch, other), (batch.frozen, other.frozen)):
        for name, field in vars(left).items():
            if isinstance(field, torch.Tensor):
                assert not field.requires_grad
                assert torch.equal(field, getattr(right, name)), name


@pytest.mark.parametrize("arm", ["b0_flat", "b1_symtree", "m2_hegel", "m4_hegel", "m6_unified"])
def test_frozen_route_forward_backward(arm):
    torch.manual_seed(13)
    batch, meta = make_synthetic_r6_batch(cfg=CFG, batch_pairs=2, seq_len=512, seed=5)
    model = build_arm(arm, CFG).train()
    result = model(batch, return_trace=True)
    result.check_shapes(batch, CFG)
    assert torch.isfinite(result.logits).all()
    reads = result.route.chosen & (result.route.kind == Kind.LEAF)
    assert reads.any() and (reads.sum((-1, -2)) <= 1).all()
    assert result.telemetry.peaks["joint_remote"] == CFG.page
    topology = type(model.topology).__module__.rsplit(".", 1)[-1]
    spans = _candidate_spans(result.route, CFG, batch, topology)
    loss = compute_total_loss(result, meta["targets"], CFG, candidate_spans=spans)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert all(torch.isfinite(g).all() for g in grads)
    assert any(g.count_nonzero() for g in grads)
    assert model.address.weight.grad.abs().sum() > 0


def _cli(*args):
    return subprocess.run(
        [sys.executable, "-B", "-m", "hegelkv.r6_qwen_adapter", *args],
        text=True, capture_output=True, timeout=120,
    )


def test_synthetic_cli(tmp_path):
    path = tmp_path / "r6.json"
    run = _cli("--synthetic", "--steps", "2", "--train-len", "512",
               "--eval-lens", "512", "1024", "--eval-pairs", "2",
               "--device", "cpu", "--output-json", str(path))
    assert run.returncode == 0, run.stderr
    report = json.loads(path.read_text())
    assert report["arm"] == "b0_flat" and report["mode"] == "synthetic"
    assert report["steps"] == 2 and report["train_len"] == 512
    assert report["eval_lens"] == [512, 1024]
    assert report["peak_vram_bytes"] == 0 and report["param_count"] > 0
    for key in ("seed", "train_sec", "eval_sec", "param_count"):
        assert math.isfinite(report[key])
    metrics = ("paired_route_acc", "unrelated_ctrl_acc", "route_exact_acc",
               "joint_route_peak", "joint_remote_peak", "joint_local_peak",
               "max_width_envelope", "mean_latency_ms", "p95_latency_ms",
               "hop_rate", "early_stop_rate")
    for length in ("512", "1024"):
        cell = report["eval_results"][length]
        for key in metrics:
            assert math.isfinite(cell[key]), key
        assert cell["joint_remote_peak"] == 64
        assert cell["joint_local_peak"] == cell["max_width_envelope"] == 512


def test_missing_model_directory():
    run = _cli("--model-path", "/nonexistent")
    assert run.returncode != 0
    assert "/nonexistent" in run.stderr and "model" in run.stderr.lower()
    assert "Traceback" not in run.stderr
