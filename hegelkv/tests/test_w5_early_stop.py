"""Public evidence, routing supervision and selective stopping on paired R1 scenes."""
from dataclasses import replace
import json
import math

import pytest
import torch

from hegelkv import bench_suite as bench, train_eval
from hegelkv.interface import Config, Kind, Trace
from hegelkv.testing import make_tiny_config


@pytest.fixture(scope="module", autouse=True)
def small_cpu_batches():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("length,page,region_pages", [
    (256, 8, 2), (512, 16, 2), (4096, 16, 16), (16384, 16, 16),
])
def test_early_stop_prompts_and_evidence(length, page, region_pages):
    batch = bench.sample_batch("r1", variant="early_stop", batch_pairs=4, seq_len=length,
                               cfg=Config(page=page), seed=41)
    p, t = batch.public, batch.targets
    p.check_shapes()
    assert torch.equal(t.is_public, t.slice_id % 2 == 0)
    assert (p.goal_id == 0).all() and (p.group_id == 0).all()
    assert torch.equal(t.slice_id[::2], t.slice_id[1::2])
    assert ((t.answers[::2] != t.answers[1::2]).any(-1).sum(-1) == 1).all()
    for row, tokens in enumerate(p.tokens):
        end = int(p.archive_end[row])
        archive = tokens[:end].view(-1, page)
        openings = (tokens[:end] == bench.REC_OPEN).nonzero().flatten()
        keys = tokens[openings[:, None] + torch.tensor([1, 2])]
        assert keys.unique(dim=0).size(0) == 8
        assert t.slice_id[row].sort().values.tolist() == [0, 1, 2, 3]
        assert p.cut[row].tolist() == [end + 12, end + 16, end + 20, end + 24]
        alias = tokens[end:end + 8].tolist()
        assert alias[1] == (bench.MOD_A if row % 2 else bench.MOD_B)
        assert (tokens != p.tokens[row ^ 1]).nonzero().flatten().tolist() == [end + 1]
        for q, cut in enumerate(p.cut[row].tolist()):
            opening, entity, relation, closing = tokens[cut - 4:cut].tolist()
            assert (opening, closing) == (bench.QUERY_OPEN, bench.QUERY_CLOSE)
            assert bench.ENTITY <= entity < bench.REL <= relation < bench.VALUE
            key = [entity, relation]
            changed = key == alias[2:4]
            assert bool((t.answers[row, q] != t.answers[row ^ 1, q]).any()) == changed
            if changed and row % 2:
                key = alias[5:7]

            sid = int(t.slice_id[row, q])
            lo, hi = t.accept_spans[row, q, 0].tolist()
            if sid in (1, 3):
                assert hi - lo == 4 and lo // page == (hi - 1) // page
                assert tokens[lo - 4:lo].tolist() == [bench.REC_OPEN, *key, bench.DETAIL]
                assert tokens[hi] == bench.REC_CLOSE
                assert torch.equal(tokens[lo:hi] - bench.BYTE, t.answers[row, q])
                continue

            first = lo // page // region_pages * region_pages
            region = archive[first:first + region_pages]
            assert (region[:, :4] == torch.tensor([bench.REC_OPEN, *key, bench.MACRO])).all()
            assert (region[:, 5] == bench.REC_CLOSE).all()
            assert not bench.payload_mask(region).any()
            assert lo % page == 0 and tokens[lo + 4] == bench.VALUE + t.answers[row, q, 0]
            if sid == 0:
                assert lo == first * page and hi - lo == region_pages * page
                assert (region == region[0]).all()
                assert ((region[:, 6:] >= bench.CALM) & (region[:, 6:] < bench.ENTITY)).all()
            else:
                assert hi - lo == page
                assert region[:, 4].unique().numel() == 2
                assert (region[:, 4] == tokens[lo + 4]).sum() == 1
                assert (region[:, 6:] >= bench.ENTITY).all()


def test_early_stop_requires_r1_and_enough_aligned_regions():
    args = dict(variant="early_stop", batch_pairs=1, seq_len=256, cfg=Config(), seed=1)
    with pytest.raises(ValueError, match="at least 8 aligned multi-page regions"):
        bench.sample_batch("r1", **args)
    with pytest.raises(ValueError, match="variant"):
        bench.sample_batch("r2", **args)


@pytest.mark.parametrize("value", ["-0.1", "inf", "nan"])
def test_invalid_stop_cost_is_rejected(value):
    with pytest.raises(SystemExit):
        train_eval._parse_args(["--arm", "m2_hegel", "--stop-cost", value])


def test_stop_requires_containment_in_one_public_span():
    cfg = Config()
    batch = bench.sample_batch("r1", variant="early_stop", batch_pairs=1, seq_len=4096,
                               cfg=cfg, seed=9)
    p, t = batch.public, batch.targets
    start = t.accept_spans[..., 0, 0] // cfg.page // 16 * 16
    # M2's stable IDs encode the start and length in pages. Pair every
    # STOP with an overlapping CHILD to expose its actual route-loss gradient.
    root = (p.archive_end[:, None] // cfg.page << 24).expand_as(start)
    region = start + (16 << 24)
    inside = start + 8 + (4 << 24)
    crossing = start + 8 + (9 << 24)
    stops = torch.stack((root, region, inside, crossing), -1)
    ids = torch.stack((stops, region[..., None].expand_as(stops)), -1)
    valid = torch.ones_like(ids, dtype=torch.bool)
    trace = Trace(ids, torch.tensor([Kind.STOP, Kind.CHILD]).expand_as(ids), valid,
                  torch.zeros_like(ids, dtype=torch.float32, requires_grad=True),
                  torch.zeros_like(valid), torch.zeros(*ids.shape, 2))
    args = trace, cfg, p, "m2_hegel"
    old = train_eval._candidate_spans(*args)
    assert (old[..., 0, :] == -1).all()
    assert torch.equal(old, train_eval._candidate_spans(*args, allow_public_stop=False, targets=t))
    assert torch.equal(old, train_eval._candidate_spans(*args, allow_public_stop=True))

    spans = train_eval._candidate_spans(*args, allow_public_stop=True, targets=t)
    assert torch.equal(spans[..., 1, :], old[..., 1, :])
    expected = (t.slice_id == 0)[..., None] & torch.tensor([False, True, True, False])
    assert torch.equal(spans[..., 0, 0] >= 0, expected)
    loss = train_eval._route_loss(trace, t.accept_spans, cfg.page, spans)
    assert loss.item() == pytest.approx(3.5 * math.log(2))
    loss.backward()
    assert torch.equal(trace.scores.grad[..., 0] > 0, ~expected)

    # Even exact containment cannot authorize private bytes. Two adjacent
    # accepted spans cannot jointly authorize a stop that straddles both.
    private = replace(t, is_public=torch.zeros_like(t.is_public))
    assert torch.equal(old, train_eval._candidate_spans(*args, allow_public_stop=True, targets=private))
    halves = (start[..., None, None] + torch.tensor([[0, 8], [8, 16]])) * cfg.page
    split = replace(t, accept_spans=halves)
    partial = train_eval._candidate_spans(*args, allow_public_stop=True, targets=split)
    assert (partial[:, :, 1, 0] == -1).all()
    assert torch.equal(partial[:, :, 2, 0, 0] >= 0, t.is_public)


@pytest.mark.parametrize("arm", ["b0_flat", "b1_symtree"])
@torch.no_grad()
def test_baselines_never_stop(arm):
    cfg = make_tiny_config(vocab_size=512, n_classes=256)
    batch = bench.sample_batch("r1", variant="early_stop", batch_pairs=1, seq_len=512,
                               cfg=cfg, seed=11)
    model = train_eval.build_arm(arm, cfg, stop_cost=0.15).eval()
    assert not model.allow_early_stop
    result = model(batch.public, return_trace=True)
    cell = train_eval._Evaluation("r1")
    cell.update(batch.public, batch.targets, result)
    metrics = cell.summary()
    assert metrics["early_stop_rate"] == metrics["early_stop_rate_mean"] == 0.0
    assert metrics["early_stop_selectivity"] == 0.0
    assert metrics["early_stop_by_slice"] == dict.fromkeys("0123", 0.0)
    assert metrics["leaf_reads_by_slice"] == dict.fromkeys("0123", 1.0)
    assert metrics["depth_by_slice"] == dict.fromkeys("0123", 1.0 if arm == "b0_flat" else 3.0)


def test_zero_cost_native_forward_loss_and_route_gradients_are_identical():
    cfg = make_tiny_config(vocab_size=512, n_classes=256)
    batch = bench.sample_batch("r1", batch_pairs=1, seq_len=512, cfg=cfg, seed=7)

    def run(**kwargs):
        torch.manual_seed(3)
        model = train_eval.build_arm("m1_vanilla", cfg, **kwargs)
        out = model(batch.public, return_trace=True)
        assert (out.route.kind == Kind.STOP).any()
        spans = train_eval._candidate_spans(out.route, cfg, batch.public, "executor")
        loss = train_eval.compute_total_loss(out, batch.targets, cfg, candidate_spans=spans)
        grads = torch.autograd.grad(loss, (out.route.scores, model.topology.stop.bias))
        return out.logits, vars(out.route), out.aux_loss, loss, grads

    torch.testing.assert_close(run(), run(stop_cost=0.0), atol=0, rtol=0)


def test_positive_cost_rewards_stop_only_in_training():
    torch.manual_seed(3)
    cfg = make_tiny_config(vocab_size=512, n_classes=256)
    batch = bench.sample_batch("r1", variant="early_stop", batch_pairs=1, seq_len=512,
                               cfg=cfg, seed=7)
    model = train_eval.build_arm("m1_vanilla", cfg, stop_cost=0.15)
    penalty = model(batch.public).aux_loss
    (grad,) = torch.autograd.grad(penalty, model.topology.stop.bias)
    assert torch.isfinite(grad).all() and grad.item() < 0
    with torch.no_grad():
        evaluation = model.eval()(batch.public)
        model.stop_cost = 0.
        assert torch.equal(evaluation.aux_loss, model(batch.public).aux_loss)
        assert penalty > model.train()(batch.public).aux_loss


def test_vanilla_early_stop_cli(tmp_path, capsys):
    train_eval.main([
        "--arm", "m2_vanilla", "--regime", "r1", "--variant", "early_stop", "--stop-cost", "0.15",
        "--train-len", "512", "--eval-lens", "512", "--page", "16", "--steps", "2",
        "--batch-pairs", "4", "--lr", "1e-3", "--eval-pairs", "4", "--diag-prefix-pairs", "1",
        "--interchange-pairs", "0", "--ckpt-dir", str(tmp_path), "--amp", "none",
    ])
    for line in capsys.readouterr().out.splitlines():
        if "loss=" in line:
            assert math.isfinite(float(line.split("loss=")[1].split()[0]))
    report = json.loads((tmp_path / "results.json").read_text())
    assert report["variant"] == "early_stop" and report["stop_cost"] == 0.15
    metrics = report["eval_results"]["512"]["r1"]
    assert metrics["queries"] == 32
    stop = metrics["early_stop_by_slice"]
    assert metrics["early_stop_rate_mean"] == metrics["early_stop_rate"] == sum(stop.values()) / 4
    assert metrics["early_stop_selectivity"] == stop["0"] - max(stop[str(i)] for i in (1, 2, 3))
    for sid, rate in stop.items():
        assert metrics["leaf_reads_by_slice"][sid] == 1 - rate
        assert metrics["depth_by_slice"][sid] >= 1


def test_m2_hegel_learns_selective_stops(tmp_path, monkeypatch):
    # A single path isolates the choice between a summary and its descendants.
    # The sketch matches only public headers, with the same key grammar for
    # every slice. When stop_cost > 0, matching STOP nodes share the boost.
    args = train_eval._parse_args([
        "--arm", "m2_hegel", "--regime", "r1", "--variant", "early_stop", "--stop-cost", "0.15",
        "--width", "96", "--state-dim", "128", "--public-address-sketch", "--lambda-route", "0.6",
        "--ablation-flags", '{"edges_off": true}', "--train-len", "512", "--page", "16",
        "--steps", "250", "--batch-pairs", "4", "--lr", "1e-3", "--amp", "none",
        "--save-every", "0", "--ckpt-dir", str(tmp_path), "--eval-pairs", "64", "--eval-split", "dev",
    ])
    cfg = Config(width=args.width, state_dim=args.state_dim, page=args.page, beam=1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    model = train_eval.build_arm(args.arm, cfg, args.ablation_flags, stop_cost=args.stop_cost,
                                 use_address_sketch=args.public_address_sketch).to(device)
    compute_loss = train_eval.compute_total_loss

    def checked_loss(*a, **kw):
        loss = compute_loss(*a, **kw)
        assert torch.isfinite(loss)
        return loss

    monkeypatch.setattr(train_eval, "compute_total_loss", checked_loss)
    train_eval._train(model, cfg, args, (args.regime,), device, args.amp)
    model.eval()
    cell = train_eval._Evaluation(args.regime)
    contained_stops = 0
    with torch.inference_mode():
        for i in range(args.eval_pairs // args.batch_pairs):
            batch = train_eval._sample(
                args.regime, variant=args.variant, batch_pairs=args.batch_pairs, seq_len=args.train_len,
                cfg=cfg, seed=(args.seed << 32) + 1_000_000 + i, split=args.eval_split, device=device,
            )
            out = model(batch.public, return_trace=True)
            cell.update(batch.public, batch.targets, out)
            trace = out.route
            # A stop on unrelated boilerplate would also save a read. Check
            # the actual chosen subtree against the answer span after inference.
            spans = train_eval._candidate_spans(trace, cfg, batch.public, args.arm,
                                                allow_public_stop=True, targets=batch.targets)
            stop = trace.valid & trace.chosen & (trace.kind == Kind.STOP)
            contained_stops += ((spans[..., 0] >= 0) & stop).any((-1, -2)).sum().item()
            assert (out.telemetry.extra["paid_pages"][stop.any((-1, -2))] == -1).all()

    metrics = cell.summary()
    stop = metrics["early_stop_by_slice"]
    print({key: metrics[key] for key in ("accuracy", "slice_accuracy", "early_stop_by_slice",
                                         "leaf_reads_by_slice", "depth_by_slice", "early_stop_selectivity")})
    assert stop["0"] >= 0.50
    assert max(stop["1"], stop["2"], stop["3"]) <= 0.25
    assert metrics["leaf_reads_by_slice"]["0"] < 0.50
    assert contained_stops >= 0.50 * (2 * args.eval_pairs)
    assert metrics["accuracy"] >= 0.65, metrics["slice_accuracy"]
