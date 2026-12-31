"""CPU checks for the frozen native R2 slow read-address intervention."""

import json
from pathlib import Path
import sys
from uuid import UUID

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from hegelkv.bench_suite import sample_batch
from hegelkv.interface import Config
from hegelkv.v4.track6_m3_revival import build_r2_model
from hegelkv.v4.w3.probes_t5_t6 import _project
from hegelkv.v4.w4 import t6_read_probe as probe


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(401)
            yield
    finally:
        torch.set_num_threads(threads)


def test_cpu_cli(capsys):
    probe.main(["--steps", "2", "--batch-size", "2", "--eval-episodes", "4",
                "--eval-lens", "256", "--device", "cpu"])
    report = json.loads(capsys.readouterr().out)
    json.dumps(report, allow_nan=False)
    assert report["optimizer_steps"] == 2 and report["train_len"] == 256
    assert report["eval_episodes"] == 4 and report["split"] == "dev"
    cell = report["eval_results"]["256"]
    arms = cell["arms"]
    assert set(arms) == {"native", "write_key_read", "shuffled_write_key", "slow_zero"}
    assert report["reopen_r2"] is cell["reopen_r2"] is probe.reopen_r2(arms)
    for metrics in arms.values():
        assert metrics["identical_gates"] is metrics["identical_writes"] is True
        for index in range(6, 10):
            assert 0 <= metrics[f"q{index}_acc"] <= 1
            assert isinstance(metrics[f"q{index}_margin"], float)
        assert metrics["target_acc_mean"] == (metrics["q6_acc"] + metrics["q7_acc"]) / 2
        assert metrics["target_margin_mean"] == (metrics["q6_margin"] + metrics["q7_margin"]) / 2
        assert metrics["collateral_acc_mean"] == (metrics["q8_acc"] + metrics["q9_acc"]) / 2
        assert metrics["slow_read_norm_mean"] >= 0
    assert arms["slow_zero"]["slow_read_norm_mean"] == 0.0


def test_dry_run_defaults(capsys):
    probe.main(["--dry-run", "--device", "cpu"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["status"] == "dry_run" and plan["eval_results"] == {}
    assert plan["arms"] == list(probe.ARMS)
    assert plan["steps"] == 300 and plan["batch_size"] == 2 and plan["seed"] == 401
    assert plan["eval_lens"] == [4096, 16384] and plan["eval_episodes"] == 128
    assert plan["train_len"] == 4096 and plan["lr"] == 0.0003


def test_output_json_is_exclusive_and_run_ids_are_unique(tmp_path):
    path = tmp_path / "probe.json"
    args = ["--dry-run", "--device", "cpu", "--output-json", str(path)]
    probe.main(args)
    original = path.read_bytes()
    run_id = json.loads(original)["run_id"]
    assert UUID(run_id).version == 4
    assert probe.run(probe.parse_args(args))["run_id"] != run_id
    with pytest.raises(FileExistsError):
        probe.main(args)
    assert path.read_bytes() == original


@torch.inference_mode()
def test_third_write_address_at_each_cut_and_native_parity():
    cfg = Config(width=64, state_dim=32)
    model = build_r2_model("t6_m3_revived_full", cfg).eval()
    # Force nonzero native writes in this fixture. Two optimizer steps can
    # leave every gate shut, making all read addresses indistinguishable.
    model.trigger.elig_net[-1].bias.fill_(16)
    model.trigger.direct_net.bias.fill_(16)
    public = sample_batch("r2", batch_pairs=3, seq_len=256, cfg=cfg, seed=13, split="dev").public
    reference = model(public, return_snapshot=True)
    writer = model._frontend(public)[0]
    (keys, _, _), positions, _, _ = model._event_stream(public, model.conv(writer), public.cut)
    third = keys[positions == public.cut[:, 5:6] + 8]
    slow = reference.state_snapshot.memory["memory.slow"].unflatten(0, public.cut.shape)[:, 6:]
    shuffled = third.roll(2, 0)
    assert (third != shuffled).any(-1).all()

    reader = probe.NativeReadProbe(model)
    assert not reader.model.training and not any(p.requires_grad for p in reader.model.parameters())
    inputs = []

    def capture(module, args, output):
        inputs.append(args[0].unflatten(0, public.cut.shape))

    with reader.model.memory.mix.register_forward_hook(capture):
        passes = reader(public)
    assert len(inputs) == 4
    assert torch.equal(passes["native"].logits, reference.logits[:, :, 0])
    assert torch.equal(passes["write_key_read"].slow_read, _project(slow, third[:, None]))
    assert torch.equal(passes["shuffled_write_key"].slow_read, _project(slow, shuffled[:, None]))
    assert (passes["write_key_read"].slow_read != passes["shuffled_write_key"].slow_read).any(-1).all()
    assert not passes["slow_zero"].slow_read.any()
    for mixed, out in zip(inputs, passes.values()):
        assert torch.equal(mixed[:, :, :cfg.state_dim], inputs[0][:, :, :cfg.state_dim])
        assert torch.equal(mixed[:, :6], inputs[0][:, :6])
        assert torch.equal(mixed[:, 6:, cfg.state_dim:], out.slow_read)


def test_derangement_and_single_scene_fallback():
    scenes = torch.eye(4)[:, None].expand(-1, 2, -1)
    shuffled = probe.deranged_write_keys(scenes)
    assert torch.equal(shuffled, scenes[[3, 0, 1, 2]])
    assert (scenes != shuffled).any(-1).all()
    single = scenes[:1]
    fallback = probe.deranged_write_keys(single)
    assert torch.equal(fallback, probe.deranged_write_keys(single))
    assert not (single * fallback).sum(-1).any()
    assert torch.equal(fallback.norm(dim=-1), single.norm(dim=-1))


@pytest.mark.parametrize("field", ["shells", "raw", "pending", "waiting", "match", "memory.slow"])
def test_divergence_fails_closed(monkeypatch, field):
    cfg = Config(width=64, state_dim=32)
    reader = probe.NativeReadProbe(build_r2_model("t6_m3_revived_full", cfg))
    public = sample_batch("r2", batch_pairs=1, seq_len=256, cfg=cfg, seed=41, split="dev").public
    read = reader._read

    def corrupted(batch, host, replacement):
        out = read(batch, host, replacement)
        if replacement is not None:
            if field == "memory.slow":
                host.state.memory[field].add_(1)
            else:
                tensor = getattr(reader.model.trigger.frames[0], field)
                if tensor.dtype == torch.bool:
                    tensor.logical_not_()
                else:
                    tensor.add_(1)
        return out

    monkeypatch.setattr(reader, "_read", corrupted)
    with pytest.raises(RuntimeError, match="diverged from native"):
        reader(public)


def test_paired_target_and_best_incorrect_collateral_margins():
    answers = torch.zeros(2, 10, 1, dtype=torch.long)
    answers[1, 6:8, 0] = 1
    logits = torch.zeros(2, 10, 3)
    # Class 2 wins q6 without being the alternate shift in either world.
    logits[0, 6:8] = torch.tensor([[4, 1, 5], [3, 2, 0]])
    logits[1, 6:8] = torch.tensor([[2, 1, 4], [2, 6, 1]])
    logits[:, 8:] = torch.tensor([[4, 5, 6], [3, 2, 1]])
    out = probe.ReadPass(logits, torch.zeros(2, 4, 32))
    metrics = probe._summarize([probe._measurements(out, answers)])
    assert metrics["q6_acc"] == 0 and metrics["q7_acc"] == 1
    assert metrics["q6_margin"] == 1 and metrics["q7_margin"] == 2.5
    assert metrics["q8_margin"] == -2 and metrics["q9_margin"] == 1
    assert metrics["target_margin_mean"] == 1.75
    assert metrics["collateral_acc_mean"] == 0.5


def test_turn_11_gate():
    control = dict(target_acc_mean=0.40, q6_margin=-0.3, q7_margin=0.1, collateral_acc_mean=0.80)
    write = dict(target_acc_mean=0.45, q6_margin=-0.2, q7_margin=0.2, collateral_acc_mean=0.79)
    arms = dict(native=control, shuffled_write_key=control, write_key_read=write, slow_zero={})
    assert probe.reopen_r2(arms) is True
    for arm in ("native", "shuffled_write_key"):
        for change in (dict(target_acc_mean=0.4001), dict(q6_margin=-0.2), dict(q7_margin=0.21)):
            assert probe.reopen_r2({**arms, arm: {**control, **change}}) is False
    assert probe.reopen_r2({**arms, "write_key_read": {**write, "collateral_acc_mean": 0.789}}) is False
