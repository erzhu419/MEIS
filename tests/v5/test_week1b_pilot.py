"""CPU checks for the Week-1b copy, routing and revision pilot."""

import json
from collections import Counter
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from meis_v5 import eval_regime_s as evaluate
from meis_v5 import train_week1b as pilot
from meis_v5.arms import build_model
from meis_v5.benchmarks.f1_binding import make_f1_isolated_access_sample, make_f1_sample
from meis_v5.benchmarks.f2_interference import make_f2_sample
from meis_v5.benchmarks.f3_atms_revision import F3_STEPS, make_f3_sample
from meis_v5.config import ANS_ID, PAD_ID, REC_VAL_ID, ModelConfig
from meis_v5.contracts import BatchSample

CFG = ModelConfig.tiny()
READERS = ("direct_ptr", "c4_rtr")
ARMS = ("full_causal", *READERS)


@pytest.fixture(scope="module", autouse=True)
def _tiny_cpu():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(501)
            yield
    finally:
        torch.set_num_threads(threads)


def _loss(logits, targets, route, valid_logits, valid_targets):
    loss = 0.45 * F.cross_entropy(logits, targets)
    if route is not None:
        loss += 0.20 * route + 0.10 * F.binary_cross_entropy_with_logits(valid_logits, valid_targets)
    return loss


@pytest.mark.parametrize("arm", ARMS)
def test_batched_vs_independent_logits_and_grads(arm):
    model = build_model(arm, CFG).train()
    samples = [make_f1_sample(11), make_f2_sample(5, condition="M2"),
               make_f3_sample(8, case="aliasing", step=2, tier="learned")]
    rows = model.forward_train_batch(samples, teacher_route=True)
    assert len(rows) == len(samples)
    losses = [_loss(r["answer_logits"], r["answer_targets"], r["route_loss"],
                    r["valid_logits"], r["valid_targets"]) for r in rows]
    torch.stack(losses).mean().backward()
    packed = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
    if arm in READERS:
        assert packed["reader.null_value"].abs().sum() > 0
    model.zero_grad(set_to_none=True)

    for sample, row in zip(samples, rows):
        single = model.forward_sample(sample, teacher_route=True)
        logits = single.logits[sample.answer_mask]
        targets = sample.target_ids[sample.answer_mask]
        assert torch.equal(row["answer_targets"], targets)
        torch.testing.assert_close(row["answer_logits"], logits, rtol=1e-4, atol=1e-5)
        assert row["selected_terminal_indices"] == single.selected_terminal_indices
        loss = _loss(logits, targets, single.route_loss, single.valid_logits, single.valid_targets)
        (loss / len(samples)).backward()
    independent = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
    assert packed.keys() == independent.keys()
    for name in packed:
        torch.testing.assert_close(packed[name], independent[name], rtol=1e-4, atol=1e-5,
                                   msg=lambda msg: f"{name} {msg}")


def test_exact_216_answer_labels_per_update():
    legal = {(case, step) for case, n in F3_STEPS.items() for step in range(1, n + 1)}
    assert len(legal) == 21
    seen = {"typed": set(), "learned": set()}
    for step in range(1, max(F3_STEPS.values()) + 1):
        samples = pilot.build_update_samples(step, tiny=True)
        assert len(samples) == 73
        text, = (s for s in samples if s.kind == "text")
        assert text.input_ids.shape == (1, 128)
        worlds = [s for s in samples if s.kind != "text"]
        assert all(not s.input_ids.eq(PAD_ID).any() for s in worlds)
        assert sum(int((s.answer_mask & s.target_ids.ne(-100)).sum()) for s in worlds) == 216
        f1 = [s.meta for s in worlds if s.kind == "f1_binding"]
        assert Counter(m["layout"] for m in f1) == {"std": 16, "isolated_access": 8}
        assert Counter(m["depth"] for m in f1 if m["layout"] == "std") == {1: 8, 2: 8}
        f2 = [s.meta["condition"] for s in worlds if s.kind == "f2_interference"]
        assert Counter(f2) == {"M1": 12, "M2": 8, "M3": 4, "M4": 4, "M5": 4}
        f3 = [s.meta for s in worlds if s.kind == "f3_atms"]
        assert Counter(m["tier"] for m in f3) == {"typed": 8, "learned": 8}
        for m in f3:
            seen[m["tier"]].add((m["case"], m["step"]))
    assert seen["typed"] == seen["learned"] == legal


@pytest.mark.parametrize("arm", ARMS)
def test_zero_cross_row_payload_leakage_in_train_batch(arm):
    model = build_model(arm, CFG)
    first, second = make_f1_sample(2), make_f2_sample(3, condition="M1")
    record, = second.memory.records
    ids = second.input_ids.clone()
    start = ids[0].eq(REC_VAL_ID).nonzero().item() + 1
    ids[0, start:start + 4] ^= 1
    changed = replace(record, payload_token_ids=tuple(t ^ 1 for t in record.payload_token_ids))
    twin = replace(second, input_ids=ids, memory=replace(second.memory, records=(changed,)))
    before = model.forward_train_batch([first, second])
    after = model.forward_train_batch([first, twin])
    assert not torch.equal(before[1]["answer_logits"], after[1]["answer_logits"])
    assert (before[0]["answer_logits"] - after[0]["answer_logits"]).abs().max().item() == 0.0
    if arm in READERS:
        assert (before[0]["route_loss"] - after[0]["route_loss"]).abs().item() == 0.0


def test_gold_bucket_auxiliary_ce_nonzero_grad_on_miss():
    # Isolated terminals are ordered r0..r15. Tied page scores choose page zero.
    sample = next(s for s in map(make_f1_isolated_access_sample, range(128))
                  if int(s.memory.valid_terminal_ids[0][1:]) >= 8)
    model = build_model("c4_rtr", CFG)
    with torch.no_grad():
        model.reader.q1.weight.zero_()
    row, = model.forward_train_batch([sample])
    info = row["extras"]
    assert info["bucket_index"] == 0 and info["fine_bucket_aux_used"] is True
    assert info["inspected_headers_total"] == 16
    assert all(sample.memory.records[i].record_id not in sample.memory.valid_terminal_ids
               for i in info["pass2_indices"])
    stages = info["route_stage_losses"]
    assert set(stages) == {"bind", "bucket", "terminal"}
    assert row["route_loss"].isfinite()
    torch.testing.assert_close(row["route_loss"], torch.stack(list(stages.values())).mean())
    # Isolate the fine CE so a bucket gradient alone cannot pass the test.
    stages["terminal"].backward()
    for layer in (model.reader.addr, model.reader.q2, model.reader.binding):
        assert layer.weight.grad.isfinite().all() and layer.weight.grad.abs().sum() > 0
    natural, = model.forward_train_batch([sample], teacher_route=False)
    assert natural["selected_terminal_indices"] == row["selected_terminal_indices"]
    assert natural["selected_null"] == row["selected_null"]
    for key in ("route_loss", "valid_logits"):
        assert torch.equal(natural[key], row[key])
    fixed, = build_model("c2_fixed", CFG).forward_train_batch([sample])
    assert set(fixed["extras"]["route_stage_losses"]) == {"bind"}


@pytest.mark.parametrize("arm", READERS)
def test_learned_f3_decoupled_validity_targets(arm):
    sample = make_f3_sample(9, case="aliasing", tier="learned", step=2)
    memory = sample.memory
    assert memory.graph is memory.query_scope_id is memory.query_entity_id is None
    assert memory.eligible_mask == (True,) * len(memory.records)
    model = build_model(arm, CFG)
    row, f2 = model.forward_train_batch([sample, make_f2_sample(7, condition="M2")])
    assert set(row["valid_targets"].tolist()) == {0.0, 1.0}
    assert row["valid_targets"].tolist() == [float(r.is_valid_gt) for r in memory.records]
    assert f2["valid_targets"].tolist() == [1.0, 1.0]
    for item in (row, f2):
        assert set(item["extras"]["route_stage_losses"]) == {"terminal"}
    row["route_loss"].backward()
    assert model.reader.null_key.grad.abs().sum() > 0


@pytest.mark.parametrize("arm", READERS)
def test_f3_aliasing_pair_null_distinct_reader_input(arm):
    supported, unsupported = [make_f3_sample(11, case="aliasing", step=i) for i in (1, 2)]
    assert supported.memory.valid_terminal_ids == ("C",)
    assert unsupported.memory.valid_terminal_ids == ()
    assert unsupported.memory.query_entity_id == "C"
    assert unsupported.memory.query_scope_id is not None
    assert [r.record_id for r in unsupported.memory.records if r.is_valid_gt] == ["B"]
    model = build_model(arm, CFG)
    values = []
    hook = model.reader.cross_attention.register_forward_pre_hook(
        lambda module, args: values.append(args[1]))
    try:
        _, row = model.forward_train_batch([supported, unsupported], teacher_route=True)
    finally:
        hook.remove()
    assert row["selected_null"] is True and row["selected_terminal_indices"] == ()
    batch, = values
    gold = next(r for r in supported.memory.records if r.record_id == "C")
    encoded, _ = model.reader.encode_values([gold], model.backbone, replay=False)
    torch.testing.assert_close(batch[0], encoded)
    assert torch.equal(batch[1], model.reader.null_value)
    assert not torch.equal(batch[0], batch[1])
    model.eval()
    out = model.forward_sample(unsupported)
    assert out.extras["selected_null"] is True and out.selected_terminal_indices == ()
    g0 = {"pass": True}
    evaluate._payload_probe(model, unsupported, g0)
    assert g0["pass"] and g0["rejected_payload_max_abs_diff"] == 0.0

    # A learned NULL may also win against an eligible C. The natural reader
    # then receives the same value as in the unsupported aliasing world.
    with torch.no_grad():
        model.reader.null_bias.fill_(100)
        forced = model.forward_sample(supported)
        assert forced.extras["selected_null"] and forced.selected_terminal_indices == ()
        assert torch.equal(forced.logits[supported.answer_mask], out.logits[unsupported.answer_mask])
        natural, = model.forward_train_batch([supported], teacher_route=False)
        assert natural["selected_null"]
        torch.testing.assert_close(natural["answer_logits"], forced.logits[supported.answer_mask])
        evaluate._payload_probe(model, supported, g0)
        assert g0["pass"] and g0["rejected_payload_max_abs_diff"] == 0.0


@pytest.mark.parametrize("arm", READERS)
@torch.no_grad()
def test_oracle_metadata_isolation_at_inference(arm):
    model = build_model(arm, CFG).eval()
    for sample in (make_f1_isolated_access_sample(2), make_f1_sample(3),
                   make_f3_sample(4, case="aliasing", step=1),
                   make_f3_sample(5, case="alternative", step=2, tier="learned")):
        records = tuple(replace(r, is_valid_gt=not r.is_valid_gt) for r in sample.memory.records)
        stripped = replace(sample.memory, records=records, valid_binding_ids=(),
                           valid_terminal_ids=(), valid_paths=())
        base = model.forward_sample(sample)
        other = model.forward_sample(replace(sample, memory=stripped))
        assert (base.logits - other.logits).abs().max().item() == 0.0
        assert base.selected_binding_idx == other.selected_binding_idx
        assert base.extras.get("bucket_index") == other.extras.get("bucket_index")
        assert base.selected_terminal_indices == other.selected_terminal_indices
        assert base.extras["selected_null"] == other.extras["selected_null"]
        if arm == "direct_ptr" and sample.meta.get("layout") == "isolated_access":
            assert tuple(base.extras["inspected_header_indices"]) == tuple(range(8, 24))


def test_copy_alignment_g0_g1_and_week1b_tiny_resume(tmp_path, monkeypatch, capsys):
    for sample in (make_f1_sample(12), make_f2_sample(13, condition="M4")):
        payload, = (r.payload_token_ids for r in sample.memory.records
                    if r.record_id in sample.memory.valid_terminal_ids)
        assert len(payload) == 4
        assert sample.input_ids[sample.answer_mask].tolist() == [ANS_ID, *payload[:-1]]
        assert sample.target_ids[sample.answer_mask].tolist() == list(payload)
    ids = torch.randint(8, CFG.vocab_size, (1, 2 * CFG.chunk_size))
    text = BatchSample("text", ids, ids)
    isolated = make_f1_isolated_access_sample(9)
    with torch.no_grad():
        for arm in ARMS:
            model = build_model(arm, CFG).eval()
            g0 = evaluate._causality(model, CFG, text)
            evaluate._payload_probe(model, isolated, g0)
            assert g0["pass"] and g0["rejected_payload_max_abs_diff"] == 0.0
            assert evaluate._replay(model, (text, isolated), bf16=False)["max_abs_diff"] == 0.0

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    common = ["--tiny", "--arm", "c4_rtr", "--lr-total-updates", "4", "--dev-families", "1",
              "--out-dir", str(tmp_path), "--ckpt-dir", str(tmp_path)]
    pilot.main([*common, "--updates", "2", "--eval-every", "2", "--keep-opt-ckpt"])
    opt = tmp_path / "c4_rtr_s501.opt.pt"
    saved = torch.load(opt, map_location="cpu", weights_only=True)
    assert saved["step"] == 2 and saved["optimizer"]["state"] and saved["rng"]["torch"].numel()
    assert (tmp_path / "c4_rtr_s501_step_2.json").is_file()
    pilot.main([*common, "--updates", "4", "--eval-every", "4", "--resume-from", str(opt)])
    assert not opt.exists()
    log = capsys.readouterr().out.splitlines()
    assert [line.split()[1] for line in log if line.startswith("SCHEDULEURM_PROGRESS: ")] == [
        "1/2", "2/2", "3/4", "4/4",
    ]
    result = json.loads((tmp_path / "c4_rtr_s501_result.json").read_text())
    assert result["train_meta"]["step"] == 4
    assert result["train_meta"]["updates_log"][:2] == saved["train_meta"]["updates_log"]
    assert {f"P{i}" for i in range(1, 8)} <= result["pilot_gates"].keys()
    dev = json.loads((tmp_path / "c4_rtr_s501_step_4.json").read_text())
    assert dev["eval_benchmark_seed"] == 202702
    assert dev["systems"]["eval_16k_ok"] is dev["systems"]["eval_32k_ok"] is None
    for tier in ("typed", "learned"):
        events = dev["f3_atms"][f"{tier}_events"]
        assert (events["n_events"], events["supported_n"], events["unsupported_n"]) == (21, 15, 6)
        assert events["balanced_acc"] == pytest.approx(
            (events["supported_acc"] + events["unsupported_acc"]) / 2)
        for name in ("survival_acc", "revocation_acc", "restoration_acc", "aliasing_acc"):
            assert 0 <= events[name] <= 1
