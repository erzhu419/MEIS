"""CPU checks for the opt-in Week-1b-v2 structured reader and pilot."""

import json
import math
from dataclasses import replace

import pytest
import torch

from meis_v5 import eval_regime_s as evaluate
from meis_v5 import train_week1b_v2 as pilot
from meis_v5.arms import build_model
from meis_v5.benchmarks.f1_binding import make_f1_isolated_access_sample, make_f1_sample
from meis_v5.benchmarks.f2_interference import make_f2_sample
from meis_v5.benchmarks.f3_atms_revision import ABSTAIN_ID, F3_STEPS, make_f3_sample
from meis_v5.config import PAD_ID, ModelConfig


CFG = pilot.build_v2_cfg(tiny=True)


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


def test_legacy_config_and_checkpoint_structure():
    for cfg in (ModelConfig(), ModelConfig.tiny()):
        assert cfg.page_directory_mode == "legacy" and cfg.header_encoder_mode == "conv"
        assert cfg.gate_genuine_bindings is False
        assert "page_directory_mode" not in cfg.to_dict()
        assert ModelConfig(**cfg.to_dict()) == cfg
    reader = build_model("c4_rtr", ModelConfig.tiny()).reader
    assert isinstance(reader.hdr_local, torch.nn.Conv1d)
    for name in ("hdr_attn", "page_key", "q_bucket", "page_log_tau"):
        assert not hasattr(reader, name)
    assert not hasattr(build_model("direct_ptr", CFG).reader, "page_key")
    for changes in (dict(page_directory_mode="other"), dict(header_encoder_mode="other"),
                    dict(page_directory_tau_min=0), dict(page_directory_tau_init=0.5),
                    dict(page_directory_tau_max=15)):
        with pytest.raises(ValueError):
            replace(CFG, **changes)


@torch.no_grad()
def test_orthogonal_directory_margin_and_partial_page():
    model = build_model("c4_rtr", CFG)
    reader, emb = model.reader, model.backbone.embedding
    records = make_f1_isolated_access_sample(1).memory.records[8:]
    eye = torch.eye(CFG.address_dim, CFG.d_model)
    q_eye = torch.eye(CFG.address_dim)
    reader.page_key.weight.copy_(eye)
    reader.q_bucket.weight.copy_(q_eye)
    for i, record in enumerate(records):
        emb.weight[record.header_token_ids[-1]] = (i + 1) * eye[i]
    emb.weight[PAD_ID] = eye[0]  # An unmasked pad would look like a perfect match.
    pages = [tuple(range(8)), tuple(range(8, 16))]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        summaries = reader._build_page_summaries(pages, records, emb)
        logits = reader._score_pages(summaries, 3 * q_eye[0])
    assert summaries.dtype == logits.dtype == torch.float32
    assert (logits[0] - logits[1]).item() == pytest.approx(16 / math.sqrt(8), abs=1e-4)
    assert logits.softmax(0)[0].item() == pytest.approx(0.9965, abs=1e-4)

    partial = reader._build_page_summaries([pages[0], pages[1][:3]], records, emb)
    torch.testing.assert_close(partial[0], summaries[0])
    torch.testing.assert_close(partial[1], q_eye[8:11].sum(0) / math.sqrt(3))
    for log_tau, expected in ((-5, 1), (8, 64)):
        reader.page_log_tau.fill_(log_tau)
        assert reader._score_pages(partial, q_eye[8])[1].item() == pytest.approx(expected / math.sqrt(3))


def test_directory_ce_reuses_summaries_on_hit_and_miss(monkeypatch):
    sample = make_f2_sample(21, condition="M4")
    records = sample.memory.records
    order = sorted(range(16), key=lambda i: records[i].header_token_ids[-1])
    gold = next(j // 8 for j, i in enumerate(order)
                if records[i].record_id in sample.memory.valid_terminal_ids)
    model = build_model("c4_rtr", replace(CFG, page_directory_tau_init=2.0))
    reader = model.reader
    calls = []
    score = reader._score_pages

    def capture(summaries, query):
        logits = score(summaries, query)
        logits.retain_grad()
        calls.append((summaries, logits))
        return logits

    monkeypatch.setattr(reader, "_score_pages", capture)
    choices = set()
    for _ in range(2):
        calls.clear()
        model.zero_grad(set_to_none=True)
        row, = model.forward_train_batch([sample])
        info = row["extras"]
        choices.add(info["bucket_index"])
        assert info["fine_bucket_aux_used"] == (info["bucket_index"] != gold)
        assert info["bucket_tau"] == pytest.approx(2.0)
        assert not info["bucket_tie"] and info["bucket_margin"] > 0
        assert len(calls) == 2 and calls[0][0] is calls[1][0]
        logits = calls[1][1]
        assert not info["bucket_logits"].requires_grad
        assert torch.equal(logits, info["bucket_logits"])
        info["route_stage_losses"]["bucket"].backward()
        expected = info["bucket_probs"].detach().clone()
        expected[gold] -= 1
        torch.testing.assert_close(logits.grad, expected)
        for p in (reader.page_key.weight, reader.q_bucket.weight, reader.page_log_tau):
            assert p.grad.isfinite().all() and p.grad.norm() > 0
        # Reversing a two-page preference changes only the hard page decision.
        with torch.no_grad():
            reader.q_bucket.weight.neg_()
    assert choices == {0, 1}


@torch.no_grad()
def test_directory_g0_ignores_payloads_and_validity_labels():
    sample = make_f1_isolated_access_sample(3)
    model = build_model("c4_rtr", CFG).eval()
    g0 = {"pass": True}
    evaluate._payload_probe(model, sample, g0)
    assert g0["pass"] and g0["rejected_payload_max_abs_diff"] == 0.0
    base = model.forward_sample(sample)
    records = tuple(replace(r, is_valid_gt=not r.is_valid_gt,
                            payload_token_ids=tuple(t ^ 1 for t in r.payload_token_ids))
                    for r in sample.memory.records)
    stripped = replace(sample.memory, records=records, valid_binding_ids=(),
                       valid_paths=(), valid_terminal_ids=())
    other = model.forward_sample(replace(sample, memory=stripped))
    assert torch.equal(base.extras["bucket_logits"], other.extras["bucket_logits"])
    assert base.selected_binding_idx == other.selected_binding_idx
    assert base.selected_terminal_indices == other.selected_terminal_indices


@pytest.mark.parametrize("arm", ("c4_rtr", "direct_ptr"))
def test_header_attention_aliasing_and_padding(arm):
    model = build_model(arm, CFG)
    reader, emb = model.reader, model.backbone.embedding
    assert not hasattr(reader, "hdr_local")
    assert reader.hdr_attn.self_attn.num_heads == 4
    worlds = [make_f3_sample(17, case="aliasing", step=i) for i in (1, 2)]
    pair = tuple(next(r for r in s.memory.records if r.record_id == "C") for s in worlds)
    a, b = (r.header_token_ids for r in pair)
    assert a[:10] == b[:10] and a[7] != a[10] and b[7] == b[10]
    x, y = reader.encode_addresses(pair, emb)
    delta = (x - y).square().sum()
    assert delta.item() > 0
    delta.backward()
    assert reader.hdr_attn.self_attn.in_proj_weight.grad.norm() > 0
    short = next(r for r in worlds[0].memory.records if r.record_id == "B")
    with torch.no_grad():
        alone = reader.encode_addresses((short,), emb)[0]
        emb.weight[PAD_ID].fill_(42)
        mixed = reader.encode_addresses((pair[0], short, pair[1]), emb)
        assert (mixed[1] - alone).abs().max().item() < 1e-5
        torch.testing.assert_close(mixed[0], x, rtol=0, atol=1e-5)


@torch.no_grad()
def test_genuine_binding_gate_and_batch_parity():
    samples = [
        make_f1_sample(4, depth=2), make_f2_sample(22, condition="M4"),
        make_f3_sample(5, case="aliasing", step=1),
        make_f3_sample(5, case="aliasing", step=1, tier="learned"),
        make_f3_sample(5, case="aliasing", step=2),
    ]
    model = build_model("c4_rtr", CFG).eval()
    model.reader.null_bias.fill_(-100)  # Expose any accidental emptying of the ranking.
    rows = model.forward_train_batch(samples, teacher_route=False)
    results = model.forward_eval_batch(samples, [(None, None)])
    injections = []
    model.reader.binding.register_forward_pre_hook(lambda _, args: injections.append(args[0]))
    for i, (s, row) in enumerate(zip(samples, rows)):
        injections.clear()
        out = model.forward_sample(s)
        info = out.extras
        pred, gold, selected, *_ = results[i, 0]
        assert selected == row["selected_terminal_indices"] == out.selected_terminal_indices
        assert row["selected_binding_idx"] == out.selected_binding_idx
        assert pred == row["answer_logits"].argmax(-1).tolist() == out.logits[s.answer_mask].argmax(-1).tolist()
        assert gold == row["answer_targets"].tolist() == s.target_ids[s.answer_mask].tolist()
        torch.testing.assert_close(row["answer_logits"], out.logits[s.answer_mask], rtol=1e-4, atol=1e-5)
        if "bucket_logits" in info:
            assert row["extras"]["bucket_index"] == info["bucket_index"]
            torch.testing.assert_close(row["extras"]["bucket_logits"], info["bucket_logits"], atol=1e-5, rtol=1e-4)
        genuine = s.kind == "f1_binding"
        assert info["genuine_binding_active"] is row["extras"]["genuine_binding_active"] is genuine
        assert bool(injections) == genuine
        if genuine:
            assert s.memory.records[out.selected_binding_idx].role == "binding"
            assert "bind" in row["extras"]["route_stage_losses"]
        else:
            assert out.selected_binding_idx is None
            assert "bind" not in row["extras"]["route_stage_losses"]
        if s.kind == "f2_interference":
            assert info["inspected_headers_pass1"] == len(info["terminal_shortlist"]) == 8
        if s.kind == "f3_atms":
            assert info["inspected_headers_total"] == len(s.memory.records) == out.valid_logits.numel()
            assert row["valid_logits"].numel() == len(s.memory.records)
        if s.memory.valid_terminal_ids:
            assert info["terminal_shortlist"] and len(selected) == 1
        else:
            assert info["selected_null"] and selected == ()


@torch.no_grad()
def test_force_gold_page_only_preserves_binding_fine_ranking_and_null():
    model = build_model("c4_rtr", CFG).eval()
    sample = make_f1_isolated_access_sample(9)
    gold_page = int(sample.memory.valid_terminal_ids[0][1:]) // 8
    force = "force_gold_page_only"
    # Make the natural page wrong while leaving the binding and fine scores intact.
    natural = model.forward_sample(sample)
    if natural.extras["bucket_index"] == gold_page:
        model.reader.q_bucket.weight.neg_()
        natural = model.forward_sample(sample)
    forced = model.forward_sample(sample, ablation=force)
    info = forced.extras
    assert info["forced_gold_page"] and info["forced_bucket_index"] == gold_page
    assert info["bucket_index"] == natural.extras["bucket_index"] != gold_page
    for key in ("bucket_logits", "bucket_probs"):
        assert torch.equal(info[key], natural.extras[key])
    assert forced.selected_binding_idx == natural.selected_binding_idx
    assert torch.equal(forced.pass1_probs, natural.pass1_probs)
    assert len(info["terminal_shortlist"]) == len(info["pass2_indices"]) == 8
    assert forced.pass2_probs.numel() == 9
    assert any(sample.memory.records[i].record_id in sample.memory.valid_terminal_ids
               for i in info["pass2_indices"])
    batch = model.forward_eval_batch([sample], [(None, None), (force, None)])
    assert batch[0, 0][2] == natural.selected_terminal_indices
    assert batch[0, 1][2] == forced.selected_terminal_indices

    model.reader.null_bias.fill_(100)
    veto = model.forward_sample(sample, ablation=force)
    assert veto.extras["terminal_shortlist"] == info["terminal_shortlist"]
    assert veto.extras["selected_null"] and not veto.selected_terminal_indices
    model.reader.null_bias.fill_(-4)
    model.reader.q_bucket.weight.neg_()
    reference = model.forward_sample(sample)
    assert reference.extras["bucket_index"] == gold_page
    assert torch.equal(reference.pass2_probs, forced.pass2_probs)
    assert reference.selected_terminal_indices == forced.selected_terminal_indices

    model.reader.q_bucket.weight.zero_()
    no_target = replace(sample, memory=replace(sample.memory, valid_terminal_ids=(), valid_paths=()))
    tied = model.forward_sample(no_target, ablation=force)
    assert tied.extras["bucket_tie"] and tied.extras["bucket_margin"] == 0
    assert tied.extras["bucket_index"] == 0 and not tied.extras.get("forced_gold_page")
    single = make_f2_sample(8, condition="M2")
    a, b = model.forward_sample(single), model.forward_sample(single, ablation=force)
    assert "forced_gold_page" not in b.extras and torch.equal(a.logits, b.logits)
    assert a.selected_terminal_indices == b.selected_terminal_indices


def test_revision_case_errors_paired_aliasing_and_false_nulls(monkeypatch):
    def predictions(model, samples, variants, device, **kwargs):
        outputs = {}
        for i, s in enumerate(samples):
            family = int(s.family_id.split("_")[-1])
            case, step = s.meta["case"], s.meta["step"]
            learned = s.meta["tier"] == "learned"
            gold = s.target_ids[s.answer_mask].tolist()
            selected = tuple(j for j, r in enumerate(s.memory.records)
                             if r.record_id in s.memory.valid_terminal_ids)
            pred = gold
            if case == "aliasing" and step == 1 and family in (0, 1):
                # Two empty routes but just one decoded abstention.
                selected, pred = (), [ABSTAIN_ID] if family == 0 else [9]
            elif case == "aliasing" and step == 2 and family == 2:
                selected, pred = (0,) if learned else (), [9]
            elif case == "conflicting_scopes" and learned and family == 3:
                pred = [9]
            for v in range(len(variants)):
                outputs[i, v] = (pred, gold, selected, None, None)
        return outputs

    monkeypatch.setattr(evaluate, "_eval_variants_batch", predictions)
    ablations = {k: evaluate._Families() for k in ("lww", "no_quarantine", "shuffle_proofs")}
    args = dict(split="dev", n_families=4, cfg=CFG, seed=202702)
    result = evaluate._revision(build_model("c4_rtr", CFG), torch.device("cpu"), args, ablations)
    for tier in ("typed", "learned"):
        steps = result[f"{tier}_case_step_acc"]
        assert set(steps) == {f"{c}_s{i}" for c, n in F3_STEPS.items() for i in range(1, n + 1)}
        assert steps["aliasing_s1"] == 0.5 and steps["aliasing_s2"] == 0.75
        errors = result[f"{tier}_case_errors"]
        assert errors["aliasing"] == 3 and errors["conflicting_scopes"] == (2 if tier == "learned" else 0)
        assert set(errors) == set(F3_STEPS)
        assert result[f"{tier}_paired_aliasing_acc"] == 0.25
        assert result[f"{tier}_events"]["aliasing_acc"] == 5 / 8
        assert result[f"{tier}_tier"]["acc"] == (0 if tier == "learned" else 0.25)
        diag = result[f"{tier}_aliasing_diagnostics"]
        assert diag["s1_n"] == diag["s2_n"] == 4
        assert diag["s1_acc"] == 0.5 and diag["s2_acc"] == 0.75
        assert diag["s1_false_null_count"] == diag["s1_selected_null_count"] == 2
        assert diag["s1_false_null_rate"] == 0.5 and diag["s1_abstain_pred_count"] == 1
        assert diag["s2_null_count"] == (3 if tier == "learned" else 4)
        assert diag["s2_null_rate"] == diag["s2_null_count"] / 4
    assert result["aliasing_detection_rate"] == 0.25


def test_v2_tiny_resume_and_dense_horizon(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    args = ["--tiny", "--dev-families", "1", "--lr-total-updates", "4",
            "--out-dir", str(tmp_path), "--ckpt-dir", str(tmp_path)]
    c4 = [*args, "--arm", "c4_rtr", "--eval-every", "1,2"]
    pilot.main([*c4, "--updates", "1", "--keep-opt-ckpt", "--gpu-sec-cap", "0.00001"])
    opt = tmp_path / "c4_rtr_s501.opt.pt"
    saved = torch.load(opt, map_location="cpu", weights_only=True)
    dev = json.loads((tmp_path / "c4_rtr_s501_step_1.json").read_text())
    assert saved["step"] == 1 and saved["optimizer"]["state"] and saved["rng"]["torch"].numel()
    assert saved["train_meta"]["last_eval_wall_sec"] == dev["last_eval_wall_sec"] > 0
    assert not dev["budget_stop"] and dev["pilot_gates"]["P7"] is False
    assert ModelConfig(**saved["cfg"]) == CFG

    pilot.main([*c4, "--updates", "2", "--resume-from", str(opt)])
    assert not opt.exists()
    result = json.loads((tmp_path / "c4_rtr_s501_result.json").read_text())
    rows = result["train_meta"]["updates_log"]
    assert rows[:1] == saved["train_meta"]["updates_log"] and len(rows) == 2
    for row in rows:
        assert 0 < row["dir_grad_norm"] <= 1.00001 and 1 <= row["bucket_tau"] <= 64
    lines = [s for s in capsys.readouterr().out.splitlines() if s.startswith("SCHEDULEURM_PROGRESS:")]
    assert len(lines) == 2 and all("dir_grad_norm=" in s and "bucket_tau=" in s for s in lines)
    assert result["step"] == result["pilot_gate_step"] == 2
    assert result["eval_benchmark_seed"] == 202702
    assert result["H_spent"] == result["allocated_wall_sec"] / 3600 > dev["H_spent"]
    assert result["H_forecast"] == result["arm_gpu_s_forecast"] / 3600
    assert result["arm_gpu_s_forecast"] == pytest.approx(
        result["allocated_wall_sec"] + 1.10 * (2 * result["t_75"] + result["last_eval_wall_sec"]))
    assert set(result["pilot_gates"]) == {f"P{i}" for i in range(1, 8)}
    assert result["pilot_gates"]["P7"] is True
    final = torch.load(tmp_path / "c4_rtr_s501_final_model.pt", map_location="cpu", weights_only=True)
    restored = build_model("c4_rtr", ModelConfig(**final["cfg"]))
    restored.load_state_dict(final["model"])
    assert restored.cfg == CFG and restored.reader._page_tau().item() == rows[-1]["bucket_tau"]

    pilot.main([*args, "--arm", "full_causal", "--updates", "1", "--eval-every", "1"])
    dense = json.loads((tmp_path / "full_causal_s501_result.json").read_text())
    assert dense["planned_total_updates"] == 4 and dense["pilot_gate_step"] == 1
    assert dense["pilot_gates"]["P1"] == (dense["f2_interference"]["M1"]["acc"] >= 0.8)
    assert "dir_grad_norm" not in dense["train_meta"]["updates_log"][0]
