"""CPU invariants for the two Week-1b-v3 readers."""

import json
import math
from dataclasses import asdict, replace

import pytest
import torch
from torch.nn import functional as F

from meis_v5 import eval_regime_s as evaluate
from meis_v5 import train_week1b_v3 as pilot
from meis_v5.arms import (
    _MemoryReader, _RelationalHeaderLayer, _balanced_sign_matrix, _public_header_roles,
    _query_public_fields, build_model,
)
from meis_v5.benchmarks.f1_binding import make_f1_isolated_access_sample, make_f1_sample
from meis_v5.benchmarks.f2_interference import make_f2_sample
from meis_v5.benchmarks.f3_atms_revision import (
    ABSTAIN_ID, CONFIRM, EDGE, make_c3_capacity_sweep, make_f3_sample,
)
from meis_v5.config import PAD_ID, ModelConfig
from meis_v5.train_week1b_v2 import build_v2_cfg


CFG = pilot.build_v3_cfg(tiny=True)
CPU = torch.device("cpu")
READERS = ("c4_rtr", "direct_ptr")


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


def test_legacy_checkpoint_configs_and_modules():
    v3 = {"page_directory_train_layout", "page_directory_supervision", "role_specific_matching", "page_directory_num_prototypes",
          "page_directory_singleton_ce_weight", "page_directory_singleton_ce_scale", "page_directory_dim"}
    v2 = {"page_directory_mode", "header_encoder_mode", "gate_genuine_bindings",
          "page_directory_tau_init", "page_directory_tau_min", "page_directory_tau_max"}
    for cfg, omitted in ((ModelConfig.tiny(), v2 | v3), (build_v2_cfg(tiny=True), v3)):
        saved = {k: v for k, v in asdict(cfg).items() if k not in omitted}
        assert cfg.to_dict() == saved
        model = build_model("c4_rtr", ModelConfig(**saved))
        assert model.cfg == cfg
        assert not any(hasattr(model.reader, name) for name in
                       ("hdr_rel_attn", "field_scope", "field_entity", "lambda_scope", "lambda_entity"))
        model.load_state_dict(build_model("c4_rtr", cfg).state_dict())
    for field in ("header_encoder_mode", "page_directory_train_layout", "page_directory_supervision"):
        with pytest.raises(ValueError):
            replace(CFG, **{field: "unknown"})


@pytest.mark.parametrize("b,count", [(4, 35), (8, 6435)])
def test_balanced_margins_against_explicit_pages_and_moments(b, count):
    with torch.inference_mode():
        signs = _balanced_sign_matrix(b, CPU)
    assert signs is _balanced_sign_matrix(b, CPU)
    assert signs.dtype == torch.float32 and signs.shape == (count, 2 * b)
    assert (signs[:, 0] == 1).all() and (signs.abs() == 1).all()
    assert (signs.sum(1) == 0).all() and signs.unique(dim=0).size(0) == count

    # Exercise both reader widths without instantiating a full decoder.
    cfg = pilot.build_v3_cfg(tiny=b == 4)
    reader = _MemoryReader("c4_rtr", cfg).eval()
    emb = torch.nn.Embedding(CFG.vocab_size, cfg.d_model)
    sample, = make_c3_capacity_sweep([2 * b], 16, seed=8)
    records = sample.memory.records
    live = tuple(range(2 * b))
    t = next(i for i in live if records[i].record_id in sample.memory.valid_terminal_ids)
    query = torch.randn(cfg.d_model)
    with torch.no_grad():
        address = reader.q2(query)
        margins = reader._exhaustive_margins(live, t, records, emb, address, b)
        assert margins.dtype == torch.float32 and margins.shape == (count,)
        delta = margins * signs[:, t]
        rows = torch.randperm(count)[:64]
        explicit = []
        for row in signs[rows]:
            pages = [(row == value).nonzero().flatten().tolist() for value in (1, -1)]
            logits = reader._score_pages(reader._build_page_summaries(pages, records, emb), address)
            explicit.append(logits[0] - logits[1])
        torch.testing.assert_close(delta[rows], torch.stack(explicit), rtol=0, atol=1e-5)

        keys = torch.tensor([r.header_token_ids[-1] for r in records])
        z = F.normalize(reader.page_key(emb(keys)), dim=-1) @ F.normalize(reader.q_bucket(address), dim=-1)
        distractors = z[torch.arange(2 * b) != t]
        scale = reader._page_tau() / math.sqrt(b)
        mean = scale * (z[t] - distractors.mean())
        sd = scale * math.sqrt(2 * b) * distractors.std(unbiased=False)
        torch.testing.assert_close(margins.mean(), mean, rtol=0, atol=1e-5)
        torch.testing.assert_close(margins.std(unbiased=False), sd, rtol=0, atol=1e-5)
        rounded = address.bfloat16()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            mixed = reader._exhaustive_margins(live, t, records, emb, rounded, b)
        assert torch.equal(mixed, reader._exhaustive_margins(live, t, records, emb, rounded.float(), b))
        natural = reader._resolve(query, emb, sample, None, 1, eval_only=True)["extras"]
        assert len(natural["pass2_indices"]) == b and "exhaustive_dir_acc" not in natural

    info = reader._resolve(query, emb, sample, None, 1)["extras"]
    loss = info["route_stage_losses"]["bucket"]
    torch.testing.assert_close(loss, F.softplus(-margins).mean())
    assert info["exhaustive_dir_acc"] == pytest.approx((margins > 0).float().mean().item())
    assert info["exhaustive_dir_mean_margin"] == pytest.approx(margins.mean().item())
    loss.backward()
    for p in (reader.page_key.weight, reader.q_bucket.weight, reader.page_log_tau):
        assert p.grad.isfinite().all() and p.grad.norm() > 0
    assert all(tensor.shape != signs.shape for tensor in reader.state_dict().values())


@torch.no_grad()
def test_partial_and_multi_target_directories_use_single_partition_ce():
    model = build_model("c4_rtr", CFG).eval()
    for sample, targets in zip(make_c3_capacity_sweep([7, 8], 16, seed=1), [("0",), ("0", "1")]):
        sample = replace(sample, memory=replace(sample.memory, valid_terminal_ids=targets))
        info = model.forward_sample(sample).extras
        assert "exhaustive_dir_acc" not in info
        torch.testing.assert_close(info["route_stage_losses"]["bucket"],
                                   -info["bucket_logits"].log_softmax(0)[0])


@torch.no_grad()
def test_training_pages_ignore_target_and_payload(monkeypatch):
    model = build_model("c4_rtr", CFG).train()
    sample = make_f2_sample(21, condition="M4")
    records = sample.memory.records
    alternate = next(r.record_id for r in records if r.record_id not in sample.memory.valid_terminal_ids)
    changed = tuple(replace(r, payload_token_ids=tuple(t ^ 1 for t in r.payload_token_ids)) for r in records)
    pages = []
    build = model.reader._build_page_summaries

    def capture(layout, records, embedding):
        pages.append(layout)
        return build(layout, records, embedding)

    monkeypatch.setattr(model.reader, "_build_page_summaries", capture)
    live_phys = list(range(len(records)))
    state = torch.get_rng_state()
    shuffled = [live_phys[i] for i in torch.randperm(len(live_phys)).tolist()]
    expected = [tuple(shuffled[:8]), tuple(shuffled[8:])]
    for memory in (sample.memory, replace(sample.memory, valid_terminal_ids=(alternate,)),
                   replace(sample.memory, records=changed)):
        torch.set_rng_state(state)
        row, = model.forward_train_batch([replace(sample, memory=memory)])
        assert pages[-1] == expected
        info = row["extras"]
        assert info["pass2_indices"] == expected[info["bucket_index"]]


@pytest.mark.parametrize("variant", ["random_balanced_pages", "rank_stratified_pages"])
def test_m7_matched_physical_and_stratified_pages(variant):
    reader = build_model("c4_rtr", CFG).eval().reader
    sample = make_f2_sample(21, condition="M7")
    raw_pages, layouts = [], []
    for world in (sample, evaluate.counterfactual(sample)):
        records = world.memory.records
        keys = [r.header_token_ids[-1] for r in records]
        live_phys = list(range(len(keys)))
        order = sorted(live_phys, key=keys.__getitem__)
        pages = reader._partition_live_terminals(live_phys, 8, world, variant, False, True, records)
        assert list(map(len, pages)) == [8, 8]
        assert sorted(i for page in pages for i in page) == live_phys
        assert [i for page in pages for i in page] != order
        if variant == "rank_stratified_pages":
            for page in pages:
                assert len(set(order[:8]) & set(page)) == len(set(order[8:]) & set(page)) == 4
        raw_pages.append(pages)
        layouts.append([[keys[i] for i in page] for page in pages])
    if variant == "random_balanced_pages":
        # M7 counterfactual twins receive identical physical record-to-page assignments.
        assert raw_pages[0] == raw_pages[1]
    else:
        # rank_stratified_pages is defined by current key ranks (4 low + 4 high per page)
        # for isolated/M4 evaluation; random_balanced_pages is the physical-matched M7 layout.
        assert layouts[0] == layouts[1]


@torch.no_grad()
def test_factored_relation_matches_explicit_per_pair_values():
    d = CFG.address_dim
    layer = _RelationalHeaderLayer(d, nhead=4, d_ff=2 * d)
    layer.eq_bias.copy_(torch.linspace(-1, 1, 4))
    x = torch.randn(2, 5, d)
    ids = torch.tensor([[3, 2, 3, 2, 2], [4, 4, 2, 0, 0]])
    keep = ids != PAD_ID
    rel = ((ids[:, :, None] == ids[:, None, :]) & keep[:, :, None] & keep[:, None, :]
           & ~torch.eye(ids.size(1), dtype=torch.bool)).float()
    actual = layer(x, rel, keep)
    x = x + rel.amax(-1, keepdim=True) * layer.eq_resid
    q, k, v = (h.unflatten(-1, (4, -1)).transpose(1, 2)
               for h in layer.qkv(layer.norm1(x)).chunk(3, dim=-1))
    scores = q @ k.transpose(-2, -1) / math.sqrt(d // 4) + layer.eq_bias[None, :, None, None] * rel[:, None]
    attn = scores.masked_fill(~keep[:, None, None, :], -torch.inf).softmax(-1)
    attn = attn.masked_fill(~keep[:, None, :, None], 0)
    values = v[:, :, None] + rel[:, None, :, :, None] * layer.eq_val[None, :, None, None]
    y = (attn[..., None] * values).sum(-2)
    x = x + layer.out(y.transpose(1, 2).flatten(-2))
    expected = x + layer.fc2(F.silu(layer.fc1(layer.norm2(x))))
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)


@pytest.mark.parametrize("arm", READERS)
@torch.no_grad()
def test_public_roles_and_padding(arm):
    model = build_model(arm, CFG)
    reader, emb = model.reader, model.backbone.embedding
    assert not hasattr(reader, "hdr_local") and not hasattr(reader, "hdr_attn")
    worlds = [make_f3_sample(17, case=case, step=step)
              for case, step in (("aliasing", 1), ("aliasing", 2), ("alternative", 1))]
    records = tuple(next(r for r in s.memory.records if r.record_id == "C") for s in worlds)
    alone = reader.encode_addresses(records[:1], emb)
    emb.weight[PAD_ID].fill_(42)
    captured = []
    reader.hdr_rel_attn.register_forward_pre_hook(lambda _, args: captured.append(args[1]))
    mixed = reader.encode_addresses(records, emb)
    assert (alone[0] - mixed[0]).abs().max() < 1e-5
    assert len(records[-1].header_token_ids) == 17
    for record, rel, pairs in zip(records, captured[0], (0, 1, 2)):
        header = record.header_token_ids
        roles = _public_header_roles(header)
        assert roles[:5] == (1, 2, 3, 4, 5) and len(roles) == len(header)
        assert header[1] == header[2] and rel[1, 2] == 0
        groups = [i + 2 for i, token in enumerate(header) if token == EDGE]
        assert groups == [i for i, role in enumerate(roles) if role == 8]
        assert rel[groups][:, groups].sum() == 2 * pairs
        expected = torch.zeros_like(rel)
        for i, token in enumerate(header):
            for j, other in enumerate(header):
                expected[i, j] = i != j and token == other and roles[i] == roles[j]
        assert torch.equal(rel, expected)


@pytest.mark.parametrize("arm", READERS)
@torch.no_grad()
def test_field_penalties_and_learned_policy_isolation(arm):
    model = build_model(arm, CFG).eval()
    reader, emb = model.reader, model.backbone.embedding

    def penalty(sample):
        records = sample.memory.records
        return reader._field_match_penalty(tuple(range(len(records))), records,
                                           _query_public_fields(sample), emb)

    confirm = make_f3_sample(4, case="alternative", step=3, tier="learned")
    assert confirm.input_ids[0, confirm.memory.query_start_idx + 1] == CONFIRM
    target = next(r for r in confirm.memory.records if r.record_id == "C")
    assert _query_public_fields(confirm) == target.header_token_ids[:2]
    assert (penalty(confirm) > 0).sum() == len(confirm.memory.records) - 1
    for sample in (make_f1_sample(3), make_f1_isolated_access_sample(3),
                   make_f2_sample(3, condition="M4"), *make_c3_capacity_sweep([16, 256], 16, 3)):
        assert penalty(sample).count_nonzero() == 0

    sample = make_f3_sample(3, case="conflicting_scopes", step=2, tier="learned")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        costs = penalty(sample)
    by_id = {r.record_id: i for i, r in enumerate(sample.memory.records)}
    assert costs.dtype == torch.float32 and costs[by_id["X"]] == 0.0 and costs[by_id["C"]] > 0
    out = model.forward_sample(sample)
    g0 = {"pass": True}
    evaluate._payload_probe(model, sample, g0)
    assert g0["pass"] and g0["rejected_payload_max_abs_diff"] == 0.0
    records = tuple(replace(r, is_valid_gt=not r.is_valid_gt) for r in sample.memory.records)
    stripped = replace(sample.memory, records=records, eligible_mask=(False,) * len(records),
                       query_scope_id="wrong", query_entity_id="wrong",
                       valid_binding_ids=(), valid_terminal_ids=(), valid_paths=())
    other = model.forward_sample(replace(sample, memory=stripped))
    assert torch.equal(out.logits, other.logits)
    assert out.selected_terminal_indices == other.selected_terminal_indices

    # Only the mismatched record loses log odds against NULL.
    def log_odds(result):
        p = result.pass2_probs if arm == "c4_rtr" else result.pass1_probs
        return p[:-1].log() - p[-1].log()

    reader.lambda_scope.zero_()
    reference = model.forward_sample(sample)
    torch.testing.assert_close(log_odds(reference) - log_odds(out), costs, rtol=0, atol=1e-5)


@pytest.mark.parametrize("arm", READERS)
@torch.no_grad()
def test_forward_parity_and_random_gold_page(arm):
    samples = [make_f1_isolated_access_sample(9), make_f2_sample(22, condition="M4"),
               make_f3_sample(6, case="conflicting_scopes", step=2, tier="learned"),
               make_f3_sample(5, case="aliasing", step=2)]
    model = build_model(arm, CFG).eval()
    # Ensure the forced-page check actually overrides a miss on the isolated sample.
    if arm == "c4_rtr":
        info = model.forward_sample(samples[0], ablation="force_gold_page_only_random").extras
        if info["bucket_index"] == info["forced_bucket_index"]:
            model.reader.q_bucket.weight.neg_()
    rows = model.forward_train_batch(samples, teacher_route=False)
    variants = [(None, None), ("random_balanced_pages", None), ("rank_stratified_pages", None),
                ("force_gold_page_only_random", None)]
    results = model.forward_eval_batch(samples, variants)
    for i, (sample, row) in enumerate(zip(samples, rows)):
        outputs = [model.forward_sample(sample, ablation=v) for v, _ in variants]
        for j, out in enumerate(outputs):
            pred, gold, selected, *_ = results[i, j]
            assert pred == out.logits[sample.answer_mask].argmax(-1).tolist()
            assert gold == row["answer_targets"].tolist() and selected == out.selected_terminal_indices
        base, random, _, forced = outputs
        assert base.selected_terminal_indices == row["selected_terminal_indices"]
        torch.testing.assert_close(base.logits[sample.answer_mask], row["answer_logits"], rtol=1e-4, atol=1e-5)
        if arm == "c4_rtr" and "bucket_index" in random.extras:
            for key in ("bucket_index", "bucket_logits", "bucket_probs"):
                assert torch.equal(torch.as_tensor(random.extras[key]), torch.as_tensor(forced.extras[key]))
            assert forced.selected_binding_idx == random.selected_binding_idx
            assert torch.equal(forced.pass1_probs, random.pass1_probs)
            if i == 0:
                assert random.extras["bucket_index"] != forced.extras["forced_bucket_index"]
            assert forced.extras["forced_gold_page"] and forced.pass2_probs.numel() == 9
            assert len(random.extras["pass2_indices"]) == len(forced.extras["pass2_indices"]) == 8
            assert any(sample.memory.records[k].record_id in sample.memory.valid_terminal_ids
                       for k in forced.extras["pass2_indices"])
    if arm == "c4_rtr":
        model.reader.null_bias.fill_(100)
        assert model.forward_sample(samples[0], ablation=variants[-1][0]).extras["selected_null"]


def test_revision_pairs_other_errors_and_dense_abstention(monkeypatch):
    def predictions(model, samples, variants, device, **kwargs):
        outputs = {}
        for i, sample in enumerate(samples):
            family = int(sample.family_id.split("_")[-1])
            case, step = sample.meta["case"], sample.meta["step"]
            gold = sample.target_ids[sample.answer_mask].tolist()
            pred = gold
            if case == "conflicting_scopes" and family == step:
                pred = [ABSTAIN_ID]
            elif case == "aliasing" and step == 1 and family == 0:
                pred = [ABSTAIN_ID]
            elif case == "chain" and family == 0:
                pred = [PAD_ID]
            for v in range(len(variants)):
                outputs[i, v] = (pred, gold, (), None, None)
        return outputs

    monkeypatch.setattr(evaluate, "_eval_variants_batch", predictions)
    ablations = {k: evaluate._Families() for k in ("lww", "no_quarantine", "shuffle_proofs")}
    args = dict(split="dev", n_families=4, cfg=CFG, seed=202702)
    result = evaluate._revision(build_model("full_causal", CFG), CPU, args, ablations)
    for tier in ("typed", "learned"):
        assert result[f"{tier}_paired_conflicting_scopes_acc"] == 0.5
        assert result[f"{tier}_other_17_events_errors"] == 2
        diag = result[f"{tier}_aliasing_diagnostics"]
        assert diag["s1_selected_null_count"] is None
        assert diag["s1_false_null_count"] == 1 and diag["s1_false_null_rate"] == 0.25


def test_tiny_resume_and_progress(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert pilot.ARMS == READERS
    args = ["--tiny", "--arm", "c4_rtr", "--dev-families", "1", "--lr-total-updates", "2",
            "--eval-every", "1,2", "--out-dir", str(tmp_path), "--ckpt-dir", str(tmp_path)]
    pilot.main([*args, "--updates", "1", "--keep-opt-ckpt", "--gpu-sec-cap", "0.00001"])
    opt = tmp_path / "c4_rtr_s501.opt.pt"
    saved = torch.load(opt, map_location="cpu", weights_only=True)
    assert saved["step"] == 1 and saved["optimizer"]["state"] and ModelConfig(**saved["cfg"]) == CFG
    dev = json.loads((tmp_path / "c4_rtr_s501_step_1.json").read_text())
    assert not dev["budget_stop"] and not dev["pilot_gates"]["P7"]
    assert saved["train_meta"]["last_dev_gates"]["P7"]
    assert dev["arm_gpu_s_forecast"] == pytest.approx(
        dev["allocated_wall_sec"] + 1.10 * (dev["t_75"] + dev["last_eval_wall_sec"]))

    pilot.main([*args, "--updates", "2", "--resume-from", str(opt)])
    result = json.loads((tmp_path / "c4_rtr_s501_result.json").read_text())
    rows = result["train_meta"]["updates_log"]
    assert len(rows) == 2 and rows[:1] == saved["train_meta"]["updates_log"]
    assert result["allocated_wall_sec"] == result["arm_gpu_s_forecast"] > dev["allocated_wall_sec"]
    progress = [s for s in capsys.readouterr().out.splitlines() if s.startswith("SCHEDULEURM_PROGRESS:")]
    assert len(progress) == 2
    for row, line in zip(rows, progress):
        assert 0 < row["dir_grad_norm"] <= 1.00001 and 1 <= row["bucket_tau"] <= 64
        assert 0 < row["lambda_scope"] <= 8 and 0 < row["lambda_entity"] <= 8
        assert 0 <= row["eq_bias_abs_mean"] < math.inf
        for name in ("dir_grad_norm", "bucket_tau", "lambda_scope", "lambda_entity", "eq_bias_abs_mean"):
            assert f"{name}=" in line
    final = torch.load(tmp_path / "c4_rtr_s501_final_model.pt", map_location="cpu", weights_only=True)
    restored = build_model("c4_rtr", ModelConfig(**final["cfg"]))
    restored.load_state_dict(final["model"])
    assert restored.cfg == CFG and restored.reader._page_tau().item() == rows[-1]["bucket_tau"]
