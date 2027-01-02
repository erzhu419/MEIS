"""CPU checks for the paired iso-byte C4 directory and flat compressed-key control."""

import json
import math
import random
from dataclasses import replace
from functools import partial

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from meis_v5 import train_w1b_isobyte_k8d64 as pilot
from meis_v5.arms import (
    _MemoryReader, _balanced_binary_matrix, _balanced_partition_indices, _proto_sort_key, build_model,
)
from meis_v5.benchmarks.f1_binding import make_f1_isolated_access_sample
from meis_v5.benchmarks.f3_atms_revision import make_c3_capacity_sweep
from meis_v5.config import ModelConfig
from meis_v5.eval_regime_s import _payload_probe
from meis_v5.train_regime_s import _restore_rng, _rng_state
from meis_v5.train_week1b_v2 import build_v2_cfg
from meis_v5.train_week1b_v3 import build_v3_cfg
from meis_v5.train_week1b_v4 import build_v4_cfg
from meis_v5.train_week1b_v5 import build_v5_cfg


CPU = torch.device("cpu")
WEIGHT = math.sqrt(2.0) / 15.0


@pytest.fixture(autouse=True)
def _cpu():
    threads, state = torch.get_num_threads(), _rng_state(CPU)
    torch.set_num_threads(1)
    torch.manual_seed(501)
    try:
        yield
    finally:
        _restore_rng(state, CPU)
        torch.set_num_threads(threads)


def test_directory_dim_and_legacy_checkpoints():
    with pytest.raises(ValueError):
        replace(build_v5_cfg(True), page_directory_dim=0)
    with pytest.raises(ValueError):
        replace(ModelConfig.tiny(), page_directory_dim=64)
    configs = (ModelConfig.tiny(), build_v2_cfg(True), build_v3_cfg(True), build_v4_cfg(True), build_v5_cfg(True))
    for cfg in configs:
        saved = cfg.to_dict()
        assert cfg.page_directory_dim is None and "page_directory_dim" not in saved
        restored = ModelConfig(**saved)
        assert restored == cfg
        state = build_model("c4_rtr", cfg).state_dict()
        if cfg.page_directory_mode == "legacy":
            assert "reader.page_key.weight" not in state and "reader.q_bucket.weight" not in state
        else:
            assert state["reader.page_key.weight"].shape == (32, 64)
            assert state["reader.q_bucket.weight"].shape == (32, 32)
        build_model("c4_rtr", restored).load_state_dict(state, strict=True)


@pytest.mark.parametrize("tiny,b,width,d_model,d_addr", [(False, 8, 64, 512, 128), (True, 4, 16, 64, 32)])
def test_directory_projection_shapes(tiny, b, width, d_model, d_addr):
    cfg = pilot.build_isobyte_cfg(tiny)
    assert cfg.to_dict() == {**build_v5_cfg(tiny).to_dict(), "page_directory_dim": width,
                             "page_directory_num_prototypes": b}
    assert cfg.terminal_header_budget == b
    assert cfg.page_directory_singleton_ce_scale == pilot.SINGLETON_CE_SCALE == 16.0
    assert cfg.page_directory_singleton_ce_weight == pilot.SINGLETON_CE_WEIGHT == WEIGHT
    reader = _MemoryReader("c4_rtr", cfg)
    assert reader.page_key.weight.shape == (width, d_model)
    assert reader.q_bucket.weight.shape == (width, d_addr)
    assert reader.binding.weight.shape == (d_addr, d_addr)


def test_paired_initialization_and_post_init_rng():
    cfg = replace(pilot.build_isobyte_cfg(True), page_directory_dim=None)
    random.seed(501)
    np.random.seed(501)
    torch.manual_seed(501)
    ref = build_model("c4_rtr", cfg).state_dict()
    expected = random.random(), np.random.rand(), torch.rand(4)
    paired = pilot.build_paired_isobyte_model(501, tiny=True, device=CPU).state_dict()
    assert paired.keys() == ref.keys()
    for name, tensor in ref.items():
        if name in ("reader.page_key.weight", "reader.q_bucket.weight"):
            tensor = tensor[:16]
        assert torch.equal(paired[name], tensor), name
    assert random.random() == expected[0]
    assert np.random.rand() == expected[1]
    assert torch.equal(torch.rand(4), expected[2])


def _indexed_margins(z, tau, target, sides):
    left, right = (tau * z[sides]).logsumexp(-1).unbind(1)
    on_left = (sides[:, 0] == target).any(-1)
    return torch.where(on_left, left - right, right - left)


@torch.no_grad()
def _explicit_margins(reader, emb, sample, order, address, target, sides):
    margins = []
    for block in sides.split(128):
        pages = order[block.flatten(0, 1)].tolist()
        summaries = reader._build_page_summaries(pages, sample.memory.records, emb, family_id=sample.family_id)
        assert summaries.vectors.shape == (len(pages), block.size(-1), reader.page_key.out_features)
        logits = reader._score_pages(summaries, address).view(-1, 2)
        assert summaries.vectors.dtype == logits.dtype == torch.float32
        gold = (block[:, 1] == target).any(-1).long()
        rows = torch.arange(len(block))
        margins.append(logits[rows, gold] - logits[rows, 1 - gold])
    return torch.cat(margins)


@pytest.mark.parametrize("tiny,b,count", [(False, 8, 6435), (True, 4, 35)])
def test_exhaustive_scores_and_bucket_under_autocast(tiny, b, count, monkeypatch):
    with torch.inference_mode():
        P = _balanced_binary_matrix(b, CPU)
    assert P is _balanced_binary_matrix(b, CPU) and not P.is_inference()
    assert P.shape == (count, 2 * b) and P.dtype == torch.float32
    sides = _balanced_partition_indices(b, b, CPU).squeeze(-1)
    assert torch.equal(P, torch.zeros_like(P).scatter_(1, sides[:, 0], 1.0))

    cfg = pilot.build_isobyte_cfg(tiny)
    reader = _MemoryReader("c4_rtr", cfg).eval()
    emb = torch.nn.Embedding(512, cfg.d_model)
    sample, = make_c3_capacity_sweep([2 * b], 16, seed=8)
    records = sample.memory.records
    order = sorted(range(2 * b), key=lambda i: _proto_sort_key(sample.family_id, records[i]))
    target = next(j for j, i in enumerate(order) if records[i].record_id in sample.memory.valid_terminal_ids)
    ids = torch.tensor([records[i].header_token_ids[-1] for i in order])
    query = torch.randn(cfg.d_model)
    # Fix the address before entering autocast so the two directory calls see identical inputs.
    address = reader.q2(query).detach().bfloat16()
    first, valid = reader._first_query(query), reader.valid(query)
    with torch.no_grad():
        keys = F.normalize(reader.page_key(emb(ids)), dim=-1)
        expected_z = keys @ F.normalize(reader.q_bucket(address.float()), dim=-1)
        expected = _indexed_margins(expected_z, 16.0, target, sides)
        sing = -(16.0 * expected_z).log_softmax(0)[target]

    calls = []
    score = reader._exhaustive_margins_and_scores

    def capture(*args, **kwargs):
        calls.append(score(*args, **kwargs))
        return calls[-1]

    monkeypatch.setattr(reader, "_exhaustive_margins_and_scores", capture)
    for mixed in (False, True):
        addr = address if mixed else address.float()
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=mixed):
            out = reader._resolve(query, emb, sample, None, 1, precomputed=(first, valid, addr),
                                  page_layout="random_balanced", supervise_fine_on_gold_bucket=True)
            explicit = _explicit_margins(reader, emb, sample, torch.tensor(order), addr, target, sides)
        margins, z, t = calls.pop()
        assert t == target and torch.equal(z, expected_z)
        assert margins.dtype == z.dtype == torch.float32
        extras = out["extras"]
        stages = extras["route_stage_losses"]
        assert set(stages) == {"bucket", "terminal"} and stages["bucket"].dtype == torch.float32
        assert extras["dir_sing_ce"] == pytest.approx(sing.item(), abs=1e-5)
        for reference in (expected, explicit):
            torch.testing.assert_close(margins, reference, rtol=0, atol=1e-5)
            exh = F.softplus(-reference).mean()
            assert extras["dir_exh_softplus"] == pytest.approx(exh.item(), abs=1e-5)
            torch.testing.assert_close(stages["bucket"], exh + WEIGHT * sing, rtol=0, atol=1e-5)

    for name, value in reader.state_dict().items():
        assert "_BALANCED" not in name and value.shape not in (P.shape, (*sides.shape, 1))
    z.retain_grad()
    stages["bucket"].backward()
    for param in (reader.page_key.weight, reader.q_bucket.weight, reader.page_log_tau):
        assert param.grad.isfinite().all() and param.grad.norm() > 0

    def objective(scores, tau):
        delta = _indexed_margins(scores, tau, target, sides)
        return F.softplus(-delta).mean() - WEIGHT * (16.0 * scores).log_softmax(0)[target]

    scores = z.detach().double().requires_grad_()
    tau = reader._page_tau().detach().double().requires_grad_()
    assert torch.autograd.gradcheck(objective, (scores, tau), eps=1e-5, atol=1e-7, rtol=0)
    dz, dtau = torch.autograd.grad(objective(scores, tau), (scores, tau))
    # FP32 backward sums 6,435 partition rows; compare against FP64 within 2e-5.
    torch.testing.assert_close(z.grad.double(), dz, rtol=1e-4, atol=2e-5)
    torch.testing.assert_close(reader.page_log_tau.grad.double() / tau, dtau, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("tiny", [False, True])
@torch.no_grad()
def test_extreme_singleton_logits(tiny):
    cfg = pilot.build_isobyte_cfg(tiny)
    b = cfg.terminal_header_budget
    reader = _MemoryReader("c4_rtr", cfg)
    emb = torch.nn.Embedding(512, cfg.d_model)
    sample, = make_c3_capacity_sweep([2 * b], 16, seed=8)
    records = sample.memory.records
    ids = [r.header_token_ids[-1] for r in records]
    emb.weight[ids] = 0.0
    emb.weight[ids[:b], 0] = -1.0
    emb.weight[ids[b:], 0] = 1.0
    reader.page_key.weight.copy_(torch.eye(cfg.page_directory_dim, cfg.d_model))
    reader.q_bucket.weight.copy_(torch.eye(cfg.page_directory_dim, cfg.address_dim))
    reader.page_log_tau.fill_(math.log(64.0))
    assert reader._page_tau().item() == 64.0
    with torch.autocast("cpu", dtype=torch.bfloat16):
        margins, z, target = reader._exhaustive_margins_and_scores(
            list(range(2 * b)), 0, records, emb, torch.eye(cfg.address_dim)[0], b,
        )
    assert z.min() == -1 and z.max() == 1
    assert margins.isfinite().all() and margins.min().item() == pytest.approx(-128.0)
    sides = _balanced_partition_indices(b, b, CPU).squeeze(-1)
    torch.testing.assert_close(margins, _indexed_margins(z, 64.0, target, sides), rtol=0, atol=1e-5)


def test_worst_layout_certificate():
    sides = _balanced_partition_indices(8, 8, CPU).squeeze(-1)
    assert len(sides) == 6435
    target = 5
    positive = torch.linspace(-0.05, 0.05, 16, dtype=torch.float64)
    positive[target] = 0.15
    weak = positive.clone()
    weak[target] = 0.06  # Still the largest singleton, but the worst page loses.
    for z, sign in ((positive, 1), (weak, -1), (torch.zeros_like(positive), 0)):
        p = (16.0 * z).softmax(0)
        others = p[torch.arange(16) != target]
        certificate = p[target] + others.sort().values[:7].sum() - 0.5
        assert certificate.sign().item() == sign
        margins = _indexed_margins(z, 16.0, target, sides)
        assert (certificate > 0).item() == (margins > 0).all().item()


@torch.no_grad()
def test_flat_top8_uses_natural_public_scores_and_one_payload(monkeypatch):
    # F1 keeps its registered 8 + 8 header budget even with a tiny backbone.
    cfg = replace(pilot.build_isobyte_cfg(True), address_dim=128, terminal_header_budget=8,
                  page_directory_num_prototypes=8, page_directory_dim=64)
    model = build_model("c4_rtr", cfg).eval()
    reader, emb = model.reader, model.backbone.embedding
    reader.null_bias.fill_(-100.0)
    sample = make_f1_isolated_access_sample(3)
    records = sample.memory.records
    live = [i for i, r in enumerate(records) if r.is_terminal_record]
    assert len(live) == 16
    addresses = []
    with reader.q_bucket.register_forward_pre_hook(lambda _, args: addresses.append(args[0])):
        paged = model.forward_sample(sample)
        conditional = addresses[0]
        addresses.clear()
        flat = model.forward_sample(sample, ablation="flat_top8")
    assert len(addresses) == 1 and torch.equal(addresses[0], conditional)
    ids = torch.tensor([records[i].header_token_ids[-1] for i in live])
    z = F.normalize(reader.page_key(emb(ids)), dim=-1) @ F.normalize(reader.q_bucket(conditional), dim=-1)
    # The isolated F1 terminals are already in sorted page order.
    logits = (16.0 * z.view(2, 8)).logsumexp(-1) - math.log(8)
    torch.testing.assert_close(paged.extras["bucket_logits"], logits, rtol=0, atol=1e-5)
    expected = tuple(live[j] for j in z.topk(8).indices.tolist())
    extras = flat.extras
    assert extras["flat_top8_active"] and "bucket_index" not in extras
    assert "bucket" not in extras["route_stage_losses"]
    assert extras["flat_top8_indices"] == extras["pass2_indices"] == expected
    assert extras["inspected_headers_pass2_new"] == 8 and extras["inspected_headers_total"] == 16
    assert flat.selected_binding_idx == paged.selected_binding_idx
    assert len(flat.selected_terminal_indices) == 1 and flat.selected_terminal_indices[0] in expected
    batch = model.forward_eval_batch([sample], [(None, None), ("flat_top8", None)])
    for j, out in enumerate((paged, flat)):
        assert batch[0, j] == (out.logits[sample.answer_mask].argmax(-1).tolist(),
                               sample.target_ids[sample.answer_mask].tolist(), out.selected_terminal_indices,
                               None, None)

    monkeypatch.setattr(model, "forward_sample", partial(model.forward_sample, ablation="flat_top8"))
    g0 = {"pass": True}
    _payload_probe(model, sample, g0)
    assert g0["pass"] and g0["rejected_payload_max_abs_diff"] == 0.0
    reader.null_bias.fill_(100.0)
    null = model.forward_sample(sample)
    assert null.extras["selected_null"] and null.selected_terminal_indices == ()


@pytest.mark.parametrize("cfg,n", [
    (replace(build_v5_cfg(True), terminal_header_budget=8), 16),
    (pilot.build_isobyte_cfg(True), 7),
])
@torch.no_grad()
def test_flat_top8_requires_two_full_singleton_pages(cfg, n):
    model = build_model("c4_rtr", cfg).eval()
    sample, = make_c3_capacity_sweep([n], 16, seed=8)
    with pytest.raises(ValueError, match="flat_top8"):
        model.forward_sample(sample, ablation="flat_top8")


def test_tiny_resume_and_progress(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert pilot.ARMS == ("c4_rtr",)
    args = ["--tiny", "--dev-families", "1", "--lr-total-updates", "2", "--eval-every", "0",
            "--out-dir", str(tmp_path), "--ckpt-dir", str(tmp_path)]
    pilot.main([*args, "--updates", "1", "--keep-opt-ckpt"])
    opt = tmp_path / "c4_rtr_s501.opt.pt"
    saved = torch.load(opt, map_location="cpu", weights_only=True)
    assert saved["step"] == 1 and saved["optimizer"]["state"]
    assert saved["cfg"]["page_directory_dim"] == 16
    assert saved["cfg"]["page_directory_num_prototypes"] == 4
    assert saved["train_meta"]["gpu_sec_cap"] == 1800.0
    monkeypatch.setattr(pilot, "build_paired_isobyte_model", lambda *a, **kw: pytest.fail("resume reinitialized"))
    pilot.main([*args, "--updates", "2", "--resume-from", str(opt)])
    result = json.loads((tmp_path / "c4_rtr_s501_result.json").read_text())
    rows = result["train_meta"]["updates_log"]
    assert len(rows) == 2 and rows[:1] == saved["train_meta"]["updates_log"]
    assert result["train_meta"]["gpu_sec_cap"] == 1800.0
    lines = [s for s in capsys.readouterr().out.splitlines() if s.startswith("SCHEDULEURM_PROGRESS:")]
    assert [line.split()[1] for line in lines] == ["1/1", "2/2"]
    final = torch.load(tmp_path / "c4_rtr_s501_final_model.pt", map_location="cpu", weights_only=True)
    assert final["step"] == 2 and final["cfg"] == saved["cfg"] == pilot.build_isobyte_cfg(True).to_dict()
    build_model("c4_rtr", ModelConfig(**final["cfg"])).load_state_dict(final["model"], strict=True)
