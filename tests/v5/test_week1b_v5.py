"""CPU checks for the Week-1b-v5 singleton anchor and the unchanged C4 route."""

import json
import math
from dataclasses import replace
from itertools import combinations

import pytest
import torch
from torch.nn import functional as F

from meis_v5 import train_week1b_v5 as pilot
from meis_v5.arms import _MemoryReader, _page_sort_key, _proto_sort_key, build_model
from meis_v5.benchmarks.f1_binding import make_f1_isolated_access_sample
from meis_v5.benchmarks.f3_atms_revision import make_c3_capacity_sweep
from meis_v5.config import ModelConfig
from meis_v5.train_week1b_v2 import build_v2_cfg
from meis_v5.train_week1b_v3 import build_v3_cfg
from meis_v5.train_week1b_v4 import build_v4_cfg


CFG = pilot.build_v5_cfg(tiny=True)
WEIGHT = math.sqrt(2.0) / 15.0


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


def test_singleton_config_and_checkpoint_schemas():
    with pytest.raises(ValueError):
        replace(CFG, page_directory_singleton_ce_weight=-0.1)
    for scale in (0.0, -1.0):
        with pytest.raises(ValueError):
            replace(CFG, page_directory_singleton_ce_scale=scale)
    with pytest.raises(ValueError):
        replace(CFG, page_directory_num_prototypes=1, page_directory_mode="legacy")
    with pytest.raises(ValueError):
        replace(CFG, page_directory_supervision="single")

    v4 = build_v4_cfg(tiny=True)
    fields = {"page_directory_singleton_ce_weight": WEIGHT, "page_directory_singleton_ce_scale": 16.0}
    for cfg in (ModelConfig.tiny(), build_v2_cfg(True), build_v3_cfg(True), v4):
        saved = cfg.to_dict()
        assert fields.keys().isdisjoint(saved)
        restored = ModelConfig(**saved)
        assert restored == cfg and restored.page_directory_singleton_ce_weight == 0.0
        state = build_model("c4_rtr", cfg).state_dict()
        build_model("c4_rtr", restored).load_state_dict(state, strict=True)
    assert CFG.to_dict() == {**v4.to_dict(), **fields}
    build_model("c4_rtr", CFG).load_state_dict(build_model("c4_rtr", v4).state_dict(), strict=True)


def _partitions(b, k, target):
    # Enumerate by choosing the target's companions, with the gold page always first.
    others = [i for i in range(2 * b) if i != target]
    pages = [(sorted((*group, target)), [i for i in others if i not in group])
             for group in combinations(others, b - 1)]
    return torch.tensor(pages).reshape(-1, 2, k, b // k)


def _explicit_losses(z, tau, target, groups):
    logits = tau * z[groups].sum(-1) / math.sqrt(groups.size(-1))
    page_scores = logits.logsumexp(-1)  # The two log(K) offsets cancel.
    exh = -page_scores.log_softmax(-1)[:, 0].mean()
    sing = -(16.0 * z).log_softmax(0)[target]
    return exh, sing


def _capture_scores(monkeypatch, reader):
    calls = []
    score = reader._exhaustive_margins_and_scores

    def capture(live, t, records, embedding, address, limit, *, family_id):
        result = score(live, t, records, embedding, address, limit, family_id=family_id)
        calls.append((address.requires_grad, *result))
        return result

    monkeypatch.setattr(reader, "_exhaustive_margins_and_scores", capture)
    return calls


@pytest.mark.parametrize("b,k", [(8, 4), (4, 4), (8, 1)])
def test_bucket_matches_explicit_partitions_and_bf16_autocast(b, k, monkeypatch):
    cfg = replace(CFG, terminal_header_budget=b, page_directory_num_prototypes=k)
    reader = _MemoryReader("c4_rtr", cfg).eval()
    emb = torch.nn.Embedding(cfg.vocab_size, cfg.d_model)
    sample, = make_c3_capacity_sweep([2 * b], 16, seed=8)
    records = sample.memory.records
    priority = _proto_sort_key if k > 1 else _page_sort_key
    order = sorted(range(2 * b), key=lambda i: priority(sample.family_id, records[i]))
    target = next(j for j, i in enumerate(order) if records[i].record_id in sample.memory.valid_terminal_ids)
    keys = torch.tensor([records[i].header_token_ids[-1] for i in order])
    query = torch.randn(cfg.d_model)
    first, valid = reader._first_query(query), reader.valid(query)
    # Hold the input address fixed across autocast modes, including its rounding.
    address = reader.q2(query).bfloat16()
    z = F.normalize(reader.page_key(emb(keys)), dim=-1) @ F.normalize(reader.q_bucket(address.float()), dim=-1)
    exh, sing = _explicit_losses(z, 16.0, target, _partitions(b, k, target))
    calls = _capture_scores(monkeypatch, reader)
    losses = []
    for mixed in (False, True):
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=mixed):
            out = reader._resolve(
                query, emb, sample, None, 1, page_layout="random_balanced",
                precomputed=(first, valid, address if mixed else address.float()),
                supervise_fine_on_gold_bucket=True,
            )
        extras = out["extras"]
        stages = extras["route_stage_losses"]
        assert set(stages) == {"bucket", "terminal"}
        assert stages["bucket"].dtype == torch.float32
        torch.testing.assert_close(stages["bucket"], exh + WEIGHT * sing, rtol=0, atol=1e-6)
        assert extras["dir_exh_softplus"] == pytest.approx(exh.item(), abs=1e-6)
        assert extras["dir_sing_ce"] == pytest.approx(sing.item(), abs=1e-6)
        losses.append(stages["bucket"])
    assert torch.equal(*losses)
    assert len(calls) == 2
    for _, margins, scores, t in calls:
        assert margins.dtype == scores.dtype == torch.float32
        assert t == target and torch.equal(scores, z)


def test_k4_tied_target_gradient_and_fp64_finite_differences(monkeypatch):
    cfg = replace(CFG, terminal_header_budget=8)
    reader = _MemoryReader("c4_rtr", cfg).eval()
    emb = torch.nn.Embedding(cfg.vocab_size, cfg.d_model)
    sample, = make_c3_capacity_sweep([16], 16, seed=8)
    calls = _capture_scores(monkeypatch, reader)

    def bucket(query):
        out = reader._resolve(query, emb, sample, None, 1)
        return out["extras"]["route_stage_losses"]["bucket"]

    tied = bucket(torch.zeros(cfg.d_model))
    _, margins, z, t = calls.pop()
    assert z.count_nonzero() == 0
    grad_exh, = torch.autograd.grad(F.softplus(-margins).mean(), z, retain_graph=True)
    grad, = torch.autograd.grad(tied, z)
    # Each FP32 target gradient accumulates 6,435 contributions.
    assert -grad_exh[t].item() == pytest.approx(math.sqrt(2), rel=1e-4)
    assert (grad_exh[t] - grad[t]).item() == pytest.approx(math.sqrt(2), rel=1e-4)
    assert -grad[t].item() == pytest.approx(2 * math.sqrt(2), rel=1e-4)

    # Move the learned temperature away from 16 to distinguish it from the fixed CE scale.
    with torch.no_grad():
        reader.page_log_tau.fill_(math.log(2.0))
    loss = bucket(torch.randn(cfg.d_model))
    _, _, z, t = calls.pop()
    z.retain_grad()
    loss.backward()
    for p in (reader.page_key.weight, reader.q_bucket.weight, reader.page_log_tau):
        assert p.grad.isfinite().all() and p.grad.norm() > 0

    groups = _partitions(8, 4, t)

    def objective(point):
        exh, sing = _explicit_losses(point[:-1], point[-1], t, groups)
        return exh + WEIGHT * sing

    tau = reader._page_tau().detach()
    point = torch.cat((z.detach(), tau[None])).double()
    steps = 1e-5 * torch.eye(len(point), dtype=torch.float64)
    numeric = torch.stack([(objective(point + h) - objective(point - h)) / 2e-5 for h in steps])
    point.requires_grad_()
    analytical, = torch.autograd.grad(objective(point), point)
    torch.testing.assert_close(analytical, numeric, rtol=0, atol=1e-8)
    actual = torch.cat((z.grad, (reader.page_log_tau.grad / tau)[None]))
    torch.testing.assert_close(actual.double(), numeric, rtol=1e-5, atol=5e-7)


@torch.no_grad()
def test_eval_only_ignores_anchor_labels_and_payloads():
    model = build_model("c4_rtr", CFG).eval()
    v4 = build_model("c4_rtr", build_v4_cfg(True)).eval()
    v4.load_state_dict(model.state_dict())
    sample = make_f1_isolated_access_sample(3)
    memory = sample.memory
    flipped = tuple(replace(r, is_valid_gt=not r.is_valid_gt) for r in memory.records)
    changed = tuple(replace(r, payload_token_ids=tuple(x ^ 1 for x in r.payload_token_ids))
                    for r in memory.records)
    stripped = replace(memory, records=flipped, valid_binding_ids=(), valid_terminal_ids=(), valid_paths=())
    query = torch.randn(CFG.d_model)

    def route(net, mem):
        return net.reader._resolve(query, net.backbone.embedding, replace(sample, memory=mem),
                                   None, 1, eval_only=True)

    base = route(v4, memory)
    assert "route_stage_losses" not in base["extras"]
    for other in (memory, stripped, replace(memory, records=changed)):
        torch.testing.assert_close(route(model, other), base, rtol=0, atol=0)
    supervised = model.forward_sample(sample)
    assert torch.equal(supervised.logits, model.forward_sample(replace(sample, memory=stripped)).logits)
    perturbed = model.forward_sample(replace(sample, memory=replace(memory, records=changed)))
    for key in ("dir_exh_softplus", "dir_sing_ce"):
        assert supervised.extras[key] == perturbed.extras[key]


def test_gold_anchor_and_natural_diagnostics(monkeypatch):
    reader = _MemoryReader("c4_rtr", CFG).eval()
    emb = torch.nn.Embedding(CFG.vocab_size, CFG.d_model)
    sample = make_f1_isolated_access_sample(3)
    memory = sample.memory
    query = torch.randn(CFG.d_model)
    natural = reader._resolve(query, emb, sample, None, 1, eval_only=True)
    alternate = next(r.record_id for i, r in enumerate(memory.records)
                     if r.role == "binding" and i != natural["selected_binding_idx"])
    relabeled = replace(memory, valid_binding_ids=(alternate,),
                        valid_paths=((alternate, memory.valid_terminal_ids[0]),))
    args = (query, emb, replace(sample, memory=relabeled), None, 1)
    v4 = _MemoryReader("c4_rtr", build_v4_cfg(True)).eval()
    v4.load_state_dict(reader.state_dict())
    old = v4._resolve(*args, supervise_fine_on_gold_bucket=True)["extras"]
    calls = _capture_scores(monkeypatch, reader)
    out = reader._resolve(*args, supervise_fine_on_gold_bucket=True)
    extras = out["extras"]
    (gold_grad, gold, z, t), (natural_grad, committed, _, _) = calls
    assert gold_grad and not natural_grad and not torch.equal(gold, committed)
    assert out["selected_binding_idx"] == natural["selected_binding_idx"]
    assert extras["exhaustive_dir_acc"] == (committed > 0).float().mean().item()
    assert extras["exhaustive_dir_mean_margin"] == committed.mean().item()
    stages = extras["route_stage_losses"]
    assert set(stages) == {"bind", "bucket", "terminal"}
    assert "dir_sing_ce" not in old and "dir_exh_softplus" not in old
    for name in ("bind", "terminal"):
        assert torch.equal(stages[name], old["route_stage_losses"][name])
    expected = F.softplus(-gold).mean() - WEIGHT * (16.0 * z).log_softmax(0)[t]
    torch.testing.assert_close(stages["bucket"], expected)
    torch.testing.assert_close(out["route_loss"], torch.stack(list(stages.values())).mean())


def test_tiny_resume_and_progress(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert pilot.ARMS == ("c4_rtr",)
    args = ["--tiny", "--dev-families", "1", "--lr-total-updates", "2", "--eval-every", "0",
            "--out-dir", str(tmp_path), "--ckpt-dir", str(tmp_path)]
    pilot.main([*args, "--updates", "1", "--keep-opt-ckpt"])
    opt = tmp_path / "c4_rtr_s501.opt.pt"
    saved = torch.load(opt, map_location="cpu", weights_only=True)
    assert saved["step"] == 1 and saved["optimizer"]["state"]
    assert saved["cfg"]["page_directory_singleton_ce_weight"] == pytest.approx(WEIGHT)
    assert saved["cfg"]["page_directory_singleton_ce_scale"] == 16.0
    assert saved["train_meta"]["gpu_sec_cap"] == 1800.0
    pilot.main([*args, "--updates", "2", "--resume-from", str(opt)])
    result = json.loads((tmp_path / "c4_rtr_s501_result.json").read_text())
    rows = result["train_meta"]["updates_log"]
    assert len(rows) == 2 and rows[:1] == saved["train_meta"]["updates_log"]
    assert result["train_meta"]["gpu_sec_cap"] == 1800.0
    g0 = result["gate_g0_causality"]
    assert g0["pass"] and g0["future_max_abs_diff"] == g0["cross_doc_max_abs_diff"] == 0.0
    assert g0["rejected_payload_max_abs_diff"] == 0.0
    lines = [s for s in capsys.readouterr().out.splitlines() if s.startswith("SCHEDULEURM_PROGRESS:")]
    assert [line.split()[1] for line in lines] == ["1/1", "2/2"]
    final = torch.load(tmp_path / "c4_rtr_s501_final_model.pt", map_location="cpu", weights_only=True)
    assert final["step"] == 2 and ModelConfig(**final["cfg"]) == CFG
    build_model("c4_rtr", CFG).load_state_dict(final["model"], strict=True)
