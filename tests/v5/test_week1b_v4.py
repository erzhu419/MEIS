"""CPU invariants for the Week-1b-v4 balanced prototype directory."""

import json
import math
from dataclasses import asdict, replace

import pytest
import torch
from torch.nn import functional as F

from meis_v5 import eval_regime_s as evaluate
from meis_v5 import train_week1b_v4 as pilot
from meis_v5.arms import (
    _MemoryReader, _balanced_partition_indices, _balanced_sign_matrix, _page_sort_key,
    _proto_sort_key, build_model,
)
from meis_v5.benchmarks.f1_binding import make_f1_isolated_access_sample, make_f1_sample
from meis_v5.benchmarks.f2_interference import make_f2_sample
from meis_v5.benchmarks.f3_atms_revision import make_c3_capacity_sweep
from meis_v5.config import PAD_ID, ModelConfig
from meis_v5.train_week1b_v2 import build_v2_cfg
from meis_v5.train_week1b_v3 import build_v3_cfg


CFG = pilot.build_v4_cfg(tiny=True)
CPU = torch.device("cpu")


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


def test_prototype_config_and_checkpoint_schemas():
    for k in (0, 3):
        with pytest.raises(ValueError):
            replace(CFG, page_directory_num_prototypes=k)
        with pytest.raises(ValueError):
            _balanced_partition_indices(4, k, CPU)
    with pytest.raises(ValueError):
        replace(CFG, page_directory_mode="legacy")

    v3 = build_v3_cfg(tiny=True)
    for cfg in (ModelConfig.tiny(), build_v2_cfg(tiny=True), v3):
        saved = cfg.to_dict()
        assert "page_directory_num_prototypes" not in saved
        restored = ModelConfig(**saved)
        assert restored == cfg and restored.page_directory_num_prototypes == 1
        state = build_model("c4_rtr", cfg).state_dict()
        build_model("c4_rtr", restored).load_state_dict(state, strict=True)
    assert v3.to_dict() == {k: v for k, v in asdict(v3).items() if k not in {
        "page_directory_num_prototypes", "page_directory_singleton_ce_weight", "page_directory_singleton_ce_scale",
        "page_directory_dim",
    }}
    assert CFG.to_dict() == {**v3.to_dict(), "page_directory_num_prototypes": 4}
    build_model("c4_rtr", CFG).load_state_dict(build_model("c4_rtr", v3).state_dict(), strict=True)


@pytest.mark.parametrize("b,k,count", [(8, 4, 6435), (4, 2, 35), (4, 4, 35)])
@torch.no_grad()
def test_indexed_margins_match_all_explicit_partitions(b, k, count):
    with torch.inference_mode():
        index = _balanced_partition_indices(b, k, CPU)
    assert index is _balanced_partition_indices(b, k, CPU)
    assert index.dtype == torch.long and not index.is_inference()
    assert index.shape == (count, 2, k, b // k)
    signs = _balanced_sign_matrix(b, CPU)
    sides = torch.stack([(signs == s).nonzero()[:, 1].view(count, b) for s in (1, -1)], dim=1)
    assert torch.equal(index.flatten(2), sides)

    cfg = replace(CFG, terminal_header_budget=b, page_directory_num_prototypes=k)
    reader = _MemoryReader("c4_rtr", cfg).eval()
    emb = torch.nn.Embedding(cfg.vocab_size, cfg.d_model)
    sample, = make_c3_capacity_sweep([2 * b], 16, seed=8)
    records, family = sample.memory.records, sample.family_id
    live = list(reversed(range(2 * b)))
    canon = sorted(live, key=lambda i: _proto_sort_key(family, records[i]))
    t = canon[b + 1]
    address = torch.randn(cfg.address_dim).bfloat16()
    for mixed in (False, True):
        query = address if mixed else address.float()
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=mixed):
            margins = reader._exhaustive_margins(live, live.index(t), records, emb, query, b, family_id=family)
            assert margins.shape == (count,) and margins.dtype == torch.float32
            deltas = []
            for block in sides.split(128):
                pages = torch.tensor(canon)[block.flatten(0, 1)].tolist()
                summaries = reader._build_page_summaries(pages, records, emb, family_id=family)
                scores = reader._score_pages(summaries, query).view(-1, 2)
                assert summaries.vectors.dtype == scores.dtype == torch.float32
                deltas.append(scores[:, 0] - scores[:, 1])
        expected = signs[:, canon.index(t)] * torch.cat(deltas)
        torch.testing.assert_close(margins, expected, rtol=0, atol=1e-5)
        if not mixed:
            baseline = margins
        else:
            torch.testing.assert_close(margins, baseline, rtol=0, atol=1e-5)
    for tensor in (*reader.buffers(), *reader.state_dict().values()):
        assert tensor.shape not in (index.shape, signs.shape)


@torch.no_grad()
def _orthogonal_directory():
    cfg = replace(CFG, terminal_header_budget=8)
    reader = _MemoryReader("c4_rtr", cfg)
    emb = torch.nn.Embedding(cfg.vocab_size, cfg.d_model)
    sample, = make_c3_capacity_sweep([16], 16, seed=8)
    records = sample.memory.records
    emb.weight[[r.header_token_ids[-1] for r in records]] = torch.eye(16, cfg.d_model)
    reader.page_key.weight.copy_(torch.eye(cfg.address_dim, cfg.d_model))
    reader.q_bucket.weight.copy_(torch.eye(cfg.address_dim))
    return reader, emb, records


def test_exhaustive_gradient_wrt_scores_and_log_tau():
    reader, emb, records = _orthogonal_directory()
    live = sorted(range(16), key=lambda i: _proto_sort_key("", records[i]))
    # A unit query with first 16 coordinates z makes the projected dot products exactly z.
    z = torch.linspace(-0.25, 0.15, 16, requires_grad=True)
    query = torch.cat((z, (1 - z.square().sum()).sqrt()[None], torch.zeros(CFG.address_dim - 17)))
    margins = reader._exhaustive_margins(live, 5, records, emb, query, 8)
    F.softplus(-margins).mean().backward()
    for p in (reader.page_key.weight, reader.q_bucket.weight, reader.page_log_tau):
        assert p.grad.isfinite().all() and p.grad.norm() > 0

    idx = torch.tensor(live)[_balanced_partition_indices(8, 4, CPU)]
    sign = _balanced_sign_matrix(8, CPU)[:, 5]

    def loss(point):
        scores = point[-1].exp() * point[idx].sum(-1) / math.sqrt(2)
        pos, neg = scores.logsumexp(-1).unbind(1)
        return F.softplus(-sign * (pos - neg)).mean()

    point = torch.cat((z.detach(), reader.page_log_tau.detach()[None])).double()
    steps = 1e-5 * torch.eye(len(point), dtype=torch.float64)
    numeric = torch.stack([(loss(point + h) - loss(point - h)) / 2e-5 for h in steps])
    actual = torch.cat((z.grad, reader.page_log_tau.grad[None]))
    # Each z gradient accumulates 6,435 contributions in FP32.
    torch.testing.assert_close(actual, numeric.float(), rtol=1e-5, atol=1e-5)


@torch.no_grad()
def test_orthogonal_margin_and_partial_prototype_occupancy():
    reader, emb, records = _orthogonal_directory()
    basis = torch.eye(CFG.address_dim)
    live = list(range(16))
    margins = reader._exhaustive_margins(live, 3, records, emb, basis[3], 8)
    ideal = math.log((math.exp(16 / math.sqrt(2)) + 3) / 4)
    torch.testing.assert_close(margins, torch.full_like(margins, ideal), atol=1e-4, rtol=0)

    emb.weight[PAD_ID].fill_(1e4)
    for size, occupancy in ((3, [1, 1, 1, 0]), (5, [2, 1, 1, 1])):
        partial = live[8:8 + size]
        summaries = reader._build_page_summaries([live[:8], partial, []], records, emb)
        assert summaries.vectors.shape == (3, 4, CFG.address_dim)
        assert summaries.valid_mask.dtype == torch.bool
        assert summaries.valid_mask.tolist() == [[True] * 4, [n > 0 for n in occupancy], [False] * 4]
        ordered = sorted(partial, key=lambda i: _proto_sort_key("", records[i]))
        start = 0
        for j, n in enumerate(occupancy):
            if n:
                expected = basis[ordered[start:start + n]].sum(0) / math.sqrt(n)
                torch.testing.assert_close(summaries.vectors[1, j], expected)
                start += n
        assert summaries.vectors[~summaries.valid_mask].count_nonzero() == 0
        summaries.vectors[~summaries.valid_mask] = 100
        scores = reader._score_pages(summaries, basis[ordered[0]])
        valid = min(size, 4)
        expected = math.log((math.exp(16 / math.sqrt(occupancy[0])) + valid - 1) / valid)
        assert scores[0] == 0 and scores[1].item() == pytest.approx(expected, abs=1e-5)
        assert scores[2] == -torch.inf


@torch.no_grad()
def test_record_and_prototype_membership_across_reorderings_and_m7():
    reader, emb, _ = _orthogonal_directory()

    def memberships(sample, layout):
        records = sample.memory.records
        live = [i for i, r in enumerate(records) if r.is_terminal_record]
        pages = reader._partition_live_terminals(live, 8, sample, None, False, True, records,
                                                 page_layout=layout)
        if layout == "random_balanced":
            assert [i for p in pages for i in p] == sorted(
                live, key=lambda i: _page_sort_key(sample.family_id, records[i]),
            )
        # Decode the actual prototype members from nonzero coordinates of orthogonal keys.
        tokens = [records[i].header_token_ids[-1] for i in live]
        emb.weight[tokens] = torch.eye(len(live), CFG.d_model)
        summaries = reader._build_page_summaries(pages, records, emb, family_id=sample.family_id)
        page_ids, pairs = [], []
        for page, vectors in zip(pages, summaries.vectors):
            page_ids.append({records[i].record_id for i in page})
            ordered = sorted(page, key=lambda i: _proto_sort_key(sample.family_id, records[i]))
            members = [{records[live[j]].record_id for j in vec.nonzero().flatten().tolist()}
                       for vec in vectors]
            assert members == [{records[i].record_id for i in ordered[j:j + 2]} for j in range(0, 8, 2)]
            pairs.append(members)
        return pages, page_ids, pairs

    for layout in ("random_balanced", "rank_stratified"):
        std = memberships(make_f1_sample(17, layout="std"), layout)
        reord = memberships(make_f1_sample(17, layout="reord"), layout)
        assert std[1:] == reord[1:]
    m7 = make_f2_sample(21, condition="M7")
    assert memberships(m7, "random_balanced") == memberships(evaluate.counterfactual(m7), "random_balanced")


def _capture_directory(monkeypatch, reader):
    calls = []
    build = reader._build_page_summaries

    def capture(pages, records, embedding, *, family_id):
        summaries = build(pages, records, embedding, family_id=family_id)
        calls.append((pages, summaries.vectors))
        return summaries

    monkeypatch.setattr(reader, "_build_page_summaries", capture)
    return calls


@torch.no_grad()
def test_layout_independent_of_binding_and_gold_page_ablations(monkeypatch):
    model = build_model("c4_rtr", CFG).eval()
    sample = make_f1_isolated_access_sample(9)
    calls = _capture_directory(monkeypatch, model.reader)
    for layout in ("random_balanced", "rank_stratified", "sorted"):
        base, unbound, forced = [
            model.forward_sample(sample, ablation=a, page_layout=layout)
            for a in (None, "no_binding", "force_gold_page_only")
        ]
        pages, vectors = calls[-3]
        for assigned, summaries in calls[-2:]:
            assert assigned == pages and torch.equal(summaries, vectors)
        assert base.extras["pass2_indices"] == pages[base.extras["bucket_index"]]
        assert unbound.extras["pass2_indices"] == pages[unbound.extras["bucket_index"]]
        assert not torch.equal(base.extras["bucket_logits"], unbound.extras["bucket_logits"])
        assert torch.equal(base.extras["bucket_logits"], forced.extras["bucket_logits"])
        assert forced.extras["forced_gold_page"]
        assert any(sample.memory.records[i].record_id in sample.memory.valid_terminal_ids
                   for i in forced.extras["pass2_indices"])
        if layout == "sorted":
            continue
        aliases = [(f"{layout}_pages", base)]
        if layout == "random_balanced":
            aliases.append(("force_gold_page_only_random", forced))
        for alias, expected in aliases:
            out = model.forward_sample(sample, ablation=alias)
            assert calls[-1][0] == pages and torch.equal(out.logits, expected.logits)
            assert torch.equal(out.extras["bucket_logits"], expected.extras["bucket_logits"])
            assert out.selected_terminal_indices == expected.selected_terminal_indices
            with pytest.raises(ValueError):
                model.forward_sample(sample, ablation=alias, page_layout="sorted")
    with pytest.raises(ValueError):
        model.forward_sample(sample, page_layout="unknown")


@torch.no_grad()
def test_payload_and_label_isolation(monkeypatch):
    model = build_model("c4_rtr", CFG).eval()
    sample = make_f1_isolated_access_sample(3)
    g0 = {"pass": True}
    evaluate._payload_probe(model, sample, g0)
    assert g0["pass"] and g0["rejected_payload_max_abs_diff"] == 0.0
    calls = _capture_directory(monkeypatch, model.reader)
    base = model.forward_sample(sample, page_layout="random_balanced")
    pages, vectors = calls[-1]
    memory = sample.memory
    changed = tuple(replace(r, payload_token_ids=tuple(t ^ 1 for t in r.payload_token_ids))
                    for r in memory.records)
    flipped = tuple(replace(r, is_valid_gt=not r.is_valid_gt) for r in memory.records)
    for other in (replace(memory, records=changed),
                  replace(memory, records=flipped, valid_paths=(), valid_binding_ids=(), valid_terminal_ids=())):
        out = model.forward_sample(replace(sample, memory=other), page_layout="random_balanced")
        assert pages == calls[-1][0] and torch.equal(vectors, calls[-1][1])
        assert torch.equal(base.extras["bucket_logits"], out.extras["bucket_logits"])
        assert base.selected_binding_idx == out.selected_binding_idx
        assert base.selected_terminal_indices == out.selected_terminal_indices


def test_exhaustive_diagnostics_follow_natural_binding(monkeypatch):
    model = build_model("c4_rtr", CFG).eval()
    sample = make_f1_isolated_access_sample(3)
    memory = sample.memory
    with torch.no_grad():
        base = model.forward_sample(replace(sample, memory=replace(memory, valid_binding_ids=())))
    alternate = next(r.record_id for i, r in enumerate(memory.records)
                     if r.role == "binding" and i != base.selected_binding_idx)
    relabeled = replace(memory, valid_binding_ids=(alternate,),
                        valid_paths=((alternate, memory.valid_terminal_ids[0]),))
    exhaustive = model.reader._exhaustive_margins
    calls = []

    def capture(live, t, records, embedding, address, limit, *, family_id):
        assert family_id == sample.family_id
        margins = exhaustive(live, t, records, embedding, address, limit, family_id=family_id)
        calls.append((address.requires_grad, margins))
        return margins

    monkeypatch.setattr(model.reader, "_exhaustive_margins", capture)
    out = model.forward_sample(replace(sample, memory=relabeled))
    (gold_grad, gold), (natural_grad, natural) = calls
    assert gold_grad and not natural_grad and not torch.equal(gold, natural)
    assert out.selected_binding_idx == base.selected_binding_idx
    torch.testing.assert_close(out.extras["route_stage_losses"]["bucket"], F.softplus(-gold).mean())
    assert out.extras["exhaustive_dir_acc"] == (natural > 0).float().mean().item()
    assert out.extras["exhaustive_dir_mean_margin"] == natural.mean().item()
    for key in ("exhaustive_dir_acc", "exhaustive_dir_mean_margin"):
        assert out.extras[key] == base.extras[key]


@torch.no_grad()
def test_forward_and_eval_variant_parity():
    model = build_model("c4_rtr", CFG).eval()
    samples = [make_f1_sample(4, depth=2), make_f1_isolated_access_sample(9),
               make_f2_sample(22, condition="M4")]
    variants = [(None, None), (None, None, "sorted"), (None, None, "random_balanced"),
                ("no_binding", None, "random_balanced"), ("force_gold_page_only", None, "random_balanced"),
                (None, 2, "rank_stratified")]
    rows = model.forward_train_batch(samples, teacher_route=False)
    batch = model.forward_eval_batch(samples, variants)
    for i, (sample, row) in enumerate(zip(samples, rows)):
        for j, variant in enumerate(variants):
            layout = variant[2] if len(variant) == 3 else None
            out = model.forward_sample(sample, *variant[:2], page_layout=layout)
            logits = out.logits[sample.answer_mask]
            assert batch[i, j] == (logits.argmax(-1).tolist(), sample.target_ids[sample.answer_mask].tolist(),
                                   out.selected_terminal_indices, None, None)
            if j == 0:
                assert row["selected_binding_idx"] == out.selected_binding_idx
                assert row["selected_terminal_indices"] == out.selected_terminal_indices
                assert row["extras"]["pass2_indices"] == out.extras["pass2_indices"]
                torch.testing.assert_close(row["extras"]["bucket_logits"], out.extras["bucket_logits"],
                                           atol=1e-5, rtol=0)
                torch.testing.assert_close(row["answer_logits"], logits, atol=1e-5, rtol=0)
        assert batch[i, 0] == batch[i, 1]
    for decode in (False, True):
        actual = evaluate._eval_variants_batch(model, samples, variants, CPU, decode=decode)
        reference = evaluate._eval_variants_batch(model, samples, variants, CPU, decode=decode,
                                                  force_sequential=True)
        assert actual == reference


def test_tiny_resume_and_progress(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert pilot.ARMS == ("c4_rtr",)
    args = ["--tiny", "--dev-families", "1", "--lr-total-updates", "2", "--eval-every", "1,2",
            "--out-dir", str(tmp_path), "--ckpt-dir", str(tmp_path)]
    pilot.main([*args, "--updates", "1", "--keep-opt-ckpt"])
    opt = tmp_path / "c4_rtr_s501.opt.pt"
    saved = torch.load(opt, map_location="cpu", weights_only=True)
    assert saved["step"] == 1 and saved["optimizer"]["state"]
    assert saved["train_meta"]["gpu_sec_cap"] == 1800.0
    pilot.main([*args, "--updates", "2", "--resume-from", str(opt)])
    result = json.loads((tmp_path / "c4_rtr_s501_result.json").read_text())
    rows = result["train_meta"]["updates_log"]
    assert result["train_meta"]["gpu_sec_cap"] == 1800.0
    assert len(rows) == 2 and rows[:1] == saved["train_meta"]["updates_log"]
    lines = [s for s in capsys.readouterr().out.splitlines() if s.startswith("SCHEDULEURM_PROGRESS:")]
    assert [line.split()[1] for line in lines] == ["1/1", "2/2"]
    assert all("dir_grad_norm=" in line and "bucket_tau=" in line for line in lines)
    final = torch.load(tmp_path / "c4_rtr_s501_final_model.pt", map_location="cpu", weights_only=True)
    assert final["step"] == 2 and ModelConfig(**final["cfg"]).page_directory_num_prototypes == 4
    build_model("c4_rtr", CFG).load_state_dict(final["model"])
