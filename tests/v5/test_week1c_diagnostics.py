"""CPU checks of Week-1c stored-directory math, interventions and diagnostics JSON."""

import hashlib
import json
import math
from dataclasses import replace
from itertools import combinations

import pytest
import torch
from torch.nn import functional as F

from meis_v5 import week1c_diagnostics as diag
from meis_v5.arms import build_model
from meis_v5.benchmarks.f1_binding import make_f1_isolated_access_sample
from meis_v5.config import WEEK1C_EVAL_SEED, WEEK1C_TIMING_SEED, build_week1c_cfg, get_week1c_config


CPU = torch.device("cpu")
SYNTHETIC_SEED = 999001


@pytest.fixture(autouse=True, scope="module")
def _cpu():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(511)
        yield
    torch.set_num_threads(threads)


def _naive(keys, u, target, tau, limit, k):
    """Independently enumerate both ascending pages and materialize each group."""
    pages = []
    for rest in combinations(range(1, 2 * limit), limit - 1):
        left = (0, *rest)
        pages.append((left, tuple(j for j in range(2 * limit) if j not in left)))
    g = limit // k
    groups = torch.tensor(pages).reshape(-1, 2, k, g)
    pos = (groups[:, 0] == target).flatten(1).any(1)
    signs = torch.where(pos, 1, -1)
    def score(stored):
        scores = tau * (stored.float() @ u)
        logits = torch.logsumexp(scores, dim=-1) - math.log(k)
        return logits[:, 0] - logits[:, 1]

    fp, bf = [], []
    for block in groups.split(512):
        vectors = keys[block].sum(-2) / math.sqrt(g)
        fp.append(score(vectors))
        bf.append(score(vectors.bfloat16()))
    return signs * torch.cat(fp), signs * torch.cat(bf)


@pytest.mark.parametrize("limit,k,width", [(8, 4, 128), (4, 2, 32), (8, 1, 128),
                                           (4, 1, 32), (8, 8, 64), (4, 4, 16)])
def test_exhaustive_matches_indexed_summaries(limit, k, width):
    rng = torch.Generator().manual_seed(27)
    keys = F.normalize(torch.randn(2 * limit, width, generator=rng), dim=-1)
    u = F.normalize(torch.randn(width, generator=rng), dim=0)
    target, tau = limit + 1, 16.0
    splits = diag._Partitions(limit, k, CPU)
    fp, bf = splits.margins(keys, u, target, tau)
    ref_fp, ref_bf = _naive(keys, u, target, tau, limit, k)
    assert fp.shape == bf.shape == (6435 if limit == 8 else 35,)
    torch.testing.assert_close(fp, ref_fp, atol=1e-6, rtol=0)
    assert torch.equal(fp > 0, ref_fp > 0)
    assert torch.equal(bf > 0, ref_bf > 0)
    if k * 2 == limit:
        assert len(splits.i) == (120 if limit == 8 else 28)
        assert torch.equal(bf, ref_bf)
    elif k == 1:
        torch.testing.assert_close(bf, ref_bf, atol=0, rtol=0)
    else:
        # A shared shift followed by log(sum(w)) changes the FP32 reduction order.
        torch.testing.assert_close(bf, ref_bf, atol=1e-6, rtol=0)


def _cli(config_id="A10", n=4):
    return ["--checkpoint", "smoke.pt", "--out-json", "smoke.json", "--tiny",
            "--n-families", str(n), "--config-id", config_id]


@torch.inference_mode()
def test_bf16_rounding_changes_actual_opened_page():
    # Keep the registered 16-key benchmark on a small decoder. In FP32 page 1
    # wins narrowly. Storing both summaries in BF16 creates a tie won by page 0.
    cfg = replace(build_week1c_cfg("A8", True), terminal_header_budget=8)
    model = build_model("c4_rtr", cfg).eval()
    sample = make_f1_isolated_access_sample(WEEK1C_TIMING_SEED, split="train", family_index=0,
                                            chunk_size=cfg.chunk_size)
    reader, emb = model.reader, model.backbone.embedding.weight
    reader.page_key.weight.copy_(torch.eye(cfg.address_dim, cfg.d_model))
    emb[16:32].zero_()
    for start, x in ((16, 0.8), (24, 0.8001)):
        emb[start:start + 8, :2] = torch.tensor([x, math.sqrt(1 - x * x)])
    query = torch.zeros(cfg.address_dim)
    query[0] = 1
    with reader.q_bucket.register_forward_hook(lambda *_: query):
        row = diag._paired(model, [sample])
    on_first = sample.memory.valid_terminal_ids[0] in {f"r{i}" for i in range(8)}
    assert row["fp32"]["bkt_acc"] == int(not on_first)
    assert row["bf16"]["bkt_acc"] == int(on_first)
    assert row["bf16_vs_fp32"]["routing_flips"] == 1


def test_separate_depth_and_timing_fixture():
    cfg = build_week1c_cfg("A10", True)
    cli = [*_cli(), "--split", "eval", "--benchmark-seed", str(SYNTHETIC_SEED)]
    args = diag._parse_args(cli)
    panels = diag._build_panels(args, cfg)
    for name, layout in (("f1_std", "std"), ("f1_reord", "reord")):
        assert len(panels[name]) == 4
        assert all(s.meta["depth"] < 3 and s.meta["layout"] == layout for s in panels[name])
    assert len(panels["f1_depth3_4"]) == 4
    assert all(s.meta["depth"] in (3, 4) for s in panels["f1_depth3_4"])
    assert all(s.meta["depth"] == d for d in (1, 2) for s in panels[f"f1_std_d{d}"])

    timing = diag._parse_args([*cli, "--timing-fixture"])
    assert (timing.split, timing.benchmark_seed) == ("train", WEEK1C_TIMING_SEED)
    timed = diag._build_panels(timing, cfg)
    assert not timed["f1_depth3_4"]
    assert all(s.family_id.startswith("f1_tr_") for s in timed["f1_std"])
    with pytest.raises(ValueError, match="confirmation seed"):
        diag._parse_args([*_cli(), "--timing-fixture", "--benchmark-seed", str(WEEK1C_EVAL_SEED)])


def test_confirmation_requires_full_family_count():
    with pytest.raises(ValueError, match="--n-families 512"):
        diag._parse_args(["--checkpoint", "model.pt", "--out-json", "diagnostics.json",
                          "--config-id", "A10", "--split", "eval", "--n-families", "128"])


@pytest.mark.parametrize("options,step,planned,flags,reason", [
    (["--split", "eval"], 96, 512, {"is_diagnostic_canary": True}, "canary"),
    (["--split", "eval"], 512, 512, {"budget_stop": True}, "budget"),
    (["--split", "eval", "--benchmark-seed", str(SYNTHETIC_SEED)], 96, 512, {}, "step=512"),
    (["--benchmark-seed", str(WEEK1C_EVAL_SEED)], 512, 96, {}, "planned_total_updates=512"),
])
def test_confirmation_rejects_incomplete_checkpoint(tmp_path, options, step, planned, flags, reason):
    checkpoint = tmp_path / "model.pt"
    torch.save(dict(step=step, train_meta=dict(planned_total_updates=planned), **flags), checkpoint)
    with pytest.raises(ValueError, match=reason):
        diag.main(["--checkpoint", str(checkpoint), "--out-json", str(tmp_path / "diagnostics.json"),
                   "--config-id", "A10", *options])


@pytest.mark.parametrize("name", ["f1_std", "f1_isolated"])
@torch.inference_mode()
def test_shuffled_binding_reaches_natural_query(name):
    args = diag._parse_args([*_cli(), "--timing-fixture"])
    cfg = build_week1c_cfg("A10", True)
    model = build_model("c4_rtr", cfg).eval()
    samples = diag._build_panels(args, cfg)[name]
    donors = []
    diag._panel(model, samples, bindings=donors)
    bases, queries = [], []

    def capture_query(module, inputs):
        if len(queries) < len(bases):
            queries.append(inputs[0])

    with model.reader.q2.register_forward_hook(lambda m, x, y: bases.append(y)), \
            model.reader.q_bucket.register_forward_pre_hook(capture_query):
        result = diag._shuffled_binding(model, samples, donors)
    assert result["swaps_count"] == len(samples) == len(queries)
    assert result["changed_count"] > 0 and result["max_abs_diff"] > 0
    for i, (base, query) in enumerate(zip(bases, queries, strict=True)):
        j = (i + 1) % len(samples)
        assert result["donor_family_ids"][i] == samples[j].family_id != samples[i].family_id
        assert torch.equal(query, base + donors[j])
    assert not diag._shuffled_binding(model, samples[:1], donors[:1])["applicable"]


def _check_cell(cell, ids):
    assert cell["family_ids"] == ids
    assert len(cell["per_family"]) == len(ids)
    assert all(v in (0, 1) for v in cell["per_family"])
    assert cell["em_acc"] == sum(cell["per_family"]) / len(ids)


@pytest.mark.parametrize("config_id", ["A8", "A9", "A10", "A6", "A7"])
def test_tiny_diagnostics(config_id, tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cfg = build_week1c_cfg(config_id, True)
    spec = get_week1c_config(config_id)
    arm = spec.arm
    slot_id = f"{config_id}_{spec.name}_s511"
    model = build_model(arm, cfg)
    checkpoint = tmp_path / "model.pt"
    output = tmp_path / "diagnostics.json"
    torch.save(dict(model=model.state_dict(), cfg=cfg.to_dict(), arm=arm, slot_id=slot_id, train_meta=dict(step=1),
                    config_id=config_id, seed=511), checkpoint)
    n = 2
    timing = config_id in ("A8", "A7")
    cli = ["--checkpoint", str(checkpoint), "--config-id", config_id, "--tiny",
           "--out-json", str(output), "--n-families", str(n), "--split", "eval",
           "--benchmark-seed", str(SYNTHETIC_SEED)]
    if timing:
        cli.append("--timing-fixture")
    actual = diag.main(cli)
    result = json.loads(output.read_text())
    assert result == actual
    json.dumps(result, allow_nan=False)
    assert result["config_id"] == config_id and result["arm"] == arm and result["seed"] == 511
    assert result["slot_id"] == slot_id and result["step"] == 1
    assert result["wall_sec"] > 0 and result["timing_fixture"] is timing
    manifest = result["family_manifest"]
    assert manifest["split"] == result["split"] == ("train" if timing else "eval")
    assert manifest["benchmark_seed"] == result["benchmark_seed"] == (WEEK1C_TIMING_SEED if timing else SYNTHETIC_SEED)
    assert manifest["n_families"] == result["n_families"] == n

    def ids(suite):
        code = "tr" if timing else "ev"
        return [f"{suite}_{code}_{i:06d}" for i in range(n)]

    def check_manifest(name, expected):
        assert manifest[name] == dict(count=len(expected), sha256=hashlib.sha256(json.dumps(expected).encode()).hexdigest())

    check_manifest("f1_isolated", ids("f1"))
    if config_id in ("A6", "A7"):
        _check_cell(result, ids("f1"))
        assert "layouts" not in result and "f1_std" not in manifest
        assert 0 <= result["shortlist_hit_rate"] <= 1
        assert (result["em_given_shortlist_hit"] is None) == (result["shortlist_hit_rate"] == 0)
        return

    panels = {"f1_std_d1", "f1_std_d2", "f1_std", "f1_reord", "f1_isolated", "f1_isolated_no_binding", "f2_M4"}
    check_manifest("f1_depth3_4", [] if timing else ids("f1"))
    if not timing:
        panels.add("f1_depth3_4")
    assert set(result["layouts"]) == set(diag.LAYOUTS)
    for layout, rows in result["layouts"].items():
        parity = result["std_reord_membership_parity"][layout]
        assert parity["mismatched_pages"] == parity["mismatched_protos"] == 0
        assert parity["isolated_shared_pages_verified"] and set(rows) == panels
        for name, row in rows.items():
            expected = ids(name[:2])
            check_manifest(name, expected)
            for precision in ("fp32", "bf16"):
                _check_cell(row[precision], expected)
                assert {"bHit", "bkt_acc", "tHit", "t_given_bkt", "insp_mean"} <= row[precision].keys()
            cmp = row["bf16_vs_fp32"]
            assert sum(cmp[key] for key in ("fp32_only", "bf16_only", "both_ok", "both_fail")) == n
            assert 0 <= cmp["routing_flips"] <= n
    assert set(result["exhaustive"]) == set(diag.EXHAUSTIVE_PANELS)
    for name, row in result["exhaustive"].items():
        assert row["family_ids"] == ids(name[:2])
        assert row["bf16_exh_partition_total"] == n * 35
        assert len(row["singleton_per_family"]) == n
        for precision in ("fp32", "bf16"):
            acc = row[precision + "_per_family_acc"]
            assert len(acc) == n and all(0 <= a <= 1 for a in acc)
            assert row[precision + "_exh_acc"] == pytest.approx(sum(acc) / n)
        diagnostic = "cert" if config_id == "A10" else "min_margin"
        worst = row["worst_layout_" + diagnostic]
        assert len(worst["per_family_" + diagnostic]) == n
        assert worst["frac_gt_0"] == row["fp32_per_family_acc"].count(1) / n
    for key in ("gold_page_sorted", "gold_page_random"):
        assert set(result[key]) == set(diag.EXHAUSTIVE_PANELS) - {"f2_M4"}
        for cell in result[key].values():
            _check_cell(cell, ids("f1"))
    m7 = result["physical_m7"]
    assert m7["matched_pages_and_protos_verified"] and m7["family_ids"] == ids("f2")
    assert m7["within_page_n"] + m7["cross_page_n"] == len(m7["per_family"]) == n
    assert m7["within_proto_n"] + m7["cross_proto_same_page_n"] == m7["within_page_n"]
    assert result["fp32_aliasing_replay"]["n_events"] == 2 * n
    assert result["sole_host_authorized_diagnostic"]["n"] == 15 * n
    assert set(result["conflicting_scopes"]) == {"standard", "dup_id_swap", "fixed_record_switch"}
    assert result["directory_costs"]["k"] == cfg.page_directory_num_prototypes
    if config_id == "A10":
        for name in diag.EXHAUSTIVE_PANELS:
            for precision in ("fp32", "bf16"):
                _check_cell(result["flat_top8"][name][precision], ids(name[:2]))
        for name in ("f1_std", "f1_isolated"):
            _check_cell(result["shuffled_binding"][name], ids("f1"))
        four = result["four_premise_fixed_order"]
        assert four["n_families"] == n and four["pos_n"] == 12 * n and four["neg_n"] == 24 * n
    else:
        assert not result["flat_top8"] and not result["shuffled_binding"] and not result["four_premise_fixed_order"]
