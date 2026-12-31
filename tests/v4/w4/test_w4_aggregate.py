"""Offline, synthetic run JSONs for the Wave 4 reducer."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "workflow/03_meis_v4/w4/aggregate_wave4.py"
sys.path.insert(0, str(SCRIPT.parent))
import aggregate_wave4 as w4


def write(directory, name, obj):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / (name + ".json")).write_text(json.dumps(obj), encoding="utf-8")


def gate(summary, section, metric):
    return next(c for c in summary["gates"][section]["checks"] if c["metric"] == metric)


def test_paired_bootstrap_repeated_measures():
    # Two worlds, two lengths per pair. The opposing changes in pair 0 cancel
    # in every draw. An independent item bootstrap would cross below zero.
    args = ([1, 0, 0, 0, 1, 1, 1, 1], [0, 1, 0, 0, 0, 0, 0, 0], [0]*4 + [1]*4)
    got = w4.paired_bootstrap(*args)
    assert got == w4.paired_bootstrap(*args, n_boot=10000, seed=401)
    assert (got["mean_diff"], got["ci_lo"], got["ci_hi"]) == (.5, 0, 1)
    assert (got["candidate_k"], got["reference_k"], got["n"]) == (5, 1, 8)
    assert (got["net_fixes"], got["net_regressions"], got["n_clusters"]) == (5, 1, 2)
    assert w4.paired_bootstrap([1, 1, 0], [0, 0, 0], ["a", "a", "b"])["mean_diff"] == pytest.approx(2/3)
    with pytest.raises(ValueError):
        w4.paired_bootstrap([0], [1, 0], [1])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_even_on_unsupported_rows(tmp_path, bad):
    write(tmp_path, "bad", {"rows": [{"status": "unsupported", "metrics": {"value": [bad]}}]})
    with pytest.raises(ValueError, match="Non-finite"):
        w4.aggregate(tmp_path)
    with pytest.raises(ValueError, match="Non-finite"):
        w4.paired_bootstrap([bad], [1], [1])


def retrieval(tmp_path, hits=6, losses=2, n_ku=78, split="placement_replication"):
    # Shuffle input order between arms. Two placements per family and two books.
    for arm in ("A4_bge", "A4_bge_shuf"):
        rows = [dict(branch=arm, status="ok", length=16384, cohort_id=f"nolima/{i}",
                     timings=dict(ingest_ms=160, route_ms=33),
                     metrics={"exp_id": i // 2, "book_idx": i % 2, "test_id": str(i),
                              "any_page_hit@16": i < (hits if arm == "A4_bge" else 3),
                              "hit@64": i < 8, "full_needle_coverage@16": i < 5,
                              "contains_ci": i == 1}) for i in range(10)]
        write(tmp_path, arm, dict(path="A", suite="nolima", stage="confirm_fresh", reader_layout="Gsafe",
                                  split_kind=split, rows=rows if arm == "A4_bge" else rows[::-1]))
    ku = []
    for i in range(n_ku):
        for arm in ("A2_idf", "A4_bge"):
            ku.append(dict(branch=arm, length=16384, status="ok", metrics=dict(
                question_id=f"id{i}", evidence_cohort=("absent", "partial", "complete")[i % 3],
                ans_substr=arm == "A2_idf" or i >= losses)))
    write(tmp_path, "ku", dict(path="A", suite="longmemeval_ku", reader_layout="Gsafe",
                               ku_policy="oldest_first", rows=ku))


def test_path_a(tmp_path):
    retrieval(tmp_path)
    summary = w4.aggregate(tmp_path)
    assert summary["gates"]["path_a"]["status"] == "PASS"
    assert gate(summary, "path_a", "KU net loss")["observed"] == 2
    assert gate(summary, "path_a", "hit@16")["raw"] == "6/10"
    assert not gate(summary, "path_a", "hit@64")["rerank_trigger"]
    cmp = next(x for x in summary["comparisons"] if x["metric"] == "hit@16")
    assert (cmp["n_clusters"], cmp["n"], cmp["book_sensitivity"]["n_clusters"]) == (5, 10, 2)
    assert cmp["net_fixes"] == 3 and cmp["net_regressions"] == 0
    assert {c["evidence_cohort"] for c in summary["cohorts"] if c.get("evidence_cohort")} == {
        "complete", "partial", "absent"}
    assert any(c.get("split_kind") == "placement_replication" for c in summary["cohorts"])
    retrieval(tmp_path, hits=5)
    summary = w4.aggregate(tmp_path)
    assert summary["gates"]["path_a"]["status"] == "HOLD"
    assert gate(summary, "path_a", "hit@64")["rerank_trigger"]
    retrieval(tmp_path, losses=3, split="semantic_holdout")
    summary = w4.aggregate(tmp_path)
    assert summary["gates"]["path_a"]["status"] == "FAIL"
    assert "semantic_holdout" in w4.markdown(summary)
    retrieval(tmp_path, n_ku=77)
    assert w4.aggregate(tmp_path)["gates"]["path_a"]["status"] == "INCOMPLETE"


def test_nolima_pairs_by_experiment_and_bootstraps_by_family(tmp_path):
    # All other item keys coincide, so collapsing Inv before the join would lose pairs.
    rows = [dict(branch=arm, status="ok", length=16384, exp_id=family + suffix,
                 book_idx=0, test_id="same", metrics={"hit@16": (arm == "A4_bge") == bool(suffix)})
            for family in ("0401", "0402", "0405", "0408", "0409")
            for suffix in ("", "Inv") for arm in ("A4_bge", "A4_bge_shuf")]
    write(tmp_path, "nolima", dict(path="A", suite="nolima", rows=rows))
    cmp, = w4.aggregate(tmp_path)["comparisons"]
    assert cmp["complete"] and (cmp["n"], cmp["n_clusters"]) == (10, 5)
    assert (cmp["ci_lo"], cmp["ci_hi"]) == (0, 0)


def geometry_rows():
    return [dict(branch=arm, length=length, status="ok", pair_id=i, world=world,
                 prefix_hash=f"prefix{i}-{world}", question_hash=f"q{i}",
                 survivor_hash="same", route_hash_rope_indep="route",
                 meta=dict(distinct_from_true_seam=arm in w4.PLACEBOS,
                           total_slack_write=64, total_slack_read=64),
                 metrics=dict(exact_4digit=arm == "Gsafe"))
            for length in (16384, 65536) for i in range(3) for world in (0, 1)
            for arm in ("D", "Gsafe", *w4.PLACEBOS)]


def test_geometry_hashes_placebos_and_replication(tmp_path):
    rows = geometry_rows()

    def reduce(data):
        write(tmp_path, "geometry", dict(mode="geometry", suite="r6_retained", rows=data))
        return w4.aggregate(tmp_path)

    summary = reduce(rows)
    assert summary["gates"]["geometry"]["status"] == "PASS"
    assert all(c["n_clusters"] == 3 and c["ci_lo"] == 1 for c in summary["comparisons"])
    assert not summary["seam_explanation_retired"]
    assert reduce(rows[:-1])["gates"]["geometry"]["status"] == "INCOMPLETE"
    rows[0]["survivor_hash"] = "wrong"
    summary = reduce(rows)
    assert summary["gates"]["geometry"]["status"] == "FAIL"
    assert "survivor_hash" in w4.markdown(summary)
    for r in rows:
        r["survivor_hash"] = "same"
        if r["branch"] == w4.PLACEBOS[1]:
            r["metrics"]["exact_4digit"] = True
    summary = reduce(rows)
    assert summary["seam_explanation_retired"]
    assert summary["gates"]["geometry"]["status"] == "FAIL"


def probe(tmp_path, gain=.05, drop=.01, omit=None):
    arms = {}
    for arm in w4.T6_ARMS:
        if arm != omit:
            write_key = arm == "write_key_read"
            arms[arm] = dict(target_acc_mean=.3 + gain * write_key,
                             collateral_acc_mean=.8 - drop * write_key, identical_gates=True,
                             identical_writes=True, q6_margin=int(write_key), q7_margin=int(write_key))
    write(tmp_path, "probe", dict(probe="t6_read_probe", seed=401, status="ok",
                                  eval_results={"4096": dict(arms=arms)}))


@pytest.mark.parametrize("kwargs,expected", [({}, "PASS"), ({"gain": .049}, "FAIL"),
                                            ({"drop": .011}, "FAIL"),
                                            ({"omit": "shuffled_write_key"}, "INCOMPLETE")])
def test_t6(tmp_path, kwargs, expected):
    probe(tmp_path, **kwargs)
    summary = w4.aggregate(tmp_path)
    assert summary["gates"]["t6"]["status"] == expected
    assert gate(summary, "t6", "collateral drop vs native")["observed"] == pytest.approx(
        100 * kwargs.get("drop", .01))



def binding(tmp_path, changes=0, regress=False, omit_128=False):
    rows = []
    for i in range(2):
        for world in (0, 1):
            for arm in ("B3_public_binding", "B6_erased_state", "B7_swapped_state"):
                # Historical answers are not evidence of a live-state leak.
                correct = arm == "B3_public_binding" or i == 1
                rows.append(dict(branch=arm, status="ok", pair_id=i, world=world, historical=i == 1,
                                 k=1, effective_k=1, length=16384, num_records=32, metrics=dict(
                                     linked_payload_hit=True, exact_4digit=correct, both_world_exact=correct,
                                     stale_copy_rate=False, payload_perm_route_changes=changes)))
    rows.append(dict(branch="B3_public_binding", status="ok", k=16, pair_id=0, world=0,
                     length=16384, num_records=32, metrics=dict(linked_payload_hit=False)))
    write(tmp_path, "binding", dict(suite="w3_r6_evicted", rows=rows))
    held = [dict(branch="B3_public_binding", status="ok", pair_id=i, world=w, k=1,
                 length=262144, num_records=n, metrics=dict(
                     linked_payload_hit=not (regress and n == 512 and i == 0)))
            for i in range(5) for w in (0, 1) for n in (128, 512) if n == 512 or not omit_128]
    write(tmp_path, "held", dict(suite="heldout_wording", rows=held))


def test_binding_fixed_transfer_and_live_controls(tmp_path):
    binding(tmp_path)
    summary = w4.aggregate(tmp_path)
    assert summary["gates"]["path_b"]["status"] == "PASS"
    assert gate(summary, "path_b", "B6_erased_state live both_world_exact")["raw"] == "0/1"
    assert gate(summary, "path_b", "B7_swapped_state live exact")["raw"] == "0/2"
    binding(tmp_path, changes=1, regress=True)
    summary = w4.aggregate(tmp_path)
    assert summary["gates"]["path_b"]["status"] == "FAIL"
    assert gate(summary, "path_b", "payload_perm_route_changes")["status"] == "FAIL"
    assert gate(summary, "path_b", "N=512 correct link")["status"] == "PASS"
    assert gate(summary, "path_b", "N=128 to 512 drop")["observed"] == 20
    binding(tmp_path, omit_128=True)
    assert w4.aggregate(tmp_path)["gates"]["path_b"]["status"] == "INCOMPLETE"


def test_binding_runner_counts_both_world_exact_once_per_pair(tmp_path):
    from hegelkv.v4.w4 import run_path_b as runner

    run = runner.run(runner._arguments([
        "--suite", "w3_r6_retained", "--arms", runner.B3, "--k-values", "1",
        "--eval-lens", "16384", "--eval-pairs", "2", "--model-path", "tiny",
        "--device", "cpu", "--dtype", "fp32",
    ]))
    write(tmp_path, "binding", run)
    summary = w4.aggregate(tmp_path)
    metrics = summary["cohorts"][0]["metrics"]
    check = gate(summary, "path_b", "both_world_exact")
    successes = sum(r["metrics"]["both_world_exact"] for r in run["rows"] if r["world"] == 0)
    assert metrics["both_world_exact"]["raw"] == check["raw"] == f"{successes}/2"
    assert metrics["both_world_exact"]["value"] == check["observed"] == successes / 2
    for key in ("exact", "live_hit", "initial_hit"):
        assert metrics[key]["raw"].endswith("/4")

    run["rows"].pop()
    write(tmp_path, "binding", run)
    summary = w4.aggregate(tmp_path)
    assert summary["cohorts"][0]["metrics"]["both_world_exact"] == dict(value=None, raw=None)
    assert gate(summary, "path_b", "both_world_exact")["observed"] is None


def serve(tmp_path, arm, ttft, total, q8, *, p95=40, length=16384, status="ok",
          accuracy=True, gpu="GPU-1", mode="serving", suppressed=False):
    byte_table = dict(token_id_bytes=512, host_ram_bytes=2000, h2d_bytes=180, pinned_donor_bytes=300,
                      packed_kv_bytes=1024, dense_index_bytes=42, peak_device_bytes=2500, posting_bytes=30,
                      authorized_state_bytes=0, scout_adapter_bytes=0, workspace_bytes=35)
    summary = dict(pooled=dict(cold_ttft_ms=dict(p50=ttft, p95=p95), cold_total_32tok_ms=dict(p50=total)),
                   amortized_ms={"1": 900, "8": q8, "32": 50}, bytes=byte_table,
                   p95_suppressed=suppressed, n_requests=8 if suppressed else 96)
    rows = [dict(branch=arm, status=status, pair_id=i, world=w, length=length,
                 metrics=dict(exact_4digit=accuracy), timings=dict(cold_ttft_ms=1234))
            for i in range(2) for w in (0, 1)]
    write(tmp_path, arm, dict(mode=mode, model_path="3B", gpu_uuid=gpu, suite="r6_retained",
                              layer_boundary=18 if mode == "suffix_donor" else None,
                              rows=rows, serving_summary={arm: summary}))


def test_serving_matched_quality_p95_and_bytes(tmp_path):
    serve(tmp_path, "native_full_kv", 90, 300, 120, p95=100)
    serve(tmp_path, "idf_Gsafe", 30, 200, 100)
    summary = w4.aggregate(tmp_path)
    assert summary["gates"]["serving"]["status"] == "PASS"
    assert gate(summary, "serving", "cold TTFT speedup")["observed"] == 3
    assert gate(summary, "serving", "cold 32-token speedup")["observed"] == 1.5
    assert summary["serving"][0]["bytes"]["host_ram_bytes"] == 2000
    score = w4.markdown(summary)
    assert all(s in score for s in ("Q=1", "Q=8", "Q=32", "pinned_donor_bytes", "dense_index_bytes"))
    serve(tmp_path, "idf_Gsafe", 31, 201, 100, p95=100, accuracy=False)
    summary = w4.aggregate(tmp_path)
    assert all(c["status"] == "FAIL" for c in summary["gates"]["serving"]["checks"])
    serve(tmp_path, "idf_Gsafe", 30, 200, 100, gpu="GPU-2")
    assert w4.aggregate(tmp_path)["gates"]["serving"]["status"] == "INCOMPLETE"


def test_unsupported_and_suppressed_p95(tmp_path):
    serve(tmp_path, "native_full_kv", 10000, 10000, 10000, length=262144, status="unsupported")
    serve(tmp_path, "sink_heavy_hitter_eviction", 33, 250, 85, length=262144,
          suppressed=True, p95=998877)
    summary = w4.aggregate(tmp_path)
    assert summary["statuses"] == {"unsupported": 4, "ok": 4}
    assert summary["gates"]["serving"]["status"] == "INCOMPLETE"
    assert "998877" not in json.dumps(summary)
    assert "suppressed" in w4.markdown(summary)
    full = next(r for r in summary["serving"] if r["arm"] == "native_full_kv")
    assert full["quality"] is None and full["cold_ttft_ms"] is None
    assert all(v is None for v in full["amortized_ms"].values())
    assert all(c["observed"] is None for c in summary["gates"]["serving"]["checks"])


def test_long_context_contrasts_are_separate_from_native_promotion(tmp_path):
    serve(tmp_path, "native_full_kv", 90, 300, 120, p95=100)
    serve(tmp_path, "idf_Gsafe", 30, 200, 100)
    native_gate = w4.aggregate(tmp_path)["gates"]["serving"]
    assert native_gate["status"] == "PASS"
    for length in (65536, 262144):
        panel = tmp_path / str(length)
        serve(panel, "idf_Gsafe", 50, 200, 100, length=length)
        serve(panel, "idf_D", 55, 210, 110, length=length)
        serve(panel, "sink_heavy_hitter_eviction", 80, 300, 120, length=length,
              suppressed=length == 262144)
    serve(tmp_path / "65536", "local_block_layer2_adapt", 60, 230, 90, length=65536)
    summary = w4.aggregate(tmp_path)
    assert summary["gates"]["serving"] == native_gate
    long = [c for c in summary["comparisons"] if c.get("section") == "long_context"]
    assert len(long) == 5 and all(c["complete"] for c in long)
    section = w4.markdown(summary).split("## Long-context serving contrasts\n")[1].split("## ")[0]
    for arm in ("idf_D", "sink_heavy_hitter_eviction", "local_block_layer2_adapt"):
        assert f"idf_Gsafe vs {arm}" in section
    assert "native_full_kv" not in section

    # Missing long-context rows must still be visible in the audit.
    panel = tmp_path / "262144"
    data = json.loads((panel / "idf_D.json").read_text())
    data["audit"] = [dict(length=262144, n_items=4)]
    data["rows"].pop()
    write(panel, "idf_D", data)
    summary = w4.aggregate(tmp_path)
    assert summary["statuses"]["missing"] == 1
    assert summary["gates"]["serving"] == native_gate


def test_optional_suffix_18(tmp_path):
    serve(tmp_path, "full_context_donor", 50, 70, 85, mode="suffix_donor")
    assert w4.aggregate(tmp_path)["gates"]["suffix_18"]["status"] == "INCOMPLETE"
    serve(tmp_path, "fresh", 90, 300, 100, mode="suffix_donor")
    summary = w4.aggregate(tmp_path)
    assert summary["gates"]["suffix_18"]["status"] == "PASS"
    assert gate(summary, "suffix_18", "Q=8 latency reduction")["observed"] == 15
    serve(tmp_path, "full_context_donor", 50, 70, 86, mode="suffix_donor", accuracy=False)
    assert w4.aggregate(tmp_path)["gates"]["suffix_18"]["status"] == "FAIL"


def test_empty_missing_and_duplicate_rows(tmp_path):
    summary = w4.aggregate(tmp_path)
    assert all(section["status"] == "INCOMPLETE" for section in summary["gates"].values())
    retrieval(tmp_path)
    data = json.loads((tmp_path / "A4_bge.json").read_text())
    data["rows"][0].pop("status")
    data["rows"][1].update(status="failed", error="out of memory")
    data["rows"].append(data["rows"][-1])
    write(tmp_path, "A4_bge", data)
    summary = w4.aggregate(tmp_path)
    assert summary["statuses"]["missing_status"] == summary["statuses"]["failed"] == 1
    assert summary["gates"]["path_a"]["status"] == "INCOMPLETE"
    score = w4.markdown(summary)
    assert "out of memory" in score and "multiplicity 2/1" in score


def test_cli_dry_run_and_real_outputs(tmp_path):
    results = tmp_path / "results"
    retrieval(results / "nested")
    binding(results)
    probe(results)
    write(results, "geometry", dict(mode="geometry", suite="r6_retained", rows=geometry_rows()))
    md, js = tmp_path / "reports" / "score.md", results / "summary.json"
    cmd = [sys.executable, "-B", str(SCRIPT), "--results-dir", str(results),
           "--out-md", str(md), "--out-json", str(js), "--seed", "42", "--n-boot", "500"]
    dry = subprocess.run(cmd + ["--dry-run"], check=True, text=True, capture_output=True)
    assert not md.exists() and not js.exists()
    subprocess.run(cmd, check=True, capture_output=True)
    actual = md.read_text(encoding="utf-8")
    assert actual == dry.stdout
    assert all(s in actual for s in ("# Wave 4 scoreboard", "placement_replication", "T6", "INCOMPLETE",
                                     "seed 42", "500 paired bootstrap draws", "PASS", "CI low"))
    summary = json.loads(js.read_text(encoding="utf-8"))
    json.dumps(summary, allow_nan=False)
    assert summary["seed"] == 42 and summary["n_boot"] == 500
    assert summary["gates"]["geometry"]["status"] == "PASS"
    assert w4.aggregate(results, n_boot=500, seed=42, exclude=[js]) == summary



def test_missing_same_items_in_all_arms_or_entire_length(tmp_path):
    # The common subset pairs perfectly. The original run plan still requires six worlds.
    rows = [r for r in geometry_rows() if r["pair_id"] != 2]
    write(tmp_path, "geometry", dict(mode="geometry", suite="r6_retained", rows=rows,
                                     audit=[dict(length=n, n_items=6) for n in (16384, 65536)]))
    probe(tmp_path)
    data = json.loads((tmp_path / "probe.json").read_text())
    data["eval_lens"] = [4096, 16384]
    write(tmp_path, "probe", data)
    summary = w4.aggregate(tmp_path)
    assert summary["gates"]["geometry"]["status"] == "INCOMPLETE"
    assert summary["gates"]["t6"]["status"] == "INCOMPLETE"
    assert summary["statuses"]["missing"] == 20
    assert "expected 6 rows, found 4" in w4.markdown(summary)


def test_no_control_leakage_or_run_level_imputation(tmp_path):
    binding(tmp_path)
    data = json.loads((tmp_path / "binding.json").read_text())
    data["payload_perm_route_changes"] = 0
    data["rows"][0]["metrics"].pop("payload_perm_route_changes")
    data["rows"] = [r for r in data["rows"] if not (
        r["branch"] == "B7_swapped_state" and r["world"] == 0 and r["pair_id"] == 0)]
    write(tmp_path, "binding", data)
    summary = w4.aggregate(tmp_path)
    assert gate(summary, "path_b", "B7_swapped_state live exact")["status"] == "INCOMPLETE"
    assert gate(summary, "path_b", "payload_perm_route_changes")["observed"] is None


def test_no_promotion_on_dev_only_or_mismatched_packs(tmp_path):
    retrieval(tmp_path, split="dev_w3")
    summary = w4.aggregate(tmp_path)
    assert summary["gates"]["path_a"]["status"] == "INCOMPLETE"
    retrieval(tmp_path)
    data = json.loads((tmp_path / "ku.json").read_text())
    data["rows"][0].update(prefix_hash="other")
    write(tmp_path, "ku", data)
    summary = w4.aggregate(tmp_path)
    assert gate(summary, "path_a", "KU net loss")["status"] == "INCOMPLETE"
    assert "mismatched prompt hashes" in w4.markdown(summary)


def test_t6_frozen_state_margin_and_failed_arm(tmp_path):
    probe(tmp_path)
    data = json.loads((tmp_path / "probe.json").read_text())
    arms = data["eval_results"]["4096"]["arms"]
    arms["shuffled_write_key"].update(q6_margin=1, identical_writes=False)
    arms["slow_zero"]["status"] = "failed"
    write(tmp_path, "probe", data)
    summary = w4.aggregate(tmp_path)
    assert summary["gates"]["t6"]["status"] == "FAIL"
    assert gate(summary, "t6", "q6_margin vs shuffled_write_key")["status"] == "FAIL"
    assert gate(summary, "t6", "slow_zero valid rows")["status"] == "INCOMPLETE"
    assert summary["statuses"]["failed"] == 1


def test_non_ok_timing_requests_cannot_promote_a_serving_arm(tmp_path):
    serve(tmp_path, "native_full_kv", 90, 300, 120, p95=100)
    serve(tmp_path, "idf_Gsafe", 30, 200, 100)
    data = json.loads((tmp_path / "idf_Gsafe.json").read_text())
    data["serving_summary"]["idf_Gsafe"]["failures"] = [
        dict(phase="timing", cohort_id="test/4", status="oom", error="allocation failed")]
    write(tmp_path, "idf_Gsafe", data)
    summary = w4.aggregate(tmp_path)
    assert summary["statuses"]["oom"] == 1
    assert "allocation failed" in w4.markdown(summary)
    assert summary["gates"]["serving"]["status"] == "INCOMPLETE"



def test_semantic_gain_boundary_is_strict(tmp_path):
    retrieval(tmp_path)
    for arm, hits in (("A4_bge", 63), ("A4_bge_shuf", 60)):
        data = json.loads((tmp_path / f"{arm}.json").read_text())
        data["rows"] = [
            dict(status="ok", branch=arm, length=16384, exp_id=i // 5, book_idx=i % 5, item_id=i,
                 metrics={"hit@16": i < hits, "hit@64": True, "contains_ci": True,
                          "full_needle_coverage@16": i < hits}, timings=dict(ingest_ms=90, route_ms=12))
            for i in range(100)]
        write(tmp_path, arm, data)
    summary = w4.aggregate(tmp_path)
    check = gate(summary, "path_a", "semantic gain vs A4_bge_shuf")
    assert check["observed"] == 3 and check["status"] == "FAIL"


def test_geometry_uncertainty_and_reversed_replication(tmp_path):
    rows = geometry_rows()
    for row in rows:
        if row["length"] == 16384 and row["branch"] == "D":
            row["metrics"]["exact_4digit"] = row["pair_id"] != 0
    write(tmp_path, "geom", dict(mode="geometry", rows=rows))
    summary = w4.aggregate(tmp_path)
    lower = gate(summary, "geometry", "95% CI lower bound")
    assert lower["observed"] == 0 and lower["status"] == "HOLD"
    for row in rows:
        if row["length"] == 65536:
            row["metrics"]["exact_4digit"] = row["branch"] != "Gsafe"
    write(tmp_path, "geom", dict(mode="geometry", rows=rows))
    assert w4.aggregate(tmp_path)["gates"]["geometry"]["status"] == "FAIL"


def test_nohalo_and_8lex_8bge_resolve_existing_shuffled_nulls(tmp_path):
    rows = [
        dict(
            branch=arm, status="ok", length=16384, cohort_id=f"nolima/{i}",
            timings=dict(ingest_ms=100, route_ms=10),
            metrics={
                "exp_id": i // 2, "book_idx": i % 2, "test_id": str(i),
                "any_page_hit@16": i < (6 if arm in ("A4_bge_nohalo", "A6_8lex_8bge") else 2),
                "hit@64": i < 8, "full_needle_coverage@16": i < 5,
                "contains_ci": i < 2,
            },
        )
        for arm in ("A4_bge_nohalo", "A4_bge_shuf", "A6_8lex_8bge", "A5_bge_shuf")
        for i in range(10)
    ]
    write(tmp_path, "nolima", dict(
        path="A", suite="nolima", stage="confirm_fresh", reader_layout="Gsafe",
        split_kind="placement_replication", rows=rows,
    ))
    ku = [
        dict(branch=arm, length=16384, status="ok", metrics=dict(
            question_id=f"id{i}", evidence_cohort="complete", ans_substr=True,
        ))
        for i in range(78)
        for arm in ("A2_idf", "A4_bge_nohalo", "A6_8lex_8bge")
    ]
    write(tmp_path, "ku", dict(
        path="A", suite="longmemeval_ku", reader_layout="Gsafe",
        ku_policy="fixed_pack", rows=ku,
    ))
    summary = w4.aggregate(tmp_path)
    assert summary["gates"]["path_a"]["status"] == "PASS"
    metrics = [c["metric"] for c in summary["gates"]["path_a"]["checks"]]
    assert "semantic gain vs A4_bge_shuf" in metrics
    assert "semantic gain vs A5_bge_shuf" in metrics
    assert "semantic gain vs A4_bge_nohalo_shuf" not in metrics
    assert "semantic gain vs A6_8lex_8bge_shuf" not in metrics

