"""Offline Wave 5 T9A protocol checks with the real tiny CPU reader and encoder."""
from collections import defaultdict
from itertools import product
import json
from types import SimpleNamespace

import pytest
import torch

from hegelkv.v4.w3 import runtime
from hegelkv.v4.w4 import run_path_a as w4
from hegelkv.v4.w5 import contracts as c
from hegelkv.v4.w5 import run_t9a_diagnostics as diagnostics
from hegelkv.v4.w5 import run_t9a_sparse as sparse


ARMS = (*sparse.SPARSE, *sparse.DENSE, "D1")
CPU = ["--device", "cpu", "--model-path", "tiny", "--bge-path", "tiny"]


@pytest.fixture(autouse=True, scope="module")
def cpu():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        torch.set_num_threads(threads)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("t9a")
    books = root / "nolima" / "haystack"
    books.mkdir(parents=True)
    (books / "rand_book_1.txt").write_text(
        (" gray trees blue hills fog river leaf" + "." * 56 + "\n") * 1040, encoding="utf-8",
    )
    names = ("vessel", "rocket", "garden", "cabin", "island")
    cases = [dict(id=f"family{i}", needle=f"Ada placed a {name} beside the river.",
                  questions={"q": f"Who remembers the {name}?"},
                  tests={"T": {"gold_answers": ["Ada"]}}) for i, name in enumerate(names)]
    (books.parent / "needle_set.json").write_text(json.dumps(cases), encoding="utf-8")
    ku = [
        dict(question_id=qid, question_type="knowledge-update", question="Who remembers the vessel?",
             question_date="2025-01-01", answer="Ada", answer_session_ids=sids,
             haystack_dates=["2024-01-01"], haystack_session_ids=["s1"],
             haystack_sessions=[[dict(role="user", content="." * 240),
                                 dict(role="user", content="Ada stored a vessel.", has_answer="s1" in sids),
                                 dict(role="user", content="." * 1800)]])
        for qid, sids in [("a", ["s1"]), ("b", ["s1", "missing"]), ("c", ["missing"])]
    ]
    (root / "longmemeval_s_cleaned.json").write_text(json.dumps(ku), encoding="utf-8")
    return root


def _run(module, data, path, *options):
    assert module.main([*CPU, "--data-dir", str(data), *options, "--output-json", str(path)]) == 0
    report = json.loads(path.read_text(encoding="utf-8"))
    c.assert_finite_json(report)
    return report


def test_plan_seeds_and_loads(data, tmp_path):
    plan = _run(sparse, data, tmp_path / "plan.json", "--dry-run", "--arms", *ARMS,
                "--skip-reader", "--stage", "screen_dev")
    assert plan["seed"] == 601 and plan["panel_seed"] == 1 and plan["reader_layout"] == "Gsafe"
    assert plan["needs_qwen"] and plan["needs_bge"] and plan["arms"] == list(ARMS)
    assert [plan[k] for k in ("page_size", "sink_tokens", "local_window", "top_k", "pool_k")] == [
        64, 64, 512, 16, 64,
    ]
    for arm in ARMS:
        args = sparse.parse_args(["--dry-run", "--skip-reader", "--arms", arm])
        assert args.needs_qwen == (arm in {*sparse.SPARSE[3:], "D1"})
        assert args.needs_bge == arm.startswith("D")
    confirm = sparse.parse_args(["--dry-run", "--split", sparse.PLACEMENT, "--crossover-n", "100"])
    assert (confirm.n_items, confirm.seed, confirm.panel_seed) == (200, 611, 611)
    for split, length in (("fresh_confirm_w4", 16384), ("stress_64k", 65536)):
        args = sparse.parse_args(["--dry-run", "--split", split])
        assert (args.seed, args.panel_seed, args.eval_lens) == (601, 42, length)


@pytest.mark.parametrize("skip", [True, False])
def test_all_arms_and_identical_replay(data, tmp_path, monkeypatch, skip):
    seen = []
    decode = runtime.PackedReader.decode

    def record(self, question_ids, **kwargs):
        seen.append((c.prompt_hash(question_ids), tuple(self.layout.packed_token_ids)))
        return decode(self, question_ids, **kwargs)

    monkeypatch.setattr(runtime.PackedReader, "decode", record)
    flags = ["--skip-reader"] if skip else []
    report = _run(sparse, data, tmp_path / "result.json", "--stage", "screen_dev", "--n-items", "2",
                  "--arms", *ARMS, "--replay-d-arms", "S6", "S3", "--skip-d1-gate-check", *flags)
    assert report["s8_derangement"]["same_family_shortage"] == 0
    assert report["null_cache_bytes"] == 4096 * 2 * 4
    assert len(report["rows"]) == len(ARMS) * 2 and len(report["replay_d_rows"]) == 4
    assert len(seen) == (0 if skip else len(ARMS) * 2 + 4)
    by_item = defaultdict(dict)
    for row in report["rows"]:
        by_item[row["item_index"]][row["arm"]] = row
        assert row["reader_layout"] == "Gsafe" and row["status"] == "ok"
        assert row["effective_k"] == 16
        ranked, pad = row["selected_before_padding"], row["neutral_padding_pages"]
        assert len(row["ranked_proposal_ids"]) <= 64 and ranked == row["ranked_proposal_ids"][:len(ranked)]
        assert row["physical_read_ids"] == sorted(set(ranked + pad))
        assert len(ranked) + len(pad) == 16
        assert {"hit@16", "hit@64", "mrr", "proposal_mrr", "hit@16_before_pad",
                "full_needle_coverage@16"} <= row["metrics"].keys()
        assert ("contains_ci" in row["metrics"]) != skip
        assert (row["bytes"]["packed_kv_bytes"] == 0) == skip
        assert {"gate_strong", "gate_mode", "gate_empty", "gate_p_value", "gate_c1", "gate_ms",
                "expand_e1_ms", "expand_e2_ms", "real_support_size", "n_ties_at_16", "ingest_ms",
                "route_ms", "cue_evidence_by_stage", "cue_novelty", "mediators"} <= row.keys()
    for i, rows in by_item.items():
        assert set(rows) == set(ARMS)
        assert len({r["prompt_hash"] for r in rows.values()}) == 1
        assert rows["D1"]["cost_tier"] == "dense_hybrid" and rows["D1"]["halo_tokens"] == 0
        for name, width in (("D0_halo16", 16), ("D0_nohalo", 0)):
            assert rows[name]["halo_tokens"] == rows[name + "_shuf"]["halo_tokens"] == width
            assert rows[name]["dense_query_index"] == i and rows[name + "_shuf"]["dense_query_index"] == 1 - i
        assert rows["S7"]["gate_mode"] == "max_idf"
        s6, s8 = rows["S6"], rows["S8"]
        assert s6["gate_mode"] == "colocation" and not s6["gate_strong"]
        assert s6["bytes"]["dense_index_bytes"] == 0 and s6["expand_e2_ms"] > 0
        assert s8["donor_index"] == 1 - i and s8["pre_filter_derangement"]
        assert all(s8[k] == s6[k] for k in ("gate_strong", "gate_p_value", "gate_c1", "gate_empty"))
        rand = s8["df_matched_random"]
        assert rand["sampled_count"] + rand["shortage_count"] == rand["requested_count"] == len(s6["e2_terms"])
        assert len(rand["physical_read_ids"]) == 16
        assert len(rows["S4"]["ranked_proposal_ids"]) == min(64, rows["S4"]["real_support_size"])
    for replay in report["replay_d_rows"]:
        source = by_item[replay["item_index"]][replay["arm"]]
        assert replay["reader_layout"] == "D"
        c.assert_paired_geometry_inputs(source, replay)
        assert all(replay[k] == source[k] for k in (
            "ranked_proposal_ids", "physical_read_ids", "paired_hash", "prompt_hash", "prefix_hash",
        ))
    if skip:
        screen = report["dev_screen"]
        assert screen["s6_pool_at_64"] == report["summary"]["S6"]["hit@64"]
        assert screen["s6_hit_at_16"] == report["summary"]["S6"]["hit@16"]
        assert screen["d1_eligibility"] == (screen["e2_plus_nohalo_bge_pool_union_rate"] >= .75
                                            and screen["new_support_over_e2_pp"] >= 10.)
    else:
        # Validate the actual tokens entering the reader, including sink and tail.
        from hegelkv.sota_bench.run_sota_eval import _TinyTokenizer
        args = sparse.parse_args([*CPU, "--data-dir", str(data), "--n-items", "2"])
        items, _ = sparse.load_panel(args, _TinyTokenizer())
        expected = []
        for i, item in enumerate(items):
            case = sparse.Case("nolima", 16384, i, item)
            for arm in ARMS:
                for _ in range(1 + int(arm in ("S6", "S3"))):
                    layout = case.archive().build_layout(by_item[i][arm]["physical_read_ids"],
                                                         n_online=len(case.question) + 32)
                    expected.append((case.question_hash, tuple(layout.packed_token_ids)))
        assert seen == expected


def test_halo_falsifier(data, tmp_path):
    report = _run(diagnostics, data, tmp_path / "halo.json", "--mode", "halo", "--n-cases", "2")
    assert report["skip_reader"] and not report["needs_qwen"] and report["seed"] == 611
    assert len(report["rows"]) == 32
    groups = defaultdict(dict)
    for r in report["rows"]:
        assert r["neighbor_only_capture"] == (r["gold_rank"] > 16 >= r["best_neighbor_rank"])
        assert r["n_gold_pages"] == (2 if r["alignment"] == "split" else 1)
        assert r["hit@16"] == (r["gold_rank"] <= 16)
        assert r["full_coverage@16"] == (max(r["gold_ranks"]) <= 16)
        assert r["hit@64"] == (r["gold_rank"] <= 64)
        assert r["query_index"] == (1 - r["base_index"] if r["shuffled"] else r["base_index"])
        assert -1.001 <= r["center_score"] <= 1.001
        assert r["center_score_delta"] == pytest.approx(r["center_score_64k"] - r["center_score_16k"])
        groups[r["base_index"], r["alignment"], r["halo"], r["shuffled"]][r["seq_len"]] = r
    assert groups.keys() == set(product(range(2), ("centered", "split"), (0, 16), (False, True)))
    for pair in groups.values():
        small, large = pair[16384], pair[65536]
        assert small["local_context_hash"] == large["local_context_hash"]
        assert small["center_score_64k"] == large["center_score"]
        assert small["center_score"] == large["center_score_16k"]
    assert len(report["summary"]["attribution"]) == 8
    # Explicit edge case for split evidence. The other gold page is never a neighbor.
    ranked = [(p, 1. / p) for p in range(1, 70)]
    hit = diagnostics._halo_scores(ranked, [17, 18])
    assert hit["neighbor_only_capture"] and hit["best_neighbor_rank"] == 16
    assert not diagnostics._halo_scores(ranked, [16, 17])["neighbor_only_capture"]


def test_matched_reader_interventions(data, tmp_path, monkeypatch):
    path = tmp_path / "routes.json"
    arms = ["S6", "S3", "D0_halo16"]
    manifest = _run(sparse, data, path, "--skip-reader", "--arms", *arms, "--n-items", "2")
    source = {(r["item_index"], r["arm"]): r for r in manifest["rows"]}
    monkeypatch.setattr(sparse, "_propose", lambda *a, **k: pytest.fail("reader rerouted"))
    options = ["--mode", "reader_bottleneck", "--route-manifest-json", str(path), "--arms", *arms]
    report = _run(diagnostics, data, tmp_path / "reader.json", *options)
    assert report["reader_layout"] == "Gsafe" and len(report["rows"]) == len(source) * 4
    groups = defaultdict(dict)
    for r in report["rows"]:
        assert {"contains_ci", "em_ci"} <= r["metrics"].keys()
        groups[r["item_index"], r["arm"]][r["condition"]] = r
    assert groups.keys() == source.keys()
    assert {r["natural_complete"] for r in report["rows"]} == {True, False}
    for key, rows in groups.items():
        assert rows.keys() == set(diagnostics.CONDITIONS)
        natural, replaced, forced, neutral = (rows[name] for name in diagnostics.CONDITIONS)
        assert natural["physical_read_ids"] == source[key]["physical_read_ids"]
        assert natural["source_paired_hash"] == source[key]["paired_hash"]
        assert natural["reader_prompt_hash"] == source[key]["prompt_hash"]
        assert forced["required_pages"] == forced["physical_read_ids"]
        assert forced["packed_tokens"] + (16 - forced["effective_k"]) * 64 == natural["packed_tokens"]
        assert natural["effective_k"] == replaced["effective_k"] == neutral["effective_k"] == 16
        assert all(replaced[k] == neutral[k] for k in (
            "physical_read_ids", "packed_tokens", "survivor_hash", "write_layout_hash", "read_layout_hash",
        ))
        assert set(neutral["neutral_pages"]) == set(replaced["physical_read_ids"]) - set(forced["required_pages"])
        assert neutral["reader_prefix_hash"] != natural["reader_prefix_hash"]
        ranked = source[key]["selected_before_padding"] + source[key]["neutral_padding_pages"]
        required = set(forced["required_pages"])
        keep = [p for p in ranked if p not in required][:16 - len(required)]
        assert replaced["physical_read_ids"] == sorted(required.union(keep))
        assert (replaced["physical_read_ids"] == natural["physical_read_ids"]) == natural["natural_complete"]
        assert all(r["metrics"]["full_needle_coverage@16"] for r in (replaced, forced, neutral))
    for arm in arms:
        summary = report["summary"][arm]
        assert summary["strata"].keys() == {"complete", "incomplete", "common_complete"}
        assert sum(summary["strata"][k]["natural"]["n"] for k in ("complete", "incomplete")) == 2
        assert {"presentation_interference", "reader_limitation", "paired_deltas_pp"} <= summary.keys()
    manifest["rows"][-1]["prefix_hash"] = "wrong"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(runtime.PackedReader, "decode", lambda *a, **k: pytest.fail("unvalidated replay"))
    with pytest.raises(ValueError, match="prefix_hash"):
        _run(diagnostics, data, tmp_path / "invalid.json", *options)


@pytest.mark.parametrize("policy", sparse.KU_W5_POLICIES)
def test_ku_policy(data, tmp_path, policy):
    report = _run(sparse, data, tmp_path / "ku.json", "--suite", "longmemeval_ku",
                  "--stage", "ku_policies", "--ku-policy", policy, "--arms", "S2", "S6")
    assert report["audit"]["cohort_counts"] == dict(complete=1, partial=1, absent=1)
    assert report["audit"]["length_quantiles"]["p50"] > 2000
    assert len(report["rows"]) == 6
    for row in report["rows"]:
        assert row["ku_policy"] == policy and row["status"] == "ok"
        metrics = row["metrics"]
        assert metrics["evidence_cohort"] == {"a": "complete", "b": "partial", "c": "absent"}[row["question_id"]]
        assert all(0 <= metrics[k] <= 1 for k in ("ans_substr", "ans_substr_num", "token_f1",
                                                 "latest_rec", "all_evid_rec"))


def test_archived_control_parity_and_legacy(data, tmp_path):
    mapping = {"S0": "A2_idf", "S3": "A7_assoc_expand", "D0_halo16": "A4_bge",
               "D0_nohalo": "A4_bge_nohalo", **{a: a for a in w4.LEGACY}}
    opts = ["--stage", "screen_dev", "--eval-lens", "2304", "--n-items", "2",
            "--seed", "601", "--skip-reader", "--arms"]
    old = _run(w4, data, tmp_path / "w4.json", *opts, *mapping.values())
    new = _run(sparse, data, tmp_path / "w5.json", *opts, *mapping)
    for a, b in zip(old["rows"], new["rows"], strict=True):
        assert mapping[b["arm"]] == a["arm"] and a["status"] == b["status"] == "ok"
        assert a["ranked_proposal_ids"] == b["ranked_proposal_ids"]
        assert a["physical_read_ids"] == b["physical_read_ids"]
        c.assert_paired_geometry_inputs(a, b)


def test_no_lm_lexical_panel_and_output_guards(data, tmp_path, monkeypatch):
    monkeypatch.setattr(w4.run_t7, "Job", lambda *a: pytest.fail("pure lexical loaded Qwen"))
    path = tmp_path / "result.json"
    options = ["--skip-reader", "--split", sparse.PLACEMENT, "--arms", "S0", "S1", "S2",
               "--eval-lens", "3072", "--n-items", "10", "--crossover-n", "5"]
    panel = _run(sparse, data, path, *options)
    assert len(panel["rows"]) == 15 and panel["loaded_items"] == 5
    assert len({r["base_family"] for r in panel["rows"]}) == 5
    assert all(r["source_span"] and r["prefix_hash"] for r in panel["rows"])
    with pytest.raises(FileExistsError):
        _run(sparse, data, path, *options)
    result = _run(sparse, data, path, *options, "--overwrite")
    assert panel["cohort_hash"] == result["cohort_hash"]
    monkeypatch.setattr(sparse, "run", lambda args: {"rows": [{"bad": float("nan")}]})
    with pytest.raises(ValueError, match="Non-finite"):
        _run(sparse, data, path, *options, "--overwrite")
    assert json.loads(path.read_text()) == result


def test_donor_prompts_are_filtered_on_recipient_only(data, tmp_path, monkeypatch):
    calls = []
    expand = sparse.Wave5AssociativeExpander.expand_item_e1
    propose = sparse._propose

    def inspect_proposal(arms, public, query, *args, **kwargs):
        assert not hasattr(kwargs["job"], "args")
        assert vars(public).keys() == {"ids", "spans", "question", "excluded", "eligible"}
        assert query.store._wrapper_suite is None
        return propose(arms, public, query, *args, **kwargs)

    def inspect_probe(self, question, archive_token_ids, *, query_words, **kwargs):
        assert not kwargs.get("keep_logits", False)
        out = expand(self, question, archive_token_ids, query_words=query_words, **kwargs)
        assert out.actual_probe_logits is None
        calls.append((question, set(archive_token_ids), set(query_words)))
        return out

    monkeypatch.setattr(sparse, "_propose", inspect_proposal)
    monkeypatch.setattr(sparse.Wave5AssociativeExpander, "expand_item_e1", inspect_probe)
    report = _run(sparse, data, tmp_path / "s8.json", "--n-items", "2", "--skip-reader", "--arms", "S8")
    assert len(calls) == 4
    for i, row in enumerate(report["rows"]):
        own, donor = calls[i * 2:i * 2 + 2]
        assert own[0] != donor[0] == calls[2 * (1 - i)][0]
        assert own[1:] == donor[1:] and donor[1] != calls[2 * (1 - i)][1]
        assert all(t in own[1] for t, _ in row["e2_terms"])
    assert report["summary"]["S8"]["df_matched_random"]["shortage_count"] > 0


def test_gate_fast_path_and_empty_e2():
    from hegelkv.sota_bench.run_sota_eval import _TinyTokenizer
    from hegelkv.v4.w5.expand import W5ExpansionOutput

    tokenizer = _TinyTokenizer()
    ids = tokenizer.encode(" rare quartz")
    prefix = [46] * 16384
    prefix[640:642] = ids
    store = sparse.Wave5PostingStore.build(prefix)
    eligible = range(1, 248)
    query = w4.RetrievalQuery(" rare quartz", ids, 0.)
    lex = dict(store.score_positive_bm25(ids, eligible_pages=eligible, tokenizer=tokenizer))
    dense = w4.Selection([20, 21], [20, 21], dense_index_bytes=1024)
    routes = sparse._gated_routes(
        sparse.GATED, store, eligible, query, None, tokenizer, None, 601, lex, 0., dense, None, False,
    )
    assert all(r.selected == [10] and r.diag["gate_strong"] for r in routes.values())
    assert all(not r.diag.get("expand_ms") for r in routes.values())

    # With a single matched word and zero expansion, only S6 may fall back to L.
    query = w4.RetrievalQuery(" rare", ids[:1], 0.)
    empty = W5ExpansionOutput([], [], {}, [], [], None, 0, 0., 0., 0.)
    probe = SimpleNamespace(expand_item_e1=lambda *a, **k: empty, expand_item_e2=lambda *a, **k: empty)
    routes = sparse._gated_routes(
        {"S6", "S9", "D1"}, store, eligible, query, None, tokenizer, probe, 601,
        lex, 0., dense, None, False,
    )
    assert routes["S6"].pool == [10] and routes["S6"].diag["branch"] == "weak_fallback_lex"
    assert routes["S9"].pool == [] and routes["D1"].pool == [20, 21]


def test_dev_thresholds_use_unfused_e2():
    cases = [SimpleNamespace(item=SimpleNamespace(gold_needle_pages={7})) for _ in range(20)]

    def screen(n_pool, n_final, n_e2, n_dense):
        frozen = [
            {"S6": w4.Selection([7] if i < n_pool else [], [7] if i < n_final else [],
                                diag={"e2_pool_ids": [7] if i < n_e2 else []}),
             "D0_nohalo": w4.Selection([7] if i < n_dense else [], [])}
            for i in range(20)
        ]
        return sparse._dev_screen(cases, frozen)

    blocked = screen(11, 8, 13, 14)
    assert blocked["stop_large_generation"] and not blocked["ranking_failure"]
    assert not blocked["d1_eligibility"]
    ranking = screen(12, 8, 14, 15)
    assert not ranking["stop_large_generation"] and ranking["ranking_failure"]
    assert not ranking["d1_eligibility"] and ranking["new_support_over_e2_pp"] == 5.
    allowed = screen(12, 9, 13, 15)
    assert not allowed["ranking_failure"] and allowed["d1_eligibility"]
    assert allowed["e2_plus_nohalo_bge_pool_union_rate"] == .75
    assert allowed["new_support_over_e2_pp"] == 10.


def test_combined_dev_and_d1_enforcement(data, tmp_path):
    report = _run(sparse, data, tmp_path / "combined.json", "--skip-reader", "--n-items", "2",
                  "--split", "dev_w3", "fresh_confirm_w4", "--arms", "S6", "D0_nohalo", "D1")
    assert report["dev_screen"]["n"] == 4
    assert {r["split"] for r in report["rows"]} == set(sparse.DEV_SPLITS)
    for r in report["rows"]:
        if r["arm"] == "D1":
            assert (r["status"] == "ok") == report["dev_screen"]["d1_eligibility"]
        if r["arm"] == "S6":
            assert r["e2_plus_nohalo_bge_pool_union"] == (r["e2_hit_at_64"] or r["nohalo_bge_hit_at_64"])
    assert report["d1_allowed"] == report["dev_screen"]["d1_eligibility"]


def test_halo_transfer_excludes_displaced_center_hits():
    rows = []
    for length, alignment, i, halo in product(diagnostics.LENGTHS, ("centered", "split"), range(20), (0, 16)):
        # At 16K a center hit is displaced. Only the 64K example was already a miss.
        head = i == 0 and halo == 0 and length == 16384
        neighbor = i == 0 and halo == 16
        rows.append(dict(seq_len=length, alignment=alignment, base_index=i, halo=halo, shuffled=False,
                         local_context_hash="same", query_hash="same", book_idx=1,
                         center_score=0.2, gold_rank=1 if head else 67, neighbor_only_capture=neighbor,
                         duplicate_adjacent_hits=0, **{"hit@16": head, "hit@64": head,
                                                      "full_coverage@16": head}))
    summary = diagnostics._halo_summary(rows)
    assert [r["wrong_page_attribution"] for r in summary["interpretation"]] == [False, True]
    assert {r["center_miss_transfer_pp"] for r in summary["attribution"]} == {0., 5.}


def test_interpretation_compares_neutral_to_replaced_at_fixed_budget():
    rows = []
    for i, condition in product(range(20), diagnostics.CONDITIONS):
        hit = (condition == "forced_needle_only" and i < 10) or (
            condition == "forced_evidence_plus_neutral" and i == 0)
        rows.append(dict(arm="S6", item_index=i, condition=condition, natural_complete=False,
                         common_complete=False, metrics={"contains_ci": hit, "em_ci": False}))
    summary = diagnostics._reader_summary(rows, ["S6"])["S6"]
    assert summary["presentation_interference"] and not summary["reader_limitation"]
    assert summary["paired_deltas_pp"]["forced_evidence_plus_neutral_minus_replaced_miss"]["contains_ci"] == 5
    for r in rows:
        r["metrics"]["contains_ci"] = False
    summary = diagnostics._reader_summary(rows, ["S6"])["S6"]
    assert summary["reader_limitation"] and not summary["presentation_interference"]
