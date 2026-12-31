"""Offline Wave 5 transfer and scoreboard regressions."""
import importlib
import json
import math
from pathlib import Path
import subprocess
import sys
import weakref

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from hegelkv.v4.w5 import run_t9c_bright as bright

agg = importlib.import_module("workflow.03_meis_v4.w5.aggregate_wave5")


def write_results(root, results):
    root.mkdir(parents=True, exist_ok=True)
    for i, result in enumerate(results):
        (root / f"result_{i}.json").write_text(json.dumps(result), encoding="utf-8")


def _dev_panels(passing):
    # The positive fixture sits on all four inclusive cutoffs.
    for split in ("dev_w3", "fresh_confirm_w4"):
        rows = [
            dict(arm="S6", item_index=i, length=16384,
                 metrics={"hit@64": i < (60 if passing else 59),
                          "hit@16": i < (45 if passing else 44)},
                 e2_hit_at_64=i < 65, nohalo_bge_hit_at_64=i < (75 if passing else 74))
            for i in range(100)
        ]
        yield dict(track="T9A", suite="nolima", split=split, model_path="1.5B", skip_reader=True, rows=rows)


def _placements(passing, crossover):
    # S6 passes the S5 marginal criterion on pool only, with one pp answer loss.
    pool, hit, coverage, answers = (150, 120, 100, 20) if passing else (149, 119, 99, 19)
    arms = ["S6", "S3", "legacy_snapkv", "D0_halo16"]
    if not crossover:
        arms += ["S0", "S2", "S5", "S8", "legacy_quest_hiertree"]
    rows = []
    for i in range(100 if crossover else 200):
        # Exactly four families improve in the passing panel, three in the other.
        s3_by_family = (24, 22, 22, 21, 21) if passing else (25, 26, 23, 23, 22)
        for arm in arms:
            final_hit = {
                "S6": i < hit, "S3": i // 5 < s3_by_family[i % 5],
                "S5": i < 120, "S8": i < 100,
                "legacy_snapkv": i % 5 == 0 or (i % 5 == 1 and i < 100),
            }.get(arm, i < 100)
            weak = i % 2 == 0
            rows.append(dict(
                item_index=i, arm=arm, length=16384,
                exp_id=f"family-{i % 5}", book_idx=i % 7, prefix_hash=f"p{i}",
                question_hash="mismatch" if crossover and not passing and i == 0 else f"q{i}",
                gate_strong=not weak,
                ingest_ms=160 if passing else 161, route_ms=(33 if weak else 31) if passing else 34,
                metrics={"hit@16": final_hit, "hit@64": i < (pool if arm == "S6" else 140),
                         "full_needle_coverage@16": final_hit and i < coverage,
                         "contains_ci": i < (answers if arm == "S6" else 22)},
            ))
    return dict(track="T9A", suite="nolima", split="placement_replication_w5",
                model_path="3B" if crossover else "1.5B", rows=rows)


def _ku_panels(passing):
    # Disjoint target-policy improvements give every question a paired mean
    # of 1/3. Resampling cuts independently would give a nonzero CI width.
    policies = [("newest_complete_chronological", 16384),
                ("newest_complete_chronological", 65536),
                ("full_authorized_history", 131072), ("fixed_pack", 16384)]
    for cut, (policy, length) in enumerate(policies):
        rows = []
        for i in range(78):
            rank = (i - cut * 26) % 78
            wins = {"S0": 36, "S2": 36, "S6": 33}
            if passing:
                wins = ({"S0": 36, "S2": 37, "S6": 37} if policy == "fixed_pack"
                        else {"S0": 0, "S2": 28, "S6": 26})
            for arm in ("S0", "S1", "S2", "S3", "S6"):
                rows.append(dict(
                    question_id=f"ku-{i}", arm=arm, length=length,
                    metrics=dict(ans_substr=rank < wins.get(arm, 0),
                                 token_f1=(0.59 if passing else 0.58) if arm == "S6" else 0.60,
                                 evidence_cohort=("complete", "partial", "absent")[i % 3],
                                 ans_substr_num=0, latest_rec=0, all_evid_rec=0),
                ))
        yield dict(track="T9A", suite="longmemeval_ku", model_path="1.5B", ku_policy=policy, rows=rows)


def _diagnostics(passing):
    halo_rows = []
    for length in (16384, 65536):
        for placement in ("centered", "split"):
            for halo in (0, 16):
                for shuffled in (False, True):
                    for i in range(100):
                        exposed = halo == 16 and not shuffled and i < 20
                        neighbor = exposed and passing and placement == "centered"
                        hit = exposed and not passing and placement == "split"
                        halo_rows.append(dict(
                            base_index=i, seq_len=length, alignment=placement, halo=halo,
                            shuffled=shuffled, neighbor_only_capture=neighbor,
                            gold_rank=1 if hit else 20, best_neighbor_rank=1 if neighbor else 22,
                            center_score=0.25, duplicate_adjacent_hits=0,
                            n_gold_pages=1 if placement == "centered" else 2,
                            **{"hit@16": hit, "hit@64": True, "full_coverage@16": hit},
                        ))
    yield dict(track="T9A", mode="halo", rows=halo_rows)
    for model in ("1.5B", "3B"):
        rows = []
        for condition in ("natural", "replaced_miss", "forced_needle_only",
                          "forced_evidence_plus_neutral"):
            isolated = condition.startswith("forced_")
            correct = (15 if passing else 9) if isolated else 10
            for i in range(100):
                rows.append(dict(
                    arm="S6", item_index=i, condition=condition,
                    source_paired_hash=f"route-{i}", prompt_hash=f"prompt-{i}",
                    metrics={"contains_ci": i < correct, "em_ci": i < correct,
                             "full_needle_coverage@16": condition != "natural" or i < 50},
                ))
        yield dict(track="T9A", mode="reader_bottleneck", model_path=model, rows=rows,
                   summary={"reader_limitation": not passing})


def _serving(passing):
    for length in (16384, 65536, 262144):
        for evicted in (False, True):
            n = 64 if evicted or length == 262144 else 128
            arms = ["B3_K1_Gsafe"]
            if length == 16384:
                arms.append("native_full_kv")
            if evicted:
                arms += ["erased_state_K1_Gsafe", "swapped_state_K1_Gsafe"]
            for arm in arms:
                native = arm == "native_full_kv"
                control = "state" in arm
                rows = []
                for i in range(n):
                    exact = (not control) if passing else ((i < 4) == control)
                    for world in (0, 1):
                        rows.append(dict(
                            world=world, pair_id=i, exact_4digit=exact,
                            stale_copy=not exact, linked_payload_hit=exact,
                        ))
                timing = dict(
                    true_cold_ttft_ms=dict(p50=510 if native else (170 if passing else 180),
                                           p95=590 if native else (219 if passing else 220)),
                    true_cold_32tok_ms=dict(p50=600 if native else (400 if passing else 401)),
                    warm_ttft_ms=dict(p50=179 if passing else 180),
                    tokenize_plus_archive_floor_ms=dict(p50=160 if passing else 180),
                )
                yield dict(track="T9B", mode="serving", arm=arm, eval_len=length, evicted=evicted,
                           payload_perm_route_changes=int(not passing), rows=rows, pooled=timing,
                           timing_prompts=32, repetitions=3, warmup=5, n_requests=96)


def _intervention(passing, length):
    arms = ("M1_K1", "M2_K2", "M3_K16_neutral", "M4_K16_competing", "M5_K16_masked_competing")
    errors = ("designated_stale", "other_displayed_code", "unseen_code", "malformed")
    wins = (64, 56, 46, 34, 48) if passing else (49, 44, 44, 46, 47)
    rows = [
        dict(arm=arm, pair_id=i, world=world, exact_4digit=i < k, page_ids=list(range(1, size + 1)),
             write_layout_hash=f"write-{size}", read_layout_hash=f"read-{size}",
             error_class="correct" if i < k else errors[i % 4])
        for arm, k, size in zip(arms, wins, (1, 2, 16, 16, 16)) for i in range(64) for world in (0, 1)
    ]
    return dict(track="T9B", mode="intervention", eval_len=length, rows=rows)


def _shared(passing, length):
    # Concentrate all failures in a single archive to distinguish request
    # resampling from the predeclared whole-archive bootstrap.
    capacity = 128 if length == 65536 else 512
    latency = {"1": 100, "8": 30, "32": 20}
    archives = [dict(archive_id=i, vault_count=capacity, num_projects=capacity if i % 2 else 32,
                     amortized_ms=latency) for i in range(8)]
    rows = [dict(archive_id=i, question_id=f"{i}-{q}", num_projects=a["num_projects"],
                 direct_vault_question=False, intent="current" if q % 2 == 0 else "initial",
                 exact_4digit=i != 0 or q >= (4 if passing else 32))
            for i, a in enumerate(archives) for q in range(32)]
    categories = ("role_ambiguity", "duplicate_heading", "missing", "revoked")
    negatives = dict(n_queries=128, counts=dict.fromkeys(categories, 32),
                     abstentions=dict.fromkeys(categories, 32), unauthorized_resolves=int(not passing))
    negatives["abstentions"]["missing"] -= int(not passing)
    return dict(track="T9B", mode="shared_multiproject", eval_len=length, rows=rows,
                archives=archives, abstention_panel=negatives, summary=dict(amortized_ms=latency))


def test_partial_wave51(tmp_path):
    write_results(tmp_path, list(_dev_panels(True)))
    summary = agg.aggregate(tmp_path)
    sparse = summary["track_9a"]
    assert sparse["dev_screen"]["status"] == "PASS"
    assert all(sparse[k]["status"] == "PENDING" for k in (
        "placement", "crossover", "ku", "halo", "reader_bottleneck",
    ))
    assert all(section["status"] == "PENDING" for section in summary["track_9b"].values())
    assert summary["track_9c"]["status"] == "PENDING"
    assert "PENDING" in agg.markdown(summary)

    # Adequate pool, insufficient hits. This is specifically a ranking failure.
    panels = list(_dev_panels(True))
    panels[0]["rows"][0]["metrics"]["hit@16"] = False
    write_results(tmp_path, panels)
    dev = agg.aggregate(tmp_path)["track_9a"]["dev_screen"]
    assert dev["ranking_failure"] and not dev["stop_large_generation"]
    assert dev["d1_eligibility"] == "PASS"


def test_latency_requires_a_complete_16k_panel():
    dev = list(_dev_panels(True))
    for panel in dev:
        for r in panel["rows"]:
            r.update(ingest_ms=100, route_ms=20, gate_strong=r["item_index"] % 2 == 0)
    assert agg.reduce_9a(dev)["latency"]["status"] == "PASS"
    assert agg.reduce_9a(dev[:1])["latency"]["status"] == "PENDING"

    panel = _placements(True, False)
    rows = [r for r in panel["rows"] if r["arm"] == "S6"]
    for partial in ([], rows[:-1], [dict(r, length=65536) for r in rows],
                    [dict(r, gate_strong=False) for r in rows],
                    [dict(rows[0], gate_strong=None), *rows[1:]],
                    [dict(rows[0], route_ms=None), *rows[1:]]):
        assert agg.reduce_9a([dict(panel, rows=partial)])["latency"]["status"] == "PENDING"
    # A partial placement panel cannot borrow the complete development timings.
    panel["rows"] = [r for r in panel["rows"] if r["arm"] == "S3"]
    assert agg.reduce_9a([*dev, panel])["latency"]["status"] == "PENDING"


def test_incomplete_and_unpaired_serving(tmp_path):
    primary = next(r for r in _serving(True) if r["evicted"])
    primary["pooled"]["true_cold_ttft_ms"]["n"] = 8
    primary.update(n_requests=8, p95_suppressed=True)
    write_results(tmp_path, [primary])
    cell = agg.aggregate(tmp_path)["track_9b"]["serving"]["cells"]["16384_evicted"]
    # No matched controls and too few observations for a p95.
    assert cell["quality"]["status"] == cell["speed"]["status"] == "PENDING"
    assert cell["speed"]["cold_p95_ms"] is None

    intervention = _intervention(True, 16384)
    intervention["rows"][0]["pair_id"] = 1234
    write_results(tmp_path, [intervention])
    with pytest.raises(ValueError, match="pair"):
        agg.aggregate(tmp_path)

    intervention = _intervention(True, 16384)
    intervention["rows"][-1]["page_ids"][-1] += 1
    write_results(tmp_path, [intervention])
    with pytest.raises(ValueError, match="layout"):
        agg.aggregate(tmp_path)


def _assert_sparse(sparse, passing):
    for panel in ("dev_screen", "placement", "ku", "latency"):
        assert sparse[panel]["status"] == ("PASS" if passing else "FAIL")
        gates = sparse[panel]["gates"]
        assert gates and all(value is passing for value in gates.values()), gates
    assert sparse["dev_screen"]["stop_large_generation"] is (not passing)
    assert set(sparse["dev_screen"]["gates"]) == {"pool_at_64", "hit_at_16", "d1_union", "d1_gain"}
    assert set(sparse["placement"]["gates"]) == {
        "hit_at_64", "hit_at_16", "full_coverage_at_16", "contains_ci",
        "vs_s8", "vs_s3", "positive_families", "second_step",
    }
    assert sparse["placement"]["positive_families"] == (4 if passing else 3)
    assert sparse["crossover"]["matched_1p5b"] is passing
    assert sparse["crossover"]["status"] == ("PASS" if passing else "FAIL")
    snap = sparse["placement"]["snapkv"]["hit@16"]
    assert snap["family_ci"]["n"] == len(snap["leave_one_family_out"]) == 5
    assert snap["book_ci"]["n"] == 7
    assert snap["paired_ci"]["n"] == 200
    assert snap["paired_ci"]["mean"] == pytest.approx((60 if passing else 59) / 200)
    ku = sparse["ku"]
    for cut in ("newest_16k", "newest_64k", "full"):
        assert {f"{cut}_{k}" for k in ("vs_s0", "vs_s2", "f1")} <= ku["gates"].keys()
    assert {"fixed_pack", "paired_ci_lo_gt_0"} <= ku["gates"].keys()
    assert ku["default_deployment_blocked"] is (not passing)
    if passing:
        assert ku["paired_ci"]["n"] == 78
        assert ku["paired_ci"]["lo"] == ku["paired_ci"]["hi"] == pytest.approx(1 / 3)
        assert sparse["latency"]["weak"]["route_ms"]["p50"] == 33
        assert sparse["latency"]["strong"]["route_ms"]["p50"] == 31
    assert sparse["halo"]["wrong_page_attribution"] is passing
    assert sparse["halo"]["cross_boundary_context"] is (not passing)
    assert len(sparse["halo"]["table"]) == 16
    assert sparse["reader_bottleneck"]["presentation_interference"] is passing
    assert sparse["reader_bottleneck"]["reader_limitation"] is (not passing)
    common = [r for r in sparse["reader_bottleneck"]["table"]
              if r["stratum"] == "common_complete" and r["metric"] == "contains_ci"]
    assert len(common) == 2 and all(r["n"] == 50 and r["natural"] == 0.2 for r in common)


def _assert_serving(serving, passing):
    assert len(serving["cells"]) == 6
    for name, cell in serving["cells"].items():
        quality, speed = cell["quality"], cell["speed"]
        for endpoint in (quality, speed):
            gates = endpoint["gates"]
            assert gates and all(value is passing for value in gates.values()), (name, gates)
        assert len(quality["gates"]) == (7 if name.endswith("evicted") else 5)
        assert len(speed["gates"]) == (5 if name.startswith("16384") else 3)
        assert speed["cold_speed_floor_exceeded"] is (not passing)
    if passing:
        pair = serving["cells"]["262144_retained"]["quality"]["both_world_exact"]
        assert pair["k"] == pair["n"] == 64
        assert pair["ci95"] == pytest.approx([0.025 ** (1 / 64), 1.0])


def _assert_intervention(intervention, passing):
    assert set(intervention["cells"]) == {"16384", "262144"}
    for cell in intervention["cells"].values():
        errors = cell["by_arm"]["M4_K16_competing"]["errors"]
        assert set(errors) == {"designated_stale", "other_displayed_code", "unseen_code", "malformed"}
        assert sum(errors.values()) == (60 if passing else 36)
        for rank, key in enumerate(("K1>K2", "K2>neutral", "neutral>competing", "masked>competing")):
            contrast = cell["contrasts"][key]
            assert contrast["status"] == ("PASS" if passing else "FAIL")
            if passing:
                b = 8 + 2 * rank
                # Exact null tail with c=0, adjusted in descending order of b.
                assert (contrast["b"], contrast["c"]) == (b, 0)
                assert contrast["delta"] == b / 64
                assert contrast["ci95"]["lo"] > 0
                assert contrast["p_mcnemar"] == 2 ** (1 - b)
                assert contrast["p_holm"] == (rank + 1) * 2 ** (1 - b)


@pytest.mark.parametrize("passing", [True, False])
def test_complete_wave5(tmp_path, passing):
    results = [*_dev_panels(passing), _placements(passing, False), _placements(passing, True),
               *_ku_panels(passing), *_diagnostics(passing), *_serving(passing),
               _intervention(passing, 16384), _intervention(passing, 262144),
               _shared(passing, 65536), _shared(passing, 262144), *bright_results(passing)]
    write_results(tmp_path, results)
    report = agg.aggregate(tmp_path)
    json.dumps(report, allow_nan=False)
    _assert_sparse(report["track_9a"], passing)
    binding = report["track_9b"]
    expected = "PASS" if passing else "FAIL"
    assert all(panel["status"] == expected for panel in binding.values())
    _assert_serving(binding["serving"], passing)
    _assert_intervention(binding["intervention"], passing)
    shared = binding["shared_multiproject"]["cells"]
    assert set(shared) == {"65536", "262144"}
    for length, cell in shared.items():
        assert cell["archive_ci"] == {
            "seed": 611, "n_resamples": 10000, "n": 8, "hi": 1.0,
            "mean": (252 if passing else 224) / 256,
            "lo": (244 if passing else 160) / 256,
        }
        assert cell["unauthorized_resolves"] == int(not passing)
        assert len(cell["abstentions_by_category"]) == 4
        assert cell["abstentions_by_category"]["missing"] == (32 if passing else 31)
        assert set(cell["by_num_projects"]) == {"32", "128" if length == "65536" else "512"}
        assert cell["amortized_ms"] == {"1": 100, "8": 30, "32": 20}
        assert all(value is passing for value in cell["gates"].values())
    assert report["track_9c"]["status"] == expected
    assert report["track_9c"]["gates"] == {
        "s6_vs_s2_macro_ge_002": passing, "s6_vs_s2_ci_lo_gt_0": passing,
        "positive_domains_ge_5": passing, "s6_vs_s3_loss_le_001": passing,
        "s6_vs_doc_bm25_loss_le_001": passing,
    }
    assert expected in agg.markdown(report)


def bright_results(passing=True):
    # Different domain sizes so weighting by query instead of domain is detectable.
    domains = {}
    for i, domain in enumerate(bright.BRIGHT_DOMAINS):
        scores = {"S6": .6 if passing else .4, "S2": .5 + .01 * i,
                  "S3": .61, "doc_bm25": .61, "S8": .4}
        domains[domain] = dict(rows=[
            dict(query_id=f"q{j}", literal_overlap=j / (4 + i),
                 metrics={a: {"nDCG@10": s, "Hit@16": int(j != 0)} for a, s in scores.items()})
            for j in range(4 + i)
        ])
    return [dict(track="9C", revision=bright.BRIGHT_PINNED_REV, arms=list(bright.ARMS),
                 domains=domains, status="FAIL" if passing else "PASS")]


def _parquet_fixture(root):
    import pyarrow as pa
    import pyarrow.parquet as pq

    docs = [("skip", "opal wind opal wind"), ("A01", "opal wind"),
            ("B02", "ocean reef"), ("D04", "desert"),
            ("C03", "opal " + "basalt " * 125 + "wind")]
    docs += [(f"P{i:02d}", f"crystal silver comet {i}") for i in range(35)]
    queries = ["opal wind", "ocean", "desert", "unknown", "crystal"]
    gold = [["A01", "C03"], ["B02"], ["D04"], ["B02"], ["P34"]]
    for domain in bright.BRIGHT_DOMAINS[:2]:
        for folder, data in (
            ("documents", dict(id=[d for d, _ in docs], content=[s for _, s in docs])),
            ("examples", dict(id=[f"secret-{i}" for i in range(len(queries))],
                              query=queries, excluded_ids=[["skip"]] * len(queries), gold_ids=gold,
                              reasoning=["REASONING_FORBIDDEN"] * len(queries),
                              gold_answer=["ANSWER_FORBIDDEN"] * len(queries))),
        ):
            path = root / folder / f"{domain}-00000-of-00001.parquet"
            path.parent.mkdir(exist_ok=True)
            pq.write_table(pa.table(data), path)
    return queries, gold


def test_bright_streaming_detached_parquet(tmp_path, monkeypatch):
    queries, gold = _parquet_fixture(tmp_path)
    output = tmp_path / "scores.json"
    stores, runs, scored, prompts = [], [], [], []
    load, build = bright.load_bright_domain, bright.CorpusPageBM25Store.from_documents
    retrieve = bright._retrieve
    from hegelkv.v4.w4.expansion import QueryAssociativeExpander
    next_logits = QueryAssociativeExpander._next_logits

    def log_prompts(self, batch):
        prompts.extend(batch)
        return next_logits(self, batch)

    def once(*args, **kwargs):
        store = build(*args, **kwargs)
        stores.append(weakref.ref(store))
        return store

    def guarded_load(root, name):
        assert all(ref() is None for ref in stores)
        docs, public, labels, meta = load(root, name)

        class Detached:
            @property
            def gold_ids(self):
                assert runs[-1] == name and stores[-1]() is None
                scored.append(name)
                return labels.gold_ids
        return docs, public, Detached(), meta

    def guarded_retrieve(args, store, public, tokenizer, expander):
        assert public == [(q, frozenset({"skip"})) for q in queries]
        frozen = retrieve(args, store, public, tokenizer, expander)
        assert all("metrics" not in r and "literal_overlap" not in r for r in frozen)
        runs.append(args.domains[len(runs)])
        return frozen

    monkeypatch.setattr(bright, "load_bright_domain", guarded_load)
    monkeypatch.setattr(bright.CorpusPageBM25Store, "from_documents", staticmethod(once))
    monkeypatch.setattr(bright, "_retrieve", guarded_retrieve)
    monkeypatch.setattr(QueryAssociativeExpander, "_next_logits", log_prompts)
    args = ["--bright-dir", str(tmp_path), "--domains", *bright.BRIGHT_DOMAINS[:2],
            "--model-path", "tiny", "--device", "cpu", "--output-json", str(output)]
    assert bright.main(args) == 0
    with pytest.raises(FileExistsError):
        bright.main(args)
    assert len(stores) == 2 and all(ref() is None for ref in stores)
    assert set(scored) == set(runs) == set(bright.BRIGHT_DOMAINS[:2])
    assert all("FORBIDDEN" not in p and "secret-" not in p for p in prompts)
    assert all(sum(p == template.format(question=q) for p in prompts) == 2
               for q in queries for template in bright.ASSOC_PROMPTS)
    report = json.loads(output.read_text())
    assert report["status"] == "PENDING" and report["null_cache_bytes"] > 0
    assert report["ranking_unit"] == {a: "max_page" if a != "doc_bm25" else "document"
                                      for a in bright.ARMS}
    for d in report["domains"].values():
        assert d["n_queries"] == 5 and d["n_pages"] > d["n_docs"] == 40
        assert d["page_posting_bytes"] > d["doc_posting_bytes"] > 0
        assert d["index_build_ms"] >= 0
        assert d["low_literal_overlap_quartile"]["n"] == 2
        assert len(d["contrasts"]) == 4
        rows = d["rows"]
        assert rows[3]["literal_overlap"] == 0 and rows[0]["literal_overlap"] == 1
        assert rows[0]["gate"]["eligible_pages"] == d["n_pages"] - 1
        assert rows[0]["gate"]["strong"] and rows[0]["gate"]["c1"] == 2
        assert rows[0]["ranked_doc_ids"]["S2"] == rows[0]["ranked_doc_ids"]["S6"]
        assert rows[0]["ranked_doc_ids"]["S2"] == rows[0]["ranked_doc_ids"]["S8"]
        assert rows[3]["gate"]["empty"]
        assert sorted(r["s8_donor_index"] for r in rows) == list(range(len(rows)))
        for i, row in enumerate(rows):
            assert row["s8_donor_index"] != i
            assert set(row["metrics"]) == set(bright.ARMS)
            if not row["gate"]["strong"]:
                for arm in ("S6", "S8"):
                    assert len(row["terms"][arm + "_E1"]) <= 24
                    assert 0 < len(row["terms"][arm]) <= 32
            for a, ranking in row["ranked_doc_ids"].items():
                assert "skip" not in ranking and len(ranking) == len(set(ranking))
                outcome = row["metrics"][a]
                assert 0 <= outcome["nDCG@10"] <= 1
                assert outcome["Hit@16"] == int(bool(set(ranking[:16]).intersection(gold[i])))
        assert rows[4]["metrics"]["doc_bm25"]["Hit@16"] == 0
        assert rows[0]["metrics"]["S2"]["nDCG@10"] == 1
    reduced = agg.aggregate(tmp_path)["track_9c"]
    assert reduced["contrasts"] == report["contrasts"] and reduced["status"] == "PENDING"


def test_document_and_max_page_bm25_and_smoke_limits(tmp_path, capsys):
    from hegelkv.sota_bench.run_sota_eval import _TinyTokenizer

    tokenizer = _TinyTokenizer()
    # Same lengths, identical document tf. Only one document co-locates both hits.
    ids = tokenizer.encode("red fox", add_special_tokens=False)
    filler = tokenizer.encode(" green")[0]
    store = bright.CorpusPageBM25Store.from_documents(
        ["A", "B"], [[ids[0], filler, filler, ids[1]], [*ids, filler, filler]], page_size=2)
    args = bright.parse_args(["--arms", "doc_bm25", "S2", "--model-path", "tiny"])
    ranked = bright._rank(args, store, ids, tokenizer, frozenset(), set(), {})
    assert ranked == {"doc_bm25": ["A", "B"], "S2": ["B", "A"]}
    bright.main(["--dry-run"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["requested_domains"] == list(bright.BRIGHT_DOMAINS)
    assert plan["arms"] == list(bright.ARMS)
    assert (plan["page_size"], plan["top_k"], plan["seed"], plan["dtype"]) == (64, 100, 611, "bf16")
    _parquet_fixture(tmp_path)
    path = tmp_path / "smoke.json"
    path.write_text("old")
    bright.main(["--bright-dir", str(tmp_path), "--domains", "biology", "--model-path", "tiny",
                 "--arms", "doc_bm25", "S2", "--max-docs", "3", "--max-queries", "1",
                 "--device", "cpu", "--output-json", str(path), "--overwrite"])
    run = json.loads(path.read_text())
    assert run["smoke"] and run["status"] == "PENDING"
    assert run["domains"]["biology"]["n_docs"] == 3
    assert run["domains"]["biology"]["n_queries"] == 1
    assert set(run["macro"]) == {"S2", "doc_bm25"} and not run["contrasts"]


def test_positive_page_rrf_weak_fusion_and_binary_metrics():
    assert bright._rrf({20: 2., 10: 2., 0: 1.}, {20: 3., 1: 2.}) == pytest.approx(
        {10: 1 / 61, 20: 1 / 62 + 1 / 61, 0: 1 / 63, 1: 1 / 62})
    assert bright._combine({20: 4., 10: 2.}, {20: 1., 1: 2.}) == pytest.approx(
        {10: .075, 20: .65, 1: 1.})
    assert bright._combine({2: 4.}, {}) == {2: 4.}
    doc_ids = list(map(str, range(20)))
    assert bright._metrics(doc_ids, {"15"}) == {"nDCG@10": 0, "Hit@16": 1}
    assert bright._metrics(doc_ids, {"16"}) == {"nDCG@10": 0, "Hit@16": 0}
    assert bright._metrics(doc_ids, {"1", "2", "15"})["nDCG@10"] == pytest.approx(
        (1 / math.log2(3) + .5) / (1 + 1 / math.log2(3) + .5))


def test_expansion_reuses_unfiltered_logits_and_corpus_variants(monkeypatch):
    import torch
    from hegelkv.sota_bench.run_sota_eval import _TinyTokenizer

    tok = _TinyTokenizer()
    fox, space_fox, red, cue = [tok.encode(w)[0] for w in ("Fox", " fox", "red", "cue")]
    fillers = [tok.encode(f"term{chr(65 + i // 26)}{chr(65 + i % 26)}")[0] for i in range(300)]
    model = bright.Wave5AssociativeExpander(tokenizer=tok)
    seen = []

    def fake_logits(batch):
        seen.append(batch)
        logits = torch.zeros((len(batch), tok.vocab_size))
        # Low-ranked Fox has a larger lift than either of the archive tokens.
        logits[:, fillers] = 4.
        logits[:, [fox, red, cue]] = torch.tensor([-6., -1., -3.])
        for i, prompt in enumerate(batch):
            if "original" in prompt:
                logits[i, [fox, red, cue]] = torch.tensor([3., 2., 1.])
        return logits

    monkeypatch.setattr(model._runner, "_next_logits", fake_logits)
    archive = {space_fox: None, red: None, cue: None}
    probes = bright._CorpusExpansion(model, archive)
    output, other = {}, {}
    probes.probe("original", {"original"}, [(output, "S6", {"original"}),
                                            (other, "S8", {"fox"})], output)
    assert list(map(len, seen)) == [2, 2, 8]
    assert output["S3"] == []  # Both W4 top-256 lists are outside the corpus.
    assert output["S6_E1"][0] == (space_fox, 1.0)
    assert space_fox not in dict(other["S8"]) and other["S8_E1"][0] == (red, 1.0)
    assert output["S6_mediators"] == other["S8_mediators"]
    reference = model.expand_item_e2("original", archive.keys(), query_words={"original"})
    assert dict(reference.e2_terms) == pytest.approx(dict(output["S6"]))


def test_bright_bootstrap_fixed_domain_weights_and_cli(tmp_path):
    run, = bright_results()
    domains = run.pop("domains")
    results = [dict(run, domains={name: data}) for name, data in domains.items()]
    write_results(tmp_path, results)
    md, output = tmp_path / "report.md", tmp_path / "report.json"
    args = ["--results-dir", str(tmp_path), "--out-json", str(output), "--out-md", str(md)]
    subprocess.run([sys.executable, "-B", agg.__file__, *args], check=True)
    report = json.loads(output.read_text())
    c = report["track_9c"]
    assert c["status"] == "PASS" and c["n_domains"] == 7
    assert c["macro"]["S2"]["nDCG@10"] == pytest.approx(.53)
    delta = c["contrasts"]["S6 - S2"]
    assert (delta["seed"], delta["n_resamples"], delta["positive_domains"]) == (611, 10000, 7)
    assert [delta[k] for k in ("mean", "lo", "hi")] == pytest.approx([.07] * 3)
    assert "Low overlap nDCG@10" in md.read_text() and "64/64" in md.read_text()
    # A second reduction must not treat its own output as new observations.
    agg.main(args)
    assert json.loads(output.read_text()) == report

    first = domains["biology"]["rows"]
    for r, value in zip(first, [0., 0., 1., 1.]):
        r["metrics"]["S6"]["nDCG@10"] = value
    summary = agg.reduce_9c(results)
    d = summary["contrasts"]["S6 - S2"]
    assert d["mean"] == pytest.approx(.39 / 7)
    assert d["lo"] < 0 < d["hi"]
    assert summary["status"] == "FAIL" and not summary["gates"]["s6_vs_s2_ci_lo_gt_0"]
    assert summary["gates"]["s6_vs_s2_macro_ge_002"]
    with pytest.raises(ValueError, match="Duplicate BRIGHT"):
        agg.reduce_9c(results + results)


@pytest.mark.parametrize("data, reason", [
    ({"rows": [{"route_ms": float("nan")}]}, "Non-finite"),
    ({"rows": [{"metrics": {"score": float("inf")}}]}, "Non-finite"),
    ({"status": "OOM"}, "Unexpected run error"),
    ({"rows": [{"status": "ok", "error": "reader failed"}]}, "Unexpected run error"),
])
def test_bad_inputs_rejected_before_reduction(tmp_path, data, reason):
    write_results(tmp_path, [data])
    with pytest.raises(ValueError, match=reason):
        agg.aggregate(tmp_path)


def test_bright_angle_bracket_gate_matches_a3_on_every_eligible_page(monkeypatch):
    from hegelkv.sota_bench.run_sota_eval import _TinyTokenizer

    tok = _TinyTokenizer()
    query = "compare <vector> and <matrix> operations"
    ids = tok.encode(query)
    docs = ["<vector>", query, "<vector> <matrix>", "compare operations", "unrelated"]
    store = bright.CorpusPageBM25Store.from_documents(
        ["vector", "skip", "both", "other", "empty"], [tok.encode(d) for d in docs])
    weights = {t: 1.0 for t in set(ids) if bright._is_content_term(tok.decode([t]))}
    lexical = store.score_pages_sparse(weights)
    physical = [0, 2, 3, 4]
    gate = bright.colocation_gate

    def checked(hits, eligible, **kwargs):
        assert set(hits) == {"compare", "vector", "matrix", "operations"}
        for p, original in zip(eligible, physical, strict=True):
            total = sum(row.get(p, 0.0) for row in hits.values())
            assert abs(total - lexical.get(original, 0.0)) < 1e-12
        decision = gate(hits, eligible, **kwargs)
        assert physical[decision.top_page] == max(physical, key=lambda p: lexical.get(p, 0.0))
        return decision

    monkeypatch.setattr(bright, "colocation_gate", checked)
    args = bright.parse_args(["--dry-run", "--arms", "S2", "S6"])
    row, = bright._retrieve(args, store, [(query, frozenset({"skip"}))], tok, None)
    expected = [d for d, _ in store.rank_docs_from_pages(lexical, excluded_ids={"skip"})]
    assert row["ranked_doc_ids"]["S2"] == expected


def test_gate_sparse_shift_universe_with_exclusions(monkeypatch):
    from hegelkv.sota_bench.run_sota_eval import _TinyTokenizer

    tokenizer = _TinyTokenizer()
    red, fox = tokenizer.encode("red fox")
    hits = {red: {0: 3., 2: 7., 199999: 4.}, fox: {1: 1., 2: 6., 199999: 4.}}

    class Sparse:
        page_to_doc = range(200000)

        def score_pages_sparse(self, weights):
            token, = weights
            return hits[token]

    gate = bright.colocation_gate

    def checked(contribs, eligible, *, seed, n_trials):
        assert eligible == range(199997)
        assert contribs == {"red": {0: 3., 199996: 4.}, "fox": {1: 1., 199996: 4.}}
        assert (seed, n_trials) == (611, 31)
        return gate(contribs, eligible, seed=seed, n_trials=n_trials)

    monkeypatch.setattr(bright, "colocation_gate", checked)
    result = bright._gate(Sparse(), [red, fox], tokenizer, {2, 5, 192000}, 611)
    assert result["strong"] and result["p_value"] == 1 / 32


def test_no_promotion_on_partial_or_unmatched_inputs(tmp_path):
    dev = list(_dev_panels(True))
    dev[0]["rows"][65]["nohalo_bge_hit_at_64"] = False
    write_results(tmp_path, dev)
    screen = agg.aggregate(tmp_path)["track_9a"]["dev_screen"]
    assert screen["s6_status"] == "PASS" and screen["d1_eligibility"] == "FAIL"

    # Two fixed-pack regressions miss the superiority claim but do not block deployment.
    panels = list(_ku_panels(True))
    for r in panels[-1]["rows"]:
        if r["arm"] == "S6" and r["question_id"] in ("ku-34", "ku-35", "ku-36"):
            r["metrics"]["ans_substr"] = False
    ku = agg.reduce_9a(panels)["ku"]
    assert ku["target_status"] == "PASS" and not ku["gates"]["fixed_pack"]
    assert ku["policies"]["fixed_pack"]["net_vs_s0"] == -2
    assert not ku["default_deployment_blocked"]

    # A warm-only pass and an unmatched native run cannot support a cold claim.
    runs = list(_serving(True))
    cold = next(r for r in runs if r["eval_len"] == 65536)
    cold["pooled"]["tokenize_plus_archive_floor_ms"]["p50"] = 180
    cold["pooled"]["true_cold_ttft_ms"]["p50"] = 181
    speed = agg.reduce_9b([cold])["serving"]["cells"]["65536_retained"]["speed"]
    assert speed["warm_status"] == "PASS" and speed["cold_status"] == "FAIL"
    assert speed["cold_speed_floor_exceeded"]
    runs[0]["gpu_uuid"], runs[1]["gpu_uuid"] = "one", "two"
    with pytest.raises(ValueError, match="gpu_uuid"):
        agg.reduce_9b(runs[:2])
