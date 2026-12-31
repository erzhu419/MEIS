"""CPU smoke tests and request-boundary checks for T9B."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import mock_open

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hegelkv.sota_bench.run_sota_eval import _TinyTokenizer
from hegelkv.v4.w5 import contracts as c
from hegelkv.v4.w5 import run_t9b_serving as runner


CPU = ["--model-path", "tiny", "--device", "cpu"]
ERRORS = {"correct", "designated_stale", "other_displayed_code", "unseen_code", "malformed"}


def _cli(mode, *args):
    # Each measured comparator owns its model, tokenizer, process and warmup.
    result = subprocess.run(
        [sys.executable, "-B", "-m", runner.__name__, "--mode", mode, *CPU, *args],
        cwd=ROOT, capture_output=True, text=True, timeout=360,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    c.assert_finite_json(report)
    assert report["seed"] == 611
    assert report["token_cache_bytes"] > 0 and report["token_cache_build_ms"] >= 0
    return report


@pytest.mark.parametrize("arm,evicted,k", [
    ("B3_K1_Gsafe", False, 1),
    ("B3_K1_D", False, 1),
    ("B3_K16_Gsafe", False, 16),
    ("masked_idf_K16_Gsafe", False, 16),
    ("shuffled_binding_K1_Gsafe", False, 1),
    ("native_full_kv", False, 247),
    ("B3_K1_Gsafe", True, 1),
    ("erased_state_K1_Gsafe", True, 1),
    ("swapped_state_K1_Gsafe", True, 1),
])
def test_serving(arm, evicted, k):
    report = _cli("serving", "--arm", arm, "--eval-pairs", "1", "--warmup", "0",
                  "--timing-prompts", "1", "--repetitions", "1", *(["--evicted"] if evicted else []))
    assert report["status"] == "ok" and report["primary_arm"] == "B3_K1_Gsafe"
    assert report["n_requests"] == len(report["samples"]) == 1
    sample, = report["samples"]
    times = sample["timings"]
    t, warm = sample["timestamps"], sample["warm_timestamps"]
    phases = ("t_query", "t_route_end", "t_replay_end", "t_first_tok", "t_8tok", "t_32tok")
    marks = [t["t0"], t["t_tok_end"], t["t_ingest_end"], *(t[p] for p in phases),
             *(warm[p] for p in phases)]
    assert marks == sorted(marks)
    for timing, end, start in (
        ("true_cold_ttft_ms", "t_first_tok", "t0"),
        ("true_cold_32tok_ms", "t_32tok", "t0"),
        ("tokenize_plus_archive_floor_ms", "t_ingest_end", "t0"),
        ("pretokenized_cold_ttft_ms", "t_first_tok", "t_tok_end"),
    ):
        assert times[timing] == pytest.approx(1000 * (t[end] - t[start]))
    assert times["pretokenized_ttft_ms"] == times["pretokenized_cold_ttft_ms"]
    assert times["warm_ttft_ms"] == pytest.approx(1000 * (warm["t_first_tok"] - warm["t_query"]))
    assert times["warm_32tok_ms"] > times["warm_ttft_ms"] > 0
    assert times["itl_ms"] == pytest.approx(1000 * (t["t_32tok"] - t["t_first_tok"]) / 31)
    assert report["cold_speed_floor_exceeded"] == (times["tokenize_plus_archive_floor_ms"] >= 180)
    for name, value in times.items():
        assert report["pooled"][name]["p50"] == value
        assert report["pooled"][name]["p95"] is None
    assert report["payload_perm_route_changes"] == 0
    assert report["perm_checked_worlds"] == (0 if arm == runner.NATIVE else 2)
    rows = report["rows"]
    assert [r["world"] for r in rows] == [0, 1]
    linked = arm not in (runner.MASKED, runner.NATIVE)
    for r in rows:
        assert r["arm"] == arm and r["pair_id"] == 0
        assert r["payload_perm_route_changes"] == (None if arm == runner.NATIVE else 0)
        assert r["effective_k"] == len(set(r["page_ids"])) == k
        assert r["physical_read_ids"] == sorted(r["page_ids"])
        assert r["packed_tokens"] == 64 + 512 + k * 64
        assert r["layout_name"] == ("C" if arm == runner.NATIVE else "D" if arm == runner.COMPACT else "Gsafe")
        assert 0 < r["generated_tokens"] <= 12
        assert r["error_class"] in ERRORS
        assert r["exact_4digit"] == (r["error_class"] == "correct")
        assert r["stale_copy"] == (r["error_class"] == "designated_stale")
        assert r["abstained"] is False
        assert r["link_status"] == ("active" if linked else "not_applicable")
        assert (r["state_bytes"] > 0) == linked
        assert (r["posting_bytes"] > 0) == (arm in (runner.MASKED, runner.ORIGINAL))
        assert r["packed_kv_bytes"] > 0 and r["host_ram_bytes"] > 0 and r["peak_device_bytes"] == 0
        assert r["token_cache_bytes"] >= report["token_cache_bytes"]
        assert len(r["rebound_exact"]) == (0 if arm == runner.NATIVE else 3)
        if arm.startswith("B3_"):
            assert r["linked_payload_hit"] and r["active_and_directive_hit"] == (k == 16)
    if evicted:
        assert rows[0]["prefix_hash"] == rows[1]["prefix_hash"]
        assert times["capture_ms"] > 0 and all(r["eviction_verified"] for r in rows)
        assert (times["donor_capture_ms"] > 0) == (arm == runner.SWAPPED)
        pair = runner.make_w5_load_pair(_TinyTokenizer(), 16384, 32)
        docs = [pair.control_doc, pair.revision_doc]
        for i, row in enumerate(rows):
            target = (docs[i].initial_page if arm == runner.ERASED else
                      docs[1-i].live_page if arm == runner.SWAPPED else docs[i].live_page)
            assert row["page_ids"] == [target] and docs[i].directive_page not in row["page_ids"]
    summary = report["summary"]
    assert summary["pairs"] == 1 and summary["worlds"] == 2
    exact = sum(r["exact_4digit"] for r in rows)
    for key, count, n in (("world_exact", exact, 2), ("both_world_exact", int(exact == 2), 1),
                          ("stale_rate", sum(r["stale_copy"] for r in rows), 2)):
        assert summary[key] == count / n
        assert summary["exact_binomial_ci"][key] == pytest.approx(c.exact_clopper_pearson_interval(count, n))


def test_intervention():
    report = _cli("intervention", "--eval-pairs", "1", "--eval-len", "16384")
    assert report["label"] == "primary_diagnostic"
    assert len(report["rows"]) == 10
    names = ["M1_K1", "M2_K2", "M3_K16_neutral", "M4_K16_competing", "M5_K16_masked_competing"]
    for world in range(2):
        rows = {r["arm"]: r for r in report["rows"] if r["world"] == world}
        assert [rows[name]["effective_k"] for name in names] == [1, 2, 16, 16, 16]
        assert all(r["prefix_len"] == 16384 and r["error_class"] in ERRORS for r in rows.values())
        assert len({r["question_hash"] for r in rows.values()}) == 1
        anchors = rows[names[1]]["page_ids"]
        assert rows[names[0]]["page_ids"] == anchors[:1]
        assert rows[names[2]]["page_ids"][:2] == anchors
        for field in ("page_ids", "physical_read_ids", "write_layout_hash", "read_layout_hash"):
            assert all(rows[n][field] == rows[names[2]][field] for n in names[3:])
    contrasts = report["contrasts"]
    assert [(r["better"], r["reference"]) for r in contrasts] == [
        (names[a], names[b]) for a, b in ((0, 1), (1, 2), (2, 3), (4, 3))]
    for r in contrasts:
        ci = r["paired_bootstrap_ci"]
        assert ci["n"] == 1 and ci["seed"] == 611 and ci["n_resamples"] == 10000
        assert r["exact_mcnemar_two_sided"] == c.exact_mcnemar_two_sided(r["b"], r["c"])
        assert r["holm_adjusted_p"] == 1 and not r["credited"]


def test_shared_project_questions_and_abstention():
    report = _cli("shared_multiproject", "--n-archives", "2", "--eval-len", "65536")
    assert report["summary"]["direct_vault_questions"] == 0
    assert len(report["rows"]) == 64
    assert {a["num_projects"] for a in report["archives"]} == {32, 128}
    clusters = {}
    for archive in report["archives"]:
        assert archive["vault_count"] == 128
        aid = archive["archive_id"]
        rows = [r for r in report["rows"] if r["archive_id"] == aid]
        assert len({r["question_hash"] for r in rows}) == 32
        assert Counter(r["intent"] for r in rows) == {"current": 16, "initial": 16}
        assert all(r["linked_payload_hit"] and r["link_status"] == "active" for r in rows)
        clusters[aid] = [r["exact_4digit"] for r in rows]
        for q in (1, 8, 32):
            for name, key in (("amortized_ms", "query_ms"), ("amortized_ttft_ms", "ttft_ms")):
                assert archive[name][str(q)] == pytest.approx(
                    (archive["ingest_ms"] + sum(r[key] for r in rows[:q])) / q)
    assert report["summary"]["cluster_bootstrap_ci"] == c.cluster_bootstrap_ci(clusters)
    panel = report["abstention_panel"]
    assert panel["n_queries"] == 128
    assert report["unauthorized_resolves"] == panel["unauthorized_resolves"] == panel["status_mismatches"] == 0
    assert panel["abstentions"] == dict(role_ambiguity=32, duplicate_heading=32, missing=32, revoked=32)


def _args(*extra):
    return runner.parse_args(["--mode", "serving", "--arm", runner.PRIMARY, *CPU, *extra])


def test_locked_defaults_and_isolation(monkeypatch):
    args = _args()
    assert (args.eval_len, args.num_records, args.eval_pairs, args.perm_checks) == (16384, 32, 128, 16)
    assert (args.timing_prompts, args.repetitions, args.warmup) == (32, 3, 5)
    assert _args("--evicted").eval_pairs == 64
    assert _args("--eval-len", "65536").num_records == 32
    long = _args("--eval-len", "262144")
    assert (long.num_records, long.eval_pairs) == (512, 64)
    assert runner.parse_args(["--mode", "intervention", *CPU]).eval_pairs == 64
    assert runner.parse_args(["--mode", "shared_multiproject", *CPU]).n_archives == 8
    assert len(set(runner._locked_prompts(1, 16))) == 16
    monkeypatch.setattr(runner, "_serving_owner", None)
    runner._claim_arm(runner.PRIMARY)
    with pytest.raises(RuntimeError, match="fresh process"):
        runner._claim_arm(runner.COMPACT)
    for flags in (("--arm", runner.PRIMARY), ("--arm", runner.COMPACT), ("--seed", "511")):
        with pytest.raises(SystemExit):
            _args(*flags)
    with pytest.raises(SystemExit):
        runner.parse_args(["--mode", "serving", "--arm", runner.SWAPPED, *CPU])
    gpu = torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    with pytest.raises(RuntimeError, match="isolate"):
        runner._check_gpu(gpu, "GPU-smoke")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "999999999\n")
    with pytest.raises(RuntimeError, match="exclusive"):
        runner._check_gpu(gpu, "GPU-smoke")


def test_unsupported_native():
    report = _cli("serving", "--arm", "native_full_kv", "--eval-len", "65536")
    assert report["status"] == "unsupported_pos_limit" and not report["rows"]
    assert report["n_requests"] == 0 and report["cold_speed_floor_exceeded"] is None


def test_shared_archive_line_boundaries(monkeypatch):
    tok = _TinyTokenizer()
    env = SimpleNamespace(tok=tok, cache=runner.TokenPieceCache.build(tok),
                          engine=SimpleNamespace(device=torch.device("cpu"), _time=perf_counter))
    text = "OK\n\n" * 256
    expected = tuple(tok.encode(text))
    encode = tok.encode
    monkeypatch.setattr(tok, "encode", lambda s, **kw: encode(s.replace("\n\n", "\n"), **kw))
    session = runner._prepare(env, runner.PRIMARY, text, version="lines", reserve=0,
                              shared_length=len(expected))
    assert runner._check_archive(session, expected) == c.prompt_hash(expected)
    session.invalidate()


def test_raw_encode_donor_capture_and_erasure(monkeypatch):
    tok = _TinyTokenizer()
    pair = runner.make_w5_load_pair(tok, 16384, 32)
    doc, other = pair.control_doc, pair.revision_doc
    run = SimpleNamespace(tok=tok, cache=runner.TokenPieceCache.build(tok),
                          engine=SimpleNamespace(device=torch.device("cpu"), _time=perf_counter))
    encode, ingest = tok.encode, runner.FastPublicBindingIndex.ingest
    encodes, captures = [], []

    def observe_encode(text, **kwargs):
        encodes.append((perf_counter(), text))
        return encode(text, **kwargs)

    def observe_capture(index, ids, tokenizer, **kwargs):
        # No fixture, source position, label, question or visibility hint enters capture.
        assert kwargs == {"token_cache": run.cache}
        captures.append((perf_counter(), tuple(ids)))
        return ingest(index, ids, tokenizer, **kwargs)

    monkeypatch.setattr(tok, "encode", observe_encode)
    monkeypatch.setattr(runner.FastPublicBindingIndex, "ingest", observe_capture)
    session = runner._prepare(
        run, runner.SWAPPED, doc.archive + doc.suffix, version="test", reserve=64,
        remove_page=doc.directive_page, donor_text=other.archive + other.suffix)
    assert [text for _, text in encodes] == [doc.archive + doc.suffix, other.archive + other.suffix]
    assert [ids for _, ids in captures] == [doc.prefix_ids, other.prefix_ids]
    assert all(session.t0 <= timestamp <= session.t_tok_end for timestamp, _ in encodes)
    assert all(session.t_tok_end <= timestamp <= session.t_ingest_end for timestamp, _ in captures)
    archive = session.archive
    assert archive.summary_index is session.native is None
    assert not archive.token_ids[doc.directive_start:doc.directive_start + 64].any()
    assert doc.directive_page not in session.eligible
    for d in (doc, other):
        notice = tok.decode(d.prefix_ids[d.directive_start:d.directive_end])
        assert notice not in tok.decode(archive.token_ids.tolist())
        assert notice not in archive.authorized_state.serialize().decode()
        assert notice not in repr(run.cache.raw_piece)
        assert notice not in repr(session)
    assert runner._select(run, session, doc.question).pages == (other.live_page,)
    session.invalidate()
    assert archive.authorized_state is None
    with pytest.raises(ValueError, match="version"):
        runner._query(run, session, doc.question, natural=True)


def test_floor_and_pooled_requests_with_abstention(monkeypatch):
    args = _args("--eval-pairs", "4", "--timing-prompts", "8", "--repetitions", "2", "--warmup", "1")
    calls = []

    def request(run, args, index, world):
        calls.append((index, world))
        i = len(calls) - 1
        status = "abstained" if i == 1 else "ok"
        # The warmup is outside the measured panel. The failed first request
        # still has a measured floor, and it changes the median at the boundary.
        floor = 181 if i % 2 else 179
        return dict(status=status, pair_id=index, world=world, prefix_hash="p", question_hash="q",
                    timings=dict(tokenize_plus_archive_floor_ms=floor, true_cold_ttft_ms=200 + i))

    monkeypatch.setattr(runner, "_timed_request", request)
    report = {}
    runner._timing_panel(None, args, report)
    assert len(calls) == 17 and calls[1:9] == calls[9:]
    assert len(set(calls[1:9])) == len(report["locked_prompts"]) == 8
    assert report["cold_speed_floor_exceeded"] is True
    floor = report["pooled"]["tokenize_plus_archive_floor_ms"]
    assert (floor["n"], floor["p50"], floor["p95"]) == (16, 180, 181)
    assert report["pooled"]["true_cold_ttft_ms"]["p95"] is None
    assert report["status"] == "incomplete" and report["n_requests"] == 15


@pytest.mark.parametrize("text,error", [
    ("12345 (0123), 4567", "correct"), ("4567 and 0123", "designated_stale"),
    ("code 7777", "other_displayed_code"), ("9999", "unseen_code"), ("x12345", "malformed"),
])
def test_first_exact_code_and_error_class(text, error):
    tok = _TinyTokenizer()
    reply = SimpleNamespace(result=dict(token_ids=tok.encode(text), stop_reason="eos"),
                            layout=SimpleNamespace(packed_token_ids=tok.encode("Vault Other -> 7777\n")),
                            route=runner._Route((), None))
    assert runner._score(tok, reply, "0123", "4567")["error_class"] == error


def test_nonzero_discordances_and_holm_credit():
    wins = dict(M1_K1=60, M2_K2=48, M3_K16_neutral=46, M4_K16_competing=47, M5_K16_masked_competing=58)
    joint = {arm: {i: i < n for i in range(64)} for arm, n in wins.items()}
    rows = runner._contrasts(joint)
    assert [(r["b"], r["c"]) for r in rows] == [(12, 0), (2, 0), (0, 1), (11, 0)]
    assert [r["credited"] for r in rows] == [True, False, False, True]
    assert [r["holm_adjusted_p"] for r in rows] == pytest.approx([4 / 2048, 1, 1, 3 / 1024])
    assert rows[0]["delta_pp"] == 18.75


def test_output_protection(monkeypatch):
    flags = ["--mode", "serving", "--arm", runner.PRIMARY, *CPU, "--output-json", "output.json"]
    monkeypatch.setattr(Path, "exists", lambda self: True)
    monkeypatch.setattr(Path, "mkdir", lambda *a, **kw: None)
    out = mock_open()
    monkeypatch.setattr(Path, "open", out)
    monkeypatch.setattr(runner, "run", lambda args: dict(result=1))
    with pytest.raises(FileExistsError):
        runner.main(flags)
    out.assert_not_called()
    runner.main([*flags, "--overwrite"])
    out.assert_called_once_with("w", encoding="utf-8")
    assert json.loads(out().write.call_args.args[0]) == {"result": 1}
    monkeypatch.setattr(runner, "run", lambda args: dict(result=float("nan")))
    with pytest.raises(ValueError):
        runner.main([*flags, "--overwrite"])
