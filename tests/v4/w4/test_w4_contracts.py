"""Offline CPU tests for Wave 4 audit, retrieval and evaluation contracts."""
from dataclasses import FrozenInstanceError, replace
import json
from pathlib import Path
import random
import re
import sys

import pytest

# Allow the pytest console script to run from an uninstalled checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from hegelkv.sota_bench import datasets
from hegelkv.v4.w3.contracts import gap_positions
from hegelkv.v4.w4 import contracts as w4
from remapkv.regime2.stage0a_benchmark import TinyTokenizer, make_pair


def test_frozen_trace_and_json():
    counts = w4.W4ByteAccounting(token_id_bytes=91, posting_bytes=2, dense_index_bytes=3,
                                 scout_adapter_bytes=5, packed_kv_bytes=100)
    assert counts.total_persistent_index_bytes == 10
    times = w4.W4TimingStats(route_ms=1.25, decode_8tok_ms=3.0)
    trace = w4.W4TraceRecord(
        run_id="run", software_ref={"sha": "abc", "dirty": False}, tokenizer_digest="tok",
        encoder_digest="enc", seed=511, gpu_model="cpu", gpu_uuid="none", dtype="fp32",
        max_pos=32768, prompt_hash="prompt", suite="r6", cohort_id="dev", pair_id=1,
        world=0, branch="D", status="ok", effective_k=2, ranked_proposal_ids=(5, 2),
        physical_read_ids=(2, 5), survivor_hash="surv", route_hash_rope_indep="route",
        write_layout_hash="w", read_layout_hash="r", prefix_hash="p", question_hash="q",
        state_lineage="stateless", bytes=counts, timings=times, metrics={"hit": [True]},
    )
    for obj, name in ((counts, "posting_bytes"), (times, "route_ms"), (trace, "seed")):
        with pytest.raises(FrozenInstanceError):
            setattr(obj, name, 0)
    row = json.loads(json.dumps(trace.to_dict(), allow_nan=False))
    assert row["bytes"]["token_id_bytes"] == 91
    assert row["timings"]["route_ms"] == 1.25
    assert row["metrics"] == {"hit": [True]} and row["ranked_proposal_ids"] == [5, 2]
    detached = trace.to_dict()
    detached["metrics"]["hit"].clear()
    assert trace.to_dict()["metrics"] == {"hit": [True]}
    with pytest.raises(TypeError):
        trace.metrics["hit"] = False
    with pytest.raises(TypeError):
        replace(trace, metrics={"bad": object()}).to_dict()
    for value in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError):
            w4.assert_finite_json({"nested": [value]})
        with pytest.raises(ValueError):
            replace(trace, metrics={"nested": [value]}).to_dict()
        with pytest.raises(ValueError):
            replace(trace, timings=replace(times, ingest_ms=value)).to_dict()


def test_metadata_and_content_digests(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")
    assert w4.software_ref(tmp_path)["sha"] == "unknown"
    assert w4.gpu_identity("cpu") == {"gpu_model": "cpu", "gpu_uuid": "none"}
    assert w4.prompt_hash([1, 2]) == w4.hash_int_seq((1, 2))
    assert w4.prompt_hash("ab") != w4.prompt_hash("ba")
    path = tmp_path / "weights"
    assert w4.file_or_dir_digest(path) == "missing"
    path.write_bytes(b"abc")
    before = w4.file_or_dir_digest(tmp_path)
    cache = tmp_path / "__pycache__"
    cache.mkdir()
    (cache / "ignored.pyc").write_bytes(b"ignored")
    assert w4.file_or_dir_digest(str(tmp_path)) == before
    path.write_bytes(b"cba")
    changed = w4.file_or_dir_digest(tmp_path)
    assert changed != before
    path.rename(tmp_path / "renamed")
    assert w4.file_or_dir_digest(tmp_path) != changed


def test_route_pairing_checks_every_input_but_ignores_geometry():
    route = w4.paired_route_hash_rope_independent
    digest = route([9, 3], [3, 9], [1, 2])
    assert w4.survivor_hash([2, 1, 2]) == w4.hash_int_seq([1, 2])
    assert digest == route([9, 3], [3, 9], [2, 1, 2])
    assert digest != route([3, 9], [3, 9], [1, 2])
    assert digest != route([9, 3], [3], [1, 2])
    assert digest != route([9, 3], [3, 9], [1, 3])
    ref = dict(prefix_hash="p", question_hash="q", survivor_hash="s", route_hash_rope_indep=digest)
    w4.assert_paired_geometry_inputs(dict(ref, branch="D"), dict(ref, branch="Y", read_layout_hash="x"))
    for key in ref:
        with pytest.raises(ValueError):
            w4.assert_paired_geometry_inputs(ref, {**ref, key: "changed"})
        missing = {k: v for k, v in ref.items() if k != key}
        with pytest.raises(ValueError):
            w4.assert_paired_geometry_inputs(missing, missing)


def test_retrieval_wrapper_removal():
    strip = w4.strip_prompt_wrappers
    header, suffix = datasets._TASK_TEMPLATE.split("{haystack}")
    assert strip(header + "Ada sailed.", "nolima") == "Ada sailed."
    assert strip(suffix.format(question="Who sailed?") + "\nAnswer:", "nolima") == "Who sailed?"
    history = "[Session 2024-01-02]\nUser: I moved."
    assert strip(datasets._HISTORY_CHAT + history, "longmemeval_ku") == history
    ku = ("\nQuestion (as of 2025-03-02): Where do I live?\n"
          "Provide only the concise, most up-to-date answer.<|im_end|>\n<|im_start|>assistant\n")
    assert strip(ku, "longmemeval_ku") == "Where do I live?"
    ku = ku.replace("2025-03-02", "2025/03/02 (Sun) 13:00")
    assert strip(ku, "longmemeval_ku") == "Where do I live?"
    assert strip(datasets._HISTORY + history, "longmemeval_ku") == history
    quoted = 'Who wrote "Question: Why?"'
    assert strip(suffix.format(question=quoted), "nolima") == quoted
    question = "What is Project Fox's active 4-digit code?"
    for suite in ("r6", "r6_retained", "r6_evicted"):
        assert strip(f"Question: {question} Output ONLY the 4 digits.\nAnswer:", suite) == question
        assert strip(f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\nCode: ", suite) == question


def test_public_r6_mask_is_invariant_to_three_code_permutations():
    tok = TinyTokenizer()
    doc = make_pair(tok, seq_len=4096, split="test", seed=511).control_doc
    ids = list(doc.prefix_ids)
    text = tok.decode(ids)
    assert w4.strip_prompt_wrappers(text, "r6") == text.split("\n", 1)[1].strip()
    # Derive the independent test oracle entirely from the visible archive.
    starts = [len(tok.encode(text[:m.start()])) for m in re.finditer(r"(?<= -> )[0-9]{4}\n", text)]
    assert len(starts) == 16
    slots = {i for start in starts for i in range(start, start + 4)}
    masked = w4.normalize_r6_payloads(ids, tok)
    assert tuple(ids) == doc.prefix_ids and len(masked) == len(ids)
    assert {i for i, (a, b) in enumerate(zip(ids, masked)) if a != b} == slots
    token, = {masked[i] for i in slots}
    assert not re.search(r"\d", tok.decode([token]))
    for seed in (7, 13, 29):
        order = random.Random(seed).sample(starts, len(starts))
        changed = ids.copy()
        for dst, src in zip(starts, order):
            changed[dst:dst + 4] = ids[src:src + 4]
        assert changed != ids
        assert w4.normalize_r6_payloads(changed, tok) == masked


def test_code_crosses_page_and_only_public_slots_change():
    tok = TinyTokenizer()
    head = tok.encode("In 2024.\nVault Red -> ")
    left = tok.encode("\n") * (62 - len(head)) + head
    middle = tok.encode("\nVault Blue: ")
    end = tok.encode("\nVault Gray -> 12345\n")
    ids = left + tok.encode("4444") + middle + tok.encode("0424") + end
    masked = w4.normalize_r6_payloads(ids, tok, page_size=64)
    marker = masked[62]
    assert not tok.decode([marker]).isdigit()
    assert masked == left + [marker] * 4 + middle + [marker] * 4 + end
    for label in ("Vault Gray ", "Locker Bay Lake: ", "Cabinet Apple = ", "Code: "):
        start = tok.encode(label)
        assert w4.normalize_r6_payloads(start + tok.encode("4444"), tok) == start + [marker] * 4


def test_fast_tokenizer_offsets_with_unicode_and_merged_digits():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = sorted(pre_tokenizers.ByteLevel.alphabet()) + ["44", "12"]
    backend = Tokenizer(models.BPE(dict(zip(vocab, range(len(vocab)))), [("4", "4"), ("1", "2")]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend)
    header = "Café 2024\nVault Red -> "
    ids = tok.encode(header + "4412\n", add_special_tokens=False)
    start = len(tok.encode(header, add_special_tokens=False))
    assert len(ids) == start + 3
    out = w4.normalize_r6_payloads(ids, tok)
    assert len(out) == len(ids) and out[:start] == ids[:start] and out[-1] == ids[-1]
    assert out[start] == out[start + 1] and not re.search(r"\d", tok.decode(out[start:-1]))
    assert out == w4.normalize_r6_payloads(tok.encode(header + "1244\n", add_special_tokens=False), tok)
    # The same text assembled from separate tokens does not round-trip through BPE.
    digits = [tok.encode(d, add_special_tokens=False)[0] for d in "4412"]
    original = ids[:start] + digits + ids[-1:]
    assert tok.decode(original) == tok.decode(ids)
    assert w4.normalize_r6_payloads(original, tok) == ids[:start] + [out[start]] * 4 + ids[-1:]


_INDICES = [0, 1, 4, 5, 100, 101, 200, 201]


def _layout(write, read, placebo=None, indices=_INDICES):
    return w4.bounded_layout_positions(indices, 202, write_gap_cap=write, read_gap_cap=read,
                                       sink_end=2, tail_start=200, placebo=placebo)


@pytest.mark.parametrize("write,read", [(0, 0), (64, 0), (0, 64), (64, 64), (None, None), (0, None)],
                         ids=["D", "X64", "Y64", "Gsafe", "C", "Y"])
def test_geometry_cells(write, read):
    w, qw, r, qr, meta = _layout(write, read)
    assert (w, qw) == gap_positions(_INDICES, 202, write)
    assert (r, qr) == gap_positions(_INDICES, 202, read)
    assert (meta["total_slack_write"], meta["total_slack_read"]) == (qw - 8, qr - 8)


@pytest.mark.parametrize("placebo,cut", [("all_gap_after_sink", 2), ("all_gap_before_tail", 6)])
@pytest.mark.parametrize("read", [64, 4])
def test_placebos_match_each_actual_span(placebo, cut, read):
    w, qw, r, qr, meta = _layout(64, read, placebo)
    _, ref_w, _, ref_r, _ = _layout(64, read)
    assert (qw, qr) == (ref_w, ref_r)
    assert meta["distinct_from_true_seam"]
    for positions, q, key in ((w, qw, "total_slack_write"), (r, qr, "total_slack_read")):
        slack = q - len(_INDICES)
        assert meta[key] == slack
        assert positions == [i if i < cut else i + slack for i in range(8)]


def test_missing_tail_unchanged_placebo_and_safe_cap():
    w, qw, _, _, meta = _layout(64, 64, "all_gap_before_tail", [0, 1])
    assert (w, qw) == ([0, 1], 66) and not meta["distinct_from_true_seam"]
    # Initial, interior and final gaps all consume the reserved slack.
    assert w4.resolve_gsafe_cap([3, 4, 20], 24, n_online=2, max_pos=14) == 3
    assert w4.resolve_gsafe_cap([0, 1], 2, n_online=1, hard_cap=7) == 7
    with pytest.raises(ValueError):
        w4.resolve_gsafe_cap([0, 1], 2, n_online=2, max_pos=3)


@pytest.mark.parametrize("indices,w,r,p", [
    ([1, 1], 0, 64, None), ([5, 1], 0, 0, None), ([202], 0, 0, None),
    ([1], -1, 0, None), ([1], 0, -1, None), ([1], 64, 64, "bogus"),
    ([1], None, None, "all_gap_after_sink"),
])
def test_layout_rejects_bad_inputs(indices, w, r, p):
    with pytest.raises(ValueError):
        _layout(w, r, p, indices)


def _books(root, families):
    configs = [dict(id=str(i), needle="{CHAR} packed {1}.", character_set=["Ada", "Bo"],
                    questions={"who": "Who packed {1}?"}, tests={"a": {"input_args": ["a hat"]}})
               for i in range(families)]
    (root / "needle_set.json").write_text(json.dumps(configs))
    books = root / "haystack"
    books.mkdir()
    for i in (1, 2):
        (books / f"rand_book_{i}.txt").write_text("OK\n" * 33000)


def _placement(item):
    return item.exp_id, item.question_type, item.test_id, item.book_idx, item.depth


def test_nolima_w3_parity_and_placement_replication(tmp_path):
    _books(tmp_path, families=4)
    tok = TinyTokenizer()
    spec = dict(seq_len=512, n_items=100, seed=1, page_size=16, prompt_mode="chat")
    expected = datasets.load_nolima_items(tmp_path, tok, **spec)
    dev, meta = w4.load_nolima_w4_panel(tmp_path, tok, split="dev_w3", **spec)
    assert meta["split_kind"] == "dev_w3" and len(dev) == len(expected)
    for got, ref in zip(dev, expected):
        assert got.split_kind == "dev_w3"
        assert all(getattr(got, k) == v for k, v in vars(ref).items())
    spec["n_items"] = 8
    fresh, meta = w4.load_nolima_w4_panel(tmp_path, tok, split="fresh_confirm", **spec)
    assert meta["split_kind"] == "placement_replication"
    assert meta["overlapping_exp_ids"] and meta["overlapping_books"] and meta["overlapping_tuples"]
    assert not meta["overlapping_placements"]
    placements = {_placement(x) for x in fresh}
    assert len(placements) == len(fresh) == 8
    assert placements.isdisjoint(map(_placement, expected))
    assert (fresh, meta) == w4.load_nolima_w4_panel(tmp_path, tok, split="fresh_confirm", **spec)
    stress, _ = w4.load_nolima_w4_panel(tmp_path, tok, split="stress_64k", **spec)
    assert len(stress) == 8 and all(len(x.prefix_ids) >= 65536 - 256 for x in stress)


def test_nolima_unseen_families_preferred(tmp_path):
    _books(tmp_path, families=104)
    tok = TinyTokenizer()
    dev = datasets.load_nolima_items(tmp_path, tok, seq_len=512, n_items=100, seed=1)
    fresh, meta = w4.load_nolima_w4_panel(tmp_path, tok, split="fresh_confirm", seq_len=512,
                                        n_items=4, seed=1)
    assert len({x.exp_id for x in fresh}) == 4
    assert {x.exp_id for x in fresh}.isdisjoint(x.exp_id for x in dev)
    assert not meta["overlapping_exp_ids"] and not meta["overlapping_tuples"]


def test_fresh_excludes_archived_and_default_dev_placements(tmp_path):
    _books(tmp_path, families=10)
    path = tmp_path / "needle_set.json"
    configs = json.loads(path.read_text())
    for config in configs:
        config["tests"]["b"] = {"input_args": ["a coat"]}
        config["questions"]["where"] = "Where was {1}?"
    path.write_text(json.dumps(configs))
    tok = TinyTokenizer()
    dev = {_placement(x) for seed in (1, 42)
           for x in datasets.load_nolima_items(tmp_path, tok, 512, seed=seed)}
    fresh, meta = w4.load_nolima_w4_panel(tmp_path, tok, seq_len=512, split="fresh_confirm")
    assert meta["split_kind"] == "placement_replication"
    assert meta["reference_seeds"] == [1, 42]
    assert len(set(map(_placement, fresh))) == len(fresh) == 100
    assert dev.isdisjoint(map(_placement, fresh))
    for item in fresh:
        a, b = item.needle_span
        assert tok.decode(item.prefix_ids[a:b]).strip().startswith(item.gold_answers[0] + " packed ")


def test_ku_policy_cuts_are_blind_to_annotations(tmp_path):
    tok = TinyTokenizer()
    ids = ["3", "1", "4", "2"]
    rows = []
    for i, evidence in enumerate((["1"], ["1", "4"], ["4"], [])):
        rows.append(dict(
            question_type="knowledge-update", question_id=str(i), question_date="2025-01-05",
            question="Which city?", answer=f"answer-{i}", answer_session_ids=["1"] if "1" in evidence else [],
            haystack_session_ids=ids, haystack_dates=[f"2025-01-0{x}" for x in ids],
            haystack_sessions=[[dict(role="user", content=f"City {x}", has_answer=x == "4" and x in evidence)]
                               for x in ids],
        ))
    path = tmp_path / "ku.json"
    path.write_text(json.dumps([{"question_type": "other"}, *rows]))
    sessions = [f"[Session 2025-01-0{x}]\nUser: City {x}\n\n" for x in range(1, 5)]
    history = tok.encode(datasets._HISTORY + "".join(sessions))
    limit = len(tok.encode(datasets._HISTORY + "".join(sessions[:2])))
    for policy, kept, cohorts in (
        ("oldest_first", sessions[:2], ["complete", "partial", "absent", "absent"]),
        ("newest_complete_chronological", sessions[2:], ["absent", "partial", "complete", "absent"]),
        ("full_authorized_history", sessions, ["complete", "complete", "complete", "absent"]),
    ):
        seq_len = limit + 128 if policy == "newest_complete_chronological" else limit
        items = w4.load_ku_w4_items(path, tok, seq_len=seq_len, policy=policy, page_size=8)
        assert [x.evidence_cohort for x in items] == cohorts
        for x in items:
            assert x.policy == policy and x.total_sessions == 4 and x.kept_sessions == len(kept)
            assert x.full_history_tokens == len(history)
            assert x.prefix_ids == tok.encode(datasets._HISTORY + "".join(kept))
            assert x.question_ids == items[0].question_ids
        paired = items[1]
        assert paired.total_evidence_sessions == 2
        assert paired.kept_evidence_sessions == (2 if len(kept) == 4 else 1)
        assert bool(paired.latest_evidence_pages) == (sessions[3] in kept)
        assert bool(paired.earlier_evidence_pages) == (sessions[0] in kept)
    clipped, = w4.load_ku_w4_items(path, tok, seq_len=limit + 2, policy="oldest_first", max_items=1)
    assert clipped.prefix_ids == history[:limit + 2]
    assert w4.load_ku_fixed_pack_items(path, tok, seq_len=1024) == datasets.load_longmemeval_ku_items(
        path, tok, seq_len=1024)


@pytest.mark.parametrize("seq_len,budget", [(16384, 16384), (32768, 32640), (65536, 65536)])
def test_ku_oldest_first_budget(seq_len, budget):
    prefix, _, _ = w4._pack_ku_ids([1], [[2] * seq_len], [0], seq_len, "oldest_first")
    assert len(prefix) == budget


def test_ku_clipped_turns_match_w3_and_newest_skips_oversized_session(tmp_path):
    from hegelkv.v4.w3.runtime import pack_ku_chronological_blind

    tok = TinyTokenizer()
    row = dict(
        question_type="knowledge-update", question_id="q", question_date="2025-01-03",
        question="Where?", answer="Rome", haystack_session_ids=["old", "new"],
        haystack_dates=["2025-01-01", "2025-01-02"], answer_session_ids=[],
        haystack_sessions=[[dict(role="user", content="Hello.")],
                           [dict(role="user", content="Paris.", has_answer=True),
                            dict(role="user", content="Rome. " * 200, has_answer=True)]],
    )
    path = tmp_path / "ku.json"
    path.write_text(json.dumps([row]))
    seq_len = 384
    kwargs = dict(seq_len=seq_len, prompt_mode="chat", page_size=8)
    ref, = pack_ku_chronological_blind([row], tok, seq_len, page_size=8).items
    oldest, = w4.load_ku_w4_items(path, tok, policy="oldest_first", **kwargs)
    assert all(getattr(oldest, k) == v for k, v in vars(ref).items())
    assert oldest.evidence_cohort == "partial" and len(oldest.evidence_spans) == 1
    newest, = w4.load_ku_w4_items(path, tok, policy="newest_complete_chronological", **kwargs)
    assert newest.evidence_cohort == "absent" and newest.kept_sessions == 1
    assert tok.decode(newest.prefix_ids).endswith("User: Hello.\n\n")
    row["answer_session_ids"] = ["missing"]
    path.write_text(json.dumps([row]))
    full, = w4.load_ku_w4_items(path, tok, policy="full_authorized_history", **kwargs)
    assert full.evidence_cohort == "partial"
    assert (full.total_evidence_sessions, full.kept_evidence_sessions) == (2, 1)
