"""CPU fixtures for the Wave 5 placement, halo, KU and BRIGHT contracts."""
from collections import Counter, defaultdict
from dataclasses import fields
import hashlib
import json
from pathlib import Path
import sys

import pytest

from hegelkv.v4.w4 import contracts as w4
from hegelkv.v4.w5 import panels


class CharTokenizer:
    is_fast = True

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(map(ord, text))

    def decode(self, tokens):
        return "".join(map(chr, tokens))

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping):
        assert return_offsets_mapping
        return {
            "input_ids": self.encode(text, add_special_tokens=add_special_tokens),
            "offset_mapping": [(i, i + 1) for i in range(len(text))],
        }


TOKENIZER = CharTokenizer()


def _nolima(root, variants=3, *, outliers=False):
    data = root / "data"
    books = data / "haystack" / "rand_shuffle"
    books.mkdir(parents=True)
    for i in range(1, 6):
        text = "".join(f"Book {i} line {j:05d} with varied text.\n" for j in range(2100))
        (books / f"rand_book_{i}.txt").write_text(text, encoding="utf-8")
    cases = [
        {
            "id": f"family{i}{inv}",
            "needle": "{CHAR} found the {1} key." if i == 0 else f"Person {i} found the {{1}} key.",
            "character_set": ["Mia", "Liam"],
            "questions": {"direct": "Who found the {1} key?"},
            "tests": {f"T{j}": {"input_args": [str(j)], "gold_answers": [f"Person {i}"]}
                      for j in range(variants)},
        }
        for inv in ("", "Inv") for i in range(5)
    ]
    if outliers:
        for needle in ("X" * 61, "Y"):
            cases.append({"id": f"outlier{len(needle)}", "needle": needle,
                          "questions": {"q": "Which?"}, "tests": {"T": {"gold_answers": ["Z"]}}})
    (data / "needlesets").mkdir()
    (data / "needlesets" / "needle_set.json").write_text(json.dumps(cases), encoding="utf-8")
    return root


def _placement(item):
    return item.exp_id, item.question_type, item.test_id, item.book_idx, item.depth


def _archived(root):
    # Exercise the actual archived loaders. Rendering length does not enter
    # the W4 draws, so the reference prompts can be small.
    result = set()
    for split, seeds in (("dev_w3", (1, 42, 511)), ("fresh_confirm", (42, 511))):
        for seed in seeds:
            items, _ = w4.load_nolima_w4_panel(
                root, TOKENIZER, split=split, seed=seed, n_items=100, seq_len=512,
            )
            result.update(map(_placement, items))
    return result


def test_fresh_placement_panel_and_balanced_crossover(tmp_path):
    root = _nolima(tmp_path)
    prior = _archived(root)
    items, meta = panels.load_nolima_w5_placement_panel(root, TOKENIZER)
    placements = list(map(_placement, items))
    assert len(items) == len(set(placements)) == 200
    assert prior.isdisjoint(placements)
    assert meta["excluded_count"] == len(prior)
    assert meta["overlapping_placements"] == []
    assert meta["seed"] == 611 and meta["exclude_seeds"] == [1, 42, 511]
    assert not meta["used_finer_depth_grid"]
    assert meta["split_kind"] == "placement_replication_w5"
    assert all(isinstance(i, w4.W4NoLiMaItem) and i.split_kind == meta["split_kind"] for i in items)
    assert meta["family_counts"] == {f"family{i}": 40 for i in range(5)}
    assert meta["inversion_counts"] == {"Inv": 100, "non-Inv": 100}
    assert meta["book_counts"] == {i: 40 for i in range(1, 6)}
    assert meta["depth_counts"] == {d: 40 for d in w4._DEPTHS}
    assert TOKENIZER.decode(items[0].prefix_ids).startswith("<|im_start|>system")
    assert panels.select_balanced_crossover_subset(items) == list(range(100))
    for panel in (items, sorted(items, key=lambda item: item.exp_id)):
        indices = panels.select_balanced_crossover_subset(panel)
        assert len(set(indices)) == 100
        counts = Counter(panel[i].exp_id for i in indices)
        assert len(counts) == 10 and set(counts.values()) == {10}
    with pytest.raises(ValueError):
        panels.select_balanced_crossover_subset(items, 201)
    replay, replay_meta = panels.load_nolima_w5_placement_panel(root, TOKENIZER, seq_len=512)
    assert replay_meta == meta and list(map(_placement, replay)) == placements
    assert [i.gold_answers for i in replay] == [i.gold_answers for i in items]


@pytest.mark.parametrize("variants", [1, 2])
def test_finer_grid_only_after_exhaustion(tmp_path, variants):
    root = _nolima(tmp_path, variants)
    prior = _archived(root)
    items, meta = panels.load_nolima_w5_placement_panel(root, TOKENIZER, seq_len=512)
    placements = set(map(_placement, items))
    assert meta["used_finer_depth_grid"] and len(placements) == 200
    assert placements.isdisjoint(prior)
    coarse = {p for p in placements if p[4] in w4._DEPTHS}
    assert len(coarse) == 10 * variants * 5 * 5 - sum(p[4] in w4._DEPTHS for p in prior)
    extra = {p[4] for p in placements - coarse}
    assert extra <= {(i + 0.5) / 20 for i in range(20)}
    assert extra.isdisjoint(p[4] for p in prior)
    assert set(meta["family_counts"].values()) == {40}
    assert set(meta["book_counts"].values()) == {40}
    assert Counter(int(5 * p[4]) for p in placements) == {i: 40 for i in range(5)}
    assert panels.select_balanced_crossover_subset(items) == list(range(100))


def test_remap_uses_half_open_spans_and_preserves_gaps():
    source = [(0, 1), (1, 4), (4, 5), (7, 9), (10, 14)]
    target = [(0, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (9, 13), (13, 14)]
    assert panels.remap_pages_exact_spans(source, target, [1, 1], page_size=2) == [0, 2]
    assert panels.remap_pages_exact_spans(source, target, [2], page_size=2) == [3]
    assert panels.remap_pages_exact_spans([(0, 0)], target, [0]) == []
    assert panels.remap_pages_by_source_span(128, 256, [1, 0, 1]) == [0, 1, 2, 3]
    assert panels.remap_pages_by_source_span(129, 65, [2]) == [1]
    assert panels.remap_pages_by_source_span(100, 100, [1]) == [1]
    with pytest.raises(ValueError):
        panels.remap_pages_exact_spans(source, target, [3], page_size=2)


def test_nested_halo_all_100_cases(tmp_path):
    root = _nolima(tmp_path, outliers=True)
    probes, meta = panels.load_halo_falsifier_panel(root, TOKENIZER)
    assert len(probes) == meta["total_probes"] == 400
    assert len({p.case_id for p in probes}) == 400
    assert meta["n_cases"] == 100 and meta["lengths"] == [16384, 65536]
    assert meta["local_context_match_verified"] is True
    assert meta["skipped_too_long"] == meta["skipped_too_short"] == 1
    groups = defaultdict(dict)
    for probe in probes:
        groups[probe.base_index][probe.alignment, probe.seq_len] = probe
        item = probe.item
        assert len(item.prefix_ids) == probe.seq_len
        start, stop = item.needle_span
        page = start // 64
        if probe.alignment == "centered":
            assert probe.needle_pages == (page,)
            left, right = start - page * 64, (page + 1) * 64 - stop
            assert min(left, right) > 0 and abs(left - right) <= 1
        else:
            assert probe.alignment == "split" and probe.needle_pages == (page, page + 1)
            assert start < (page + 1) * 64 < stop
        assert item.gold_needle_pages == set(probe.needle_pages)
        assert abs(start / probe.seq_len - probe.normalized_depth) < 0.01
        window = item.prefix_ids[start - 96:stop + 96]
        assert len(window) == stop - start + 192
        assert hashlib.sha256(json.dumps(window, separators=(",", ":")).encode()).hexdigest() == (
            probe.local_context_hash
        )
    assert len(groups) == 100
    base = [group["centered", 16384].item for group in groups.values()]
    assert len(set(map(_placement, base))) == 100
    assert len(Counter(i.exp_id for i in base)) == 10
    assert set(Counter(i.exp_id for i in base).values()) == {10}
    assert set(Counter(i.depth for i in base).values()) == {20}
    assert set(Counter(i.book_idx for i in base).values()) == {20}
    for group in groups.values():
        assert len(group) == 4 and len({_placement(p.item) for p in group.values()}) == 1
        assert len({tuple(p.item.question_ids) for p in group.values()}) == 1
        assert len({tuple(p.item.gold_answers) for p in group.values()}) == 1
        assert len({p.local_context_hash for p in group.values()}) == 1
        for alignment in ("centered", "split"):
            small = group[alignment, 16384].item
            large = group[alignment, 65536].item
            a, b = small.needle_span
            c, d = large.needle_span
            assert a % 64 == c % 64 and b - a == d - c
            assert abs(a / 16384 - c / 65536) < 0.01
            assert small.prefix_ids[a-96:b+96] == large.prefix_ids[c-96:d+96]
            before = c - a
            after = (65536 - d) - (16384 - b)
            assert min(before, after) > 0 and before % 64 == after % 64 == 0
            marker = "snippet:\n\n"
            header = TOKENIZER.decode(small.prefix_ids[:256]).index(marker) + len(marker)
            assert small.prefix_ids[:header] == large.prefix_ids[:header]
            assert small.prefix_ids[header:] == large.prefix_ids[header + before:16384 + before]


def test_halo_small_inventory_prefers_margin_and_keeps_local_window(tmp_path):
    (tmp_path / "haystack").mkdir()
    (tmp_path / "haystack/rand_book_1.txt").write_text("1234567\n" * 8192, encoding="utf-8")
    config = {
        "id": "one", "needle": "{1}", "questions": {"direct": "Which?"},
        "tests": {key: {"input_args": [text], "gold_answers": ["a"]}
                  for key, text in (("short", "short"), ("wide", "W" * 60))},
    }
    path = tmp_path / "needle_set.json"
    path.write_text(json.dumps([config]), encoding="utf-8")
    probes, _ = panels.load_halo_falsifier_panel(tmp_path, TOKENIZER, n_cases=5)
    assert {p.test_id for p in probes} == {"short"}
    del config["tests"]["short"]
    path.write_text(json.dumps([config]), encoding="utf-8")
    probes, meta = panels.load_halo_falsifier_panel(tmp_path, TOKENIZER, n_cases=20)
    assert len(probes) == 80 and meta["skipped_too_long"] == 0
    assert len({p.normalized_depth for p in probes}) == 20
    for probe in probes:
        start, stop = probe.item.needle_span
        assert stop - start == 60
        assert start % 64 == (2 if probe.alignment == "centered" else 34)
        assert start > 96 and stop + 96 < probe.seq_len


def _ku_data(tmp_path):
    rows = []
    for i, evidence in enumerate((["old"], ["new", "missing"], [], ["old", "new"])):
        rows.append({
            "question_type": "knowledge-update", "question_id": str(i),
            "question_date": "2021", "question": "Which key?", "answer": "red",
            "haystack_dates": ["2020", "2018", "2019"],
            "haystack_session_ids": ["new", "old", "noise"],
            "answer_session_ids": evidence,
            "haystack_sessions": [
                [{"role": "user", "content": text}]
                for text in ("red" * (i + 1), "blue", "a" * (50 + 100 * i))
            ],
        })
    path = tmp_path / "ku.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    return path


@pytest.mark.parametrize(("policy", "cap"), [
    ("fixed_pack", 512), ("oldest_first", 512),
    ("newest_complete_chronological", 384), ("full_authorized_history", None),
])
def test_ku_matches_frozen_cut_and_reports_actual_lengths(tmp_path, policy, cap):
    path = _ku_data(tmp_path)
    items, meta = panels.load_ku_w5_panel(path, TOKENIZER, seq_len=512, policy=policy)
    if policy == "fixed_pack":
        reference = w4.load_ku_fixed_pack_items(path, TOKENIZER, seq_len=512, prompt_mode="chat")
    else:
        reference = w4.load_ku_w4_items(
            path, TOKENIZER, seq_len=512, policy=policy, prompt_mode="chat",
        )
    assert items == reference
    assert meta["n_items"] == len(items) == 4 and meta["hard_cap"] == cap
    assert sum(meta["cohort_counts"].values()) == 4
    if policy != "oldest_first":
        assert meta["cohort_counts"] == {"complete": 2, "partial": 1, "absent": 1}
    else:
        assert meta["cohort_counts"] == {"complete": 1, "partial": 2, "absent": 1}
    a, b, c, d = sorted(len(item.prefix_ids) for item in items)
    assert meta["length_quantiles"] == {
        "min": a, "p50": (b + c) / 2, "p90": (3 * c + 7 * d) / 10, "max": d,
    }
    if cap is None:
        assert d > 512
        assert all(len(item.prefix_ids) == item.full_history_tokens for item in items)
    else:
        assert d <= cap


def test_ku_limits_and_fixed_pack_skips(tmp_path):
    path = _ku_data(tmp_path)
    items, meta = panels.load_ku_w5_panel(
        path, TOKENIZER, seq_len=32768, policy="oldest_first", max_items=1,
    )
    assert meta["hard_cap"] == 32640 and len(items) == 1
    items, meta = panels.load_ku_w5_panel(
        path, TOKENIZER, seq_len=512, policy="fixed_pack", max_items=0,
    )
    assert not items and meta["n_items"] == 0
    assert set(meta["length_quantiles"].values()) == {None}
    with pytest.warns(UserWarning, match="Skipping"):
        items, meta = panels.load_ku_w5_panel(path, TOKENIZER, seq_len=64, policy="fixed_pack")
    assert not items and meta["skipped_ids"] == ["0", "1", "2", "3"]
    with pytest.raises(ValueError, match="Unknown KU"):
        panels.load_ku_w5_panel(path, TOKENIZER, seq_len=512, policy="unknown")


def _assert_public_schema():
    assert [f.name for f in fields(panels.BrightDocument)] == ["doc_id", "content"]
    assert [f.name for f in fields(panels.BrightQuery)] == ["query_id", "query", "excluded_ids"]


def test_bright_parquet_projection_and_detached_labels(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    name = "robotics-00000-of-00001.parquet"
    (tmp_path / "documents").mkdir()
    (tmp_path / "examples").mkdir()
    doc_path, example_path = tmp_path / "documents" / name, tmp_path / "examples" / name
    pq.write_table(pa.table({
        "id": ["003", "3", "doc:1"], "content": ["a", "ab", "xyz"],
        "gold_content": ["secret"] * 3,
    }), doc_path)
    examples = {
        "id": ["q01", "q02"], "query": ["  A query?\n", "Original."],
        "excluded_ids": [["doc:1"], []], "gold_ids": [["003", "3"], ["doc:1"]],
        "gold_ids_long": [["long-id"], ["long-id-2"]], "reasoning": ["secret"] * 2,
        "gold_answer": ["private"] * 2, "gold_content": ["private"] * 2,
    }
    pq.write_table(pa.table(examples), example_path)
    docs, queries, labels, meta = panels.load_bright_domain(tmp_path, "robotics")
    _assert_public_schema()
    assert docs == [panels.BrightDocument("003", "a"), panels.BrightDocument("3", "ab"),
                    panels.BrightDocument("doc:1", "xyz")]
    assert queries == [panels.BrightQuery("q01", "  A query?\n", ("doc:1",)),
                       panels.BrightQuery("q02", "Original.", ())]
    for q in queries:
        for key in ("gold_ids", "gold_ids_long", "reasoning", "gold_answer", "gold_content"):
            assert not hasattr(q, key)
    assert labels.gold_ids == {"q01": frozenset({"003", "3"}), "q02": frozenset({"doc:1"})}
    assert meta["revision"] == "8c3fa985016abc6b0e914d82dd01950e0669c0b7"
    assert meta["domain"] == "robotics" and meta["n_documents"] == 3 and meta["n_queries"] == 2
    assert meta["n_excluded_total"] == 1 and meta["n_gold_total"] == 3
    assert meta["examples_bytes"] == example_path.stat().st_size
    assert meta["documents_bytes"] == doc_path.stat().st_size

    examples.update(gold_ids=[["3"], ["003"]], reasoning=["different"] * 2)
    pq.write_table(pa.table(examples), example_path)
    new_docs, new_queries, new_labels, _ = panels.load_bright_domain(tmp_path, "robotics")
    assert (new_docs, new_queries) == (docs, queries)
    assert new_labels != labels
    with pytest.raises(ValueError, match="Unknown BRIGHT"):
        panels.load_bright_domain(tmp_path, "../robotics")


_BRIGHT_ROOT = Path("/home/erzhu419/datasets/bright_se")


def test_pandas_fallback_projects_only_requested_columns(tmp_path, monkeypatch):
    pd = pytest.importorskip("pandas")
    path = tmp_path / "examples.parquet"
    frame = pd.DataFrame({"id": ["007"], "query": ["text"], "reasoning": ["secret"]})

    def read_parquet(source, *, columns):
        assert source == path and columns == ["id", "query"]
        return frame[columns]

    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)
    monkeypatch.setattr(pd, "read_parquet", read_parquet)
    assert list(panels._parquet_rows(path, ["id", "query"])) == [{"id": "007", "query": "text"}]


@pytest.mark.skipif(not (_BRIGHT_ROOT / "examples/biology-00000-of-00001.parquet").is_file(),
                    reason="Local BRIGHT biology shard unavailable")
def test_real_biology_schema_and_counts():
    docs, queries, labels, meta = panels.load_bright_domain(_BRIGHT_ROOT, "biology")
    _assert_public_schema()
    assert len(docs) == meta["n_documents"] == 57359
    assert len(queries) == meta["n_queries"] == 103
    assert meta["n_excluded_total"] == 103 and meta["n_gold_total"] == 391
    assert {q.query_id for q in queries} == labels.gold_ids.keys()
    assert all(isinstance(q.query, str) and isinstance(q.excluded_ids, tuple) for q in queries)
    assert all(isinstance(ids, frozenset) for ids in labels.gold_ids.values())


def test_document_pages_and_tokenization_are_independent():
    assert panels.chunk_document_pages([]) == []
    assert panels.chunk_document_pages(range(128)) == [list(range(64)), list(range(64, 128))]
    assert panels.chunk_document_pages((1, 2, 3, 4, 5), page_size=2) == [[1, 2], [3, 4], [5]]
    with pytest.raises(ValueError):
        panels.chunk_document_pages([1], page_size=0)
    docs = [panels.BrightDocument("01", "aaa"), panels.BrightDocument("02", "b"),
            panels.BrightDocument("03", "")]
    ids, tokens, stats = panels.tokenize_bright_corpus(docs, TOKENIZER, page_size=2)
    assert ids == ["01", "02", "03"] and tokens == [[97, 97, 97], [98], []]
    pages = [page for row in tokens for page in panels.chunk_document_pages(row, page_size=2)]
    assert pages == [[97, 97], [97], [98]]
    assert stats == {"n_documents": 3, "n_tokens": 4, "n_pages": 3, "page_size": 2}
