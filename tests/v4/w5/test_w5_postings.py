"""CPU checks for Wave 5 contracts and the sparse retrieval controls."""
from dataclasses import FrozenInstanceError, replace
import heapq
import math
import sys

import pytest

from hegelkv.v4.w4 import contracts as w4
from hegelkv.v4.w4.postings import SparsePostingStore
from hegelkv.v4.w5 import contracts as c
from hegelkv.v4.w5.postings import (
    CorpusPageBM25Store,
    Wave5PostingStore,
    _is_content_term,
    _word_units,
    content_token_weights,
    count_cutoff_ties,
    has_consecutive_phrase,
    pad_eligible_neutral,
)


def test_locked_constants_and_w4_exports():
    assert (c.DEV_SEED, c.CONFIRM_SEED, c.BOOTSTRAP_RESAMPLES) == (601, 611, 10000)
    assert (c.PAGE_SIZE, c.SINK_TOKENS, c.LOCAL_WINDOW) == (64, 64, 512)
    assert c.W5_SUPPORTED_LAYOUTS == ("Gsafe", "D")
    assert c.ABSTENTION_STATUSES == frozenset({
        "ambiguous", "revoked", "missing", "conflicting", "unauthorized", "unlinked",
    })
    for name in (
        "W4ByteAccounting", "W4TimingStats", "W4TraceRecord", "assert_finite_json",
        "assert_paired_geometry_inputs", "file_or_dir_digest", "gpu_identity",
        "normalize_r6_payloads", "paired_route_hash_rope_independent", "prompt_hash",
        "resolve_gsafe_cap", "software_ref", "strip_prompt_wrappers", "survivor_hash",
    ):
        assert getattr(c, name) is getattr(w4, name)


@pytest.mark.parametrize("status", sorted(c.ABSTENTION_STATUSES))
def test_failed_resolution_must_abstain(status):
    decision = c.TypedDispatchDecision("structured_record", status, (), True)
    c.validate_dispatch_decision(decision)
    for bad in (
        replace(decision, selected_pages=(0,), abstained=False),
        replace(decision, selected_pages=(1,)),
        replace(decision, abstained=False),
        replace(decision, fallback_used=True),
    ):
        with pytest.raises(ValueError):
            c.validate_dispatch_decision(bad, allow_redacted_fallback=True)


def test_active_and_redacted_dispatch():
    active = c.TypedDispatchDecision("structured_record", "active", (3,), False)
    c.validate_dispatch_decision(active)
    with pytest.raises(FrozenInstanceError):
        active.status = "missing"
    c.validate_dispatch_decision(replace(active, modality="ordinary_text", selected_pages=(3, 7)))
    for bad in (
        replace(active, selected_pages=()), replace(active, selected_pages=(0, 1)),
        replace(active, abstained=True), replace(active, fallback_used=True),
        replace(active, modality="unknown"), replace(active, status="unknown"),
    ):
        with pytest.raises(ValueError):
            c.validate_dispatch_decision(bad)
    fallback = replace(active, status="fallback_redacted", selected_pages=(),
                       fallback_used=True, fallback_cost_bytes=256)
    with pytest.raises(ValueError):
        c.validate_dispatch_decision(fallback)
    c.validate_dispatch_decision(fallback, allow_redacted_fallback=True)
    for bad in (replace(fallback, fallback_used=False), replace(fallback, fallback_cost_bytes=-1)):
        with pytest.raises(ValueError):
            c.validate_dispatch_decision(bad, allow_redacted_fallback=True)


@pytest.mark.parametrize("key", """
    suite split split_kind gold gold_answers gold_ids gold_page offsets needle_span
    directive_page directive_start directive_end item_index test_id exp_id label
    answer answer_ids stale stale_page gold_position stale_position
""".split())
def test_public_selector_has_no_private_metadata(key):
    with pytest.raises(ValueError):
        c.validate_public_selector_inputs({key: None})
    with pytest.raises(ValueError):
        c.validate_public_selector_inputs({"options": [{"nested": {key: False}}]})


def test_detached_scoring_and_identity():
    record = {"modality": "ordinary_text", "query_ids": [4, 5], "eligible_pages": [2, 4]}
    c.validate_public_selector_inputs(record)
    c.validate_detached_scoring(record)
    for key in ("answer", "gold_answers", "gold_pages", "answer_session_ids", "has_answer",
                "goldPage", "answerIds", "answer.text"):
        with pytest.raises(ValueError):
            c.validate_detached_scoring({"diagnostics": [{key: []}]})
    rows = [{"hash": "h", "seed": 0}, {"hash": "h", "seed": 0}]
    c.validate_group_identity(rows, ["hash", "seed"])
    with pytest.raises(ValueError):
        c.validate_group_identity(rows, ["absent"])
    with pytest.raises(ValueError):
        c.validate_group_identity([*rows, {"hash": "other"}], ["hash"])
    c.validate_archive_version("v1", "v1")
    for expected, actual in (("v1", "v2"), ("", "")):
        with pytest.raises(ValueError):
            c.validate_archive_version(expected, actual)


def test_physical_read_checks_require_complete_page_visibility():
    c.validate_no_duplicate_reads([2, 1])
    c.validate_chronological_reads([1, 3])
    c.validate_eligible_reads([3, 1], [0, 1, 3])
    c.validate_no_hidden_page_access([0, 2], [(0, 17), (17, 64), (128, 192)])
    with pytest.raises(ValueError):
        c.validate_no_duplicate_reads([1, 2, 1])
    with pytest.raises(ValueError):
        c.validate_chronological_reads([1, 0])
    with pytest.raises(ValueError):
        c.validate_eligible_reads([0, 2], [0, 1])
    for spans in ([], [(0, 64), (128, 192)], [(64, 95), (96, 128)], [(65, 128)]):
        with pytest.raises(ValueError):
            c.validate_no_hidden_page_access([1], spans)


def test_bootstrap_is_paired_deterministic_and_item_weighted():
    assert c.paired_bootstrap_ci([0.25] * 3) == {
        "mean": 0.25, "lo": 0.25, "hi": 0.25, "n": 3, "seed": 611, "n_resamples": 10000,
    }
    result = c.paired_bootstrap_ci([-1, 1], n_resamples=500, seed=601)
    assert result == c.paired_bootstrap_ci([-1, 1], n_resamples=500, seed=601)
    assert (result["mean"], result["lo"], result["hi"]) == (0, -1, 1)
    clusters = {"short": [0], "long": [1, 1, 1]}
    # Drawing one of each cluster gives 3/4, with probability 1/2.
    result = c.cluster_bootstrap_ci(clusters, n_resamples=1000, alpha=0.8)
    assert result == c.cluster_bootstrap_ci(dict(reversed(list(clusters.items()))),
                                            n_resamples=1000, alpha=0.8)
    assert result["n"] == 2
    assert result["mean"] == result["lo"] == result["hi"] == 0.75
    c.assert_finite_json(result)


def test_exact_tests_holm_and_wilson():
    assert c.exact_mcnemar_two_sided(0, 0) == c.exact_mcnemar_two_sided(4, 5) == 1.0
    assert c.exact_mcnemar_two_sided(0, 6) == 2 / 64
    assert c.exact_mcnemar_two_sided(9, 1) == c.exact_mcnemar_two_sided(1, 9) == 22 / 1024
    assert c.holm_adjust([0.03, 0.01, 0.025, 0.9]) == pytest.approx([0.075, 0.04, 0.075, 0.9])
    assert c.holm_adjust([0.8, 0.8]) == [1.0, 1.0]
    assert c.holm_adjust([]) == []
    half = 0.5 / math.sqrt(11)
    assert c.wilson_interval(5, 10, z=1) == pytest.approx((0.5 - half, 0.5 + half))
    assert c.wilson_interval(0, 10)[0] == 0
    assert c.wilson_interval(10, 10)[1] == 1


@pytest.mark.parametrize("no_scipy", [False, True])
def test_clopper_pearson_closed_form_and_binomial_tails(monkeypatch, no_scipy):
    if no_scipy:
        monkeypatch.setitem(sys.modules, "scipy.stats", None)
    edge = 0.025 ** 0.1
    assert c.exact_clopper_pearson_interval(0, 10) == pytest.approx((0, 1 - edge))
    assert c.exact_clopper_pearson_interval(10, 10) == pytest.approx((edge, 1))
    lo, hi = c.exact_clopper_pearson_interval(3, 8, alpha=0.1)
    assert sum(math.comb(8, i) * lo**i * (1 - lo)**(8 - i)
               for i in range(3, 9)) == pytest.approx(0.05, abs=1e-12)
    assert sum(math.comb(8, i) * hi**i * (1 - hi)**(8 - i)
               for i in range(4)) == pytest.approx(0.05, abs=1e-12)


@pytest.mark.parametrize("call", [
    lambda: c.paired_bootstrap_ci([]), lambda: c.paired_bootstrap_ci([math.nan]),
    lambda: c.cluster_bootstrap_ci({"empty": []}),
    lambda: c.paired_bootstrap_ci([1], n_resamples=0),
    lambda: c.exact_mcnemar_two_sided(-1, 3), lambda: c.holm_adjust([math.nan]),
    lambda: c.wilson_interval(3, 2), lambda: c.exact_clopper_pearson_interval(0, 0),
])
def test_statistics_reject_invalid_inputs(call):
    with pytest.raises(ValueError):
        call()


class _Tokenizer:
    """Reversible tokens with wrappers, leading spaces and subword fragments."""

    pieces = (
        "You will answer a question based on the following book snippet:\n",
        "the", " Com", "et", " solar", " cloud", " unknown", "Question: ",
        "\nReturn only the final answer.", " the", "ory", "!", " rock", "Com", "unknown",
    )

    def decode(self, ids, **kwargs):
        return "".join(self.pieces[t] for t in ids)

    def encode(self, text, **kwargs):
        ids = []
        while text:
            token = next(i for i, piece in enumerate(self.pieces) if text.startswith(piece))
            ids.append(token)
            text = text[len(self.pieces[token]):]
        return ids


_PREFIX = [0, 1, 2, 3, 4, 5, 1, 1, 5, 5, 2, 4]
_QUERY = [7, 1, 2, 3, 4, 6, 8]


def _build(cls, visible_spans=None):
    # Legacy W4 wrapper configuration is fixed when indexing the archive.
    return cls.build(_PREFIX, page_size=2, visible_spans=visible_spans, tokenizer=_Tokenizer(),
                     strip_wrappers=True, suite="nolima")


@pytest.mark.parametrize("spans", [None, [(0, 4), (6, 12)]])
@pytest.mark.parametrize("eligible", [[5, 3, 2, 0, 1, 1, 4], [True, False, True, True, False, True]])
def test_w4_exact_lexical_parity(spans, eligible):
    old = _build(SparsePostingStore, spans)
    new = _build(Wave5PostingStore, spans)
    assert new.page_lengths == old.page_lengths
    assert new.posting_bytes == old.posting_bytes
    for name, kwargs in (
        ("idf", {}), ("bm25", {}), ("bm25", {"content_only": True, "tokenizer": _Tokenizer()}),
    ):
        args = dict(eligible_pages=eligible, **kwargs)
        for query in (_QUERY, [2, 3, 2, 4], [1], [999] if not kwargs else [6], []):
            assert getattr(new, "score_" + name)(query, **args) == getattr(
                old, "score_" + name)(query, **args)
            for k in (0, 2, 16):
                pages, meta = getattr(new, "route_" + name)(query, top_k=k, **args)
                ref_pages, ref_meta = getattr(old, "route_" + name)(query, top_k=k, **args)
                assert pages == ref_pages
                assert meta["scores"] == ref_meta["scores"]


def test_s1_removes_wrappers_and_stopwords_with_a2_fp32_normalization():
    store = _build(Wave5PostingStore)
    assert store.page_lengths[0] == 1
    args = dict(eligible_pages=range(6), tokenizer=_Tokenizer())
    # Token 6 is absent but must contribute to A2's FP32 denominator.
    pages, meta = store.route_idf([2, 3, 4, 6], eligible_pages=range(6))
    expected = list(zip(pages, meta["scores"]))
    assert store.score_content_idf(_QUERY, positive_only=False, **args) == expected
    positives = [(p, s) for p, s in expected if s > 0]
    assert {p for p, _ in positives} == {1, 2, 5}
    assert max(s for _, s in positives) < 1.0
    assert store.score_content_idf(_QUERY, **args) == positives
    selected, stats = store.route_content_idf(_QUERY, top_k=2, **args)
    assert list(zip(selected, stats["scores"])) == positives[:2]
    assert store.route_content_idf([6], **args)[0] == []
    assert {p for p, _ in store.score_positive_bm25(_QUERY, **args)} == {1, 2, 5}


def test_positive_channels_and_independent_padding():
    store = Wave5PostingStore.build([4, 4, 8, 9, 4, 2, 0, 1], page_size=2)
    args = dict(eligible_pages=[3, 2, 1, 0])
    for positive, raw in ((store.score_positive_idf, store.score_idf),
                          (store.score_positive_bm25, store.score_bm25)):
        assert positive([404], **args) == []
        ranked = positive([4], **args)
        assert ranked == [(p, s) for p, s in raw([4], **args) if s > 0]
        assert [p for p, _ in ranked] == [0, 2]
    params = dict(seed=611, item_key="public-content-hash")
    eligible = list(range(20))
    final, pad = pad_eligible_neutral([2, 2, 99, 0], eligible, 16, **params)
    assert final == [2, 0] + pad
    assert len(set(final)) == 16 and set(final) <= set(eligible)
    assert (final, pad) == pad_eligible_neutral([2, 0], eligible[::-1] + [3], 16, **params)
    assert pad == pad_eligible_neutral([0, 2], eligible, 16, **params)[1]
    permutation, _ = pad_eligible_neutral([], eligible, 20, **params)
    assert pad == [p for p in permutation if p not in (2, 0)][:14]
    assert pad_eligible_neutral([3, 1], [1, 3], 1, **params) == ([3], [])
    assert pad_eligible_neutral([3], [1, 3], 4, **params) == ([3, 1], [1])
    assert pad_eligible_neutral([3], [1, 3], 0, **params) == ([], [])


def test_padding_and_read_audits_honor_boolean_masks():
    params = dict(seed=611, item_key="public-content-hash")
    mask = [False, False, True, False]
    assert pad_eligible_neutral([0, 1], mask, 4, **params) == ([2], [2])
    c.validate_eligible_reads([2], mask)
    with pytest.raises(ValueError):
        c.validate_eligible_reads([0], mask)
    for mixed in ([1, True], [False, 2]):
        with pytest.raises(ValueError):
            pad_eligible_neutral([], mixed, 2, **params)


def test_word_histograms_count_distinct_tokens_and_eligible_pages_once():
    tok = _Tokenizer()
    store = Wave5PostingStore.build([2, 3, 10, 4, 2, 10, 1, 9, 2, 3], page_size=2)
    query = [1, 2, 3, 2, 3, 9, 10, 11, 4]
    assert tok.decode(query) == "the Comet Comet theory! solar"
    args = dict(eligible_pages=[0, 1, 2, 3], tokenizer=tok)
    units, df = store.term_page_contributions(query, **args)
    assert df == {"comet": 2, "theory": 2, "solar": 1}
    assert set(units["comet"]) == {0, 2}
    assert set(units["theory"]) == {1, 2}
    assert all(score > 0 for pages in units.values() for score in pages.values())
    totals = {p: sum(pages.get(p, 0) for pages in units.values()) for p in (0, 1, 2)}
    assert totals == pytest.approx(dict(store.score_positive_bm25(query, **args)))
    assert store.term_page_contributions([1, 9], **args) == ({}, {})
    assert store.term_page_contributions([2, 2, 3], eligible_pages=[0, 2])[1] == {"2": 2, "3": 1}
    # A shared "et" suffix must not produce two votes on a fragment-only page.
    shared = Wave5PostingStore.build([3], page_size=1)
    words, _ = shared.term_page_contributions([2, 3, 12, 3], eligible_pages=[0], tokenizer=tok)
    assert len(words) == 1


def test_angle_bracket_words_keep_all_a3_pieces_but_not_special_ids():
    tok = _Tokenizer()
    tok.pieces = ("compare", " <", "Vec", "tor", ">", " and", "mat", "rix", " operations", " marker")
    tok.all_special_ids = [9]
    ids = tok.encode("compare <Vector> and <matrix> operations marker")
    weights = content_token_weights(ids, tok)
    assert weights == {t: 1.0 for t in set(ids) if t not in tok.all_special_ids
                       and _is_content_term(tok.decode([t]))}
    units = _word_units(ids, tok, True)
    assert units.keys() == weights.keys()
    assert units == {0: "compare", 2: "vector", 3: "vector", 6: "matrix", 7: "matrix", 8: "operations"}


def test_weighted_bm25_is_linear_and_respects_eligibility():
    store = Wave5PostingStore.build([2, 2, 1, 2, 1, 3, 4, 5, 1], page_size=2)
    args = dict(eligible_pages=[0, 2, 3, 4], k1=1.6, b=0.2)
    one = dict(store.score_bm25([1], **args))
    two = dict(store.score_bm25([2], **args))
    ranked = store.score_weighted_terms_bm25({1: 2, 2: 0.5, 3: -1, 4: 0, 99: 1}, **args)
    assert ranked == sorted(ranked, key=lambda pair: (-pair[1], pair[0]))
    assert dict(ranked) == pytest.approx({p: 2 * one[p] + 0.5 * two[p] for p in (0, 2, 4)})
    assert store.score_weighted_terms_bm25({3: 0, 4: -1}, **args) == []
    assert store.score_weighted_terms_bm25({2: 1}, positive_only=False, **args) == list(two.items())
    with pytest.raises(ValueError):
        store.score_weighted_terms_bm25({}, eligible_pages=[1], b=1.1)


def test_cutoff_ties_and_visible_phrase():
    ranking = [(0, 3.0), (1, 2.0), (2, 2.0), (3, 2.0), (4, 1.0)]
    assert [count_cutoff_ties(ranking, k) for k in range(7)] == [0, 0, 2, 1, 0, 0, 0]
    assert count_cutoff_ties([], 1) == 0
    assert has_consecutive_phrase((1, 2), [0, 1, 2])
    assert not has_consecutive_phrase((1, 2), [1, 3, 2])
    assert not has_consecutive_phrase((1, 2), [])


def _brute_bm25(rows, weights, k1, b):
    """Independent full scan for tiny reference collections."""
    n = len(rows)
    avg = sum(map(len, rows)) / n
    scores = {}
    for i, row in enumerate(rows):
        score = 0.0
        for token, weight in weights.items():
            tf = row.count(token)
            if not tf or weight <= 0:
                continue
            df = sum(token in r for r in rows)
            idf = math.log((n + 1) / (df + 0.5))
            score += weight * idf * (k1 + 1) / (1 + k1 * (1 - b + b * len(row) / avg) / tf)
        if score:
            scores[i] = score
    return scores


_DOC_IDS = ("z/8", "10", "2", "no-match", "empty")
_DOCS = [[1, 2, 1, 1, 4], [3, 2], [2, 2, 1, 3], [4], []]
_PAGES = [[1, 2, 1], [1, 4], [3, 2], [2, 2, 1], [3], [4]]


def test_document_windows_and_packed_index_bytes():
    store = CorpusPageBM25Store.from_documents(_DOC_IDS, iter(_DOCS), page_size=3)
    assert store.doc_ids == _DOC_IDS
    assert store.page_to_doc == [0, 0, 1, 2, 2, 3]
    assert list(store.page_lengths) == list(map(len, _PAGES))
    assert list(store.doc_lengths) == list(map(len, _DOCS))
    assert store.avg_page_len == 12 / 6 and store.avg_doc_len == 12 / 5
    assert list(zip(*store.page_postings[1])) == [(0, 2), (1, 1), (3, 1)]
    assert list(zip(*store.doc_postings[1])) == [(0, 3), (2, 1)]
    assert math.isfinite(store.build_ms) and store.build_ms >= 0
    for rows, size in ((_PAGES, store.page_posting_bytes), (_DOCS, store.doc_posting_bytes)):
        assert size == 4 * (len(rows) + 2 * sum(len(set(row)) for row in rows))
    assert store.posting_bytes == store.page_posting_bytes + store.doc_posting_bytes


@pytest.mark.parametrize("overrides", [{}, {"k1": 0.0, "b": 0.0}, {"k1": 1.7, "b": 1.0}])
def test_page_and_doc_bm25_against_brute_force(overrides):
    store = CorpusPageBM25Store.from_documents(_DOC_IDS, _DOCS, page_size=3, k1=0.9, b=0.6)
    weights = {1: 1.0, 2: 0.375, 3: 0.0, 4: -1.0, 999: 20}
    params = {"k1": 0.9, "b": 0.6, **overrides}
    pages = store.score_pages_sparse(weights, **overrides)
    assert pages == pytest.approx(_brute_bm25(_PAGES, weights, **params), abs=1e-12, rel=0)
    assert set(pages) == {0, 1, 2, 3} and min(pages.values()) > 0
    from_pages = store.rank_docs_from_pages(pages)
    assert dict(from_pages) == {"z/8": max(pages[0], pages[1]), "10": pages[2], "2": pages[3]}
    expected = {_DOC_IDS[i]: s for i, s in _brute_bm25(_DOCS, weights, **params).items()}
    docs = store.rank_docs_bm25(weights, **overrides)
    assert dict(docs) == pytest.approx(expected, abs=1e-12, rel=0)
    assert dict(docs) != dict(from_pages)
    for ranking in (docs, from_pages):
        assert ranking == sorted(ranking, key=lambda pair: (-pair[1], pair[0]))
    assert store.rank_docs_bm25(weights, excluded_ids={docs[0][0]}, top_k=1,
                                **overrides) == docs[1:2]
    assert store.score_pages_sparse({404: 1}) == {}
    assert store.rank_docs_bm25({404: 1}) == []


def test_opaque_ties_exclusions_and_bounded_heap(monkeypatch):
    ids = ["2", "10", "01"] + [f"x{i}" for i in range(100)]
    store = CorpusPageBM25Store.from_documents(ids, [[3, 3]] * len(ids), page_size=1)
    page_scores = store.score_pages_sparse({3: 1})
    # The second matching page cannot increase a document's score.
    ranked = store.rank_docs_from_pages(page_scores)
    assert ranked[0][1] == page_scores[0]
    assert [d for d, _ in ranked[:3]] == ["01", "10", "2"]
    original = heapq.nsmallest
    calls = []

    def record_heap(k, iterable, **kwargs):
        calls.append(k)
        return original(k, iterable, **kwargs)

    monkeypatch.setattr(heapq, "nsmallest", record_heap)
    for rank, scores in ((store.rank_docs_from_pages, page_scores), (store.rank_docs_bm25, {3: 1})):
        result = rank(scores, excluded_ids={"01"}, top_k=2)
        assert [d for d, _ in result] == ["10", "2"]
    assert calls == [2, 2]


def test_empty_and_invalid_corpora():
    empty = CorpusPageBM25Store.from_documents([], [])
    assert empty.score_pages_sparse({1: 1}) == {}
    assert empty.rank_docs_bm25({1: 1}) == []
    for ids, docs in ((["a"], []), ([], [[1]]), (["a", "a"], [[], []])):
        with pytest.raises(ValueError):
            CorpusPageBM25Store.from_documents(ids, docs)
    with pytest.raises(ValueError):
        CorpusPageBM25Store.from_documents(["a"], [[1]], page_size=0)
    with pytest.raises(ValueError):
        empty.rank_docs_from_pages({-1: 1})
    with pytest.raises(ValueError):
        empty.rank_docs_bm25({}, k1=-1)
