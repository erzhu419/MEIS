"""Offline CPU checks for the Wave 4 sparse and query-only retrieval arms."""
from array import array
from collections import Counter
from dataclasses import replace
import math
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

# Support the pytest console script in an uninstalled worktree.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from hegelkv.v4.w3.scout import SemanticPageScout, route_idf_lexical
from hegelkv.v4.w4.expansion import (
    ASSOC_PROMPTS, NULL_PROMPTS, QueryAssociativeExpander, build_shuffled_expansions,
    derangement_indices, is_informative_content_term, select_expanded_terms,
)
from hegelkv.v4.w4.postings import SparsePostingStore, rank_rrf, zero_safe_bm25_rrf


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def scout():
    with torch.random.fork_rng(devices=[]):
        return SemanticPageScout(torch.ones(128, 8))


@pytest.mark.parametrize("page_size,vocab", [(4, 7), (12, 31), (64, 113)])
def test_w3_exact_routes_and_scores(scout, page_size, vocab):
    rng = random.Random(103 + page_size)
    for n in (1, 5, 21, 70, 113):
        ids = rng.choices(range(vocab), k=n * page_size - rng.randrange(page_size))
        index = scout.build_index(ids, page_size=page_size)
        store = SparsePostingStore.build(ids, page_size=page_size)
        for _ in range(10):
            query = rng.choices(range(vocab + 5), k=rng.randrange(1, 56))
            eligible = rng.sample(range(n), rng.randint(0, n))
            for q, pages, k in (
                (query, eligible, 16), (query + query, list(reversed(eligible)), 3),
                ([127], eligible, 8), ([], range(n), 16),
                (query, [p in eligible for p in range(n)], 1),
                (query, [-1, n, 0, 0, *eligible], 0),
            ):
                expected = route_idf_lexical(q, index, pages, top_k=k)
                ranked, diag = store.route_idf(q, eligible_pages=pages, top_k=k)
                assert ranked == [p for p in expected.ranked_page_ids if p >= 0]
                assert diag["scores"] == list(expected.scores[:len(ranked)])
                assert diag["route_ms"] >= 0 and diag["posting_bytes"] == store.posting_bytes
                assert diag["dense_index_bytes"] == 0
            lexical = store.score_lexical(query, eligible_pages=eligible)
            overlap = index.lexical_scores(query).tolist()
            assert lexical == sorted(((p, overlap[p]) for p in eligible), key=lambda x: (-x[1], x[0]))


@pytest.mark.parametrize("x,order", [(2, [1, 0]), (3, [0, 1])])
def test_w3_fp32_accumulation_and_normalization_ties(scout, x, order):
    # The first two pages have equal real IDF. FP32 order and division both matter.
    ids = [1, 2, 3, 3, 2, 3, 4, 4, 1, 2, 3, 4, 1, 2, 4, x,
           1, 2, 4, 2, 1, 2, 4, 2, 1, 4, 4, 4]
    index = scout.build_index(ids, page_size=4)
    store = SparsePostingStore.build(ids, page_size=4)
    q = [4, 3, 2, 1, 3]
    expected = route_idf_lexical(q, index, [1, 0])
    ranked, diag = store.route_idf(q, eligible_pages=[1, 0])
    assert ranked == list(expected.ranked_page_ids[:2]) == order
    assert diag["scores"] == list(expected.scores[:2])


def test_ingest_sparse_payload_and_real_idf():
    class QueryOnly(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if isinstance(result, torch.Tensor):
                assert result.ndim <= 1 and result.numel() <= 3
            return result

    large_id = 1_000_000_007
    ids = [large_id, 0, 0, 1, 0, 2, 0, 0, 0, 2, 1, 1, 1, 0, 0, 0, 2, 2]
    with QueryOnly():
        store = SparsePostingStore.build(ids, page_size=4)
        ranked, _ = store.route_idf([0, 2, 0, 2, large_id], eligible_pages=range(5))
        assert ranked == [0, 1, 2, 4, 3]
        store.route_bm25([1], eligible_pages=range(5))
    counts = [Counter(ids[i:i+4]) for i in range(0, len(ids), 4)]
    assert store.num_pages == 5 and store.page_lengths == [4, 4, 4, 4, 2]
    assert store.avg_page_len == 18 / 5 and store.ingest_ms >= 0
    assert store.df == {t: sum(t in page for page in counts) for t in set(ids)}
    assert set(store.offsets) == set(ids)
    for t in set(ids):
        lo, hi = store.offsets[t]
        assert hi - lo == store.df[t]
        assert list(zip(store.posting_pages[lo:hi], store.posting_tfs[lo:hi])) == [
            (p, page[t]) for p, page in enumerate(counts) if t in page
        ]
    pairs = sum(map(len, counts))
    assert len(store.posting_pages) == len(store.posting_tfs) == pairs
    # Directory (token, start, df), packed (page, tf) and one length per page.
    assert store.posting_bytes == 4 * (3 * len(set(ids)) + 2 * pairs + store.num_pages)
    assert not any(isinstance(x, torch.Tensor) for x in vars(store).values())
    scores = store.score_idf([0, 0, 2, 7], eligible_pages=[1, 3, 2, 4])
    w0, w2 = 1 + math.log(6 / 5), 1 + math.log(6 / 4)
    assert scores == [(1, w0 + w2), (2, w0 + w2), (4, w2), (3, w0)]


def test_query_never_scans_other_postings():
    store = SparsePostingStore.build([1, 2, 1, 3, 2, 2, 3, 1], page_size=2)
    lo, hi = store.offsets[2]

    class Guard(array):
        def __iter__(self):
            raise AssertionError("Full posting scan")

        def __getitem__(self, i):
            assert lo <= i < hi
            return super().__getitem__(i)

    guarded = replace(store, posting_pages=Guard("I", store.posting_pages),
                      posting_tfs=Guard("I", store.posting_tfs))
    for method in ("score_idf", "route_idf", "score_lexical", "score_bm25"):
        getattr(guarded, method)([2, 2, 99], eligible_pages=range(4))


class Characters:
    def encode(self, text, add_special_tokens=False):
        return list(map(ord, text))

    def decode(self, ids):
        assert 9999 not in ids, "Decoded hidden input"
        return "".join(map(chr, ids))


def test_public_spans_keep_physical_pages_and_real_zero_tokens():
    ids = [0, 1, 9999, 1, 9999, 9999, 9999, 9999, 1, 2, 2, 9999]
    store = SparsePostingStore.build(ids, page_size=4, visible_spans=[(0, 2), (3, 4), (8, 11)])
    assert store.df == {0: 1, 1: 2, 2: 1}
    assert store.page_lengths == [3, 0, 3] and store.avg_page_len == 2
    assert 9999 not in store.offsets and 1 not in store.posting_pages
    assert store.route_idf([2], eligible_pages=[0, 1, 2])[0] == [2, 0]
    assert store.score_bm25([9999], eligible_pages=range(3)) == [(0, 0.0), (2, 0.0)]
    for empty in (SparsePostingStore.build([]), SparsePostingStore.build(ids, visible_spans=[])):
        assert not empty.df and not empty.offsets and not empty.posting_pages
        assert empty.avg_page_len == 0 and empty.posting_bytes == 4 * empty.num_pages
        assert empty.route_idf([0], eligible_pages=[0])[0] == []
        assert empty.score_bm25([0], eligible_pages=[0]) == []
    for spans in ([(-1, 3)], [(4, 20)], [(0, 2), (1, 3)]):
        with pytest.raises(ValueError):
            SparsePostingStore.build(ids, visible_spans=spans)


def test_public_mask_crosses_page_but_never_reads_hidden_tokens():
    tokenizer = Characters()
    stores = []
    for digits in ("1234", "5627"):
        ids = [9999] + tokenizer.encode("A -> " + digits) + [9999]
        original = ids.copy()
        store = SparsePostingStore.build(ids, page_size=4, visible_spans=[(1, 8), (8, 10)],
                                         tokenizer=tokenizer, mask_r6_payloads=True)
        assert ids == original and store.page_lengths == [3, 4, 2]
        assert set(store.df).isdisjoint(tokenizer.encode(digits) + [9999])
        stores.append(store)
    assert stores[0].df == stores[1].df
    assert stores[0].posting_pages == stores[1].posting_pages
    assert stores[0].posting_tfs == stores[1].posting_tfs
    with pytest.raises(ValueError, match="tokenizer"):
        SparsePostingStore.build(ids, mask_r6_payloads=True)


def test_strip_retrieval_wrappers_without_repacking_archive():
    tokenizer = Characters()
    header = "You will answer a question based on the following book snippet:\n\n"
    ids = tokenizer.encode(header + "ZX")
    store = SparsePostingStore.build(ids, page_size=8, tokenizer=tokenizer, strip_wrappers=True,
                                     suite="nolima")
    assert tokenizer.decode(ids) == header + "ZX"
    assert store.df == {ord("Z"): 1, ord("X"): 1}
    assert store.posting_pages.tolist() == [(len(header) + 1) // 8, len(header) // 8]
    with pytest.raises(ValueError, match="suite"):
        SparsePostingStore.build(ids, tokenizer=tokenizer, strip_wrappers=True)


def test_multi_turn_wrappers_and_empty_content_fallback():
    tok = Characters()
    text = "<|im_start|>user\nZw<|im_end|>\n<|im_start|>assistant\nYZ<|im_end|>"
    store = SparsePostingStore.build(tok.encode(text), page_size=8, tokenizer=tok,
                                     suite="nolima", strip_wrappers=True)
    assert set(store.df) == set(tok.encode("Zw\nYZ"))
    assert store.df[ord("Z")] == 2
    pages = range(store.num_pages)
    assert store.route_bm25(tok.encode("Question: YZ\nAnswer:"), eligible_pages=pages,
                            content_only=True, tokenizer=tok)[0][0] == text.index("YZ") // 8
    query = tok.encode("Answer:")
    raw = store.score_bm25(query, eligible_pages=pages)
    assert raw[0][1] > 0
    assert store.score_bm25(query, eligible_pages=pages, content_only=True, tokenizer=tok) == raw


class Words:
    pieces = ["", " the", "?!", "<|im_start|>", " boat", " wind", "9", " river",
              " when", " -3.14", " ", "Question:", "Answer:"]

    def decode(self, ids):
        return "".join(self.pieces[t] if t < len(self.pieces) else f" tree{t}" for t in ids)


def test_bm25_formula_content_filter_and_fallback():
    store = SparsePostingStore.build([4, 4, 1, 1, 1, 1, 1, 3, 4, 1], page_size=4)
    pages = [1, 2, 0]
    scores = store.score_bm25([4, 4], eligible_pages=pages)
    idf = math.log(1 + 1.5 / 2.5)

    def expected(tf, dl):
        return idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * dl / (10 / 3)))

    assert dict(scores) == pytest.approx({0: expected(2, 4), 1: 0, 2: expected(1, 2)})
    assert store.score_bm25([4], eligible_pages=[2]) == [scores[1]]
    assert store.score_bm25([1], eligible_pages=[1], k1=0)[0][1] == pytest.approx(math.log1p(0.5 / 3.5))
    assert store.route_bm25([4], eligible_pages=pages, k1=0, b=0, top_k=2)[0] == [0, 2]
    options = dict(eligible_pages=pages, content_only=True, tokenizer=Words())
    assert store.score_bm25([1, 2, 3, 4, 11, 12], **options) == scores
    assert store.score_bm25([1, 2, 3], **options) == store.score_bm25([1, 2, 3], eligible_pages=pages)
    assert store.score_bm25([], **options) == [(0, 0), (1, 0), (2, 0)]
    assert store.route_bm25([1, 4], **options)[1]["scores"] == [s for _, s in scores]


def test_rrf_weighting_eligibility_and_zero_scores():
    rankings = [[9, 1], [1, 9]]
    assert rank_rrf(rankings) == [1, 9]
    assert SparsePostingStore.rank_rrf(rankings, weights=[2, 1], top_k=1) == [9]
    assert rank_rrf(rankings, eligible_pages=[9]) == [9]
    assert rank_rrf([[7, 3, 8], [2, 3]], rrf_k=0) == [2, 3, 7, 8]
    scored = [[(9, 1), (1, 0), (3, 0)], [(1, 0), (3, 0), (9, 0)]]
    assert rank_rrf([[9, 1, 3], [1, 3, 9]])[0] == 1
    assert zero_safe_bm25_rrf(scored) == [9, 1, 3]
    assert zero_safe_bm25_rrf(scored, eligible_pages=[3, 1]) == [1, 3]
    with pytest.raises(ValueError):
        rank_rrf(rankings, weights=[1])


@pytest.mark.parametrize("text", [
    "", "  \n", "!", " __ ", "...", "≥", " 04", "1,024", " -3.14", "5e-2", "２７",
    " an", "THE", "Which?", " IS", "with", "<|im_end|>",
])
def test_noncontent_terms(text):
    assert not is_informative_content_term(text)
    assert is_informative_content_term(" lighthouse")
    assert is_informative_content_term("B2B")


def test_expansion_selection_filters_by_log_lift_and_max_over_prompts():
    actual = torch.zeros(2, 16)
    actual[0, [1, 2, 3, 4, 6, 7, 9, 10, 11]] = 4
    actual[1, [4, 13, 14]] = 5
    null = torch.zeros_like(actual)
    null[1, 14] = 6
    # Token 5 has a positive raw logit difference but a negative log-lift.
    actual[0, 5] = 0.1
    archive = set(range(16)) - {7}
    selected = select_expanded_terms(actual, null, tokenizer=Words(), archive_token_ids=archive)
    lifts = actual.log_softmax(-1) - null.log_softmax(-1)
    assert lifts[0, 5] < 0 and lifts[1, 14] < 0
    assert [t for t, _ in selected] == [4, 13]
    for token, score in selected:
        assert score > 0 and score == lifts[:, token].max().item()
    assert select_expanded_terms(actual, actual, tokenizer=Words(), archive_token_ids=archive) == []
    assert select_expanded_terms(actual, null, tokenizer=Words(), archive_token_ids=set()) == []


def test_expansion_candidates_cutoff_cap_and_deterministic_ties():
    actual = torch.zeros(2, 300)
    null = torch.zeros_like(actual)
    null[:, 20:40] = -2
    null[:, 255:257] = -5
    options = dict(tokenizer=Words(), archive_token_ids=set(range(300)))
    # All actual logits tie, so 255 is in the top 256 and 256 is out.
    selected = select_expanded_terms(actual, null, **options)
    assert [t for t, _ in selected] == [255, *range(20, 31)]
    assert select_expanded_terms(actual, null, top_candidates=20, **options) == []
    assert select_expanded_terms(actual, null, max_terms=0, **options) == []
    actual[1, 256] = 4
    assert [t for t, _ in select_expanded_terms(actual, null, top_candidates=1, **options)] == [256]
    with pytest.raises(ValueError):
        select_expanded_terms(actual, null[:1], **options)


def test_derangement_is_fixed_and_swaps_whole_expansions():
    state = random.getstate()
    for n in (0, 2, 3, 7, 100):
        order = derangement_indices(n)
        assert sorted(order) == list(range(n)) and order == derangement_indices(n, 42)
        assert all(i != j for i, j in enumerate(order))
        expansions = [[(i, i + 0.1)] for i in range(n)]
        shuffled = build_shuffled_expansions(expansions)
        assert all(shuffled[i] is expansions[j] for i, j in enumerate(order))
        assert shuffled == QueryAssociativeExpander.build_shuffled_expansions(expansions)
    assert random.getstate() == state
    assert derangement_indices(20, 7) != derangement_indices(20, 9)
    with pytest.raises(ValueError):
        derangement_indices(1)


class ProbeTokenizer(Words):
    def __init__(self, left_pad):
        self.left_pad = left_pad
        self.calls = []

    def __call__(self, prompts, *, padding, return_tensors):
        assert padding and return_tensors == "pt"
        self.calls.append(prompts)
        rows = []
        for text in prompts:
            # Distinct last real tokens let the model detect both padding errors
            # and incorrect associations between prompts and archive filters.
            token = 4 if "waves" in text else 5 if "gust" in text else 0
            if token and "location" in text:
                token = 7
            sequence = [2] * (len(text) % 5 + 1) + [token]
            pad = [-1] * (7 - len(sequence))
            rows.append(pad + sequence if self.left_pad else sequence + pad)
        batch = torch.tensor(rows)
        return {"input_ids": batch, "attention_mask": batch.ne(-1).long()}


class ProbeLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(4.0))
        self.calls = 0

    def forward(self, input_ids, attention_mask, use_cache=True, logits_to_keep=0, position_ids=None):
        assert not self.training and not self.scale.requires_grad and torch.is_inference_mode_enabled()
        assert not use_cache and logits_to_keep == 1
        self.calls += 1
        assert input_ids.shape == (8, 7) and attention_mask[:, -1].all()
        assert torch.equal(position_ids, (attention_mask.cumsum(-1) - 1).clamp_min(0))
        logits = torch.zeros(len(input_ids), 1, 16)
        logits.scatter_(-1, input_ids[:, -1, None, None], self.scale.item())
        return SimpleNamespace(logits=logits)


@pytest.mark.parametrize("left_pad", [False, True])
def test_single_frozen_probe_batch_paired_nulls_and_per_item_archives(left_pad):
    assert len(ASSOC_PROMPTS) == len(NULL_PROMPTS) == 2
    assert NULL_PROMPTS == tuple(p.replace("{question}", "") for p in ASSOC_PROMPTS)
    tokenizer, model = ProbeTokenizer(left_pad), ProbeLM()
    probe = QueryAssociativeExpander(model, tokenizer)
    questions = ["Are there waves?", "Was that a gust of wind?"]
    result = probe.expand_batch(questions, [{4, 5, 7}, {4, 5}])
    expected_prompts = []
    for q in questions:
        expected_prompts.extend(p.format(question=q) for p in ASSOC_PROMPTS)
        expected_prompts.extend(NULL_PROMPTS)
    assert tokenizer.calls == [expected_prompts] and model.calls == 1
    assert [[t for t, _ in r.expanded_terms] for r in result] == [[4, 7], [5]]
    assert [s for r in result for _, s in r.terms] == pytest.approx([4.0] * 3)
    assert result[0].terms == result[0].expanded_terms
    assert sum(r.expand_ms for r in result) == result[0].batch_ms == result[1].batch_ms > 0
    assert probe.expand_batch([], []) == []
    with pytest.raises(ValueError, match="archive"):
        probe.expand_batch(questions, [{4}])
    with pytest.raises(ValueError, match="model"):
        QueryAssociativeExpander().expand_batch(questions, [{4}, {5}])


def test_expansion_modes_full_rank_fusion_and_zero_safe_fallback():
    store = SparsePostingStore.build([1, 1, 4, 4, 5, 5, 4, 5], page_size=2)
    probe = QueryAssociativeExpander(tokenizer=Words())
    query, terms = [1, 4], [(5, 0.01)]
    options = dict(eligible_pages=[3, 2, 1, 0])
    orig, orig_diag = probe.route_with_expansion(store, query, terms, mode="orig_only", **options)
    extra, extra_diag = probe.route_with_expansion(store, query, terms, mode="expansion_only", **options)
    assert orig == [1, 3, 0, 2] and extra == [2, 3, 0, 1]
    assert orig_diag["scores"][-2:] == extra_diag["scores"][-2:] == [0.0, 0.0]
    fused, diag = probe.route_with_expansion(store, query, terms, **options)
    assert fused == [3, 1, 2, 0]
    assert diag["scores"] == [2 / 62, 1 / 61, 1 / 61, 0]
    assert diag["mode"] == "rrf" and diag["route_ms"] >= 0
    assert probe.route_with_expansion(store, query, terms, top_k=1, **options)[0] == [3]
    assert probe.route_with_expansion(store, query, [], **options)[0] == orig
    assert probe.route_with_expansion(store, query, [(5, 0), (55, 10)], **options)[0] == orig
    assert probe.route_with_expansion(store, query, terms, eligible_pages=[1, 2])[0] == [1, 2]
    assert query == [1, 4] and terms == [(5, 0.01)]
    with pytest.raises(ValueError, match="mode"):
        probe.route_with_expansion(store, query, terms, mode="unknown", **options)
