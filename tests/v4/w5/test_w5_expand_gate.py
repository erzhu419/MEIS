"""Offline Wave 5 gate, association and sparse control checks."""
from __future__ import annotations

import hashlib
import math
from types import SimpleNamespace

import pytest
import torch

from hegelkv.v4.w4.expansion import ASSOC_PROMPTS, NULL_PROMPTS
from hegelkv.v4.w4.postings import SparsePostingStore, _is_content_term
from hegelkv.v4.w5.expand import (
    NullLogitCache,
    Wave5AssociativeExpander,
    build_pre_filter_derangement,
    compute_full_vocab_lift,
    filter_visible_phrases,
    sample_df_matched_random_cues,
    score_combined_sparse,
    select_e1_terms,
    select_mediator_first_tokens,
)
from hegelkv.v4.w5.gate import (
    colocation_gate,
    extract_word_page_contributions,
    max_idf_gate,
)


class Pieces:
    def __init__(self, texts):
        self.texts = texts

    def decode(self, ids):
        return "".join(self.texts[i] for i in ids)


def test_colocation_exact_sha256_shifts_and_threshold():
    eligible = [8 * i + 3 for i in range(60)]
    hits = {"red": {3: 2.0}, "fox": {3: 3.0, 4: 999}, "zero": {3: 0.0}}
    result = colocation_gate(hits, eligible[::-1] + [3])
    assert result == colocation_gate(hits, eligible)
    assert result.strong and not result.empty and result.c1 == 2
    assert result.supported_words == ("fox", "red")
    assert (result.real_max, result.top_page, result.n_ties_at_max) == (5.0, 3, 1)
    assert result.mode == "colocation" and result.gate_ms >= 0 and result.n_trials == 31
    expected = []
    for trial in range(1, 32):
        positions = {int(hashlib.sha256(f"601|{w}|{trial}".encode()).hexdigest(), 16) % 60
                     for w in ("red", "fox")}
        expected.append(5.0 if len(positions) == 1 else 3.0)
    assert result.shifted_maxima == tuple(expected)
    assert result.p_value == 2 / 32
    assert not colocation_gate(hits, eligible[:25]).strong


def test_scattered_tied_and_empty_gate():
    result = colocation_gate({"red": {9: 2.0}, "fox": {5: 2.0}}, range(128))
    assert not result.strong and result.p_value == 1.0
    assert result.c1 == 1 and result.supported_words == ("fox",)
    assert result.n_ties_at_max == 2 and result.top_page == 5
    empty = colocation_gate({"bad": {1: -1, 2: 0, 99: 9}}, [1, 2], n_trials=7)
    assert empty.empty and not empty.strong and empty.top_page is None
    assert empty.p_value == 1 and empty.real_max == empty.c1 == empty.n_ties_at_max == 0
    assert empty.supported_words == empty.shifted_maxima == () and empty.n_trials == 7
    assert colocation_gate({}, []).empty


def test_sparse_shifts_preserve_each_histogram_on_large_ranges():
    # No timing assertion. Enumerating all eligible pages here is infeasible.
    size = 10**10
    hits = {"reed": {2: 1, 4: 5, 6: 2}, "lake": {4: 3, 8: 1}}
    result = colocation_gate(hits, range(size, 0, -2))
    assert result.strong and result.real_max == 8 and result.top_page == 4
    assert result.shifted_maxima == (5.0,) * 31


@pytest.mark.parametrize("pieces, word", [
    ([" (Sun", "flow", "er)"], "sunflower"),
    ([" O", "'", "Neil"], "o'neil"),
    ([" north", "-", "west"], "north-west"),
])
def test_fragment_union_and_content_only_bm25(pieces, word):
    tokenizer = Pieces([" Th", "e", *pieces, "!", "<pad>"])
    store = SparsePostingStore.build([0, 1, 2, 3, 4, 5, 2, 2, 4, 6, 6, 6], page_size=6)
    hits, dfs = extract_word_page_contributions(
        store, [0, 1, 2, 3, 4, 5, 6, 2, 3, 4], [0], tokenizer=tokenizer
    )
    assert dfs == {word: 2} and set(hits[word]) == {0}
    expected_ids = [t for t in (2, 3, 4) if _is_content_term(tokenizer.decode([t]))]
    expected = store.score_bm25(expected_ids, eligible_pages=[0])[0][1]
    assert hits[word][0] == pytest.approx(expected)
    decision = colocation_gate(hits, range(128))
    assert decision.c1 == 1 and not decision.strong
    assert decision.supported_words == (word,)
    assert extract_word_page_contributions(store, [0, 1, 5, 6], [0], tokenizer=tokenizer) == ({}, {})


def test_fragment_stopword_and_shared_suffix_cannot_create_colocation():
    tokenizer = Pieces([" is", "land", " main"])
    store = SparsePostingStore.build([0, 1, 2], page_size=1)
    hits, dfs = extract_word_page_contributions(
        store, [0, 1, 2, 1], range(3), tokenizer=tokenizer
    )
    assert dfs == {"island": 1, "mainland": 1}
    assert set(hits["island"]) == {1} and set(hits["mainland"]) == {2}
    assert colocation_gate(hits, range(128)).c1 == 1


def test_native_store_delegation_and_positive_eligibility():
    class Native:
        def term_page_contributions(self, query_ids, *, eligible_pages, tokenizer, k1, b):
            assert (query_ids, eligible_pages, tokenizer, k1, b) == ([7], [2, 3], None, 1.6, 0.5)
            return {"bird": {1: 9, 2: 1, 3: 0}, "tree": {2: -1}}, {"bird": 2, "tree": 1}

    assert extract_word_page_contributions(Native(), [7], [2, 3], k1=1.6, b=0.5) == (
        {"bird": {2: 1}}, {"bird": 2}
    )


def test_s7_inclusive_threshold_and_positive_support_off_top_page():
    dfs = {"rare": 2, "common": 3, "absent": 0}
    hits = {"common": {19: 5, 12: 5}, "rare": {18: 1}}
    result = max_idf_gate(dfs, 200, word_contribs=hits)
    assert result.strong and result.p_value == 0 and result.mode == "max_idf"
    assert result.shifted_maxima == () and result.n_trials == 0
    assert (result.top_page, result.c1, result.real_max, result.n_ties_at_max) == (12, 1, 5, 2)
    assert result.supported_words == ("common",)
    assert not max_idf_gate(dfs, 199, word_contribs=hits).strong
    hits["rare"][18] = 0
    assert max_idf_gate(dfs, 200, word_contribs=hits).p_value == 1
    assert max_idf_gate(dfs, 200, word_contribs={}).empty
    assert max_idf_gate({"rare": 1}, 100).strong
    assert not max_idf_gate({"absent": 0}, 100).strong


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_full_vocab_exact_lift_batched_and_single(dtype):
    actual = torch.tensor([[3, 0, -1], [-2, 1, 3]], dtype=dtype)
    null = torch.tensor([[-10, 0, 0], [0, -1, -1]], dtype=dtype)

    def probabilities(row):
        weights = [math.exp(x) for x in row]
        return [w / sum(weights) for w in weights]

    expected = []
    for a, n in zip(actual.tolist(), null.tolist()):
        p, p0 = probabilities(a), probabilities(n)
        expected.append([math.sqrt(x / max(p)) * min(8, max(0, math.log(x / y)))
                         for x, y in zip(p, p0)])
    expected = torch.tensor(expected, dtype=torch.float64 if dtype == torch.float64 else torch.float32)
    assert expected[0, 0] == 8
    torch.testing.assert_close(compute_full_vocab_lift(actual[0], null[0]), expected[0])
    result = compute_full_vocab_lift(actual.repeat(3, 1, 1), null)
    torch.testing.assert_close(result, expected.amax(0).repeat(3, 1))


def test_replay_uses_recipient_archive_even_beyond_logit_rank_256():
    actual = torch.ones(2, 512)
    actual[:, 400:] = 0.0
    null = actual.clone()
    null[:, 470:472] = -20.0
    assert int((actual[0] > actual[0, 470]).sum()) == 400
    expander = Wave5AssociativeExpander(tokenizer=Pieces({470: " Wolf", 471: " island"}))
    terms, raw = expander.expand_from_raw_logits(actual, null, {470}, query_words=set())
    assert terms == [(470, 1.0)]
    assert raw[470] == pytest.approx(8 * math.exp(-0.5))
    terms, _ = expander.expand_from_raw_logits(actual, null, {470, 471}, query_words={"wolf"})
    assert terms == [(471, 1.0)]


def test_select_e1_filters_variants_and_ties_before_capping():
    tokenizer = Pieces([" the", "42", " 4.5e-3", " wind", " Wrapper", " Fox", "FOX",
                        "fox", "!", " object"] + [f" tree{i}" for i in range(32)])
    scores = torch.tensor([10, 9, 8, 7, 6, 0, 2, 5, 8, 9] + [1] * 32, dtype=torch.float32)
    terms, raw = select_e1_terms(
        scores, tokenizer=tokenizer, archive_token_ids=set(range(len(scores))) - {7},
        query_words={"WIND"}, wrapper_token_ids={4},
    )
    assert len(terms) == len(raw) == 24
    # The strongest spelling is off-archive. Both available posting IDs inherit it.
    assert terms[:2] == [(5, 1.0), (6, 1.0)] and raw[5] == raw[6] == 5
    assert terms[2:] == [(t, 0.2) for t in range(10, 32)]
    assert select_e1_terms(scores, tokenizer=tokenizer, archive_token_ids=set(),
                           query_words=set()) == ([], {})
    mediators = select_mediator_first_tokens(
        scores.repeat(2, 1), tokenizer=tokenizer, query_words={"wind"}, wrapper_token_ids={4}
    )
    assert mediators == [[(7, 5.0), (6, 2.0)]] * 2


class TinyTokenizer(Pieces):
    """Right-pad character inputs so the mock LM can check left padding."""

    def __init__(self):
        super().__init__(["<pad>", " Willow", " Reed", " Marble", " Quartz",
                          " searchword", "123", " object"] + [f" cue{i}" for i in range(88)])

    def get_vocab(self):
        return {text: i for i, text in enumerate(self.texts)}

    def __call__(self, prompts, padding, return_tensors):
        assert padding and return_tensors == "pt"
        ids = torch.zeros(len(prompts), max(map(len, prompts)), dtype=torch.long)
        for i, prompt in enumerate(prompts):
            ids[i, :len(prompt)] = torch.tensor(list(map(ord, prompt)))
        return {"input_ids": ids, "attention_mask": ids.ne(0)}


class TinyLM(torch.nn.Module):
    def __init__(self, tokenizer):
        super().__init__()
        self.tokenizer = tokenizer
        self.calls = []

    def row(self, prompt):
        logits = torch.zeros(len(self.tokenizer.texts))
        if prompt in NULL_PROMPTS:
            return logits
        if prompt.endswith(":"):
            # The two distinct mediators outrank every archive cue but the
            # original query term, which must be removed before selection.
            i = 1 if prompt.endswith("Object or entity:") else 3
            logits[i:i+2] = torch.tensor([5.0, 4.5]) - 0.15 * (i - 1)
            logits[5] = 5.4
            logits[8:36] = torch.linspace(3.6, 3.0, 28)
            return logits
        first = next(i for i in range(1, 5) if prompt.endswith(self.tokenizer.texts[i]))
        prefix = prompt.removesuffix(self.tokenizer.texts[first])
        second = [40 + (first - 1) * 5 + i for i in range(5)]
        if first == 1:
            second[0] = 9  # A weaker E1 cue gets promoted by E2.
        if prefix in NULL_PROMPTS:
            logits[second[0]] = 0.1 * first
        else:
            logits[5] = 5.4
            logits[second] = torch.tensor([5.0, 4.7, 4.6, 4.0, 3.6])
        return logits

    def forward(self, input_ids, attention_mask, position_ids, use_cache=True, logits_to_keep=0):
        assert not self.training and not torch.is_grad_enabled()
        assert not use_cache and logits_to_keep == 1
        assert attention_mask[:, -1].all()
        assert torch.all(attention_mask[:, 1:] >= attention_mask[:, :-1])
        assert torch.equal(position_ids, (attention_mask.long().cumsum(1) - 1).clamp_min(0))
        prompts = ["".join(map(chr, row[mask].tolist())) for row, mask in zip(input_ids, attention_mask)]
        self.calls.append(prompts)
        return SimpleNamespace(logits=torch.stack([self.row(p) for p in prompts])[:, None, :])


def test_e2_conditioned_batch_weights_cap_and_cache_reuse():
    tokenizer = TinyTokenizer()
    model = TinyLM(tokenizer)
    cache = NullLogitCache()
    expander = Wave5AssociativeExpander(model, tokenizer, null_cache=cache)
    question = "Where is the searchword?"
    archive = set(range(2, len(tokenizer.texts))) - {3}
    words = {"searchword"}
    e1 = expander.expand_item_e1(question, archive, query_words=words, keep_logits=True)
    assert len(e1.e1_terms) == 24 and not e1.e2_terms and e1.expand_e2_ms == 0
    assert e1.actual_probe_logits.device.type == "cpu" and e1.actual_probe_logits.shape == (2, 96)
    assert e1.null_cache_bytes == cache.cache_bytes == 2 * 96 * 4
    init_ms = cache.build_ms
    assert init_ms > 0
    assert model.calls == [list(NULL_PROMPTS), [p.format(question=question) for p in ASSOC_PROMPTS]]
    assert [m["first_token_id"] for m in e1.mediators] == [1, 2, 3, 4]
    assert 1 not in archive and 3 not in archive
    visible = {(2, 46), (4, 55)}
    result = expander.expand_item_e2(
        question, archive, query_words=words, e1_out=e1, keep_logits=True,
        check_phrase_visible=lambda a, b: (a, b) in visible,
    )
    actual, neutral = [], []
    for first in range(1, 5):
        i = (first - 1) // 2
        suffix = tokenizer.texts[first]
        actual.append(ASSOC_PROMPTS[i].format(question=question) + suffix)
        neutral.append(NULL_PROMPTS[i] + suffix)
    assert len(model.calls) == 3 and model.calls[-1] == actual + neutral
    assert len(result.e2_terms) == 32 and max(dict(result.e2_terms).values()) == 1
    assert result.actual_probe_logits is e1.actual_probe_logits
    assert set((a, b) for a, b, _ in result.e2_phrases) == visible
    assert all(len(m["second_raw_u"]) == 4 for m in result.mediators)
    assert result.total_expand_ms == result.expand_e1_ms + result.expand_e2_ms
    assert result.expand_e1_ms == e1.total_expand_ms and result.expand_e2_ms > 0

    # Reconstruct the expected weights independently from every prompt pair.
    first_u = []
    for i, (p, n) in enumerate(zip(model.calls[1], NULL_PROMPTS)):
        row = compute_full_vocab_lift(model.row(p), model.row(n))
        first_u.extend(row[2 * i + 1:2 * i + 3].tolist())
    merged = dict(e1.e1_terms)
    for first, (p, n) in enumerate(zip(actual, neutral), 1):
        u2 = compute_full_vocab_lift(model.row(p), model.row(n))
        ids = sorted(archive - {5}, key=lambda t: (-u2[t].item(), t))[:4]
        assert list(result.mediators[first - 1]["second_raw_u"]) == ids
        for token in ids:
            weight = math.sqrt(first_u[first - 1] / max(first_u) * u2[token].item() / u2[ids[0]].item())
            merged[token] = max(merged.get(token, 0), weight)
            if (first, token) in visible:
                assert (first, token, pytest.approx(weight)) in result.e2_phrases
    expected = sorted(merged, key=lambda t: (-merged[t], t))[:32]
    assert [t for t, _ in result.e2_terms] == expected
    assert dict(result.e2_terms) == pytest.approx({t: merged[t] for t in expected})
    assert dict(result.e2_terms)[9] > dict(e1.e1_terms)[9]
    assert 5 not in merged

    again = expander.expand_item_e2("Another searchword?", archive, query_words=words)
    assert again.actual_probe_logits is None and again.e2_phrases == []
    assert list(map(len, model.calls)) == [2, 2, 8, 2, 8]
    assert cache.build_ms == init_ms and again.null_cache_bytes == cache.cache_bytes
    null = expander.get_null_logits(expander.model_id, expander.tokenizer_digest, expander.dtype_str)
    assert null.shape == (2, 96) and len(model.calls) == 5
    assert expander.expand_from_raw_logits(e1.actual_probe_logits, null, archive, query_words=words) == (
        e1.e1_terms, e1.e1_raw_u
    )


def test_no_mediators_no_continuation_and_no_unsupported_phrases():
    tokenizer = TinyTokenizer()
    model = TinyLM(tokenizer)
    expander = Wave5AssociativeExpander(model, tokenizer, wrapper_token_ids=set(range(96)))
    result = expander.expand_item_e2("test", {1, 2}, query_words=set())
    assert result.e1_terms == result.e2_terms == result.mediators == result.e2_phrases == []
    assert list(map(len, model.calls)) == [2, 2]
    phrases = [(1, 2, 0.8), (2, 3, 0.7)]
    assert not filter_visible_phrases(phrases, None)
    assert filter_visible_phrases(phrases, lambda a, b: (a, b) == (2, 3)) == [phrases[1]]


def test_encode_only_tokenizer_and_variadic_lm():
    class EncodeOnly(Pieces):
        def encode(self, prompt, add_special_tokens):
            return list(map(ord, prompt))

    class VariadicLM(torch.nn.Module):
        def forward(self, input_ids, attention_mask, **kwargs):
            assert kwargs == {"use_cache": False, "logits_to_keep": 1}
            assert attention_mask[:, -1].all()
            return SimpleNamespace(logits=torch.zeros(input_ids.size(0), 3))

    expander = Wave5AssociativeExpander(VariadicLM(), EncodeOnly([" Red", "blue", " fox"]))
    empty = expander.expand_item_e2("No lift", {0, 1, 2}, query_words=set())
    assert empty.e2_terms == [] and empty.null_cache_bytes == 24


def test_null_cache_key_dimensions_cpu_fp32_and_owned_memory():
    cache = NullLogitCache()
    row = torch.arange(8, dtype=torch.float64)
    base = ("model", "tokenizer", NULL_PROMPTS[0], "fp64")
    cached = cache.get_or_compute(base, lambda: row)
    row.zero_()
    assert cached.dtype == torch.float32 and cached.device.type == "cpu" and cached[-1] == 7
    assert cache.get_or_compute(base, lambda: pytest.fail("cache miss")) is cached
    for i in range(4):
        other = base[:i] + ("different",) + base[i+1:]
        assert cache.get_or_compute(other, lambda: row) is not cached
    assert cache.cache_bytes == 5 * cached.nbytes and cache.build_ms > 0
    with pytest.raises(ValueError):
        cache.get_or_compute(base[:3], lambda: row)


def test_score_combined_sparse_branches_ranking_and_cutoff_ties():
    lex = {1: 4, 3: 2, 4: 0, 6: -4, 300: 1e6}
    exp = {2: 10, 1: 8.6, 3: 9.2, 4: 1.4, 301: 1e6}
    eligible = range(1, 100)
    pool, top, diag = score_combined_sparse(lex, None, strong=True, eligible_pages=eligible)
    assert pool == top == [1, 3] and diag["branch"] == "strong_lex"
    pool, top, diag = score_combined_sparse(lex, exp, strong=False, eligible_pages=eligible, top_k=2)
    # Combined scores are 1.01, 1.0, 0.995 and 0.14 in descending order.
    assert pool == [1, 2, 3, 4] and top == [1, 2] and diag["branch"] == "weak_e2"
    pool, top, diag = score_combined_sparse(
        lex, exp, strong=False, eligible_pages=eligible, weak_lex_weight=0
    )
    assert pool == top == [2, 3, 1, 4] and diag["branch"] == "weak_e2_no_lex"
    pool, top, diag = score_combined_sparse(lex, {3: 0}, strong=False, eligible_pages=eligible)
    assert pool == top == [1, 3] and diag["branch"] == "weak_fallback_lex"
    pool, top, diag = score_combined_sparse({}, {}, strong=False, eligible_pages=eligible)
    assert pool == top == [] and diag["branch"] == "empty"
    ties = dict.fromkeys(reversed(eligible), 5)
    pool, top, diag = score_combined_sparse({}, ties, strong=False, eligible_pages=eligible)
    assert pool == list(range(1, 65)) and top == list(range(1, 17))
    assert diag == {"branch": "weak_e2_no_lex", "pool_size": 64, "n_ties_at_16": 99}


@pytest.mark.parametrize("families,shortage", [
    (["a", "b", "c", "d", "e"] * 8, 0), (["a"] * 7 + ["b", "c", "c"], 4),
    (["a"] * 3, 3), ([], 0),
])
def test_derangement_optimal_family_shortage(families, shortage):
    donors, diag = build_pre_filter_derangement(families)
    assert (donors, diag) == build_pre_filter_derangement(families, seed=611)
    assert sorted(donors) == list(range(len(families)))
    assert all(i != j for i, j in enumerate(donors))
    assert diag["same_family_shortage"] == shortage
    assert sum(families[i] == families[j] for i, j in enumerate(donors)) == shortage


def test_df_random_cues_without_replacement_and_exact_shortage():
    original = [(1, 1.0), (2, 0.75), (3, 0.25)]
    df = {1: 2, 2: 3, 3: 8, 10: 3, 11: 2, 12: 15, 13: 16, 14: 0}
    sampled, diag = sample_df_matched_random_cues(original, df, 16, excluded_tokens={1, 2, 3})
    assert sampled == sample_df_matched_random_cues(original, df, 16, excluded_tokens={1, 2, 3})[0]
    assert {t for t, _ in sampled} == {10, 11, 12} and diag["shortage_count"] == 0
    for (token, weight), (source, source_weight) in zip(sampled, original):
        assert weight == source_weight and int(math.log2(df[source])) == int(math.log2(df[token]))
    sampled, diag = sample_df_matched_random_cues(original, df, 16, excluded_tokens={1, 2, 3, 10, 12})
    assert sampled == [(11, 1.0)] and diag["shortage_count"] == 2
