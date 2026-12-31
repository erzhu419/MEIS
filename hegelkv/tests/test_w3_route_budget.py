"""CPU parity, resource accounting, and falsification checks for Wave 3 routing."""
from collections import Counter
from itertools import combinations
from math import log
from statistics import mean
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from hegelkv.v4.w3.budget import (
    BUDGETS, AdaptiveBudgetController, budget_features, nested_coverage_routes,
    shuffled_budget_control,
)
from hegelkv.v4.w3.contracts import BudgetController, SemanticScout
from hegelkv.v4.w3.scout import (
    SYNTHETIC_VOCAB_SIZE, SemanticPageScout, build_synthetic_scout_data,
    route_hybrid_idf, route_idf_lexical, route_lexical_only, route_random_foil,
    train_scout_adapter,
)
from hegelkv.v4.w3.vote import (
    forward_question_hidden_no_lm_head, gpu_vote_pages, route_question_gpu,
    select_pages_gpu_from_scores,
)


@pytest.fixture(scope="module", autouse=True)
def _cpu():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        torch.set_num_threads(previous)


def _assert_votes(route, slots, eligible, cap):
    votes = Counter()
    for slot in slots:
        votes.update(set(slot).intersection(eligible))
    expected = sorted(votes, key=lambda p: (-votes[p], p))[:cap]
    n = len(expected)
    assert route.k == cap and route.k_max == 32
    assert route.ranked_page_ids == tuple(expected + [-1] * (32 - n))
    assert route.valid_mask == (True,) * n + (False,) * (32 - n)
    assert route.chronological_pages() == tuple(sorted(expected))
    assert route.charged_physical_reads == n
    if n:
        assert route.scores[:n] == tuple(votes[p] for p in expected)


def test_vote_ties_duplicates_and_no_host_lists():
    slots = torch.tensor([[[5, 5, 5, 2], [1, 2, 7, 4]],
                          [[4, 1, 4, -1], [3, 3, 3, 5]]])
    eligible = [1, 2, 3, 5]
    with patch.object(torch.Tensor, "tolist", side_effect=AssertionError("host list in vote")):
        route = gpu_vote_pages(slots, eligible, num_pages=6, page_cap=2)
    _assert_votes(route, slots.flatten(0, 1).tolist(), eligible, 2)
    assert route.ranked_page_ids[:2] == (1, 2)


@pytest.mark.parametrize("cap", [0, 8, 32])
def test_vote_grouped_heads_and_masks(cap):
    g = torch.Generator().manual_seed(401)
    for n, width in [(0, 2), (5, 0), (8, 7), (73, 16)]:
        slots = torch.randint(-2, n + 3, (4, 2, 3, width), generator=g)
        active = torch.rand(4, 2, generator=g) > 0.25
        allowed = torch.rand(n, generator=g) > 0.3
        route = gpu_vote_pages(slots, allowed, num_pages=n, page_cap=cap, slot_mask=active)
        reference = slots[active].flatten(0, 1).tolist()
        _assert_votes(route, reference, set(torch.where(allowed)[0].tolist()), cap)


def test_score_selector_mask_before_topk_dense_abstention_and_empty():
    # Page 0 is ineligible. A tie for the last eligible place favors page 1.
    scores = torch.tensor([[[9., 1., 2., 3.], [9., 2., 1., 3.]],
                           [[9., 3., 3., 4.], [9., 4., 1., -torch.inf]]])
    eligible = [3, 1, 2]
    with patch.object(torch.Tensor, "tolist", side_effect=AssertionError):
        route = select_pages_gpu_from_scores(scores, eligible, top_k=2, dense_layer_mask=[1, 0])
    _assert_votes(route, [[3, 1], [1, 2]], eligible, 32)
    for allowed, dense, k in [([], [0, 0], 2), (eligible, [1, 1], 2), (eligible, [0, 0], 0)]:
        route = select_pages_gpu_from_scores(scores, allowed, top_k=k, dense_layer_mask=dense)
        _assert_votes(route, [], eligible, 32)
    route = select_pages_gpu_from_scores(scores, [3], top_k=9)
    _assert_votes(route, [[3], [3], [3]], [3], 32)


def test_question_forward_matches_legacy_gqa_without_vocab_projection():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from hegelkv.sota_bench.sparse_qwen import SparseQwenEngine
    from hegelkv.v4.track2_recompress import _reprefill_pages

    torch.manual_seed(17)
    config = Qwen2Config(vocab_size=128, hidden_size=32, intermediate_size=64,
                         num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=3,
                         max_position_embeddings=512, attn_implementation="sdpa")
    model = Qwen2ForCausalLM(config).eval()
    engine = SparseQwenEngine(model, page_size=4, local_window=8)
    state = engine.prefill_prefix(list(range(71)), excluded_pages={4, 10})
    question = list(range(35))  # span two online attention chunks
    settings = dict(top_k=2, page_cap=4, dense_early_layers=1)
    expected = {method: _reprefill_pages(engine, state, question, method, **settings)[0]
                for method in ("quest_flat", "quest_decode", "snapkv")}
    with torch.inference_mode(), patch.object(model.lm_head, "forward",
                                               side_effect=AssertionError("unused logits")):
        prefix = model.model(input_ids=torch.tensor([[4, 5, 6]]), use_cache=True).past_key_values
        hidden = forward_question_hidden_no_lm_head(model, prefix, [7, 8], [3, 4])
        full = forward_question_hidden_no_lm_head(model, None, [4, 5, 6, 7, 8], range(5))
        torch.testing.assert_close(hidden, full[:, -2:])
        assert prefix.get_seq_length() == 3
        for method, pages in expected.items():
            route = route_question_gpu(engine, state, question, method=method, **settings)
            assert route.chronological_pages() == tuple(pages)
        assert not route_question_gpu(engine, state, question, dense_early_layers=3).chronological_pages()


def _scout(lexical_weight=0.2):
    torch.manual_seed(401)
    return SemanticPageScout(torch.randn(SYNTHETIC_VOCAB_SIZE, 64), lexical_weight=lexical_weight)


def test_bf16_directory_256k_and_full_scan():
    scout = _scout().bfloat16()
    assert isinstance(scout, SemanticScout)
    index = scout.build_index(torch.arange(262144) % 256)
    assert index.page_vectors.shape == (4096, 4, 64)
    assert index.page_vectors.dtype == torch.bfloat16
    assert index.index_bytes == 4096 * 4 * 64 * 2 == 2 * 1024**2
    assert index.posting_bytes == 262144 * 2 * 4
    scan = scout.scan(list(range(19)), index, range(4096))
    assert scan.subqueries.shape == (8, 64) and scan.scores.shape == (4096,)
    assert len(set(scan.shortlist.tolist())) == 64
    assert scan.route().index_bytes == index.index_bytes + index.posting_bytes


def test_scout_exact_subspans_partial_tail_lexical_and_eligibility():
    scout = _scout(0.35)
    tokens = torch.randint(0, 64, (9 * 64 + 7,))
    index = scout.build_index(tokens)
    question = [0, 0, 3, 4, 5, 6]
    eligible = [1, 3, 4, 8, 9]
    scan = scout.scan(question, index, eligible)
    expected = []
    for p, page in enumerate(tokens.split(64)):
        spans = torch.stack([scout.embedding[span].mean(0) for span in page.split(16)])
        vectors = F.normalize(scout.adapter(F.normalize(spans))).bfloat16().float()
        semantic = sum(w * (vectors @ q).max() for w, q in zip(scan.weights, scan.subqueries))
        overlap = len(set(page.tolist()) & set(question)) / len(set(question))
        assert float(scan.lexical_scores[p]) == pytest.approx(overlap)
        expected.append(float(semantic.detach()) + 0.35 * overlap if p in eligible else -torch.inf)
    torch.testing.assert_close(scan.scores, torch.tensor(expected))
    ranking = sorted(eligible, key=lambda p: (-expected[p], p))
    assert scan.route().chronological_pages() == tuple(sorted(eligible))
    assert scan.route().ranked_page_ids[:len(eligible)] == tuple(ranking)
    assert not scout.route(question, index, []).chronological_pages()
    assert not scout.route(question, scout.build_index([]), []).chronological_pages()


def test_baselines_and_neighbor_pages_spend_real_slots():
    scout = _scout(lexical_weight=10)
    index = scout.build_index(torch.arange(100).repeat_interleave(64))
    eligible = [i for i in range(100) if i != 4]
    scan = scout.scan([5], index, eligible, neighbor_radius=2)
    assert scan.shortlist[:4].tolist() == [5, 6, 3, 7]
    assert len(set(scan.shortlist.tolist())) == 64
    assert 4 not in scan.shortlist
    route = scan.route(3)
    assert route.ranked_page_ids[:4] == (5, 6, 3, -1)
    assert route.charged_physical_reads == 3
    lexical = route_lexical_only([5], index, eligible, top_k=2, neighbor_radius=1)
    assert lexical.ranked_page_ids[:3] == (5, 6, -1)
    assert lexical.index_bytes == index.posting_bytes
    foil = route_random_foil(index, eligible, top_k=8)
    assert foil == route_random_foil(index, eligible, top_k=8)
    assert foil != route_random_foil(index, eligible, top_k=8, seed=402)
    assert foil.charged_physical_reads == 8 and 4 not in foil.chronological_pages()


def test_idf_lexical_binary_postings_and_eligibility():
    index = _scout().build_index([1] * 4 + [1, 1, 2, 2] + [1] * 4, page_size=4)
    question = torch.tensor([1, 1, 2])
    scores = index.idf_lexical_scores(question)
    # Token 1 occurs on all three pages, token 2 on just one.
    common = 1 / (2 + log(4 / 2))
    torch.testing.assert_close(scores, torch.tensor([common, 1., common]))
    assert ((0 <= scores) & (scores <= 1)).all()
    assert scores[0] < index.lexical_scores(question)[0] < scores[1]
    torch.testing.assert_close(index.idf_lexical_scores([]), torch.zeros(3))
    assert route_idf_lexical(question, index, range(3), top_k=1).chronological_pages() == (1,)

    route = route_idf_lexical(question, index, [0, 2], neighbor_radius=1)
    assert route.chronological_pages() == (0, 2)
    assert route.selector_name == "idf_unigram"
    assert route.index_bytes == index.posting_bytes


def test_hybrid_idf_normalizes_raw_semantics_over_eligible_pages():
    # Pages 0 and 1 have identical embeddings but only page 0 matches the query token.
    scout = SemanticPageScout(torch.tensor([[1., 0.], [1., 0.], [0., 1.], [-1., 0.]]))
    with torch.no_grad():
        scout.adapter.weight.copy_(torch.eye(64, 2))
    index = scout.build_index(torch.arange(4).repeat_interleave(4), page_size=4)
    route = route_hybrid_idf([0], index, [0, 1, 2], scout)
    assert route.chronological_pages() == (0, 1, 2)
    assert route.scores[:3] == pytest.approx((1.2, 0.2, 0.))
    assert torch.isfinite(torch.tensor(route.scores)).all()
    assert route.selector_name == "hybrid_idf"
    assert route.index_bytes == index.index_bytes + index.posting_bytes

    shifted = route_hybrid_idf([0], index, [2, 3], scout, semantic_weight=0.4)
    assert shifted.chronological_pages() == (2, 3)
    assert shifted.scores[:2] == pytest.approx((0.4, 0.))
    constant = route_hybrid_idf([0], index, [0, 1], scout)
    assert constant.chronological_pages() == (0, 1)
    assert constant.scores[:2] == pytest.approx((1., 0.))
    assert not route_hybrid_idf([0], index, [], scout).chronological_pages()


def test_disjoint_synthetic_partitions_training_and_held_out_retrieval():
    splits = build_synthetic_scout_data(252, num_pages=32)
    assert [len(splits[k]) for k in ("train", "dev", "val")] == [192, 36, 24]
    for scenes in splits.values():
        assert {s.kind for s in scenes} == {"revision", "historical", "non_update", "associative"}
        for s in scenes:
            if s.kind in ("revision", "non_update"):
                assert set(s.question_ids) == {s.template, s.entity_family, 0}
    for a, b in combinations(splits.values(), 2):
        for attr in ("entity_family", "template", "document_seed"):
            assert {getattr(s, attr) for s in a}.isdisjoint(getattr(s, attr) for s in b)

    scout = _scout(lexical_weight=0)  # isolate the learned semantic channel
    frozen = scout.embedding.clone()
    initial = scout.adapter.weight.detach().clone()
    losses = train_scout_adapter(scout, splits["train"], steps=60)
    assert mean(losses[-8:]) < mean(losses[:8])
    assert torch.equal(frozen, scout.embedding)
    assert not torch.equal(initial, scout.adapter.weight)
    wins = random_wins = 0
    for scene in splits["val"]:
        index = scout.build_index(scene.token_ids)
        route = scout.route(scene.question_ids, index, range(32), top_k=1)
        foil = route_random_foil(index, range(32), top_k=1)
        wins += route.ranked_page_ids[0] == scene.target_page
        random_wins += foil.ranked_page_ids[0] == scene.target_page
    assert wins > random_wins and wins >= len(splits["val"]) // 2


def test_nested_scout_coverage_and_public_features():
    scout = _scout()
    index = scout.build_index(torch.randint(0, 256, (96 * 64,)))
    scan = scout.scan([1, 2, 3, 4, 5], index, range(1, 96), neighbor_radius=1)
    candidates = torch.cat((torch.tensor([-1, 0]), scan.shortlist[:16], scan.shortlist))
    routes = nested_coverage_routes(
        candidates, scan.subqueries, index.page_vectors, weights=scan.weights,
        proposal_scores=scan.scores, index_bytes=scan.index_bytes,
    )
    for k, route in routes.items():
        selected = route.ranked_page_ids[:k]
        assert route.k == k == route.charged_physical_reads == len(set(selected))
        assert selected == routes[32].ranked_page_ids[:k]
        assert set(selected) <= set(scan.shortlist.tolist())
        assert route.index_bytes == scan.index_bytes
        expected = scan.matches[:, list(selected)].amax(dim=1).relu() @ scan.weights
        assert route.coverage == pytest.approx(float(expected))
        assert route.scores[:k] == pytest.approx(scan.scores[list(selected)].tolist())
    features = budget_features(routes, index.page_vectors, lexical_scores=scan.lexical_scores)
    assert features["coverage_8"] <= features["coverage_16"] <= features["coverage_32"]
    assert 0 <= features["lexical_agreement"] <= 1
    assert 0 <= features["redundancy"] <= 1
    chooser = AdaptiveBudgetController()
    assert isinstance(chooser, BudgetController)
    assert chooser.choose_budget(features) == chooser.choose_budget(routes[16]) == 8


def test_redundancy_penalty_suppresses_near_duplicate_with_small_positive_gain():
    # Without the penalty, page 1 buys 0.01 extra coverage vs page 2's zero.
    pages = F.normalize(torch.tensor([[1., 0., 0.], [.98, .2, 0.], [0., 0., 1.]]))
    queries = torch.eye(3)[:2]
    routes = nested_coverage_routes([0, 1, 1, 2, -1], queries, pages[:, None],
                                    weights=[0.95, 0.05])
    for route in routes.values():
        assert route.ranked_page_ids[:4] == (0, 2, 1, -1)
        assert route.charged_physical_reads == 3
        assert route.coverage == pytest.approx(0.95 + 0.05 * float(pages[1, 1]))
    empty = nested_coverage_routes([-1, -1], queries, pages[:, None])
    assert all(not r.chronological_pages() for r in empty.values())


@pytest.mark.parametrize("key", [
    "gold_pages", "recall_at_8", "EvidenceScore", "benchmark_id", "suite", "world_tag",
    "correctness", "dataset", "query_id", "unregistered",
])
def test_controller_rejects_forbidden_or_unregistered_features(key):
    chooser = AdaptiveBudgetController()
    row = {"margin": 0.1, key: 1.0}
    with pytest.raises(ValueError, match="forbidden"):
        chooser.choose_budget(row)
    with pytest.raises(ValueError, match="forbidden"):
        chooser.calibrate_lambda([row], [[0, 1, 1]])


def test_cost_calibration_and_smallest_k_on_ties():
    times = {8: 2.0, 16: 3.0, 32: 6.0}
    controller = AdaptiveBudgetController(times)
    assert controller.choose_budget({"margin": 0.0}) == 8
    # Paired synthetic reader outcomes are targets only. Hard cases benefit
    # from more pages, easy cases can already be answered from eight.
    features = [{"entropy": i / 39, "margin": 1 - i / 39} for i in range(40)]
    outcomes = [{8: i < 20, 16: i < 30, 32: True} for i in range(40)]
    cost = controller.calibrate_lambda(features, outcomes, target_mean_k=16.0)
    assert cost > 0
    assert mean(controller.choose_budget(x, cost_lambda=0.) for x in features) > 16
    chosen = [controller.choose_budget(x) for x in features]
    assert mean(chosen) <= 16 and chosen[0] < chosen[-1]
    for row, k in zip(features, chosen):
        probabilities = controller.predict_proba(row)
        assert all(0 <= p <= 1 for p in probabilities.values())
        assert k == max(BUDGETS, key=lambda b: probabilities[b] - cost * times[b])


def test_shuffle_preserves_each_length_histogram():
    chosen = [8, 16, 32, 8, 32, 32, 16, 8, 16, 16, 32, 16]
    lengths = [16, 32, 64, 64, 32, 32, 16, 64, 32, 16, 32, 16]
    shuffled = shuffled_budget_control(chosen, lengths)
    assert shuffled != chosen
    assert shuffled == shuffled_budget_control(chosen, lengths, seed=401)
    assert Counter(zip(lengths, chosen)) == Counter(zip(lengths, shuffled))
