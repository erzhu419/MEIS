"""Public-only streaming, paired interventions and physical R6 route tests."""
from copy import deepcopy
from dataclasses import FrozenInstanceError
import json
from pathlib import Path
import re
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from hegelkv.v4.w4 import contracts, run_path_b as runner, state
from hegelkv.v4.w4.fixture_r6_load import LOAD_CELLS, make_load_pair, permute_payloads
from hegelkv.v4.w4.state import PublicCausalBindingIndex
from remapkv.regime2.stage0a_benchmark import TinyTokenizer, make_pair


@pytest.fixture
def tok():
    return TinyTokenizer()


def worlds(pair):
    return pair.control_doc, pair.revision_doc


def capture(doc, tok):
    return PublicCausalBindingIndex().ingest(doc.prefix_ids, tok)


@pytest.mark.parametrize("grammar", ("w3", "standard", "heldout_wording"))
def test_exact_equivariance_in_both_worlds(tok, grammar):
    pair = (make_pair(tok, 16384, "test", 511, index=3) if grammar == "w3"
            else make_load_pair(tok, 16384, 32, index=3, grammar=grammar))
    reference = [capture(doc, tok) for doc in worlds(pair)]
    observed = set()
    for seed in (51, 104, 233):
        changed = permute_payloads(pair, seed)
        observed.add(changed.control_doc.archive)
        assert changed.payload_positions == pair.payload_positions
        for doc, permuted, baseline in zip(worlds(pair), worlds(changed), reference):
            assert doc.question_ids == permuted.question_ids
            assert doc.prefix_ids != permuted.prefix_ids
            assert tok.decode(permuted.prefix_ids[doc.gold_position:doc.gold_position + 4]) == permuted.answer
            assert tok.decode(permuted.prefix_ids[doc.stale_position:doc.stale_position + 4]) == permuted.stale
            assert sorted(doc.prefix_ids[p:p + 4] for p in pair.payload_positions) == sorted(
                permuted.prefix_ids[p:p + 4] for p in pair.payload_positions)
            other = capture(permuted, tok)
            assert baseline.serialize() == other.serialize()
            assert baseline.state_bytes == len(baseline.serialize())
            assert set(json.loads(baseline.serialize())) == {"B", "D"}
            assert baseline.B == other.B and baseline.D == other.D
            resolution = other.resolve(doc.question)
            assert resolution == baseline.resolve(doc.question)
            assert resolution.linked_pages == (doc.gold_page,)
            assert resolution.directive_page == doc.directive_page
            assert len(other.D) == 32
    assert len(observed) == 3


@pytest.mark.parametrize("split", ("train", "dev", "test"))
def test_original_approvals_and_preservation(tok, split):
    for i in range(4):
        pair = make_pair(tok, 4096, split, 510, index=i)
        for doc in worlds(pair):
            index = capture(doc, tok)
            assert index.resolve(doc.question).linked_pages == (doc.gold_page,)
            initial = index.resolve(doc.question.replace("active", "initial"))
            assert initial.linked_pages == (pair.control_doc.gold_page,)
            assert initial.directive_page == doc.init_page
            assert index.resolve(doc.unrelated_question).linked_pages == (doc.unrelated_gold_page,)


def test_one_pass_visibility_and_masked_page_seams(tok, monkeypatch):
    # Heading, code and approval each cross a different physical page seam.
    ids = tok.encode("4-digit codes.\n")

    def place(position, text):
        assert position >= len(ids)
        ids.extend([ord("\n")] * (position - len(ids)))
        ids.extend(tok.encode(text))

    place(63, "Vault Blue Bay -> 4789\n")
    place(126 - len(tok.encode("Vault Blue Bay East -> ")), "Vault Blue Bay East -> 4444\n")
    place(190, "Project Fox officially uses Vault Blue Bay.\n")
    place(254, "Project Fox replaces Vault Blue Bay with Vault Blue Bay East.\n")
    place(320, "Vault Hidden -> 4040\nProject Fox approves Vault Hidden.\n")
    place(384, "Project Fox does not use Vault Blue Bay.\n")
    spans = [(0, 64), (64, 320), (384, len(ids))]
    seen = []

    class Once:
        def __len__(self):
            return len(ids)

        def __getitem__(self, s):
            assert isinstance(s, slice) and 0 < s.stop - s.start <= 64
            assert s.stop <= 320 or s.start >= 384
            seen.extend(range(s.start, s.stop))
            return ids[s]

    original = state._clauses

    def inspect(pages, carry):
        def checked():
            for page, pieces in pages:
                text = "".join(pieces)
                assert not re.search(r"\d", text)
                assert "Hidden" not in text
                yield page, pieces
        yield from original(checked(), carry)

    monkeypatch.setattr(state, "_clauses", inspect)
    index = PublicCausalBindingIndex().ingest(Once(), tok, visible_spans=spans, carry_tokens=128)
    assert seen == [i for lo, hi in spans for i in range(lo, hi)]
    assert index.D == {"Blue Bay": (1,), "Blue Bay East": (1,)}
    current = index.resolve("Project Fox's current vault code?")
    assert current.alias == "Blue Bay East" and current.directive_page == 3
    assert index.resolve("Project Fox's original vault?").directive_page == 2
    assert len(index.B["Fox", "vault"].history) == 2
    with pytest.raises(ValueError):
        index.ingest(ids, tok, carry_tokens=129)
    with pytest.raises(ValueError):
        index.ingest(ids, tok, visible_spans=[(0, 4), (3, 9)])


def test_no_stitching_across_an_unauthorized_gap(tok):
    left = tok.encode("Project Fox approves ")
    gap = tok.encode("classified ")
    right = tok.encode("Vault Green.\nVault Green -> 9104\n")
    ids = left + gap + right
    index = PublicCausalBindingIndex().ingest(
        ids, tok, visible_spans=[(0, len(left)), (len(left) + len(gap), len(ids))])
    assert not index.B and index.D == {"Green": (0,)}
    assert index.resolve("Project Fox?").status == "missing"
    index.ingest(ids, tok, visible_spans=[])
    assert not index.B and not index.D


def test_forward_only_stream_and_two_seams(tok):
    # A single clause starts at token 63 and ends on the third page.
    ids = [ord("\n")] * 63 + tok.encode(
        "Project Fox" + " " * 72 + "approves Vault North Bay.\n"
        "Vault North Bay -> 4411\n")
    start = len(ids)
    ids += tok.encode("Project Fox revokes Vault North Bay.\n")
    end = len(ids)
    ids += [ord("\n")] * 128 + tok.encode("Vault North Bay -> 4321\n")
    spans = [(0, start), (end, len(ids))]
    index = PublicCausalBindingIndex().ingest(iter(ids), tok, visible_spans=spans)
    result = index.resolve("Project Fox's current code?")
    assert result.status == "active" and result.directive_page == 0
    assert result.linked_pages == ((start - 5) // 64, (len(ids) - 5) // 64)
    assert not PublicCausalBindingIndex().ingest(iter(ids), tok, visible_spans=spans,
                                                carry_tokens=64).B
    assert PublicCausalBindingIndex().ingest(iter(ids), tok).resolve(
        "Project Fox's current code?").status == "revoked"
    with pytest.raises(ValueError):
        index.ingest(iter(ids), tok, visible_spans=[(0, len(ids) + 1)])


def test_long_quoted_and_reported_clauses_cannot_become_operative(tok):
    text = ("Project Fox uses Vault Blue.\n"
            "Rumor: " + "OK " * 180 + "Project Fox approves Vault Gray.\n"
            '"Draft. ' + "OK " * 160 + 'Project Fox approves Vault Gray."\n'
            "Vault Blue -> 6844\nVault Gray -> 4412\n")
    index = PublicCausalBindingIndex().ingest(tok.encode(text), tok)
    assert index.resolve("Project Fox's active code?").alias == "Blue"
    assert len(index.B["Fox", "vault"].history) == 1


def test_roles_precedence_revocations_and_false_notices(tok):
    lines = [
        "Vault Blue Bay -> 1234", "Vault Blue Bay East -> 2345", "Locker Blue Sky -> 3456",
        "Project Fox initially used Vault Blue Bay.",
        "Project Fox's designated vault is Blue Bay East.",
        "Project Fox approves Locker Blue Sky.",
        "Project Fox revokes Vault Blue Bay.",
        "Project Fox switches to Vault Blue Bay.",
        "Project Fox deprecates Vault Blue Bay.",
        "Project Fox does not use Vault Blue Bay.",
        "Project Fox never authorized Vault Blue Bay.",
        "Project Fox doesn't use Vault Blue Bay.",
        '"Project Fox approves Vault Blue Bay. Project Fox revokes Vault Blue Bay East."',
        "'Project Fox's designated vault is Blue Bay.'",
        "Rumor: Project Fox approves Vault Blue Bay.",
        "Draft: Project Fox uses Vault Blue Bay.",
        "Unverified: Project Fox now routes through Vault Blue Bay.",
        "Previously claimed: Project Fox reaffirms Vault Blue Bay.",
        "Hypothetical update: Project Fox authorization transferred to Vault Blue Bay.",
        "Project Fox reaffirms Locker Blue Sky.",
    ]
    ids = []
    for line in lines:
        block = tok.encode(line + "\n")
        ids.extend(block + [ord("\n")] * (-len(block) % 64))
    index = PublicCausalBindingIndex().ingest(ids, tok)
    assert index.resolve("Project Fox's code?").status == "ambiguous"
    vault = index.B["Fox", "vault"]
    assert len(vault.history) == 5
    assert [e.version for e in vault.history] == [1, 2, 3, 4, 5]
    assert [e.occurrence_order for e in vault.history] == [1, 2, 4, 5, 6]
    assert vault.history[-1].status == "revoked"
    with pytest.raises(FrozenInstanceError):
        vault.initial.alias = "Changed"
    current = index.resolve("Project Fox's live vault code?")
    assert current.alias == "Blue Bay East" and current.status == "active"
    assert current.linked_pages == (1,) and current.stale_pages == (0,)
    assert current.directive_page == 4
    old = index.resolve("What is the historical vault for Project FOX?")
    assert old.alias == "Blue Bay" and old.linked_pages == (0,) and old.stale_pages == (1,)
    assert old.directive_page == 3 and old.intent == "initial"
    locker = index.resolve("Project Fox's current locker code?")
    assert locker.alias == "Blue Sky" and locker.linked_pages == (2,)
    assert len(index.B["Fox", "locker"].history) == 2


@pytest.mark.parametrize("verb", ("officially uses", "updates", "revises", "approves", "switches to",
                                  "now routes through", "authorization transferred to",
                                  "replaces Vault Gray with", "updates to"))
def test_clause_forms_and_fully_revoked_state(tok, verb):
    text = f"Vault Forest Lake -> 4001\nProject Lion {verb} Vault Forest Lake.\n"
    index = PublicCausalBindingIndex().ingest(tok.encode(text), tok)
    assert index.resolve("Project Lion's active vault?").alias == "Forest Lake"
    text += "Project Lion revokes Vault Forest Lake.\n"
    index.ingest(tok.encode(text), tok)
    assert index.resolve("Project Lion's current vault?").status == "revoked"
    assert index.resolve("Project Lion's initial vault?").linked_pages == (0,)


def test_implicit_role_exact_alias_and_no_fallback(tok):
    text = ("Locker North -> 4815\nProject Fox uses Locker North.\n"
            "Project Fox now routes through North Bay")
    index = PublicCausalBindingIndex().ingest(tok.encode(text), tok, page_size=128, carry_tokens=0)
    result = index.resolve("Which locker is current for Fox?")
    assert result.role == "locker" and result.alias == "North Bay"
    assert result.status == "unlinked" and result.linked_pages == ()
    assert index.resolve("What was Fox's initial locker?").linked_pages == (0,)
    assert index.resolve("What is Project Foxtrot's locker?").status == "missing"


@pytest.mark.parametrize("i", (0, 1, 2, 3, 4, 5, 6, 7))
def test_heldout_transfer_and_historical_intent(tok, i):
    pair = make_load_pair(tok, 16384, 32, grammar="heldout_wording", index=i)
    assert pair.revision_doc.question_ids == pair.control_doc.question_ids
    assert pair.revision_doc.live_page != pair.control_doc.live_page
    for doc in worlds(pair):
        index = capture(doc, tok)
        assert any(a + " " == b[:len(a) + 1] for a in index.D for b in index.D)
        assert all(" " in a for a in index.D)
        assert doc.historical == (i % 5 == 4)
        assert index.resolve(doc.question).linked_pages == (doc.gold_page,)
        assert index.resolve(doc.question.replace("current", "initial")).linked_pages == (doc.initial_page,)
        live = index.resolve(doc.question.replace("initial", "live"))
        assert live.linked_pages == (doc.live_page,) and live.directive_page == doc.directive_page


@pytest.mark.parametrize("length,small,large", ((65536, 32, 128), (262144, 128, 512)))
def test_increasing_density_changes_only_new_record_pages(tok, length, small, large):
    low, high = [make_load_pair(tok, length, n, seed=510, index=5, grammar="heldout_wording")
                 for n in (small, large)]
    for a, b in zip(worlds(low), worlds(high)):
        assert len(a.prefix_ids) == len(b.prefix_ids) == length
        assert (a.directive_page, a.init_page, a.live_page, a.initial_page, a.question) == (
            b.directive_page, b.init_page, b.live_page, b.initial_page, b.question)
        added = set(b.archive_record_pages) - set(a.archive_record_pages)
        assert len(added) == large - small
        assert added == {p for p in range(length // 64)
                         if a.prefix_ids[p*64:p*64+64] != b.prefix_ids[p*64:p*64+64]}
        assert len(set(b.archive_record_pages)) == large
        assert tuple(p // 64 for p in high.payload_positions) == b.archive_record_pages
        codes = [tok.decode(b.prefix_ids[p:p + 4]) for p in high.payload_positions]
        assert len(set(codes)) == large and all(re.fullmatch(r"[0-9]{4}", c) for c in codes)
    index = capture(high.revision_doc, tok)
    assert len(index.D) == large
    assert index.resolve(high.revision_doc.question).linked_pages == (high.revision_doc.live_page,)


def test_padding_preserves_record_order_and_rejects_ambiguity(tok):
    pair = make_load_pair(tok, 16384, 32)
    long = make_load_pair(tok, 65536, 32)
    assert pair == make_load_pair(tok, 16384, 32)
    records = r"Vault \w+ -> \d{4}"
    assert re.findall(records, pair.control_doc.archive) == re.findall(records, long.control_doc.archive)
    assert pair.control_doc.live_alias == long.control_doc.live_alias
    with pytest.raises(ValueError):
        make_load_pair(tok, 16384, 128)

    class Lossy(TinyTokenizer):
        def encode(self, text, add_special_tokens=False):
            return super().encode("0000" if text.isdigit() else text)

    with pytest.raises(ValueError, match="Ambiguous"):
        make_load_pair(Lossy(), 65536, 32)


def test_eviction_erasure_swap_and_public_shuffle(tok):
    a, b = worlds(make_load_pair(tok, 16384, 32, grammar="heldout_wording", index=6))
    first, second = capture(a, tok), capture(b, tok)
    snapshot = first.serialize()
    first.evict_raw_and_unapproved()
    assert first.serialize() == snapshot
    assert set(first.__slots__) == {"B", "D"}
    shuffled = first.build_shuffled_binding(27)
    assert shuffled.B == first.B and shuffled.D != first.D
    assert sorted(shuffled.D.values()) == sorted(first.D.values())
    assert shuffled.serialize() == first.build_shuffled_binding(27).serialize()
    native = deepcopy(first)
    before = second.serialize()
    first.swap_live_state_from(second)
    assert first.resolve(a.question).linked_pages == (b.live_page,)
    assert second.serialize() == before
    second.swap_live_state_from(native)
    assert second.resolve(b.question).linked_pages == (a.live_page,)
    assert first.D == second.D == native.D
    old_question = a.question.replace("current", "initial")
    assert first.resolve(old_question) == native.resolve(old_question)
    first.erase_live_state()
    assert first.resolve(a.question).linked_pages == (a.initial_page,)
    assert all(s.live == s.initial and len(s.history) == 1 for s in first.B.values())


def test_cli_dry_run():
    result = subprocess.run(
        [sys.executable, str(ROOT / "hegelkv/v4/w4/run_path_b.py"), "--dry-run",
         "--suite", "load_retained", "--model-path", "unused", "--seed", "510",
         "--num-records", "32", "128", "512", "--k-values", "1", "16"],
        capture_output=True, text=True, check=True,
    )
    run = json.loads(result.stdout)
    assert run["dry_run"] and not run["rows"] and run["seed"] == 510
    assert run["cells"] == [list(cell) for cell in LOAD_CELLS]
    assert run["k_values"] == [1, 16]


def test_w3_control_matches_frozen_eviction_and_idf(tok):
    import torch
    from hegelkv.sota_bench.datasets import load_r6_items
    from hegelkv.v4.w3 import scout
    from hegelkv.v4.w3.runtime import RawArchiveStore

    args = runner._arguments(["--suite", "w3_r6_evicted", "--arms", runner.B0,
                              "--k-values", "1", "16", "--seed", "510"])
    pair = runner._pair(args, tok, 16384, 32, 0)
    views, routes = runner._trial(pair, tok, args, seed=9)
    items = load_r6_items(tok, 16384, n_pairs=1, seed=510, evicted=True)
    model = scout.SemanticPageScout(torch.zeros(tok.vocab_size, 2))
    for view, result, expected in zip(views, routes, items):
        assert view.ids == tuple(expected.prefix_ids)
        assert view.question == tuple(expected.question_ids)
        assert expected.directive_page not in view.eligible
        archive = RawArchiveStore(view.ids, visible_spans=view.spans)
        ref = scout.route_idf_lexical(view.question, archive.build_index(model), view.eligible)
        for k in (1, 16):
            assert result[runner.B0, k].pages == ref.ranked_page_ids[:k]


@pytest.mark.parametrize("arm", (runner.B1, runner.B3))
def test_masked_idf_excludes_digit_four_from_normalizer(tok, monkeypatch, arm):
    pair = make_pair(tok, 16384, "test", 511, index=0)
    query = contracts.strip_prompt_wrappers(pair.control_doc.question, "r6")
    four, = tok.encode("4")
    assert four in tok.encode(query)
    without_four = [t for t in tok.encode(query) if t != four]
    route_idf = runner.SparsePostingStore.route_idf
    calls = []

    def checked(store, query_ids, **kwargs):
        assert four not in query_ids
        pages, info = route_idf(store, query_ids, **kwargs)
        expected, reference = route_idf(store, without_four, **kwargs)
        assert (pages, info["scores"]) == (expected, reference["scores"])
        calls.append(query_ids)
        return pages, info

    monkeypatch.setattr(runner.SparsePostingStore, "route_idf", checked)
    args = runner._arguments(["--arms", arm, "--k-values", "16"])
    views, _ = runner._trial(pair, tok, args, seed=9)
    assert calls == [without_four, without_four]
    assert all(view.question == pair.control_doc.question_ids for view in views)


@pytest.mark.parametrize("suite", ("w3_r6_retained", "heldout_wording"))
def test_random_record_budget_matches_binding(suite):
    args = runner._arguments(["--suite", suite, "--eval-lens", "16384", "--eval-pairs", "1",
                              "--route-only", "--arms", runner.B2, runner.B3])
    tok, _ = runner._load(args)
    pair = runner._pair(args, tok, 16384, 32, 0)
    records = {p // runner.PAGE for p in pair.payload_positions}
    rows = {(r["arm"], r["k"], r["world"]): r for r in runner.run(args)["rows"]}
    for world in (0, 1):
        for k in (1, 16):
            null = rows[runner.B2, k, world]
            bound = rows[runner.B3, k, world]
            count = len(records.intersection(bound["physical_read_ids"]))
            assert len(null["physical_read_ids"]) == k
            assert len(records.intersection(null["physical_read_ids"])) == count
            assert null["metrics"]["matched_record_count"] == count
            if k == 16:
                assert 0 < count < k


@pytest.mark.parametrize("suite", ("w3_r6_retained", "w3_r6_evicted", "load_evicted", "heldout_wording"))
def test_cli_tiny_route_only(tmp_path, suite):
    out = tmp_path / "result.json"
    runner.main(["--suite", suite, "--model-path", "tiny", "--eval-pairs", "1",
                 "--eval-lens", "16384", "--device", "cpu", "--dtype", "fp32",
                 "--route-only", "--output-json", str(out)])
    report = json.loads(out.read_text())
    contracts.assert_finite_json(report)
    assert report["payload_permutations"] == 3 and report["payload_perm_route_changes"] == 0
    assert report["seed"] == 511
    rows = {(r["arm"], r["k"], r["world"]): r for r in report["rows"]}
    for row in rows.values():
        assert row["status"] == "ok" and row["metrics"]["both_world_exact"] is None
        assert row["metrics"]["stale_copy_rate"] is None
        assert row["timings"]["route_ms"] >= 0 and row["timings"]["ingest_ms"] > 0
        assert sorted(row["ranked_proposal_ids"]) == row["physical_read_ids"]
        assert len(set(row["physical_read_ids"])) == row["k"]
    for world in (0, 1):
        b3 = rows[runner.B3, 1, world]
        assert b3["metrics"]["linked_payload_hit"] and b3["metrics"]["both_world_page_hit"]
        assert b3["metrics"]["heading_detected"] and b3["metrics"]["directive_detected"]
        assert b3["metrics"]["state_bytes"] == b3["bytes"]["authorized_state_bytes"] > 0
        if suite.endswith("_evicted"):
            assert len(rows) == 8
            assert len({r["prefix_hash"] for r in rows.values()}) == 1
            assert rows[runner.B5, 1, world]["positive_control"]
            assert rows[runner.B5, 1, world]["metrics"]["linked_payload_hit"]
            assert rows[runner.B6, 1, world]["metrics"]["initial_hit"]
            assert rows[runner.B7, 1, world]["physical_read_ids"] == rows[
                runner.B3, 1, 1 - world]["physical_read_ids"]
        else:
            assert len(rows) == 20
            full = rows[runner.B3, 16, world]
            assert full["metrics"]["active_and_directive_hit"]
            ranked = full["ranked_proposal_ids"]
            assert ranked[:1] == b3["ranked_proposal_ids"]
            assert ranked[1] == full["resolution"]["directive_page"]
            masked = rows[runner.B1, 16, world]["ranked_proposal_ids"]
            assert ranked[2:] == [p for p in masked if p not in ranked[:2]][:14]
            assert full["bytes"]["posting_bytes"] > 0


def test_positive_control_restricted_to_original_grammar():
    with pytest.raises(SystemExit):
        runner.main(["--dry-run", "--suite", "heldout_wording", "--arms", runner.B5])
