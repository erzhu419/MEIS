"""CPU-only parity, leakage, fixture and intervention checks for Wave 5."""
from collections import Counter
from pathlib import Path
import re
from statistics import median
import sys
from time import perf_counter

import pytest

# The standalone pytest entry point need not include the worktree on sys.path.
ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from hegelkv.v4.w4.fixture_r6_load import make_load_pair, permute_payloads
from hegelkv.v4.w4.state import (
    BindingEntry, BindingResolution, BindingState, PublicCausalBindingIndex,
    normalize_r6_payloads,
)
from hegelkv.v4.w5.binding import FastPublicBindingIndex, TokenPieceCache
from hegelkv.v4.w5.fixture_r6_w5 import (
    M0_K16_orig_b3, build_minimal_reconstruction_arms, make_abstention_panel,
    make_shared_multiproject_archive, make_w5_load_pair,
)


class TinyTokenizer:
    """Reversible word pieces with one ID per digit, no model or network."""

    def __init__(self):
        self.ids = {}
        self.pieces = []

    def tokens(self, *pieces):
        for piece in pieces:
            if piece not in self.ids:
                self.ids[piece] = len(self.pieces)
                self.pieces.append(piece)
        return tuple(self.ids[p] for p in pieces)

    def encode(self, text, add_special_tokens=False):
        return self.tokens(*re.findall(r"[a-zA-Z]+|.", text, re.S))

    def decode(self, ids):
        return "".join(self.pieces[i] for i in ids)


@pytest.fixture
def tok():
    return TinyTokenizer()


def _parity(ids, tokenizer, *, stream=False, **kwargs):
    reference = PublicCausalBindingIndex().ingest(iter(ids) if stream else ids, tokenizer, **kwargs)
    fast = FastPublicBindingIndex().ingest(iter(ids) if stream else ids, tokenizer, **kwargs)
    assert fast.B == reference.B
    assert fast.D == reference.D
    assert fast.serialize() == reference.serialize()
    assert fast.state_bytes == reference.state_bytes == len(fast.serialize())
    return fast, reference


@pytest.mark.parametrize("grammar,index", [
    ("standard", 0), ("standard", 1), ("standard", 2), ("standard", 3),
    ("heldout_wording", 0), ("heldout_wording", 1), ("heldout_wording", 2),
    ("heldout_wording", 3), ("heldout_wording", 4), ("heldout_wording", 7),
])
def test_both_worlds_and_three_payload_permutations(tok, grammar, index):
    pair = make_w5_load_pair(tok, 16384, 32, grammar=grammar, index=index)
    permutations = [permute_payloads(pair, seed=f"611/permutation/{i}") for i in range(3)]
    for side in ("control_doc", "revision_doc"):
        doc = getattr(pair, side)
        fast, reference = _parity(doc.prefix_ids, tok)
        link = fast.resolve(doc.question)
        assert link == reference.resolve(doc.question)
        assert link.linked_pages == (doc.gold_page,)
        assert link.directive_page == (doc.init_page if doc.historical else doc.directive_page)
        assert isinstance(link, BindingResolution)
        assert all(isinstance(s, BindingState) and isinstance(s.live, BindingEntry)
                   for s in fast.B.values())
        original = fast.resolve_typed(doc.question)
        assert not original.abstained and original.selected_pages == (doc.gold_page,)
        for permuted in permutations:
            other = getattr(permuted, side)
            assert other.prefix_ids != doc.prefix_ids
            assert other.answer_ids == other.prefix_ids[other.gold_position:other.gold_position + 4]
            rerun, _ = _parity(other.prefix_ids, tok)
            assert (rerun.B, rerun.D, rerun.serialize()) == (fast.B, fast.D, fast.serialize())
            assert rerun.resolve_typed(other.question) == original


def test_seeds_and_w4_state_interventions(tok):
    with pytest.raises(ValueError, match="511"):
        make_w5_load_pair(tok, 16384, 32, seed=511)
    pair = make_w5_load_pair(tok, 16384, 32, seed=601)
    assert pair == make_load_pair(tok, 16384, 32, seed=601)
    assert pair.control_doc.prefix_ids != make_w5_load_pair(tok, 16384, 32).control_doc.prefix_ids
    doc, other = pair.control_doc, pair.revision_doc
    fast, ref = _parity(doc.prefix_ids, tok)
    donor, donor_ref = _parity(other.prefix_ids, tok)
    before = fast.serialize()
    fast.evict_raw_and_unapproved()
    assert fast.serialize() == before and not hasattr(fast, "__dict__")
    shuffled = fast.build_shuffled_binding(601)
    assert isinstance(shuffled, FastPublicBindingIndex)
    assert shuffled.serialize() == ref.build_shuffled_binding(601).serialize()
    fast.swap_live_state_from(donor)
    ref.swap_live_state_from(donor_ref)
    assert fast.serialize() == ref.serialize()
    assert fast.resolve(doc.question).linked_pages == (other.live_page,)
    fast.erase_live_state()
    ref.erase_live_state()
    assert fast.serialize() == ref.serialize()
    assert fast.resolve(doc.question).linked_pages == (doc.initial_page,)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("width", [1, 4, 13, 64])
def test_quotes_possessives_timestamps_and_final_line(tok, width, stream):
    text = (
        "Vault Red -> 1111\nVault Blue -> 2222\nVault Green -> 3333\n"
        "May 1 08:30: Project Fox initially used Vault Red.\n"
        "“Project Fox uses Vault Green.”\n'Project Fox selects Vault Green.'\n"
        "Draft: Project Fox approves Vault Green.\nRumor: Project Fox uses Vault Green!\n"
        "Project Fox doesn't use Vault Green; Project Fox doesn’t use Vault Green.\n"
        "Project Fox does not approve Vault Green. Project Fox never uses Vault Green.\n"
        "May 9 17:25: Project Fox’s designated vault is Blue.\n"
        "Project Fox approves Vault Green. Project Fox revokes Vault Green.\n"
        "Project Bear's authorization transferred to Vault Red"
    )
    fast, ref = _parity(tok.encode(text), tok, stream=stream, page_size=width)
    for query in ("Project Fox's initial vault?", "Fox current code?", "Project Bear?"):
        assert fast.resolve(query) == ref.resolve(query)
    assert fast.resolve("Project Fox's current vault?").alias == "Blue"
    assert fast.resolve("Project Bear?").alias == "Red"


@pytest.mark.parametrize("stream", [False, True])
def test_split_digits_offsets_and_visibility_gaps(tok, stream):
    ids = tok.tokens("Va", "ult ", "Bay -> ", "1", "2", "3", "4", "\n",
                     "Pro", "ject ", "Owl ", "uses ", "Vault ", "Bay", ".", "\n")
    fast, _ = _parity(ids, tok, page_size=4, stream=stream)
    assert fast.D == {"Bay": (0,)}
    assert fast.resolve("Project Owl?").directive_page == 2
    split, _ = _parity(ids, tok, page_size=3, stream=stream, visible_spans=((0, 4), (4, 16)))
    assert split.D == {"Bay": (1,)}
    cut, _ = _parity(ids, tok, page_size=4, stream=stream,
                     visible_spans=((0, 4), (5, 11), (12, 16)))
    assert not cut.B and not cut.D
    broken = tok.tokens("Project Fox ", "hidden", "uses Vault Bay.\n", "Vault Bay -> 1234")
    cut, _ = _parity(broken, tok, stream=stream, visible_spans=((0, 1), (2, 4)))
    assert not cut.B
    assert broken[1] not in TokenPieceCache.build(tok).raw_piece
    with pytest.raises(ValueError):
        FastPublicBindingIndex().ingest(iter(ids) if stream else ids, tok, visible_spans=[(1, 18)])


@pytest.mark.parametrize("carry", [0, 1, 3, 128])
def test_bounded_carry_reported_and_quoted_pages(tok, carry):
    ids = tok.tokens("Draft ", *("word " for _ in range(135)), "Project Fox uses Vault Bay.\n",
                     "“Project Fox uses Vault Bay.\n", "All clear.\n", "OK.\n",
                     "Project Bear uses Vault Bay.”\n", "Vault Bay -> ", "1234\n",
                     "Project Cat ", "uses Vault Bay")
    for stream in (False, True):
        fast, _ = _parity(ids, tok, stream=stream, page_size=1, carry_tokens=carry)
        assert ("Fox", "vault") not in fast.B and ("Bear", "vault") not in fast.B
    for invalid in (-1, 129):
        with pytest.raises(ValueError):
            FastPublicBindingIndex().ingest(ids, tok, carry_tokens=invalid)


def test_overlapping_tokens_and_residual_digits_are_masked_before_lexing(tok):
    ids = tok.tokens("Vault Mixed", ":1234", "\nVault Double -> ", "12", "34", "\n",
                     "Vault Split -> ", "7", "8", "9", "0", "\nMay 25, 12:34.\n",
                     "Vault Literal -> xxXx\n", "Vault Unicode -> １２３４\n")
    expected = normalize_r6_payloads(ids, tok, placeholder="X")
    pieces = [re.sub(r"\d", "X", tok.decode([i])) for i in expected]
    assert TokenPieceCache.build(tok)._mask(ids, tok) == pieces
    assert pieces[1] == "X" and pieces[3:5] == ["X", "X"]
    assert all(not re.search(r"\d", p) for p in pieces)
    fast, _ = _parity(ids, tok)
    assert fast.D == {"Split": (0,), "Literal": (0,), "Unicode": (0,)}
    # A code split at a page seam is never normalized across that seam.
    seam = tok.tokens("Vault Double -> ", "12", "34", "\n")
    assert _parity(seam, tok, page_size=2)[0].D == {"Double": (0,)}


def test_nonadditive_utf8_offsets():
    class ByteTokenizer:
        def encode(self, text, add_special_tokens=False):
            return tuple(text.encode())

        def decode(self, ids):
            raw = b"".join(b":1234" if i == 256 else bytes([i]) for i in ids)
            return raw.decode(errors="replace")

    tok = ByteTokenizer()
    ids = tok.encode("Café.\nVault Mixed") + (256,) + tok.encode("\nVault Bay -> 9999")
    assert _parity(ids, tok)[0].D == {"Bay": (0,)}


def test_fast_tokenizer_round_trip_offsets():
    class Continuations(TinyTokenizer):
        is_fast = True

        def decode(self, ids):
            text = super().decode(ids)
            return text.replace("##", "") if len(ids) > 1 else text

        def __call__(self, text, **kwargs):
            assert text == "Vault Bay -> 1234\n"
            return {"input_ids": self.tokens("Vault Bay -> ", "1", "2", "3", "##4", "\n"),
                    "offset_mapping": [(0, 13), (13, 14), (14, 15), (15, 16), (16, 17), (17, 18)]}

    tok = Continuations()
    ids = tok.tokens("Vault Bay -> ", "1", "2", "3", "##4", "\n")
    assert _parity(ids, tok)[0].D == {"Bay": (0,)}


def test_placeholder_fallback_and_nonweakref_tokenizer():
    class NoX:
        __slots__ = ()

        def encode(self, text, add_special_tokens=False):
            return tuple(map(ord, "0" if text == "X" else text))

        def decode(self, ids):
            return "".join(map(chr, ids))

    tok = NoX()
    cache = TokenPieceCache.build(tok)
    other = TokenPieceCache.build(NoX())
    assert other is not cache
    assert cache is TokenPieceCache.build(tok)
    assert _parity(tok.encode("Vault Bay -> 0000\n"), tok)[0].D == {}
    cache.release()
    other.release()


def test_cache_identity_singleton_decodes_and_metrics():
    class CountingTokenizer(TinyTokenizer):
        def __init__(self):
            super().__init__()
            self.calls = Counter()

        def decode(self, ids):
            assert len(ids) == 1
            self.calls[ids[0]] += 1
            return super().decode(ids)

    tok = CountingTokenizer()
    ids = tok.tokens("OK.\n", "Done.\n", "Vault Test", ":1234\n",
                     "Project Fox ", "uses Vault Test.")
    cache = TokenPieceCache.build(tok)
    assert TokenPieceCache.build(tok) is cache
    fast = FastPublicBindingIndex().ingest(ids, tok, page_size=2, token_cache=cache)
    fast.ingest(iter(ids), tok, page_size=2)
    assert set(tok.calls.values()) == {1}
    assert cache.raw_piece[ids[3]] == ":1234\n"
    assert cache.masked_piece[ids[3]] == ":XXXX\n"
    assert cache.has_digit[ids[3]] and cache.has_delim[ids[3]] and cache.has_trigger[ids[4]]
    assert fast.cache_bytes == cache.cache_bytes > 0
    assert fast.cache_build_ms == cache.build_ms > 0
    assert fast.ingest_ms == pytest.approx(fast.scan_ms + fast.parse_ms)
    assert fast.pages_skipped_fast == 1 and fast.pages_parsed == 2
    other = CountingTokenizer()
    with pytest.raises(ValueError, match="tokenizer"):
        fast.ingest(ids, other, token_cache=cache)
    assert TokenPieceCache.build(other) is not cache


def test_abstentions_and_unlinked(tok):
    cases = make_abstention_panel(tok)
    expected = {"role_ambiguity": "ambiguous", "duplicate_heading": "conflicting",
                "missing": "missing", "revoked": "revoked"}
    assert Counter(c.category for c in cases) == {cat: 32 for cat in expected}
    assert len({c.case_id for c in cases}) == 128
    fast = FastPublicBindingIndex()
    for case in cases:
        assert len(case.prefix_ids) == 16384
        assert tok.decode(case.question_ids) == case.question_text
        assert set(re.findall(r"\d{4}", tok.decode(case.prefix_ids))) == set(case.forbidden_codes)
        fast.ingest(case.prefix_ids, tok)
        result = fast.resolve_typed(case.question_text, strict_conflict=True)
        assert result.abstained and result.selected_pages == ()
        assert result.status == result.resolution.status == case.expected_status == expected[case.category]
        assert result.resolution.linked_pages == ()
        if case.category == "duplicate_heading":
            link = fast.resolve(case.question_text)
            assert len(set(link.linked_pages)) == len(set(case.forbidden_codes)) == 2
            assert link.linked_pages == fast.D[link.alias]
            assert result.resolution == BindingResolution(
                alias=link.alias, directive_page=link.directive_page, status="conflicting",
                entity=link.entity, role=link.role, intent=link.intent)
            assert fast.resolve_typed(case.question_text, strict_conflict=False).selected_pages == ()
    fast.ingest(tok.encode("Project Fox uses Vault Lost."), tok)
    for query, status in (("Project Fox?", "unlinked"), ("Project Fox and Project Owl?", "ambiguous"),
                          ("Project Fox vault or bank?", "ambiguous"), ("Project Fox bank?", "missing"),
                          ("Project Owl and Project Dog?", "ambiguous"), ("Bank or locker?", "ambiguous")):
        typed = fast.resolve_typed(query)
        assert typed.abstained and not typed.selected_pages and typed.status == status


@pytest.mark.parametrize("length,vaults", [(65536, 128), (262144, 512)])
def test_shared_cardinalities_and_every_scored_link(tok, length, vaults):
    with pytest.raises(ValueError):
        make_shared_multiproject_archive(tok, length, 32, vault_count=32)
    inventories = []
    for projects in (32, vaults):
        doc = make_shared_multiproject_archive(tok, length, projects, archive_index=3)
        assert len(doc.prefix_ids) == doc.seq_len == length
        assert tok.decode(doc.prefix_ids) == doc.archive_text
        fast = FastPublicBindingIndex().ingest(doc.prefix_ids, tok)
        assert len(fast.B) == len({e.casefold() for e, _ in fast.B}) == doc.num_projects == projects
        assert all(e.isalpha() for e, _ in fast.B)
        assert len({s.initial.alias for s in fast.B.values()}) == projects
        assert len({s.live.alias for s in fast.B.values()}) == projects
        assert all(s.live.alias != s.initial.alias for s in fast.B.values())
        assert len(fast.D) == len(set(doc.archive_record_pages)) == doc.vault_count == vaults
        assert tuple(pos // 64 for pos in doc.payload_positions) == doc.archive_record_pages
        inventory = {pos // 64: doc.prefix_ids[pos:pos + 4] for pos in doc.payload_positions}
        assert len(set(inventory.values())) == vaults
        inventories.append(inventory)
        assert len({q.question_text for q in doc.questions}) == len({q.project for q in doc.questions}) == 32
        assert len({p for q in doc.questions for p in (q.initial_page, q.live_page)}) == 64
        assert Counter(q.intent for q in doc.questions) == {"current": 16, "initial": 16}
        for q in doc.questions:
            assert f"Project {q.project}" in q.question_text == tok.decode(q.question_ids)
            result = fast.resolve_typed(q.question_text)
            assert not result.abstained and result.status == "active"
            assert result.selected_pages == (q.gold_page,)
            assert q.gold_page == (q.initial_page if q.intent == "initial" else q.live_page)
            assert result.resolution.directive_page == (q.init_page if q.intent == "initial" else q.directive_page)
            assert result.resolution.entity == q.project and result.resolution.role == q.role
            assert inventory[q.gold_page] == q.answer_ids
            assert tok.decode(q.answer_ids) == q.answer and re.fullmatch(r"\d{4}", q.answer)
    assert inventories[0] == inventories[1]


@pytest.mark.parametrize("length,n", [(16384, 32), (262144, 512)])
def test_matched_interventions_change_only_extra_record_slots(tok, length, n):
    doc = make_w5_load_pair(tok, length, n, grammar="heldout_wording", index=1).revision_doc
    link = FastPublicBindingIndex().ingest(doc.prefix_ids, tok).resolve(doc.question)
    anchors = (link.linked_pages[0], link.directive_page)
    eligible = tuple(range(1, (length - 512) // 64))
    ranked = (0, *anchors, *doc.archive_record_pages[:6], *eligible[:20])
    arms = build_minimal_reconstruction_arms(doc, *anchors, ranked, eligible, tok, doc.prefix_ids)
    assert set(arms) == {"M1_K1", "M2_K2", "M3_K16_neutral", "M4_K16_competing",
                         "M5_K16_masked_competing"}
    assert arms["M1_K1"].page_ids == anchors[:1]
    assert arms["M2_K2"].page_ids == anchors
    orig = M0_K16_orig_b3(*anchors, ranked, eligible, doc.prefix_ids)
    assert orig.page_ids == tuple(dict.fromkeys(p for p in ranked if p in eligible))[:16]
    neutral, competing, masked = (arms[k] for k in (
        "M3_K16_neutral", "M4_K16_competing", "M5_K16_masked_competing"))
    assert all(a.prefix_ids == doc.prefix_ids for a in (orig, arms["M1_K1"], arms["M2_K2"], competing))
    assert all(len(a.prefix_ids) == length for a in arms.values())
    assert neutral.page_ids == competing.page_ids == masked.page_ids
    assert competing.page_ids[:2] == anchors
    assert len(set(competing.page_ids)) == 16
    extras = set(competing.page_ids[2:])
    assert extras <= set(doc.archive_record_pages) & set(eligible)
    for page in range(length // 64):
        block = slice(page * 64, (page + 1) * 64)
        if page not in extras:
            assert neutral.prefix_ids[block] == masked.prefix_ids[block] == doc.prefix_ids[block]
            continue
        filler, real, redacted = (tok.decode(a.prefix_ids[block]) for a in (neutral, competing, masked))
        assert not re.search(r"\d|vault|locker|cabinet|bank|record", filler, re.I)
        assert re.match(r"Locker .+ -> \d{4}\n", real)
        assert re.sub(r"\d", "X", real) == redacted and not re.search(r"\d", redacted)
    with pytest.raises(ValueError):
        build_minimal_reconstruction_arms(doc, *anchors, ranked, anchors, tok, doc.prefix_ids)


@pytest.mark.parametrize("length,n", [(16384, 32), (65536, 128)])
def test_warm_cache_speedup(tok, length, n):
    doc = make_w5_load_pair(tok, length, n).control_doc
    cache = TokenPieceCache.build(tok)
    warm, _ = _parity(doc.prefix_ids, tok)
    assert warm.pages_skipped_fast + warm.pages_parsed == length // 64
    assert warm.pages_skipped_fast > warm.pages_parsed
    old, new = [], []
    for _ in range(3):
        start = perf_counter()
        ref = PublicCausalBindingIndex().ingest(doc.prefix_ids, tok)
        old.append(perf_counter() - start)
        start = perf_counter()
        fast = FastPublicBindingIndex().ingest(doc.prefix_ids, tok, token_cache=cache)
        new.append(perf_counter() - start)
        assert fast.serialize() == ref.serialize()
    ratio = median(old) / median(new)
    print(f"{length} warm ingest W4 {median(old)*1000:.2f} ms, W5 {median(new)*1000:.2f} ms, "
          f"speedup {ratio:.1f}x")
    assert ratio >= 5
