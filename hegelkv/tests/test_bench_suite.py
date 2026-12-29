"""Native benchmark contracts and prefix-only reference readers.

The readers below receive no Targets, metadata, future prompts or route hints.
They deliberately implement the record grammar independently of the sampler.
"""
from dataclasses import fields
from pathlib import Path
import runpy
import subprocess

import pytest
import torch

import hegelkv.bench_suite as bench
from hegelkv.interface import Config, PublicBatch
from hegelkv.testing import make_tiny_config


def _decode(data):
    if len(data) == 4:
        assert all(bench.BYTE <= b < bench.BYTE + 256 for b in data)
        return [b - bench.BYTE for b in data]
    assert len(data) == 8
    hi = [b - bench.NIBBLE for b in data[::2]]
    lo = [b - bench.NIBBLE - 16 for b in data[1::2]]
    assert all(0 <= x < 16 for x in hi + lo)
    return [16 * h + l for h, l in zip(hi, lo)]


def _records(t):
    for i, token in enumerate(t):
        if token == bench.REC_OPEN:
            yield t[i + 1:t.index(bench.REC_CLOSE, i)]


def _lookup(t, key):
    if bench.MOD_A in t:
        start = t.index(bench.MOD_A) + 1
        sep = t.index(bench.SEP, start)
        if key == t[start:sep]:
            key = t[sep + 1:t.index(bench.BIND_CLOSE, sep)]
    (record,) = [r for r in _records(t) if r[:len(key)] == key]
    kind, *data = record[len(key):]
    if kind == bench.DETAIL:
        return _decode(data)
    assert kind == bench.MACRO and len(data) == 1
    return [data[0] - bench.VALUE]


def _churn(t, key):
    facts = {}
    observations = []
    for record in _records(t):
        name, *data = record
        facts[name] = _decode(data[1:]) if data[0] == bench.DETAIL else [data[0] - bench.VALUE]
    for i, token in enumerate(t):
        if token in (bench.BIND_OPEN, bench.REINSTATE):
            active = t[i + 1]
        elif token == bench.MOD_A:
            facts[t[i + 1]] = [t[i + 2] - bench.VALUE]
        elif token == bench.OBSERVE:
            observations.append(t[i + 1:i + 3])
            if len(observations) >= 3 and observations[-3:] == [observations[-1]] * 3:
                facts[t[i + 1]] = [t[i + 2] - bench.VALUE]
    return facts[active if key == [bench.DETAIL] else key[0]]


def _fit(t, source, recipient):
    (i,) = [i for i, token in enumerate(t) if token == bench.BIND_OPEN
            and t[i + 1:i + 3] == [source, recipient]]
    residual = torch.tensor(t[i + 3:i + 7]) - bench.VALUE - 30
    assert residual.abs().max() <= 1
    pairs = torch.tensor(t[i + 7:t.index(bench.BIND_CLOSE, i)]).reshape(7, 9)
    x = pairs[:, :4] - bench.VALUE - 30
    y = pairs[:, 5:] - bench.VALUE - 30
    train = pairs[:, 4] == bench.SEP
    assert train.sum() == 5 and (pairs[~train, 4] == bench.CALIBRATE).all()
    assert len(x.unique(dim=0)) == 7
    design = torch.cat([x, torch.ones((7, 1), dtype=torch.long)], dim=1)
    coef = torch.linalg.solve(design[train].double(), y[train].double()).round().long()
    assert torch.equal(design @ coef, y)  # includes both disjoint calibration anchors
    matrix = coef[:4]
    assert (matrix.count_nonzero(dim=0) == 1).all() and (matrix.count_nonzero(dim=1) == 1).all()
    assert matrix.abs().max() <= 2 and coef[4].abs().max() <= 1
    return matrix, coef[4], residual, x


def _wormhole(t, key):
    first = next(i for i, v in enumerate(t) if v in (bench.LIVE_REF, bench.COPY_SNAP))
    mode_b, b, a, mode_e, e, donor = t[first:first + 6]
    assert donor == b and len({a, b, e}) == 3
    vectors = {r[0]: torch.tensor(r[-4:]) - bench.VALUE - 30 for r in _records(t)}
    old = vectors[a]
    assert old.abs().max() <= 2
    ab, tb, rb, support_b = _fit(t, a, b)
    be, te, re, support_e = _fit(t, b, e)
    initial_b = old @ ab + tb + rb
    source = old.clone()
    for i in range(first, len(t)):
        if t[i] == bench.LOCAL:
            assert t[i + 1] == b
            rb[t[i + 2] - bench.REL] = t[i + 3] - bench.VALUE - 30
        elif t[i] == bench.BIND_OPEN:
            assert t[i + 2] == a
            source[t[i + 3] - bench.REL] = t[i + 4] - bench.VALUE - 30
    assert source.abs().max() <= 2
    assert (support_b != source).any(dim=1).all()
    vectors[b] = (source if mode_b == bench.LIVE_REF else old) @ ab + tb + rb
    assert (support_e != vectors[b]).any(dim=1).all()
    vectors[e] = (vectors[b] if mode_e == bench.LIVE_REF else initial_b) @ be + te + re
    assert vectors[b].abs().max() <= 6 and vectors[e].abs().max() <= 14
    # The proposed third hop repeats an input with contradictory readings.
    (f,) = [r[0] for r in _records(t) if len(r) == 6 and r[1] == a]
    (i,) = [i for i in range(first) if t[i:i + 3] == [bench.BIND_OPEN, e, f]]
    assert t[i + 4] == t[i + 7] and t[i + 6] != t[i + 9]
    return [int(vectors[key[0]][key[1] - bench.REL]) + 30]


def _goals(t, key, goal):
    facts = {r[2]: r[3:] for r in _records(t) if r[:2] == key}
    if goal == 0:
        return _decode(facts[bench.DETAIL])
    delta = 0
    for i, token in enumerate(t):
        if t[i + 1:i + 3] != key or (i and t[i - 1] == bench.MOD_B):
            continue
        if token == bench.BIND_OPEN:
            facts[t[i + 3]] = [t[i + 4]]
        if token == bench.EXCEP_OPEN:
            delta = 0 if t[i + 3] == bench.REVOKED else t[i + 3] - bench.VALUE
    base = sum(facts[k][0] - bench.VALUE for k in (bench.BASE, bench.SHARED))
    if goal == 1:
        return [base % 64]
    return [((base + delta) % 32) | (32 if delta else 0)]


def _replay(regime, tokens, cut, goal):
    t = tokens[:cut].tolist()
    assert t[-1] == bench.QUERY_CLOSE
    start = len(t) - t[::-1].index(bench.QUERY_OPEN)
    key = t[start:-1]
    assert key and all(v < bench.VALUE for v in key)
    if regime == "r5":
        return _goals(t, key, goal)
    reader = {"r1": _lookup, "r2": _churn, "r3": _wormhole, "r4": _lookup}[regime]
    return reader(t, key)


@pytest.mark.parametrize("regime", bench.REGIMES)
@pytest.mark.parametrize("length,vocab", [(256, 256), (1024, 512)])
def test_contract_and_prefix_only_replay(regime, length, vocab):
    cfg = make_tiny_config(vocab_size=vocab, n_classes=256)
    batch = bench.sample_batch(regime, batch_pairs=2, seq_len=length, cfg=cfg, seed=41)
    p, t = batch.public, batch.targets
    p.check_shapes()
    assert type(p) is PublicBatch and p.frozen is None
    assert set(vars(p)) == {f.name for f in fields(PublicBatch)}
    assert not set(vars(t)).intersection(vars(p))
    assert not set(t.meta).intersection(vars(p))
    assert t.regime == regime and p.tokens.shape == (4, length)
    assert p.tokens.min() >= 0 and p.tokens.max() < vocab
    assert p.valid.all() and (p.cut.diff(dim=1) >= 0).all()
    assert (p.archive_end[:, None] <= p.cut).all() and (p.cut <= length).all()
    assert (p.tokens.gather(1, p.cut - 1) == bench.QUERY_CLOSE).all()
    n, q = p.cut.shape
    assert t.answers.shape == t.slot_mask.shape == (n, q, cfg.n_slots)
    assert t.slice_id.shape == t.gold_pages.shape == t.is_public.shape == (n, q)
    assert t.accept_spans.shape == (n, q, 1, 2)
    assert t.event_labels.shape == (n, length)
    assert all(v.dtype == torch.int64 for v in (p.tokens, p.cut, t.answers, t.gold_pages,
                                                t.slice_id, t.accept_spans))
    assert t.is_public.dtype == t.slot_mask.dtype == torch.bool
    assert t.event_labels.dtype == p.preference.dtype == p.budget.dtype == torch.float32
    assert ((t.event_labels == 0) | (t.event_labels == 1)).all()
    assert torch.equal(t.slot_mask, t.answers != -100)
    assert (t.slot_mask.sum(-1) == torch.where(t.is_public, 1, 4)).all()
    assert (t.answers[t.slot_mask] >= 0).all() and (t.answers < 256).all()
    assert (t.answers[..., 0][t.is_public] < (61 if regime == "r3" else 64)).all()
    assert (t.gold_pages[t.is_public] == -1).all() and (t.accept_spans[t.is_public] == -1).all()
    assert set(t.slice_id.flatten().tolist()) <= set(range(len(t.meta["slice_names"])))

    for i in range(0, n, 2):
        fork = int(t.meta["fork_pos"][i])
        assert 0 < p.archive_end[i] <= fork < length
        assert t.meta["scene_ids"][i] == t.meta["scene_ids"][i + 1]
        assert torch.equal(p.tokens[i, :fork], p.tokens[i + 1, :fork])
        assert p.tokens[i, fork] != p.tokens[i + 1, fork]
        assert torch.equal(t.event_labels[i, :fork], t.event_labels[i + 1, :fork])
        for name, value in vars(p).items():
            if name != "tokens" and value is not None:
                assert torch.equal(value[i], value[i + 1])
        before = p.cut[i] <= fork
        assert torch.equal(t.answers[i, before], t.answers[i + 1, before])

    for i in range(n):
        for j, cut in enumerate(p.cut[i].tolist()):
            changed = p.tokens[i].clone()
            changed[cut:] = (changed[cut:] + 1) % vocab  # includes any unfinished page
            assert torch.equal(changed[:cut], p.tokens[i, :cut])
            expected = t.answers[i, j, t.slot_mask[i, j]].tolist()
            assert _replay(regime, changed, cut, int(p.goal_id[i, j])) == expected
            if not t.is_public[i, j]:
                start, end = t.accept_spans[i, j, 0].tolist()
                assert 0 <= start < end <= p.archive_end[i]
                assert start // cfg.page == (end - 1) // cfg.page == t.gold_pages[i, j]
                assert (start // cfg.page + 1) * cfg.page <= cut
                assert _decode(changed[start:end].tolist()) == expected


def test_long_contexts_and_fourfold_leaf_scaling():
    for regime in bench.REGIMES:
        batches = [bench.sample_batch(regime, batch_pairs=1, seq_len=length, cfg=Config(), seed=9)
                   for length in (4096, 16384)]
        for batch in batches:
            p, t = batch.public, batch.targets
            p.check_shapes()
            assert p.tokens.shape[0] == 2 and (p.cut <= p.tokens.shape[1]).all()
            if regime == "r1":
                spans = t.meta["dense_spans"][0]
                fraction = (spans[:, 1] - spans[:, 0]).sum() / p.archive_end[0]
                assert .14 <= fraction <= .16
                for i in (0, 1):
                    assert sorted(t.slice_id[i].tolist()) == list(range(4))
                    assert torch.equal(t.is_public[i], t.slice_id[i] % 2 == 0)
                    for sid in (1, 3):
                        pos = t.accept_spans[i, t.slice_id[i] == sid, 0, 0]
                        assert ((spans[:, 0] <= pos) & (pos < spans[:, 1])).any() == (sid == 3)
            if regime == "r2":
                assert (t.meta["churn_count"] == 200).all()
            if regime == "r3":
                assert (t.meta["branch_pos"][:, -1] > .9 * p.tokens.shape[1]).all()
            if regime == "r4":
                assert torch.equal(t.is_public, t.slice_id != 2)
                assert (p.tokens == bench.DETAIL).sum(1).equal(t.meta["leaf_count"])
        if regime == "r4":
            assert (4 * batches[0].targets.meta["leaf_count"] == batches[1].targets.meta["leaf_count"]).all()


@pytest.mark.parametrize("regime", ["r1", "r2", "r4", "r5"])
@pytest.mark.parametrize("vocab,page", [(256, 8), (256, 30), (512, 64), (512, 128)])
def test_payload_permutation_leaves_redacted_inputs_and_routing_unchanged(monkeypatch, regime, vocab, page):
    cfg = Config(vocab_size=vocab, page=page)
    kwargs = dict(batch_pairs=4, seq_len=256, cfg=cfg, seed=23)
    original = bench.sample_batch(regime, **kwargs)
    draw = bench._bytes
    monkeypatch.setattr(bench, "_bytes", lambda rng: tuple(255 - b for b in draw(rng)))
    permuted = bench.sample_batch(regime, **kwargs)
    p, t = original.public, original.targets
    pp, tt = permuted.public, permuted.targets
    mask = bench.payload_mask(p.tokens)
    assert mask.any() and torch.equal(mask, bench.payload_mask(pp.tokens))
    assert torch.equal(p.tokens.masked_fill(mask, bench.PAD), pp.tokens.masked_fill(mask, bench.PAD))
    for name, value in vars(p).items():
        if name != "tokens" and value is not None:
            assert torch.equal(value, getattr(pp, name))
    assert torch.equal(t.answers[t.is_public], tt.answers[t.is_public])
    assert torch.equal(255 - t.answers[~t.is_public], tt.answers[~t.is_public])
    for name in ("gold_pages", "accept_spans", "slice_id", "event_labels", "slot_mask", "is_public"):
        assert torch.equal(getattr(t, name), getattr(tt, name))
    for i, j in (~tt.is_public).nonzero().tolist():
        start, end = tt.accept_spans[i, j, 0].tolist()
        assert (tt.gold_pages[i, j] + 1) * page <= pp.cut[i, j]
        assert _decode(pp.tokens[i, start:end].tolist()) == tt.answers[i, j].tolist()


def test_r2_exclusive_double_flip_reinstatement_and_matched_spikes():
    batch = bench.sample_batch("r2", batch_pairs=12, seq_len=256, cfg=Config(), seed=17)
    p, t = batch.public, batch.targets
    assert t.meta["slice_names"] == ("reinstatement", "aba_and_abc", "quoted_vs_binding",
                                     "sustained_vs_isolated")
    foils = set()
    for i in range(len(p.tokens)):
        tokens = p.tokens[i]
        events = t.event_labels[i]
        cuts = p.cut[i].tolist()
        # The restored field still lives in the original archive. The common
        # value is the later edit, so rolling back a full snapshot fails.
        restore = cuts[0] - 6
        assert tokens[restore] == bench.REINSTATE and events[restore + 2] == 1
        assert not bench.payload_mask(tokens[p.archive_end[i]:]).any()
        old, new = (tokens[:restore] == bench.SHARED).nonzero().flatten().tolist()
        assert tokens[old + 1] != tokens[new + 1]
        assert tokens[new + 1] == bench.VALUE + t.answers[i, 1, 0]
        assert events[new + 1] == 1 and events[old + 1] == 0
        assert t.answers[i, 0].tolist() == _replay("r2", tokens, cuts[0], 0)

        mask = t.slice_id[i] == 1
        a, b, c = t.answers[i, mask, 0].tolist()
        assert a != b and b != c and (a == c) == (i % 2 == 0)
        before, between, after = p.cut[i, mask].tolist()
        assert between == before + 6 and after == between + 6
        assert (before - 3) // 16 == (after - 1) // 16
        assert tokens[before] == tokens[between] == bench.MOD_A
        assert events[before + 2] == events[between + 2] == 1
        assert events[before - 1] == events[between - 1] == events[after - 1] == 0
        assert torch.equal(tokens[after + 1:after + 6], p.tokens[i ^ 1, after + 1:after + 6])
        assert bool(events[after + 2]) == bool(t.meta["binding"][i])
        if not t.meta["binding"][i]:
            foils.add(int(tokens[after]))
        obs = cuts[5]
        assert tokens[obs:obs + 9:3].tolist() == [bench.OBSERVE] * 3
        assert events[obs:obs + 9].sum() == int(t.meta["sustained"][i])
        assert bool(events[obs + 8]) == bool(t.meta["sustained"][i])
        assert tokens[obs + 8] == p.tokens[i ^ 1, obs + 8]
        assert t.answers[i, 6, 0] != t.answers[i ^ 1, 6, 0]
        assert (tokens[cuts[6]:cuts[7] - 3] < bench.ENTITY).all()
        assert cuts[7] > cuts[6] + 3 and torch.equal(t.answers[i, 6], t.answers[i, 7])
        assert torch.equal(t.answers[i, -2:], t.answers[i ^ 1, -2:])
    assert foils == {bench.MOD_B, bench.HYPOTHETICAL, bench.REJECTED}


@pytest.mark.parametrize("split", ["test", "ood"])
def test_r3_disjoint_combinations_balanced_links_and_crossed_edits(split):
    cfg = Config(n_slots=1, n_classes=61)
    kwargs = dict(batch_pairs=32, seq_len=256, cfg=cfg, seed=101)
    train = bench.sample_batch("r3", **kwargs)
    batch = bench.sample_batch("r3", **kwargs, split=split)
    p, t = batch.public, batch.targets
    assert set(train.targets.meta["ood_combos"]).isdisjoint(t.meta["ood_combos"])
    assert set(train.targets.meta["scene_ids"].tolist()).isdisjoint(t.meta["scene_ids"].tolist())
    assert t.is_public.all() and t.slot_mask.all()
    assert 0 <= t.answers.min() <= t.answers.max() <= 60
    assert (t.meta["edge_live"][::2] != t.meta["edge_live"][1::2]).all()
    assert (t.meta["edge_live"].all(1)).any()
    assert (t.meta["scale"] < 0).any()
    assert t.meta["crossed_sl"].shape == (*p.cut.shape, 2)
    for i in range(len(p.tokens)):
        for sid in range(4):
            mask = t.slice_id[i] == sid
            sl = t.meta["crossed_sl"][i, mask].tolist()
            values = t.answers[i, mask, 0].tolist()
            assert values[0] == t.answers[i ^ 1, mask, 0][0]
            if sid >= 2:
                assert sl == [[0, 0], [1, 0]] and values[0] == values[1]
                continue
            assert sl == [[0, 0], [0, 1], [1, 0], [1, 1]]
            v00, v01, v10, v11 = values
            assert v11 - v10 - v01 + v00 == 0
            assert (t.meta["live_vs_copy"][i, mask] == (v10 != v00)).all()
            assert (v01 != v00) == (sid == 0 or bool(t.meta["edge_live"][i, 1]))
        source = int(t.meta["branch_pos"][i, -1])
        assert p.tokens[i, source] == bench.BIND_OPEN and t.event_labels[i, source + 5] == 1
        assert not t.event_labels[i, :p.archive_end[i]].any()


def test_r5_budget_preference_and_selective_warm_revision():
    train = bench.sample_batch("r5", batch_pairs=4, seq_len=256, cfg=Config(), seed=2)
    test = bench.sample_batch("r5", batch_pairs=7, seq_len=256, cfg=Config(), seed=2, split="test")
    p, t = train.public, train.targets
    assert t.meta["slice_names"] == ("exception_only", "base_premise", "empty_to_first_exception",
                                     "delete_last")
    assert set(t.slice_id[::2, 0].tolist()) == set(range(4))
    assert (p.group_id == 0).all() and p.budget.shape == (8, 1, 2)
    assert p.budget.isfinite().all() and (p.budget > 0).all()
    assert (p.budget[..., 0] < 3).all() and (p.budget[..., 1] < 3 * Config().page).all()
    for public in (p, test.public):
        assert (public.goal_id == torch.tensor([0, 1, 2, 0, 1, 2])).all()
        assert (public.cut[:, :3] == public.cut[:, :1]).all()
        assert (public.cut[:, 3:] == public.cut[:, 3:4]).all()
        assert (public.cut[:, 2] < public.cut[:, 3]).all()
        assert (public.preference == public.preference[:, :1]).all()
        torch.testing.assert_close(public.preference.sum(-1), torch.ones_like(public.cut).float())
    prefs = p.preference[::2, 0]
    assert (prefs.max(dim=1).values == 1).sum() == 3 and (prefs == 1/3).all(1).sum() == 1
    assert len(prefs.unique(dim=0)) == 4
    assert len(test.public.preference[:, 0].unique(dim=0)) == 7
    for i in range(0, 8, 2):
        old = t.answers[i, :3]
        new = t.answers[i + 1, 3:]
        sid = int(t.slice_id[i, 0])
        assert torch.equal(old, t.answers[i, 3:]) and torch.equal(old, t.answers[i + 1, :3])
        assert torch.equal(old[0], new[0]) and (old[1, 0] != new[1, 0]) == (sid == 1)
        assert old[2, 0] != new[2, 0]
        assert (old[2, 0] < 32) == (sid == 2)
        assert (new[2, 0] < 32) == (sid == 3)
        assert t.event_labels[i].sum() == 0
        assert t.event_labels[i + 1, p.cut[i, 2]:p.cut[i, 3]].sum() == 1


@pytest.mark.parametrize("regime", bench.REGIMES)
def test_deterministic_and_no_shared_storage(regime):
    args = dict(batch_pairs=2, seq_len=257, cfg=Config(), seed=72)
    state = torch.random.get_rng_state()
    first = bench.sample_batch(regime, **args)
    second = bench.sample_batch(regime, **args)
    assert torch.equal(torch.random.get_rng_state(), state)
    for name in ("public", "targets"):
        for key, value in vars(getattr(first, name)).items():
            if isinstance(value, torch.Tensor):
                assert torch.equal(value, getattr(getattr(second, name), key))
    first.targets.answers.fill_(0)
    first.targets.event_labels.fill_(1)
    first.targets.gold_pages.fill_(0)
    first.targets.slice_id.fill_(0)
    for key, value in vars(first.public).items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(value, getattr(second.public, key))


def _wave25_ops():
    # The read-only attachment can live in the main checkout of a linked worktree.
    root = Path(__file__).resolve().parents[2]
    ops = Path("workflow/01_v3_hegel_kv/attachments_turn2/MEIS_v3_Wave25_ops.py")
    if not (root / ops).is_file() and (root / ".git").is_file():
        common = subprocess.check_output(["git", "rev-parse", "--git-common-dir"],
                                         cwd=root, text=True).strip()
        root = (root / common).parent
    return runpy.run_path(str(root / ops)) if (root / ops).is_file() else None


def _compact_observations(t):
    """Read a crossed episode in order, saving the current state at each prompt."""
    def decode(values):
        return [v - bench.VALUE - 30 for v in values]

    first = next(i for i, v in enumerate(t) if v in (bench.LIVE_REF, bench.COPY_SNAP))
    mb, b, a, me, e, donor = t[first:first + 6]
    assert donor == b and me in (bench.LIVE_REF, bench.COPY_SNAP)
    records = {r[0]: r[1:] for r in _records(t[:first])}
    (f,) = [k for k, v in records.items() if v[0] == a]
    (d,) = records.keys() - {a, f}
    assert records[a][4] == bench.CALIBRATE
    x, steps = decode(records[a][:4]), decode(records[a][5:])
    assert max(map(abs, x)) <= 2 and sorted(steps) == [1, 3, 5, 7]
    controls = [decode(records[k][-4:]) for k in (d, f)]
    edges, witnesses = {}, {}
    for i in range(0, first, 16):
        page = t[i:i + 16]
        if page[0] == bench.BIND_OPEN:
            assert page[-1] == bench.BIND_CLOSE
            edges[tuple(page[1:3])] = decode(page[3:15])
        elif page[0] == bench.CALIBRATE:
            for j in (1, 7):
                witnesses[tuple(page[j:j + 2])] = decode(page[j + 2:j + 6])

    links = [(a, b), (b, e), (e, f), (f, a)]
    source, residual = x.copy(), edges[a, b][:4]
    states, prompts = {}, []
    for i in range(first + 6, len(t)):
        if t[i] == bench.LOCAL:
            assert t[i + 1] == b
            residual[t[i + 2] - bench.REL] = t[i + 3] - bench.VALUE - 30
        elif t[i] == bench.BIND_OPEN:
            assert t[i + 2] == a
            source[t[i + 3] - bench.REL] = t[i + 4] - bench.VALUE - 30
        elif t[i] == bench.QUERY_OPEN:
            world = 2 * (source != x) + (residual != edges[a, b][:4])
            state = source + residual
            assert states.setdefault(world, state) == state
            prompts.append((world, (b, e, d, f).index(t[i + 1]), t[i + 2] - bench.REL))
    assert list(states) == [0, 1, 2, 3]
    assert sorted((w, k) for w, k, _ in prompts) == [
        (w, k) for w in range(4) for k in range(2 if w % 2 else 4)]
    return (x, steps, [edges[k] for k in links], [witnesses[k] for k in links],
            (mb, me), controls, list(states.values()), prompts)


def test_compact_r3_identifiable_from_tokens_in_all_four_worlds():
    batch = bench.sample_batch("r3", variant="compact", split="ood", batch_pairs=256,
                               seq_len=512, cfg=Config(page=16), seed=101)
    observations = map(_compact_observations, batch.public.tokens.tolist())
    x, d, records, witness, modes, controls, states, prompts = map(torch.tensor, zip(*observations))
    residual, y0, y1 = records.chunk(3, -1)
    assert y0.abs().max() <= 15 and y1.abs().max() <= 29
    # Independent exact fit also exercises standalone checkouts without attachments.
    diff = y1 - y0
    scale = diff.sign() * (2 - diff.abs() % 2)
    matches = diff[..., None] == scale[..., None] * d[:, None, None, :]
    assert (matches.sum(-1) == 1).all() and (matches.sum(-2) == 1).all()
    matrix = (matches * scale[..., None]).float()
    bias = (y0 - 7 * scale).float()
    assert bias.abs().max() <= 1 and residual.abs().max() <= 1
    valid = (bias - 7 * matrix.sum(-1) == witness).all(-1)
    assert valid[:, :2].all() and not valid[:, 2:].any()
    ops = _wave25_ops()
    if ops:
        fit, offset, _ = ops["fit_compact"](d.repeat_interleave(records.size(1), 0), y0.flatten(0, 1),
                                           y1.flatten(0, 1))
        torch.testing.assert_close(fit.round(), matrix.flatten(0, 1))
        torch.testing.assert_close(offset.round(), bias.flatten(0, 1))
        matrix, bias = fit.reshape_as(matrix), offset.reshape_as(bias)

    def apply(link, vector):
        return (matrix[:, link] @ vector.float().unsqueeze(-1)).squeeze(-1) + bias[:, link]

    b0 = apply(0, x) + residual[:, 0]
    e0 = apply(1, b0) + residual[:, 1]
    live_b, live_e = (modes == bench.LIVE_REF).unbind(-1)
    worlds = []
    for state in states.unbind(1):
        source, local = state.chunk(2, -1)
        if ops:
            b, e = ops["revise_chain"](x.float(), source.float(), b0, e0, matrix[:, 0],
                                       matrix[:, 1], local - residual[:, 0], live_b, live_e)
        else:
            b = apply(0, torch.where(live_b[:, None], source, x)) + local
            e = apply(1, torch.where(live_e[:, None], b, b0)) + residual[:, 1]
        worlds.append(torch.stack((b, e, *controls.unbind(1)), dim=1))
    world, name, role = prompts.unbind(-1)
    values = torch.stack(worlds, dim=1)[torch.arange(len(x))[:, None], world, name, role]
    assert values.shape == (512, 12)
    assert torch.equal(values.round().long() + 30, batch.targets.answers[..., 0])


@pytest.mark.parametrize("regime,variant,width", [("r3", "compact", 4), ("r5", "packed", 3)])
def test_public_evidence_and_target_isolation(regime, variant, width):
    batch = bench.sample_batch(regime, variant=variant, batch_pairs=4, seq_len=256,
                               cfg=Config(), seed=51)
    p, t = batch.public, batch.targets
    p.check_shapes()
    scalar = p.goal_id != 0 if regime == "r5" else torch.ones_like(p.valid)
    assert torch.equal(t.is_public, scalar)
    assert torch.equal(t.slot_mask.sum(-1), torch.where(scalar, 1, 4))
    assert (t.gold_pages[scalar] == -1).all() and (t.gold_pages[~scalar] >= 0).all()
    spans, required = t.meta["role_spans"], t.meta["role_required"]
    assert spans.shape == t.accept_spans.shape == (*p.cut.shape, width, 2)
    assert required.shape == (*p.cut.shape, width) and required.dtype == torch.bool
    assert (spans[~required] == -1).all() and required.any(-1).all()
    start, end = spans.unbind(-1)
    assert ((start[required] >= 0) & (end[required] > start[required])).all()
    assert (end <= p.archive_end[:, None, None]).all()
    assert (p.archive_end[:, None] <= p.cut).all()
    accepted = t.accept_spans[scalar]
    present = accepted[..., 0] >= 0
    assert present[:, 0].all() and torch.equal(present.sum(-1), required[scalar].sum(-1))
    assert torch.equal(accepted[present], spans[scalar][required[scalar]])
    assert (accepted[~present] == -1).all()

    assert type(p) is PublicBatch and p.frozen is None
    assert set(vars(p)) == {f.name for f in fields(PublicBatch)}
    assert set(vars(p)).isdisjoint(set(vars(t)) | set(t.meta))
    public_storage = {v.untyped_storage().data_ptr() for v in vars(p).values() if torch.is_tensor(v)}
    for value in (*vars(t).values(), *t.meta.values()):
        if torch.is_tensor(value):
            assert value.untyped_storage().data_ptr() not in public_storage


@pytest.mark.parametrize("regime", bench.REGIMES)
def test_dev_scene_namespace(regime):
    args = dict(batch_pairs=7, seq_len=256, cfg=Config(), seed=101)
    dev = bench.sample_batch(regime, split="dev", **args)
    ids = set(dev.targets.meta["scene_ids"].tolist())
    assert len(ids) == 7
    for split in ("train", "test", "ood"):
        other = bench.sample_batch(regime, split=split, **args)
        assert ids.isdisjoint(other.targets.meta["scene_ids"].tolist())
    if regime == "r5":
        assert len(dev.public.preference[:, 0].unique(dim=0)) == 7


def test_compact_combinations_partition_by_physical_rank_across_seeds():
    combos = {}
    for seed, split in enumerate(("train", "dev", "test", "ood")):
        batch = bench.sample_batch("r3", variant="compact", split=split, seed=seed,
                                   batch_pairs=256, seq_len=256, cfg=Config())
        meta = batch.targets.meta
        ranks = meta["branch_pos"][:, :5].argsort().argsort()
        assert torch.equal(ranks[:, 1:3], meta["pos"])
        combos[split] = set(meta["ood_combos"])
        for perm, scale, rank in combos[split]:
            bucket = rank + sum((i + 1) * (p + 2 * s) for i, (p, s) in enumerate(zip(perm, scale)))
            assert (bucket % 5 == 0) == (split != "train")
    evaluation = combos["test"] | combos["ood"]
    assert combos["train"].isdisjoint(combos["dev"] | evaluation)
    assert combos["dev"].isdisjoint(evaluation)


@pytest.mark.parametrize("phase,names,q", [
    ("direct", {"A", "D", "F"}, 6),
    ("one_hop", {"B", "D", "F"}, 8),
    ("crossed", {"B", "E", "D", "F"}, 12),
])
def test_compact_curriculum_causality_and_roles(phase, names, q):
    args = dict(batch_pairs=12, seq_len=257, cfg=Config(n_slots=1, n_classes=61), seed=13)
    batch = bench.sample_batch("r3", variant="compact", curriculum_phase=phase, **args)
    p, t = batch.public, batch.targets
    p.check_shapes()
    assert p.cut.shape == (24, q) and t.answers.shape == (24, q, 1)
    assert (p.cut.diff(dim=1) > 0).all() and (p.tokens.gather(1, p.cut - 1) == bench.QUERY_CLOSE).all()
    assert torch.isfinite(t.answers).all() and 0 <= t.answers.min() <= t.answers.max() < 61
    assert t.meta["crossed_sl"].shape == (24, q, 2)
    assert t.meta["live_vs_copy"].shape == p.cut.shape
    assert t.meta["edge_live"].shape == (24, 2)
    assert t.meta["branch_pos"].shape == (24, 6)
    if phase == "crossed":
        default = bench.sample_batch("r3", variant="compact", **args)
        assert torch.equal(default.public.tokens, p.tokens)
        assert torch.equal(default.targets.answers, t.answers)
        assert len(t.meta["edge_live"].unique(dim=0)) == 4
    masks = torch.tensor([[1, 1, 0, 1], [1, 1, 1, 1], [0, 0, 0, 1],
                          [0, 0, 0, 1], [1, 0, 0, 0]], dtype=torch.bool)
    assert torch.equal(t.meta["role_required"], masks[t.slice_id])
    lo, hi = t.meta["role_spans"][t.meta["role_required"]].unbind(-1)
    assert (lo % 16 == 0).all() and (hi == lo + 16).all()
    for i, tokens in enumerate(p.tokens):
        fork = int(t.meta["fork_pos"][i])
        assert torch.equal(tokens[:fork], p.tokens[i ^ 1, :fork])
        assert torch.equal(t.answers[i, p.cut[i] <= fork], t.answers[i ^ 1, p.cut[i] <= fork])
        assert {t.meta["slice_names"][sid] for sid in t.slice_id[i].tolist()} == names
        a, b, e = t.meta["branch_ids"][i, :3].tolist()
        for role in range(3):
            needed = t.meta["role_required"][i, :, role]
            assert (t.meta["role_spans"][i, needed, role, 0] == t.meta["branch_pos"][i, role]).all()
        for sid in t.slice_id[i].unique().tolist():
            mask = t.slice_id[i] == sid
            values = t.answers[i, mask, 0].tolist()
            worlds = t.meta["crossed_sl"][i, mask].tolist()
            if sid in (2, 3):
                assert values[0] == values[1]
                assert (t.meta["role_spans"][i, mask, 3, 0] == t.meta["branch_pos"][i, sid + 1]).all()
            elif sid == 4:
                assert worlds == [[0, 0], [0, 1]]
                (edit,) = (tokens == bench.LOCAL).nonzero().flatten().tolist()
                assert p.cut[i, mask][0] <= edit < p.cut[i, mask][1]
                assert values[0] != values[1] == int(tokens[edit + 3]) - bench.VALUE
            else:
                (witness,) = t.meta["role_spans"][i, mask, 3, 0].unique().tolist()
                assert tokens[witness:witness + 3].tolist() == [bench.CALIBRATE, a, b]
                assert tokens[witness + 7:witness + 9].tolist() == [b, e]
                assert worlds == [[0, 0], [0, 1], [1, 0], [1, 1]]
                v00, v01, v10, v11 = values
                assert v11 - v10 == v01 - v00
                assert (v01 != v00) == (sid == 0 or bool(t.meta["edge_live"][i, 1]))
                assert (t.meta["live_vs_copy"][i, mask] == (v10 != v00)).all()
                pos = int(t.meta["branch_pos"][i, -1])
                assert p.cut[i, mask][1] <= pos < p.cut[i, mask][2]
                assert tokens[pos] == bench.BIND_OPEN and t.event_labels[i, pos + 5] == 1


@pytest.mark.parametrize("vocab", [256, 512])
def test_packed_r5_three_pages_override_and_warm_edits(vocab):
    cfg = Config(vocab_size=vocab, page=16, top_pages=2)
    batch = bench.sample_batch("r5", variant="packed", batch_pairs=8, seq_len=256, cfg=cfg, seed=7)
    p, t = batch.public, batch.targets
    assert (p.goal_id == torch.tensor([0, 1, 2] * 2)).all()
    assert (p.budget == torch.tensor([2, 32])).all() and (p.group_id == 0).all()
    assert set(t.slice_id[:, 0].tolist()) == set(range(4))
    pages = t.meta["r5_page_roles"]
    assert pages.shape == (16, 3) and (pages.sort(-1).values.diff(dim=-1) > 0).all()
    required = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 1, 1]], dtype=torch.bool)[p.goal_id]
    assert torch.equal(t.meta["role_required"], required)
    spans = torch.stack((16 * pages, 16 * (pages + 1)), dim=-1)
    assert torch.equal(t.meta["role_spans"], spans[:, None].masked_fill(~required[..., None], -1))
    assert torch.equal(t.gold_pages[:, ::3], pages[:, :1].expand(-1, 2))

    for i, tokens in enumerate(p.tokens):
        sid = int(t.slice_id[i, 0])
        cold, warm = p.cut[i, ::3].tolist()
        key = tokens[cold - 3:cold - 1].tolist()
        assert key == tokens[warm - 3:warm - 1].tolist()
        archive = tokens[:p.archive_end[i]].view(-1, 16)
        detail, base, override = archive[pages[i]].tolist()
        assert detail[:4] == [bench.REC_OPEN, *key, bench.DETAIL]
        assert base[:8] == [bench.REC_OPEN, *key, bench.BASE, base[4],
                            bench.SHARED, base[6], bench.REC_CLOSE]
        assert override[:5] == [bench.EXCEP_OPEN, *key, override[3], bench.EXCEP_CLOSE]
        assert (override[3] == bench.REVOKED) == (sid == 2)
        assert ((archive[:, 1] == key[0]) & (archive[:, 2] != key[1])).any()
        start, end = t.accept_spans[i, 0, 0].tolist()
        assert start == 16 * pages[i, 0] + 4 and (end - 1) // 16 == pages[i, 0]
        assert _decode(tokens[start:end].tolist()) == t.answers[i, 0].tolist() == t.answers[i, 3].tolist()

        facts = {bench.BASE: base[4] - bench.VALUE, bench.SHARED: base[6] - bench.VALUE}
        delta = 0 if override[3] == bench.REVOKED else override[3] - bench.VALUE
        edit = tokens[cold:warm - 4].tolist()
        active = bench.MOD_A in edit
        assert active == bool(i % 2)
        for j in (0, 3):
            if j and active:
                pos = edit.index(bench.MOD_A) + 1
                assert edit[pos + 1:pos + 3] == key
                if sid == 1:
                    assert edit[pos] == bench.BIND_OPEN
                    facts[edit[pos + 3]] = edit[pos + 4] - bench.VALUE
                else:
                    assert edit[pos] == bench.EXCEP_OPEN
                    value = edit[pos + 3]
                    assert (value == bench.REVOKED) == (sid == 3)
                    delta = 0 if value == bench.REVOKED else value - bench.VALUE
            total = sum(facts.values())
            assert t.answers[i, j + 1, 0] == total % 64
            assert t.answers[i, j + 2, 0] == 32 * bool(delta) + (total + delta) % 32
        assert (t.answers[i, 1, 0] != t.answers[i, 4, 0]) == (active and sid == 1)
        assert (t.answers[i, 2, 0] != t.answers[i, 5, 0]) == active


@pytest.mark.parametrize("regime,variant,phase", [
    ("r1", "compact", None), ("r3", "packed", None), ("r5", "compact", None),
    ("r3", "compact", "unknown"), ("r5", "packed", "direct"),
])
def test_reject_invalid_variant_or_phase(regime, variant, phase):
    with pytest.raises(ValueError, match="variant|curriculum_phase"):
        bench.sample_batch(regime, variant=variant, curriculum_phase=phase,
                           batch_pairs=1, seq_len=256, cfg=Config(), seed=1)
