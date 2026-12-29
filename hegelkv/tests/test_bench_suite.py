"""Native benchmark contracts and prefix-only reference readers.

The readers below receive no Targets, metadata, future prompts or route hints.
They deliberately implement the record grammar independently of the sampler.
"""
from dataclasses import fields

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
