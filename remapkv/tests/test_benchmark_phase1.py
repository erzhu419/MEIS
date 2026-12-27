"""Phase I invariants checked independently of learned retrieval accuracy."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from remapkv.benchmark import (
    BenchmarkConfig, CONDITIONS, Context, LAGS, _Q_CTX, _SURFACES, generate_pair_batch, mixing_matrices,
)
from remapkv.core import mode_s_step
from remapkv.phase1_experiment import (
    BlindOnePageSelector,
    OracleAddressSelector,
    ReMapKV,
    _fit_stumps,
    _stress_scores,
    evaluate_primary,
    fit_admission_probes,
    gate1_pass,
    gradient_cosines,
    interchange,
    primary_metrics,
    protocol_status,
    train,
    training_losses,
)


@pytest.fixture(scope="module", autouse=True)
def small_cpu_batches():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def config():
    return BenchmarkConfig(seq_len=1024, num_pages=32)


@torch.no_grad()
def _force_logits(model, pair, logits):
    """Test fixture only. GELU(z) - GELU(-z) = z selects one synthetic coordinate."""
    for parameter in model.admission.parameters():
        parameter.zero_()
    first, _, last = model.admission.net
    first.weight[0, 0], first.weight[1, 0] = 1., -1.
    last.weight[0, 0], last.weight[0, 1] = 1., -1.
    features = pair.inputs.utterance_features.clone()
    features[..., 0] = logits
    return replace(pair, inputs=replace(pair.inputs, utterance_features=features))


@pytest.mark.parametrize("length,pages", [(4096, 128), (16384, 512)])
def test_archive_scaling_and_exact_copy(length, pages):
    cfg = BenchmarkConfig(seq_len=length)
    assert (cfg.num_pages, cfg.page_size, cfg.stream_len) == (pages, 16, length // 2)
    assert (cfg.num_aliases, cfg.chunk_size, cfg.local_window) == (8, 16, 128)
    batch = generate_pair_batch(cfg, 3, seed=21)
    a = batch.archive
    assert batch.inputs.key_id.shape == (2, 3, length // 2)
    assert a.addresses.shape == (3, pages, cfg.dim)
    assert a.payloads.shape == a.record_ids.shape == (3, pages)
    assert a.payloads.dtype == torch.uint32
    assert torch.equal(a.record_ids.sort(1).values, torch.arange(pages).expand(3, -1))
    assert not torch.equal(a.record_ids[0], a.record_ids[1])
    assert not torch.equal(a.addresses[0], a.addresses[1])
    entity_mix, relation_mix, object_mix = mixing_matrices(cfg.dim)
    for matrix in (entity_mix, relation_mix, object_mix):
        torch.testing.assert_close(matrix.T @ matrix, torch.eye(cfg.dim))
    assert not torch.allclose(entity_mix, relation_mix)
    assert not torch.allclose(batch.inputs.objects[:, :pages], a.addresses)
    torch.testing.assert_close(batch.inputs.objects[:, :pages], a.addresses @ object_mix.T)
    # Include payloads that would overflow signed int32 or lose bits via float32.
    bits = a.payloads.long()
    assert (bits >= 2**31).any()
    assert torch.equal(a.copy(a.record_ids), bits.gather(1, a.record_ids))


def test_paired_worlds_differ_only_at_binding_key(config):
    n = 32
    pair = generate_pair_batch(config, n, seed=92)
    x = pair.inputs
    rows = torch.arange(n)
    at_fork = torch.zeros_like(x.key_id[0], dtype=torch.bool)
    at_fork[rows, pair.fork] = True
    assert torch.equal(x.key_id[0] != x.key_id[1], at_fork)
    assert (x.key_id[0, rows, pair.fork] == 1).all()
    assert (x.key_id[1, rows, pair.fork] == 0).all()
    for field in (x.value_id, x.template, x.context, x.utterance_features, pair.event_labels):
        assert torch.equal(field[0], field[1])
    assert (pair.fork < x.query_at).all()
    assert pair.fork.unique().numel() > 1
    assert (pair.event_labels.sum(-1) == config.num_aliases + 1).all()
    assert pair.event_labels[:, rows, pair.fork].all()
    old, new = pair.gold_pages[:, :, 0]
    assert torch.equal(old, pair.initial_pages[:, 0])
    assert torch.equal(new, x.value_id[1, rows, pair.fork])
    assert (old != new).all()
    assert pair.num_targets == 1
    assert torch.equal(pair.gold_pages[0, :, 1:], pair.gold_pages[1, :, 1:])
    assert not torch.equal(x.entity[0], x.entity[1])
    assert not torch.equal(x.relation[0], x.relation[1])


def test_reproducible_independent_episode_rng(config):
    state = torch.random.get_rng_state()
    first = generate_pair_batch(config, 4, seed=321)
    other = generate_pair_batch(config, 4, seed=322)
    again = generate_pair_batch(config, 4, seed=321)
    assert torch.equal(state, torch.random.get_rng_state())
    for tensors in (
        [p.archive.payloads for p in (first, again, other)],
        [p.inputs.entity for p in (first, again, other)],
        [p.inputs.key_id for p in (first, again, other)],
        [p.inputs.utterance_features for p in (first, again, other)],
    ):
        assert torch.equal(tensors[0], tensors[1])
        assert not torch.equal(tensors[0], tensors[2])


@torch.no_grad()
def test_surface_cues_are_noisy_and_metadata_is_not_admission_input():
    config = BenchmarkConfig(seq_len=352, num_pages=16)
    pair = generate_pair_batch(config, 32, "quoted_hypothetical_rejected", seed=55)
    x = pair.inputs
    cues = x.utterance_features
    assert cues.shape == (*pair.event_labels.shape, 16)
    assert cues.isfinite().all()
    # No single threshold can recover all labels, even with either polarity.
    positive, negative = cues[pair.event_labels], cues[~pair.event_labels]
    assert (positive.amin(0) < negative.amax(0)).all()
    assert (negative.amin(0) < positive.amax(0)).all()
    repeated = cues[(x.context == Context.BACKGROUND) & (x.template == 0)]
    assert (repeated.std(0) > 0).all()
    ood = generate_pair_batch(config, 32, "ood_aliases_templates", seed=55).inputs
    assert (x.template < 4).all() and (ood.template >= 4).all()
    assert not torch.equal(cues, ood.utterance_features)

    model = ReMapKV(config, mode="S")
    first, activation, last = model.admission.net
    assert first.weight.shape == (32, 19) and last.weight.shape == (1, 32)
    assert isinstance(activation, torch.nn.GELU)
    altered = replace(x, context=torch.full_like(x.context, Context.ASSERTION),
                      template=torch.zeros_like(x.template))
    original = model(x, pair.archive.addresses)
    replay = model(altered, pair.archive.addresses)
    assert torch.equal(original.logits, replay.logits)
    assert torch.equal(original.M, replay.M)
    changed = model(replace(x, utterance_features=-cues), pair.archive.addresses)
    assert not torch.equal(original.logits, changed.logits)


def test_surface_geometry_is_antipodal_in_each_split_and_class():
    torch.testing.assert_close(_Q_CTX.mT @ _Q_CTX, torch.eye(16))
    assert torch.count_nonzero(_Q_CTX) == 16 * 16
    for templates in _SURFACES.split(4, dim=1):
        # Including nuisance directions in the reflection prevents a linear
        # separator exploiting just the residuals of familiar templates.
        assert torch.equal(templates[:, ::2], -templates[:, 1::2])
        same_sign = templates[..., 0] * templates[..., 1] > 0
        assertion = torch.arange(len(Context)) == Context.ASSERTION
        assert torch.equal(same_sign, assertion[:, None].expand_as(same_sign))
    nuisance = _SURFACES[..., 2:].flatten(0, 1)
    assert len(nuisance.unique(dim=0)) == len(nuisance)


def test_stump_search_respects_ties_and_both_polarities():
    # The first two columns perfectly separate in opposite directions.
    # Splitting the tied values in the last column would give a false hit.
    x = torch.tensor([[0., 1., 0.], [0., 1., 0.], [1., 0., 0.], [1., 0., 0.]])
    y = torch.tensor([False, False, True, True])
    cuts, scores = _fit_stumps(x, y)
    assert torch.equal(x[:, 0] > cuts[0, 0], y)
    assert torch.equal(x[:, 1] < -cuts[0, 4], y)
    assert (scores[:, [0, 4]] == 1).all()
    assert (scores[0, [2, 5]] == .5).all()
    assert (scores[1, [2, 5]] == 2 / 3).all()


@torch.no_grad()
def test_primary_admission_resists_stumps_and_linear_classifier():
    cfg = BenchmarkConfig()
    probe = fit_admission_probes(cfg, seed=0, batch_size=32, steps=64)
    pair = generate_pair_batch(cfg, 64, seed=1_000_000)
    probe.observe(pair)
    report = probe.report()
    for metric in ("balanced_accuracy", "f1"):
        assert max(report[metric].values()) < .85, report

    # Stronger diagnostic only. Even choosing the best coordinate, direction
    # and cut after seeing the held-out labels must fail both thresholds.
    x = pair.inputs.utterance_features[0].flatten(0, 1)
    y = pair.event_labels[0].flatten()
    _, upper_bounds = _fit_stumps(x, y)
    assert upper_bounds.shape == (2, 2 * 16)
    assert (upper_bounds < .85).all(), upper_bounds.amax(1)

    # Give the training-selected stump ideal geometry, offsets and rank controls.
    # Its measured primary metrics alone must rule out a Gate 1 pass.
    model = ReMapKV(cfg, mode="S", init_mode="analytic")
    model.admission = probe
    out = model(pair.inputs, pair.archive.addresses, record_writes=True)
    cue = pair.inputs.utterance_features[..., report["coordinate"]]
    expected = cue > report["threshold"] if report["operator"] == ">" else cue < report["threshold"]
    assert torch.equal(out.alpha, expected.float())
    metrics = primary_metrics(model, pair, out)
    checks = gate1_pass(metrics, {"primary": {"offset_range_pp": 0.}}, _passing_controls())
    assert not checks["target_ge_95pct"] and not checks["paired_both_correct_ge_90pct"]
    assert not checks["interchange_ge_90pct"] and not checks["all"]

    class LinearAdmission(torch.nn.Module):
        def forward(self, features, support, response, innovation):
            score = features @ probe.linear[:-1] + probe.linear[-1]
            return torch.where(score > 0, 100., -100.)

    model.admission = LinearAdmission()
    linear = model(pair.inputs, pair.archive.addresses, record_writes=True)
    metrics = primary_metrics(model, pair, linear)
    checks = gate1_pass(metrics, {"primary": {"offset_range_pp": 0.}}, _passing_controls())
    assert not checks["target_ge_95pct"] and not checks["all"]


def test_reference_selectors(config):
    pair = generate_pair_batch(config, 12, seed=81)
    addresses, gold = pair.archive.addresses, pair.gold_pages[1]
    assert torch.equal(OracleAddressSelector()(addresses, gold), gold)
    q = pair.inputs.raw_q
    expected = (q @ addresses.mT).argmax(-1)
    assert torch.equal(BlindOnePageSelector()(addresses, q), expected)


@pytest.mark.parametrize("condition", [
    "no_revision", "single_alias_flip", "unrelated_bindings",
    "lexical_distractor", "quoted_hypothetical_rejected", "correlated_keys",
    "ood_aliases_templates",
])
def test_replay_local_bindings(config, condition):
    """Recover every answer by replaying the stream up to the query."""
    pair = generate_pair_batch(config, 4, condition, seed=381)
    x = pair.inputs
    assert condition in CONDITIONS
    for world in range(2):
        for b, stop in enumerate(x.query_at.tolist()):
            active = {}
            for t in pair.event_labels[world, b, :stop].nonzero().flatten().tolist():
                active[x.key_id[world, b, t].item()] = x.value_id[world, b, t].item()
            expected = [active[k] for k in x.probe_id[b].tolist()]
            assert pair.gold_pages[world, b].tolist() == expected
    if condition == "unrelated_bindings":
        assert (x.probe_id == torch.arange(config.num_aliases)).all()
        assert torch.equal(pair.gold_pages[1, :, 1:], pair.initial_pages[:, 1:])
        assert torch.equal(pair.gold_pages[0, :, 1], pair.gold_pages[1, :, 0])
    if condition == "no_revision":
        assert (pair.event_labels.sum(-1) == config.num_aliases).all()
        assert torch.equal(*pair.gold_pages)
    if condition == "correlated_keys":
        u_ent, u_rel, _ = mixing_matrices(config.dim)
        keys = F.normalize(x.entity @ u_ent + x.relation @ u_rel, dim=-1)
        torch.testing.assert_close((keys[:, 0] * keys[:, 1]).sum(-1), torch.full((4,), 0.5))
    if condition == "ood_aliases_templates":
        assert (x.template[pair.event_labels] >= 4).all()
        ordinary = generate_pair_batch(config, 4, seed=381)
        assert (ordinary.inputs.template[ordinary.event_labels] < 4).all()
        for attr, matrix in zip(("entity", "relation"), mixing_matrices(config.dim)):
            assert ((getattr(ordinary.inputs, attr) @ matrix)[..., 0] > 0).all()
            assert ((getattr(x, attr) @ matrix)[..., 0] < 0).all()


@pytest.mark.parametrize("path", ["ABA", "ABC"])
def test_intra_chunk_double_flip(config, path):
    pair = generate_pair_batch(config, 12, "intra_chunk_double_flip", double_flip=path, seed=13)
    x = pair.inputs
    b, t = torch.arange(12), pair.fork
    assert (t // config.chunk_size == (t + 1) // config.chunk_size).all()
    for step in (t, t + 1):
        assert pair.event_labels[1, b, step].all()
        assert (x.key_id[1, b, step] == 0).all()
    old = pair.initial_pages[:, 0]
    middle, final = x.value_id[1, b, t], x.value_id[1, b, t + 1]
    assert (middle != old).all() and (middle != final).all()
    assert torch.equal(final, pair.gold_pages[1, :, 0])
    assert ((old == final) if path == "ABA" else (old != final)).all()


def test_two_hop_chain_references_an_alias(config):
    pair = generate_pair_batch(config, 4, "two_hop_chain", seed=42)
    x = pair.inputs
    u_ent, u_rel, u_obj = mixing_matrices(config.dim)
    keys = F.normalize(x.entity @ u_ent + x.relation @ u_rel, dim=-1)
    torch.testing.assert_close(x.objects[:, config.num_pages:] @ u_obj, keys[:, :-1])
    assert (x.probe_id[:, 0] == config.num_aliases).all()
    link = pair.event_labels & (x.key_id == config.num_aliases)
    assert (link.sum(-1) == 1).all()
    assert (x.value_id[link] == config.num_pages).all()
    assert torch.equal(pair.gold_pages[0, :, 0], pair.initial_pages[:, 0])
    assert torch.equal(pair.gold_pages[1, :, 0], x.value_id[1, torch.arange(4), pair.fork])


@torch.no_grad()
def test_empty_first_hop_cannot_select_alias_zero(config):
    pair = generate_pair_batch(config, 2, "two_hop_chain", seed=42)
    model = ReMapKV(config, mode="S", init_mode="analytic")
    # Populate the final binding but omit the intermediate link entirely.
    writes = pair.event_labels & (pair.inputs.key_id == 0)
    pair = _force_logits(model, pair, torch.where(writes, 100., -100.))
    out = model(pair.inputs, pair.archive.addresses)
    assert torch.linalg.matrix_norm(out.M).min() > .9
    assert not out.delta_q[:, :, 0].any()


def test_nonbinding_candidates_and_lexical_distractors(config):
    n = 24
    b = torch.arange(n)
    quoted = generate_pair_batch(config, n, "quoted_hypothetical_rejected", seed=56)
    t = quoted.fork
    assert not quoted.event_labels[:, b, t].any()
    assert set(quoted.inputs.context[1, b, t].tolist()) == {
        Context.QUOTED, Context.HYPOTHETICAL, Context.REJECTED,
    }
    assert (quoted.gold_pages[:, :, 0] == quoted.initial_pages[:, 0]).all()
    lexical = generate_pair_batch(config, n, "lexical_distractor", seed=56)
    t = lexical.fork + 1
    assert (lexical.inputs.context[:, b, t] == Context.MENTION).all()
    assert not lexical.event_labels[:, b, t].any()
    assert (lexical.inputs.value_id[:, b, t] == lexical.gold_pages[1, :, 0]).all()


@pytest.mark.parametrize("condition", [
    "global_rule_compatible", "global_rule_incompatible_perm", "global_rule_plus_local_churn",
])
def test_global_rule_geometry_and_churn(condition):
    cfg = BenchmarkConfig()
    pair = generate_pair_batch(cfg, 3, condition, seed=81)
    x = pair.inputs
    b = torch.arange(3)
    count = pair.num_targets
    assert (x.probe_id[:, :count] == cfg.num_aliases).all()
    model = ReMapKV(cfg, mode="S")
    keys = F.normalize(F.linear(torch.cat((x.entity, x.relation), -1), model.W_a), dim=-1)
    probes = model.probes(keys, x)[:, :count]
    torch.testing.assert_close(probes.norm(dim=-1), torch.ones(3, count))
    assert ((probes * keys[:, -1:]).sum(-1) > .7).all()
    assert all((torch.pdist(group) > 1e-4).all() for group in probes)
    rule = pair.event_labels[1] & (x.key_id[1] == cfg.num_aliases)
    assert (rule.sum(-1) == 2).all()  # Initial rule and exactly one revision.
    assert rule[b, pair.fork].all()
    assert (x.value_id[1, b, pair.fork] == cfg.num_pages + 1).all()
    old, new = pair.gold_pages[:, :, :count]
    assert (old != new).all()
    if condition == "global_rule_incompatible_perm":
        assert count == 2
        assert torch.equal(old, new.flip(-1))
    else:
        assert count >= 8
        assert all(ids.unique().numel() == count for ids in new)
        # Verify the actual page geometry, independent of model predictions.
        addresses = pair.archive.addresses
        difference = addresses[b[:, None], new] - addresses[b[:, None], old]
        torch.testing.assert_close(difference, difference[:, :1].expand_as(difference))
    t = torch.arange(cfg.stream_len)
    after = (t > pair.fork[:, None]) & (t < x.query_at[:, None])
    churn = pair.event_labels[1] & after & ~rule
    expected = 200 if condition == "global_rule_plus_local_churn" else 0
    assert (churn.sum(-1) == expected).all()


@pytest.mark.parametrize("mode", ["S", "W"])
@torch.no_grad()
def test_rule_rank_tracks_the_revision_world_elementary_write(mode):
    cfg = BenchmarkConfig(seq_len=576, num_pages=32)
    # All initial writes and the rule revision fall in the same 16-token
    # chunk. Recording chunk endpoints would include nine extra writes.
    pair = generate_pair_batch(cfg, 3, "global_rule_compatible", seed=41, offset=15, lag=48)
    assert (pair.fork == 15).all()
    model = ReMapKV(cfg, mode=mode, init_mode="analytic")
    pair = _force_logits(model, pair, torch.where(pair.event_labels, 100., -100.))
    out = model(pair.inputs, pair.archive.addresses, record_at=pair.fork)
    pre, post = out.write_states
    rule = out.keys[:, -1, :, None]
    torch.testing.assert_close((pre @ rule).squeeze(-1), out.values[:, cfg.num_pages])
    torch.testing.assert_close((post @ rule).squeeze(-1), out.values[:, cfg.num_pages + 1])
    torch.testing.assert_close(post, out.M[1])
    probes = model.probes(out.keys, pair.inputs)[:, :pair.num_targets].double()
    difference = probes @ (post.double() - pre.double()).mT
    shift = (model.gamma * difference @ model.P_Q.double().T
             @ pair.archive.addresses.double().mT / cfg.dim**.5)
    assert (torch.linalg.matrix_rank(shift, rtol=1e-5) == 1).all()
    # Destroy the cross-world contrast alone, then destroy the actual write
    # alone. The measured rank must respond only to the latter.
    no_contrast = replace(out, delta_q=out.delta_q[:1].expand_as(out.delta_q))
    assert _stress_scores(pair, no_contrast, model)["max_score_shift_rank"] == 1
    no_write = replace(out, write_states=(pre, pre))
    assert _stress_scores(pair, no_write, model)["max_score_shift_rank"] == 0


@pytest.mark.parametrize("chunk", [1, 4, 16, 32])
def test_offset_lag_sweep_uses_real_stream_positions(chunk):
    cfg = BenchmarkConfig(chunk_size=chunk)
    assert tuple(LAGS) == (1, 2, 4, 8, 16, 32, 128, 512)
    offsets, lags = torch.cartesian_prod(torch.arange(chunk), torch.tensor(LAGS)).T
    pair = generate_pair_batch(
        cfg, offsets.numel(), "offset_and_lag_sweep", offset=offsets, lag=lags, seed=48,
    )
    assert torch.equal(pair.fork % chunk, offsets)
    assert torch.equal(pair.inputs.query_at - pair.fork, lags)
    assert (pair.inputs.query_at < cfg.stream_len).all()


def test_impossible_schedules_are_rejected(config):
    with pytest.raises(ValueError):
        generate_pair_batch(config, 1, "intra_chunk_double_flip", offset=config.chunk_size - 1)
    with pytest.raises(ValueError):
        generate_pair_batch(config, 1, "offset_and_lag_sweep", lag=config.stream_len)
    with pytest.raises(ValueError):
        generate_pair_batch(config, 1, "unknown")


def test_payload_isolation_and_training_losses(config):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(123)
        model = ReMapKV(config)
    pair = generate_pair_batch(config, 3, seed=31)
    # Flip every payload's high bit while retaining the same address information.
    changed = (pair.archive.payloads.long() ^ (1 << 31)).to(torch.uint32)
    other = replace(pair, archive=replace(pair.archive, payloads=changed))
    output = model(pair.inputs, pair.archive.addresses)
    assert output.scores.shape == (*pair.gold_pages.shape, config.num_pages)
    assert torch.equal(output.indices, output.scores.argmax(-1))
    assert output.logits.shape == output.alpha.shape == pair.event_labels.shape
    assert output.alpha.ge(0).all() and output.alpha.le(1).all()
    losses = training_losses(output, pair)
    assert set(losses) == {"route", "addr", "event"}
    assert all(loss.ndim == 0 and loss.isfinite() and loss.requires_grad for loss in losses.values())
    alignment = gradient_cosines(losses, model)
    assert set(alignment) == {"route_addr", "route_event", "addr_event"}
    assert all(abs(cosine) <= 1 + 1e-6 for cosine in alignment.values())
    assert all(p.grad is None for p in model.parameters())
    with torch.no_grad():
        replay = model(other.inputs, other.archive.addresses)
        for attr in ("scores", "indices", "M", "delta_q", "alpha", "logits"):
            assert torch.equal(getattr(output, attr), getattr(replay, attr))
        for name, value in training_losses(replay, other).items():
            assert torch.equal(value, losses[name])
        for idx in output.indices:
            assert (pair.archive.copy(idx) != other.archive.copy(idx)).all()


@pytest.mark.parametrize("mode,support", [("S", "full"), ("W", "diagonal")])
@torch.no_grad()
def test_read_before_write_and_no_post_query_leakage(mode, support):
    cfg = BenchmarkConfig(seq_len=384, num_pages=16)
    pair = generate_pair_batch(cfg, 3, "offset_and_lag_sweep", offset=1, lag=1, seed=39)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(143)
        model = ReMapKV(cfg, mode=mode, support=support)
    pair = _force_logits(model, pair, torch.where(pair.event_labels, 2., -2.))
    x = pair.inputs
    actual = model(x, pair.archive.addresses)
    # Change even the candidate write at the query position. Neither it nor
    # later writes can alter the state used by this read.
    suffix = torch.arange(cfg.stream_len) >= x.query_at[:, None]
    modified = replace(
        x,
        context=torch.where(suffix, int(Context.ASSERTION), x.context),
        utterance_features=torch.where(suffix[..., None], 2., x.utterance_features),
        key_id=torch.where(suffix, 0, x.key_id),
        value_id=torch.where(suffix, (x.value_id + 1) % cfg.num_pages, x.value_id),
    )
    replay = model(modified, pair.archive.addresses)
    assert torch.equal(actual.M, replay.M)
    assert torch.equal(actual.scores, replay.scores)
    if mode == "W":
        # Both reads share the pre-fork state when the fork is in the same chunk.
        assert torch.equal(*actual.M)
        assert torch.equal(*actual.scores)
    else:
        assert not torch.equal(*actual.M)
        # Without any chunk delay the two implementations should agree.
        single = model(x, pair.archive.addresses, mode="W", chunk_size=1)
        torch.testing.assert_close(actual.M, single.M, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(actual.scores, single.scores, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("support,open_background", [
    ("full", False), ("diagonal", False), ("full", True),
])
def test_mode_s_cached_matches_uncached_outputs_and_gradients(support, open_background):
    cfg = BenchmarkConfig(seq_len=352, num_pages=16)
    pair = generate_pair_batch(cfg, 3, "quoted_hypothetical_rejected", seed=451)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(8711)
        model = ReMapKV(cfg, mode="S", support=support)
    logits = torch.where(pair.event_labels, 2., -2.)
    if open_background:
        # Force a subset of distractors to write. All later logits must then be
        # recomputed with their actual preceding states.
        logits[pair.inputs.template == 0] = 2.
    pair = _force_logits(model, pair, logits)
    with torch.no_grad():
        # Keep nonzero feedback through the three state-dependent signals.
        model.admission.net[0].weight[0, -3:] = torch.tensor([.02, -.02, .01])

    def evaluate(cache_cholesky):
        out = model(pair.inputs, pair.archive.addresses, record_writes=True,
                    cache_cholesky=cache_cholesky)
        loss = sum(training_losses(out, pair).values())
        return out, torch.autograd.grad(loss, model.parameters())

    reference, dense_grads = evaluate(False)
    actual, cached_grads = evaluate(True)
    background = pair.inputs.context == Context.BACKGROUND
    assert bool(reference.alpha[background].any()) == open_background
    for name in ("M", "scores", "indices", "alpha", "logits", "post_write", "delta_q"):
        assert torch.equal(getattr(actual, name), getattr(reference, name))
    torch.testing.assert_close(cached_grads, dense_grads, rtol=1e-4, atol=2e-6)


@torch.no_grad()
def test_mode_s_refactors_only_grams_written_on_the_previous_step():
    cfg = BenchmarkConfig(seq_len=272, num_pages=16)
    model = ReMapKV(cfg, mode="S")
    pair = generate_pair_batch(cfg, 2, seed=178)
    logits = torch.full(pair.event_labels.shape, -2.)
    logits[0, 0, 0] = 2.
    logits[..., [3, -1]] = 2.
    logits[1, :, 7] = 2.
    pair = _force_logits(model, pair, logits)
    with patch("torch.linalg.cholesky", wraps=torch.linalg.cholesky) as factor:
        out = model(pair.inputs, pair.archive.addresses)
    assert torch.equal(out.alpha > 0, logits > 0)
    # Initialize four rows, then refresh 1, 4 and 2. The final write has no
    # successor, so its Gram is never needed for another admission.
    assert [call.args[0].numel() // cfg.dim**2 for call in factor.call_args_list] == [4, 1, 4, 2]


@pytest.mark.parametrize("boundary", ["innovation", "deadzone"])
def test_mode_s_cached_matches_uncached_at_numerical_boundaries(boundary):
    cfg = BenchmarkConfig(seq_len=272, num_pages=16)
    model = ReMapKV(cfg, mode="S")
    pair = generate_pair_batch(cfg, 1, seed=4)
    x = pair.inputs
    # One marked write, then only closed candidates that probe the same key.
    context = torch.full_like(x.context, Context.BACKGROUND)
    context[..., 0] = Context.ASSERTION
    x = replace(x, context=context, key_id=torch.zeros_like(x.key_id))
    pair = replace(pair, inputs=x, event_labels=context == Context.ASSERTION)
    # alpha = 2 * sigmoid(logit) - 1. Place exactly one signal in its
    # uncertainty interval, without relying on any gate actually opening there.
    write, filler = (2e-6, -2.) if boundary == "innovation" else (2., -2e-3)
    pair = _force_logits(model, pair, torch.where(pair.event_labels, write, filler))

    def evaluate(cache_cholesky):
        out = model(pair.inputs, pair.archive.addresses, cache_cholesky=cache_cholesky,
                    record_writes=True)
        loss = out.logits.sum() + out.scores.sum()
        return out, torch.autograd.grad(loss, model.parameters())

    reference, expected_gradients = evaluate(False)
    assert not reference.alpha[..., 1:].any()
    norm = reference.post_write[..., 1:, :].norm(dim=-1)
    probability = reference.logits[..., 1:].sigmoid()
    if boundary == "innovation":
        assert ((.5e-6 <= norm) & (norm <= 2e-6)).all()
        assert (probability < .499).all()
    else:
        assert (norm > 2e-6).all()
        assert ((.499 <= probability) & (probability < .5)).all()
    actual, gradients = evaluate(True)
    for name in ("M", "scores", "indices", "alpha", "logits", "post_write", "delta_q"):
        assert torch.equal(getattr(actual, name), getattr(reference, name))
    for gradient, expected in zip(gradients, expected_gradients):
        assert torch.equal(gradient, expected)


@torch.no_grad()
def test_mode_s_future_deadzone_change_is_bitwise_causal_near_innovation_guard():
    cfg = BenchmarkConfig(seq_len=272, num_pages=16)
    pair = generate_pair_batch(cfg, 1, seed=178)
    model = ReMapKV(cfg, mode="S", init_mode="analytic")
    x = pair.inputs
    t0 = 14
    assert x.query_at.item() == t0 and x.key_id[0, 0, :2].tolist() == [6, 0]

    # A tiny overlap with the first key puts the next prediction just above
    # 2e-6. The former batched matmul closed gate 1 and selected page 4.
    symbols = torch.cat((x.entity, x.relation), -1)
    keys = F.normalize(F.linear(symbols, model.W_a), dim=-1)
    model.W_a.add_(1.13e-6 * torch.outer(keys[0, 6], symbols[0, 0]))
    logits = torch.full(x.key_id.shape, -100.)
    logits[..., 0], logits[..., 1] = 100., -3.54921
    original = _force_logits(model, pair, logits).inputs
    model.admission.net[0].weight[:2, -1] = torch.tensor([10., -10.])
    features = original.utterance_features.clone()
    features[..., 15, 0] = 2e-3  # Cross the deadzone only after the query.

    def trace(inputs):
        steps = []

        def record(*args, **kwargs):
            step = mode_s_step(*args, **kwargs)
            steps.append(step)
            return step

        with patch("remapkv.phase1_experiment.mode_s_step", side_effect=record):
            out = model(inputs, pair.archive.addresses)
        return out, steps

    actual, steps = trace(original)
    replay, other = trace(replace(original, utterance_features=features))
    assert not actual.alpha[..., 15].any() and replay.alpha[..., 15].gt(0).all()
    for name in ("alpha", "logits"):
        assert torch.equal(getattr(actual, name)[..., :t0 + 1], getattr(replay, name)[..., :t0 + 1])
    for name in ("M", "scores", "indices"):
        assert torch.equal(getattr(actual, name), getattr(replay, name))
    assert len(steps) == len(other) == cfg.stream_len
    assert ((steps[1].s_resp - 2.0248e-6).abs() < 5e-8).all()
    assert not torch.equal(steps[15].G, other[15].G)

    # Route the simultaneous probes at *every* prefix, before its write.
    def pages(M):
        _, correction = model.transport(M, actual.keys, original)
        return model.router(original.raw_q + correction, pair.archive.addresses).indices

    for t in range(t0 + 1):
        for name in ("M", "G", "alpha", "logits"):
            assert torch.equal(getattr(steps[t], name), getattr(other[t], name)), (t, name)
        before = steps[t - 1].M if t else torch.zeros_like(actual.M)
        replay_before = other[t - 1].M if t else torch.zeros_like(replay.M)
        assert torch.equal(pages(before), pages(replay_before)), t


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires a GPU")
@pytest.mark.parametrize("init", ["random", "analytic"])
def test_cuda_mode_s_replay_gradients_and_causal_prefix(init):
    # Two complete graph replays and a short tail. Include mixed writes so
    # individual factors are reused across replay boundaries.
    cfg = BenchmarkConfig(seq_len=289, num_pages=16)
    pair = generate_pair_batch(cfg, 3, seed=178)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(29)
        model = ReMapKV(cfg, mode="S", init_mode=init)
    logits = torch.where(pair.event_labels, 1.5, -2.)
    logits[..., 15] = -2e-3
    pair = _force_logits(model, pair, logits)
    with torch.no_grad():
        model.admission.net[0].weight[0, -3:] = torch.tensor([.02, -.02, .01])
    x = replace(pair.inputs, query_at=torch.full_like(pair.inputs.query_at, 14))

    def evaluate(inputs, cache):
        out = model(inputs, pair.archive.addresses.to(inputs.entity.device), cache_cholesky=cache,
                    record_at=pair.fork.to(inputs.entity.device), record_writes=True)
        loss = out.logits.mean() + out.scores.mean() + out.M.square().mean()
        return out, torch.autograd.grad(loss, model.parameters())

    reference, expected = evaluate(x, False)
    model.cuda()
    x = x.to("cuda")
    actual, grads = evaluate(x, True)
    uncached, full_grads = evaluate(x, False)
    for name in ("alpha", "logits", "M", "scores", "indices", "post_write", "write_states"):
        result = getattr(actual, name)
        torch.testing.assert_close(result, getattr(uncached, name), rtol=0, atol=0)
        torch.testing.assert_close(result, getattr(reference, name), check_device=False,
                                   rtol=1e-4, atol=2e-5)
    torch.testing.assert_close(grads, full_grads, rtol=0, atol=0)
    # Orthogonal analytic keys give near-zero predictions for other aliases.
    # The norm derivative there is sensitive to CPU/GPU rounding. Compare all
    # gradients across devices away from this singularity and both caches above.
    if init == "random":
        torch.testing.assert_close(grads, expected, check_device=False, rtol=1e-4, atol=2e-5)
    features = x.utterance_features.clone()
    features[..., 15:, 0] = 2.
    changed, _ = evaluate(replace(x, utterance_features=features), True)
    assert not torch.equal(actual.alpha[..., 15:], changed.alpha[..., 15:])
    for name in ("alpha", "logits"):
        assert torch.equal(getattr(actual, name)[..., :15], getattr(changed, name)[..., :15])
    for name in ("M", "scores", "indices"):
        assert torch.equal(getattr(actual, name), getattr(changed, name))


@pytest.mark.parametrize("mode,cache_cholesky", [("S", False), ("S", True), ("W", False)])
@torch.no_grad()
def test_state_norm_peak_includes_transient_writes_after_the_query(mode, cache_cholesky):
    cfg = BenchmarkConfig(seq_len=272, num_pages=16, chunk_size=4)
    model = ReMapKV(cfg, mode=mode)
    pair = generate_pair_batch(cfg, 2, seed=129)
    x = pair.inputs
    # A second write strengthens the same binding after the query, then an
    # opposite value weakens it. Only one example and world reach the peak.
    objects = x.objects.clone()
    objects[:, 1] = -objects[:, 0]
    values = torch.zeros_like(x.value_id)
    values[..., 12] = 1
    context = torch.full_like(x.context, Context.BACKGROUND)
    context[..., [0, 8, 12]] = Context.ASSERTION
    x = replace(x, objects=objects, context=context, value_id=values,
                key_id=torch.zeros_like(x.key_id), query_at=torch.full_like(x.query_at, 5))
    logits = torch.where(context == Context.ASSERTION, 1., -2.)
    logits[1, 0, 8] = 4.
    pair = _force_logits(model, replace(pair, inputs=x), logits)
    out = model(pair.inputs, pair.archive.addresses, cache_cholesky=cache_cholesky)
    first, second = out.alpha[1, 0, [0, 8]]
    expected = first + second * (1 - first)
    assert out.max_state_frob_norm > torch.linalg.matrix_norm(out.M).max()
    assert float(out.max_state_frob_norm) == pytest.approx(expected.item(), abs=1e-6)


def test_feedback_gradient_is_logged_separately_before_clipping():
    cfg = BenchmarkConfig(seq_len=320, num_pages=16)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(29)
        model = ReMapKV(cfg, mode="W")
    with torch.no_grad():
        model.admission.net[-1].bias.fill_(1.)  # Ensure a nonempty recurrent state.
    gradients = []
    weight = model.admission.net[0].weight
    with weight.register_hook(lambda g: gradients.append(g.detach().clone())):
        history = train(model, cfg, seed=92, steps=1, batch_size=3, lambda_a=.2, lambda_e=.5)
    # The total backward pass follows the per-loss cosine diagnostics.
    expected = gradients[-1][:, -3:].norm().item()
    assert 0 < expected < history[0]["gradient_norm"]
    assert history[0]["feedback_grad_norm"] == pytest.approx(expected)


@torch.no_grad()
def test_interchange_separates_query_state_and_payload_effects(config):
    pair = generate_pair_batch(config, 4, seed=55)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(521)
        model = ReMapKV(config, mode="S", init_mode="analytic")
    pair = _force_logits(model, pair, torch.where(pair.event_labels, 100., -100.))
    out = model(pair.inputs, pair.archive.addresses, record_writes=True)
    assert torch.equal(out.indices, pair.gold_pages)
    metrics = primary_metrics(model, pair, out)
    rows = torch.arange(pair.fork.numel())
    stale, target = pair.gold_pages[:, :, 0]
    scores = out.scores[1, :, 0]
    gap = scores[rows, target] - scores[rows, stale]
    assert metrics["routing_logit_margin"] == pytest.approx(gap.double().mean().item())
    assert metrics["interchange_success"] == metrics["state_interchange_success"] == 1.
    assert metrics["interchange_unrelated_query_invariance"] == 1.
    # Compute the same KL from probabilities independently of the log-space implementation.
    p, q = out.scores.double().softmax(-1)
    kl = (p * (p / q).log()).sum(-1)
    assert metrics["D_target"] == pytest.approx(kl[:, 0].mean().item())
    assert metrics["D_collateral"] == pytest.approx(kl[:, 1:].mean().item(), abs=1e-12)

    # Hold the donor correction fixed at the control value. State swaps are unaffected.
    inert = replace(out, delta_q=out.delta_q[:1].expand_as(out.delta_q))
    assert interchange(model, pair, inert)["success"] == 0.
    assert interchange(model, pair, inert, swap_state=True)["success"] == 1.
    # A collision can flip target pages without changing any copied answer.
    collision = replace(pair.archive, payloads=torch.zeros_like(pair.archive.payloads))
    swapped = interchange(model, replace(pair, archive=collision), out)
    assert swapped["target_page_flip_rate"] == 1.
    assert swapped["answer_flip_rate"] == swapped["success"] == 0.


def _passing_controls():
    return {
        "global_rule_compatible": {"max_score_shift_rank": 1, "all_targets_both_worlds": .90},
        "global_rule_incompatible_perm": {
            "max_score_shift_rank": 1, "all_targets_both_worlds": 0., "target_accuracy": .5,
        },
    }


@pytest.mark.parametrize("seed", [0, 1, 2])
@torch.no_grad()
def test_random_initialization_fails_gate1_before_optimization(seed):
    cfg = BenchmarkConfig(seq_len=2080, num_pages=128)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = ReMapKV(cfg, mode="S")
    assert model.gamma.item() == 1.
    identity = torch.eye(cfg.dim)
    for matrix in (model.W_b, model.P_Q):
        torch.testing.assert_close(matrix.T @ matrix, identity)
        assert not torch.allclose(matrix, identity)
    assert not torch.allclose(*model.W_a.chunk(2, dim=-1))
    _, _, u_obj = mixing_matrices(cfg.dim)
    assert not torch.allclose(model.P_Q @ model.W_b @ u_obj, identity)
    metrics = evaluate_primary(model, seed + 1_000_000, eval_pairs=256, batch_size=128)
    assert metrics["target_page_accuracy"] < .05
    # Even granting perfect offsets and successful rank controls cannot rescue
    # this arm's observed held-out retrieval failure.
    checks = gate1_pass(metrics, {"primary": {"offset_range_pp": 0.}}, _passing_controls())
    assert not checks["target_ge_95pct"] and not checks["all"]


def test_gate1_cutoffs_and_negative_control():
    metrics = {
        "oracle_accuracy": .99, "blind_accuracy": .02, "target_page_accuracy": .95,
        "stale_page_rate": .05, "paired_both_correct": .90,
        "unrelated_degradation_pp": 2., "interchange_success": .90,
    }
    sweep = {"primary": {"offset_range_pp": 5.}}
    stress = _passing_controls()
    assert gate1_pass(metrics, sweep, stress)["all"]
    for name, cutoff in metrics.items():
        lower_is_better = name in ("blind_accuracy", "stale_page_rate", "unrelated_degradation_pp")
        failing = {**metrics, name: cutoff + (.001 if lower_is_better else -.001)}
        assert not gate1_pass(failing, sweep, stress)["all"], name
    assert not gate1_pass(metrics, {"primary": {"offset_range_pp": 5.01}}, stress)["all"]
    for condition in stress:
        for rank in (0, 2):
            failing = _passing_controls()
            failing[condition]["max_score_shift_rank"] = rank
            assert not gate1_pass(metrics, sweep, failing)["all"]
    for condition, key, value in (
        ("global_rule_compatible", "all_targets_both_worlds", .899),
        ("global_rule_incompatible_perm", "all_targets_both_worlds", .001),
        ("global_rule_incompatible_perm", "target_accuracy", 0.),
    ):
        failing = _passing_controls()
        failing[condition][key] = value
        assert not gate1_pass(metrics, sweep, failing)["all"]


def test_initial_protocol_and_five_seed_confirmation_are_distinct():
    cfg = BenchmarkConfig()
    args = SimpleNamespace(smoke=False, mode="S", eval_pairs=2048, support="full")
    runs = [
        {"seed": i, "step0_untrained": {"gate1_pass": {"all": False}},
         "trained": {"gate1_pass": {"all": True}}}
        for i in range(5)
    ]
    for n in (2, 3, 4, 5):
        status = protocol_status(args, cfg, runs[:n])
        assert status["primary_protocol_complete"] == (n >= 3)
        assert status["gate1_initial_3seed_passed"] == (n >= 3)
        assert status["gate1_confirmed"] == (n >= 5)
    for variant in (replace(cfg, seq_len=4095), replace(cfg, num_pages=127)):
        assert not protocol_status(args, variant, runs)["gate1_initial_3seed_passed"]
    for field, value in (("eval_pairs", 2047), ("smoke", True), ("support", "diagonal")):
        reduced = SimpleNamespace(**{**vars(args), field: value})
        assert not protocol_status(reduced, cfg, runs)["gate1_initial_3seed_passed"]
    for arm, passed in (("step0_untrained", True), ("trained", False)):
        replacement = {**runs[-1], arm: {"gate1_pass": {"all": passed}}}
        status = protocol_status(args, cfg, runs[:-1] + [replacement])
        assert not status["gate1_initial_3seed_passed"] and not status["gate1_confirmed"]
