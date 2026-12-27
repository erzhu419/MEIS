"""Raw-token Phase II contracts, adversarial solvers and learning controls."""

from collections import Counter
from dataclasses import replace
from itertools import product
import json
import math
import os
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from remapkv import phase2_experiment as experiment
from remapkv.phase2_benchmark import (
    BIND_CLOSE, BIND_OPEN, LAGS, LOCAL_TAG_OPEN, MOD_A0, MOD_B0, QUERY_CLOSE,
    QUERY_OPEN, REC_OPEN, REC_SEP, RULE_OPEN, RULE_QUERY, SLICES, generate_batch,
    modality_pairs, short_control_batch,
)
from remapkv.core import mode_s_forward
from remapkv.phase2_experiment import _key_geometry, _metrics, gate2, intervention_controls, loss_terms
from remapkv.phase2_models import (
    ARMS, NoPESparseRemotePlusLocalAttention, Phase2Model, StandaloneCopyReader,
    gdn_chunk_wy, load_shared_reader_state_dict, shared_reader_sha256, shared_reader_state_dict,
)

SERIAL = ("A2", "A3", "A4", "A7")

# Set this at collection time. PyTorch caches the workspace configuration
# on the first CUDA matmul, which can run in another test module.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def deterministic_cpu_inputs():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(443)
        yield


def test_phase2_benchmark_no_single_token_modality_spoiler():
    valid, invalid = map(modality_pairs, (True, False))
    assert len(valid) == len(invalid) == 8
    assert not set(valid).intersection(invalid)
    assert set(valid).union(invalid) == set(product(range(MOD_A0, MOD_A0 + 4),
                                                   range(MOD_B0, MOD_B0 + 4)))
    # Exhaustive, with an identical body. Each ID has exactly the same
    # marginal in either class. Thus their bag-of-token convex hulls share
    # a centroid and no affine threshold can strictly separate the classes.
    body = (BIND_OPEN, 70, 192, 128, 168, BIND_CLOSE)
    clauses = torch.tensor([(*pair, *body) for pair in (*valid, *invalid)])
    counts = F.one_hot(clauses, 512).sum(1)
    assert torch.equal(counts[:8].sum(0), counts[8:].sum(0))

    # Check the actual generator independently of the enumeration above.
    batch = generate_batch(32, seq_len=1024, seed=188)
    rows, t = (batch.tokens == BIND_OPEN).nonzero(as_tuple=True)
    a, b = batch.tokens[rows, t - 2], batch.tokens[rows, t - 1]
    expected = (a - MOD_A0 < 2) == (b - MOD_B0 < 2)
    assert torch.equal(batch.event_labels[rows, t + 4], expected)
    assert batch.event_labels.sum() == expected.sum()
    for select, pairs in ((expected, valid), (~expected, invalid)):
        assert set(zip(a[select].tolist(), b[select].tolist())) == set(pairs)
    # Also find witnesses among the complete clauses of each sampled
    # episode. Exchanging just MOD_B preserves the sum of the two bags.
    for x in batch.tokens:
        clauses = {tuple(x[j - 2:j + 6].tolist()) for j in (x == BIND_OPEN).nonzero().flatten()}
        assertions = [c for c in clauses if c[:2] in valid and c[-1] == BIND_CLOSE]
        assert any(
            (u[0], v[1]) in invalid and (u[0], v[1], *u[2:]) in clauses
            and (v[0], u[1], *v[2:]) in clauses
            for u, v in product(assertions, repeat=2)
        )


def _audit_batches(regime, length, condition, pairs):
    """Replay the seed-0 pilot validation or stress schedule, without a model."""
    size = 8 if length == 4096 else 2
    seed = (110_000_000 if condition == "single_alias_flip"
            else 120_000_000 + SLICES.index(condition) * 1_000_000)
    for start in range(0, pairs, size):
        yield generate_batch(size, seq_len=length, seed=seed + start,
                             regime=regime, slice_name=condition)


def _lcomb(n, k):
    if k < 0 or k > n:
        return math.inf
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _shortcut_solvers(x, query, gold):
    """Read only raw binding bodies. Gold is used solely to score predictions."""
    length = x.size(0)
    openings = (x == BIND_OPEN).nonzero().flatten()
    starts = (openings - 2).tolist()
    bodies = x[openings[:, None] + torch.arange(1, 5)].tolist()
    subject = x[query - 2:query].tolist()
    target = tuple(x[16 * gold + 1:16 * gold + 3].tolist())

    is_match = [c[:2] == subject for c in bodies]
    matches = [tuple(c[2:]) for c, m in zip(bodies, is_match) if m]
    first11 = next((tuple(c[2:]) for c in reversed(bodies[:11]) if c[:2] == subject), None)
    counts = Counter(tuple(c[2:]) for c in bodies)
    # Frequency ties can themselves leak the answer via insertion order.
    assert len(counts) >= 8 and target in counts and len(set(counts.values())) == 1
    # Binomial clause-spacing and matching-subject change-point detector.
    first_idx = is_match.index(True)
    total_clauses, total_match = len(starts), sum(is_match)
    best_score, best_idx, b_so_far = math.inf, first_idx, 0
    for idx, t in enumerate(starts):
        if idx > first_idx:
            k, j = idx, total_clauses - 1 - idx
            b, a = b_so_far, total_match - b_so_far - int(is_match[idx])
            score = (_lcomb(t - length // 2 - 7 * k, k)
                     + _lcomb(length - 128 - t - 8 - 7 * j, j)
                     + _lcomb(k, b) + _lcomb(j, a))
            if score < best_score:
                best_score, best_idx = score, idx
        b_so_far += int(is_match[idx])
    timing_pred = tuple(bodies[best_idx][2:]) if is_match[best_idx] else matches[0]
    # Test both conventions for the middle of an even-length list. Fall back
    # to the sole binding when the penultimate position does not exist.
    n = len(matches)
    predictions = [first11, counts.most_common(1)[0][0], min(counts, key=lambda k: (-counts[k], k)),
                   matches[0], matches[n // 2], matches[(n - 1) // 2], matches[max(0, n - 2)],
                   matches[-1], timing_pred]
    return [p == target for p in predictions]


@pytest.mark.parametrize("regime", ["standard_revision", "residual_contention"])
@pytest.mark.parametrize("length", [4096, 16384])
@pytest.mark.parametrize("condition", ["single_alias_flip", "modality_only_counterfactual"])
def test_modality_blind_and_destination_frequency_solvers_fail(regime, length, condition):
    hits = []
    before, after = set(), set()
    false_splits = set()
    modality_only = condition == "modality_only_counterfactual"
    for batch in _audit_batches(regime, length, condition, 2048):
        query = batch.query_positions[0].item()
        if modality_only:
            at = batch.write_positions[::2]
            changed = batch.tokens[::2] != batch.tokens[1::2]
            index = torch.arange(length)
            assert not (changed & ~((index == at[:, None]-6) | (index == at[:, None]-5))).any()
            assert (changed.sum(-1) == 2).all()
            rows = torch.arange(0, len(batch.tokens), 2)
            assert not batch.event_labels[rows, at].any() and batch.event_labels[rows + 1, at].all()
            assert (batch.tokens[rows, at - 3] == batch.tokens[rows, batch.query_positions[0]-2]).all()
        assert (batch.gold_target_page[::2] != batch.gold_target_page[1::2]).all()
        for x, gold in zip(batch.tokens, batch.gold_target_page.tolist()):
            hits.append(_shortcut_solvers(x, query, gold))
        for x, labels, t in zip(batch.tokens[::2], batch.event_labels[::2],
                                batch.write_positions[::2].tolist()):
            writes = (x == BIND_OPEN).nonzero().flatten() + 4
            false = writes[(x[writes - 3] == x[query - 2]) & (x[writes - 2] == x[query - 1])
                           & ~labels[writes]]
            false_splits.add(((false < t).sum().item(), (false > t).sum().item()))
            for side, subset in ((before, writes[writes < t]), (after, writes[writes > t])):
                n = labels[subset].sum().item()
                side.add((n, len(subset) - n))
    for counts in (before, after):
        assert all(min(entry) > 0 for entry in counts)
        assert all(len(set(axis)) > 1 for axis in zip(*counts))
    # Neither side's false target count should determine the other.
    assert all(len(set(axis)) < len(false_splits) for axis in zip(*false_splits))
    control, revision = torch.tensor(hits).unflatten(0, (-1, 2)).unbind(1)
    paired = (control & revision).float().mean(0)
    accuracy = revision.float().mean(0)
    print(f"{regime} {length} {condition} "
          f"[first11, first tie, min tie, first, middle, lower middle, penultimate, last, timing] "
          f"paired {paired.tolist()} revision {accuracy.tolist()}")
    assert paired.max() <= .05
    assert accuracy.max() <= .15


def _rule_count_solver(x, query):
    """Infer a suffix change from the owner's rule count, ignoring both modalities."""
    owner = x[(x == RULE_QUERY).nonzero().item() + 1]
    openings = (x == RULE_OPEN).nonzero().flatten()
    owned = openings[x[openings + 1] == owner]
    bodies = x[owned[:, None] + torch.arange(1, 5)].tolist()
    old = next(a for _, _, a, b in bodies if a == b)
    new = next(b for _, _, a, b in bodies if a == old and a != b)
    # The original leak gave control two owner clauses and revision three.
    bindings = (x == BIND_OPEN).nonzero().flatten()
    matches = ((x[bindings + 1] == x[query - 2]) & (x[bindings + 2] == x[query - 1])
               & (x[bindings + 4] == old))
    locator = x[bindings[matches][0] + 3].item()
    return [locator, new if len(owned) >= 3 else old], dict(zip(owned.tolist(), bodies))


@pytest.mark.parametrize("regime", ["standard_revision", "residual_contention"])
@pytest.mark.parametrize("length", [4096, 16384])
@pytest.mark.parametrize("condition", [
    "global_rule_compatible", "global_rule_incompatible_perm", "global_rule_plus_local_churn",
])
def test_rule_owner_templates_match_and_blind_count_solver_fails(regime, length, condition):
    hits = []
    for batch in _audit_batches(regime, length, condition, 64):
        templates = []
        # Even the unrelated rule used to balance validity must have the
        # same position and body. Only two MOD_B choices may differ.
        control, revision = batch.tokens[::2], batch.tokens[1::2]
        changed = control != revision
        assert changed.sum(1).eq(2).all()
        assert control.roll(-1, 1)[changed].eq(RULE_OPEN).all()
        assert torch.equal(changed.int().argmax(1), batch.fork[::2])
        for x, gold in zip(batch.tokens, batch.gold_target_page.tolist()):
            prediction, owned = _rule_count_solver(x, batch.query_positions[0].item())
            hits.append(prediction == x[16 * gold + 1:16 * gold + 3].tolist())
            templates.append(owned)
        assert templates[::2] == templates[1::2]
        assert (batch.gold_target_page[::2] != batch.gold_target_page[1::2]).all()
        for c, r, owned in zip(control, revision, templates[::2]):
            assert any(torch.equal(c[t-2:t], r[t-2:t]) and
                       tuple(c[t-2:t].tolist()) in modality_pairs(False) for t in owned)
        for i, write in enumerate(batch.write_positions.tolist()):
            assert write - 4 in templates[i]
            pair = tuple(batch.tokens[i, write - 6:write - 4].tolist())
            assert pair in modality_pairs(i % 2 == 1)
    paired = sum(c and r for c, r in zip(hits[::2], hits[1::2])) / (len(hits) // 2)
    print(f"{regime} {length} {condition} rule-owner count paired {paired}")
    assert paired <= .10


@pytest.mark.parametrize("condition", [
    "global_rule_compatible", "global_rule_incompatible_perm", "global_rule_plus_local_churn",
])
def test_rule_opener_has_no_validity_advantage(condition):
    batch = generate_batch(12, seq_len=4096, seed=884, slice_name=condition)
    for tokens, labels, fork in zip(batch.tokens, batch.event_labels, batch.fork):
        binding, rule = [labels[(tokens == opener).nonzero().flatten() + 4]
                         for opener in (BIND_OPEN, RULE_OPEN)]
        assert rule.any() and (~rule).any()
        assert rule.sum() * len(binding) == binding.sum() * len(rule)
        if condition == "global_rule_plus_local_churn":
            writes = (tokens == BIND_OPEN).nonzero().flatten() + 4
            assert labels[writes[writes > fork]].sum() == 200


@pytest.mark.parametrize("length, pages", [(4096, 128), (16384, 512)])
def test_phase2_archive_identical_across_worlds_and_fork_outside_window(length, pages):
    kwargs = dict(seq_len=length, regime="residual_contention")
    batch = generate_batch(4, seed=17, **kwargs)
    x = batch.tokens
    assert torch.equal(x, generate_batch(4, seed=17, **kwargs).tokens)
    assert x.shape == (8, length) and x.dtype == torch.long
    assert 0 <= x.min() and x.max() < 512
    assert batch.num_pages == pages
    archive = x[:, :length // 2].reshape(8, pages, 16)
    assert torch.equal(archive[::2], archive[1::2])
    assert not torch.equal(archive[0], archive[2])
    assert (archive[..., 0] == REC_OPEN).all() and (archive[..., 3] == REC_SEP).all()
    ids = archive[..., 1:3]
    assert 128 <= ids.min() and ids.max() < 192
    assert all(row.unique(dim=0).size(0) == pages for row in ids)
    assert (archive[..., 4:8] >= 256).all() and (archive[..., 8:] < 64).all()
    assert torch.equal(batch.gold_payloads,
                       archive[torch.arange(8)[:, None], batch.gold_pages, 4:8] - 256)
    assert batch.query_positions[0] == length - 1
    assert (batch.query_positions.min() - batch.fork > 128).all()
    assert (batch.query_positions[0] - batch.fork >= 256).all()
    assert torch.equal(x[::2] != x[1::2], torch.arange(length) == batch.fork[::2, None])
    assert (batch.gold_pages[::2, 0] != batch.gold_pages[1::2, 0]).all()
    assert torch.equal(batch.gold_pages[::2, 1], batch.gold_pages[1::2, 1])
    rows, tag = (x == LOCAL_TAG_OPEN).nonzero(as_tuple=True)
    assert torch.equal(rows, torch.arange(8))
    lag = batch.query_positions[0] - tag
    assert ((32 <= lag) & (lag <= 64)).all()
    assert torch.equal(x[rows, tag + 1], x[:, -2])
    assert torch.equal(x[rows, tag + 2] - 192, batch.local_values)


@pytest.mark.parametrize("condition", [
    "single_alias_flip", "quoted_hypothetical_rejected", "lexical_distractor", "ood_aliases",
    "modality_only_counterfactual", "two_hop_chain", "correlated_keys", "ood_templates",
    "object_only", "no_revision",
])
def test_replay_aliases_from_tokens(condition):
    batch = generate_batch(6, seq_len=1024, seed=83, slice_name=condition)
    lo, hi = (112, 128) if condition == "ood_aliases" else (64, 112)
    aliases = batch.tokens[(64 <= batch.tokens) & (batch.tokens < 128)]
    assert lo <= aliases.min() and aliases.max() < hi
    for i, x in enumerate(batch.tokens.tolist()):
        records = {tuple(x[t + 1:t + 3]): t // 16 for t in range(0, 512, 16)}
        active = {}
        for t, token in enumerate(x):
            if token == BIND_OPEN and tuple(x[t - 2:t]) in modality_pairs(True):
                active[tuple(x[t + 1:t + 3])] = tuple(x[t + 3:t + 5])
        assert len(active) == 8 + int(condition == "two_hop_chain")
        if condition == "correlated_keys":
            assert len({alias for alias, _ in active}) == 1
        if condition == "ood_templates":
            assert all(192 <= rel < 256 and 64 <= alias < 112 for rel, alias in active)
        for j, t in enumerate(batch.query_positions.tolist()):
            assert x[t - 3] == QUERY_OPEN and x[t] == QUERY_CLOSE
            obj = active[tuple(x[t - 2:t])]
            if condition == "two_hop_chain" and j == 0:
                assert obj in active
                obj = active[obj]
            assert records[obj] == batch.gold_pages[i, j]
        fork = batch.fork[i].item()
        if condition in ("quoted_hypothetical_rejected", "no_revision"):
            assert batch.gold_pages[i, 0] == batch.stale_page[i]
        elif condition in ("single_alias_flip", "lexical_distractor", "ood_aliases"):
            # Both worlds also mention the destination under invalid modality.
            assert any(
                x[t] == BIND_OPEN and tuple(x[t - 2:t]) in modality_pairs(False)
                and x[t + 3:t + 5] == x[fork + 2:fork + 4]
                for t in range(2, len(x) - 5)
            )


def test_offset_lag_sweep_covers_all_chunk_offsets_and_short_gaps():
    for offset, lag in product(range(32), (1, 2, 4, 8, 16, 32, 128, 512)):
        batch = generate_batch(1, seed=offset + lag, slice_name="offset_and_lag_sweep",
                               offset=offset, lag=lag, regime="residual_contention")
        t = batch.write_positions[1].item()
        query = batch.query_positions[0].item()
        assert t % 32 == offset
        assert query - t - 5 == lag
        assert batch.tokens[1, t + 1] == BIND_CLOSE
        page = batch.gold_target_page[1]
        assert torch.equal(batch.tokens[1, t-1:t+1], batch.tokens[1].view(-1, 16)[page, 1:3])
        assert torch.equal(batch.tokens[1, t-3:t-1], batch.tokens[1, query-2:query])
        assert batch.tokens[1, query - 3] == QUERY_OPEN
        assert batch.event_labels[:, t].all()
        assert (batch.tokens[:, batch.query_positions] == QUERY_CLOSE).all()
        assert (batch.tokens == LOCAL_TAG_OPEN).sum(1).eq(1).all()


def test_sweep_budget_and_unique_offsets_per_chunk(monkeypatch):
    args = experiment.parse_args(["--pilot", "--device", "cpu", "--no-full-admission",
                                  "--no-read-norm"])
    assert (args.stress_pairs, args.sweep_pairs) == (64, 8)
    assert experiment.parse_args(["--confirm", "--stress-pairs", "3"]).sweep_pairs == 3
    smoke = experiment.parse_args(["--smoke", "--device", "cpu"])
    assert smoke.sweep_pairs == 2
    assert experiment.parse_args(["--smoke", "--sweep-pairs", "5"]).sweep_pairs == 5
    with pytest.raises(SystemExit):
        experiment.parse_args(["--pilot", "--sweep-pairs", "0"])

    def evaluate(model, args, regime, seed, pairs, condition, *, offset, lag, **kwargs):
        assert condition == "offset_and_lag_sweep" and pairs == args.sweep_pairs
        assert model.memory.full_admission == args.full_admission
        assert model.memory.use_read_norm == args.use_read_norm
        return dict.fromkeys(("paired_both_correct", "target_page_accuracy",
                              "paired_pages_both_correct", "conditional_copy_given_paired_pages",
                              "D_target", "D_collateral"), 0.), {}

    monkeypatch.setattr(experiment, "evaluate", evaluate)
    legacy = Phase2Model("A4", full_admission=False, use_read_norm=False)
    results = experiment.offset_and_lag_sweep(legacy, args, "standard_revision", 0)
    assert set(results) == {"1", "4", "16", "32"}
    for chunk, cells in results.items():
        assert all("conditional_copy_given_paired_pages" in cell for cell in cells)
        assert [(c["offset"], c["lag"]) for c in cells] == list(product(range(int(chunk)), LAGS))
    model = Phase2Model("A4", chunk_size=1)
    cells = experiment.offset_and_lag_sweep(model, smoke, "standard_revision", 0)["1"]
    assert [(c["offset_mod_32"], c["lag"]) for c in cells] == [(0, 1), (0, 32)]


@pytest.mark.parametrize("path", ["ABA", "ABC"])
def test_double_flip_within_one_write_chunk(path):
    batch = generate_batch(6, seq_len=1024, seed=47, slice_name="intra_chunk_double_flip",
                           double_flip=path)
    for i in range(1, 12, 2):
        x, fork = batch.tokens[i], batch.fork[i].item()
        assert (fork - 3) // 16 == (fork + 12) // 16
        assert x[fork] == x[fork + 8] == x[-3]
        assert batch.event_labels[i, [fork + 3, fork + 11]].all()
        old = x.view(-1, 16)[batch.stale_page[i], 1:3]
        middle, final = x[fork + 2:fork + 4], x[fork + 10:fork + 12]
        assert not torch.equal(old, middle) and not torch.equal(middle, final)
        assert torch.equal(old, final) == (path == "ABA")
        assert torch.equal(x.view(-1, 16)[batch.gold_pages[i, 0], 1:3], final)


@pytest.mark.parametrize("compatible", [True, False])
def test_global_rule_geometry(compatible):
    condition = "global_rule_compatible" if compatible else "global_rule_incompatible_perm"
    batch = generate_batch(6, seq_len=1024, seed=103, slice_name=condition)
    pages = batch.gold_pages
    assert torch.equal(pages[::2, 1], pages[1::2, 1])
    targets = pages[:, [0, 2, 3] if compatible else [0, 2]]
    assert (targets[::2] != targets[1::2]).all()
    if compatible:
        ids = batch.tokens.view(12, -1, 16)[torch.arange(12)[:, None], targets, 1:3]
        assert torch.equal(ids[::2, :, 0], ids[1::2, :, 0])
        assert (ids[:, :, 1] == ids[:, :1, 1]).all()
        assert all(row.unique().numel() == 3 for row in targets)
    else:
        assert torch.equal(targets[::2], targets[1::2].flip(1))


def _small_model(arm, **kwargs):
    return Phase2Model(arm, d_model=32, n_heads=2, ffn_hidden=64,
                       local_window=24, local_probe=True, **kwargs).eval()


@pytest.mark.parametrize("arm", ARMS)
def test_local_probe_does_not_change_any_other_initial_weight(arm):
    def initialize(probe):
        torch.random.default_generator.manual_seed(0)
        return Phase2Model(arm, local_probe=probe, use_read_norm=False).state_dict()

    standard, tagged = initialize(False), initialize(True)
    assert tagged.keys() == standard.keys() | {"local_head.weight", "local_head.bias"}
    for name, tensor in standard.items():
        assert tensor.shape == tagged[name].shape and tensor.dtype == tagged[name].dtype
        assert torch.equal(tensor.view(torch.uint8), tagged[name].view(torch.uint8)), name


def test_all_6_arms_forward_backward_and_parity():
    assert set(ARMS) == {"A0", "A1", *SERIAL}
    tokens = torch.randint(512, (2, 128))
    profiles, editable = {}, {}
    for arm in ARMS:
        torch.random.default_generator.manual_seed(91)
        model = Phase2Model(arm, local_probe=True)
        if arm == "A0":
            common = model.reader.state_dict()
        else:
            torch.testing.assert_close(model.reader.state_dict(), common, rtol=0, atol=0)
        if arm in ("A3", "A4"):
            editable[arm] = model
        profile = profiles[arm] = model.resource_profile(4096, 128)
        assert profile["trainable_params"] == sum(p.numel() for p in model.parameters() if p.requires_grad)
        floats = profile["persistent_state_floats_per_head"]
        assert profile["persistent_state_bytes_fp32"] == 4 * 4 * floats
        assert profile["archive_metadata_bytes_per_page"] == 128 * 4
        # Scan 128 addresses and fetch 16 keys and values exactly once.
        assert profile["remote_bytes_per_decode_token"] == (128 + 2 * 16) * 128 * 4
        larger = model.resource_profile(16384, 512)
        added = larger["bytes_read_per_decode_token"] - profile["bytes_read_per_decode_token"]
        assert added == (512 - 128) * 128 * 4
        if arm in SERIAL:
            assert profile["serial_recurrent_stages"] == profile["serial_sparse_stages"] == 1
            assert floats == (1 if arm == "A2" else 2) * 32**2
        out = model(tokens, positions=torch.tensor([127, 123]))
        assert out.payload_logits.shape == (2, 2, 4, 256)
        assert out.route_logits.shape == (2, 2, 4)
        assert out.local_logits.shape == (2, 2, 64)
        assert out.addresses.shape == (2, 4, 128)
        loss = sum(y.square().mean() for y in (out.payload_logits, out.route_logits, out.local_logits))
        assert torch.isfinite(loss)
        loss.backward()
        for name, parameter in model.named_parameters():
            assert parameter.grad is not None and parameter.grad.isfinite().all(), (arm, name)
    counts = [profiles[arm]["trainable_params"] for arm in SERIAL]
    assert max(counts) <= 1.08 * min(counts)
    a3, a4 = editable["A3"], editable["A4"]
    assert profiles["A3"] == profiles["A4"]
    assert "memory._eye" not in a4.state_dict()
    assert [(n, type(m)) for n, m in a3.named_modules()] == [(n, type(m)) for n, m in a4.named_modules()]
    torch.testing.assert_close(a3.state_dict(), a4.state_dict(), rtol=0, atol=0)


def test_admission_parameters_and_decode_budget():
    models = {arm: Phase2Model(arm) for arm in SERIAL}
    profiles = {arm: model.resource_profile(4096, 128) for arm, model in models.items()}
    counts = {arm: profile["trainable_params"] for arm, profile in profiles.items()}
    assert counts["A2"] == 540_973
    assert counts["A3"] == counts["A4"] == 556_578
    assert max(counts.values()) <= 1.035 * min(counts.values())
    for arm in SERIAL:
        assert abs(profiles[arm]["estimated_decode_flops"]
                   / profiles["A4"]["estimated_decode_flops"] - 1) <= .08
    mixer = models["A4"].memory
    assert mixer.admission_ctx.weight.shape == (128, 128)
    assert mixer.admission_stats.weight.shape == (32, 3) and mixer.admission_stats.bias is None
    assert mixer.admission_out.weight.shape == (1, 32)
    legacy = Phase2Model("A4", full_admission=False)
    assert isinstance(legacy.memory.admission, torch.nn.Sequential)
    assert legacy.memory.admission[0].weight.shape == (32, 35)
    # One full-width projection replaces four separate head-width projections.
    extra_macs = 128**2 + 4 * (3 * 32 + 32) - 4 * (35 * 32 + 32)
    assert (profiles["A4"]["estimated_decode_flops"]
            - legacy.resource_profile(4096, 128)["estimated_decode_flops"]) == 2 * extra_macs


@pytest.mark.parametrize("arm", ["A1", *SERIAL])
def test_all_recurrent_arms_can_disable_per_head_read_normalization(arm):
    mixer = _small_model(arm).memory
    assert isinstance(mixer.read_norm, torch.nn.RMSNorm)
    assert mixer.read_norm.weight.shape == (16,)
    fixed = _small_model(arm, use_read_norm=False).memory
    assert not any(isinstance(m, torch.nn.RMSNorm) for m in fixed.modules())
    fixed.load_state_dict({k: v for k, v in mixer.state_dict().items()
                           if not k.startswith("read_norm.")})
    x = torch.randn(2, 40, 32)
    observed = []
    with mixer.read_norm.register_forward_hook(lambda m, inputs, output: observed.append(output)):
        normalized, events, _, _ = mixer(x)
    linear, same_events, _, _ = fixed(x)
    assert len(observed) == 1 and torch.equal(events, same_events)
    assert not torch.equal(linear, normalized)


@pytest.mark.parametrize("local_probe", [False, True])
@torch.no_grad()
def test_standalone_reader_transfers_only_shared_parameters_and_preserves_routing(local_probe):
    reader = StandaloneCopyReader(32, 2, 64, 24, 16, local_probe=local_probe)
    whitelist = {"embedding", "second_norm", "reader", "second_ffn", "final", "payload"}
    if local_probe:
        whitelist.add("local_head")
    state = shared_reader_state_dict(reader)
    assert set(dict(reader.named_children())) == whitelist
    assert state.keys() == reader.state_dict().keys()
    digest = shared_reader_sha256(state)
    assert len(digest) == 64 and digest == shared_reader_sha256(dict(reversed(state.items())))
    batch = generate_batch(1, seq_len=512, seed=177,
                           regime="residual_contention" if local_probe else "standard_revision")
    tokens = batch.tokens[:1].repeat(2, 1)
    tokens[1, :256].view(-1, 16)[:, 4:8] ^= 255
    copy = torch.cat((tokens[:, :16], tokens[:, -4:]), dim=1)
    fine = []
    with reader.reader.semantic_kv.register_forward_pre_hook(lambda m, args: fine.append(args[0])):
        logits = reader(copy)
    assert torch.equal(fine[0][:, 0, 4:8], reader.embedding(copy[:, 4:8]))
    assert logits.shape == (2, 4, 256)
    assert not torch.equal(logits, reader(copy, query_perturbation=torch.randn(2, 1, 32)))
    for arm in ARMS:
        model = _small_model(arm)
        original = model.state_dict()
        keys = {key for key in original if key.split(".")[0] in whitelist}
        assert keys == state.keys()
        private = {k: v.clone() for k, v in original.items() if k not in keys}
        assert load_shared_reader_state_dict(model, state) == digest
        loaded = model.state_dict()
        assert all(torch.equal(loaded[k], v) for k, v in {**private, **state}.items())
        # A C1 state leaves the target's private local classifier untouched.
        exported = shared_reader_state_dict(model)
        assert shared_reader_sha256({k: exported[k] for k in state}) == digest
        if local_probe:
            assert shared_reader_sha256(exported) == digest
        result = model(tokens, batch.query_positions)
        assert torch.equal(*result.addresses) and torch.equal(*result.route_logits)
        assert not torch.equal(*result.payload_logits)
    with pytest.raises(ValueError):
        load_shared_reader_state_dict(model, {**state, "first_norm.weight": model.first_norm.weight})
    with pytest.raises(ValueError):
        load_shared_reader_state_dict(model, {k: v for k, v in state.items() if k != "final.weight"})
    if local_probe:
        for name in ("local_head.weight", "local_head.bias"):
            assert shared_reader_sha256({**state, name: state[name] + 1}) != digest
            with pytest.raises(ValueError):
                load_shared_reader_state_dict(model, {k: v for k, v in state.items() if k != name})
    state["final.weight"].add_(1)
    assert shared_reader_sha256(state) != digest
    assert shared_reader_sha256(shared_reader_state_dict(reader)) == digest


@torch.no_grad()
def test_joint_local_reader_matches_a4_without_first_block_updates():
    batch = generate_batch(2, seq_len=4096, seed=85, regime="residual_contention")
    suffix, archive = batch.tokens[:, -128:], batch.tokens[:, :16]
    positions = torch.tensor([127])
    reader = StandaloneCopyReader(32, 2, 64, local_probe=True)
    logits, attention = reader.forward_local(suffix, positions, archive=archive, return_attention=True)
    assert logits.shape == (4, 1, 64) and attention.shape == (4, 1, 2, 128)
    torch.testing.assert_close(attention.sum(-1), torch.ones(4, 1, 2))
    perturbed = reader.forward_local(suffix, positions, archive=archive, perturbation_scale=1.)
    assert not torch.equal(logits, perturbed)

    # With the residual FFN and memory updates zeroed, A4 has exactly the
    # standalone input to local RoPE, the remote reader and the fusion path.
    model = Phase2Model("A4", d_model=32, n_heads=2, ffn_hidden=64, local_probe=True)
    load_shared_reader_state_dict(model, shared_reader_state_dict(reader))
    model.memory.out.weight.zero_()
    model.first_ffn.net[-1].weight.zero_()
    model.first_ffn.net[-1].bias.zero_()
    full = model(torch.cat((archive, suffix), 1), positions + 16, num_pages=1)
    torch.testing.assert_close(logits, full.local_logits)


def test_joint_examples_use_unmodified_suffixes_and_cover_all_lags():
    count, seed = 256, 212344
    suffix, page, labels = experiment._local_examples(count, seed, "cpu")
    for i, length in enumerate((512, 768)):
        batch = generate_batch(count, seq_len=length, regime="residual_contention", seed=seed + i)
        rows = slice(i * count, (i + 1) * count)
        assert torch.equal(suffix[rows], batch.tokens[::2, -128:])
        assert torch.equal(page[rows], batch.tokens[::2, :16])
        assert torch.equal(labels[rows], batch.local_values[::2])
    lag = 127 - (suffix == LOCAL_TAG_OPEN).nonzero()[:, 1]
    assert lag[:count].unique().tolist() == list(range(32, 40))
    assert lag.unique().tolist() == list(range(32, 65))


@pytest.mark.parametrize("arm", ARMS)
@torch.no_grad()
def test_every_page_address_and_route_logit_is_payload_independent(arm):
    model = _small_model(arm)
    batch = generate_batch(1, seq_len=512, seed=17)
    pages = batch.num_pages
    # Replace one byte or all four, testing each page independently. Include
    # archive-time predictions and the full, causal post-archive trajectory.
    tokens = batch.tokens[:1].repeat(1 + 2 * pages, 1)
    rows = torch.arange(pages)
    offsets = rows * 16 + 4
    tokens[1 + rows, offsets + rows % 4] ^= 255
    tokens[1 + pages + rows[:, None], offsets[:, None] + torch.arange(4)] ^= 255
    out = model(tokens)
    for name in ("addresses", "route_logits"):
        values = getattr(out, name)
        assert torch.equal(values, values[:1].expand_as(values)), (arm, name)
    archive = model.prefill(tokens[:, :-1], num_pages=pages).archive
    for bank in (archive.keys, archive.values):
        assert (bank[1:] != bank[:1]).flatten(1).any(1).all()
    # Non-payload edits must still change the edited page and only that page.
    edited = tokens[:1].repeat(2, 1)
    edited[1, 16 + 1] ^= 1
    first, second = model(edited, positions=batch.query_positions).addresses
    assert torch.equal((first != second).any(-1), rows == 1)


@pytest.mark.parametrize("length,pages,lag", [(4096, 128, 1600), (4096, 40, 3003),
                                              (16384, 512, 4000)])
def test_long_range_edited_record_gradient_parity(length, pages, lag):
    # The standard 128-page prefix alone uses 2048 tokens. Use a shorter
    # prefix in one 4K stress test so the second ID is 3000 tokens back.
    batch = generate_batch(1, seq_len=length, num_pages=pages, lag=lag, seed=100_000_000)
    assert (batch.query_positions[0] - batch.fork == lag).all()
    norms = {}
    for arm in SERIAL:
        torch.random.default_generator.manual_seed(0)
        model = Phase2Model(arm)
        projections = []
        with model.memory.qkv.register_forward_hook(lambda m, args, out: projections.append(out)):
            out = model(batch.tokens, positions=batch.query_positions, num_pages=pages)
        objective = sum(loss_terms(out, batch).values())
        grad, = torch.autograd.grad(objective, projections[0])
        t = batch.fork[1] + 3
        assert t == batch.write_positions[1] and batch.event_labels[1, t]
        norms[arm] = grad[1, t].norm().item()
    print(f"length {length}, lag {lag}, gradient at edited second ID {norms}")
    assert all(value >= 1e-7 for value in norms.values()), norms
    assert max(norms.values()) <= 100 * min(norms.values()), norms


def test_long_horizon_initialization_for_gdn_and_slots():
    for arm in ("A1", "A2"):
        mixer = Phase2Model(arm).memory
        context = torch.randn(8, 128)
        retention = (-mixer.log_rate.exp() * F.softplus(mixer.decay(context))).exp()
        assert retention.min() >= .9985 and retention.max() <= .99995
        assert retention.min() < .999 and retention.max() > .9998
    slots = Phase2Model("A7").memory
    assert torch.equal(slots.write.bias, torch.full_like(slots.write.bias, -4.5))


@pytest.mark.parametrize("arm", ARMS)
@torch.no_grad()
def test_all_6_arms_strict_causal_invariance(arm):
    model = _small_model(arm)
    tokens = torch.randint(512, (1, 192))
    original = model(tokens)
    # The selected-row fast path must agree with full causal prefill across tiles.
    positions = torch.tensor([191, 125, 130])
    selected = model(tokens, positions=positions)
    for field in ("payload_logits", "route_logits", "local_logits"):
        torch.testing.assert_close(getattr(selected, field), getattr(original, field)[:, positions])
    for stop in (11, 37, 141):  # Partial first page, later page, partial post-archive chunk.
        changed = tokens.clone()
        changed[:, stop:] = (tokens[:, stop:] + 251) % 512
        new = model(changed)
        for name in ("route_logits", "payload_logits", "local_logits", "event_logits", "correction"):
            expected = getattr(original, name)
            if expected is not None:
                assert torch.equal(expected[:, :stop], getattr(new, name)[:, :stop]), (arm, stop, name)
        assert not torch.equal(original.payload_logits[:, -1], new.payload_logits[:, -1])


@pytest.mark.parametrize("arm", ["A3", "A4"])
@torch.no_grad()
def test_phase2_counterfactual_interventions_distinct(arm):
    model = _small_model(arm)
    x = torch.randint(512, (1, 128)).repeat(2, 1)
    fork, positions = torch.tensor([79, 79]), torch.tensor([127])
    # Controlled positive test. Change the donor state, visible local KV
    # and probe separately. With identical probes the state and correction
    # swaps can legitimately produce the same output.
    x[1, 79:94] = (x[1, 79:94] + 1) % 512
    x[1, 109:127] = (x[1, 109:127] + 2) % 512
    base = model(x, positions=positions)
    assert torch.equal(*base.addresses)
    swapped = {}
    for path in ("recurrent_state", "post_fork_kv", "address_correction"):
        intervention = "swap_" + path
        changed = model.forward_with_intervention(x, intervention, fork, positions=positions)
        assert torch.equal(changed.addresses, base.addresses)
        assert not torch.equal(changed.payload_logits, base.payload_logits)
        assert changed.intervention_input_l2_diff.shape == (2, 1)
        assert (changed.intervention_input_l2_diff > 0).all()
        duplicate = model.forward_with_intervention(x[:1].repeat(2, 1), intervention, fork,
                                                    positions=positions)
        torch.testing.assert_close(duplicate.payload_logits[0], base.payload_logits[0])
        assert not duplicate.intervention_input_l2_diff.any()
        swapped[path] = changed
    kv, state, shift = (swapped[p] for p in ("post_fork_kv", "recurrent_state", "address_correction"))
    assert torch.equal(kv.route_logits, base.route_logits)
    assert torch.equal(kv.correction, base.correction)
    assert not torch.equal(kv.local_output, base.local_output)
    assert torch.equal(shift.correction, base.correction.flip(0))
    torch.testing.assert_close(shift.intervention_input_l2_diff,
                               (base.correction - shift.correction).norm(dim=-1))
    assert not torch.equal(shift.route_logits, base.route_logits)
    assert not torch.equal(state.route_logits, base.route_logits)
    assert not torch.equal(state.correction, shift.correction)
    # Independently replay the donor through the preceding completed chunk,
    # then present the host query. This fixes the probe, projection gate and
    # residual input while transplanting the state read in the final chunk.
    hybrid = x.clone()
    hybrid[:, :112] = x.flip(0)[:, :112]
    replay = model(hybrid, positions=positions)
    memory = model.prefill(x[:, :112], num_pages=4).recurrent.state[0]
    expected_diff = (memory - memory.flip(0)).flatten(1).norm(dim=-1, keepdim=True)
    torch.testing.assert_close(state.intervention_input_l2_diff, expected_diff)
    assert torch.equal(replay.correction, state.correction)
    torch.testing.assert_close(replay.route_logits, state.route_logits)
    if arm == "A4":
        assert torch.equal(state.local_output, base.local_output)
        assert torch.equal(shift.local_output, base.local_output)
    else:
        # An A3 state intervention changes the query but must *not* take
        # the donor-derived historical KV that a full replay would create.
        assert not torch.equal(replay.local_output, state.local_output)


@torch.no_grad()
def test_kv_swap_obeys_the_cut_inside_visible_context():
    model = _small_model("A4")
    tokens = torch.randint(512, (4, 128))
    # Unlike ordinary pairs, donor and host differ even before the cut.
    # For A4 the local path is pointwise before local attention. Splicing
    # raw suffixes with the query token unchanged thus provides an oracle.
    fork = torch.tensor([110, 110, 120, 120])
    positions = torch.tensor([127, 115, 120])
    partner = torch.tensor([1, 0, 3, 2])
    donor = tokens[partner]
    assert (tokens[:, positions] != donor[:, positions]).all()
    with torch.no_grad():
        z = model.second_norm(model.first_ffn(model.embedding(tokens)))
        kv = model.reader.local.keys_values(z, torch.arange(128))
    result = model.forward_with_intervention(tokens, "swap_post_fork_kv", fork, positions=positions)
    for j, q in enumerate(positions):
        t = torch.arange(128)
        history = (t >= fork[:, None]) & (t < q) & (t > q - model.window)
        spliced = torch.where(history, donor, tokens)
        expected = model(spliced, positions=positions)
        assert torch.equal(result.local_output[:, j], expected.local_output[:, j])
        diff = torch.cat([(bank - bank[partner]) * history[:, None, :, None] for bank in kv], -1)
        torch.testing.assert_close(result.intervention_input_l2_diff[:, j], diff.flatten(1).norm(dim=1))
    assert not torch.equal(result.local_output, model(donor, positions=positions).local_output)
    host = model(tokens, positions=positions)
    assert torch.equal(result.route_logits, host.route_logits)
    assert torch.equal(result.addresses, host.addresses)


@pytest.mark.parametrize("arm", ["A3", "A4"])
@torch.no_grad()
def test_generated_near_fork_and_asymmetric_probe_controls(arm):
    model = Phase2Model(arm).eval()
    near = generate_batch(2, seq_len=1024, seed=313, lag=32)
    assert (near.query_positions[0] - near.fork == 32).all()
    results = model.interventions(near.tokens, near.fork, near.query_positions)
    base, kv = results["base"], results["swap_post_fork_kv"]
    assert (kv.intervention_input_l2_diff[:, 0] > 0).all()
    assert not torch.equal(base.local_output[:, 0], kv.local_output[:, 0])
    assert torch.equal(base.route_logits, kv.route_logits)
    assert not torch.equal(base.route_logits, results["swap_recurrent_state"].route_logits)

    probe = generate_batch(2, seq_len=1024, seed=314, asymmetric_probe=True)
    query = probe.query_positions[0]
    assert (probe.tokens[::2, query-2] != probe.tokens[1::2, query-2]).all()
    results = model.interventions(probe.tokens, probe.fork, probe.query_positions)
    state, correction = results["swap_recurrent_state"], results["swap_address_correction"]
    for intervention in (state, correction):
        assert (intervention.intervention_input_l2_diff[:, 0] > 0).all()
        assert not torch.equal(intervention.route_logits[:, 0], results["base"].route_logits[:, 0])
    assert not torch.equal(state.route_logits[:, 0], correction.route_logits[:, 0])


@pytest.mark.parametrize("arm", ["A1", "A2", "A7"])
@torch.no_grad()
def test_postwrite_state_intervention_distance_matches_cached_states(arm):
    model = _small_model(arm)
    tokens = torch.randint(256, (2, 128))
    positions = torch.tensor([107, 127])
    swap = model.forward_with_intervention(tokens, "swap_recurrent_state",
                                           torch.tensor([64, 64]), positions)
    for j, t in enumerate(positions):
        state = model.prefill(tokens[:, :t + 1], num_pages=4).recurrent.state[0]
        expected = (state - state.flip(0)).flatten(1).norm(dim=-1)
        torch.testing.assert_close(swap.intervention_input_l2_diff[:, j], expected)


def test_evaluation_reports_active_inputs_and_distinct_probe_effects():
    args = SimpleNamespace(stress_pairs=2, eval_batch_size=1, device="cpu", seq_len=1024)
    checks = intervention_controls(Phase2Model("A4"), args, "standard_revision", 17)
    near = checks["near_fork"]["interventions"]["swap_post_fork_kv"]
    assert near["intervention_input_l2_diff"] > 0 and near["local_output_l2_diff"] > 0
    asymmetric = checks["asymmetric_probe"]["interventions"]
    assert asymmetric["swap_recurrent_state"]["intervention_input_l2_diff"] > 0
    assert asymmetric["swap_address_correction"]["intervention_input_l2_diff"] > 0
    assert asymmetric["swap_address_correction"]["vs_state_route_l2_diff"] > 0


@torch.no_grad()
def test_interchange_measures_post_fusion_local_distributions_in_nats():
    batch = generate_batch(2, seq_len=512, seed=15, regime="residual_contention")
    outputs = _small_model("A4").interventions(batch.tokens, batch.fork, batch.query_positions)
    base, swapped = outputs["base"], outputs["swap_recurrent_state"]
    assert torch.equal(base.local_output, swapped.local_output)
    # Set known post-fusion predictions while holding pre-fusion outputs fixed.
    before = 2. * F.one_hot(batch.local_values, 64)
    after = 4. * F.one_hot(batch.local_values ^ torch.tensor([1, 0, 0, 1]), 64)
    base = base._replace(local_logits=before[:, None])
    swapped = swapped._replace(local_logits=after[:, None])
    effects = experiment._interchange(base, swapped, batch)
    expected = F.kl_div(after.double().log_softmax(-1), before.double().softmax(-1),
                        reduction="none").sum(-1)
    torch.testing.assert_close(effects["local_kl_swap"], expected)
    for key in ("local_kl_swap", "local_flip_rate", "local_accuracy_post_swap"):
        assert effects[key].isfinite().all() and (effects[key] >= 0).all()
    assert effects["local_flip_rate"].tolist() == [True, False, False, True]
    assert effects["local_accuracy_post_swap"].tolist() == [False, True, True, False]
    inactive = experiment._interchange(base, base, batch)
    assert not inactive["local_kl_swap"].any() and not inactive["local_flip_rate"].any()


@pytest.mark.parametrize("arm", ["A0", "A1", "A4"])
@torch.no_grad()
def test_distant_fork_cannot_reach_raw_local_kv(arm):
    batch = generate_batch(1, seq_len=768, seed=301)
    model = _small_model(arm)
    base = model(batch.tokens, positions=batch.query_positions)
    assert torch.equal(*base.addresses)
    assert torch.equal(*base.local_output)
    if arm in ("A0", "A1"):
        # The parallel GDN can affect payload outputs, never the router.
        assert torch.equal(*base.route_logits)
    else:
        swap = model.forward_with_intervention(batch.tokens, "swap_post_fork_kv",
                                               batch.fork, positions=batch.query_positions)
        assert torch.equal(swap.payload_logits, base.payload_logits)
        assert not swap.intervention_input_l2_diff.any()


@pytest.mark.parametrize("regime", ["standard_revision", "residual_contention"])
def test_phase2_identical_loss_fairness(regime):
    batch = generate_batch(1, seq_len=768, seed=55, regime=regime)
    for arm in ARMS:
        model = Phase2Model(arm, d_model=32, n_heads=2, ffn_hidden=64,
                            local_probe=regime == "residual_contention")
        out = model(batch.tokens, positions=batch.query_positions)
        basic = loss_terms(out, batch)
        assert set(basic) == {"task", "route"}
        task = F.cross_entropy(out.payload_logits.reshape(-1, 256), batch.gold_payloads.flatten())
        if regime == "residual_contention":
            task = task + F.cross_entropy(out.local_logits[:, 0], batch.local_values)
        route = F.cross_entropy(out.route_logits.flatten(0, 1), batch.gold_pages.flatten())
        torch.testing.assert_close(basic, {"task": task, "route": route})
        supervised = loss_terms(out, batch, aux_supervision="route_plus_event")
        if arm in SERIAL or arm == "A1":
            labels = batch.event_labels.unsqueeze(-1).expand_as(out.event_logits)
            event = F.binary_cross_entropy_with_logits(out.event_logits, labels.float())
            assert event.requires_grad
            torch.testing.assert_close(supervised, {**basic, "event": event})
        else:
            torch.testing.assert_close(supervised, basic)


def test_matched_local_loss_weight_and_classifier_gradients():
    batch = generate_batch(2, seq_len=512, seed=31, regime="residual_contention")
    model = _small_model("A4")
    out = model(batch.tokens, batch.query_positions)
    standard = loss_terms(out._replace(local_logits=None), batch)
    zero = loss_terms(out, batch, local_loss_weight=0.)
    one = loss_terms(out, batch, local_loss_weight=1.)
    torch.testing.assert_close(zero, standard, rtol=0, atol=0)
    torch.testing.assert_close(one, loss_terms(out, batch), rtol=0, atol=0)
    quarter = loss_terms(out, batch, local_loss_weight=.25)
    local = F.cross_entropy(out.local_logits[:, 0], batch.local_values)
    torch.testing.assert_close(quarter, {**standard, "task": standard["task"] + .25 * local})
    # Materialize zero for disconnected gradients when the local CE is absent.
    params = tuple(model.local_head.parameters())
    disabled = torch.autograd.grad(zero["task"], params, materialize_grads=True, retain_graph=True)
    enabled = torch.autograd.grad(one["task"], params)
    assert all(grad.abs().max().item() == 0. for grad in disabled)
    assert all(grad.isfinite().all() and grad.norm() > 0 for grad in enabled)


@pytest.mark.parametrize("calibrate", [False, True])
def test_only_joint_warmup_protects_local_reader_learning_rate(calibrate, monkeypatch):
    flags = ["--smoke", "--steps", "1", "--seq-len", "512", "--device", "cpu",
             "--regime", "residual_contention", "--reader-warmup", "--reader-lr-scale", ".15",
             "--local-loss-weight", "0"]
    args = experiment.parse_args(flags + (["--calibrate-local"] if calibrate else []))
    assert args.calibrate_local == calibrate and args.local_loss_weight == 0.
    model = _small_model("A4")
    initial = model.local_head.weight.detach().clone()
    adamw = torch.optim.AdamW
    rates = {}

    def observe_optimizer(*args, **kwargs):
        optimizer = adamw(*args, **kwargs)
        for group in optimizer.param_groups:
            rates.update(dict.fromkeys(group["params"], group["lr"]))
        return optimizer

    monkeypatch.setattr(torch.optim, "AdamW", observe_optimizer)
    experiment.train(model, args, args.regime, 100_000_000)
    assert torch.equal(model.local_head.weight, initial)
    slow = args.lr * args.reader_lr_scale
    assert rates[model.reader.role] == slow and rates[model.memory.out.weight] == args.lr
    for module in (model.reader.local, model.local_head):
        assert all(rates[p] == (slow if calibrate else args.lr) for p in module.parameters())


def test_path_c_cli_defaults_and_factorial_controls():
    flags = ["--smoke", "--device", "cpu"]
    defaults = experiment.parse_args(flags)
    assert defaults.full_admission and defaults.use_read_norm and not defaults.reader_warmup
    assert not defaults.calibrate_local and defaults.local_loss_weight == 1.
    joint = experiment.parse_args(["--standalone-joint-check", "--device", "cpu"])
    assert joint.seeds == [0] and joint.eval_pairs == 256 and joint.seq_len == 4096
    assert joint.reader_warmup and joint.calibrate_local and joint.regime == "residual_contention"
    for invalid in ("-0.01", "nan", "inf"):
        with pytest.raises(SystemExit):
            experiment.parse_args([*flags, "--local-loss-weight", invalid])
    assert defaults.lambda_a == 1. and defaults.soft_fraction == 0.
    assert not defaults.lexical_align and not defaults.stratified_event
    check = experiment.parse_args(["--standalone-reader-check", "--device", "cpu"])
    assert check.reader_warmup and check.seeds == [0]
    assert (check.steps, check.batch_size, check.eval_pairs, check.seq_len) == (240, 16, 256, 20)
    path = experiment.parse_args([*flags, "--aux-supervision", "path_c"])
    assert path.lexical_align and path.stratified_event and path.soft_fraction == .6
    for lexical, fraction in product((False, True), (0., .6)):
        options = [*flags, "--aux-supervision", "route_plus_event", "--stratified-event",
                   "--lambda-a", ".75", "--soft-fraction", str(fraction), "--reader-warmup"]
        args = experiment.parse_args(options + (["--lexical-align"] if lexical else []))
        assert args.lexical_align == lexical and args.soft_fraction == fraction
        assert args.stratified_event and args.reader_warmup and args.lambda_a == .75
    for invalid in ("-0.01", "1.01", "nan"):
        with pytest.raises(SystemExit):
            experiment.parse_args([*flags, "--soft-fraction", invalid])


def test_stage4b_settings_and_interactions():
    from remapkv.stage4b_canary import _interactions, _settings

    zero, one, original = map(_settings, ("matched_eta0", "matched_eta1", "original_standard"))
    for args in (zero, one, original):
        assert args.arms == ("A0", *SERIAL)
        assert (args.seed, args.seq_len, args.steps, args.batch_size) == (0, 4096, 2000, 4)
        assert (args.dev_pairs, args.eval_pairs, args.stress_pairs) == (512, 1024, 64)
        assert args.full_admission and not args.use_read_norm and args.num_local_prefix_blocks == 0
        assert args.reader_warmup and (args.lr, args.reader_lr_scale) == (.003, .15)
        assert args.aux_supervision == "path_c" and args.soft_fraction == 0.
        assert args.lexical_align and args.stratified_event
        assert (args.lambda_r, args.lambda_e, args.lambda_a) == (1., 2., 1.)
    assert original.regime == "standard_revision" and not original.local_probe
    assert not original.calibrate_local
    for eta, matched in enumerate((zero, one)):
        assert matched.regime == "residual_contention" and matched.local_probe
        assert matched.calibrate_local and matched.local_loss_weight == eta
    scores = {
        "matched_eta0": {"A2": .2, "A3": .5, "A4": .4, "A7": .3},
        "matched_eta1": {"A2": .6, "A3": .4, "A4": .6, "A7": .5},
    }
    assert _interactions(scores) == pytest.approx({"A2": -.2, "A3": .3, "A7": 0.})


def test_stage4b_matched_training_replays_tagged_inputs_across_dev_evaluations():
    from remapkv.stage4b_canary import DEV_SEED, TRAIN_SEED, _settings

    initial = _small_model("A4", use_read_norm=False).state_dict()
    trials = []
    for condition in ("matched_eta0", "matched_eta1"):
        args = _settings(condition, "cpu")
        args.seq_len, args.steps = 512, 2
        model = _small_model("A4", use_read_norm=False)
        model.load_state_dict(initial)
        inputs, checkpoints = [], []

        def observe(module, args):
            if module.training:
                inputs.append(args[0].clone())

        def dev(step, current):
            assert current.training
            stats, _ = experiment.evaluate(current, args, args.regime, DEV_SEED, 1, stage4b=True)
            assert math.isfinite(stats["route_ce"])
            checkpoints.append(step)

        with model.register_forward_pre_hook(observe):
            experiment.train(model, args, args.regime, TRAIN_SEED, on_step=dev)
        assert checkpoints == [1, 2] and len(inputs) == 2 and model.training
        assert all((tokens == LOCAL_TAG_OPEN).any(-1).all() for tokens in inputs)
        assert torch.equal(model.local_head.weight, initial["local_head.weight"]) == (
            args.local_loss_weight == 0.)
        trials.append(inputs)
    assert all(torch.equal(a, b) for a, b in zip(*trials))


def test_joint_check_rejects_failed_calibration(monkeypatch):
    def failed(*args, **kwargs):
        return {}, {"passed": False}

    monkeypatch.setattr(experiment, "standalone_joint_reader_warmup", failed)
    with pytest.raises(SystemExit, match="Stage C1B"):
        experiment._checked_reader("cpu", 0, calibrate_local=True)


def test_stage4b_plateau_requires_both_final_intervals():
    from remapkv.stage4b_canary import _plateau

    panel = [{"step": step, "paired_both_correct": y, "route_ce": ce}
             for step, y, ce in ((500, .05, 3.), (1000, .25, 2.), (1500, .60, 1.02),
                                 (1750, .61, 1.), (2000, .60, .96))]
    assert _plateau(panel)["passed"]
    for index, key, value in ((2, "paired_both_correct", .64), (4, "paired_both_correct", .58),
                              (2, "route_ce", .94), (4, "route_ce", 1.06)):
        changed = [row.copy() for row in panel]
        changed[index][key] = value
        assert not _plateau(changed)["passed"]


@torch.no_grad()
def test_stage4b_final_evaluation_keeps_pair_order_and_nuisance_mass():
    from remapkv.stage4b_canary import FINAL_SEED, _final_evaluation, _settings

    args = _settings("matched_eta0", "cpu")
    args.seq_len, args.eval_batch_size, args.eval_pairs = 512, 2, 3
    model = Phase2Model("A4", local_probe=True, use_read_norm=False).eval()
    # Make the last, partial minibatch distinguishable from the first.
    last = generate_batch(1, seq_len=512, regime=args.regime, seed=FINAL_SEED + 2)
    model.local_head.bias[last.local_values[0]] = 100.
    primary, effects, mass = _final_evaluation(model, args)
    expected = []
    for start, count in ((0, 2), (2, 1)):
        batch = generate_batch(count, seq_len=512, regime=args.regime, seed=FINAL_SEED + start)
        out = model(batch.tokens, batch.query_positions)
        row = _metrics(out, batch)
        row["route_ce"] = F.cross_entropy(out.route_logits.flatten(0, 1),
                                           batch.gold_pages.flatten(), reduction="none")
        expected.append(row)
    for name, metric in (("paired_page_hit", "paired_pages_both_correct"),
                         ("paired_copy_exact", "paired_both_correct"),
                         ("local_rev_hit", "local_probe_accuracy"),
                         ("local_ctrl_hit", "local_control_accuracy")):
        assert primary[name] == torch.cat([row[metric] for row in expected]).tolist()
        assert all(isinstance(hit, bool) for hit in primary[name])
    assert primary["local_rev_hit"] == [False, False, True]
    assert primary["route_ce"] == pytest.approx(experiment._aggregate(expected)["route_ce"])
    assert set(effects) == {"swap_post_fork_kv", "swap_recurrent_state", "swap_address_correction"}
    for effect in effects.values():
        for key in ("local_kl_swap", "local_flip_rate", "local_accuracy_post_swap"):
            values = torch.tensor(effect["per_pair"][key], dtype=torch.float64)
            assert values.shape == (3, 2) and values.isfinite().all()
            assert effect[key] == pytest.approx(values.mean().item())
    assert mass["nuisance_total"] == mass["archive_header"] + mass["filler"] + mass["rejected_clause"]
    json.dumps([primary, effects, mass], allow_nan=False)


@pytest.mark.parametrize("length", [512, 4096, 16384])
def test_event_groups_have_equal_weight_independent_of_length(length):
    tokens = torch.zeros(2, length, dtype=torch.long)
    tokens[:, 10] = BIND_OPEN
    tokens[:, [20, 30, 40]] = RULE_OPEN
    labels = torch.zeros_like(tokens, dtype=torch.bool)
    labels[:, 14] = True
    rejected = tokens.roll(4, 1) == RULE_OPEN
    background = ~(labels | rejected)
    logits = torch.full((2, length, 3), -3.)
    logits[labels], logits[rejected] = -1., 2.
    loss = experiment.stratified_event_loss(logits.requires_grad_(), tokens, labels)
    expected = F.softplus(torch.tensor([1., 2., -3.])).mean()
    torch.testing.assert_close(loss, expected)
    grad, = torch.autograd.grad(loss, logits)
    totals = torch.stack([grad[group].abs().sum() for group in (labels, rejected, background)])
    torch.testing.assert_close(totals, torch.sigmoid(torch.tensor([1., 2., -3.])) / 3)


@pytest.mark.parametrize("opener,label", [(0, False), (RULE_OPEN, False), (BIND_OPEN, True)])
def test_stratified_event_skips_empty_groups(opener, label):
    tokens = torch.full((2, 12), opener)
    labels = torch.full_like(tokens, label, dtype=torch.bool)
    logits = torch.randn(2, 12, 4, requires_grad=True)
    actual = experiment.stratified_event_loss(logits, tokens, labels)
    expected = F.binary_cross_entropy_with_logits(logits, labels[..., None].expand_as(logits).float())
    torch.testing.assert_close(actual, expected)
    assert torch.autograd.grad(actual, logits)[0].isfinite().all()


@torch.no_grad()
def _lexical_reference(model, batch, out, projections):
    # Explicitly enumerate clauses and pages to check the fixed-shape training path.
    q, k, v = (x.unflatten(-1, (model.heads, -1)) for x in projections.chunk(3, -1))
    mse, matches, ce = [], [], []
    for i, tokens in enumerate(batch.tokens):
        positions = batch.query_positions
        writes = (tokens == BIND_OPEN).nonzero().flatten() + 4
        queries = tokens[positions[:, None] + torch.tensor([-2, -1])]
        subjects = tokens[writes[:, None] + torch.tensor([-3, -2])]
        same = (queries[:, None] == subjects).all(-1)
        similarity = F.cosine_similarity(q[i, positions, None], k[i, writes][None], dim=-1)
        mse.append((similarity - same[..., None].float()).square().flatten(0, 1))
        matches.append(same.flatten())
        if model.serial:
            records = tokens[:16 * batch.num_pages].view(-1, 16)[:, 1:3]
            headers = {tuple(pair): p for p, pair in enumerate(records.tolist())}
            pages = torch.tensor([headers.get(tuple(tokens[t-1:t+1].tolist()), -100)
                                  for t in writes])
            value = v[i, writes]
            if model.arm in ("A3", "A4"):
                value = F.normalize(value, dim=-1)
            if model.use_read_norm:
                value = model.memory.read_norm(value)
            shift = model.memory.out(value.flatten(-2))
            if model.arm != "A4":
                shift = model.reader.remote_q(model.second_norm(model.first_ffn(shift)))
            scores = shift @ out.addresses[i].T / math.sqrt(model.width)
            ce.append(F.cross_entropy(scores, pages, reduction="none")[pages >= 0])
    mse, matches = torch.cat(mse), torch.cat(matches)
    losses = {"qk": (mse[matches].mean() + mse[~matches].mean()) / 2}
    if ce:
        losses["va"] = torch.cat(ce).mean()
    return losses


@pytest.mark.parametrize("arm,norm,condition", [
    *((arm, True, "two_hop_chain") for arm in ARMS),
    ("A4", False, "correlated_keys"),
])
def test_lexical_alignment_is_raw_only_and_includes_rejected_clauses(arm, norm, condition):
    # The first hop points to an alias. Correlated keys differ only in relation.
    batch = generate_batch(2, seq_len=512, seed=28, slice_name=condition)
    model = _small_model(arm, use_read_norm=norm)
    if model.memory is None:
        assert experiment.lexical_alignment_losses(model, batch, None, None) == {}
        return
    features = []
    with model.memory.qkv.register_forward_hook(lambda m, inputs, y: features.append(y)):
        out = model(batch.tokens, batch.query_positions)
    projections, = features
    actual = experiment.lexical_alignment_losses(model, batch, out, projections)
    expected = _lexical_reference(model, batch, out, projections)
    torch.testing.assert_close(actual, expected)
    assert all(torch.isfinite(v) and v.requires_grad for v in actual.values())
    perturbed = replace(batch, gold_pages=(batch.gold_pages + 1) % batch.num_pages,
                        gold_payloads=batch.gold_payloads ^ 255, event_labels=~batch.event_labels)
    raw = SimpleNamespace(tokens=batch.tokens, num_pages=batch.num_pages,
                          query_positions=batch.query_positions)
    for probe in (perturbed, raw):
        other = experiment.lexical_alignment_losses(model, probe, out, projections)
        torch.testing.assert_close(actual, other, rtol=0, atol=0)
    writes = batch.tokens.roll(4, 1) == BIND_OPEN
    grad, = torch.autograd.grad(sum(actual.values()), projections)
    assert grad.isfinite().all()
    q, k, v = grad.chunk(3, -1)
    assert q[:, batch.query_positions].norm() > 0 and k[writes].norm(dim=-1).min() > 0
    assert not k[~writes].any() and not v[~writes].any()
    if model.serial:
        assert v[writes & batch.event_labels].norm() > 0
        assert v[writes & ~batch.event_labels].norm() > 0
    else:
        assert not v.any()
    empty = replace(batch, tokens=batch.tokens.masked_fill(batch.tokens == BIND_OPEN, 0))
    losses = experiment.lexical_alignment_losses(model, empty, out, projections)
    assert all(value.item() == 0 for value in losses.values())


@pytest.fixture
def deterministic_cuda():
    # Even eager vs eager can differ after AdamW amplifies CUDA reduction noise.
    previous = torch.get_deterministic_debug_mode()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.set_deterministic_debug_mode(previous)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires CUDA")
@pytest.mark.parametrize("arm", ["A0", "A2", "A4", "A7"])
@pytest.mark.parametrize("regime", ["standard_revision", "residual_contention"])
@pytest.mark.parametrize("supervision", ["route_only", "route_plus_event", "path_c"])
def test_cuda_graph_matches_eager_train_and_evaluate(
        arm, regime, supervision, monkeypatch, deterministic_cuda):
    # Each query count needs two warmups and at least two replays per routing
    # mode. Sweep batches also change the positions within the Q=2 bucket.
    monkeypatch.setattr(experiment, "TRAIN_MIX", (
        experiment.PRIMARY, "global_rule_compatible", "offset_and_lag_sweep", "global_rule_compatible",
    ))
    path_c = supervision == "path_c"
    steps = 20 if path_c else 12
    options = ["--pilot", "--steps", str(steps), "--device", "cuda", "--regime", regime,
               "--aux-supervision", supervision, "--eval-batch-size", "2"]
    if path_c:
        options += ["--soft-fraction", ".5", "--stratified-event", "--lexical-align"]
    fast = experiment.parse_args(options)
    slow = experiment.parse_args([*options, "--no-cuda-graph"])
    fast.seq_len = slow.seq_len = 512
    eager = Phase2Model(arm, local_probe=regime == "residual_contention").cuda()
    graphed = Phase2Model(arm, local_probe=regime == "residual_contention").cuda()
    graphed.load_state_dict(eager.state_dict())

    replays = Counter()
    replay = torch.cuda.CUDAGraph.replay

    def count_replay(graph):
        replays[id(graph)] += 1
        return replay(graph)

    monkeypatch.setattr(torch.cuda.CUDAGraph, "replay", count_replay)
    expected = experiment.train(eager, slow, regime, 100_000_000)
    assert not replays
    actual = experiment.train(graphed, fast, regime, 100_000_000)
    assert len(replays) == (4 if path_c else 2) and min(replays.values()) >= 2
    assert len(actual) == len(expected) == steps
    assert [r["step"] for r in actual if "gradient_cosines" in r] == [1, steps // 2 + 1, steps]
    assert [r["soft_routing"] for r in actual] == [path_c and i < steps // 2 for i in range(steps)]
    if path_c:
        terms = {"task", "route"} if arm == "A0" else {"task", "route", "event", "qk", "va"}
        assert all(record["terms"].keys() == terms for record in actual)
    assert max(abs(a["loss"] - b["loss"]) for a, b in zip(actual, expected)) < 1e-4
    differences = [(a.detach() - b.detach()).abs().max()
                   for a, b in zip(graphed.parameters(), eager.parameters())]
    assert torch.stack(differences).max().item() < 1e-4

    # Use the same trained weights to isolate inference, including fresh
    # key projections on each replay and an eager final partial batch.
    for condition in (experiment.PRIMARY, "object_only"):
        replays.clear()
        expected, _ = experiment.evaluate(graphed, slow, regime, 110_000_000, 9, condition)
        assert not replays
        actual, _ = experiment.evaluate(graphed, fast, regime, 110_000_000, 9, condition)
        assert len(replays) == 1 and sum(replays.values()) >= 2
        assert actual.keys() == expected.keys()
        assert ("same_binding_key_cosine" in actual) == (arm != "A0")
        for key, value in expected.items():
            if value is None:
                assert actual[key] is None
            else:
                assert abs(actual[key] - value) < 1e-5, key


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires CUDA")
def test_path_c_captures_both_routing_modes_at_4096(monkeypatch, deterministic_cuda):
    args = experiment.parse_args(["--smoke", "--device", "cuda", "--steps", "10",
                                  "--aux-supervision", "path_c", "--soft-fraction", ".5"])
    monkeypatch.setattr(experiment, "TRAIN_MIX", (experiment.PRIMARY,))
    calls = Counter()
    replay = torch.cuda.CUDAGraph.replay

    def count(graph):
        calls[id(graph)] += 1
        return replay(graph)

    monkeypatch.setattr(torch.cuda.CUDAGraph, "replay", count)
    history = experiment.train(Phase2Model("A4").cuda(), args, "standard_revision", 100_000_000)
    assert len(calls) == 2 and min(calls.values()) >= 2
    assert [row["soft_routing"] for row in history] == [True] * 5 + [False] * 5
    assert all(math.isfinite(row["loss"]) for row in history)


@torch.no_grad()
def test_shared_nope_page_and_fine_attention_use_same_corrected_query():
    reader = NoPESparseRemotePlusLocalAttention(32, 4, 16, 16)
    states = torch.randn(2, 128, 32)
    pos = torch.tensor([120, 127])
    kv = reader.local.keys_values(states, torch.arange(128))
    archive = reader.archive(states, 4, states[:, :64])
    x = states[:, pos]
    shift = torch.randn_like(x)
    mixed, scores, local = reader(x, pos, kv, archive, correction=shift)
    q = reader.remote_q(x) + shift
    reference = q @ archive.addresses.mT / (32 ** .5)
    torch.testing.assert_close(scores, reference)
    # Select exactly one page with the full query before splitting heads.
    index = torch.arange(2)[:, None], reference.argmax(-1)
    k, v = (bank[index].reshape(2, 2, 16, 4, 8) for bank in (archive.keys, archive.values))
    weights = (q.reshape(2, 2, 1, 4, 8) * k).sum(-1).div(8 ** .5).softmax(2)
    remote = (weights.unsqueeze(-1) * v).sum(2)
    both = torch.cat((local.reshape(2, 2, 4, 8), remote), -1)
    expected = torch.einsum("bthd,hdf->bthf", both, reader.fuse)
    torch.testing.assert_close(mixed, reader.mix(expected.flatten(-2)))


def test_oracle_override_only_selects_page_and_soft_routing_is_differentiable():
    batch = generate_batch(1, seq_len=512, seed=580)
    model = _small_model("A4").train()
    inputs = batch.tokens, batch.query_positions
    hard = model(*inputs)
    oracle = model(*inputs, oracle_pages=batch.gold_pages)
    assert torch.equal(oracle.route_logits, hard.route_logits)
    assert not torch.equal(oracle.payload_logits, hard.payload_logits)
    replay = model(*inputs, oracle_pages=hard.route_logits.argmax(-1))
    assert torch.equal(replay.payload_logits, hard.payload_logits)
    soft = model(*inputs, soft_routing=True)
    assert torch.equal(soft.route_logits, hard.route_logits)
    loss = F.cross_entropy(soft.payload_logits.reshape(-1, 256), batch.gold_payloads.flatten())
    gradients = torch.autograd.grad(loss, (soft.route_logits, model.reader.address.weight))
    for grad in gradients:
        assert grad.isfinite().all() and grad.norm() > 0
    with pytest.raises(ValueError):
        model(*inputs, soft_routing=True, oracle_pages=batch.gold_pages)
    with pytest.raises(ValueError):
        model(batch.tokens, torch.tensor([0]), oracle_pages=torch.zeros(2, 1, dtype=torch.long))
    model.eval()
    with pytest.raises(ValueError):
        model(*inputs, soft_routing=True)
    assert torch.equal(model(*inputs).payload_logits, hard.payload_logits)


def test_oracle_copy_fast_fit_on_four_distinct_pages_at_one_query():
    # A repeated-batch optimization check. The CUDA control separately
    # measures generalization to unseen 32-bit payloads and new archives.
    batch = generate_batch(1, seq_len=512, seed=0)
    model = Phase2Model("A4", d_model=64, n_heads=4, ffn_hidden=128)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.015)
    positions = batch.query_positions[:1].expand(4)
    selected = torch.arange(4).expand(2, 4)
    expected = batch.tokens[:, :64].reshape(2, 4, 16)[:, :, 4:8] - 256
    for _ in range(10):
        out = model(batch.tokens, positions, oracle_pages=selected)
        loss = F.cross_entropy(out.payload_logits.reshape(-1, 256), expected.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    assert torch.equal(out.payload_logits.argmax(-1), expected)


def test_short_control_pairs_require_modality_and_copy_fresh_payloads():
    train, *_ = short_control_batch(32, seq_len=512, seed=17, device="cpu", stratified=True)
    for rows, valid in ((train[::2], False), (train[1::2], True)):
        edits = set()
        for x in rows.tolist():
            last = max(i for i, symbol in enumerate(x) if symbol == BIND_OPEN)
            edits.add((x[-3], tuple(x[last-2:last])))
        assert edits == set(product(range(64, 68), modality_pairs(valid)))
    tokens, pos, pages, expected = short_control_batch(128, seq_len=512, seed=90, device="cpu")
    assert pos.tolist() == [511]
    # All records are equally frequent. The only change is a modality
    # flip whose interpretation requires the other modality token.
    assert (pages[::2] != pages[1::2]).all() and pages.unique().numel() == 16
    assert (tokens[::2] != tokens[1::2]).sum(-1).eq(1).all()
    assert expected.unique(dim=0).size(0) == len(tokens)
    initial = {alias: set() for alias in range(64, 68)}
    destinations = set()
    for i, x in enumerate(tokens.tolist()):
        archive = {tuple(x[t+1:t+3]) for t in range(0, 256, 16)}
        assert len(archive) == 16
        active, counts = {}, Counter()
        last = max(t for t, token in enumerate(x) if token == BIND_OPEN)
        for t, symbol in enumerate(x):
            if symbol == BIND_OPEN:
                record = tuple(x[t+3:t+5])
                assert record in archive
                counts[record] += 1
                if t == last:
                    assert len(active) == len(set(active.values())) == 4
                    assert record not in active.values()
                    destinations.add(record)
                    for (alias, _), old in active.items():
                        initial[alias].add(old)
                if tuple(x[t-2:t]) in modality_pairs(True):
                    active[tuple(x[t+1:t+3])] = record
        assert sorted(counts.values()) == [2] * 5
        start = 16 * pages[i].item()
        assert active[tuple(x[-3:-1])] == tuple(x[start+1:start+3])
        assert (expected[i] + 256).tolist() == x[start+4:start+8]
    assert min(map(len, [destinations, *initial.values()])) > 110


def test_short_control_alias_and_final_validity_lookup_fails():
    # Fit the auditor's table on disjoint training episodes. Give the
    # solver a second guess (most likely page) for absent composite IDs.
    def key(x):
        last = max(t for t, token in enumerate(x) if token == BIND_OPEN)
        return x[-3], tuple(x[last-2:last]) in modality_pairs(True)

    train, _, pages, _ = short_control_batch(2048, seq_len=512, seed=2000,
                                             device="cpu", stratified=True)
    ids, locations = {}, {}
    for x, page in zip(train.tolist(), pages.tolist()):
        k = key(x)
        ids.setdefault(k, Counter())[tuple(x[16*page+1:16*page+3])] += 1
        locations.setdefault(k, Counter())[page] += 1
    assert len(ids) == 8
    hits = []
    for start in range(0, 128, 8):
        rows, _, _, payloads = short_control_batch(8, seq_len=512, seed=20_000_000 + start,
                                                  device="cpu")
        for x, expected in zip(rows.tolist(), (payloads + 256).tolist()):
            k = key(x)
            archive = {tuple(x[t+1:t+3]): t // 16 for t in range(0, 256, 16)}
            page = archive.get(ids[k].most_common(1)[0][0], locations[k].most_common(1)[0][0])
            hits.append(x[16*page+4:16*page+8] == expected)
    control, revision = torch.tensor(hits).view(-1, 2).unbind(1)
    print(f"Alias + XOR table exact {sum(hits)}/256, paired {(control & revision).sum()}/128")
    assert max(control.float().mean(), revision.float().mean()) <= .15
    assert (control & revision).float().mean() <= .15


def test_gdn_chunk_wy_against_tokenwise_reference():
    state = torch.randn(2, 3, 8, 8)
    q, k, v = torch.randn(3, 2, 3, 16, 8).unbind()
    k = F.normalize(k, dim=-1)
    k[:, :, 6:9] = k[:, :, 4:5]
    decay = torch.rand(2, 3, 16) * .8 + .19
    beta = torch.rand_like(decay)
    beta[..., 7:9] = torch.tensor([0., 1.])
    actual_state, actual_reads = gdn_chunk_wy(state.clone(), q, k, v, decay, beta)
    expected = []
    for t in range(16):
        key = k[:, :, t, :, None]
        state = decay[..., t, None, None] * state
        delta = v[:, :, t, :, None] - state @ key
        state = state + beta[..., t, None, None] * delta @ key.mT
        expected.append(state @ q[:, :, t, :, None])
    torch.testing.assert_close(actual_state, state, rtol=1e-4, atol=2e-6)
    torch.testing.assert_close(actual_reads, torch.cat(expected, -1).mT, rtol=1e-4, atol=2e-6)


@pytest.mark.parametrize("full_admission,read_norm", product((False, True), repeat=2))
@torch.no_grad()
def test_mode_s_replay_matches_batch001_sequential_reference(full_admission, read_norm):
    mixer = _small_model("A4", chunk_size=1, full_admission=full_admission,
                         use_read_norm=read_norm).memory
    x = torch.randn(2, 19, 32)
    if full_admission:
        calls = []
        with mixer.admission_ctx.register_forward_hook(lambda m, args, y: calls.append(y.shape)):
            shift, logits, _, cache = mixer(x)
        assert calls == [x.shape]
    else:
        shift, logits, _, cache = mixer(x)
    context, _ = mixer._context(x, None)

    def split(z):
        return z.reshape(2, 19, 2, 16).transpose(1, 2)

    def admission(features, support, response, innovation):
        signals = torch.stack((support, response, innovation), -1)
        if full_admission:
            return mixer.admission_out(F.silu(features + mixer.admission_stats(signals))).squeeze(-1)
        return mixer.admission(torch.cat((features, signals), -1)).squeeze(-1)

    q, k, v = map(split, mixer.qkv(context).chunk(3, -1))
    blank = torch.zeros(2, 2, 16, 16)
    features = mixer.admission_ctx(context) if full_admission else context
    ref = mode_s_forward(blank, blank, q, F.normalize(q, dim=-1), k, v, split(features),
                         torch.eye(16), admission, tau=.4, max_frob_norm=16.)
    torch.testing.assert_close(cache.state, (ref.M, ref.G))
    torch.testing.assert_close(logits, ref.logits.transpose(1, 2))
    read = mixer.read_norm(ref.r) if read_norm else ref.r
    expected = mixer.out(mixer.gamma(context).sigmoid() * read.transpose(1, 2).reshape_as(x))
    torch.testing.assert_close(shift, expected)


@torch.no_grad()
def test_slot_update_matches_independent_chronological_soft_overwrites():
    mixer = _small_model("A7").memory
    state = torch.randn(2, 2, 16, 32)
    q, k, v, assignments = torch.randn(4, 2, 2, 11, 16)
    write = torch.randn(2, 2, 11)
    actual, y, _, _, _ = mixer._slots_chunk((state,), q, k, v, write, assignments, False)
    outputs = []
    for i in range(11):
        weight = write[:, :, i, None].sigmoid() * assignments[:, :, i].softmax(-1)
        candidate = torch.cat((k[:, :, i], v[:, :, i]), -1)
        state = torch.lerp(state, candidate.unsqueeze(-2), weight.unsqueeze(-1))
        keys, vals = state.chunk(2, -1)
        scores = 4 * (keys * q[:, :, i, None]).sum(-1)
        outputs.append((scores.softmax(-1).unsqueeze(-1) * vals).sum(-2))
    torch.testing.assert_close(actual[0], state)
    torch.testing.assert_close(y, torch.stack(outputs, 2))


def test_key_diagnostics_on_orthogonal_aliases():
    batch = generate_batch(2, seq_len=768, seed=345)
    raw = torch.zeros(4, 768, 8)
    for i, tokens in enumerate(batch.tokens):
        events = batch.event_labels[i].nonzero().flatten()
        aliases = tokens[events - 3]
        raw[i, events] = F.one_hot(aliases.unique(return_inverse=True)[1], 8).float()
    info = _key_geometry(raw, batch, heads=1)
    for name, expected in (("same_binding_key_cosine", 1.), ("different_binding_key_cosine", 0.),
                           ("initial_key_gram_effective_rank", 8.), ("initial_key_collision_rate", 0.)):
        torch.testing.assert_close(info[name], torch.full_like(info[name], expected))


def test_object_only_pairs_keep_binding_fixed_and_key_geometry_compares_both_worlds():
    batch = generate_batch(8, seq_len=1024, seed=21, slice_name="object_only")
    x = batch.tokens
    t = batch.write_positions[::2]
    changed = x[::2] != x[1::2]
    index = torch.arange(x.size(1))
    assert not (changed & ~((index == t[:, None]-1) | (index == t[:, None]))).any()
    assert changed.any(-1).all()
    assert (batch.gold_target_page[::2] != batch.gold_target_page[1::2]).all()
    # Negate only the revised object's key, leaving all earlier keys fixed.
    # A within-world initial-vs-final comparison would average to zero.
    raw = torch.zeros(len(x), x.size(1), 8)
    rows = torch.arange(len(x))
    raw[rows[:, None], batch.initial_positions] = torch.eye(8)
    raw[rows, batch.write_positions, 0] = 1
    raw[rows[1::2], t, 0] = -1
    info = _key_geometry(raw, batch, heads=1, object_only=True)
    assert (info["same_binding_key_cosine"] == -1).all()


@pytest.mark.parametrize("length,pages", [(4096, 128), (16384, 512)])
@torch.no_grad()
def test_l_minus_one_cached_prefill_requires_boundary_and_keeps_last_page(length, pages):
    batch = generate_batch(1, seq_len=length, seed=387)
    model = _small_model("A4")
    tokens = batch.tokens[:1]
    with pytest.raises((ValueError, TypeError)):
        model.prefill(tokens[:, :-1])
    cache = model.prefill(tokens[:, :-1], num_pages=batch.num_pages)
    assert all(bank.size(1) == pages for bank in cache.archive)
    step = model.decode_step(tokens[:, -1], cache)
    full = model(tokens, positions=batch.query_positions[:1])
    assert step.route_logits.shape == (1, 1, pages)
    torch.testing.assert_close(step.route_logits, full.route_logits, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(step.payload_logits, full.payload_logits, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("arm, extra", [(a, 0) for a in ARMS] + [("A4", 2)])
@torch.no_grad()
def test_cached_decode_crosses_chunk_boundary(arm, extra):
    model = _small_model(arm, num_local_prefix_blocks=extra)
    tokens = torch.randint(512, (2, 128))
    positions = torch.arange(111, 128)
    full = model(tokens, positions=positions)
    cache = model.prefill(tokens[:, :-17], num_pages=4)
    steps = [model.decode_step(token, cache) for token in tokens[:, -17:].unbind(1)]
    for name in ("route_logits", "payload_logits", "local_logits"):
        actual = torch.cat([getattr(out, name) for out in steps], dim=1)
        torch.testing.assert_close(actual, getattr(full, name), rtol=1e-4, atol=1e-5)


def _runs(competitor, *, ms=1., degradation=2., length=4096, pairs=2048):
    rows = []
    for arm, seed in product(SERIAL, range(len(competitor))):
        accuracy = {"A4": .5, "A2": .25, "A3": competitor[seed], "A7": .30}[arm]
        base = 100_000_000 * (seed + 1)
        rows.append({
            "arm": arm, "seed": seed, "regime": "standard_revision",
            "eval_pairs": pairs, "data_seeds": {
                "training": base, "primary": base + (10_000_000 if length == 4096 else 20_000_000),
            },
            "resource_profile": {
                "remote_bytes_per_decode_token": 4096, "estimated_decode_flops": 1024,
                "trainable_params": 1024, "serial_recurrent_stages": 1, "serial_sparse_stages": 1,
            },
            "trained": {"primary": {"paired_both_correct": accuracy,
                                    "payload_exact_accuracy": 1.,
                                    "control_payload_accuracy": accuracy,
                                    "unrelated_degradation_pp": degradation}},
            "decode": {"ms_per_token": ms if arm == "A4" else 1.},
        })
    return rows


def test_gate2_compares_all_three_with_paired_seed_ci():
    rows = _runs([.43, .44, .45], pairs=512)
    gate = gate2(rows, eval_pairs=512)
    assert gate["strongest_competitor"] == "A3"
    assert gate["status"] == "PILOT_3SEED_PRELIMINARY"
    assert gate["quality_route"] and not gate["efficiency_route"]
    # Three paired seed differences of 7, 6 and 5 pp. Student t with df=2.
    summary = gate["comparisons"]["A3"]["accuracy_difference_pp"]
    assert summary["mean"] == pytest.approx(6.)
    assert summary["ci95"] == pytest.approx([3.51586, 8.48414], abs=1e-4)
    assert gate2(rows, smoke=True)["status"] == "HOLD"
    assert gate2(rows[:-1])["status"] == "HOLD"
    for weak in (_runs([.31, .45, .56]), _runs([.44] * 3, degradation=2.01)):
        pilot = gate2(weak, seq_len=16384, eval_pairs=2048)
        assert pilot["status"] == "PILOT_3SEED_PRELIMINARY"
        assert not pilot["quality_route"]
    assert gate2(_runs([.505] * 3, ms=.84), eval_pairs=2048)["efficiency_route"]
    assert not gate2(_runs([.505] * 3, ms=.86), eval_pairs=2048)["efficiency_route"]
    assert not gate2(_runs([.52] * 3, ms=.84), eval_pairs=2048)["efficiency_route"]
    a4 = next(row for row in rows if row["arm"] == "A4")
    a4["resource_profile"]["remote_bytes_per_decode_token"] *= 2
    assert not gate2(rows, eval_pairs=512)["quality_route"]


def test_gate2_confirmation_requires_paired_evidence_at_both_lengths():
    pilot = "PILOT_3SEED_PRELIMINARY"
    quality = [.43, .44, .45, .43, .45]
    first = _runs(quality)
    rows = _runs(quality, length=16384)
    prior = gate2(first, seq_len=4096, eval_pairs=2048)
    assert prior["status"] == pilot
    assert gate2(rows, seq_len=16384, eval_pairs=2048)["status"] == pilot
    weak = _runs([.50] * 5, length=16384)
    for incomplete in (gate2(_runs(quality, pairs=2047), eval_pairs=2047),
                       gate2(_runs([.44] * 3), eval_pairs=2048),
                       gate2(first, eval_pairs=2048, smoke=True)):
        assert gate2(rows, seq_len=16384, eval_pairs=2048, prior_4k=incomplete)["status"] == pilot
    for underpowered in (_runs([.44] * 3), _runs([.44] * 4)):
        assert gate2(underpowered, seq_len=16384, eval_pairs=2048, prior_4k=prior)["status"] == pilot
    assert gate2(first, seq_len=16384, eval_pairs=2048, prior_4k=prior)["status"] == pilot
    assert gate2(rows, seq_len=16384, eval_pairs=2047, prior_4k=prior)["status"] == pilot
    assert gate2(rows, seq_len=16384, prior_4k=prior)["status"] == pilot
    assert gate2(rows, seq_len=16384, eval_pairs=2048, prior_4k=prior)["status"] == "GATE2_CONFIRMED_PASS"
    leaked = _runs(quality, length=16384)
    leaked[0]["data_seeds"]["training"] = leaked[0]["data_seeds"]["primary"] + 5
    assert gate2(leaked, seq_len=16384, eval_pairs=2048, prior_4k=prior)["status"] == pilot
    assert gate2(weak, seq_len=16384, eval_pairs=2048, prior_4k=prior)["status"] == "GATE2_CONFIRMED_STOP"
    # Perfect revision-only guesses with no correct controls cannot win.
    for row in rows:
        if row["arm"] == "A4":
            row["trained"]["primary"].update(control_payload_accuracy=0., paired_both_correct=0.)
    assert gate2(rows, seq_len=16384, eval_pairs=2048, prior_4k=prior)["status"] == "GATE2_CONFIRMED_STOP"


@pytest.mark.parametrize("first,second,verdict", [
    ("quality", "efficiency", "STOP"), ("efficiency", "quality", "STOP"),
    ("efficiency", "efficiency", "PASS"), ("neither", "quality", "STOP"),
])
def test_gate2_requires_the_same_route_at_both_lengths(first, second, verdict):
    def runs(route, length):
        return _runs([.44 if route == "quality" else .50] * 5,
                     ms=.84 if route == "efficiency" else 1., length=length)

    prior = gate2(runs(first, 4096), eval_pairs=2048)
    assert prior["quality_route"] == (first == "quality")
    assert prior["efficiency_route"] == (first == "efficiency")
    rows = runs(second, 16384)
    result = gate2(rows, seq_len=16384, eval_pairs=2048, prior_4k=prior)
    assert result["quality_route"] == (second == "quality")
    assert result["efficiency_route"] == (second == "efficiency")
    assert result["status"] == "GATE2_CONFIRMED_" + verdict
    if verdict == "STOP":
        rows[0]["decode"]["ms_per_token"] = None
        incomplete = gate2(rows, seq_len=16384, eval_pairs=2048, prior_4k=prior)
        assert incomplete["status"] == "PILOT_3SEED_PRELIMINARY"


@pytest.mark.parametrize("competitor", experiment.COMPETITORS)
def test_gate2_local_guard_applies_to_both_routes(competitor):
    rows = _runs([.44] * 3, ms=.84)
    for row in rows:
        row["regime"] = "residual_contention"
        value = .81 if row["arm"] == competitor else .80
        row["trained"]["primary"]["local_probe_accuracy"] = value
    at_margin = gate2(rows, eval_pairs=2048)
    assert at_margin["quality_route"] and at_margin["efficiency_route"]
    comparison = at_margin["comparisons"][competitor]
    assert comparison["local_probe_difference_pp"]["mean"] == pytest.approx(-1.)
    assert comparison["local_noninferiority"]
    for row in rows:
        if row["arm"] == competitor:
            row["trained"]["primary"]["local_probe_accuracy"] += .0001
    beyond = gate2(rows, eval_pairs=2048)
    assert not beyond["quality_route"] and not beyond["efficiency_route"]
    assert not beyond["comparisons"][competitor]["local_noninferiority"]
    del rows[0]["trained"]["primary"]["local_probe_accuracy"]
    assert gate2(rows, eval_pairs=2048)["status"] == "HOLD"


def test_gate2_copy_metrics_pool_hits_and_intersect_the_same_pairs_across_serial_arms():
    # Each digit stores 2*H + Y for one pair. Only pairs 0 and 1 of seed 0
    # are retrieved correctly by every serial arm.
    outcomes = {"A4": ("3230", "3000"), "A3": ("2303", "0300"),
                "A2": ("3320", "3300"), "A7": ("3333", "0000")}
    rows = _runs([.44, .44], pairs=4)
    for row in rows:
        code = outcomes[row["arm"]][row["seed"]]
        values = torch.tensor(list(map(int, code)))
        pair = {"paired_both_correct": values % 2 == 1, "paired_pages_both_correct": values >= 2}
        metrics = experiment._aggregate([pair], retain_pairs=True)
        assert metrics["paired_outcomes"] == code
        row["trained"]["primary"].update(metrics)
    report = gate2(rows, eval_pairs=4)
    assert report["common_hit_pairs"] == 2
    pooled = report["copy_metrics"]["A4"]
    assert pooled["paired_pages_both_correct"] == .5
    assert pooled["paired_both_correct"] == 3 / 8
    assert pooled["conditional_copy_given_paired_pages"] == .75
    assert pooled["common_hit_copy_accuracy"] == .5
    assert report["copy_metrics"]["A7"]["common_hit_copy_accuracy"] == 1.
    rows[0]["data_seeds"]["primary"] += 1
    unpaired = gate2(rows, eval_pairs=4)
    assert unpaired["common_hit_pairs"] is None
    assert unpaired["copy_metrics"]["A4"]["common_hit_copy_accuracy"] is None


def test_gate2_load_prior_checks_new_protocol_fields_and_supports_legacy_defaults(monkeypatch):
    args = experiment.parse_args(["--confirm", "--seq-len", "16384", "--prior-4k", "prior.json",
                                  "--device", "cpu", "--regime", "standard_revision"])
    fields = dict(full_admission=False, use_read_norm=False, reader_warmup=True,
                  local_loss_weight=0., calibrate_local=True,
                  lambda_a=.25, lexical_align=True, stratified_event=True, soft_fraction=.4)
    legacy = {k: v for k, v in vars(args).items() if k not in fields}
    prior = {"run_type": "confirmation", "regime": args.regime, "hardware": "cpu",
             "arguments": {**legacy, "seq_len": 4096}, "runs": _runs([.44] * 5)}
    monkeypatch.setattr(experiment, "Path", lambda path: SimpleNamespace(read_text=lambda: json.dumps(prior)))
    assert experiment.load_prior(args, "cpu")["quality_route"]
    for field, mismatch in fields.items():
        prior["arguments"][field] = mismatch
        with pytest.raises(ValueError):
            experiment.load_prior(args, "cpu")
        del prior["arguments"][field]
    args.reader_warmup = prior["arguments"]["reader_warmup"] = True
    hashes = {seed: f"{seed + 1:064x}" for seed in args.seeds}
    prior["reader_warmups"] = [
        dict(seed=seed, passed=True, payload_exact_accuracy=1., shared_reader_sha256=digest,
             held_out_examples=256, perturbation_scale=1., steps=240, archives_per_batch=16)
        for seed, digest in hashes.items()
    ]
    for run in prior["runs"]:
        run["shared_reader_sha256"] = hashes[run["seed"]]
    assert experiment.load_prior(args, "cpu")["reader_hashes"] == hashes
    prior["runs"][0]["shared_reader_sha256"] = hashes[1]
    with pytest.raises(ValueError):
        experiment.load_prior(args, "cpu")


def test_conditional_copy_pools_counts_and_handles_no_paired_page_hits():
    def score(pages, copied):
        batch = generate_batch(len(pages), seq_len=512, seed=18)
        out = _small_model("A4")(batch.tokens, batch.query_positions)
        selected, payload = batch.gold_pages.clone(), batch.gold_payloads.clone()
        selected[::2, 0] ^= ~torch.tensor(pages)
        payload[1::2, 0, 0] ^= ~torch.tensor(copied)
        return _metrics(out._replace(route_logits=F.one_hot(selected, batch.num_pages).float(),
                                     payload_logits=F.one_hot(payload, 256).float()), batch)

    first = score([True], [True])
    second = score([True, True, True, False], [False, False, False, True])
    result = experiment._aggregate([first, second])
    assert result["paired_pages_both_correct"] == 4 / 5
    assert result["paired_both_correct"] == 2 / 5
    assert result["conditional_copy_given_paired_pages"] == 1 / 4
    no_hits = experiment._aggregate([score([False], [True])])
    assert no_hits["conditional_copy_given_paired_pages"] is None
    json.dumps(no_hits, allow_nan=False)


def test_paired_exact_metric_demands_all_four_bytes_in_both_worlds():
    batch = generate_batch(3, seq_len=512)
    out = _small_model("A4")(batch.tokens, batch.query_positions)
    answers = batch.gold_payloads.clone()
    answers[0, 0, 3] ^= 1
    answers[3, 0, 0] ^= 1
    scores = _metrics(out._replace(payload_logits=F.one_hot(answers, 256).float()), batch)
    assert scores["payload_exact_accuracy"].tolist() == [True, False, True]
    assert scores["control_payload_accuracy"].tolist() == [False, True, True]
    assert scores["paired_both_correct"].tolist() == [False, False, True]
