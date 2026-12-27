"""Raw Phase II episodes. Only Phase2Batch.tokens enters the model.

Time is absolute including the archive. Rows alternate control and revision.
Primary pairs differ only in the subject of the fork clause. All task
labels, including write supervision, are kept separate from the input stream.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor


VOCAB_SIZE = 512
PAGE_SIZE = 16
LOCAL_WINDOW = 128
CHUNK_SIZE = 16
LAGS = (1, 2, 4, 8, 16, 32, 128, 512)
CHURN = 200
SHORT_ALIASES = 4
SHORT_CLAUSES = 2 * (SHORT_ALIASES + 1)  # Each ID has one false twin.
(
    PAD, REC_OPEN, REC_SEP, REC_CLOSE, BIND_OPEN, BIND_CLOSE,
    MOD_A0, MOD_A1, MOD_A2, MOD_A3, MOD_B0, MOD_B1, MOD_B2, MOD_B3,
    QUERY_OPEN, QUERY_CLOSE, LOCAL_TAG_OPEN, LOCAL_QUERY, RULE_OPEN, RULE_QUERY,
) = range(20)
FILLER_START = 20
ALIAS_START, OOD_START, ID_START, REL_START, BYTE_START = 64, 112, 128, 192, 256
REGIMES = ("standard_revision", "residual_contention")
SLICES = (
    "single_alias_flip", "global_rule_compatible", "global_rule_incompatible_perm",
    "quoted_hypothetical_rejected", "lexical_distractor", "intra_chunk_double_flip",
    "ood_aliases", "modality_only_counterfactual", "two_hop_chain",
    "correlated_keys", "global_rule_plus_local_churn", "offset_and_lag_sweep",
    "ood_templates", "object_only", "no_revision",
)


def modality_pairs(binding: bool) -> tuple[tuple[int, int], ...]:
    """Indices 0/1 are positive and 2/3 negative on each axis.

    Each token has the same marginal mass under the two classes. A sign
    mismatch denotes non-binding speech (quoted, hypothetical or rejected).
    No extra token indicates whether the clause is operative.
    """
    return tuple(
        (MOD_A0 + a, MOD_B0 + b) for a in range(4) for b in range(4)
        if (a // 2 == b // 2) == binding
    )


_ASSERT, _NONBIND = modality_pairs(True), modality_pairs(False)


@dataclass(frozen=True)
class Phase2Batch:
    tokens: Tensor           # [2B,L]
    event_labels: Tensor     # [2B,L], writes at the second ID component
    fork: Tensor             # [2B], first difference (candidate subject for no_revision)
    gold_pages: Tensor       # [2B,Q], target, unaffected, then extra dependents
    gold_payloads: Tensor    # [2B,Q,4], byte classes 0..255
    query_positions: Tensor  # [Q], indices of QUERY_CLOSE in the same order
    local_values: Tensor     # [2B], classes 0..63, or -1 if disabled
    stale_page: Tensor       # [2B], initial target page
    num_pages: int
    initial_positions: Tensor  # [2B,8], first writes for the eight bindings
    write_positions: Tensor    # [2B], second ID component of the fork clause

    @property
    def gold_target_page(self) -> Tensor:
        return self.gold_pages[:, 0]


def _records(rng, p, slice_name):
    """Sample unique composite identifiers independently of page order.

    A rule transposes two suffixes for aliases sharing its relation. Compatible
    records have distinct locators and all move from suffix a to b. In the
    negative control the first two dependents must swap the same two pages.
    """
    order = rng.permutation(p)
    if not slice_name.startswith("global_rule_"):
        ids = rng.choice(4096, p, replace=False)
        # Draw the destination uniformly among all pages except the old one,
        # then allocate distinct unrelated initial bindings from the remainder.
        destinations = [order[8]]
    else:
        a, b = rng.choice(64, 2, replace=False)
        i, j, k = rng.choice(64, 3, replace=False) * 64
        if slice_name != "global_rule_incompatible_perm":
            reserved = [i+a, j+a, k+a, i+b, j+b, k+b]
            destinations = order[8:11]
            used = order[[0, 3, 4, 8, 9, 10]]
        else:
            reserved = [i+a, i+b, k+a, k+b]
            destinations = order[[3, 0, 8]]
            used = order[[0, 3, 4, 8]]
        available = np.setdiff1d(np.arange(4096), reserved)
        ids = np.empty(p, dtype=np.int64)
        ids[used] = reserved
        ids[np.setdiff1d(order, used)] = rng.choice(available, p - len(used), replace=False)
    return ID_START + np.stack(divmod(ids, 64), axis=-1), order, destinations


def _clause_budget(rng, slice_name, capacity, pages):
    """Number of distinct composite IDs and mentions per ID."""
    if slice_name.startswith("global_rule_"):
        count = 10 if capacity < 384 else 12
        if slice_name == "global_rule_plus_local_churn" and capacity >= 384:
            if capacity >= 2048:
                return count, 19
            # Eight rules, with space for the local tag and query suffix.
            return count, (capacity - LOCAL_WINDOW - 64) // (count * 8)
        return count, 2
    if capacity < 384:
        return 11, 2
    if capacity < 512:
        return 10, 3
    if slice_name in ("single_alias_flip", "modality_only_counterfactual"):
        # Enough distinct alternatives for broad, independent draws on
        # either side. Each ID still gets exactly three mentions.
        return min(pages, 48, (capacity - LOCAL_WINDOW) // 24), 3
    # Leave room for up to four mentions per ID and a two-hop link.
    limit = min(pages, 14, (capacity - LOCAL_WINDOW - 8) // 32)
    count = rng.integers(10, limit + 1)
    repeats = 4 if slice_name == "lexical_distractor" else rng.integers(3, 5)
    return count, repeats


def _timing(rng, positions, length, capacity, lag, diff, width, sweep, full_churn):
    """Reserve non-overlapping space for the update, local tag and queries.

    The two regimes use the same boundaries. Without an explicit lag, the
    actual fork is drawn after the counts on both sides have been sampled.
    """
    if lag is not None:
        start = positions[0] - lag - (11 if sweep else diff)
        tag = positions[0] - 32
        if start + width <= tag:
            return start, start, tag, tag
        tag = min(tag, start - 3)
        end = positions.min() - (6 if len(positions) == 4 else 4)
        return start, tag, end, tag

    reserve = 40 if capacity < 384 or full_churn else LOCAL_WINDOW
    tag = positions[0] - rng.integers(32, min(65, reserve))
    latest = positions[0] - diff - min(256, capacity // 2)
    if width == 2 * 8:
        latest -= latest % CHUNK_SIZE
    return None, latest, length - reserve, tag


def _episode(rng, x, events, gold, positions, slice_name, regime, restore, p, lag,
             asymmetric_probe):
    length, prefix = x.shape[-1], p * PAGE_SIZE
    capacity = length - prefix
    rule = slice_name.startswith("global_rule_")
    churn = slice_name == "global_rule_plus_local_churn"
    full_churn = churn and capacity >= 2048
    double = slice_name == "intra_chunk_double_flip"
    chain = slice_name == "two_hop_chain"
    ood = slice_name == "ood_templates"
    modality = slice_name == "modality_only_counterfactual"
    object_only = slice_name == "object_only"
    sweep = slice_name == "offset_and_lag_sweep"
    unchanged = slice_name in ("quoted_hypothetical_rejected", "no_revision")
    lo, hi = (OOD_START, ID_START) if slice_name == "ood_aliases" else (ALIAS_START, OOD_START)
    aliases = lo + rng.choice(hi - lo, 10, replace=False)
    rel, other_rel = REL_START + rng.choice(64, 2, replace=False)
    relations = np.full(8, rel)
    if rule:
        relations[[1, 2, 5, 6, 7]] = other_rel
    if slice_name == "correlated_keys":
        # Eight distinct keys share an entity. The relation alone varies.
        aliases[:8] = aliases[0]
        relations = REL_START + rng.choice(64, 8, replace=False)
        rel = relations[0]
    ids, order, destinations = _records(rng, p, slice_name)
    initial, new = order[:8], destinations[0]

    stream = x[0]
    stream[:] = rng.integers(FILLER_START, ALIAS_START, length)
    archive = stream[:prefix].reshape(p, PAGE_SIZE)
    archive[:, 0], archive[:, 3] = REC_OPEN, REC_SEP
    archive[:, 1:3] = ids
    archive[:, 4:8] = rng.integers(BYTE_START, VOCAB_SIZE, (p, 4))

    # Scatter unstructured mentions throughout the background.
    starts = np.arange(prefix, length - LOCAL_WINDOW - 16, 16)
    starts += rng.integers(0, 13, len(starts))
    stream[starts] = rng.integers(lo, hi, len(starts))
    stream[starts + 1] = rng.integers(REL_START, BYTE_START, len(starts))
    stream[starts[:, None] + [2, 3]] = ids[rng.integers(p, size=len(starts))]

    def key(i):
        fields = [aliases[i], relations[i]]
        return fields[::-1] if ood else fields

    def clause(subject, obj, binding=True, opener=BIND_OPEN):
        a, b = (_ASSERT if binding else _NONBIND)[rng.integers(8)]
        return [a, b, opener, *subject, *obj, BIND_CLOSE]

    # Allocate a fixed multiplicity to every participating composite ID.
    # Consume these tickets for initial bindings, changes, twins and noise
    # alike. Thus no maximum-frequency ID stands out in either world.
    count, repeats = _clause_budget(rng, slice_name, capacity, p)
    pool = list(order[:count]) * repeats

    def bind(i, page, valid=True):
        pool.remove(page)
        return clause(key(i), ids[page], valid)

    before = [bind(i, page) for i, page in enumerate(initial)]
    after = []
    # Opposite assertions plus twins with their B tokens exchanged certify
    # non-separability even on the bags of complete clauses in one episode.
    i, j = rng.choice(np.arange(1, 8), 2, replace=False)
    if (before[i][0] - MOD_A0) // 2 == (before[j][0] - MOD_A0) // 2:
        before[j][0] = MOD_A0 + ((before[j][0] - MOD_A0) ^ 2)
        before[j][1] = MOD_B0 + ((before[j][1] - MOD_B0) ^ 2)
    twin_i, twin_j = before[i].copy(), before[j].copy()
    twin_i[1], twin_j[1] = twin_j[1], twin_i[1]
    before.extend([twin_i, twin_j])
    pool.remove(initial[i])
    pool.remove(initial[j])

    # The fork has separate control and revision bodies. No label or
    # annotation is ever written into the stream.
    if rule:
        a, b = ids[initial[0], 1], ids[new, 1]
        owner, other = [aliases[8], rel], [aliases[9], rel]
        before.append(clause(owner, [a, a], opener=RULE_OPEN))
        change = clause(owner, [a, b], False, RULE_OPEN)
        revision = change.copy()
        revision[1] = MOD_B0 + ((change[1] - MOD_B0) ^ 2)
        # Flip the opposite way on an unrelated rule after the fork. This
        # preserves both the template at every position and the fraction
        # of valid RULE_OPEN clauses in each world.
        def unrelated_rule():
            return clause(other, rng.choice(64, 2) + ID_START, opener=RULE_OPEN)

        after.append(unrelated_rule())
        decoys = [clause(owner, [a, rng.integers(ID_START, REL_START)], False, RULE_OPEN)]
        if full_churn:
            # 228 bindings + 24 rules at 4K require one more slot than
            # fits before the tag. The gap after the tag holds a full rule.
            stream[-29:-21] = unrelated_rule()
            decoys.extend(unrelated_rule() for _ in range(19))
        elif churn and capacity >= 384:
            decoys.extend(unrelated_rule() for _ in range(4))
    else:
        decoys = []
        target = 0 if modality or object_only else 1
        change = bind(target, new, not (modality or unchanged))
        revision = change.copy()
        if modality:
            alternatives = [pair for pair in _ASSERT
                            if pair[0] != change[0] and pair[1] != change[1]]
            revision[:2] = alternatives[rng.integers(len(alternatives))]
        elif object_only:
            change[5:7] = ids[initial[0]]
            # A one-object intervention necessarily changes two counts by
            # one. Give both objects identical backgrounds, and include
            # distractors at both counts so neither world has a unique mode.
            pool.remove(initial[0])
            pool.remove(order[9])
        elif slice_name != "no_revision":
            revision[3:5] = key(0)
        if unchanged:
            destinations = [initial[0]]
        if chain:
            # The queried alias points to a key (alias, relation), which
            # points to the record. Alias IDs and record IDs are disjoint.
            before.append(clause([aliases[8], rel], key(0)))
    changes, revisions = [change], [revision]
    if double:
        final = initial[0] if restore else order[9]
        changes.append(bind(1, final))
        revisions.append(changes[1].copy())
        revisions[1][3] = aliases[0]
        destinations = [final]
    diff = next((i for i, (u, v) in enumerate(zip(change, revision)) if u != v), 3)

    width = 8 * len(changes)
    start, before_end, end, tag = _timing(
        rng, positions, length, capacity, lag, diff, width, sweep, full_churn
    )
    room_after = (end - start - width) // 8 if start is not None else len(pool)

    def take_page(exclude):
        choices = [page for page in pool if page != exclude]
        return choices[rng.integers(len(choices))]

    # Random valid updates touch only unqueried bindings. Shuffle their
    # timestamps below, preserving the first write for each binding.
    spare = rng.permutation([1, 5, 6, 7] if rule else [3, 4, 5, 6, 7])
    n_pre = rng.integers(0, 3)
    if sweep:
        n_pre = min(n_pre, max(0, (before_end - prefix) // 8 - len(before)))
    n_post = min(rng.integers(1, 4), max(0, room_after - len(after) - (0 if rule else 1)))
    if churn and capacity >= 384:
        # 209/228 valid bindings and 22/24 valid rules at benchmark lengths.
        # The scaled stressor has 3/4 valid for each opener.
        n_pre = 1 if full_churn else 2
        n_post = CHURN if full_churn else count * repeats * 3 // 4 - 8 - n_pre
    elif rule:
        # Half the binding clauses and half the rule clauses are operative.
        n_pre = rng.integers(1, min(count - 9, (before_end - prefix) // 8 - len(before)) + 1)
        n_post = count - 8 - n_pre
    if slice_name == "no_revision":
        n_pre = n_post = 0
    active = initial.copy()
    updates = {}
    for idx in spare[:n_pre]:
        updates[idx] = len(before)
        active[idx] = take_page(active[idx])
        before.append(bind(idx, active[idx]))
    churn_start = len(after)
    for k in range(n_post):
        idx = rng.choice(spare) if churn else spare[(k + n_pre) % len(spare)]
        active[idx] = take_page(active[idx])
        after.append(bind(idx, active[idx]))

    floating = list(decoys)
    if not rule:
        # Reserve an invalid destination mention even if random draws would
        # otherwise spend all of its remaining tickets.
        if new in pool:
            floating.append(bind(rng.integers(1, 8), new, False))
        # No repeated object under the queried key gives away its status.
        # Mix matching-subject distractors into the same floating pool so
        # their pre/post fork counts follow a uniform hypergeometric split.
        candidates = rng.permutation([page for page in order[:count]
                                      if page != initial[0] and page != new and page in pool])
        max_subj0 = min(len(candidates), max(0, len(pool) - 4))
        n_subj0 = rng.integers(min(2, max_subj0), max_subj0 + 1) if max_subj0 > 0 else 0
        floating.extend(bind(0, page, False) for page in candidates[:n_subj0])
    rng.shuffle(pool)
    for page in pool:
        floating.append(clause(key(rng.integers(0 if rule else 1, 8)), ids[page], False))
    rng.shuffle(floating)

    first = np.empty(8, dtype=np.int64)

    def place(times, phrases, init=False):
        n = len(phrases)
        permutation = rng.permutation(n)
        if init:
            for idx, update in updates.items():
                # Swap timestamps if a revision was sampled before its
                # initial write. This ordering constraint is per key only.
                u, v = np.flatnonzero((permutation == idx) | (permutation == update))
                permutation[u], permutation[v] = idx, update
        elif churn:
            # Preserve per-key chronology so all random destinations
            # are actual changes. Interleave noise and other rules freely.
            valid = (permutation >= churn_start) & (permutation < churn_start + n_post)
            permutation[valid] = np.arange(churn_start, churn_start + n_post)
        for t, k in zip(times, permutation):
            stream[t:t+8] = phrases[k]
            if init and k < 8:
                first[k] = t + 6
        if rule and not init:
            return times[permutation == 0].item() + 1

    if start is None and not double:
        # Sample all clause timestamps in one joint uniform draw so neither
        # clause arrival density nor matching-subject density jumps at the fork.
        n_total = len(before) + 1 + len(after) + len(floating)
        min_m = len(before)
        reserve_after_inv = 1 if (not rule and len(floating) > 0) else 0
        max_m = n_total - 1 - len(after) - reserve_after_inv
        for _ in range(64):
            all_times = (prefix
                         + np.sort(rng.choice(end - prefix - 7 * n_total, n_total, replace=False))
                         + 7 * np.arange(n_total))
            valid_m = [m for m in range(min_m, max_m + 1) if all_times[m] <= before_end]
            if valid_m:
                break
        else:
            raise ValueError("Unable to sample joint uniform clause timestamps before latest fork")
        m = int(valid_m[rng.integers(len(valid_m))])
        k_float = m - len(before)
        before.extend(floating[:k_float])
        after.extend(floating[k_float:])
        start = int(all_times[m])
        place(all_times[:m], before, True)
        other_modality = place(all_times[m + 1:], after)
    else:
        max_pre = (before_end - prefix) // 8 - len(before)
        min_pre = max(0, len(after) + len(floating) - room_after)
        if not rule and len(floating) > 0 and max_pre >= len(floating) and room_after > len(after):
            max_pre = min(max_pre, len(floating) - 1)
        if max_pre < min_pre or room_after < len(after):
            raise ValueError("Requested lag leaves insufficient room for clauses")
        split = rng.integers(min_pre, min(len(floating), max_pre) + 1)
        before.extend(floating[:split])
        after.extend(floating[split:])
        if start is None:
            earliest = prefix + 8 * len(before)
            latest = min(before_end, end - width - 8 * len(after))
            start = CHUNK_SIZE * rng.integers((earliest + 15) // 16, latest // 16 + 1)
            before_end = start
        n_b, n_a = len(before), len(after)
        b_times = prefix + np.sort(rng.choice(before_end - prefix - 7 * n_b, n_b, replace=False)) + 7 * np.arange(n_b)
        a_times = start + width + np.sort(rng.choice(end - start - width - 7 * n_a, n_a, replace=False)) + 7 * np.arange(n_a)
        place(b_times, before, True)
        other_modality = place(a_times, after)
    stream[start:start+width] = np.ravel(changes)
    query_ids = [0, 2, 3, 4] if rule else [0, 2]
    for t, idx in zip(positions, query_ids):
        subject = [aliases[8], rel] if chain and idx == 0 else key(idx)
        stream[t-3:t+1] = [QUERY_OPEN, *subject, QUERY_CLOSE]
    marker = positions.min() - 4
    if rule:
        stream[marker-1:marker+1] = [RULE_QUERY, aliases[8]]
        marker -= 2
    local = -1
    if regime == "residual_contention":
        local = rng.integers(64)
        stream[tag:tag+3] = [LOCAL_TAG_OPEN, rel, REL_START + local]
        stream[marker] = LOCAL_QUERY

    x[1] = stream
    x[1, start:start+width] = np.ravel(revisions)
    if rule:
        x[1, other_modality] = MOD_B0 + ((stream[other_modality] - MOD_B0) ^ 2)
    gold[:] = initial[query_ids]
    gold[1, [0, 2, 3] if rule else [0]] = destinations
    if asymmetric_probe:
        x[1, positions[0]-2:positions[0]] = key(1)
        gold[1, 0] = initial[1]
    for row in range(2):
        tokens = x[row]
        t = np.flatnonzero((tokens == BIND_OPEN) | (tokens == RULE_OPEN))
        events[row, t+4] = (tokens[t-2] - MOD_A0 < 2) == (tokens[t-1] - MOD_B0 < 2)
    return start + diff, local, first, start + 6


def generate_batch(
    batch_size: int = 1,
    *,
    seq_len: int = 4096,
    seed: int = 0,
    regime: str = "standard_revision",
    slice_name: str = "single_alias_flip",
    device: str | torch.device = "cpu",
    double_flip: str | None = None,
    num_pages: int | None = None,
    lag: int | None = None,
    offset: int | None = None,
    asymmetric_probe: bool = False,
) -> Phase2Batch:
    """Generate fresh pairs with a private, device-independent RNG.

    Ordinary lag counts from the first changed token to QUERY_CLOSE. For
    offset_and_lag_sweep use a gap between BIND_CLOSE and QUERY_OPEN so
    even 1-token lags are feasible. Offset indexes the edited second ID.
    """
    if batch_size < 1 or regime not in REGIMES or slice_name not in SLICES:
        raise ValueError("Expected a positive pair count and a known regime and slice")
    if seq_len % 32 or not 512 <= seq_len <= 4096 * 32:
        raise ValueError("Need 512..131072 tokens in multiples of 32")
    if double_flip not in (None, "ABA", "ABC"):
        raise ValueError("double_flip must be ABA or ABC")
    rng = np.random.default_rng(seed)
    p = seq_len // 32 if num_pages is None else num_pages
    if not 12 <= p <= 4096 or seq_len - p * PAGE_SIZE < 256:
        raise ValueError("Need 12..4096 pages and at least 256 stream tokens")
    q = 4 if slice_name.startswith("global_rule_") else 2
    positions = seq_len - 1 - np.arange(q) * 4
    if slice_name == "offset_and_lag_sweep":
        if offset is None:
            offset = rng.integers(32)
        if not 0 <= offset < 32:
            raise ValueError("Offset must be in [0, 32)")
        if lag is None:
            lag = rng.choice([v for v in LAGS if v + 256 <= seq_len - p * PAGE_SIZE] or [1])
        # Put the target first so the unrelated query does not lengthen
        # a short lag. Padding after both queries sets the exact offset.
        positions = positions[::-1].copy()
        positions -= (positions[0] - 5 - lag - offset) % 32
    elif offset is not None:
        raise ValueError("Offset applies to offset_and_lag_sweep")
    if lag is not None and lag < 1:
        raise ValueError("Lag must be positive")
    tokens = np.empty((batch_size, 2, seq_len), dtype=np.int64)
    events = np.zeros_like(tokens, dtype=bool)
    forks = np.empty(batch_size, dtype=np.int64)
    local = np.empty_like(forks)
    writes = np.empty_like(forks)
    initial = np.empty((batch_size, 8), dtype=np.int64)
    gold = np.empty((batch_size, 2, q), dtype=np.int64)
    for i in range(batch_size):
        restore = (seed + i) % 2 == 0 if double_flip is None else double_flip == "ABA"
        forks[i], local[i], initial[i], writes[i] = _episode(
            rng, tokens[i], events[i], gold[i], positions, slice_name, regime, restore,
            p, lag, asymmetric_probe,
        )
    archive = tokens[:, 0, :p*PAGE_SIZE].reshape(batch_size, p, PAGE_SIZE)
    payloads = archive[np.arange(batch_size)[:, None, None], gold, 4:8] - BYTE_START

    def tensor(a):
        return torch.as_tensor(a, device=device)

    return Phase2Batch(
        tokens=tensor(tokens.reshape(-1, seq_len)),
        event_labels=tensor(events.reshape(-1, seq_len)),
        fork=tensor(forks.repeat(2)),
        gold_pages=tensor(gold.reshape(-1, q)),
        gold_payloads=tensor(payloads.reshape(-1, q, 4)),
        query_positions=tensor(positions),
        local_values=tensor(local.repeat(2)),
        stale_page=tensor(gold[:, 0, 0].repeat(2)),
        num_pages=p,
        initial_positions=tensor(initial.repeat(2, axis=0)),
        write_positions=tensor(writes.repeat(2)),
    )


def short_control_batch(pairs, *, seq_len, seed, device, stratified=False):
    """Four shuffled bindings and one XOR edit, with a new archive per pair.

    All five destinations have the same multiplicity. Neither the composite
    IDs nor their physical locations have any association with an alias
    across episodes. Only training stratifies the query and final modality.
    """
    rng = np.random.default_rng(seed)
    p = seq_len // (2 * PAGE_SIZE)
    tokens = np.full((pairs, 2, seq_len), FILLER_START, dtype=np.int64)
    targets = np.empty((pairs, 2), dtype=np.int64)
    n = SHORT_ALIASES * len(_ASSERT)
    if stratified:
        choices = np.concatenate([rng.permutation(n) for _ in range((pairs+n-1)//n)])[:pairs]
    else:
        choices = rng.integers(n, size=pairs)
    for i, (control, revision) in enumerate(tokens):
        ids, order, destinations = _records(rng, p, "single_alias_flip")
        archive = revision[:p*PAGE_SIZE].reshape(p, PAGE_SIZE)
        archive[:, 0], archive[:, 3] = REC_OPEN, REC_SEP
        archive[:, 1:3] = ids
        archive[:, 4:8] = rng.integers(BYTE_START, VOCAB_SIZE, (p, 4))
        alias, modality = divmod(choices[i], len(_ASSERT))
        targets[i] = order[alias], destinations[0]
        # Each record also appears under a false modality. Shuffle these
        # distractors together with the four valid initial assignments.
        bindings = [(k, order[k], _ASSERT) for k in range(SHORT_ALIASES)]
        for page in (*order[:SHORT_ALIASES], destinations[0]):
            bindings.append((rng.integers(SHORT_ALIASES), page, _NONBIND))
        rng.shuffle(bindings)
        bindings.append((alias, destinations[0], _ASSERT))
        for j, (subject, page, modalities) in enumerate(bindings):
            start = seq_len - 232 + 21*j + rng.integers(6)
            a, b = modalities[modality if j == SHORT_CLAUSES - 1 else rng.integers(len(modalities))]
            revision[start:start+8] = (a, b, BIND_OPEN, ALIAS_START + subject, REL_START,
                                       *ids[page], BIND_CLOSE)
        revision[-4:] = QUERY_OPEN, ALIAS_START + alias, REL_START, QUERY_CLOSE
        control[:] = revision
        control[start+1] = MOD_B0 + ((b - MOD_B0) ^ 2)
    x = torch.as_tensor(tokens.reshape(-1, seq_len), device=device)
    y = torch.as_tensor(targets.reshape(-1), device=device)
    payloads = x.view(len(x), -1, PAGE_SIZE)[torch.arange(len(x), device=device), y, 4:8]
    return x, torch.tensor([seq_len - 1], device=device), y, payloads - BYTE_START
