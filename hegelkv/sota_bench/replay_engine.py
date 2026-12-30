"""T5 evaluator. Only the public projection crosses into the routing policy.

Slates at dense Snap t0 are plans. Mass always describes the actual softmax.
The aligned probe uses a separate cache and never contributes to answer scoring.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import random
import re
from statistics import fmean

import torch

from . import open_domain_policy as policy
from .aggregate_t5_matrix import role_metrics
from .metrics import score_longmemeval_item, score_nolima_item
from .sparse_qwen import _Online, prefix_digest


_SNAP_REPLAY = {"R0", "RC", "RD", "RX"}
_ORACLE = {"Oold", "Onear", "Orand"}
_QUEST = {"Q", "QD"}
_KU = "longmemeval_ku"


@dataclass(frozen=True)
class _Evidence:
    latest: set[int]
    earlier: set[int]
    masks: tuple[torch.Tensor, torch.Tensor]
    span_masks: tuple[torch.Tensor, torch.Tensor]
    local_latest: int
    local_earlier: int
    n_evidence_sessions: int


def _evidence(item, ku, state):
    allowed = set(state.eligible_page_ids.tolist())
    latest = set(item.latest_evidence_pages if ku else item.gold_needle_pages)
    earlier = set(item.earlier_evidence_pages) - latest if ku else set()
    device = state.eligible_page_ids.device

    def mask(pages):
        by_page = torch.zeros(state.n_remote, device=device, dtype=torch.bool)
        if pages:
            by_page[sorted(pages)] = True
        result = torch.zeros(state.prefix_len, device=device, dtype=torch.bool)
        result[:state.n_remote * state.page_size] = by_page.repeat_interleave(state.page_size)
        return result

    # The frozen KU loader exposes evidence-session intervals, not exact turn
    # endpoints. Preserve the page metric and label this clipping explicitly.
    spans = item.evidence_spans if ku else [item.needle_span]

    def clip(pages, intervals):
        clipped = torch.zeros_like(pages)
        for lo, hi in intervals:
            clipped[lo:hi] = pages[lo:hi]
        return clipped

    new, old = mask(latest & allowed), mask(earlier & allowed)
    return _Evidence(latest & allowed, earlier & allowed, (new, old),
                     (clip(new, spans[-1:]), clip(old, spans[:-1])),
                     len(latest - allowed), len(earlier - allowed), len(spans) if ku else 0)


def _oracle_slates(arm, raw, state, item, evidence, k, seed):
    """Evaluator-only interventions. No detector scores or policy parameters."""
    allowed = state.eligible_page_ids
    latest, earlier = evidence.latest, evidence.earlier
    marked = latest | earlier
    if arm == "Oold":
        keep = allowed.new_tensor([p for p in allowed.tolist() if p not in earlier])
        width = min(k, keep.numel())
        slates = {i: keep[values.index_select(-1, keep).topk(width).indices].unsqueeze(2)
                  for i, values in raw.items()}
        return slates, dict(excluded=sorted(earlier), k_eff=width, oold_short_pool=width < k)

    key = int.from_bytes(sha256(str(item.question_id).encode()).digest()[:8], "big")
    rng = random.Random(seed + key)
    sessions = [set(range(lo // state.page_size, (hi - 1) // state.page_size + 1))
                for lo, hi in item.evidence_spans if lo < hi]
    slates, anchors = {}, {}
    incidental = refill = native = 0
    for i, values in raw.items():
        ranks = allowed[values.index_select(-1, allowed).argsort(dim=-1, descending=True, stable=True)]
        rows, anchors[i] = [], []
        for ranking in ranks[0].tolist():
            first = [p for p in ranking if p in latest][:4]
            second = [p for p in ranking if p in earlier][:4]
            chosen = [side[j] for j in range(4) for side in (first, second) if j < len(side)]
            chosen += [p for p in ranking if p in marked and p not in chosen]
            chosen = chosen[:min(k, 8)]
            anchors[i].append(chosen.copy())
            remaining = [p for p in ranking if p not in chosen]
            need = k - len(chosen)
            if arm == "Orand":
                extra = rng.sample(remaining, need)
            else:
                distance = {}
                for session in sessions:
                    for anchor in session.intersection(chosen):
                        for p in session:
                            distance[p] = min(distance.get(p, state.n_remote), abs(p - anchor))
                extra = sorted(remaining, key=lambda p: distance.get(p, state.n_remote))[:need]
                native += sum(p not in distance for p in extra)
            incidental += len(marked.intersection(extra))
            refill += need
            rows.append(chosen + extra)
        slates[i] = allowed.new_tensor(rows)[None, :, None, :]
    return slates, dict(anchors=anchors, incidental_evidence=incidental,
                        refill=refill, native_refill=native)


class _CheckedOnline(_Online):
    """Check dynamic slates at every query, including non-final prompt queries."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.invalid = self.union.new_zeros(())
        self.allowed = self.union.new_zeros((self.state.n_remote,))
        self.allowed[self.state.eligible_page_ids] = True
        rerank = self.quest_leaf_rerank_fn
        if rerank is not None:
            # Capture a scalar flag only. A closure over self would retain the
            # full prefix and online cache until cyclic garbage collection.
            invalid, budget = self.invalid, self.top_k

            def checked(layer, leaves, scores, valid):
                selected = rerank(layer, leaves, scores, valid)
                if selected.shape != (*leaves.shape[:-1], budget):
                    raise ValueError("invalid Quest rerank shape")
                reached = (selected[..., None] == leaves.unsqueeze(-2)) & valid.unsqueeze(-2)
                invalid.logical_or_(~reached.any(-1).all())
                return selected

            self.quest_leaf_rerank_fn = checked

    def record(self, i, pages, *, prompt=False):
        if self.method == "quest_hiertree":
            if pages.size(-1) != self.top_k:
                raise ValueError("Quest search did not reach the required budget")
            if self.top_k:
                sorted_ids = pages.sort(-1).values
                self.invalid |= (sorted_ids[..., 1:] == sorted_ids[..., :-1]).any()
                self.invalid |= ((pages < 0) | ~self.allowed[pages]).any()
        super().record(i, pages, prompt=prompt)


def _slates(run):
    indices = range(run.early, len(run.state.layers))
    rows = torch.stack([run.last[i] for i in indices]).tolist()
    allowed = set(run.state.eligible_page_ids.tolist())
    if any(len(head) != run.top_k or len(set(head)) != run.top_k or not allowed.issuperset(head)
           for layer in rows for head in layer):
        raise ValueError("invalid physical slate or duplicate remote purchase")
    return dict(zip(indices, rows))


def _event(run, slates, stock, evidence, role):
    """One macro-average per item and event, never a pooled sample of heads."""
    layers = [i for i in range(20, 28) if i in slates]
    if not layers:
        raise ValueError("T5 needs late decoder blocks")
    heads = [set(head) for i in layers for head in slates[i][:12]]
    reference = [set(head) for i in layers for head in stock[i][:12]]
    # Keep the legacy key alongside the explicit reference, including for QD.
    changed = fmean(a != b for a, b in zip(heads, reference))
    result = dict(n_heads=len(heads), changed_slate_frac=changed, changed_slate_vs_S_frac=changed,
                  head_diversity=len(set(map(frozenset, heads))) / len(heads),
                  selected_token_union=len(set.union(*heads)) * run.state.page_size)
    k = run.top_k
    latest, earlier = evidence.latest, evidence.earlier
    counts = {}
    for name, target in (("latest", latest), ("earlier", earlier)):
        hits = counts[name] = [len(head & target) for head in heads]
        n = fmean(hits)
        result[f"slate_hit_{name}"] = fmean(map(bool, hits)) if target else None
        result[f"slate_recall_{name}"] = n / len(target) if target else None
        result[f"slate_precision_{name}"] = n / max(1, k) if target else None
        result[f"slate_cap_recall_{name}"] = n / min(len(target), k) if target and k else None
    pairs = list(zip(counts["latest"], counts["earlier"]))
    result["same_head_dual_coverage"] = fmean(a > 0 and b > 0 for a, b in pairs)
    result["harmonic_mean_recalls"] = (fmean(
        2 * a * b / max(1, a * len(earlier) + b * len(latest)) for a, b in pairs
    ) if latest and earlier else None)
    for metric, cap in (("slate_recall", False), ("slate_cap_recall", True)):
        dn, do = ((min(k, len(latest)), min(k, len(earlier))) if cap
                  else (len(latest), len(earlier)))
        result[metric + "_compare"] = (fmean(min(a / dn, b / do) for a, b in pairs)
                                        if dn and do else None)

    keys = ("m_latest", "m_earlier", "m_remote", "m_span_latest", "m_span_earlier")
    m = torch.stack([torch.stack([run.mass[i][key][:12] for key in keys]) for i in layers], 1)
    new, old, remote, span_new, span_old = m.flatten(1)
    if m.dtype != torch.float32 or new.numel() != len(heads):
        raise ValueError("incomplete FP32 attention telemetry")
    valid = (torch.isfinite(m).all() & (m >= 0).all() & (remote <= 1.00001).all()
             & (new + old <= remote + 1e-5).all())
    if not valid.item():
        raise ValueError("non-finite or non-conserving attention mass")
    masses = torch.stack([new, old, remote, new - old, torch.minimum(new, old),
                          span_new, span_old]).mean(1)
    result.update(zip(("attn_mass_latest", "attn_mass_earlier", "attn_mass_remote",
                       "attn_margin_current", "attn_mass_compare", "attn_mass_span_latest",
                       "attn_mass_span_earlier"), masses.tolist()))
    result.update(role_metrics(result, role, evidence.n_evidence_sessions))
    return result


def _stops(engine):
    eos = getattr(engine.model.generation_config, "eos_token_id", None)
    if eos is None:
        eos = getattr(engine.tokenizer, "eos_token_id", None)
    return {eos} if isinstance(eos, int) else set(eos or ())


def _seed_snap(run, prompt, replay):
    # Dicts are private. _Online appends via torch.cat, never mutating the views.
    if replay:
        run.kv = {i: (k[:, :, :-1, :], v[:, :, :-1, :]) for i, (k, v) in prompt.prompt_kv.items()}
    else:
        run.kv = dict(prompt.prompt_kv)
        run.mass = dict(prompt.t0_dense_mass)
        for i, pages in run.custom_static_pages.items():
            if i >= run.early:
                run.record(i, pages, prompt=True)


def _step(engine, run, tokens, position):
    ids, pos = engine._inputs(tokens, None, position)
    return engine._forward(run, ids, pos, last_only=True)


def _rollout(engine, state, question, prompt, arm, static, stock, detection, units,
             evidence, *, k, early, beam, obs_window, max_new_tokens):
    quest = arm in _QUEST
    replay = arm in _SNAP_REPLAY or arm in ("Onear", "Orand")
    role = detection.role

    def online():
        rerank = None
        counters = {"n_anchor_checks": 0, "n_anchors_pruned": 0}
        if arm == "QD" and detection.activated:
            rerank, counters = policy.make_qd_leaf_rerank_fn(detection, units, k)
        run = _CheckedOnline(state, engine.heads, "quest_hiertree" if quest else "snapkv",
                             k, None, beam, early, obs_window, custom_static_pages=static,
                             quest_leaf_rerank_fn=rerank, eval_token_masks=evidence.masks,
                             eval_span_masks=evidence.span_masks)
        return run, counters

    run, counts = online()
    next_pos = state.next_position + len(question)
    if quest:
        logits = _step(engine, run, question, state.next_position)
    else:
        _seed_snap(run, prompt, replay)
        logits = (_step(engine, run, question[-1:], next_pos - 1)
                  if replay else prompt.base_logits)
    slates = _slates(run)
    events = dict(t0=_event(run, slates, stock, evidence, role), t1=None)
    first = logits.argmax(-1)
    if not replay and not quest and not torch.equal(first, prompt.base_logits.argmax(-1)):
        raise ValueError("decode-only first token diverged")
    # Fork immediately after t0. The probe has its own telemetry and QD counters.
    probe, _ = online()
    probe.kv = dict(run.kv)
    _step(engine, probe, prompt.base_logits.argmax(-1), next_pos)
    aligned = _slates(probe) if quest else slates
    events["t1_aligned"] = _event(probe, aligned, stock, evidence, role)
    if probe.invalid.item():
        raise ValueError("invalid aligned Quest slate")
    del probe

    stops = _stops(engine)
    ids = [first.item()]
    natural = None
    finite = torch.isfinite(logits).all()
    while len(ids) < max_new_tokens and ids[-1] not in stops:
        logits = _step(engine, run, [ids[-1]], next_pos + len(ids) - 1)
        finite &= torch.isfinite(logits).all()
        if len(ids) == 1:
            natural = _slates(run) if quest else slates
            events["t1"] = _event(run, natural, stock, evidence, role)
            run.eval_token_masks = None
        ids.append(logits.argmax(-1).item())
    if run.invalid.item() or not finite.item():
        raise ValueError("invalid dynamic slate or non-finite logits")
    union = run.union[20:28, 1:].any(0).nonzero().flatten().tolist()
    if hasattr(engine.tokenizer, "all_special_ids"):
        text = engine.tokenizer.decode(ids, skip_special_tokens=True)
    else:
        text = engine.tokenizer.decode([t for t in ids if t not in stops])
    stage = "quest_prompt" if quest else "sparse_final_replay" if replay else "dense_prompt"
    return dict(text=text, token_ids=ids, late_layer_union_pages=union,
                selected_token_union=len(union) * state.page_size, slates=slates,
                slates_t1=natural if quest else None, slates_t1_aligned=aligned if quest else None,
                telemetry=events, qd_stats={name: int(n) for name, n in counts.items()},
                j_rt=run.j_rt(), valid_slates=True, early_layers=early, stage=stage,
                replayed=replay, eos_at_t0=ids[0] in stops, noop=False)


def _score(row, item, ku):
    text, union = row["text"], row["late_layer_union_pages"]
    if ku:
        scores = score_longmemeval_item(text, item.gold_answer, union,
                                        item.latest_evidence_pages, item.earlier_evidence_pages)
    else:
        scores = score_nolima_item(text, item.gold_answers, union, item.gold_needle_pages)
    row.update(scores=scores, token_recall=scores.get("token_recall"),
               abstention=not text.strip() or bool(re.search(
                   r"\b(?:i (?:do not|don't) know|cannot determine|not (?:specified|mentioned)|"
                   r"insufficient information)\b", text, re.I)))


@torch.inference_mode()
def run_shared_prefix_item(
    engine, item, *, benchmark, arms, top_k=16, max_new_tokens=32, obs_window=32,
    snap_dense_early_layers=0, quest_dense_early_layers=2, quest_beam=32, oracle_seed=41028,
) -> dict[str, dict]:
    """Run a complete matched block. All mutable state has item or arm scope."""
    ku = benchmark == _KU
    allowed = {"S", "A", "D"} | _SNAP_REPLAY | _QUEST | (_ORACLE if ku else set())
    arms = list(arms)
    if benchmark not in (_KU, "nolima") or not arms or not set(arms) <= allowed:
        raise ValueError(f"unsupported benchmark/arms: {benchmark}, {arms}")
    if len(set(arms)) != len(arms) or max_new_tokens < 1 or oracle_seed != 41028:
        raise ValueError("duplicate arms, invalid length, or unlocked oracle seed")
    start = engine._time()
    prefix, question = item.prefix_ids, item.question_ids
    n_remote = max(0, len(prefix) - engine.local_window) // engine.page_size
    eligible = list(range(engine.sink_pages, n_remote))
    units = policy.parse_public_units(engine.tokenizer, prefix, engine.page_size, n_remote, eligible)
    spans = [(u.lo, u.hi) for u in units]
    raw_question, q_span = policy.extract_raw_question(engine.tokenizer, question)
    parse_ms = (engine._time() - start) * 1000
    state = engine.prefill_prefix(prefix, capture_unit_spans=spans)
    before = prefix_digest(state)
    if eligible != state.eligible_page_ids.tolist() or state.excluded_pages:
        raise ValueError("T5 requires an unchanged physical prefix")
    evidence = _evidence(item, ku, state)
    start = engine._time()
    prompt = engine.capture_question_pass(
        state, question, q_content_span=q_span, obs_window=obs_window, top_k=top_k,
        dense_early_layers=snap_dense_early_layers, eval_token_masks=evidence.masks,
        eval_span_masks=evidence.span_masks,
    )
    question_ms = (engine._time() - start) * 1000
    # Never pass the evaluator item, masks or QuestionPass across this boundary.
    start = engine._time()
    doc = policy.PublicDocInput(
        prefix_ids=prefix, question_ids=question, page_size=engine.page_size,
        local_window=engine.local_window, sink_pages=engine.sink_pages, n_remote=n_remote,
        eligible_page_ids=eligible, top_k=top_k, units=units, raw_question=raw_question,
        unit_spans=spans, unit_l12=state.unit_l12, unit_l20=state.unit_l20,
        unit_valid=state.unit_valid,
    )
    detection = policy.detect_revision(doc, policy.PublicQuestionFeatures(prompt.q_l12, prompt.q_l20))
    detector_ms = (engine._time() - start) * 1000
    k = min(top_k, len(eligible))
    stock = dict(zip(prompt.stock_static_pages, torch.stack(
        [p[0, :, 0] for p in prompt.stock_static_pages.values()]).tolist()))
    scope = ("local" if not evidence.latest else "mixed" if evidence.local_latest else "remote")
    common = dict(prefix_len=len(prefix), eligible_page_ids=eligible,
                  n_evidence_sessions=evidence.n_evidence_sessions,
                  backend_path=state.backend_path, hash_before=before,
                  detection=asdict(detection), role=detection.role,
                  n_units=len(units), n_unit_vectors=sum(len(t) for t in
                  (state.unit_l12, state.unit_l20) if t is not None),
                  prefill_ms=state.prefill_ms, detector_ms=detector_ms,
                  parse_ms=parse_ms, question_ms=question_ms,
                  n_local_latest_pages=evidence.local_latest,
                  n_local_earlier_pages=evidence.local_earlier,
                  latest_pages=sorted(evidence.latest), earlier_pages=sorted(evidence.earlier),
                  needle_scope=None if ku else scope)
    raw = prompt.raw_importance
    results = {}

    # Only inactive replay arms reuse a generated answer. Decode-only arms
    # exercise their identity paths with fresh caches even on negative items.
    reuse = set(arms) & _SNAP_REPLAY if not detection.activated else set()
    order = list(dict.fromkeys(["S", *arms])) if reuse else arms
    for arm in order:
        start = engine._time()
        if arm in reuse:
            row = dict(results["S"], noop=True)
        else:
            static, oracle = prompt.stock_static_pages, None
            early = snap_dense_early_layers
            if arm in _QUEST:
                static, early = None, quest_dense_early_layers
            elif arm in _ORACLE:
                static, oracle = _oracle_slates(arm, raw, state, item, evidence, k, oracle_seed)
            elif arm == "A":
                static = policy.build_arm_A_pages(raw, eligible, top_k, detection)
            elif arm in ("D", "RD", "RC", "RX"):
                static = policy.build_arm_D_pages(raw, eligible, top_k, detection, units, mode=arm)
            if arm in _SNAP_REPLAY or arm in ("Onear", "Orand"):
                early = 0
            arm_k = oracle["k_eff"] if arm == "Oold" else k
            row = _rollout(engine, state, question, prompt, arm, static, stock,
                           detection, units, evidence, k=arm_k, early=early, beam=quest_beam,
                           obs_window=obs_window, max_new_tokens=max_new_tokens)
            if not detection.activated and arm in ("A", "D", "QD"):
                row["noop"] = True
            if arm == "A" and (not detection.g or detection.role != "current" or
                               not detection.old_page_weights.keys() - detection.new_page_weights.keys()):
                row["noop"] = True
                if any(stock[i] != pages for i, pages in row["slates"].items()):
                    raise ValueError("zero attenuation changed stock ranking")
            row.update(common, oracle=oracle, k_eff=arm_k,
                       oold_short_pool=arm == "Oold" and oracle["oold_short_pool"])
        after = prefix_digest(state)
        if before != after:
            raise RuntimeError(f"{arm} mutated the shared prefix")
        row.update(hash_after=after, arm=arm, arm_wall_sec=engine._time() - start)
        results[arm] = row

    for name in arms:
        base = results.get("Q" if name == "QD" else "S")
        if base and results[name]["noop"]:
            for key in ("token_ids", "slates", "slates_t1", "slates_t1_aligned"):
                if results[name][key] != base[key]:
                    raise RuntimeError(f"{name} no-op differed from baseline on {key}")
        _score(results[name], item, ku)
        json.dumps(results[name], allow_nan=False)
    return {arm: results[arm] for arm in arms}
