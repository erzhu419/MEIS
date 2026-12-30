"""Cache synthetic features, fit a router, or score a frozen checkpoint.

Invoke with python -m hegelkv.sota_bench.train_eval_kvbind_nl. The cache and
training paths have no benchmark data dependencies. All model loads are local.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path
import random
from statistics import fmean
from time import perf_counter

import torch
from torch.nn.utils.rnn import pad_sequence

from ..train_eval import _atomic_output, _commit_sha, _write_json
from .kvbind_nl import (
    ARMS, ROLES, VARIANTS, KVBindNLRouter, compute_kvbind_nl_loss, dense_page_weights,
    extract_l12_l20_features, load_truncated_qwen_backbone, modulate_pages, route_public,
)
from .open_domain_policy import (
    PublicDocInput, classify_temporal_role, extract_raw_question, parse_public_units,
)
from .sparse_qwen import SparseQwenEngine, _pool_units, prefix_digest
from .synth_nl_gen import CACHE_SESSIONS, SMOKE_SESSIONS


_SOURCE = "procedural_english_v1"
_THRESHOLDS = (.3, .4, .5, .6, .7, .8)
_KU = "longmemeval_ku"


def _progress(current, total, unit="item"):
    print("SCHEDULEURM_PROGRESS", json.dumps(dict(current=current, total=total, unit=unit)),
          flush=True)


def _timing(device, start):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) / 2**20
    else:
        peak = 0.
    return dict(peak_vram_mb=peak, wall_sec=perf_counter() - start)


class _FeatureReader(SparseQwenEngine):
    """Collect literal blocks 12 and 20 inline during one ordinary sparse prefill."""

    def _finish(self, layer, hidden, attended):
        hidden = super()._finish(layer, hidden, attended)
        index = layer.self_attn.layer_idx
        if index in (12, 20):
            self.captured[index], self.valid = _pool_units(hidden, self.bounds, None)
        return hidden


@torch.inference_mode()
def capture_public(engine, prefix_ids, question_ids, *, top_k=16, obs_window=32):
    """Build the public router input without ever receiving an evaluator record."""
    page, window = engine.page_size, engine.local_window
    remote = max(0, len(prefix_ids) - window) // page
    eligible = list(range(engine.sink_pages, remote))
    units = parse_public_units(engine.tokenizer, prefix_ids, page, remote, eligible)
    spans = [(u.lo, u.hi) for u in units]
    raw, q_span = extract_raw_question(engine.tokenizer, question_ids)
    # The frozen engine's built-in capture uses indices 11/19. This view shares
    # the same model and all KV storage and captures the cache training indices.
    reader = _FeatureReader(engine.model, engine.tokenizer, page_size=page,
                            sink_pages=engine.sink_pages, local_window=window)
    reader.captured = {}
    reader.bounds = torch.tensor(spans, device=engine.device, dtype=torch.long).reshape(-1, 2)
    state = reader.prefill_prefix(prefix_ids)
    if eligible != state.eligible_page_ids.tolist():
        raise RuntimeError("Public units and reader disagree on physical page eligibility")
    state = replace(state, unit_l12=reader.captured[12], unit_l20=reader.captured[20],
                    unit_valid=reader.valid)
    reader.bounds = reader.bounds.new_tensor([q_span])
    reader.captured.clear()
    prompt = reader.capture_question_pass(state, question_ids, q_content_span=q_span,
                                          obs_window=obs_window, top_k=top_k)
    prompt = replace(prompt, q_l12=reader.captured[12][0], q_l20=reader.captured[20][0])
    doc = PublicDocInput(prefix_ids, question_ids, page, window, engine.sink_pages, remote,
                         eligible, top_k, unit_spans=spans, unit_l12=state.unit_l12,
                         unit_l20=state.unit_l20, q_l12=prompt.q_l12, q_l20=prompt.q_l20,
                         units=units, raw_question=raw, unit_valid=state.unit_valid)
    return state, prompt, doc


def _cache_row(episode, tokenizer, backbone):
    _, (a, b) = extract_raw_question(tokenizer, episode.question_ids)
    offset = len(episode.prefix_ids)
    ids = torch.tensor(episode.prefix_ids + episode.question_ids, dtype=torch.long)
    pooled = extract_l12_l20_features(backbone, ids, episode.unit_spans,
                                      question_span=(offset + a, offset + b))
    row = {key: value.cpu() for key, value in pooled.items()}
    row.update(split=episode.split, episode_id=episode.episode_id,
               role_id=episode.role_id, is_update=episode.is_update,
               can_write=torch.tensor(episode.unit_can_write),
               page_weights=dense_page_weights(episode.unit_page_weights, episode.n_pages),
               eligible_page_ids=episode.eligible_page_ids,
               latest_pages=episode.latest_pages, target_pages=episode.target_pages,
               supersede_pairs=episode.supersede_pairs)
    for key in ("stale_unit_mask", "is_overwrite_unit", "hard_negative_mask"):
        row[key] = torch.tensor(getattr(episode, key), dtype=torch.bool)
    return row


def cache_features(args, device):
    from .synth_nl_gen import assert_disjoint_splits, iter_synth_episodes

    assert_disjoint_splits()
    start = perf_counter()
    root = args.cache_dir
    root.mkdir(exist_ok=True, parents=True)
    if str(args.model_path) == "tiny":
        from .run_sota_eval import _TinyTokenizer

        tokenizer = _TinyTokenizer()
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model = load_truncated_qwen_backbone(args.model_path, device, max_layer=20)
    counts = {name: min(n, args.max_episodes or n)
              for name, n in (("train", args.n_train), ("val", args.n_val), ("test", args.n_test))}
    manifest = dict(source=_SOURCE, commit_sha=_commit_sha(), model_path=str(args.model_path),
                    seed=args.seed, n_train=counts["train"], n_val=counts["val"], n_test=counts["test"],
                    page_size=64, local_window=512, layers=[12, 20], pool_last_k=8,
                    input_dim=model.config.hidden_size, backbone_dtype=str(model.dtype),
                    min_sessions=args.min_sessions, max_sessions=args.max_sessions,
                    max_seq_len=args.max_seq_len, shards={})
    done, total = 0, sum(counts.values())
    for split, n in counts.items():
        files = manifest["shards"][split] = []
        episodes = iter_synth_episodes(tokenizer, split, n, seed=args.seed,
                                      min_sessions=args.min_sessions, max_sessions=args.max_sessions,
                                      max_seq_len=args.max_seq_len)
        shard = []
        for i, episode in enumerate(episodes, 1):
            shard.append(_cache_row(episode, tokenizer, model))
            done += 1
            if len(shard) == args.shard_size or i == n:
                name = f"{split}-{len(files):04d}.pt"
                with _atomic_output(root / name) as tmp:
                    torch.save(shard, tmp)
                files.append(name)
                shard.clear()
            if done % 16 == 0 or done in (1, total):
                _progress(done, total, "episode")
    if done != total:
        raise RuntimeError("Incomplete synthetic cache")
    manifest.update(_timing(device, start))
    _write_json(root / "manifest.json", manifest)
    return manifest


def _load_split(root, manifest, split, limit):
    expected = manifest["n_" + split]
    if limit:
        expected = min(expected, limit)
    rows = []
    for path in manifest["shards"][split]:
        if Path(path).name != path or not path.startswith(split + "-"):
            raise ValueError("Cache shard outside the requested split")
        rows.extend(torch.load(root / path, map_location="cpu", weights_only=True, mmap=True))
        if limit and len(rows) >= limit:
            rows = rows[:limit]
            break
    if (not rows or len(rows) != expected or any(row["split"] != split for row in rows)
            or len({r["episode_id"] for r in rows}) != len(rows)):
        raise ValueError(f"Empty, incomplete or mislabeled {split} cache")
    return rows


def _collate(rows, device):
    def padded(name):
        return pad_sequence([row[name] for row in rows], batch_first=True)

    inputs = {key: padded(key) for key in ("unit_l12", "unit_l20", "unit_valid", "can_write")}
    for key in ("q_l12", "q_l20"):
        inputs[key] = torch.stack([r[key] for r in rows])
    targets = {key: padded(key) for key in ("stale_unit_mask", "is_overwrite_unit", "hard_negative_mask")}
    batch, units = inputs["can_write"].shape
    pages = max(1, max(r["page_weights"].size(1) for r in rows))
    inputs["page_weights"] = torch.zeros(batch, units, pages)
    inputs["eligible_mask"] = torch.zeros(batch, pages, dtype=torch.bool)
    targets["supersede"] = torch.zeros(batch, units, units, dtype=torch.bool)
    for key in ("role_id", "is_update"):
        targets[key] = torch.tensor([r[key] for r in rows])
    for key in ("latest_pages", "target_pages"):
        targets[key] = torch.zeros(batch, pages, dtype=torch.bool)
    for i, row in enumerate(rows):
        n, p = row["page_weights"].shape
        inputs["page_weights"][i, :n, :p] = row["page_weights"]
        # Older synthetic shards have one sink and no excluded remote pages.
        eligible = row.get("eligible_page_ids", range(1, p))
        inputs["eligible_mask"][i, eligible] = True
        for key in ("latest_pages", "target_pages"):
            targets[key][i, row[key]] = True
        for u, t in row["supersede_pairs"]:
            targets["supersede"][i, u, t] = True
    return tuple({k: v.to(device) for k, v in group.items()} for group in (inputs, targets))


def _auroc(scores, labels):
    """Mann-Whitney ROC area with half credit for ties."""
    positives = int(labels.sum())
    negatives = labels.numel() - positives
    if not positives or not negatives:
        return None
    ordered, index = scores.sort()
    _, group, counts = torch.unique_consecutive(ordered, return_inverse=True, return_counts=True)
    midrank = counts.cumsum(0) - (counts.double() - 1) / 2
    total = midrank[group][labels[index]].sum().item()
    return (total - positives * (positives + 1) / 2) / (positives * negatives)


def _tune_threshold(scores, labels, hard_negatives, page_max):
    """Optimize unit F1 subject to the episode-level no-update activation limit."""
    negatives = ~labels
    hard_negatives = hard_negatives & negatives
    n_negative = max(1, int(negatives.sum()))
    n_hard = max(1, int(hard_negatives.sum()))
    trials = []
    for threshold in _THRESHOLDS:
        pred = scores >= threshold
        tp = int((pred & labels).sum())
        f1 = 2 * tp / max(1, int(pred.sum() + labels.sum()))
        false_alarms = int((page_max >= threshold).sum())
        trials.append(dict(act_thresh=threshold, val_stale_f1=f1,
                           val_stale_fp_rate=int(pred[negatives].sum()) / n_negative,
                           val_hard_negative_fp_rate=int(pred[hard_negatives].sum()) / n_hard,
                           non_update_fp_rate=false_alarms / len(page_max) if len(page_max) else None,
                           non_update_fp_count=false_alarms))
    feasible = [t for t in trials if (t["non_update_fp_rate"] or 0.) <= .05]
    if not feasible:
        best = min(trials, key=lambda t: (t["non_update_fp_rate"], -t["val_stale_f1"],
                                          t["val_stale_fp_rate"]))
    else:
        best = max(feasible, key=lambda t: (t["val_stale_f1"], -t["val_stale_fp_rate"],
                                            -abs(t["act_thresh"] - .5)))
    return dict(best, threshold_grid=trials, threshold_fallback=not feasible,
                non_update_count=len(page_max))


@torch.inference_mode()
def _validate(model, rows, device, batch_size, k):
    """Keep val_role_acc as the auxiliary head metric and score the effective routing role."""
    model.eval()
    scores, labels, hard_negatives, pages, units = [], [], [], [], []
    recall = {"latest": [], "role": []}
    nontrivial_recall = {"latest": [], "role": []}
    aux_correct = effective_correct = n_eligible_gt_k = 0
    for start in range(0, len(rows), batch_size):
        inputs, y = _collate(rows[start:start + batch_size], device)
        out = model(**inputs)
        valid = out["writable"]
        non_update = ~y["is_update"]
        eligible = inputs["eligible_mask"]
        scores.append(out["stale_prob"][valid].cpu())
        labels.append(y["stale_unit_mask"][valid].cpu())
        hard_negatives.append((non_update[:, None] | y["hard_negative_mask"])[valid].cpu())
        # Use the router's overlap-weighted probabilities on the same physical pages as deployment.
        pages.append(out["stale_prob_page"].masked_fill(~eligible, 0.).amax(1)[non_update].cpu())
        units.append(out["stale_prob"].masked_fill(~valid, 0.).amax(1)[non_update].cpu())
        aux_correct += int((out["role_logits"].argmax(1) == y["role_id"]).sum())
        effective_correct += int((out["effective_role"] == y["role_id"]).sum())
        nontrivial = eligible.sum(1) > k
        n_eligible_gt_k += int(nontrivial.sum())
        for name, task in (("latest", "latest"), ("role", "target")):
            logits = out[f"page_{task}_logits"].masked_fill(~eligible, -torch.inf)
            top = logits.topk(min(k, logits.size(1))).indices
            gold = y[task + "_pages"] & eligible
            count = gold.sum(1)
            fraction = gold.gather(1, top).sum(1) / count.clamp_min(1)
            recall[name].extend(fraction[count > 0].tolist())
            nontrivial_recall[name].extend(fraction[nontrivial & (count > 0)].tolist())
    scores, labels, hard_negatives, pages, units = map(
        torch.cat, (scores, labels, hard_negatives, pages, units))
    result = _tune_threshold(scores, labels, hard_negatives, pages)
    threshold = result["act_thresh"]
    result.update(val_role_acc=aux_correct / len(rows), aux_role_acc=aux_correct / len(rows),
                  effective_role_acc=effective_correct / len(rows), val_stale_auroc=_auroc(scores, labels),
                  val_noop_exact_rate=int((pages < threshold).sum()) / len(pages) if len(pages) else None,
                  val_unit_noop_rate=int((units < threshold).sum()) / len(units) if len(units) else None,
                  val_top_k=k, val_n_eligible_gt_k=n_eligible_gt_k)
    for name, values in recall.items():
        result[f"val_page_{name}_recall_at_k"] = fmean(values) if values else None
        result[f"val_page_{name}_count"] = len(values)
        ranked = nontrivial_recall[name]
        result[f"val_page_{name}_recall_at_k_nontrivial"] = fmean(ranked) if ranked else None
        result[f"val_page_{name}_count_nontrivial"] = len(ranked)
    result["val_selection_score"] = (
        result["val_stale_f1"] + result["effective_role_acc"]
        + .5 * ((result["val_page_latest_recall_at_k_nontrivial"] or 0.)
                + (result["val_page_role_recall_at_k_nontrivial"] or 0.))
        - result["val_stale_fp_rate"] - 2 * (result["non_update_fp_rate"] or 0.))
    return result


def train(args, device):
    start = perf_counter()
    root = args.output_dir
    manifest = json.loads((args.cache_dir / "manifest.json").read_text())
    if manifest["source"] != _SOURCE or manifest["layers"] != [12, 20] or manifest["pool_last_k"] != 8:
        raise ValueError("Expected a synthetic Route B feature cache")
    train_rows, val_rows = (_load_split(args.cache_dir, manifest, split, args.max_episodes)
                            for split in ("train", "val"))
    config = dict(input_dim=manifest["input_dim"], d_state=args.d_state, variant=args.variant,
                  grad_checkpoint=args.grad_checkpoint, chunk_size=args.chunk_size)
    model = KVBindNLRouter(**config).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr)
    rng = random.Random(args.seed)
    total = math.ceil(len(train_rows) / args.batch_size) * args.epochs
    warmup = max(1, round(.05 * total))
    history, best, step = [], None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(train_rows)
        running = torch.zeros((), device=device)
        for i in range(0, len(train_rows), args.batch_size):
            inputs, y = _collate(train_rows[i:i + args.batch_size], device)
            step += 1
            phase = (step - warmup) / max(1, total - warmup)
            factor = step / warmup if step <= warmup else .5 * (1 + math.cos(math.pi * phase))
            optim.param_groups[0]["lr"] = args.lr * factor
            optim.zero_grad(set_to_none=True)
            loss, _ = compute_kvbind_nl_loss(model(**inputs), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optim.step()
            running += loss.detach() * len(y["role_id"])
            if step % 32 == 0 or step in (1, total):
                _progress(step, total, "step")
        metrics = _validate(model, val_rows, device, args.batch_size, args.val_top_k)
        metrics.update(epoch=epoch, train_loss=float(running) / len(train_rows))
        history.append(metrics)
        if best is None or metrics["val_selection_score"] > best["val_selection_score"]:
            best = metrics
            with _atomic_output(root / "ckpt_best.pt") as tmp:
                torch.save(dict(config=config, model=model.state_dict(), act_thresh=best["act_thresh"],
                                selected_on="synthetic_val", metrics=best, seed=args.seed,
                                cache_model_path=manifest["model_path"]), tmp)
        _write_json(root / "val_history.json", history)
    summary = dict(best=best, act_thresh=best["act_thresh"], selected_on="synthetic_val",
                   config=config, seed=args.seed, commit_sha=_commit_sha(), manifest=manifest,
                   n_train=len(train_rows), n_val=len(val_rows), lr=args.lr, epochs=args.epochs,
                   batch_size=args.batch_size, steps=step, **_timing(device, start))
    _write_json(root / "summary.json", summary)
    return summary


def _score_answer(row, item, ku):
    from .metrics import score_longmemeval_item, score_nolima_item

    text, pages = row["text"], row["late_layer_union_pages"]
    if ku:
        scores = score_longmemeval_item(text, item.gold_answer, pages, item.latest_evidence_pages,
                                        item.earlier_evidence_pages)
    else:
        scores = score_nolima_item(text, item.gold_answers, pages, item.gold_needle_pages)
        # Keep the native containment scores and add comparable best-alias metrics.
        aliases = [score_longmemeval_item(text, answer, pages, set(), set())
                   for answer in item.gold_answers]
        for key in ("ans_substr_num", "ans_substr", "token_f1", "token_recall"):
            scores[key] = max(score[key] for score in aliases)
    return scores


@torch.inference_mode()
def _evaluate_item(engine, router, item, ku, roles, max_new_tokens, args):
    from .diag_qwen3b_ceiling import oracle_for_item, snap_rollout

    state, prompt, doc = capture_public(engine, item.prefix_ids, item.question_ids)
    before = prefix_digest(state)
    out = route_public(router, doc)
    if not all(torch.isfinite(out[key]).all() for key in
               ("role_logits", "stale_prob_page", "boost_prob_page")):
        raise ValueError("Nonfinite router prediction")
    aux_role = ROLES[int(out["role_logits"].argmax())]
    effective_role = ROLES[out["effective_role"].item()]
    page_max = float(out["stale_prob_page"][0, doc.eligible_page_ids].amax()) if doc.eligible_page_ids else 0.
    results = {}
    for arm in ("S", *ARMS, "Oold", "Orole_replay_k16"):
        start = perf_counter()
        oracle = arm.startswith("O")
        static = prompt.stock_static_pages
        detail = {}
        if arm in ARMS:
            mod = modulate_pages(out, prompt.raw_importance, doc.eligible_page_ids, doc.top_k,
                                 arm=arm, act_thresh=router.act_thresh, hard_evict=args.hard_evict,
                                 beta_stale=args.beta_stale, beta_boost=args.beta_boost)
            static = mod.slates
            detail.update(activated=mod.activated, noop=mod.noop,
                          excluded_pages=sorted(mod.excluded_pages), role=effective_role,
                          effective_role=effective_role, aux_role=aux_role,
                          max_stale_prob_page=page_max, act_thresh=router.act_thresh)
        elif oracle:
            # Evaluator-only evidence enters after every learned slate is complete.
            oracle_role = "current"
            if arm == "Orole_replay_k16" and ku:
                oracle_role = (roles[item.question_id] if roles is not None
                               else classify_temporal_role(doc.raw_question))
            static, detail = oracle_for_item(prompt, state, item, arm, oracle_role, doc.top_k)
        row = snap_rollout(engine, state, doc.question_ids, prompt, static,
                           replay=arm == "Orole_replay_k16", max_new_tokens=max_new_tokens,
                           expected_k=detail.get("k_eff"))
        if detail.get("noop") and (row["changed_slates"] or row["token_ids"] != results["S"]["token_ids"]):
            raise RuntimeError(f"{arm} changed a stock slate or answer while inactive")
        after = prefix_digest(state)
        if before != after:
            raise RuntimeError(f"{arm} changed the shared prefix")
        row.update(arm=arm, evaluator_oracle=oracle, hash_before=before, hash_after=after,
                   prefix_len=state.prefix_len, backend_path=state.backend_path,
                   n_units=len(doc.units), arm_wall_sec=perf_counter() - start, **detail)
        results[arm] = row
    for row in results.values():
        row["scores"] = _score_answer(row, item, ku)
    return results


def _summarize_blocks(blocks, ku):
    from .diag_qwen3b_ceiling import paired_changes

    key = "ans_substr_num" if ku else "contains_ci"
    stock = [block["S"]["scores"][key] for block in blocks]
    summary = {}
    for arm in blocks[0]:
        rows = [block[arm] for block in blocks]
        scores = {k: fmean(row["scores"][k] for row in rows) for k in rows[0]["scores"]}
        summary[arm] = dict(
            **paired_changes([r["scores"][key] for r in rows], stock), paired_metric=key,
            SubNum=scores["ans_substr_num"], Substr=scores["ans_substr"], F1=scores["token_f1"],
            TokenRecall=scores["token_recall"], scores=scores, evaluator_oracle=rows[0]["evaluator_oracle"],
            activated=sum(r.get("activated", False) for r in rows),
            noop=sum(r.get("noop", False) for r in rows),
            short_pool_items=sum(r.get("short_pool", False) for r in rows),
            changed_slate_vs_S_frac=fmean(r["changed_slate_vs_S_frac"] for r in rows),
            role_counts=dict(Counter(r["role"] for r in rows if "role" in r)),
            aux_role_counts=dict(Counter(r["aux_role"] for r in rows if "aux_role" in r)),
        )
    return summary


def _cohorts(args, tokenizer):
    from .datasets import load_longmemeval_ku_items, load_nolima_items

    root = args.data_path
    for name in args.benchmarks:
        ku = name == _KU
        for length in args.lengths or ((8192, 16384) if ku else (4096, 16384)):
            skipped = []
            if ku:
                path = root / "longmemeval_s_cleaned.json" if root.is_dir() else root
                items = load_longmemeval_ku_items(path, tokenizer, length, max_items=args.max_items,
                                                  skipped=skipped, prompt_mode="chat")
            else:
                path = root / "nolima" if (root / "nolima").is_dir() else root
                items = load_nolima_items(path, tokenizer, length, seed=1, n_items=100, prompt_mode="chat")
                items = items[:args.max_items]
            if not items:
                raise ValueError(f"Empty {name} cohort at {length} tokens")
            yield name, length, items, skipped


@torch.inference_mode()
def eval_zeroshot(args, device):
    from .diag_qwen3b_ceiling import load_reader

    start = perf_counter()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if ckpt.get("selected_on") != "synthetic_val" or ckpt["act_thresh"] not in _THRESHOLDS:
        raise ValueError("Expected a frozen synthetic validation checkpoint")
    router = KVBindNLRouter(**ckpt["config"], act_thresh=ckpt["act_thresh"])
    router.load_state_dict(ckpt["model"])
    router.to(device).eval().requires_grad_(False)
    engine = load_reader(args.model_path, device, seed=args.seed)
    if len(engine.model.model.layers) != 28 or engine.model.config.hidden_size != router.input_dim:
        raise ValueError("Expected a complete 28-block reader matching the cached feature width")
    roles = json.loads(args.roles_json.read_text()) if args.roles_json else None
    jobs = list(_cohorts(args, engine.tokenizer))
    total = sum(len(items) for _, _, items, _ in jobs)
    args.output_dir.mkdir(exist_ok=True, parents=True)
    cohorts, done = [], 0
    with (args.output_dir / "items.jsonl").open("w", encoding="utf-8") as stream:
        for name, length, items, skipped in jobs:
            tick = perf_counter()
            blocks = []
            ku = name == _KU
            limit = args.max_new_tokens or (32 if ku else 24)
            for index, item in enumerate(items):
                begin = perf_counter()
                block = _evaluate_item(engine, router, item, ku, roles, limit, args)
                identity = (dict(question_id=item.question_id) if ku else
                            dict(experiment=item.exp_id, test=item.test_id, book=item.book_idx,
                                 question_type=item.question_type, depth=item.depth))
                timing = _timing(device, begin)
                for row in block.values():
                    row.update(benchmark=name, length=length, loader_index=index, **identity, **timing)
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                blocks.append(block)
                done += 1
                _progress(done, total)
            cohorts.append(dict(benchmark=name, length=length, n_items=len(items),
                                max_new_tokens=limit, skipped_question_ids=skipped,
                                arms=_summarize_blocks(blocks, ku), **_timing(device, tick)))
    summary = dict(commit_sha=_commit_sha(), model_path=str(args.model_path), checkpoint=str(args.checkpoint),
                   cache_model_path=ckpt["cache_model_path"], n_items=done, seed=args.seed,
                   canary=str(args.model_path) == "tiny" or args.max_items is not None,
                   variant=router.variant, act_thresh=router.act_thresh, selected_on=ckpt["selected_on"],
                   validation=ckpt.get("metrics"),
                   beta_stale=args.beta_stale, beta_boost=args.beta_boost, hard_evict=args.hard_evict,
                   prompt_mode="chat", page_size=64, local_window=512, sink_pages=1, obs_window=32,
                   top_k=16, nolima_seed=1, ku_role_source=str(args.roles_json or "classify_temporal_role"),
                   cohorts=cohorts, **_timing(device, start))
    _write_json(args.output_dir / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("cache-features", "train", "eval-zeroshot"))
    parser.add_argument("--device", help="defaults to CPU for tiny and CUDA for full-width runs")
    parser.add_argument("--model-path", type=Path, help="local Qwen2.5-1.5B-Instruct directory or tiny")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--n-train", type=int, default=4096)
    parser.add_argument("--n-val", type=int, default=512)
    parser.add_argument("--n-test", type=int, default=512, help="zero skips synthetic test caching")
    parser.add_argument("--min-sessions", type=int,
                        help=f"minimum history length (default {CACHE_SESSIONS[0]}, tiny {SMOKE_SESSIONS[0]})")
    parser.add_argument("--max-sessions", type=int,
                        help=f"maximum history length (default {CACHE_SESSIONS[1]}, tiny {SMOKE_SESSIONS[1]})")
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument("--max-episodes", type=int, help="canary cap per synthetic split")
    parser.add_argument("--shard-size", type=int, default=128)
    parser.add_argument("--variant", choices=VARIANTS, default="wy_hier")
    parser.add_argument("--d-state", type=int, default=64)
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--val-top-k", type=int, default=16)
    parser.add_argument("--checkpoint", "--ckpt", type=Path)
    parser.add_argument("--data-path", type=Path, help="data root, cleaned KU JSON or NoLiMa directory")
    parser.add_argument("--benchmarks", "--benchmark", nargs="+", choices=(_KU, "ku", "nolima", "both"),
                        default=["both"])
    parser.add_argument("--lengths", type=int, nargs="+")
    parser.add_argument("--max-items", type=int, help="canary cap per external cohort")
    parser.add_argument("--max-new-tokens", type=int, help="default KU 32, NoLiMa 24")
    parser.add_argument("--roles-json", type=Path, help="optional evaluator-only KU role labels by question ID")
    parser.add_argument("--hard-evict", action="store_true")
    parser.add_argument("--beta-stale", type=float, default=4.)
    parser.add_argument("--beta-boost", type=float, default=4.)
    args = parser.parse_args(argv)
    if min(args.n_train, args.n_val, args.shard_size, args.epochs, args.batch_size, args.lr,
           args.val_top_k, *(n for n in (args.max_episodes, args.max_new_tokens, args.max_items)
                             if n is not None)) <= 0 or args.n_test < 0:
        parser.error("Invalid training or evaluation count or learning rate")
    if args.mode != "train" and args.model_path is None:
        parser.error("Specify --model-path for caching and zero-shot evaluation")
    if args.mode != "cache-features" and args.output_dir is None:
        parser.error("Specify --output-dir for training and evaluation")
    if args.mode != "eval-zeroshot" and args.cache_dir is None:
        parser.error("Specify --cache-dir for caching and training")
    if args.mode == "eval-zeroshot":
        if not args.data_path or not args.checkpoint:
            parser.error("Zero-shot evaluation needs --data-path and --checkpoint")
        args.benchmarks = ([_KU, "nolima"] if "both" in args.benchmarks else
                           list(dict.fromkeys(_KU if s == "ku" else s for s in args.benchmarks)))
    tiny = str(args.model_path) == "tiny"
    if args.mode == "cache-features":
        low, high = SMOKE_SESSIONS if tiny else CACHE_SESSIONS
        if args.min_sessions is None:
            args.min_sessions = low if args.max_sessions is None else min(low, args.max_sessions)
        if args.max_sessions is None:
            args.max_sessions = max(high, args.min_sessions)
        if not 3 <= args.min_sessions <= args.max_sessions:
            parser.error("Expected 3 <= min-sessions <= max-sessions")
    if args.mode == "train" and args.device is None:
        tiny = json.loads((args.cache_dir / "manifest.json").read_text())["model_path"] == "tiny"
    device = torch.device(args.device or ("cpu" if tiny else "cuda"))
    if device.type == "cuda":
        torch.cuda.set_device(device.index or 0)
        torch.cuda.reset_peak_memory_stats(device)
    elif tiny:
        torch.set_num_threads(1)
    torch.default_generator.manual_seed(args.seed)
    run = {"cache-features": cache_features, "train": train, "eval-zeroshot": eval_zeroshot}
    return run[args.mode](args, device)


if __name__ == "__main__":
    main()
