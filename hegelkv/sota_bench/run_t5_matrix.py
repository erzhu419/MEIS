"""Run one T5 lane. Use a separate runs directory for --max-items canaries.

python -m hegelkv.sota_bench.run_t5_matrix --mode matrix --lane 0 \
    --data-path DATA --model-path MODEL --runs-dir RUNS

For lanes 8 and 9 use --mode r6_parity or --mode r6_state_control.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
from itertools import zip_longest
import json
import os
from pathlib import Path
import re
import socket
from statistics import fmean

import torch

from ..r6_qwen_adapter import load_r6_checkpoint
from ..train_eval import _clock, _commit_sha, _write_json
from .datasets import load_longmemeval_ku_items, load_nolima_items, load_r6_items
from .metrics import score_r6_item
from .replay_engine import run_shared_prefix_item
from .run_sota_eval import _load_model, _meis_routes
from .sparse_qwen import SparseQwenEngine, prefix_digest


_ROOT = Path(__file__).resolve().parents[2]
_MATRIX = _ROOT / "workflow/01_v3_hegel_kv/attachments_turn5/MEIS_T5_matrix.json"
_CKPTS = _ROOT / "hegelkv/runs/sota_bench/ckpts"
_NOTICE_ARMS = ("operative_notice", "neutral_notice", "swapped_notice")
_SEEDS = (1, 2, 3)


def _sha_ids(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def _digests(prefix, question):
    return dict(prefix_sha256=_sha_ids(prefix), question_sha256=_sha_ids(question))


def _sha_files(paths):
    paths = sorted(paths)
    digest = hashlib.sha256()
    for path in paths:
        if len(paths) > 1:
            digest.update(path.name.encode())
        with path.open("rb") as f:
            for block in iter(lambda: f.read(2**20), b""):
                digest.update(block)
    return digest.hexdigest()


def _peak(device):
    return torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.


def _progress(current, total):
    print("SCHEDULEURM_PROGRESS", json.dumps(dict(current=current, total=total, unit="item")),
          flush=True)


def _matrix_items(data, tokenizer, cohort, common):
    # Shard the *result* of the frozen loader. In particular, preserve NoLiMa's
    # RNG stream and KU's skips even for a single-item canary.
    length = cohort["seq_len"]
    kwargs = dict(page_size=common["page_size"], prompt_mode=common["external_prompt_mode"])
    skipped = []
    if cohort["benchmark"] == "longmemeval_ku":
        path = data / "longmemeval_s_cleaned.json" if data.is_dir() else data
        items = load_longmemeval_ku_items(path, tokenizer, length, skipped=skipped,
                                          local_window=common["local_window"], **kwargs)
    else:
        path = data / "nolima" if (data / "nolima").is_dir() else data
        items = load_nolima_items(path, tokenizer, length, n_items=cohort["n"],
                                 seed=common["seed"], **kwargs)
    return items, skipped


def _matrix(args, engine, meta):
    manifest = json.loads(args.matrix.read_text(encoding="utf-8"))
    common = manifest["common"]
    locked = dict(page_size=64, local_window=512, sink_pages=1, top_k=16, obs_window=32,
                  external_prompt_mode="chat", seed=1, snap_dense_early_layers=0,
                  quest_dense_early_layers=2, quest_beam=32, oracle_seed=41028,
                  bootstrap_seed=41028)
    if any(common[k] != v for k, v in locked.items()):
        raise ValueError("matrix does not match frozen T5 settings")
    jobs = [(c, s["loader_indices"][:args.max_items]) for c in manifest["cohorts"]
            if args.seq_len in (None, c["seq_len"]) for s in c["shards"] if s["lane"] == args.lane]
    if not jobs:
        raise ValueError("no matching lane and length in T5 manifest")
    current, total = 0, sum(len(indices) for _, indices in jobs)
    for cohort, indices in jobs:
        start = _clock(engine.device)
        bench, length = cohort["benchmark"], cohort["seq_len"]
        arms = args.arms or cohort["arms"]
        if len(set(arms)) != len(arms) or not set(arms) <= set(cohort["arms"]):
            raise ValueError(f"duplicate or unsupported arm in {arms} for {bench}")
        items, skipped = _matrix_items(args.data_path, engine.tokenizer, cohort, common)
        if len(items) != cohort["n"] and args.max_items is None:
            raise ValueError(f"{bench} {length}: got {len(items)} items, expected {cohort['n']}")
        if not indices or min(indices) < 0 or max(indices) >= len(items):
            raise ValueError("invalid shard indices for loaded cohort")
        flags = {k: locked[k] for k in ("top_k", "obs_window", "snap_dense_early_layers",
                                        "quest_dense_early_layers", "quest_beam", "oracle_seed")}
        flags["max_new_tokens"] = cohort["max_new_tokens"]
        header = dict(meta, benchmark=bench, length=length, seed=common["seed"],
                      prompt_mode=common["external_prompt_mode"], **flags)
        stem = f"lane{args.lane}_{bench}_{length}"
        files = {a: args.runs_dir / f"{stem}_{a}.jsonl" for a in arms}
        counts, hashes, backend = Counter(), [], None
        oold_short_pool_count = 0
        with ExitStack() as stack:
            streams = {a: stack.enter_context(p.open("x", encoding="utf-8")) for a, p in files.items()}
            for idx in indices:
                item = items[idx]
                identity = dict(loader_index=idx, **_digests(item.prefix_ids, item.question_ids))
                if bench == "longmemeval_ku":
                    identity.update(question_id=item.question_id)
                else:
                    identity.update(experiment=item.exp_id, test=item.test_id, depth=item.depth,
                                    book=item.book_idx, question_type=item.question_type)
                tick = _clock(engine.device)
                result = run_shared_prefix_item(engine, item, benchmark=bench, arms=arms, **flags)
                elapsed = _clock(engine.device) - tick
                if set(result) != set(arms):
                    raise ValueError("incomplete arm block")
                if "Oold" in result:
                    oold_short_pool_count += int(result["Oold"]["oold_short_pool"])
                first = result[arms[0]]
                backend = backend or first["backend_path"]
                detection = first["detection"]
                counts["activated"] += int(detection["activated"])
                counts["positive_gate"] += int(detection["g"] > 0)
                counts["scan_count"] += detection["scan_count"]
                counts[detection["role"]] += 1
                for arm, row in result.items():
                    if not (first["hash_before"] == row["hash_before"] == row["hash_after"]
                            and backend == row["backend_path"] and detection == row["detection"]):
                        raise RuntimeError("inconsistent item prefix, backend or detector")
                    counts[f"noop_{arm}"] += int(row["noop"])
                    record = dict(row, **header, **identity, arm=arm, item_wall_sec=elapsed,
                                  peak_vram_mb=_peak(engine.device))
                    record.setdefault("wall_sec", elapsed)
                    streams[arm].write(json.dumps(record, allow_nan=False) + "\n")
                    streams[arm].flush()
                hashes.append(dict(identity, prefix_kv_sha256=first["hash_before"]))
                current += 1
                _progress(current, total)
        summary = dict(header, arms=arms, n_items=len(indices), n_loaded=len(items),
                       oold_short_pool_count=oold_short_pool_count,
                       skipped_question_ids=skipped, backend_path=backend, digests=hashes,
                       detector_stats=dict(counts), peak_vram_mb=_peak(engine.device),
                       wall_sec=_clock(engine.device) - start, manifest_sha256=_sha_files([args.matrix]),
                       timing_scope="shard including data loading and dispatch, item time across arms")
        _write_json(args.runs_dir / f"{stem}_{'-'.join(arms)}_summary.json", summary)


# The writer sees the public stream up to the initial cut, one authorized
# notice (or a neutral page), and the live question. It has no access to the
# reader, answer keys, redaction indices or raw pair.
_RECORD = re.compile(r"\bVault (\w+) -> XXXX\b")
_BINDING = re.compile(r"\bProject (\w+) (?:initially used|officially uses) Vault (\w+)\.")
_UPDATE = re.compile(r"Update: Project (\w+) now (?:(?:ignores|blocks) Vault \w+ and )?"
                     r"(?:chooses|trusts) Vault (\w+)(?: and (?:ignores|blocks) Vault \w+)?\.")
_ENTITY = re.compile(r"\bProject (\w+)'s active\b")


def _dictionary_lookup(pages, notice, question):
    directory, registry = {}, {}
    for page, text in pages:
        for vault in _RECORD.findall(text):
            if vault in directory:
                raise ValueError("nonunique vault address")
            directory[vault] = page
        for entity, vault in _BINDING.findall(text):
            if entity in registry:
                raise ValueError("nonunique initial project")
            registry[entity] = vault
    updates = _UPDATE.findall(notice)
    if len(updates) > 1 or ("Update:" in notice and len(updates) != 1):
        raise ValueError("expected exactly one operative clause per notice")
    for entity, vault in updates:
        if entity not in registry:
            raise ValueError("unregistered project in notice")
        registry[entity] = vault

    # Charge the actual bytes of both dictionaries at the writer/reader cut.
    state = json.dumps([registry, directory], separators=(",", ":"), sort_keys=True).encode()
    live, addresses = json.loads(state)
    entity, = _ENTITY.findall(question)
    vault = live[entity]
    # A parse op is one regex scan or one parsed record. Count the final
    # two dictionary lookups separately from parsing.
    scans = 2 * len(pages) + 2
    records = len(directory) + len(registry) + len(updates) + 1
    return dict(page=addresses[vault], vault=vault, dictionary_bytes=len(state),
                parse_ops=scans + records, scans=scans, parsed_records=records, lookup_ops=2,
                parsed_bytes=sum(len(s.encode()) for _, s in pages) + len(notice.encode())
                             + len(question.encode()))


def r6_state_route(tokenizer, pair, world, mode="operative_notice", page_size=64):
    """Construct the redacted lexical view of an R6 test pair, then parse it."""
    if (mode not in _NOTICE_ARMS or world not in (0, 1)
            or not 0 < page_size < pair.initial_end <= pair.directive_start):
        raise ValueError("invalid notice intervention, world or time cut")
    # Match _pair_streams' lexical cut. Skip the sink, *never read* any of
    # the four private tokens, and substitute four public X tokens in place.
    public, pos = [], page_size
    for offset in sorted(pair.payload_positions.tolist()):
        if not pos <= offset <= pair.initial_end - 4:
            raise ValueError("invalid redaction span")
        public.extend(pair.prefix_ids[pos:offset].tolist())
        public.extend([pair.lexical_mask] * 4)
        pos = offset + 4
    public.extend(pair.prefix_ids[pos:pair.initial_end].tolist())
    pages = [(1 + start // page_size, tokenizer.decode(public[start:start + page_size]))
             for start in range(0, len(public), page_size)]
    notice = (pair.neutral_page if mode == "neutral_notice" else
              pair.directives[1 - world if mode == "swapped_notice" else world])
    return _dictionary_lookup(pages, tokenizer.decode(notice.tolist()),
                              tokenizer.decode(list(pair.questions[0])))


def _read_r6(engine, state, item, page):
    """Exercise the frozen generate path with a fresh online cache, K=1, d=0."""
    forced = [page] if page in state.eligible_page_ids.tolist() else []
    first = []

    def capture_first(_module, _inputs, logits):
        if not first:
            first.append(logits[:, -1:].detach().float().cpu())

    hook = engine.model.lm_head.register_forward_hook(capture_first)
    try:
        result = engine.generate(state, item.question_ids, method="forced_pages", top_k=1,
                                 forced_pages=forced, dense_early_layers=0, max_new_tokens=12)
    finally:
        hook.remove()
    logits, = first
    if not torch.isfinite(logits).all():
        raise ValueError("nonfinite R6 prompt logits")
    if any(pages != forced for pages in result.selected_pages_union.values()):
        raise RuntimeError("forced page selection differs from effective input")
    scores = score_r6_item(result.text, result.token_ids, item.gold_answer, item.stale_answer,
                           result.late_layer_query_pages, item.gold_page, item.stale_page)
    match = re.search(r"(?<![0-9])([0-9]{4})(?![0-9])", result.text)
    return dict(pair_id=item.pair_id, world=item.world, gold_page=item.gold_page,
                gold_answer=item.gold_answer, route_correct=forced == [item.gold_page],
                selected_page=page, forced_pages=forced, excluded_pages=sorted(item.excluded_pages),
                token_ids=result.token_ids, text=result.text, code=match[1] if match else None,
                first_logits_sha256=hashlib.sha256(logits.numpy().tobytes()).hexdigest(),
                decode_ms_per_tok=result.decode_ms_per_tok, **scores), logits


def _r6_block(engine, prefix, requests):
    """Evaluate all requests in one block on exactly one physical prefix."""
    state = engine.prefill_prefix(prefix, requests[0][0].excluded_pages)
    before = prefix_digest(state)
    oracle = None
    rows = []
    for item, arm, seed, route in requests:
        if state.excluded_pages != item.excluded_pages:
            raise RuntimeError("inconsistent reader exclusions")
        row, logits = _read_r6(engine, state, item, route["page"])
        after = prefix_digest(state)
        if after != before:
            raise RuntimeError(f"mutated R6 prefix for {arm}")
        row.update(arm=arm, seed=seed, hash_before=before, hash_after=after,
                   backend_path=state.backend_path, **_digests(prefix, item.question_ids), **route)
        if arm == "oracle_page":
            if not row["route_correct"]:
                raise RuntimeError("reference page is ineligible")
            oracle = row, logits
        elif arm == "b1_symtree":
            ref, ref_logits = oracle
            if row["question_sha256"] != ref["question_sha256"]:
                raise RuntimeError("different reader prompts")
            row.update(matched=ref["forced_pages"] == row["forced_pages"],
                       first_logits_max_abs_diff=(logits - ref_logits).abs().max().item(),
                       logit_mismatch=row["first_logits_sha256"] != ref["first_logits_sha256"],
                       token_id_mismatch=row["token_ids"] != ref["token_ids"],
                       code_score_mismatch=(row["code"] != ref["code"]
                                            or row["exact_4digit"] != ref["exact_4digit"]))
            row["token_differences"] = [
                dict(index=i, oracle=left, meis=right)
                for i, (left, right) in enumerate(zip_longest(ref["token_ids"], row["token_ids"]))
                if left != right
            ]
        rows.append(row)
    return rows


def _parity_pair(engine, worlds, checkpoints, amp):
    routes = {}
    for seed, checkpoint in checkpoints.items():
        start = _clock(engine.device)
        pages, width = _meis_routes(checkpoint, worlds[0].raw_r6_pair, engine.model.model,
                                    engine.device, amp)
        elapsed = _clock(engine.device) - start
        routes[seed] = [dict(page=live, width=width, pair_route_sec=elapsed)
                        for live, _ in pages]
    rows = []
    for item in worlds:
        requests = [(item, "oracle_page", None, dict(page=item.gold_page))]
        requests.extend((item, "b1_symtree", seed, routes[seed][item.world]) for seed in _SEEDS)
        rows.extend(_r6_block(engine, item.prefix_ids, requests))
    return rows


def _control_pair(engine, worlds):
    a, b = worlds
    pair = a.raw_r6_pair
    requests = {}
    for arm in _NOTICE_ARMS:
        for item in worlds:
            tick = _clock(engine.device)
            route = r6_state_route(engine.tokenizer, pair, item.world, arm, engine.page_size)
            route["route_sec"] = _clock(engine.device) - tick
            requests[arm, item.world] = item, arm, None, route

    # Intervene on the same notice in the writer and retained reader. For
    # eviction the directive is always absent from the reader's memory.
    if a.excluded_pages:
        if a.prefix_ids != b.prefix_ids:
            raise RuntimeError("evicted worlds must share the surviving prefix")
        rows = _r6_block(engine, a.prefix_ids, list(requests.values()))
    else:
        rows = []
        for src in worlds:
            rows.extend(_r6_block(engine, src.prefix_ids, [
                requests["operative_notice", src.world],
                requests["swapped_notice", 1 - src.world],
            ]))
        neutral = a.prefix_ids.copy()
        lo = a.directive_page * engine.page_size
        neutral[lo:lo + engine.page_size] = pair.neutral_page.tolist()
        rows.extend(_r6_block(engine, neutral, [requests["neutral_notice", w] for w in (0, 1)]))

    # Join evaluation labels only after the dictionary and the reader finish.
    for row in rows:
        w = row["world"]
        src = {"operative_notice": w, "swapped_notice": 1 - w, "neutral_notice": 0}[row["arm"]]
        live = requests["operative_notice", src][-1]
        row["follows_notice"] = (row["forced_pages"] == [worlds[src].gold_page]
                                 and row["vault"] == live["vault"])
        row["exact_intervened_target"] = row["code"] == worlds[src].gold_answer
    return rows


def _paired(rows, key):
    hits = Counter(r["pair_id"] for r in rows if r[key])
    return sum(n == 2 for n in hits.values())


def _r6_summary(rows, oracle):
    n = len(rows) // 2
    if {(r["pair_id"], r["world"]) for r in rows} != {(i, w) for i in range(n) for w in (0, 1)}:
        raise ValueError("incomplete R6 pairs")
    route, gen = _paired(rows, "route_correct"), _paired(rows, "exact_4digit")
    result = {k: rows[0][k] for k in ("benchmark", "length", "arm", "seed")}
    result.update(n_pairs=n, paired_route=route / n, paired_generation=gen / n,
                  mean_generation=fmean(r["exact_4digit"] for r in rows),
                  stale_copy_rate=fmean(r["stale_copy"] for r in rows))
    if result["arm"] == "b1_symtree":
        matched = [r for r in rows if r["matched"]]
        result.update(n_matched_worlds=len(matched),
                      parity_bound_ok=abs(gen - _paired(oracle, "exact_4digit")) <= n - route)
        for kind in ("code_score", "token_id", "logit"):
            key = kind + "_mismatch"
            result[key + "_worlds"] = [dict(pair_id=r["pair_id"], world=r["world"])
                                       for r in matched if r[key]]
    if result["arm"] in _NOTICE_ARMS:
        for k in ("dictionary_bytes", "parse_ops", "parsed_bytes"):
            result["mean_" + k] = fmean(r[k] for r in rows)
        result.update(follows_notice_rate=fmean(r["follows_notice"] for r in rows),
                      intervened_target_accuracy=fmean(r["exact_intervened_target"] for r in rows))
    return result


def _passed(row):
    if row["arm"] == "b1_symtree":
        return row["parity_bound_ok"] and not row["code_score_mismatch_worlds"]
    if row["arm"] == "oracle_page":
        return row["paired_route"] == 1
    if row["follows_notice_rate"] != 1:
        return False
    if row["arm"] == "neutral_notice":
        return row["paired_route"] == row["paired_generation"] == 0
    return row["paired_route"] == int(row["arm"] == "operative_notice")


def _r6(args, engine, meta, start):
    parity = args.mode == "r6_parity"
    output = args.runs_dir / f"{args.mode}.json"
    if output.exists():
        raise FileExistsError(f"use a fresh output path: {output}")
    checkpoints, checkpoint_hashes = {}, {}
    if parity:
        for seed in _SEEDS:
            path = args.ckpts_dir / f"b1_symtree_s{seed}" / "ckpt.pt"
            checkpoint = load_r6_checkpoint(path, engine.device)
            _, _, cfg, info = checkpoint
            if (info["seed"] != seed or info["arm"] != "b1_symtree"
                    or info["frozen_frontend"] != "kvbind_hier"
                    or info["input_dim"] != engine.model.config.hidden_size
                    or (cfg.page, cfg.local_window, cfg.top_pages) != (64, 512, 1)):
                raise ValueError(f"incompatible B1 checkpoint: {path}")
            checkpoints[seed] = checkpoint
            checkpoint_hashes[seed] = _sha_files([path])
        jobs = [("r6_retained", 16384), ("r6_evicted", 4096)]
    else:
        jobs = [(b, n) for b in ("r6_retained", "r6_evicted") for n in (4096, 16384)]
    n_pairs = min(args.max_items or 64, 64)
    rows, details = [], []
    current = 0
    for bench, length in jobs:
        items = load_r6_items(engine.tokenizer, length, split="test", n_pairs=n_pairs, seed=1,
                              evicted=bench == "r6_evicted", prompt_mode="raw")
        groups = {}
        for i in range(0, len(items), 2):
            worlds = items[i:i + 2]
            block = (_parity_pair(engine, worlds, checkpoints, args.amp) if parity
                     else _control_pair(engine, worlds))
            for row in block:
                row.update(benchmark=bench, length=length)
                groups.setdefault((row["arm"], row["seed"]), []).append(row)
            details.extend(block)
            for _ in worlds:
                current += 1
                _progress(current, len(jobs) * n_pairs * 2)
        oracle = groups.get(("oracle_page", None))
        rows.extend(_r6_summary(group, oracle) for group in groups.values())
    backend, = {r["backend_path"] for r in details}
    report = dict(meta, backend_path=backend, peak_vram_mb=_peak(engine.device),
                  wall_sec=_clock(engine.device) - start, split="test", seed=1,
                  prompt_mode="raw", max_new_tokens=12, top_k=1, dense_early_layers=0,
                  checkpoints_sha256=checkpoint_hashes, rows=rows, details=details,
                  passed=all(map(_passed, rows)))
    if not parity:
        report.update(dictionary_bytes="compact UTF-8 JSON of project and vault maps",
                      parse_ops="regex scans plus matched records, including query",
                      notice_intervention="writer and retained reader; evicted reader unchanged")
    _write_json(output, report)
    if not report["passed"]:
        raise RuntimeError(f"R6 invariant failed; see {output}")


def _run(args):
    import transformers

    commit = os.environ.get("HEGELKV_COMMIT_SHA") or _commit_sha()
    if not commit:
        raise ValueError("set HEGELKV_COMMIT_SHA when staging outside a git checkout")
    device = torch.device(args.device)
    device_id, device_name = str(device), "CPU"
    if device.type == "cuda":
        idx = device.index if device.index is not None else 0
        torch.cuda.set_device(idx)
        device = torch.device("cuda", idx)
        props = torch.cuda.get_device_properties(device)
        visible = os.getenv("CUDA_VISIBLE_DEVICES")
        ordinal = torch.cuda.current_device()
        physical = visible.split(",")[ordinal] if visible else ordinal
        device_id = str(getattr(props, "uuid", None) or f"{socket.gethostname()}/cuda:{physical}")
        device_name = props.name
        torch.cuda.set_per_process_memory_fraction(min(.9, 12 * 2**30 / props.total_memory), device)
        torch.cuda.reset_peak_memory_stats(device)
    start = _clock(device)
    torch.manual_seed(1)
    tokenizer, model = _load_model(args.model_path, device, args.amp)
    if args.amp == "bf16" and model.dtype != torch.bfloat16:
        raise RuntimeError("the requested BF16 reader was not loaded in BF16")
    engine = SparseQwenEngine(model, tokenizer, page_size=64, sink_pages=1, local_window=512)
    tiny = str(args.model_path) == "tiny"
    if not tiny and (engine.heads != 12 or len(model.model.layers) != 28):
        raise ValueError("the locked reader has 28 layers and 12 query heads")
    revision = getattr(model.config, "_commit_hash", None)
    if not revision:
        artifacts = [f for f in args.model_path.glob("*")
                     if f.suffix in {".safetensors", ".bin", ".json"}]
        revision = "tiny-seed1" if tiny else _sha_files(artifacts)
    meta = dict(mode=args.mode, lane=args.lane, commit_sha=commit,
                source_sha256=_sha_files(Path(__file__).parent.glob("*.py")),
                model_revision=revision, model_path=str(args.model_path), device_id=device_id,
                device_name=device_name, host=socket.gethostname(), device=str(device),
                torch_version=str(torch.__version__), transformers_version=transformers.__version__,
                amp=args.amp, dtype=str(model.dtype), page_size=64, local_window=512, sink_pages=1,
                canary=tiny or args.max_items is not None, load_sec=_clock(device) - start)
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        if args.mode == "matrix":
            _matrix(args, engine, meta)
        else:
            _r6(args, engine, meta, start)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("matrix", "r6_parity", "r6_state_control"), required=True)
    parser.add_argument("--lane", type=int)
    parser.add_argument("--matrix", type=Path, default=_MATRIX)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, help="data root, KU JSON file or NoLiMa directory")
    parser.add_argument("--runs-dir", "--output-dir", type=Path, required=True)
    parser.add_argument("--ckpts-dir", type=Path, default=_CKPTS)
    parser.add_argument("--seq-len", "--length", type=int, help="matrix only, default both lengths")
    parser.add_argument("--arms", nargs="+", help="comma or space separated, default all lane arms")
    parser.add_argument("--max-items", type=int, help="canary limit per shard or R6 pair cohort")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", choices=("bf16", "none"), default="bf16")
    args = parser.parse_args(argv)
    if args.max_items is not None and args.max_items < 1:
        parser.error("--max-items must be positive")
    if str(args.model_path) != "tiny" and args.amp != "bf16":
        parser.error("the frozen reader requires --amp bf16")
    if args.mode == "matrix":
        if args.lane not in range(8) or not args.data_path:
            parser.error("matrix requires --lane 0..7 and --data-path")
        if args.arms:
            args.arms = [arm.strip() for group in args.arms for arm in group.split(",")]
    else:
        lane = 8 if args.mode == "r6_parity" else 9
        if args.lane not in (None, lane) or args.arms or args.seq_len is not None:
            parser.error(f"{args.mode} uses lane {lane} and fixed arms and lengths")
        args.lane = lane
    _run(args)


if __name__ == "__main__":
    main()
