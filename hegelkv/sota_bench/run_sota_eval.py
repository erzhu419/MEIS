"""Evaluate one frozen Qwen2 attention method on R6, LongMemEval-KU or NoLiMa.

Run with python -m hegelkv.sota_bench.run_sota_eval. The tiny model uses random
weights and a reversible smoke-test vocabulary. Its scores have no task meaning.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import re

import torch

from ..interface import Kind
from ..r6_qwen_adapter import _CONTROL, _LIVE, build_r6_public_batch, load_r6_checkpoint
from ..train_eval import _atomic_output, _autocast, _clock, _commit_sha, _resolve_amp, _write_json
from .datasets import load_longmemeval_ku_items, load_nolima_items, load_r6_items
from .metrics import (
    aggregate_r6, aggregate_records, score_longmemeval_item, score_nolima_item, score_r6_item,
)
from .sparse_qwen import METHOD_NAMES, SparseQwenEngine, _routing_settings


_R6 = ("r6_evicted", "r6_retained")
_METHODS = tuple(m for m in METHOD_NAMES if m != "forced_pages") + ("oracle_page", "meis")


class _TinyTokenizer:
    """Keep R6 words atomic and numbers digitwise without downloading a tokenizer."""

    vocab_size = 4096
    eos_token_id = 0

    def __init__(self):
        self._pieces = [bytes([i]) for i in range(256)]
        self._words = {}

    def encode(self, text, add_special_tokens=False):
        ids = []
        for word in re.findall(r" ->| ?[A-Za-z]+|.", text, re.DOTALL):
            raw = word.encode()
            if len(raw) == 1:
                ids.extend(raw)
            elif word in self._words:
                ids.append(self._words[word])
            elif len(self._pieces) < self.vocab_size:
                self._words[word] = len(self._pieces)
                ids.append(len(self._pieces))
                self._pieces.append(raw)
            else:
                ids.extend(raw)
        return ids

    def decode(self, ids, skip_special_tokens=False, **kwargs):
        pieces = (self._pieces[i] if i < len(self._pieces) else b"?"
                  for i in ids if not skip_special_tokens or i != self.eos_token_id)
        return b"".join(pieces).decode(errors="replace")

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, **kwargs):
        prompt = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        if add_generation_prompt:
            prompt += "<|im_start|>assistant\n"
        return self.encode(prompt) if tokenize else prompt


def _load_model(path, device, amp):
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

    dtype = {"none": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[amp]
    if str(path) == "tiny":
        tokenizer = _TinyTokenizer()
        # Keep block 12 for the R6 writer and blocks 20..27 for routing metrics.
        cfg = Qwen2Config(
            vocab_size=tokenizer.vocab_size, hidden_size=16, intermediate_size=32,
            num_attention_heads=2, num_key_value_heads=1, num_hidden_layers=28,
            max_position_embeddings=32768, eos_token_id=tokenizer.eos_token_id,
            bos_token_id=1, use_cache=False, attn_implementation="sdpa",
        )
        model = Qwen2ForCausalLM(cfg).to(dtype=dtype)
    else:
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = Qwen2ForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=dtype, attn_implementation="sdpa",
        )
    return tokenizer, model.to(device).requires_grad_(False).eval()


def _items(args, tokenizer, skipped):
    if args.benchmark in _R6:
        return load_r6_items(
            tokenizer, args.seq_len, split=args.split, n_pairs=args.n_items, seed=args.seed,
            evicted=args.benchmark == "r6_evicted", page_size=args.page_size,
            local_window=args.local_window, prompt_mode=args.r6_prompt_mode,
        )
    if args.benchmark == "longmemeval_ku":
        return load_longmemeval_ku_items(
            args.data_path, tokenizer, args.seq_len, max_items=args.n_items or None,
            page_size=args.page_size, local_window=args.local_window, skipped=skipped,
            prompt_mode=args.external_prompt_mode,
        )
    return load_nolima_items(args.data_path, tokenizer, args.seq_len, n_items=args.n_items,
                             seed=args.seed, page_size=args.page_size,
                             prompt_mode=args.external_prompt_mode)


def _meis_routes(checkpoint, pair, backbone, device, amp):
    """Route both worlds and both questions in a single redacted public batch."""
    executor, frontend, cfg, meta = checkpoint
    public, _ = build_r6_public_batch([pair], cfg, device=device, backbone=backbone)
    with _autocast(device, amp):
        if meta["frozen_frontend"] == "kvbind_hier":
            query, pages, _ = frontend(public)
            result = executor.forward_preencoded(public, query, pages, return_trace=True)
        else:
            # Legacy and kvbind16 checkpoints have a different input interface.
            if frontend is not None:
                public = replace(public, frozen=frontend(public.frozen))
            result = executor(public, return_trace=True)
    trace = result.route
    chosen = trace.valid & trace.chosen & (trace.kind == Kind.LEAF)
    # top_pages=1. A stop or fallback remains -1 and purchases no page.
    ids = trace.ids.masked_fill(~chosen, -1).amax((-1, -2))
    return ids[:, [_LIVE, _CONTROL]].tolist(), float(result.telemetry.peaks["joint_route"])


def _generate(engine, state, question, args, forced=None):
    return engine.generate(
        state, question, method="forced_pages" if forced is not None else args.method,
        forced_pages=forced, top_k=args.top_k, max_new_tokens=args.max_new_tokens,
        beam_width=args.beam_width, obs_window=args.obs_window,
        dense_early_layers=0 if forced is not None else args.dense_early_layers,
    )


def _forced_page(state, page):
    # The R6 writer rounds a partial archive page up. The frozen reader already
    # sees this page in its tail, so it cannot count as a remote purchase.
    return [page] if 0 < page < state.n_remote and page not in state.excluded_pages else []


def _prediction(result, j_rt=None):
    late = {p for i, pages in result.selected_pages_union.items() if 20 <= i <= 27 for p in pages}
    return dict(
        text=result.text, token_ids=result.token_ids, n_eligible_remote=result.n_eligible_remote,
        late_layer_union_pages=sorted(late),
        j_rt=result.j_rt if j_rt is None else j_rt, prefill_ms=result.prefill_ms,
        decode_ms_per_tok=result.decode_ms_per_tok, peak_vram_mb=result.peak_vram_mb,
    )


def _r6_records(items, engine, args, checkpoint, backbone, device, amp, timing):
    for index in range(0, len(items), 2):
        first, second = items[index:index + 2]
        routes = j_rt = None
        if checkpoint is not None:
            start = _clock(device)
            routes, j_rt = _meis_routes(checkpoint, first.raw_r6_pair, backbone, device, amp)
            timing["meis_route_ms"] += 1000 * (_clock(device) - start)
        for item in (first, second):
            # Evicted worlds have a common, directive-free prefix. Never carry
            # question KV from a previous call into another world or control.
            if item.world == 0 or args.benchmark == "r6_retained":
                state = engine.prefill_prefix(item.prefix_ids, item.excluded_pages)
                timing["prefix_prefill_ms"] += state.prefill_ms
                timing["prefix_count"] += 1
            live_pages = control_pages = None
            if routes is not None:
                live, control = routes[item.world]
                live_pages = _forced_page(state, live)
                control_pages = _forced_page(state, control)
            elif args.method == "oracle_page":
                live_pages, control_pages = [item.gold_page], [item.unrelated_page]
            result = _generate(engine, state, item.question_ids, args, live_pages)
            unrelated = _generate(engine, state, item.unrelated_question_ids, args, control_pages)
            scores = score_r6_item(result.text, result.token_ids, item.gold_answer, item.stale_answer,
                                   result.late_layer_query_pages, item.gold_page, item.stale_page)
            control_hit = score_r6_item(unrelated.text, unrelated.token_ids, item.unrelated_answer,
                                        None, {}, item.unrelated_page, None)["exact_4digit"]
            row = dict(
                pair_id=item.pair_id, world=item.world, gold_answer=item.gold_answer,
                stale_answer=item.stale_answer, gold_page=item.gold_page, stale_page=item.stale_page,
                excluded_pages=sorted(item.excluded_pages), forced_pages=live_pages,
                **_prediction(result, j_rt), **scores, unrelated_exact=control_hit,
                unrelated=dict(gold_answer=item.unrelated_answer, gold_page=item.unrelated_page,
                               forced_pages=control_pages, **_prediction(unrelated, j_rt)),
            )
            if routes is not None:
                row.update(meis_routed_page=live, meis_route_correct=live == item.gold_page)
                row["unrelated"].update(meis_routed_page=control,
                                        meis_route_correct=control == item.unrelated_page)
            yield row
            if item.world == 1 or args.benchmark == "r6_retained":
                del state


def _external_records(items, engine, args, timing):
    ku = args.benchmark == "longmemeval_ku"
    for item in items:
        state = engine.prefill_prefix(item.prefix_ids)
        timing["prefix_prefill_ms"] += state.prefill_ms
        timing["prefix_count"] += 1
        forced = None
        if args.method == "oracle_page":
            # A one-page oracle even for multi-page evidence. Prefer the last
            # update page for KU and the first needle page for NoLiMa.
            pages = item.latest_evidence_pages if ku else item.gold_needle_pages
            forced = sorted((p for p in pages if 0 < p < state.n_remote), reverse=ku)[:1]
        result = _generate(engine, state, item.question_ids, args, forced)
        del state
        union = result.selected_pages_union
        if ku:
            scores = score_longmemeval_item(result.text, item.gold_answer, union,
                                             item.latest_evidence_pages, item.earlier_evidence_pages)
            labels = dict(question_id=item.question_id, gold_answer=item.gold_answer,
                          evidence_in_local_window=item.evidence_in_local_window,
                          latest_evidence_pages=sorted(item.latest_evidence_pages),
                          earlier_evidence_pages=sorted(item.earlier_evidence_pages))
        else:
            scores = score_nolima_item(result.text, item.gold_answers, union, item.gold_needle_pages)
            labels = dict(exp_id=item.exp_id, test_id=item.test_id, question_type=item.question_type,
                          book_idx=item.book_idx, depth=item.depth, gold_answers=item.gold_answers,
                          gold_needle_pages=sorted(item.gold_needle_pages))
        yield dict(**_prediction(result), **labels, **scores, prefix_len=len(item.prefix_ids),
                   forced_pages=forced)


def _summary(benchmark, rows):
    if benchmark in _R6:
        return aggregate_r6(rows)
    if benchmark == "longmemeval_ku":
        keys = ("ans_substr", "ans_substr_num", "token_f1", "token_recall", "latest_evidence_recall",
                "all_evidence_recall", "stale_only_hit", "evidence_in_local_window")
    else:
        keys = ("contains_ci", "contains_cs", "em_ci", "gold_needle_page_recall")
    summary = aggregate_records(rows, (*keys, "j_rt", "decode_ms_per_tok", "prefill_ms"))
    for key in ("j_rt", "decode_ms_per_tok", "prefill_ms"):
        summary["mean_" + key] = summary.pop(key)
    summary["max_peak_vram_mb"] = max(row["peak_vram_mb"] for row in rows)
    return summary


def _run(args):
    import transformers

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable")
        torch.cuda.reset_peak_memory_stats(device)
    elif str(args.model_path) == "tiny":
        torch.set_num_threads(1)
    amp = _resolve_amp(device, args.amp) if device.type == "cuda" else "none"
    torch.manual_seed(args.seed)
    start = _clock(device)
    tokenizer, model = _load_model(args.model_path, device, amp)
    engine = SparseQwenEngine(model, tokenizer, page_size=args.page_size, local_window=args.local_window)
    checkpoint = None
    if args.method == "meis":
        checkpoint = load_r6_checkpoint(args.meis_ckpt, device)
        _, frontend, cfg, meta = checkpoint
        if (cfg.page, cfg.local_window) != (args.page_size, args.local_window):
            raise ValueError("--page-size and --local-window must match the MEIS checkpoint")
        if frontend is not None and meta["input_dim"] != model.config.hidden_size:
            raise ValueError("MEIS checkpoint input_dim does not match the Qwen backbone")
        if len(model.model.layers) <= 12:
            raise ValueError("MEIS requires Qwen decoder layer 12")
    loaded = _clock(device)
    skipped = []
    items = _items(args, tokenizer, skipped)
    if not items:
        raise ValueError(f"no evaluable items for {args.benchmark} at length {args.seq_len}")
    ready = _clock(device)
    timing = dict(model_load_sec=loaded - start, dataset_sec=ready - loaded,
                  prefix_prefill_ms=0., prefix_count=0, meis_route_ms=0.,
                  decode_scope="online question and greedy decoding per emitted token")
    r6 = args.benchmark in _R6
    with torch.inference_mode():
        if r6:
            rows = list(_r6_records(items, engine, args, checkpoint, model.model, device, amp, timing))
        else:
            rows = list(_external_records(items, engine, args, timing))
    end = _clock(device)
    timing.update(eval_sec=end - ready, total_sec=end - start)
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    early, beam = _routing_settings(args.method, args.top_k, args.dense_early_layers, args.beam_width)
    forced = args.method in ("meis", "oracle_page")
    config.update(resolved_device=str(device), resolved_amp=amp, dtype=str(model.dtype),
                  resolved_dense_early_layers=0 if forced or args.method == "streaming_llm" else early,
                  resolved_beam_width=beam if args.method == "quest_hiertree" else None,
                  forced_page_budget=1 if forced else None,
                  torch_version=str(torch.__version__), transformers_version=transformers.__version__,
                  hidden_size=model.config.hidden_size, eos_token_id=model.generation_config.eos_token_id,
                  model_type=model.config.model_type, num_hidden_layers=model.config.num_hidden_layers,
                  num_attention_heads=model.config.num_attention_heads,
                  num_key_value_heads=model.config.num_key_value_heads, sink_pages=1)
    if checkpoint is not None:
        config["meis_checkpoint"] = checkpoint[3]
    commit = os.environ.get("HEGELKV_COMMIT_SHA") or _commit_sha()
    report = dict(
        benchmark=args.benchmark, method=args.method, config=config,
        git_head=commit, commit_sha=commit,
        n_items=len(rows) // 2 if r6 else len(rows), n_records=len(rows),
        skipped_question_ids=skipped, timing=timing, peak_vram_mb=peak,
        summary=_summary(args.benchmark, rows),
    )
    if args.preds_jsonl is not None:
        with _atomic_output(args.preds_jsonl) as tmp:
            with tmp.open("w", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=(*_R6, "longmemeval_ku", "nolima"), required=True)
    parser.add_argument("--method", choices=_METHODS, required=True)
    parser.add_argument("--model-path", type=Path, required=True, help="Local Qwen2 directory or tiny")
    parser.add_argument("--data-path", type=Path)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--page-size", type=int, default=64)
    parser.add_argument("--local-window", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--beam-width", type=int)
    parser.add_argument("--dense-early-layers", type=int)
    parser.add_argument("--obs-window", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--n-items", type=int, help="R6 pairs or external examples, 0 for all KU")
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--r6-prompt-mode", choices=("raw", "chat"), default="raw")
    parser.add_argument("--external-prompt-mode", choices=("raw", "chat"), default="chat")
    parser.add_argument("--meis-ckpt", type=Path)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--preds-jsonl", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", choices=("auto", "none", "bf16", "fp16"), default="bf16")
    args = parser.parse_args(argv)
    r6 = args.benchmark in _R6
    if args.method == "meis" and not r6:
        parser.error("--method meis is only valid for r6_evicted and r6_retained")
    if args.method == "meis" and args.meis_ckpt is None:
        parser.error("--method meis requires --meis-ckpt")
    if args.method != "meis" and args.meis_ckpt is not None:
        parser.error("--meis-ckpt requires --method meis")
    if not r6 and args.data_path is None:
        parser.error(f"--benchmark {args.benchmark} requires --data-path")
    if args.output_json and args.preds_jsonl and args.output_json.resolve() == args.preds_jsonl.resolve():
        parser.error("--output-json and --preds-jsonl must be different paths")
    if args.n_items is None:
        args.n_items = 64 if r6 else 100 if args.benchmark == "nolima" else 0
    if args.max_new_tokens is None:
        args.max_new_tokens = 12 if r6 else 32
    if args.n_items < 0 or (not args.n_items and args.benchmark != "longmemeval_ku"):
        parser.error("--n-items must be positive (0 is valid for all LongMemEval-KU items)")
    if min(args.seq_len, args.page_size, args.obs_window, args.max_new_tokens) < 1:
        parser.error("sequence, page, observation window and generation lengths must be positive")
    if min(args.local_window, args.top_k, args.dense_early_layers or 0) < 0:
        parser.error("local window, top-k and dense layer count must be nonnegative")
    if args.beam_width is not None and args.beam_width < 1:
        parser.error("--beam-width must be positive")
    try:
        report = _run(args)
        if args.output_json is None:
            print(json.dumps(report, allow_nan=False, indent=2))
        else:
            _write_json(args.output_json, report)
    except (ValueError, OSError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
