"""Turn-9 §7.2 Mandatory Diagnostic Controls on Frozen Qwen2.5-1.5B-Instruct (4K Evicted):
1. Control A1/A2: Small-panel evicted overfit (4 pairs, 150 steps, C2 remapkv_hybrid smooth, BLOCK=32 vs BLOCK=8)
2. Control B1 (directive_only): 1-block writer seeing ONLY the 13-token directive_span (zero archive/filler dilution)
3. Control B2 (explicit_binding): 1-block writer seeing ONLY confirmed_span (~3 tokens, exact approved vault only)
"""
import argparse, json, random, time
from pathlib import Path
import torch

from remapkv.regime2 import rope_adapter as ra
from remapkv.regime2 import stage0a_benchmark as bench
from remapkv.regime2 import stage0a_runner as runner
from remapkv.regime2.rope_adapter import RopeAdapter

MODEL = "/home/erzhu419/models/Qwen2.5-1.5B-Instruct"


def run_overfit(model, tok, opts, seq_len, block_size, steps=150, n_pairs=4, lr=1e-3):
    device = model.device
    torch.manual_seed(79)
    reader = RopeAdapter(model, "remapkv_hybrid", **opts, gradient_checkpointing=True,
                         writer_gate="smooth", block_size=block_size)
    pairs = [bench.make_pair(tok, seq_len, "dev", 79, page_size=opts["page_size"],
                             local_window=opts["local_window"], index=i) for i in range(n_pairs)]
    cached = [(p, runner._hosts(reader, p, tok, evicted=True)) for p in pairs]
    opt = torch.optim.AdamW(reader.adapters.parameters(), lr=lr)
    reader.train()
    losses = []
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for p, hosts in cached:
            for w, h in zip(runner._worlds(p), hosts):
                excl = (w.directive_page,)
                remote = max(0, len(w.prefix_ids) - reader.local_window)
                n_remote = (remote + reader.page_size - 1) // reader.page_size
                elig = [pg for pg in range(1, n_remote) if pg != w.directive_page]
                prompt = runner._ids(w.question_ids + w.answer_ids[:-1], device)
                gold = torch.tensor([w.gold_page], device=device)
                out = reader(h, prompt, logits_to_keep=len(w.answer_ids), excluded_pages=excl)
                loss = runner.training_loss(
                    out, runner._ids(w.answer_ids, device), gold,
                    lambda_kl=0.0, lambda_route=0.5, route_margin=0.25,
                    eligible_remote_pages=elig, top_k=reader.top_k,
                )
                (loss / (2 * n_pairs)).backward()
                step_loss += loss.item() / (2 * n_pairs)
        torch.nn.utils.clip_grad_norm_(reader.adapters.parameters(), 1.0)
        opt.step()
        if step in (0, 24, 49, 99, steps - 1):
            losses.append((step + 1, round(step_loss, 4)))
    reader.eval()
    with torch.no_grad():
        paired_hits, ctrl_hits, rev_hits, zero_hits, swap_hits, rebind_hits, dM_vals = ([] for _ in range(7))
        for i, (p, hosts) in enumerate(cached):
            states = [reader.build_state(h) for h in hosts]
            dM_vals.append((states[0].M - states[1].M).norm().item())
            worlds = runner._worlds(p)
            hits, zh, sh = [], [], []
            for side, (w, h, st) in enumerate(zip(worlds, hosts, states)):
                excl = (w.directive_page,)
                hits.append(runner._greedy(reader, h, w, st, excluded_pages=excl) == w.answer_ids)
                zh.append(runner._greedy(reader, h, w, st, override="zero", excluded_pages=excl) == w.answer_ids)
                sh.append(runner._greedy(reader, h, w, st, override=states[1 - side], excluded_pages=excl) == w.answer_ids)
            ctrl_hits.append(hits[0]); rev_hits.append(hits[1]); paired_hits.append(all(hits))
            zero_hits.append(all(zh)); swap_hits.append(all(sh))
            fresh = bench.rebind_archive_payloads(p, tok, rng_seed=9000 + i)
            f_hosts = runner._hosts(reader, fresh, tok, evicted=True, fixed_state=True)
            fh = [runner._greedy(reader, fh_i, w, st, excluded_pages=(w.directive_page,)) == w.answer_ids
                  for fh_i, w, st in zip(f_hosts, runner._worlds(fresh), states)]
            rebind_hits.append(all(fh))
            del f_hosts
    return dict(
        control=f"overfit_{n_pairs}p_BLOCK{block_size}",
        block_size=block_size, steps=steps, n_pairs=n_pairs, losses=losses,
        paired_exact=sum(paired_hits) / n_pairs,
        control_exact=sum(ctrl_hits) / n_pairs,
        revision_exact=sum(rev_hits) / n_pairs,
        zero_paired_exact=sum(zero_hits) / n_pairs,
        swapped_paired_exact=sum(swap_hits) / n_pairs,
        fresh_rebind_exact=sum(rebind_hits) / n_pairs,
        mean_within_pair_dM=sum(dM_vals) / n_pairs,
    )


def run_steering_control(model, tok, opts, seq_len, mode, steps=200, eval_pairs=32, lr=1e-3):
    device = model.device
    torch.manual_seed(79)
    reader = RopeAdapter(model, "remapkv_hybrid", **opts, gradient_checkpointing=True, writer_gate="smooth")

    def make_state(world, host):
        if mode == "explicit_binding":
            s, e = world.confirmed_span
        else:
            s, e = world.directive_start, world.directive_end
        return reader.adapters.writer(host.writer_hidden[:, s:e])

    opt = torch.optim.AdamW(reader.adapters.parameters(), lr=lr)
    train_panel = runner.Panel(tok, seq_len, "train", 79, opts["page_size"], steps * 2, opts["local_window"])
    dev_panel = runner.Panel(tok, seq_len, "dev", 79, opts["page_size"], eval_pairs, opts["local_window"])
    order = list(range(steps * 2))
    random.Random(79).shuffle(order)

    reader.train()
    losses = []
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for p_idx in range(2):
            pair = train_panel(order[step * 2 + p_idx])
            hosts = runner._hosts(reader, pair, tok, evicted=True)
            for w, h in zip(runner._worlds(pair), hosts):
                excl = (w.directive_page,)
                remote = max(0, len(w.prefix_ids) - reader.local_window)
                n_remote = (remote + reader.page_size - 1) // reader.page_size
                elig = [pg for pg in range(1, n_remote) if pg != w.directive_page]
                for q_ids, a_ids, gp, wt in (
                    (w.question_ids, w.answer_ids, w.gold_page, 0.75),
                    (w.unrelated_question_ids, w.unrelated_answer_ids, w.unrelated_gold_page, 0.25),
                ):
                    st = make_state(w, h)
                    prompt = runner._ids(q_ids + a_ids[:-1], device)
                    gold = torch.tensor([gp], device=device)
                    out = reader(h, prompt, state=st, logits_to_keep=len(a_ids), excluded_pages=excl)
                    loss = wt * runner.training_loss(
                        out, runner._ids(a_ids, device), gold,
                        lambda_kl=0.0, lambda_route=0.5, route_margin=0.25,
                        eligible_remote_pages=elig, top_k=reader.top_k,
                    )
                    (loss / 4.0).backward()
                    step_loss += loss.item() / 4.0
            del hosts
        torch.nn.utils.clip_grad_norm_(reader.adapters.parameters(), 1.0)
        opt.step()
        if step in (0, 49, 99, steps - 1):
            losses.append((step + 1, round(step_loss, 4)))

    reader.eval()
    with torch.no_grad():
        paired_hits, ctrl_hits, rev_hits, zero_hits, swap_hits, unrel_hits, rebind_hits, dM_vals = ([] for _ in range(8))
        for i in range(eval_pairs):
            pair = dev_panel(i)
            hosts = runner._hosts(reader, pair, tok, evicted=True)
            worlds = runner._worlds(pair)
            states = [make_state(w, h) for w, h in zip(worlds, hosts)]
            dM_vals.append((states[0].M - states[1].M).norm().item())
            hits, zh, sh, uh = [], [], [], []
            for side, (w, h, st) in enumerate(zip(worlds, hosts, states)):
                excl = (w.directive_page,)
                hits.append(runner._greedy(reader, h, w, st, excluded_pages=excl, exact_only=True) == w.answer_ids)
                zh.append(runner._greedy(reader, h, w, st, override="zero", excluded_pages=excl, exact_only=True) == w.answer_ids)
                sh.append(runner._greedy(reader, h, w, st, override=states[1 - side], excluded_pages=excl, exact_only=True) == w.answer_ids)
                uh.append(runner._greedy(reader, h, w, st, unrelated=True, excluded_pages=excl, exact_only=True) == w.unrelated_answer_ids)
            ctrl_hits.append(hits[0]); rev_hits.append(hits[1]); paired_hits.append(all(hits))
            zero_hits.append(all(zh)); swap_hits.append(all(sh)); unrel_hits.extend(uh)
            fresh = bench.rebind_archive_payloads(pair, tok, rng_seed=5000 + i)
            f_hosts = runner._hosts(reader, fresh, tok, evicted=True, fixed_state=True)
            fh = [runner._greedy(reader, fh_i, w, st, excluded_pages=(w.directive_page,), exact_only=True) == w.answer_ids
                  for fh_i, w, st in zip(f_hosts, runner._worlds(fresh), states)]
            rebind_hits.append(all(fh))
            del hosts, f_hosts
    return dict(
        control=f"steering_{mode}",
        steps=steps, eval_pairs=eval_pairs, losses=losses,
        paired_exact=sum(paired_hits) / eval_pairs,
        control_exact=sum(ctrl_hits) / eval_pairs,
        revision_exact=sum(rev_hits) / eval_pairs,
        zero_paired_exact=sum(zero_hits) / eval_pairs,
        swapped_paired_exact=sum(swap_hits) / eval_pairs,
        unrelated_exact=sum(unrel_hits) / (2 * eval_pairs),
        fresh_rebind_exact=sum(rebind_hits) / eval_pairs,
        mean_within_pair_dM=sum(dM_vals) / eval_pairs,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=("overfit", "directive_only", "explicit_binding"), required=True)
    ap.add_argument("--model-path", default=MODEL)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--eval-pairs", type=int, default=32)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.time()
    dtype = torch.float32 if args.model_path == "tiny" else torch.bfloat16
    dev = "cpu" if args.model_path == "tiny" else "cuda"
    model, tok, opts = runner._load(args.model_path, dev, dtype)
    if args.model_path != "tiny":
        opts = dict(opts, local_window=512)
    if args.which == "overfit":
        st = args.steps or 150
        n_p = 2 if args.model_path == "tiny" else 4
        res = {
            "A1_overfit_B32": run_overfit(model, tok, opts, args.seq_len, block_size=32, steps=st, n_pairs=n_p),
            "A2_overfit_B8": run_overfit(model, tok, opts, args.seq_len, block_size=8, steps=st, n_pairs=n_p),
        }
    else:
        st = args.steps or 200
        res = {args.which: run_steering_control(model, tok, opts, args.seq_len, mode=args.which, steps=st, eval_pairs=args.eval_pairs)}
    res["wall_sec"] = round(time.time() - t0, 1)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
