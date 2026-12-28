"""2-minute definitive sanity check: Can C2 (hybrid) or C1 (pure-state) overfit 4 evicted pairs
on live BF16 Qwen2.5-1.5B-Instruct when PrefixWriter sees ONLY confirmed_span (~3 tokens, zero filler)?"""
import json, time
from pathlib import Path
import torch
from remapkv.regime2 import stage0a_benchmark as bench
from remapkv.regime2 import stage0a_runner as runner
from remapkv.regime2.rope_adapter import RopeAdapter

MODEL = "/home/erzhu419/models/Qwen2.5-1.5B-Instruct"
OUT = Path("/home/erzhu419/mine_code/MEIS/remapkv/runs/regime2_stage0a/turn9_rescue_v5_2_2_4k_s79/ctrl_b2_overfit4p/control_b2_overfit4p.json")

t0 = time.time()
model, tok, opts = runner._load(MODEL, "cuda", torch.bfloat16)
opts = dict(opts, local_window=512)
device = model.device
pairs = [bench.make_pair(tok, 4096, "dev", 79, page_size=64, local_window=512, index=i) for i in range(4)]

results = {}
for arm in ("remapkv_hybrid", "remapkv"):
    torch.manual_seed(79)
    reader = RopeAdapter(model, arm, **opts, gradient_checkpointing=True, writer_gate="smooth")
    cached = [(p, runner._hosts(reader, p, tok, evicted=True)) for p in pairs]
    opt = torch.optim.AdamW(reader.adapters.parameters(), lr=1e-3)
    reader.train()
    losses = []
    for step in range(150):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for p, hosts in cached:
            for w, h in zip(runner._worlds(p), hosts):
                s, e = w.confirmed_span
                st = reader.adapters.writer(h.writer_hidden[:, s:e])
                excl = (w.directive_page,)
                remote = max(0, len(w.prefix_ids) - reader.local_window)
                n_remote = (remote + reader.page_size - 1) // reader.page_size
                elig = [pg for pg in range(1, n_remote) if pg != w.directive_page]
                prompt = runner._ids(w.question_ids + w.answer_ids[:-1], device)
                gold = torch.tensor([w.gold_page], device=device)
                out = reader(h, prompt, state=st, logits_to_keep=len(w.answer_ids), excluded_pages=excl)
                loss = runner.training_loss(
                    out, runner._ids(w.answer_ids, device), gold,
                    lambda_kl=0.0, lambda_route=0.5, route_margin=0.25,
                    eligible_remote_pages=elig, top_k=reader.top_k,
                )
                (loss / 8.0).backward()
                step_loss += loss.item() / 8.0
        torch.nn.utils.clip_grad_norm_(reader.adapters.parameters(), 1.0)
        opt.step()
        if step in (0, 24, 49, 99, 149):
            losses.append((step + 1, round(step_loss, 4)))
    reader.eval()
    with torch.no_grad():
        paired, ctrl, rev, zero_h, swap_h, rebind, dMs = ([] for _ in range(7))
        for i, (p, hosts) in enumerate(cached):
            worlds = runner._worlds(p)
            states = [reader.adapters.writer(h.writer_hidden[:, w.confirmed_span[0]:w.confirmed_span[1]])
                      for w, h in zip(worlds, hosts)]
            dMs.append((states[0].M - states[1].M).norm().item())
            hits, zh, sh = [], [], []
            for side, (w, h, st) in enumerate(zip(worlds, hosts, states)):
                excl = (w.directive_page,)
                hits.append(runner._greedy(reader, h, w, st, excluded_pages=excl) == w.answer_ids)
                zh.append(runner._greedy(reader, h, w, st, override="zero", excluded_pages=excl) == w.answer_ids)
                sh.append(runner._greedy(reader, h, w, st, override=states[1 - side], excluded_pages=excl) == w.answer_ids)
            ctrl.append(hits[0]); rev.append(hits[1]); paired.append(all(hits))
            zero_h.append(all(zh)); swap_h.append(all(sh))
            fresh = bench.rebind_archive_payloads(p, tok, rng_seed=9100 + i)
            f_hosts = runner._hosts(reader, fresh, tok, evicted=True, fixed_state=True)
            fh = [runner._greedy(reader, fh_i, w, st, excluded_pages=(w.directive_page,)) == w.answer_ids
                  for fh_i, w, st in zip(f_hosts, runner._worlds(fresh), states)]
            rebind.append(all(fh))
            del f_hosts
    results[arm] = dict(
        losses=losses,
        paired_exact=sum(paired) / 4,
        control_exact=sum(ctrl) / 4,
        revision_exact=sum(rev) / 4,
        zero_paired_exact=sum(zero_h) / 4,
        swapped_paired_exact=sum(swap_h) / 4,
        fresh_rebind_exact=sum(rebind) / 4,
        mean_within_pair_dM=sum(dMs) / 4,
    )
    del reader, cached
    torch.cuda.empty_cache()

results["wall_sec"] = round(time.time() - t0, 1)
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
print(json.dumps(results, indent=2), flush=True)
