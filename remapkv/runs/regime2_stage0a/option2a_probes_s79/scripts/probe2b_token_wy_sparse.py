"""Option 2a Litmus Probe 2b (Wall #2 Confirmation — RMSNorm + Sparse Token-Level Chunkwise WY on Full 4K Evicted Prefix).

Probe 2a (t242916) already broke through the 0.1733 state-blind floor on the full 4K evicted prefix:
  - tokenWY_remapkv_hybrid_b18: loss 0.1741 -> 0.1124 at step 150, paired_exact = 75% (3/4), zero=0%, swap=0%, rebind=25%, dM=1.446!
  - However unnormalized hidden states pushed alpha_post_filler up to 0.735 and training stopped at step 150 while still plunging.
This probe adds RMSNorm before features + mild L1 write-gate sparsity (lambda_sparse=0.02 * alpha.mean())
and runs 250 steps on the EXACT SAME 4 seen evicted 4K pairs (dev, seed 79, indices 0..3).
"""
import argparse, json, time
from pathlib import Path
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from remapkv import core
from remapkv.regime2 import stage0a_benchmark as bench
from remapkv.regime2 import stage0a_runner as runner
from remapkv.regime2.rope_adapter import RopeAdapter, State, WIDTH

MODEL = "/home/erzhu419/models/Qwen2.5-1.5B-Instruct"


class SparseTokenWYWriter(nn.Module):
    """Exact token-level chunkwise WY writer with input RMSNorm + controllable gate sparsity."""

    def __init__(self, hidden: int, bottleneck: int = 18, chunk_size: int = 64, init_bias: float = -4.5):
        super().__init__()
        self.chunk_size = chunk_size
        self.features = nn.Linear(hidden, bottleneck, bias=False)
        self.project = nn.Linear(bottleneck, 2 * WIDTH + 1, bias=False)
        self.gate_bias = nn.Parameter(torch.tensor(float(init_bias)))

    def _run_chunks(self, keys, values, alphas):
        B, T, D = keys.shape
        M = keys.new_zeros((B, D, D))
        G = keys.new_zeros((B, D, D))
        C = self.chunk_size
        for s in range(0, T, C):
            e = min(s + C, T)
            M, G = core.mode_w_chunk_wy(
                M, G,
                keys[:, s:e].transpose(-1, -2),
                values[:, s:e].transpose(-1, -2),
                alphas[:, s:e],
                max_frob_norm=16.0,
            )
        return M, G

    def forward(self, hidden: torch.Tensor, return_alpha: bool = False):
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            h = hidden.float()
            h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + 1e-6)
            proj = self.project(self.features(h))
            k_raw, v_raw, logit = proj.split((WIDTH, WIDTH, 1), dim=-1)
            keys, valid_k = core.signed_norm(k_raw)
            values, valid_v = core.signed_norm(v_raw)
            valid = valid_k & valid_v
            alphas = (logit.squeeze(-1) + self.gate_bias).sigmoid().masked_fill(~valid, 0.0)
            if self.training and hidden.size(1) > self.chunk_size:
                B, T, D = keys.shape
                M = keys.new_zeros((B, D, D))
                G = keys.new_zeros((B, D, D))
                step_tok = self.chunk_size * 8
                for s in range(0, T, step_tok):
                    e = min(s + step_tok, T)
                    ks, vs, als = keys[:, s:e], values[:, s:e], alphas[:, s:e]
                    def _seg(m_in, g_in, k_s, v_s, a_s):
                        m, g = m_in, g_in
                        for cs in range(0, k_s.size(1), self.chunk_size):
                            ce = min(cs + self.chunk_size, k_s.size(1))
                            m, g = core.mode_w_chunk_wy(
                                m, g,
                                k_s[:, cs:ce].transpose(-1, -2),
                                v_s[:, cs:ce].transpose(-1, -2),
                                a_s[:, cs:ce],
                                max_frob_norm=16.0,
                            )
                        return m, g
                    M, G = checkpoint(_seg, M, G, ks, vs, als, use_reentrant=False)
            else:
                M, G = self._run_chunks(keys, values, alphas)
            st = State(M, G)
            return (st, alphas) if return_alpha else st


def run_arm(model, tok, opts, arm, seq_len, steps=250, n_pairs=4, lr=1e-3, bottleneck=18,
            init_bias=-4.5, lambda_sparse=0.02):
    device = model.device
    torch.manual_seed(79)
    reader = RopeAdapter(model, arm, **opts, gradient_checkpointing=True, writer_gate="smooth")
    writer = SparseTokenWYWriter(model.config.hidden_size, bottleneck=bottleneck,
                                 chunk_size=64, init_bias=init_bias).to(device=device, dtype=torch.float32)
    reader.adapters.writer = writer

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
                st, al = writer(h.writer_hidden, return_alpha=True)
                excl = (w.directive_page,)
                remote = max(0, len(w.prefix_ids) - reader.local_window)
                n_remote = (remote + reader.page_size - 1) // reader.page_size
                elig = [pg for pg in range(1, n_remote) if pg != w.directive_page]
                prompt = runner._ids(w.question_ids + w.answer_ids[:-1], device)
                gold = torch.tensor([w.gold_page], device=device)
                out = reader(h, prompt, state=st, logits_to_keep=len(w.answer_ids), excluded_pages=excl)
                task_loss = runner.training_loss(
                    out, runner._ids(w.answer_ids, device), gold,
                    lambda_kl=0.0, lambda_route=0.5, route_margin=0.25,
                    eligible_remote_pages=elig, top_k=reader.top_k,
                )
                loss = task_loss + lambda_sparse * al.mean()
                (loss / (2 * n_pairs)).backward()
                step_loss += task_loss.item() / (2 * n_pairs)
        torch.nn.utils.clip_grad_norm_(reader.adapters.parameters(), 1.0)
        opt.step()
        if step in (0, 24, 49, 99, 149, 199, steps - 1):
            losses.append((step + 1, round(step_loss, 4)))

    reader.eval()
    with torch.no_grad():
        paired_hits, ctrl_hits, rev_hits, zero_hits, swap_hits, rebind_hits, dM_vals = ([] for _ in range(7))
        a_conf, a_rej, a_dir, a_fill = [], [], [], []
        for i, (p, hosts) in enumerate(cached):
            worlds = runner._worlds(p)
            states = []
            for w, h in zip(worlds, hosts):
                st, al = writer(h.writer_hidden, return_alpha=True)
                states.append(st)
                al = al[0]
                cs, ce = w.confirmed_span
                rs, re = w.rejected_span
                a_conf.append(al[cs:ce].mean().item())
                a_rej.append(al[rs:re].mean().item())
                a_dir.append(al[w.directive_start:w.directive_end].mean().item())
                a_fill.append(al[w.directive_end:].mean().item())
            dM_vals.append((states[0].M - states[1].M).norm().item())
            hits, zh, sh = [], [], []
            for side, (w, h, st) in enumerate(zip(worlds, hosts, states)):
                excl = (w.directive_page,)
                hits.append(runner._greedy(reader, h, w, st, excluded_pages=excl) == w.answer_ids)
                zh.append(runner._greedy(reader, h, w, st, override="zero", excluded_pages=excl) == w.answer_ids)
                sh.append(runner._greedy(reader, h, w, st, override=states[1 - side], excluded_pages=excl) == w.answer_ids)
            ctrl_hits.append(hits[0]); rev_hits.append(hits[1]); paired_hits.append(all(hits))
            zero_hits.append(all(zh)); swap_hits.append(all(sh))
            fresh = bench.rebind_archive_payloads(p, tok, rng_seed=9200 + i)
            f_hosts = runner._hosts(reader, fresh, tok, evicted=True, fixed_state=True)
            fh = [runner._greedy(reader, fh_i, w, st, excluded_pages=(w.directive_page,)) == w.answer_ids
                  for fh_i, w, st in zip(f_hosts, runner._worlds(fresh), states)]
            rebind_hits.append(all(fh))
            del f_hosts

    return dict(
        arm=arm, bottleneck=bottleneck, init_bias=init_bias, lambda_sparse=lambda_sparse,
        steps=steps, n_pairs=n_pairs, losses=losses,
        paired_exact=sum(paired_hits) / n_pairs,
        control_exact=sum(ctrl_hits) / n_pairs,
        revision_exact=sum(rev_hits) / n_pairs,
        zero_paired_exact=sum(zero_hits) / n_pairs,
        swapped_paired_exact=sum(swap_hits) / n_pairs,
        fresh_rebind_exact=sum(rebind_hits) / n_pairs,
        mean_within_pair_dM=sum(dM_vals) / n_pairs,
        alpha_confirmed=sum(a_conf) / len(a_conf),
        alpha_rejected=sum(a_rej) / len(a_rej),
        alpha_directive=sum(a_dir) / len(a_dir),
        alpha_post_filler=sum(a_fill) / len(a_fill),
        final_gate_bias=writer.gate_bias.item(),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=MODEL)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.time()
    dtype = torch.float32 if args.model_path == "tiny" else torch.bfloat16
    dev = "cpu" if args.model_path == "tiny" else "cuda"
    model, tok, opts = runner._load(args.model_path, dev, dtype)
    if args.model_path != "tiny":
        opts = dict(opts, local_window=512)
    n_p = 2 if args.model_path == "tiny" else 4
    res = {}
    for arm in ("remapkv_hybrid", "remapkv"):
        res[f"sparseTokenWY_{arm}_b18"] = run_arm(
            model, tok, opts, arm, args.seq_len, steps=args.steps, n_pairs=n_p,
            bottleneck=18, init_bias=-4.5, lambda_sparse=0.02,
        )
        if dev == "cuda":
            torch.cuda.empty_cache()
    res["wall_sec"] = round(time.time() - t0, 1)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
