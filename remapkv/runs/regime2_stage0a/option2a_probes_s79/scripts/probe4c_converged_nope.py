"""Option 2a Probe 4c — RAM-Cached 2,000-Step Full Convergence Test on Frozen Qwen2.5-1.5B-Instruct.

Pre-extracts N=800 diverse broad-vocab 4K evicted pairs ONCE into host RAM (~18 GB out of 490 GB free on jtl110gpu,
taking ~3 min; zero disk bloat), then trains 4 matched NoPEPageRouter arms for 2,000 full steps (cosine LR 2e-3->2e-4)
on the EXACT SAME training stream and evaluates end-to-end on 64 UNSEEN dev pairs @ 4K + 32 UNSEEN dev pairs @ 16K ZS:
  1. A4_remapkv_wy:         Token-level Chunkwise WY (zero decay, smooth selective gate)
  2. A4_remapkv_innov:      Token-level Chunkwise WY + ReMapKV chunk-level response & directional-innovation signals
                            (s_resp = ||M k||, delta = guarded_directional_innovation(M k, v) feeding the write gate!)
  3. A2_gdn_fair:           Matched Slow-Decay GDN (decay_bias=7.5, identical budget & training stream)
  4. C0_static:             Static router (M=0; proves 0% evicted barrier)
"""
import argparse, json, math, random, sys, time
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from remapkv import core
from remapkv.regime2 import stage0a_benchmark as bench
from remapkv.regime2 import stage0a_runner as runner
from remapkv.regime2.rope_adapter import RopeAdapter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe2a_wall1_wk_ood as p1
import probe4_nope_router_qwen as p4
import probe4b_nope_router_fair as p4b

MODEL = "/home/erzhu419/models/Qwen2.5-1.5B-Instruct"


class NoPEPageRouterV2(p4.NoPEPageRouter):
    """Extends NoPEPageRouter with optional ReMapKV state-conditioned innovation admission (mode='remapkv_innov')."""

    def __init__(self, hidden: int, d_state: int = 64, mode: str = "remapkv_wy",
                 chunk_size: int = 64, init_bias: float = -4.5, gdn_decay_bias: float = 7.5):
        super().__init__(hidden, d_state=d_state, mode=("gdn" if mode == "gdn" else ("static" if mode == "static" else "remapkv_wy")),
                         chunk_size=chunk_size, init_bias=init_bias)
        self.v2_mode = mode
        if mode == "gdn":
            with torch.no_grad():
                self.decay_bias.fill_(gdn_decay_bias)
        if mode == "remapkv_innov":
            # ReMapKV admission statistics: [s_resp, delta_innov, f_sup_diag] -> scalar logit delta
            self.stats = nn.Linear(3, 1, bias=False)
            nn.init.zeros_(self.stats.weight)

    def build_state(self, writer_hidden: torch.Tensor):
        if self.v2_mode != "remapkv_innov":
            return super().build_state(writer_hidden)
        with torch.autocast(device_type=writer_hidden.device.type, enabled=False):
            h = p4._rmsnorm(writer_hidden.float())
            B, T, _ = h.shape
            k_raw = self.W_ent(h) + self.k_res(h)
            v_raw = self.W_addr(h) + self.v_res(h)
            keys, vk = core.signed_norm(k_raw)
            vals, vv = core.signed_norm(v_raw)
            valid = vk & vv
            base_logits = self.gate_net(h).squeeze(-1) + self.gate_bias  # (B, T)

            M = h.new_zeros((B, self.d_state, self.d_state))
            G = h.new_zeros((B, self.d_state, self.d_state))
            C = self.chunk_size
            step_tok = C * 8
            alpha_chunks = []

            def _run_seg(m_in, g_in, k_s, v_s, bl_s, val_s):
                m, g = m_in, g_in
                als = []
                for cs in range(0, k_s.size(1), C):
                    ce = min(cs + C, k_s.size(1))
                    kc = k_s[:, cs:ce]    # (B, c, D)
                    vc = v_s[:, cs:ce]    # (B, c, D)
                    # Pre-chunk ReMapKV predictive statistics against current (M, G):
                    pred = (m @ kc.transpose(-1, -2)).transpose(-1, -2)  # (B, c, D)
                    s_resp = pred.norm(dim=-1)                           # (B, c)
                    delta = core.guarded_directional_innovation(pred, vc)
                    g_diag = g.diagonal(dim1=-2, dim2=-1)                # (B, D)
                    f_sup = core.diagonal_support(g_diag, kc.transpose(-1, -2), lambda_g=1.0)  # (B, c)
                    stat_feat = torch.stack((f_sup, s_resp, delta), dim=-1)
                    logits = bl_s[:, cs:ce] + self.stats(stat_feat).squeeze(-1)
                    ac = logits.sigmoid().masked_fill(~val_s[:, cs:ce], 0.0)
                    als.append(ac)
                    m, g = core.mode_w_chunk_wy(
                        m, g,
                        kc.transpose(-1, -2),
                        vc.transpose(-1, -2),
                        ac,
                        max_frob_norm=16.0,
                    )
                return m, g, torch.cat(als, dim=-1)

            for s in range(0, T, step_tok):
                e = min(s + step_tok, T)
                ks, vs, bls, vals_m = keys[:, s:e], vals[:, s:e], base_logits[:, s:e], valid[:, s:e]
                if self.training and T > C:
                    M, G, al_seg = checkpoint(_run_seg, M, G, ks, vs, bls, vals_m, use_reentrant=False)
                else:
                    M, G, al_seg = _run_seg(M, G, ks, vs, bls, vals_m)
                alpha_chunks.append(al_seg)
            return M, torch.cat(alpha_chunks, dim=-1)


@torch.no_grad()
def build_ram_cache(model, reader_oracle: RopeAdapter, tok, opts, projects, vaults, containers, verbs,
                    seq_len: int, n_cache: int):
    """Extract compact BF16 h_12 tensors into CPU RAM once (~23 MB/pair -> ~18 GB for 800 pairs)."""
    device = model.device
    page_size = opts["page_size"]
    local_window = opts["local_window"]
    writer_layer = reader_oracle.writer_layer
    cache = []
    t0 = time.time()
    for idx in range(n_cache):
        pair = p4b.make_broad_train_pair(tok, seq_len, 79, idx, opts, projects, vaults, containers, verbs)
        host, left_h12, right_h12 = reader_oracle.prefill_evicted_pair(pair, tok)
        w0, w1 = pair.control_doc, pair.revision_doc
        remote = max(0, len(w0.prefix_ids) - local_window)
        n_remote = (remote + page_size - 1) // page_size
        end_tok = n_remote * page_size
        ds = w0.directive_page * page_size
        de = ds + page_size
        qh = p4.encode_question_h12(model, writer_layer, w0.question_ids, device).cpu()
        uqh = p4.encode_question_h12(model, writer_layer, w0.unrelated_question_ids, device).cpu()
        # Store shared redacted prefix + 64-tok right directive slice (saves ~50% RAM!).
        cache.append(dict(
            safe_arch=host.writer_hidden[:, :end_tok].cpu(),
            left_h12=left_h12.cpu(),
            right_dir=right_h12[:, ds:de].cpu(),
            ds=ds, de=de, n_remote=n_remote,
            dir_page=w0.directive_page,
            gp0=w0.gold_page, gp1=w1.gold_page,
            ugp0=w0.unrelated_gold_page, ugp1=w1.unrelated_gold_page,
            qh=qh, uqh=uqh,
        ))
        del host, left_h12, right_h12
        if (idx + 1) % 200 == 0 or idx + 1 == n_cache:
            print(f"  [RAM cache] {idx+1}/{n_cache} pairs extracted ({time.time()-t0:.1f}s)", flush=True)
    return cache


def train_from_cache(cache, model, reader_oracle, copy_reader, tok, opts, mode: str,
                     seq_len=4096, steps=2000, eval_pairs=64, eval_16k_pairs=32,
                     lr=2e-3, d_state=64, lambda_sparse=0.01):
    device = model.device
    page_size = opts["page_size"]
    torch.manual_seed(79)
    router = NoPEPageRouterV2(model.config.hidden_size, d_state=d_state, mode=mode,
                              chunk_size=64, init_bias=-4.5, gdn_decay_bias=7.5).to(device=device, dtype=torch.float32)
    opt = torch.optim.AdamW(router.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)
    rng = random.Random(79)
    n_cache = len(cache)

    router.train()
    losses = []
    t_tr = time.time()
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(2):
            item = cache[rng.randrange(n_cache)]
            safe_arch = item["safe_arch"].to(device, non_blocking=True)
            left = item["left_h12"].to(device, non_blocking=True)
            right = left.clone()
            right[:, item["ds"]:item["de"]] = item["right_dir"].to(device, non_blocking=True)
            qh = item["qh"].to(device, non_blocking=True)
            uqh = item["uqh"].to(device, non_blocking=True)

            arch_addr = router.encode_archive_addresses(safe_arch)
            pair_loss = None
            for w_h12, gp, ugp in ((left, item["gp0"], item["ugp0"]), (right, item["gp1"], item["ugp1"])):
                M, alphas = router.build_state(w_h12)
                for q_in, target_p, wt in ((qh, gp, 0.50), (uqh, ugp, 0.50)):
                    logits = router.score_pages(q_in, M, arch_addr, page_size, item["n_remote"], item["dir_page"])
                    ce = F.cross_entropy(logits, torch.tensor([target_p], dtype=torch.long, device=device))
                    term = wt * ce + (lambda_sparse * alphas.mean() if mode != "static" else 0.0)
                    pair_loss = term if pair_loss is None else (pair_loss + term)
                    step_loss += (wt * ce.item()) / 4.0
            (pair_loss / 4.0).backward()
            del safe_arch, left, right, qh, uqh, arch_addr, pair_loss
        torch.nn.utils.clip_grad_norm_(router.parameters(), 1.0)
        opt.step()
        sched.step()
        if step in (0, 199, 499, 999, 1499, steps - 1):
            losses.append((step + 1, round(step_loss, 4)))
    train_sec = round(time.time() - t_tr, 1)

    ev4 = p4b.eval_router(model, reader_oracle, copy_reader, router, tok, opts, seq_len, eval_pairs, eval_gen=True)
    ev16 = None
    if eval_16k_pairs > 0 and seq_len == 4096:
        ev16 = p4b.eval_router(model, reader_oracle, copy_reader, router, tok, opts, 16384, eval_16k_pairs, eval_gen=True)
    return dict(
        mode=mode, d_state=d_state, steps=steps, train_sec=train_sec,
        losses=losses, eval_4k=ev4, eval_16k_zeroshot=ev16,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=MODEL)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--n-cache", type=int, default=800)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--copy-steps", type=int, default=60)
    ap.add_argument("--eval-pairs", type=int, default=64)
    ap.add_argument("--eval-16k-pairs", type=int, default=32)
    ap.add_argument("--modes", default="remapkv_wy,remapkv_innov,gdn,static")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.time()
    dtype = torch.float32 if args.model_path == "tiny" else torch.bfloat16
    dev = "cpu" if args.model_path == "tiny" else "cuda"
    model, tok, opts = runner._load(args.model_path, dev, dtype)
    if args.model_path != "tiny":
        opts = dict(opts, local_window=512)
        projects, vaults, containers, verbs = p4b.build_broad_train_pools(tok)
    else:
        projects = bench._SPLITS["train"][0].split()
        vaults = bench._VAULTS["train"]
        containers = ["Cabinet"]
        verbs = bench._VERBS["train"]
    reader_oracle = RopeAdapter(model, "oracle_evidence", **opts).eval()

    t_c = time.time()
    copy_reader, copy_losses = p4b.train_shared_copy_reader(
        model, tok, opts, projects, vaults, containers, verbs, seq_len=args.seq_len, steps=args.copy_steps
    )
    print(f"[Shared Copy Q-LoRA] {time.time()-t_c:.1f}s losses={copy_losses}", flush=True)

    cache = build_ram_cache(model, reader_oracle, tok, opts, projects, vaults, containers, verbs,
                            seq_len=args.seq_len, n_cache=args.n_cache)

    res = {
        "n_cache": args.n_cache, "steps": args.steps,
        "train_pools": dict(projects=len(projects), vaults=len(vaults), containers=len(containers), verbs=len(verbs)),
        "copy_reader_losses": copy_losses,
    }
    for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
        t1 = time.time()
        r = train_from_cache(cache, model, reader_oracle, copy_reader, tok, opts, mode,
                             seq_len=args.seq_len, steps=args.steps,
                             eval_pairs=args.eval_pairs, eval_16k_pairs=args.eval_16k_pairs)
        r["total_sec"] = round(time.time() - t1, 1)
        res[mode] = r
        e4 = r["eval_4k"]
        print(f"[{mode} 4K] train={r['train_sec']}s total={r['total_sec']}s  "
              f"copy_gen={e4['copy_gen_paired']:.3f} (c={e4['copy_gen_ctrl']:.3f}/r={e4['copy_gen_rev']:.3f}/u={e4['copy_gen_unrelated']:.3f}/rebind={e4['copy_gen_fresh_rebind']:.3f}/redir={e4['copy_gen_donor_redirect']:.3f}/z={e4['copy_gen_zero']:.3f}/s={e4['copy_gen_swap']:.3f})  "
              f"a_conf={e4['alpha_confirmed']:.3f}/a_rej={e4['alpha_rejected']:.3f}/a_init={e4['alpha_init_page']:.3f}/a_fill={e4['alpha_post_filler']:.5f}",
              flush=True)
        if r["eval_16k_zeroshot"]:
            e16 = r["eval_16k_zeroshot"]
            print(f"[{mode} 16K-ZS] copy_gen={e16['copy_gen_paired']:.3f} (c={e16['copy_gen_ctrl']:.3f}/r={e16['copy_gen_rev']:.3f}/u={e16['copy_gen_unrelated']:.3f}/rebind={e16['copy_gen_fresh_rebind']:.3f}/redir={e16['copy_gen_donor_redirect']:.3f})",
                  flush=True)

    res["wall_sec"] = round(time.time() - t0, 1)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print("DONE wall_sec=", res["wall_sec"], flush=True)


if __name__ == "__main__":
    main()
