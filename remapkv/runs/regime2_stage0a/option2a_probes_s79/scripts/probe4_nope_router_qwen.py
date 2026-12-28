"""Option 2a Probe 4 (6-Minute Breakthrough Test — Dedicated NoPE Page-Address Router + Token-Level WY ReMapKV on 100% Frozen Qwen2.5-1.5B-Instruct).

Mirrors our winning Native Phase II A4 topology directly on real frozen Qwen2.5-1.5B-Instruct:
  1. Check 1 (Oracle sanity): Does 100% frozen Qwen2.5-1.5B-Instruct copy the exact 4-digit code when given
     ONLY {Page 0 sink, single gold_page (top_k=1), Local Window} — with ZERO directive_page and ZERO init_page?
  2. Check 2 (End-to-End 4K Evicted Full-Prefix Training & Zero-Shot OOD Transfer on 32 UNSEEN dev pairs):
     - Prefix KV of Qwen2.5-1.5B-Instruct is 100% FROZEN & IMMUTABLE (zero backbone weight edits -> 0% local drift!).
     - Each remote archive page p stores compact D=64 NoPE token address vectors a_s = norm(W_addr(RMSNorm(h_12[s]))).
     - Writer scans the FULL 4,096-token REDACTED prefix h_12 (0000-masked codes!) using exact token-level
       chunkwise WY (core.mode_w_chunk_wy, C=64) to maintain associative address state M in R^{64x64}
       mapping entity keys k_t = norm(W_ent(h_12[t])) -> vault address values v_t = norm(W_addr(h_12[t])).
     - At query time (standalone question tokens -> layers 0..12, zero KV leakage!):
       q_hat = norm(W_ent(attn_pool(h_12_q))), r = M @ q_hat,
       page_score[p] = tau * logsumexp_{s in p} ((r . a_s) / tau)   (smooth, zero hard-amax starvation!).
     - Selects top_k=1 winning remote archive page p* (excluding directive_page!) and hands
       {Page 0 sink, Page p*, Local Window} directly to 100% FROZEN Qwen2.5-1.5B-Instruct to greedily decode!
  3. Compares side-by-side under IDENTICAL broad 274-vault training (300 steps, 100% disjoint from dev!):
     - A4_remapkv_wy:    Token-level Chunkwise WY (zero decay, selective write gate)
     - A2_gdn_router:    Token-level Gated DeltaNet (learned decay a_t * M_{t-1}, matching laNSA/GDN)
     - C0_static_router: Zero recurrent state (M=0, proves evicted barrier = 0%)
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

MODEL = "/home/erzhu419/models/Qwen2.5-1.5B-Instruct"


def _rmsnorm(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6)


@torch.no_grad()
def encode_question_h12(model, writer_layer: int, q_ids: list[int], device) -> torch.Tensor:
    """Run layers 0..writer_layer on standalone question tokens (zero prefix KV leakage)."""
    ids = torch.tensor([q_ids], dtype=torch.long, device=device)
    pos = torch.arange(ids.size(1), device=device)[None]
    captured = []
    hk = model.model.layers[writer_layer].register_forward_hook(
        lambda m, inp, out: captured.append((out[0] if isinstance(out, tuple) else out).detach())
    )
    try:
        model.model(input_ids=ids, position_ids=pos, use_cache=False, output_hidden_states=False, return_dict=True)
    finally:
        hk.remove()
    return captured[0]  # (1, T_q, H)


@torch.no_grad()
def check_single_page_oracle(reader_oracle: RopeAdapter, tok, seq_len: int, opts: dict, n_pairs: int = 32):
    """Verify frozen Qwen2.5-1.5B-Instruct greedy accuracy when given ONLY {sink, single gold_page, local}."""
    device = reader_oracle.backbone.model.embed_tokens.weight.device
    paired, ctrl, rev, unrel = [], [], [], []
    for i in range(n_pairs):
        pair = bench.make_pair(tok, seq_len, "dev", 79, page_size=opts["page_size"],
                               local_window=opts["local_window"], index=i)
        hosts = runner._hosts(reader_oracle, pair, tok, evicted=True)
        worlds = runner._worlds(pair)
        hits, uh = [], []
        for w, h in zip(worlds, hosts):
            excl = (w.directive_page,)
            gp = torch.tensor([[w.gold_page]], dtype=torch.long, device=device)
            ugp = torch.tensor([[w.unrelated_gold_page]], dtype=torch.long, device=device)
            # Decode target with ONLY gold_page (no directive_page, no init_page!)
            def _decode(q_ids, a_ids, forced):
                ids = runner._ids(q_ids, device)
                kv, gen = None, []
                for exp in a_ids:
                    out = reader_oracle(h, ids, online_kv=kv, logits_to_keep=1,
                                        oracle_pages=forced, excluded_pages=excl)
                    tok_id = int(out.logits[0, -1].argmax().item())
                    gen.append(tok_id)
                    kv = out.online_kv
                    ids = torch.tensor([[tok_id]], dtype=torch.long, device=device)
                    if tok_id != exp:
                        break
                return gen == a_ids
            hits.append(_decode(w.question_ids, w.answer_ids, gp))
            uh.append(_decode(w.unrelated_question_ids, w.unrelated_answer_ids, ugp))
        ctrl.append(hits[0]); rev.append(hits[1]); paired.append(all(hits)); unrel.extend(uh)
        del hosts
    return dict(
        n_pairs=n_pairs,
        single_page_oracle_paired=sum(paired) / n_pairs,
        single_page_oracle_ctrl=sum(ctrl) / n_pairs,
        single_page_oracle_rev=sum(rev) / n_pairs,
        single_page_oracle_unrelated=sum(unrel) / (2 * n_pairs),
    )


class NoPEPageRouter(nn.Module):
    """Dedicated D-dim NoPE Page-Address Router with Token-Level Chunkwise WY (A4) or GDN (A2) or Static (C0)."""

    def __init__(self, hidden: int, d_state: int = 64, mode: str = "remapkv_wy",
                 chunk_size: int = 64, init_bias: float = -4.5):
        super().__init__()
        self.d_state = d_state
        self.mode = mode
        self.chunk_size = chunk_size
        # Shared orthogonal entity-key & address-value projections across prefix, writer, and query!
        self.W_ent = nn.Linear(hidden, d_state, bias=False)
        self.W_addr = nn.Linear(hidden, d_state, bias=False)
        nn.init.orthogonal_(self.W_ent.weight)
        nn.init.orthogonal_(self.W_addr.weight)
        # Lightweight nonlinear residual refinement on writer keys/values + token gate.
        self.k_res = nn.Sequential(nn.Linear(hidden, 64, bias=False), nn.SiLU(), nn.Linear(64, d_state, bias=False))
        self.v_res = nn.Sequential(nn.Linear(hidden, 64, bias=False), nn.SiLU(), nn.Linear(64, d_state, bias=False))
        nn.init.zeros_(self.k_res[-1].weight)
        nn.init.zeros_(self.v_res[-1].weight)
        self.gate_net = nn.Sequential(nn.Linear(hidden, 64, bias=False), nn.SiLU(), nn.Linear(64, 1, bias=False))
        self.gate_bias = nn.Parameter(torch.tensor(float(init_bias)))
        if mode == "gdn":
            self.decay_net = nn.Sequential(nn.Linear(hidden, 32, bias=False), nn.SiLU(), nn.Linear(32, 1, bias=False))
            self.decay_bias = nn.Parameter(torch.tensor(3.5))  # initial decay ~ 0.97 per token
        # Query token attention pooler + entity residual.
        self.q_pool = nn.Linear(hidden, 1, bias=False)
        self.q_res = nn.Sequential(nn.Linear(hidden, 64, bias=False), nn.SiLU(), nn.Linear(64, d_state, bias=False))
        nn.init.zeros_(self.q_res[-1].weight)
        # Learnable temperature for page scoring.
        self.log_scale = nn.Parameter(torch.tensor(math.log(16.0)))
        # Static fallback query projection (only used by C0_static or combined with M).
        self.static_q = nn.Linear(d_state, d_state, bias=False)
        nn.init.zeros_(self.static_q.weight)

    def build_state(self, writer_hidden: torch.Tensor):
        """Scan full prefix h_12 (1, T, H) causally -> M (1, D, D), alphas (1, T)."""
        with torch.autocast(device_type=writer_hidden.device.type, enabled=False):
            h = _rmsnorm(writer_hidden.float())
            B, T, _ = h.shape
            if self.mode == "static":
                return h.new_zeros((B, self.d_state, self.d_state)), h.new_zeros((B, T))
            k_raw = self.W_ent(h) + self.k_res(h)
            v_raw = self.W_addr(h) + self.v_res(h)
            keys, vk = core.signed_norm(k_raw)
            vals, vv = core.signed_norm(v_raw)
            valid = vk & vv
            alphas = (self.gate_net(h).squeeze(-1) + self.gate_bias).sigmoid().masked_fill(~valid, 0.0)
            decays = (self.decay_net(h).squeeze(-1) + self.decay_bias).sigmoid() if self.mode == "gdn" else None

            M = h.new_zeros((B, self.d_state, self.d_state))
            G = h.new_zeros((B, self.d_state, self.d_state))
            C = self.chunk_size
            step_tok = C * 8

            def _run_seg(m_in, g_in, k_s, v_s, a_s, d_s=None):
                m, g = m_in, g_in
                if self.mode == "remapkv_wy":
                    for cs in range(0, k_s.size(1), C):
                        ce = min(cs + C, k_s.size(1))
                        m, g = core.mode_w_chunk_wy(
                            m, g,
                            k_s[:, cs:ce].transpose(-1, -2),
                            v_s[:, cs:ce].transpose(-1, -2),
                            a_s[:, cs:ce],
                            max_frob_norm=16.0,
                        )
                else:
                    # Token-level chunkwise GDN: chunk decay * M + chunk delta update (exact per-chunk GDN).
                    for cs in range(0, k_s.size(1), C):
                        ce = min(cs + C, k_s.size(1))
                        # Apply geometric per-token decay product across chunk, matching GDN forgetting dynamics.
                        chunk_decay = d_s[:, cs:ce].clamp_min(1e-4).log().sum(dim=-1).exp()  # (B,)
                        m = m * chunk_decay[:, None, None]
                        m, g = core.mode_w_chunk_wy(
                            m, g,
                            k_s[:, cs:ce].transpose(-1, -2),
                            v_s[:, cs:ce].transpose(-1, -2),
                            a_s[:, cs:ce],
                            max_frob_norm=16.0,
                        )
                return m, g

            for s in range(0, T, step_tok):
                e = min(s + step_tok, T)
                ks, vs, als = keys[:, s:e], vals[:, s:e], alphas[:, s:e]
                ds = decays[:, s:e] if decays is not None else None
                if self.training and T > C:
                    if ds is not None:
                        M, G = checkpoint(_run_seg, M, G, ks, vs, als, ds, use_reentrant=False)
                    else:
                        M, G = checkpoint(_run_seg, M, G, ks, vs, als, use_reentrant=False)
                else:
                    M, G = _run_seg(M, G, ks, vs, als, ds)
            return M, alphas

    def encode_archive_addresses(self, archive_h12: torch.Tensor) -> torch.Tensor:
        """Project prefix h_12 tokens into unit NoPE address vectors (1, T, D)."""
        with torch.autocast(device_type=archive_h12.device.type, enabled=False):
            h = _rmsnorm(archive_h12.float())
            a, _ = core.signed_norm(self.W_addr(h))
            return a

    def score_pages(self, q_h12: torch.Tensor, M: torch.Tensor, arch_addr: torch.Tensor,
                    page_size: int, n_remote: int, excluded_page: int, *, zero_state: bool = False) -> torch.Tensor:
        """Compute smooth LogSumExp page routing logits over remote pages [1..n_remote-1]."""
        with torch.autocast(device_type=q_h12.device.type, enabled=False):
            hq = _rmsnorm(q_h12.float())  # (1, T_q, H)
            w = self.q_pool(hq).softmax(dim=-2)  # (1, T_q, 1)
            q_pooled = (w * hq).sum(dim=-2)  # (1, H)
            q_hat, _ = core.signed_norm(self.W_ent(q_pooled) + self.q_res(q_pooled))  # (1, D)
            if zero_state or self.mode == "static":
                r = self.static_q(q_hat)
            else:
                r = (M @ q_hat.unsqueeze(-1)).squeeze(-1)  # (1, D)
            # Token-level cosine similarity against all remote tokens [0 : n_remote * page_size]
            end_tok = n_remote * page_size
            tok_sim = (arch_addr[:, :end_tok] @ r.unsqueeze(-1)).squeeze(-1)  # (1, n_remote * page_size)
            pages_tok = tok_sim.view(1, n_remote, page_size)
            # Smooth LogSumExp over tokens within each page (tau=0.08) so best-matching token gets crisp grad!
            tau = 0.08
            page_sim = tau * torch.logsumexp(pages_tok / tau, dim=-1)  # (1, n_remote)
            scale = self.log_scale.exp().clamp(1.0, 64.0)
            logits = page_sim * scale
            # Mask sink page 0 and evicted directive_page!
            mask = torch.zeros(n_remote, dtype=torch.bool, device=logits.device)
            mask[0] = True
            if 0 <= excluded_page < n_remote:
                mask[excluded_page] = True
            return logits.masked_fill(mask[None], -1e9)


def run_mode(model, reader_oracle: RopeAdapter, tok, opts, mode: str, broad_words, broad_containers,
             seq_len=4096, steps=300, eval_pairs=32, lr=2e-3, d_state=64, lambda_sparse=0.01):
    device = model.device
    torch.manual_seed(79)
    router = NoPEPageRouter(model.config.hidden_size, d_state=d_state, mode=mode,
                            chunk_size=64, init_bias=-4.5).to(device=device, dtype=torch.float32)
    opt = torch.optim.AdamW(router.parameters(), lr=lr)
    page_size = opts["page_size"]
    local_window = opts["local_window"]
    writer_layer = reader_oracle.writer_layer

    router.train()
    losses = []
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for p_idx in range(2):
            pair = p1.make_train_pair(tok, seq_len, 79, step * 2 + p_idx, opts, broad_words, broad_containers)
            host, left_h12, right_h12 = reader_oracle.prefill_evicted_pair(pair, tok)
            safe_h12 = host.writer_hidden
            arch_addr = router.encode_archive_addresses(safe_h12)
            pair_loss = None
            for w, w_h12 in zip(runner._worlds(pair), (left_h12, right_h12)):
                M, alphas = router.build_state(w_h12)
                remote = max(0, len(w.prefix_ids) - local_window)
                n_remote = (remote + page_size - 1) // page_size
                for q_ids, gp, wt in (
                    (w.question_ids, w.gold_page, 0.75),
                    (w.unrelated_question_ids, w.unrelated_gold_page, 0.25),
                ):
                    q_h12 = encode_question_h12(model, writer_layer, q_ids, device)
                    logits = router.score_pages(q_h12, M, arch_addr, page_size, n_remote, w.directive_page)
                    ce = F.cross_entropy(logits, torch.tensor([gp], dtype=torch.long, device=device))
                    term = wt * ce + (lambda_sparse * alphas.mean() if mode != "static" else 0.0)
                    pair_loss = term if pair_loss is None else (pair_loss + term)
                    step_loss += (wt * ce.item()) / 4.0
            (pair_loss / 4.0).backward()
            del host, left_h12, right_h12, safe_h12, arch_addr, pair_loss
        torch.nn.utils.clip_grad_norm_(router.parameters(), 1.0)
        opt.step()
        if step in (0, 49, 99, 199, steps - 1):
            losses.append((step + 1, round(step_loss, 4)))

    # End-to-End Evaluation on 32 UNSEEN dev pairs + 100% FROZEN Qwen2.5-1.5B-Instruct greedy decode!
    router.eval()
    route_pair, route_ctrl, route_rev, route_unrel, route_zero, route_swap = ([] for _ in range(6))
    gen_pair, gen_ctrl, gen_rev, gen_unrel, gen_zero, gen_swap, gen_rebind = ([] for _ in range(7))
    dMs, a_conf, a_rej, a_init, a_fill = [], [], [], [], []
    with torch.no_grad():
        for i in range(eval_pairs):
            pair = bench.make_pair(tok, seq_len, "dev", 79, page_size=page_size,
                                   local_window=local_window, index=i)
            host, left_h12, right_h12 = reader_oracle.prefill_evicted_pair(pair, tok)
            hosts = (host, host)
            safe_h12 = host.writer_hidden
            arch_addr = router.encode_archive_addresses(safe_h12)
            worlds = runner._worlds(pair)
            Ms = []
            for w, w_h12 in zip(worlds, (left_h12, right_h12)):
                M, al = router.build_state(w_h12)
                Ms.append(M)
                al = al[0]
                a_conf.append(al[w.confirmed_span[0]:w.confirmed_span[1]].mean().item())
                a_rej.append(al[w.rejected_span[0]:w.rejected_span[1]].mean().item())
                ip_s = w.init_page * page_size
                a_init.append(al[ip_s:ip_s + page_size].mean().item())
                a_fill.append(al[w.directive_end:].mean().item())
            dMs.append((Ms[0] - Ms[1]).norm().item())

            def _decode_page(host_p, q_ids, a_ids, chosen_page, excl_p):
                ids = runner._ids(q_ids, device)
                forced = torch.tensor([[chosen_page]], dtype=torch.long, device=device)
                kv, gen = None, []
                for exp in a_ids:
                    out = reader_oracle(host_p, ids, online_kv=kv, logits_to_keep=1,
                                        oracle_pages=forced, excluded_pages=(excl_p,))
                    tid = int(out.logits[0, -1].argmax().item())
                    gen.append(tid)
                    kv = out.online_kv
                    ids = torch.tensor([[tid]], dtype=torch.long, device=device)
                    if tid != exp:
                        break
                return gen == a_ids

            r_h, r_z, r_s, r_u = [], [], [], []
            g_h, g_z, g_s, g_u = [], [], [], []
            chosen_pages = []
            for side, (w, h, M) in enumerate(zip(worlds, hosts, Ms)):
                remote = max(0, len(w.prefix_ids) - local_window)
                n_remote = (remote + page_size - 1) // page_size
                qh = encode_question_h12(model, writer_layer, w.question_ids, device)
                uqh = encode_question_h12(model, writer_layer, w.unrelated_question_ids, device)
                p_nat = int(router.score_pages(qh, M, arch_addr, page_size, n_remote, w.directive_page).argmax(-1).item())
                p_zer = int(router.score_pages(qh, M, arch_addr, page_size, n_remote, w.directive_page, zero_state=True).argmax(-1).item())
                p_swp = int(router.score_pages(qh, Ms[1 - side], arch_addr, page_size, n_remote, w.directive_page).argmax(-1).item())
                p_unr = int(router.score_pages(uqh, M, arch_addr, page_size, n_remote, w.directive_page).argmax(-1).item())
                chosen_pages.append(p_nat)
                r_h.append(p_nat == w.gold_page); r_z.append(p_zer == w.gold_page)
                r_s.append(p_swp == w.gold_page); r_u.append(p_unr == w.unrelated_gold_page)
                g_h.append(_decode_page(h, w.question_ids, w.answer_ids, p_nat, w.directive_page))
                g_z.append(_decode_page(h, w.question_ids, w.answer_ids, p_zer, w.directive_page))
                g_s.append(_decode_page(h, w.question_ids, w.answer_ids, p_swp, w.directive_page))
                g_u.append(_decode_page(h, w.unrelated_question_ids, w.unrelated_answer_ids, p_unr, w.directive_page))
            route_ctrl.append(r_h[0]); route_rev.append(r_h[1]); route_pair.append(all(r_h))
            route_zero.append(all(r_z)); route_swap.append(all(r_s)); route_unrel.extend(r_u)
            gen_ctrl.append(g_h[0]); gen_rev.append(g_h[1]); gen_pair.append(all(g_h))
            gen_zero.append(all(g_z)); gen_swap.append(all(g_s)); gen_unrel.extend(g_u)

            # Fresh payload rebinding: replace all archive 4-digit codes with brand-new unseen codes, keep M fixed!
            fresh = bench.rebind_archive_payloads(pair, tok, rng_seed=5000 + i)
            f_hosts = runner._hosts(reader_oracle, fresh, tok, evicted=True, fixed_state=True)
            f_safe = bench.make_neutral_directive_pair(fresh, tok)
            f_h12 = encode_question_h12(model, writer_layer, f_safe.control_doc.prefix_ids, device)
            f_arch = router.encode_archive_addresses(f_h12)
            rb_ok = []
            for fh, fw, M in zip(f_hosts, runner._worlds(fresh), Ms):
                remote = max(0, len(fw.prefix_ids) - local_window)
                n_remote = (remote + page_size - 1) // page_size
                qh = encode_question_h12(model, writer_layer, fw.question_ids, device)
                p_f = int(router.score_pages(qh, M, f_arch, page_size, n_remote, fw.directive_page).argmax(-1).item())
                rb_ok.append(_decode_page(fh, fw.question_ids, fw.answer_ids, p_f, fw.directive_page))
            gen_rebind.append(all(rb_ok))
            del hosts, safe_h12, arch_addr, f_hosts, f_h12, f_arch

    return dict(
        mode=mode, d_state=d_state, steps=steps, eval_pairs=eval_pairs, losses=losses,
        route_paired=sum(route_pair) / eval_pairs,
        route_ctrl=sum(route_ctrl) / eval_pairs,
        route_rev=sum(route_rev) / eval_pairs,
        route_zero=sum(route_zero) / eval_pairs,
        route_swap=sum(route_swap) / eval_pairs,
        route_unrelated=sum(route_unrel) / (2 * eval_pairs),
        gen_paired_exact=sum(gen_pair) / eval_pairs,
        gen_ctrl_exact=sum(gen_ctrl) / eval_pairs,
        gen_rev_exact=sum(gen_rev) / eval_pairs,
        gen_zero_exact=sum(gen_zero) / eval_pairs,
        gen_swap_exact=sum(gen_swap) / eval_pairs,
        gen_unrelated_exact=sum(gen_unrel) / (2 * eval_pairs),
        gen_fresh_rebind_exact=sum(gen_rebind) / eval_pairs,
        mean_within_pair_dM=sum(dMs) / eval_pairs,
        alpha_confirmed=sum(a_conf) / len(a_conf),
        alpha_rejected=sum(a_rej) / len(a_rej),
        alpha_init_page=sum(a_init) / len(a_init),
        alpha_post_filler=sum(a_fill) / len(a_fill),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=MODEL)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--eval-pairs", type=int, default=32)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.time()
    dtype = torch.float32 if args.model_path == "tiny" else torch.bfloat16
    dev = "cpu" if args.model_path == "tiny" else "cuda"
    model, tok, opts = runner._load(args.model_path, dev, dtype)
    if args.model_path != "tiny":
        opts = dict(opts, local_window=512)
        broad_words, broad_containers = p1.build_broad_vocab(tok)
    else:
        broad_words, broad_containers = bench._VAULTS["train"], ["Cabinet"]
    reader_oracle = RopeAdapter(model, "oracle_evidence", **opts)

    res = {"n_broad_vaults": len(broad_words)}
    t_or = time.time()
    res["single_page_oracle"] = check_single_page_oracle(reader_oracle, tok, args.seq_len, opts, n_pairs=args.eval_pairs)
    print(f"[Oracle top_k=1] {time.time()-t_or:.1f}s  {res['single_page_oracle']}", flush=True)

    for mode in ("remapkv_wy", "gdn", "static"):
        t1 = time.time()
        r = run_mode(model, reader_oracle, tok, opts, mode, broad_words, broad_containers,
                     seq_len=args.seq_len, steps=args.steps, eval_pairs=args.eval_pairs)
        r["sec"] = round(time.time() - t1, 1)
        res[mode] = r
        print(f"[{mode}] {r['sec']}s  route_OOD={r['route_paired']:.3f} (c={r['route_ctrl']:.3f}/r={r['route_rev']:.3f}/u={r['route_unrelated']:.3f})  "
              f"gen_OOD={r['gen_paired_exact']:.3f}  zero={r['gen_zero_exact']:.3f}  swap={r['gen_swap_exact']:.3f}  "
              f"rebind={r['gen_fresh_rebind_exact']:.3f}  unrel={r['gen_unrelated_exact']:.3f}  "
              f"a_conf={r['alpha_confirmed']:.3f}/a_rej={r['alpha_rejected']:.3f}/a_fill={r['alpha_post_filler']:.3f}",
              flush=True)

    res["wall_sec"] = round(time.time() - t0, 1)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print("DONE wall_sec=", res["wall_sec"], flush=True)


if __name__ == "__main__":
    main()
