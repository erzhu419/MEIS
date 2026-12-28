"""Option 2a Probe 4b — Fair Head-to-Head Evaluation of Shared-Subspace NoPE Page Router on Frozen Qwen2.5-1.5B-Instruct.

Builds on Probe 4's breakthrough (A4 ReMapKV WY hit 84.4% OOD revision routing & 1,013x spontaneous
token selectivity in 300 steps!) with 4 critical rigor upgrades:
  1. FAIR STRONG GDN BASELINE: fixes Probe 4's unfair decay_bias=3.5 (0.97^1000=1e-14) to slow-decay
     decay_bias=7.5 (0.99945^1000=0.58, matching Gated DeltaNet slow-decay init) + tests identical budget!
  2. BROAD DISJOINT TRAIN COVERAGE: ~274 train vaults + ~150 train projects + ~10 train verb pairs + 10 containers
     (ALL 100% disjoint from dev & test! dev split = EXACT unchanged 32 unseen geography/mineral pairs!).
  3. BALANCED 50/50 TARGET/UNRELATED + 600 STEPS so BOTH init_page (unrelated preservation) AND
     directive_page (counterfactual overwrite) converge cleanly, PLUS zero-shot 4K -> 16K length transfer!
  4. EXACT END-TO-END GENERATION (tuple bug fixed!): reports BOTH
     (a) 100% zero-edit frozen Qwen2.5-1.5B-Instruct greedy generation, AND
     (b) frozen Qwen2.5-1.5B-Instruct + one shared static rank-4 copy Q-LoRA (zero state M, trained once on
         train single-page copy to suppress dummy '1234' refusals — shared identically across A4/A2/C0),
     including exact zero-state, swapped-state, donor-redirect, and fresh-payload rebinding!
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

MODEL = "/home/erzhu419/models/Qwen2.5-1.5B-Instruct"

BROAD_VERB_PAIRS = (
    ("keeps", "drops"), ("adopts", "avoids"), ("picks", "skips"), ("uses", "dumps"),
    ("takes", "leaves"), ("holds", "loses"), ("favors", "bans"), ("backs", "cuts"),
    ("claims", "quits"), ("grants", "denies"), ("wants", "hates"), ("loves", "fears"),
)


def build_broad_train_pools(tok):
    vaults, containers = p1.build_broad_vocab(tok)
    forbidden_verbs = {v for sp in ("dev", "test") for pair in bench._VERBS[sp] for v in pair}
    verbs = []
    for pos, neg in BROAD_VERB_PAIRS:
        if pos in forbidden_verbs or neg in forbidden_verbs:
            continue
        if len(tok.encode(f" {pos}", add_special_tokens=False)) == 1 and len(tok.encode(f" {neg}", add_special_tokens=False)) == 1:
            verbs.append((pos, neg))
    if not verbs:
        verbs = list(bench._VERBS["train"])
    # Split broad single-token words cleanly into disjoint train projects (~100) and train vaults (~174)
    orig_proj = bench._SPLITS["train"][0].split()
    extra_proj = [w for w in vaults[:80] if w not in orig_proj]
    train_projects = orig_proj + extra_proj
    train_vaults = [w for w in vaults if w not in set(train_projects)]
    return train_projects, train_vaults, containers, tuple(verbs)


def make_broad_train_pair(tok, seq_len, seed, idx, opts, projects, vaults, containers, verbs):
    orig_v = bench._VAULTS["train"]
    orig_s = bench._SPLITS["train"]
    orig_n = bench._NOTICES["train"]
    orig_vb = bench._VERBS["train"]
    rng = random.Random(seed * 100003 + idx)
    cont = rng.choice(containers)
    vp = rng.choice(verbs)
    # Sample 40 projects and 40 vaults for this pair's split view while keeping exact make_pair invariants.
    sub_p = rng.sample(projects, min(40, len(projects)))
    sub_v = rng.sample(vaults, min(40, len(vaults)))
    bench._VAULTS["train"] = sub_v
    bench._SPLITS["train"] = (" ".join(sub_p), cont, orig_s[2])
    bench._VERBS["train"] = (vp, vp)
    bench._NOTICES["train"] = tuple(bench._templates(cont, *v) for v in (vp, vp))
    try:
        return bench.make_pair(tok, seq_len, "train", seed, page_size=opts["page_size"],
                               local_window=opts["local_window"], index=idx)
    finally:
        bench._VAULTS["train"] = orig_v
        bench._SPLITS["train"] = orig_s
        bench._NOTICES["train"] = orig_n
        bench._VERBS["train"] = orig_vb


def train_shared_copy_reader(model, tok, opts, projects, vaults, containers, verbs, seq_len=4096, steps=60):
    """Train ONE lightweight static Q-LoRA (zero state M!) ONLY on single-page copy (oracle gold_page)
    on train pairs so frozen Qwen2.5 stops outputting dummy '1234' when given a single routed archive page."""
    device = model.device
    torch.manual_seed(79)
    # Use attuner_qlora (pure static Q-LoRA, ZERO recurrent state!) with forced single-page attention!
    copy_reader = RopeAdapter(model, "attuner_qlora", **opts, gradient_checkpointing=True)
    # Monkey-patch forward check? No — attuner_qlora accepts oracle_pages ONLY if arm=="oracle_evidence",
    # so instead we temporarily route via top_k=1? Wait: even cleaner, pass excluded_pages for all pages != gold_page!
    opt = torch.optim.AdamW(copy_reader.adapters.parameters(), lr=5e-4)
    copy_reader.train()
    losses = []
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        pair = make_broad_train_pair(tok, seq_len, 179, step, opts, projects, vaults, containers, verbs)
        host, _, _ = copy_reader.prefill_evicted_pair(pair, tok)
        step_loss = 0.0
        for w in runner._worlds(pair):
            remote = max(0, len(w.prefix_ids) - copy_reader.local_window)
            n_remote = (remote + copy_reader.page_size - 1) // copy_reader.page_size
            for q_ids, a_ids, gp in (
                (w.question_ids, w.answer_ids, w.gold_page),
                (w.unrelated_question_ids, w.unrelated_answer_ids, w.unrelated_gold_page),
            ):
                # Exclude every remote page except the single routed page gp (exact top_k=1 single-page view!)
                excl = tuple(pg for pg in range(1, n_remote) if pg != gp)
                prompt = runner._ids(q_ids + a_ids[:-1], device)
                out = copy_reader(host, prompt, logits_to_keep=len(a_ids), excluded_pages=excl)
                loss = F.cross_entropy(out.logits.float().reshape(-1, out.logits.size(-1)),
                                       runner._ids(a_ids, device).reshape(-1))
                (loss / 4.0).backward()
                step_loss += loss.item() / 4.0
        del host
        torch.nn.utils.clip_grad_norm_(copy_reader.adapters.parameters(), 1.0)
        opt.step()
        if step in (0, steps // 2, steps - 1):
            losses.append((step + 1, round(step_loss, 4)))
    copy_reader.eval()
    return copy_reader, losses


@torch.no_grad()
def decode_single_page(reader_oracle: RopeAdapter, copy_reader: RopeAdapter | None,
                       host, q_ids, a_ids, chosen_page: int, n_remote: int, excl_dir: int, device):
    """Greedy 4-token decode on ONLY {Page 0 sink, single chosen_page, Local Window}."""
    if copy_reader is None:
        forced = torch.tensor([[chosen_page]], dtype=torch.long, device=device)
        ids = runner._ids(q_ids, device)
        kv, gen = None, []
        for _ in a_ids:
            out = reader_oracle(host, ids, online_kv=kv, logits_to_keep=1,
                                oracle_pages=forced, excluded_pages=(excl_dir,))
            tid = int(out.logits[0, -1].argmax().item())
            gen.append(tid)
            kv = out.online_kv
            ids = torch.tensor([[tid]], dtype=torch.long, device=device)
        return tuple(gen)
    # Copy reader: exclude all remote pages [1..n_remote-1] except chosen_page (and always exclude excl_dir!)
    excl = tuple(pg for pg in range(1, n_remote) if pg != chosen_page or pg == excl_dir)
    ids = runner._ids(q_ids, device)
    kv, gen = None, []
    for _ in a_ids:
        out = copy_reader(host, ids, online_kv=kv, logits_to_keep=1, excluded_pages=excl)
        tid = int(out.logits[0, -1].argmax().item())
        gen.append(tid)
        kv = out.online_kv
        ids = torch.tensor([[tid]], dtype=torch.long, device=device)
    return tuple(gen)


def eval_router(model, reader_oracle: RopeAdapter, copy_reader: RopeAdapter | None,
                router: p4.NoPEPageRouter, tok, opts, seq_len: int, n_pairs: int, eval_gen: bool = True):
    device = model.device
    page_size = opts["page_size"]
    local_window = opts["local_window"]
    writer_layer = reader_oracle.writer_layer
    router.eval()

    route_pair, route_ctrl, route_rev, route_unrel, route_zero, route_swap, route_redir = ([] for _ in range(7))
    fgen_pair, fgen_unrel, fgen_rebind = [], [], []
    cgen_pair, cgen_ctrl, cgen_rev, cgen_zero, cgen_swap, cgen_redir, cgen_unrel, cgen_rebind = ([] for _ in range(8))
    dMs, a_conf, a_rej, a_init, a_fill = [], [], [], [], []

    with torch.no_grad():
        for i in range(n_pairs):
            pair = bench.make_pair(tok, seq_len, "dev", 79, page_size=page_size,
                                   local_window=local_window, index=i)
            host, left_h12, right_h12 = reader_oracle.prefill_evicted_pair(pair, tok)
            arch_addr = router.encode_archive_addresses(host.writer_hidden)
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

            r_h, r_z, r_s, r_u = [], [], [], []
            fg_h, fg_u = [], []
            cg_h, cg_z, cg_s, cg_u = [], [], [], []
            for side, (w, M) in enumerate(zip(worlds, Ms)):
                other_w = worlds[1 - side]
                remote = max(0, len(w.prefix_ids) - local_window)
                n_remote = (remote + page_size - 1) // page_size
                qh = p4.encode_question_h12(model, writer_layer, w.question_ids, device)
                uqh = p4.encode_question_h12(model, writer_layer, w.unrelated_question_ids, device)
                p_nat = int(router.score_pages(qh, M, arch_addr, page_size, n_remote, w.directive_page).argmax(-1).item())
                p_zer = int(router.score_pages(qh, M, arch_addr, page_size, n_remote, w.directive_page, zero_state=True).argmax(-1).item())
                p_swp = int(router.score_pages(qh, Ms[1 - side], arch_addr, page_size, n_remote, w.directive_page).argmax(-1).item())
                p_unr = int(router.score_pages(uqh, M, arch_addr, page_size, n_remote, w.directive_page).argmax(-1).item())
                r_h.append(p_nat == w.gold_page); r_z.append(p_zer == w.gold_page)
                r_s.append(p_swp == w.gold_page); r_u.append(p_unr == w.unrelated_gold_page)
                route_redir.append(p_swp == other_w.gold_page)

                if eval_gen:
                    ans = tuple(w.answer_ids)
                    other_ans = tuple(other_w.answer_ids)
                    uans = tuple(w.unrelated_answer_ids)
                    fg_h.append(decode_single_page(reader_oracle, None, host, w.question_ids, ans, p_nat, n_remote, w.directive_page, device) == ans)
                    fg_u.append(decode_single_page(reader_oracle, None, host, w.unrelated_question_ids, uans, p_unr, n_remote, w.directive_page, device) == uans)
                    if copy_reader is not None:
                        gn = decode_single_page(reader_oracle, copy_reader, host, w.question_ids, ans, p_nat, n_remote, w.directive_page, device)
                        gz = decode_single_page(reader_oracle, copy_reader, host, w.question_ids, ans, p_zer, n_remote, w.directive_page, device)
                        gs = decode_single_page(reader_oracle, copy_reader, host, w.question_ids, ans, p_swp, n_remote, w.directive_page, device)
                        gu = decode_single_page(reader_oracle, copy_reader, host, w.unrelated_question_ids, uans, p_unr, n_remote, w.directive_page, device)
                        cg_h.append(gn == ans); cg_z.append(gz == ans); cg_s.append(gs == ans); cg_u.append(gu == uans)
                        cgen_redir.append(gs == other_ans)

            route_ctrl.append(r_h[0]); route_rev.append(r_h[1]); route_pair.append(all(r_h))
            route_zero.append(all(r_z)); route_swap.append(all(r_s)); route_unrel.extend(r_u)
            if eval_gen:
                fgen_pair.append(all(fg_h)); fgen_unrel.extend(fg_u)
                if copy_reader is not None:
                    cgen_ctrl.append(cg_h[0]); cgen_rev.append(cg_h[1]); cgen_pair.append(all(cg_h))
                    cgen_zero.append(all(cg_z)); cgen_swap.append(all(cg_s)); cgen_unrel.extend(cg_u)
                # Fresh payload rebinding: brand-new unseen 4-digit codes, exact same frozen M!
                fresh = bench.rebind_archive_payloads(pair, tok, rng_seed=5000 + i)
                f_host, _, _ = reader_oracle.prefill_evicted_pair(fresh, tok)
                f_arch = router.encode_archive_addresses(f_host.writer_hidden)
                fr_ok, cr_ok = [], []
                for fw, M in zip(runner._worlds(fresh), Ms):
                    remote = max(0, len(fw.prefix_ids) - local_window)
                    n_remote = (remote + page_size - 1) // page_size
                    qh = p4.encode_question_h12(model, writer_layer, fw.question_ids, device)
                    p_f = int(router.score_pages(qh, M, f_arch, page_size, n_remote, fw.directive_page).argmax(-1).item())
                    fans = tuple(fw.answer_ids)
                    fr_ok.append(decode_single_page(reader_oracle, None, f_host, fw.question_ids, fans, p_f, n_remote, fw.directive_page, device) == fans)
                    if copy_reader is not None:
                        cr_ok.append(decode_single_page(reader_oracle, copy_reader, f_host, fw.question_ids, fans, p_f, n_remote, fw.directive_page, device) == fans)
                fgen_rebind.append(all(fr_ok))
                if copy_reader is not None:
                    cgen_rebind.append(all(cr_ok))
                del f_host, f_arch
            del host, left_h12, right_h12, arch_addr

    out = dict(
        seq_len=seq_len, n_pairs=n_pairs,
        route_paired=sum(route_pair) / n_pairs,
        route_ctrl=sum(route_ctrl) / n_pairs,
        route_rev=sum(route_rev) / n_pairs,
        route_zero=sum(route_zero) / n_pairs,
        route_swap=sum(route_swap) / n_pairs,
        route_donor_redirect=sum(route_redir) / (2 * n_pairs),
        route_unrelated=sum(route_unrel) / (2 * n_pairs),
        mean_within_pair_dM=sum(dMs) / n_pairs,
        alpha_confirmed=sum(a_conf) / len(a_conf),
        alpha_rejected=sum(a_rej) / len(a_rej),
        alpha_init_page=sum(a_init) / len(a_init),
        alpha_post_filler=sum(a_fill) / len(a_fill),
    )
    if eval_gen:
        out.update(
            frozen_gen_paired=sum(fgen_pair) / n_pairs,
            frozen_gen_unrelated=sum(fgen_unrel) / (2 * n_pairs),
            frozen_gen_fresh_rebind=sum(fgen_rebind) / n_pairs,
        )
        if copy_reader is not None:
            out.update(
                copy_gen_paired=sum(cgen_pair) / n_pairs,
                copy_gen_ctrl=sum(cgen_ctrl) / n_pairs,
                copy_gen_rev=sum(cgen_rev) / n_pairs,
                copy_gen_zero=sum(cgen_zero) / n_pairs,
                copy_gen_swap=sum(cgen_swap) / n_pairs,
                copy_gen_donor_redirect=sum(cgen_redir) / (2 * n_pairs),
                copy_gen_unrelated=sum(cgen_unrel) / (2 * n_pairs),
                copy_gen_fresh_rebind=sum(cgen_rebind) / n_pairs,
            )
    return out


def run_mode(model, reader_oracle, copy_reader, tok, opts, mode, projects, vaults, containers, verbs,
             seq_len=4096, steps=600, eval_pairs=32, eval_16k_pairs=16, lr=2e-3, d_state=64,
             lambda_sparse=0.01, gdn_decay_bias=7.5):
    device = model.device
    torch.manual_seed(79)
    router = p4.NoPEPageRouter(model.config.hidden_size, d_state=d_state, mode=mode,
                               chunk_size=64, init_bias=-4.5).to(device=device, dtype=torch.float32)
    if mode == "gdn":
        with torch.no_grad():
            router.decay_bias.fill_(gdn_decay_bias)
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
            pair = make_broad_train_pair(tok, seq_len, 79, step * 2 + p_idx, opts, projects, vaults, containers, verbs)
            host, left_h12, right_h12 = reader_oracle.prefill_evicted_pair(pair, tok)
            arch_addr = router.encode_archive_addresses(host.writer_hidden)
            pair_loss = None
            for w, w_h12 in zip(runner._worlds(pair), (left_h12, right_h12)):
                M, alphas = router.build_state(w_h12)
                remote = max(0, len(w.prefix_ids) - local_window)
                n_remote = (remote + page_size - 1) // page_size
                for q_ids, gp, wt in (
                    (w.question_ids, w.gold_page, 0.50),
                    (w.unrelated_question_ids, w.unrelated_gold_page, 0.50),
                ):
                    q_h12 = p4.encode_question_h12(model, writer_layer, q_ids, device)
                    logits = router.score_pages(q_h12, M, arch_addr, page_size, n_remote, w.directive_page)
                    ce = F.cross_entropy(logits, torch.tensor([gp], dtype=torch.long, device=device))
                    term = wt * ce + (lambda_sparse * alphas.mean() if mode != "static" else 0.0)
                    pair_loss = term if pair_loss is None else (pair_loss + term)
                    step_loss += (wt * ce.item()) / 4.0
            (pair_loss / 4.0).backward()
            del host, left_h12, right_h12, arch_addr, pair_loss
        torch.nn.utils.clip_grad_norm_(router.parameters(), 1.0)
        opt.step()
        if step in (0, 99, 199, 399, steps - 1):
            losses.append((step + 1, round(step_loss, 4)))

    ev4 = eval_router(model, reader_oracle, copy_reader, router, tok, opts, seq_len, eval_pairs, eval_gen=True)
    ev16 = None
    if eval_16k_pairs > 0 and seq_len == 4096:
        ev16 = eval_router(model, reader_oracle, copy_reader, router, tok, opts, 16384, eval_16k_pairs, eval_gen=True)
    return dict(
        mode=mode, d_state=d_state, steps=steps, gdn_decay_bias=gdn_decay_bias if mode == "gdn" else None,
        losses=losses, eval_4k=ev4, eval_16k_zeroshot=ev16,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=MODEL)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--copy-steps", type=int, default=60)
    ap.add_argument("--eval-pairs", type=int, default=32)
    ap.add_argument("--eval-16k-pairs", type=int, default=16)
    ap.add_argument("--modes", default="remapkv_wy,gdn,static")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.time()
    dtype = torch.float32 if args.model_path == "tiny" else torch.bfloat16
    dev = "cpu" if args.model_path == "tiny" else "cuda"
    model, tok, opts = runner._load(args.model_path, dev, dtype)
    if args.model_path != "tiny":
        opts = dict(opts, local_window=512)
        projects, vaults, containers, verbs = build_broad_train_pools(tok)
    else:
        projects = bench._SPLITS["train"][0].split()
        vaults = bench._VAULTS["train"]
        containers = ["Cabinet"]
        verbs = bench._VERBS["train"]
    print(f"Train pools: projects={len(projects)}, vaults={len(vaults)}, containers={len(containers)}, verbs={len(verbs)}", flush=True)
    reader_oracle = RopeAdapter(model, "oracle_evidence", **opts).eval()
    t_c = time.time()
    copy_reader, copy_losses = train_shared_copy_reader(
        model, tok, opts, projects, vaults, containers, verbs, seq_len=args.seq_len, steps=args.copy_steps
    )
    print(f"[Shared Copy Q-LoRA] {time.time()-t_c:.1f}s losses={copy_losses}", flush=True)

    res = {
        "train_pools": dict(projects=len(projects), vaults=len(vaults), containers=len(containers), verbs=len(verbs)),
        "copy_reader_losses": copy_losses,
    }
    for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
        t1 = time.time()
        r = run_mode(model, reader_oracle, copy_reader, tok, opts, mode, projects, vaults, containers, verbs,
                     seq_len=args.seq_len, steps=args.steps, eval_pairs=args.eval_pairs,
                     eval_16k_pairs=args.eval_16k_pairs)
        r["sec"] = round(time.time() - t1, 1)
        res[mode] = r
        e4 = r["eval_4k"]
        print(f"[{mode} 4K] {r['sec']}s  route={e4['route_paired']:.3f} (c={e4['route_ctrl']:.3f}/r={e4['route_rev']:.3f}/u={e4['route_unrelated']:.3f}/redir={e4['route_donor_redirect']:.3f})  "
              f"copy_gen={e4['copy_gen_paired']:.3f} (rebind={e4['copy_gen_fresh_rebind']:.3f}/zero={e4['copy_gen_zero']:.3f}/swap={e4['copy_gen_swap']:.3f}/redir={e4['copy_gen_donor_redirect']:.3f}/unrel={e4['copy_gen_unrelated']:.3f})  "
              f"frozen_gen={e4['frozen_gen_paired']:.3f}", flush=True)
        if r["eval_16k_zeroshot"]:
            e16 = r["eval_16k_zeroshot"]
            print(f"[{mode} 16K-ZS] route={e16['route_paired']:.3f} (c={e16['route_ctrl']:.3f}/r={e16['route_rev']:.3f}/u={e16['route_unrelated']:.3f})  "
                  f"copy_gen={e16['copy_gen_paired']:.3f} (rebind={e16['copy_gen_fresh_rebind']:.3f}/unrel={e16['copy_gen_unrelated']:.3f})", flush=True)

    res["wall_sec"] = round(time.time() - t0, 1)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print("DONE wall_sec=", res["wall_sec"], flush=True)


if __name__ == "__main__":
    main()
