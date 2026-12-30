#!/usr/bin/env python3
import glob
import json
import math
from collections import defaultdict

def ms(vals):
    n = len(vals)
    m = sum(vals) / n
    if n < 2:
        return m, 0.0
    return m, math.sqrt(sum((x - m) ** 2 for x in vals) / (n - 1))

root = "/home/erzhu419/mine_code/MEIS"

for label, subdir in (("R6v4_opt1 (route_warmup=150)", "R6v4_opt1"), ("R6v4_confirm (no warmup)", "R6v4_confirm")):
    paths = sorted(glob.glob(f"{root}/hegelkv/runs/wave5/{subdir}/*/result.json"))
    print(f"\n========== {label}: {len(paths)} JSONs ==========")
    g = defaultdict(list)
    for p in paths:
        d = json.load(open(p))
        arm = p.split('/')[-2].rsplit('_s', 1)[0]
        g[arm].append((p.split('/')[-2], d))
    for L in ('4096', '16384'):
        print(f"\n--- L={L} ---")
        print(f"{'arm':18s} {'n':>2s} {'paired_acc':>14s} {'switch':>13s} {'reaff':>7s} {'revise':>7s} {'unrel':>7s} {'copy':>7s} {'exact':>7s} {'j_rt':>6s} {'hop':>6s} {'margin':>8s} {'lat_ms':>7s}")
        for arm in ('b0_flat', 'b1_symtree', 'm4_vanilla', 'm2_hegel_edgesoff', 'm2_hegel', 'm4_hegel', 'm4_hegel_eucl'):
            items = g.get(arm, [])
            if not items:
                continue
            ev = [d['eval_results'][L] for _, d in items]
            pa, pas = ms([m['paired_route_acc'] for m in ev])
            sw, sws = ms([m['paired_switch_rate'] for m in ev])
            ra = ms([m['reaffirm_final_acc'] for m in ev])[0]
            rv = ms([m['revise_final_acc'] for m in ev])[0]
            un = ms([m['unrelated_ctrl_acc'] for m in ev])[0]
            cp = ms([m['copy_route_acc'] for m in ev])[0]
            ex = ms([m['route_exact_acc'] for m in ev])[0]
            jr = ms([m['joint_route_peak'] for m in ev])[0]
            hp = ms([m['hop_rate'] for m in ev])[0]
            mgs = [m['correct_vs_stale_margin'] for m in ev if m['correct_vs_stale_margin'] is not None]
            mg = f"{ms(mgs)[0]:+7.2f}" if mgs else "   None"
            lt = ms([m['mean_latency_ms'] for m in ev])[0]
            print(
                f"{arm:18s} {len(items):2d} {pa*100:5.2f}±{pas*100:5.2f}% {sw*100:5.2f}±{sws*100:4.2f}% "
                f"{ra*100:6.2f}% {rv*100:6.2f}% {un*100:6.2f}% {cp*100:6.2f}% {ex*100:6.2f}% "
                f"{jr:6.1f} {hp:6.3f} {mg:>8s} {lt:7.2f}"
            )
    if subdir == "R6v4_opt1":
        print("\n--- R6v4_opt1 per-seed breakdown ---")
        for arm in ('b0_flat', 'b1_symtree', 'm4_vanilla', 'm2_hegel_edgesoff', 'm4_hegel'):
            for name, d in sorted(g.get(arm, [])):
                m4, m16 = d['eval_results']['4096'], d['eval_results']['16384']
                print(
                    f"  {name:22s} 4K={m4['paired_route_acc']*100:6.2f}% 16K={m16['paired_route_acc']*100:6.2f}% "
                    f"sw16={m16['paired_switch_rate']*100:5.1f}% unrel16={m16['unrelated_ctrl_acc']*100:5.1f}% "
                    f"copy16={m16['copy_route_acc']*100:5.1f}% aux_ce={d.get('last_aux_ce', -1):.4f} "
                    f"alpha={d.get('mean_alpha_live', -1):.4f} hop16={m16['hop_rate']:.3f} j16={m16['joint_route_peak']:.0f} "
                    f"sec={d['train_sec']+d['eval_sec']:.0f}s"
                )
