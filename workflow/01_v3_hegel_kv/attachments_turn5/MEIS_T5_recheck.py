#!/usr/bin/env python3
"""Python 3.10+, stdlib. Recompute KU paired comparisons at 082c148.
From MEIS root: python MEIS_T5_recheck.py workflow/01_v3_hegel_kv
Optional: --r6-dir hegelkv/runs/sota_bench --arm b1_symtree
Read four pinned KU JSONs. Optionally check forced-page parity from archived R6 predictions.
No answer text is printed. Matching rows alone cannot establish backend or token-input identity.
"""
from pathlib import Path
import json, statistics as st, random, argparse, math, hashlib

S, F = "ans_substr_num", "token_f1"
L, D = "oracle_latest_span_d2", "oracle_latest_session_d2"
B, E = "oracle_both_spans", "oracle_evict_earlier_from_full"


def mcnemar(w, l):
    n = w+l
    return min(1., 2*sum(math.comb(n,k) for k in range(min(w,l)+1))/2**n)


def interval(delta, reps=10000):
    rng = random.Random(41028)
    n = len(delta)
    est = sorted(sum(rng.choices(delta,k=n))/n for _ in range(reps))
    return [est[int(.025*reps)],est[int(.975*reps)-1]]


def diff(pairs):
    w = l = change = first_win = first_loss = 0
    for x,y in pairs:
        win = int(y[S])-int(x[S])
        changed = x["token_ids"][:1]!=y["token_ids"][:1]
        change += changed
        w += (win>0)
        l += (win<0)
        first_win += (win>0 and changed)
        first_loss += (win<0 and changed)
    f = [y[F]-x[F] for x,y in pairs]
    return dict(n=len(pairs),fix=w,regress=l,delta_subnum=(w-l)/len(pairs),
                exact_two_sided=mcnemar(w,l),first_token_changed=change,
                fixes_with_first_token_change=first_win,losses_with_first_token_change=first_loss,
                delta_f1=st.mean(f),bootstrap95_f1=interval(f))


def load(root, kl, version):
    path = root/f"lme_oracle_ceiling{version}_{kl}k.json"
    raw = path.read_bytes()
    d = json.loads(raw)
    rs = {x["question_id"]:x for x in d["records"]}
    if len(rs)!=len(d["records"]) or len(rs)!=d["n_items"] or d["seq_len"]!=kl*1024:
        raise ValueError("missing/duplicate IDs or unexpected length")
    meta = dict(sha256=hashlib.sha256(raw).hexdigest(),recorded_commit=d.get("commit_sha"),
                elapsed_s=d["elapsed_sec"])
    return rs,meta


def report(root):
    out = {}
    all_v2 = []
    for kl in (8,16):
        a,a_meta = load(root,kl,"")
        b,b_meta = load(root,kl,"_v2")
        if set(a)!=set(b) or len(a)!={8:75,16:78}[kl]:
            raise ValueError("versions use different cohorts")
        rs = []
        for k in sorted(a):
            for m in ("gold_answer","prefix_len","n_remote","n_latest_pages","n_earlier_pages"):
                if a[k][m]!=b[k][m]:
                    raise ValueError("mismatched record field "+m)
            rs.append({**a[k],**b[k]})
        all_v2.append(b)
        arms = [c for c,v in rs[0].items() if isinstance(v,dict) and S in v]
        summary = {}
        for c in arms:
            vals = [z[c] for z in rs]
            summary[c] = dict(subnum_hits=sum(v[S] for v in vals),
                              mean_generated_ids=st.mean(len(v["token_ids"]) for v in vals),
                              **{m:st.mean(v[m] for v in vals)
                                 for m in ("ans_substr",S,F,"token_recall")})
        size = {}
        for nm in ("n_latest_pages","n_earlier_pages","n_latest_session_pages","both"):
            counts = [x[nm] if nm!="both" else len(set(x["latest_remote_pages"])|
                      set(x["earlier_remote_pages"])) for x in rs]
            size[nm] = dict(min=min(counts),median=st.median(counts),max=max(counts),
                            mean=st.mean(counts),above_K16=sum(v>16 for v in counts))
        pairs = [(L,D),("oracle_latest_span",B),("oracle_latest_span",L),(E,D),(D,B)]
        out[str(kl)+"K"] = dict(v1=a_meta,v2=b_meta,n=len(rs),sizes=size,arms=summary,
              contrasts={f"{right} minus {left}":diff([(r[left],r[right]) for r in rs])
                         for left,right in pairs})
        cap = [r for r in rs if len(set(r["latest_remote_pages"]) | set(r["earlier_remote_pages"]))<=16]
        out[str(kl)+"K"]["both_minus_latest_both_fit_16"] = diff([(r["oracle_latest_span"],r[B]) for r in cap])
        out[str(kl)+"K"]["both_only_wins_and_session_only_wins"] = [
            sum(r[B][S] and not r[D][S] for r in rs),
            sum(r[D][S] and not r[B][S] for r in rs)]
    comp8,comp16 = all_v2
    ids = sorted(set(comp8)&set(comp16))
    out["common_id_count"] = len(ids)
    out["common_ids_session_minus_span"] = {size:diff([(z[i][L],z[i][D]) for i in ids])
                                      for size,z in (("8K",comp8),("16K",comp16))}
    out["notes"] = ["Exploratory. Intervals resample whole question IDs within a contrast.",
                    "First-token differences are associations, not estimates of mediation.",
                    "The four files do not contain unchanged Full KV or SnapKV predictions."]
    return out


def parity(root, arm, cohort, length):
    def load_rows(p):
        rows = [json.loads(r) for r in p.read_text().splitlines() if r.strip()]
        out = {(r["pair_id"], r["world"]):r for r in rows}
        if len(rows)!=128 or set(out)!={(i,j) for i in range(64) for j in range(2)}:
            raise ValueError(f"wrong pair IDs or duplicate rows in {p}")
        return out
    oracle = load_rows(root/cohort/f"L{length}"/"core"/"oracle_k1_preds.jsonl")
    results=[]
    for seed in (1,2,3):
        cur = load_rows(root/"meis_eval"/f"{arm}_s{seed}"/f"{cohort}_L{length}_preds.jsonl")
        for key in oracle:
            if any(oracle[key][m]!=cur[key][m] for m in
                   ("gold_answer","stale_answer","gold_page","stale_page","excluded_pages")):
                raise ValueError(f"pair alignment error at {key}")
            if bool(cur[key]["meis_route_correct"])!=(cur[key]["meis_routed_page"]==cur[key]["gold_page"]):
                raise ValueError(f"wrong saved route flag at {key}")
        def paired(rs, field):
            return {i for i in range(64) if all(rs[i,w][field] for w in (0,1))}
        g = paired(cur,"exact_4digit")
        o = paired(oracle,"exact_4digit")
        h = paired(cur,"meis_route_correct")
        same = [k for k,v in cur.items() if oracle[k]["forced_pages"]==v["forced_pages"]]
        changed = [k for k in same if cur[k]["token_ids"]!=oracle[k]["token_ids"]]
        mismatched = [k for k in same if cur[k]["exact_4digit"]!=oracle[k]["exact_4digit"]]
        results.append(dict(fit_seed=seed,oracle_gen=len(o),meis_gen=len(g),
            paired_route_hits=len(h),bound_excess=max(0,abs(len(g)-len(o))-(64-len(h))),
            paired_correct_route_outcome_changes=sorted((o^g)&h),
            same_forced_page_worlds=len(same),token_mismatch_worlds=changed,
            code_score_mismatch_worlds=mismatched))
    return results


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path,nargs="?",default=Path("workflow/01_v3_hegel_kv"))
    p.add_argument("--r6-dir", type=Path)
    p.add_argument("--arm", choices=("b1_symtree","b0_flat","m4_vanilla","m4_hegel"), default="b1_symtree")
    p.add_argument("--r6-only",action="store_true")
    args=p.parse_args()
    if args.r6_only and not args.r6_dir:
        p.error("--r6-only needs --r6-dir")
    res = {} if args.r6_only else report(args.folder)
    if args.r6_dir:
        res[args.arm] = {f"{c}_{l}": parity(args.r6_dir,args.arm,c,l)
                          for c in ("r6_retained","r6_evicted") for l in (4096,16384)}
    print(json.dumps(res,indent=2,allow_nan=False))
