#!/usr/bin/env python3
"""CPU sensitivity audit for MEIS Wave 3 retained-R6 IDF routing.

From MEIS commit 2c5d2fd, run with --tiny for a generator-only smoke test,
or --tokenizer /local/Qwen2.5-3B-Instruct --pairs 16 --length 16384
--result /path/to/t7_34_serving_3b_r6_retained_idf/result.json for a trace join.
No model weights. No reader accuracy inference from counterfactual routes.
The CPU scorer uses exact real-valued IDF logic with float64 accumulation.
Any differences from stored GPU top-K sets are counted, never silently ignored.
Generator positions are used to produce interventions and score routes only.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import struct
import sys


def digest(ids):
    return hashlib.sha256(struct.pack('<Q',len(ids)) + struct.pack(f'<{len(ids)}q',*ids)).hexdigest()


def route(ids, q):
    pages = [set(ids[j:j+64]) & q for j in range(0, len(ids), 64)]
    df = Counter(t for page in pages for t in page)
    w = {t: 1 + math.log((1 + len(pages))/(1 + f)) for t,f in df.items()}
    def score(j):
        return -math.fsum(w[t] for t in pages[j])
    # Stable descending weight. The query denominator is constant across pages.
    return frozenset(sorted(range(1,(len(ids)-512)//64), key=score)[:16])


def replace(ids, positions, codes):
    out = list(ids)
    for j,c in zip(positions,codes):
        assert len(c) == 4
        out[j:j+4] = c
    return out


def load_rows(args):
    if not args.result:
        return {}
    data = json.loads(args.result.read_text())
    if data['config']['serving_router'] != 'idf_lexical':
        raise ValueError('Supply the IDF lexical serving result only')
    match = {}
    for r in data['rows']:
        if (r['suite'] != 'r6_retained' or r['length'] != args.length or r.get('control')
            or r['branch'] not in ('raw_archive','retrieved_text_contiguous_prefill')):
            continue
        if r['status'] != 'ok':
            raise ValueError('Non-ok row, cannot make complete paired comparison')
        key = (r['pair_id'],r['world'],r['branch'])
        if key in match:
            raise ValueError('Duplicate row')
        match[key] = r
    if len(match) != 4*args.pairs:
        raise ValueError('Check length, pair count, and that both Gsafe and D were run')
    return match


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path.cwd())
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--tiny',action='store_true')
    g.add_argument('--tokenizer',type=Path)
    p.add_argument('--result',type=Path)
    p.add_argument('--pairs',type=int,default=16)
    p.add_argument('--length',type=int,choices=[16384,65536,131072,262144],default=16384)
    p.add_argument('--seed',type=int,default=401)
    a = p.parse_args()
    if a.pairs <= 0 or (a.result and a.tiny):
        p.error('Use positive --pairs and a real tokenizer for --result')
    spec = importlib.util.spec_from_file_location('meis_r6_fixture',a.repo/'remapkv/regime2/stage0a_benchmark.py')
    b = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = b
    spec.loader.exec_module(b)
    if a.tiny:
        tok = b.TinyTokenizer()
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(a.tokenizer),local_files_only=True,trust_remote_code=False)
    four = set(b._encode(tok,'4'))
    assert len(four) == 1
    saved = load_rows(a)
    seed = random.Random(f'v3/r6/test/{a.seed}/{a.length}').getrandbits(63)
    arms = defaultdict(Counter)
    trace = Counter()
    for i in range(a.pairs):
        pair = b.make_pair(tok,a.length,'test',seed,index=i,page_size=64,local_window=512)
        pp = pair.payload_positions
        assert len(pp)==len({j//64 for j in pp})==32
        codes = [pair.control_doc.prefix_ids[j:j+4] for j in pp]
        shuffled = codes.copy()
        random.Random(f'W4/{a.seed}/{a.length}/{i}').shuffle(shuffled)
        flags = {j//64: bool(set(c)&four) for j,c in zip(pp,codes)}
        pair_routes = defaultdict(list)
        passed = [[],[]]
        for world, doc in enumerate((pair.control_doc,pair.revision_doc)):
            body = tok.decode(list(doc.question_ids)).partition('<|im_end|>')[0].removesuffix(' Code: ')
            qids = b._encode(tok,f'\n\nQuestion: {body}\nAnswer: ')
            q = set(qids)
            ids = doc.prefix_ids
            perm = replace(ids,pp,shuffled)
            masked = replace(ids,pp,[pair.mask_ids]*len(pp))
            assert masked == replace(perm,pp,[pair.mask_ids]*len(pp))
            if saved:
                rows = [saved[i,world,k] for k in ('raw_archive','retrieved_text_contiguous_prefill')]
                for k,r in enumerate(rows):
                    if (r['prefix_hash'],r['question_hash']) != (digest(ids),digest(qids)):
                        raise ValueError(f'Input mismatch at pair {i}, world {world}')
                    passed[k].append(int(r['exact_4digit']))
                for key in ('route_hash','survivor_hash','forced_pages'):
                    trace[key+'_mismatches'] += rows[0][key] != rows[1][key]
                trace['G_wins_world'] += passed[0][-1] > passed[1][-1]
                trace['D_wins_world'] += passed[0][-1] < passed[1][-1]
            for name,view in [('original',q),('drop_query_4',q-four),('mask_every_code',q)]:
                chosen = route(masked if name=='mask_every_code' else ids,view)
                other = route(masked if name=='mask_every_code' else perm,view)
                cnt = arms[name]
                cnt['route_changes_under_permutation'] += chosen != other
                cnt['replaced_slots'] += len(chosen-other)
                cnt['active'] += doc.gold_page in chosen
                cnt['directive'] += doc.directive_page in chosen
                cnt['joint'] += {doc.gold_page,doc.directive_page} <= chosen
                cnt['active_and_stale'] += {doc.gold_page,doc.stale_page} <= chosen
                for page,has4 in flags.items():
                    key = 'with4' if has4 else 'without4'
                    cnt['records_'+key] += 1
                    cnt['selected_'+key] += page in chosen
                pair_routes[name].append(chosen)
                if saved and name=='original':
                    trace['cpu_vs_saved_G_page_set_mismatches'] += set(rows[0]['forced_pages'])!=chosen
            if saved:
                rset = set(rows[0]['forced_pages'])
                trace['G_active'] += doc.gold_page in rset
                trace['G_joint'] += {doc.gold_page,doc.directive_page} <= rset
        for name,(c,r) in pair_routes.items():
            arms[name]['same_pages_both_worlds'] += c==r
            arms[name]['both_joint_pairs'] += all({doc.directive_page,doc.gold_page} <= pages
                for doc,pages in zip((pair.control_doc,pair.revision_doc),(c,r)))
        if saved:
            g,d = map(all,passed)
            trace['G_both'] += g
            trace['D_both'] += d
            trace['G_wins_pair'] += g and not d
            trace['D_wins_pair'] += d and not g
    for cnt in arms.values():
        for key in ['with4','without4']:
            n = cnt['records_'+key]
            cnt['p_selected_'+key] = cnt['selected_'+key]/n if n else None
    print(json.dumps(dict(tokenizer='Tiny smoke only' if a.tiny else a.tokenizer.name,
          seed=a.seed,length=a.length,pairs=a.pairs,worlds=2*a.pairs,K=16,arms=arms,
          saved_trace_checks=trace if saved else None),indent=2))


if __name__ == '__main__':
    main()

