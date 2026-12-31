#!/usr/bin/env python3
"""Read-only MEIS W4 diagnostics. No model, network, or third-party modules.

python MEIS_v4_W5_readback.py 02_wave4_final_scoreboard.md
python MEIS_v4_W5_readback.py pa_conf_nl16k_1p5b_new/result.json [pa_conf_nl16k_1p5b_legacy/result.json]

The second mode joins W4 run_path_a.py NoLiMa exports from ONE panel.
Pass the matched legacy file only if desired. Any mismatch is fatal.
This measures oracle supports after the fact. It never predicts answers or pages.
"""
import argparse
import collections
import itertools
import json
import math
import re
from pathlib import Path

A3, A4, N4, A7, SN = 'A3_bm25','A4_bge','A4_bge_nohalo','A7_assoc_expand','legacy_snapkv'
H, P, F, Y = 'hit@16','hit@64','full_needle_coverage@16','contains_ci'


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def parse_md(path):
    lines = path.read_text(encoding='utf-8').splitlines()
    groups, b3, checks = collections.defaultdict(dict), collections.defaultdict(dict), collections.Counter()
    section = ''
    for line in lines:
        if line.startswith('## '):
            section = line[3:]
        if not line.startswith('| '):
            continue
        cols = [p.strip() for p in line.strip('|').split('|')]
        if len(cols) == 7 and cols[-1] in ('FAIL','HOLD','PASS'):
            checks[section+' / '+cols[-1]] += 1
        if section != 'Cohorts' or len(cols) != 3:
            continue
        meta, status, txt = cols
        cfg = dict(re.findall(r'(\w+)=(\S+)',meta))
        arm = cfg.get('arm')
        if not arm:
            continue
        frac = {k:(int(a),int(b)) for k,a,b in re.findall(r'(\S+?)=[\d.eE+-]+ \((\d+)/(\d+)\)',txt)}
        if cfg.get('suite')=='nolima' and 'stage' in cfg and H in frac:
            key = ' '.join(cfg[k].split('/')[-1] for k in ('model','dtype','length','stage','reader_layout','seed'))
            require(arm not in groups[key], 'Duplicate arm for '+key)
            groups[key][arm] = frac
        if arm=='B3_public_binding':
            key = ' '.join(cfg[k] for k in ('suite','length','num_records','seed'))
            require(cfg['k'] not in b3[key], 'Duplicate K for '+key)
            b3[key][cfg['k']] = (frac, float(re.search(r'ingest_ms=([\d.]+)',txt)[1]))
    issues = [line for line in lines if line.startswith('- ') and 'result.json[' in line]
    expected = collections.Counter()
    for line in issues:
        m = re.search(r'arm=(C|Y) length=65536 cohort_id=r6_retained/65536/(\d+) unsupported_pos_limit',line)
        require(m is not None,'Unexpected issue: '+line)
        expected[m.group(1),int(m.group(2))] += 1
    require(expected==collections.Counter(itertools.product(('C','Y'),range(256))), 'Unexpected issue set')
    out = {'gate_counts':dict(checks),'expected_unsupported':len(issues),'NoLiMa':{},'B3':{}}
    for key,arms in sorted(groups.items()):
        if not {A3,A7} <= arms.keys():
            continue
        n = arms[A7][H][1]
        require(all(arms[a][m][1]==n for a in (A3,A7) for m in (H,P)),'Unequal denominators')
        out['NoLiMa'][key] = dict(n=n, A3_A7_switch_upper=min(n,arms[A3][H][0]+arms[A7][H][0]),
             A7_rerank_upper=arms[A7][P][0],
             A3_A7_union64_upper=min(n,arms[A3][P][0]+arms[A7][P][0]),
             min_full_but_wrong={a:max(0,arms[a][F][0]-arms[a][Y][0]) for a in (A4,N4,A7,SN) if a in arms})
    for key,arms in sorted(b3.items()):
        if '1' not in arms:
            continue
        one,ms = arms['1']
        out['B3'][key] = dict(bw1=one['both_world_exact'],median_ingest_ms=ms)
        if '16' in arms:
            many = arms['16'][0]
            a,n = one['both_world_exact']
            b,m = many['both_world_exact']
            require(n==m,'Pair denominators differ')
            x,w = many['exact']
            out['B3'][key].update(bw16=(b,m),net_pair_gain_at_k1=a-b,
                active_plus_directive=many['active_and_directive_hit'],
                wrong_worlds_at_k16=w-x,stale_copies_at_k16=many['stale_copy_rate'][0])
    require(out['NoLiMa'] and out['B3'],'Expected W4 final scoreboard cohort names')
    live = [v for k,v in out['B3'].items() if 'retained' in k and 'bw16' in v]
    out['retained_descriptive_only'] = dict(cells=len(live),
        pairs=sum(v['bw1'][1] for v in live),
        k1_bw=sum(v['bw1'][0] for v in live),
        k16_bw=sum(v['bw16'][0] for v in live),
        k16_active_plus_directive=sum(v['active_plus_directive'][0] for v in live),
        k16_wrong=sum(v['wrong_worlds_at_k16'] for v in live),
        k16_stale=sum(v['stale_copies_at_k16'] for v in live))
    return out


def join(paths):
    data = {}
    signature = None
    for path in paths:
        run = json.loads(path.read_text(encoding='utf-8'))
        require(run.get('path')=='A' and run.get('suite')=='nolima','Expected Path A NoLiMa result')
        require(run.get('top_k')==16 and run.get('pool_k')==64,'Expected K16 and pool64')
        require(run.get('rows') and run.get('loaded_items') and not run.get('skip_reader'),'Need scored rows')
        keys=('model_path','dtype','seed','tokenizer_digest','reader_layout','stage','split','eval_lens','cohort_hash','loaded_items')
        sig=tuple(run[k] for k in keys)
        require(signature is None or signature==sig, 'Mixed panels or model configurations')
        signature=sig
        for row in run['rows']:
            a=row['arm']
            if a not in (A3,A4,N4,A7,SN,'A8_assoc_shuf','A4_bge_shuf','legacy_quest_hiertree'):
                continue
            require(row['status']=='ok','Non-ok row '+a)
            i=row['item_index']
            require(i not in data.setdefault(a,{}),'Duplicate '+a+' row')
            x=row['metrics']
            require(all(x[m] in (False,True) for m in (H,P,F,Y)),'Missing metric '+a)
            require(not x[H] or x[P], 'Selected page missing from pool for '+a)
            require(sorted(row['ranked_page_ids'])==sorted(row['physical_read_ids']),'Read mismatch')
            data[a][i]=row
    require({A3,A7}<=data.keys(),'Need A3 and A7 from the same run')
    items=set(range(signature[-1]))
    for a,rows in data.items():
        require(set(rows)==items,'Incomplete panel '+a)
        for i,r in rows.items():
            for k in ('prefix_hash','question_hash','exp_id','test_id','depth','book_idx','question_type'):
                require(r[k]==data[A7][i][k], 'Bad join '+a+' '+k)
    def subset(a,m):
        return {i for i in items if data[a][i]['metrics'][m]}
    def fraction(hit,base):
        return [len(hit & base),len(base)]
    out=dict(signature=dict(zip(keys,signature)),arm={},oracle={},paired={})
    for a in data:
        f,y=subset(a,F),subset(a,Y)
        out['arm'][a]={'answer_given_full':fraction(y,f),'answer_given_incomplete':fraction(y,items-f),
                       'full_but_wrong':len(f-y),'hit16':len(subset(a,H)),'hit64':len(subset(a,P))}
    for combo in ((A3,A7),(A4,A7),(N4,A7),(A3,A4,A7)):
        if not set(combo)<=data.keys():
            continue
        key='+'.join(combo)
        out['oracle'][key]={}
        for m in (H,P):
            union=set().union(*(subset(a,m) for a in combo))
            out['oracle'][key][m]=dict(union_hits=len(union),min_new_to_60=max(0,math.ceil(.60*len(items))-len(union)),
              unique_hits={a:len(subset(a,m)-set().union(*(subset(b,m) for b in combo if b!=a))) for a in combo})
    for a,b in ((A7,A4),(A7,SN),(A4,N4),(A7,'A8_assoc_shuf'),(A4,'A4_bge_shuf')):
        if not {a,b}<=data.keys():
            continue
        key=a+' minus '+b
        common=subset(a,F)&subset(b,F)
        ans_a,ans_b=subset(a,Y),subset(b,Y)
        ah,bh=subset(a,H),subset(b,H)
        fam=collections.Counter()
        for i in items:
            name=str(data[a][i]['exp_id']).removesuffix('Inv')
            fam[name]+=int(i in ah)-int(i in bh)
        out['paired'][key]=dict(family_net_hit16=dict(fam),answer_fixes=len(ans_a-ans_b),
          answer_regressions=len(ans_b-ans_a),both_full=len(common),
          answer_fixes_both_full=len(common&(ans_a-ans_b)),answer_regressions_both_full=len(common&(ans_b-ans_a)))
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths',nargs='+',type=Path)
    paths=parser.parse_args().paths
    if paths[0].suffix=='.md':
        require(len(paths)==1,'Pass one scoreboard or a set of same-panel JSONs')
        result=parse_md(paths[0])
    else:
        result=join(paths)
    print(json.dumps(result,indent=2,sort_keys=True))
