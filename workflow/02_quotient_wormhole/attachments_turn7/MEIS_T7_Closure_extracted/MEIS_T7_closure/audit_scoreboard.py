"""Reconstruct unique integer counts from the rounded T7 R3 scoreboard. No torch needed."""
from decimal import Decimal
import re, sys, json, statistics
from pathlib import Path

def count(raw,n):
    x=Decimal(raw.strip().replace('%','').split(' ')[0])
    candidates=[a for a in range(-n,n+1) if abs(Decimal(100*a)/n-x)<=Decimal('.005')]
    if len(candidates)!=1:
        raise ValueError((raw,n,candidates))
    return candidates[0]

def audit(p):
    rows=[]
    for line in p.read_text().splitlines():
        if not re.match(r'^\| .s30[1-5]. \|',line): continue
        cells=[s.strip() for s in line.split('|')[1:-1]]
        assert len(cells)==13
        seed=int(cells[0].strip('`s'))
        ph=cells[12]
        h,f,n,d=map(int,ph.split('(')[1][:-1].split('/'))
        rec=dict(seed=seed,**{name:count(col,3072) if col!='—' else None
              for col,name in zip(cells[1:12],['P4','O4','S4','V4','flat4','P','O','S','V','flat','dq'])},
              physical_net=count(ph,768),hop_queries=h,flips=f,no_hop_flips=n,df_flips=d)
        rows.append(rec)
    assert [r['seed'] for r in rows]==list(range(301,306))
    counts={}
    for label,func in {
        'P_minus_OFF4':lambda r:r['P4']-r['O4'],
        'P_minus_sham4':lambda r:r['P4']-r['S4'],
        'OFF_minus_vanilla4':lambda r:r['O4']-r['V4'],
        'P_minus_OFF16':lambda r:r['P']-r['O'],
        'P_minus_sham16':lambda r:r['P']-r['S'],
        'OFF_minus_vanilla16':lambda r:r['O']-r['V'],
        'sham_minus_OFF16':lambda r:r['S']-r['O'],
        'q_drop16':lambda r:r['dq'],
        'qoff_minus_OFF16':lambda r:r['P']-r['dq']-r['O']}.items():
        v=[func(r) for r in rows[:3]]
        counts[label]=dict(net_counts=v,mean_pp=100*statistics.mean(v)/3072,sd_pp=100*statistics.stdev(v)/3072)
    total={k:sum(r[k] for r in rows) for k in ['physical_net','hop_queries','flips','df_flips','no_hop_flips']}
    total['DF_denominator']=256*5
    total['BE_denominator']=512*5
    total['BE_min_net']=total['physical_net']-total['df_flips']
    total['BE_min_net_pp']=100*total['BE_min_net']/total['BE_denominator']
    total['conditional_two_sided_sign_p_if_all_positive']=2/2**len(rows)
    prefix=count('94.88%',2304)
    tail=sum(r['O'] for r in rows[:3])-prefix
    return dict(source=p.name,unit='correct first-slot query responses, 24 per scene pair',
                caution='Reconstruction from the rounded scoreboard, conditional on this sampler and stable OFF replay. The seed sign reference assumes independent balanced signs.',
                rows=rows,matched_3=counts,prefix_5_16K=total,
                OFF_3_16K=dict(prefix_correct=prefix,prefix_n=2304,implied_tail_correct=tail,tail_n=6912,tail_pct=100*tail/6912))
if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
