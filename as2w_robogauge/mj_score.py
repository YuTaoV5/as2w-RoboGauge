"""AS2W-DR-1 paired reporting. Higher is better, range 0 to 100."""
import argparse
import json
import math
import random
import statistics as st
from pathlib import Path
from mj_matrix import CASES, MUS, VERSION, domain, plan

def score(row):
    if row['tilt_stop']:
        return 0.,False
    case=row['case']
    x,y,_=row['end']
    if case=='down':
        done=row['down_clear']
    elif case in ('angle','up16'):
        done=row['crest']
    elif case=='block6':
        done=row['block_clear']
    elif case=='stop':
        vx,vy,w=row['tail_velocity']
        done=math.hypot(vx,vy)<=.05 and abs(w)<=.10 and x>.5
    else:
        done=x>.7 and row['track_lin']<.75
    tracking=.5/(1+row['track_lin'])+.5/(1+row['track_ang'])
    energy=max(0,min(1,(30-row['power'])/26))
    return 55*done+35*tracking+10*energy,bool(done)

def read(path):
    with Path(path).open(encoding='utf8') as file:
        meta=json.loads(next(file))
        if meta.get('size') not in ('standard','extended','smoke') or meta['version']!=VERSION or len(bytes.fromhex(meta['model']))!=32:
            raise ValueError('wrong protocol or model hash')
        rows={}
        for line in file:
            r=json.loads(line)
            json.dumps(r,allow_nan=False)
            g,s,c,mu=r['group'],r['seed'],r['case'],r['domain']['mu']
            key=(g,s,c,mu)
            if key in rows or r['domain']!=domain(g,s,mu) or r['contact_mu']!=[mu]:
                raise ValueError(('duplicate or incorrect domain',key))
            grade={'grade10':10,'grade-10':-10}.get(c,0)
            heights={'angle':[.17,.15,.15,.13],'block6':[.06],'up16':[.16]*4,'down':[.16]*4}.get(c,[])
            terrain='lab' if c=='angle' else 'grade' if grade else 'boxes' if heights else 'plane'
            h=max(heights or [0])
            if (r['profile'],r['dt'],r['terrain'],r['risers'],r['step_height'],r['grade'],r['level'])!=('B',.005,terrain,heights,h,grade,abs(grade) or h):
                raise ValueError(('incorrect terrain',key))
            if grade and r['initial_penetration']>.002:
                raise ValueError(('invalid slope reset',key))
            if min(r['power'],r['track_lin'],r['track_ang'])<0 or not isinstance(r['tilt_stop'],bool):
                raise ValueError(('invalid metric',key))
            limit=400 if heights else 200
            if not 0<r['ticks']<=limit or (not r['tilt_stop'] and r['ticks']!=limit):
                raise ValueError(('truncated',key))
            rows[key]=(*score(r),r['tilt_stop'])
    if set(rows)!=set(plan(meta['size'])):
        raise ValueError('incomplete matrix')
    return meta,rows

def interval(values):
    if len(values)<2:return 'n/a'
    rng=random.Random(449)
    z=sorted(st.mean(rng.choices(values,k=len(values))) for _ in range(2000))
    return f'[{z[49]:.2f}, {z[1949]:.2f}]'

def seeds(rows,group):
    return {s:st.mean(v[0] for k,v in rows.items() if k[:2]==(group,s))
            for s in sorted({k[1] for k in rows if k[0]==group})}

def total(values):
    return .8*st.mean(values)+.2*st.mean(sorted(values)[:math.ceil(.2*len(values))])

def overview(meta,rows):
    metrics={}
    for g in ('search','quality','stress'):
        vals=seeds(rows,g)
        a=sorted(vals.values())
        selected=[v for k,v in rows.items() if k[0]==g]
        metrics[g]=dict(n_seeds=len(a),runs=len(selected),mean=st.mean(a),
                        median=st.median(a),sd=st.pstdev(a),minimum=min(a),maximum=max(a),
                        worst20=st.mean(a[:math.ceil(len(a)*.2)]),
                        worst_seed=min(vals,key=vals.get),best_seed=max(vals,key=vals.get),
                        met=sum(v[1] for v in selected),tilts=sum(v[2] for v in selected))
    overall=None if meta['size']=='smoke' else total(seeds(rows,'quality').values())
    return dict(metadata=meta,overall=overall,splits=metrics)

def report(path,base=None):
    meta,rows=read(path)
    q=seeds(rows,'quality')
    def subset(group,case=None,mu=None):
        return [v for (g,s,c,m),v in rows.items() if g==group and
                (case is None or c==case) and (mu is None or m==mu)]
    lines=[f"# {VERSION} / {meta['size']}",'',f"Model SHA256 `{meta['model']}`",'',
           f"**Quality score {total(q.values()):.2f} / 100**" if meta['size']!='smoke' else '**Smoke only, no official score**',
           '','|Split|Seeds|Runs|Task met|Tilt stops|Seed mean|SD|Worst|95% bootstrap CI of mean|',
           '|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for g in ('search','quality','stress'):
        t=subset(g);a=list(seeds(rows,g).values())
        lines.append(f'|{g}|{len(a)}|{len(t)}|{sum(x[1] for x in t)}|{sum(x[2] for x in t)}|{st.mean(a):.2f}|{st.pstdev(a):.2f}|{min(a):.2f}|{interval(a)}|')
    details=overview(meta,rows)
    quality=details['splits']['quality']
    lines+=['',f"Quality median {quality['median']:.2f}, bottom 20% {quality['worst20']:.2f}. Lowest seed {quality['worst_seed']}, highest seed {quality['best_seed']}."]
    if base:
        old,b=read(base)
        if {k:v for k,v in meta.items() if k!='model'}!={k:v for k,v in old.items() if k!='model'}:
            raise ValueError('incompatible comparison')
        a=seeds(b,'quality')
        dif=[q[k]-a[k] for k in q]
        if meta['size']!='smoke':
            lines.extend(['',f"Baseline `{old['model']}`",f"Baseline score {total(a.values()):.2f} / 100. Score change {total(q.values())-total(a.values()):+.2f}. Paired seed mean change {st.mean(dif):+.2f}, 95% CI {interval(dif)}. Wins/ties/losses {sum(d>0 for d in dif)}/{dif.count(0)}/{sum(d<0 for d in dif)}."])
            lines+=['','### Paired quality changes by case','','|Case|Mean score Δ|Tasks Δ|Tilt stops Δ|','|---|---:|---:|---:|']
            for case in CASES:
                keys=[k for k in rows if k[0]=='quality' and k[2]==case]
                diff=[sum(rows[k][j]-b[k][j] for k in keys) for j in range(3)]
                lines.append(f'|{case}|{diff[0]/len(keys):+.2f}|{diff[1]:+d}|{diff[2]:+d}|')
    lines+=['','## Quality matrix · mean score / task count / tilt count','',
            '|Case|'+'|'.join(f'μ={m}' for m in MUS)+'|','|---|---|---|---|']
    for c in CASES:
        cells=[]
        for m in MUS:
            t=subset('quality',c,m)
            cells.append(f'{st.mean(x[0] for x in t):.1f} / {sum(x[1] for x in t)} / {sum(x[2] for x in t)}')
        lines.append('|'+c+'|'+'|'.join(cells)+'|')
    lines+=['','## Seed ledger · lowest first within split','','|Split|Seed|Mean|Task met|Tilt stops|','|---|---:|---:|---:|---:|']
    for g in ('search','quality','stress'):
        for s,v in sorted(seeds(rows,g).items(),key=lambda x:x[1]):
            t=[r for k,r in rows.items() if k[:2]==(g,s)]
            lines.append(f'|{g}|{s}|{v:.2f}|{sum(x[1] for x in t)}|{sum(x[2] for x in t)}|')
    lines+=['','## Search failures · replay keys','','|Seed|Case|μ|Score|Tilt stop|','|---|---|---:|---:|---|']
    failed=[(v[0],k,v[2]) for k,v in rows.items() if k[0]=='search' and not v[1]]
    for value,(_,seed,case,mu),tilt in sorted(failed)[:15]:
        lines.append(f'|{seed}|{case}|{mu}|{value:.2f}|{tilt}|')
    return '\n'.join(lines)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('matrix')
    p.add_argument('--base')
    p.add_argument('--json-out',type=Path)
    args=p.parse_args()
    text=report(args.matrix,args.base)
    if args.json_out:
        args.json_out.write_text(json.dumps(overview(*read(args.matrix)),indent=2),encoding='utf8')
    print(text)
