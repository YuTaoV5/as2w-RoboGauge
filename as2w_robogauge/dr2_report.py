"""Strict, offline DR2 report. The caller controls the output directory."""
import argparse,json,math,statistics as st
from pathlib import Path
from dr2 import VERSION,SIZES,LIGHT,validate,jobs,params,default
from mj_score import interval

def geometric(values,weights):
    if len(values)!=len(weights) or not values or min(weights)<=0 or not all(math.isfinite(x) and x>=0 for x in values):
        raise ValueError('invalid geometric inputs')
    if min(values)==0:return 0.
    return math.exp(sum(w*math.log(x) for w,x in zip(weights,values))/sum(weights))

def outcome(spec,r):
    if r['tilt_stop']:return False
    k=spec['kind']
    x,y,z=r['end']
    vx,vy,w=r['tail_velocity']
    stopped=math.hypot(vx,vy)<.05 and abs(w)<.1
    if k=='stop':return stopped and x-r['start_x']>.5
    if k=='block':return r['block_clear']
    if k=='down':return r['down_clear']
    if k=='up':
        if spec['name']=='stair_reverse':
            return r['pause_x_entry']>=.85 and r['reverse_progress']>.25 and abs(y+3)<.6
        if spec['case']=='pause':
            return r['crest'] and .85<=r['pause_x_entry']<=2.4 and r['pause_distance']<=.1
        return r['crest']
    if spec['case']=='zero':return stopped and math.hypot(x-r['start_x'],y-r['domain']['offset'])<.2
    if k=='slope':return x-r['start_x']>.7 and r['track_lin']<.75
    return r['track_lin']<.75 and r['track_ang']<.75

def metrics(spec,r):
    done=outcome(spec,r)
    if r['tilt_stop']:return 0.,False
    tracking=geometric([1/(1+r['track_lin']),1/(1+r['track_ang'])],[1,1])
    posture=max(.01,1-r['near_limit'])*max(.01,min(1,r['min_upright']))
    power=1/(1+max(0,r['power']-4)/26)
    return 100*geometric([1 if done else .05,tracking,posture,power],[50,30,12,8]),done

def read(path):
    with Path(path).open(encoding='utf8') as f:
        meta=json.loads(next(f))
        cfg=meta['config']
        validate(cfg)
        if meta['version']!=VERSION or meta['size'] not in SIZES or len(bytes.fromhex(meta['model']))!=32:
            raise ValueError('invalid identity')
        expected={(g,s,c['name'],m):c for g,s,c,m in jobs(cfg,meta['size'])}
        rows={}
        for line in f:
            r=json.loads(line)
            json.dumps(r,allow_nan=False)
            g,s,n,mu=r['group'],r['seed'],r['name'],r['domain']['mu']
            key=(g,s,n,mu)
            spec=expected.pop(key,None)
            if not spec or r['domain']!=params(g,s,mu) or r['contact_mu']!=[mu]:
                raise ValueError(('invalid, missing contact or duplicate',key))
            c=spec['case']
            heights=([int(c[2:])/100]*4 if c.startswith('up') else [.16]*4 if c=='down' else
                    [int(c[5:])/100] if c.startswith('block') else [.17,.15,.15,.13] if spec['kind']=='up' else [])
            grade=int(c[5:]) if c.startswith('grade') else 0
            land='grade' if grade else 'lab' if heights==[.17,.15,.15,.13] else 'boxes' if heights else 'plane'
            if (r['terrain'],r['case'],r['grade'],r['risers'],r['step_height'],r['level'])!=(land,c,grade,heights,max(heights or [0]),abs(grade) or max(heights or [0])):
                raise ValueError(('terrain mismatch',key))
            if r['initial_penetration']>.002 or r['profile']!='B' or r['dt']!=.005 or not 0<=r['near_limit']<=1:
                raise ValueError(('physics mismatch',key))
            if not 0<r['ticks']<=spec['ticks'] or (not r['tilt_stop'] and r['ticks']!=spec['ticks']):
                raise ValueError(('truncated',key))
            r['score'],r['met']=metrics(spec,r)
            rows[key]=r
        if expected:raise ValueError(f'{len(expected)} missing cells')
    return meta,rows

def project(meta,rows,tier):
    if not tier or tier==meta['size']:return meta,rows
    cfg=default()
    if tier=='light':cfg['cases']=[c for c in cfg['cases'] if c['name'] in LIGHT]
    if not all(c in meta['config']['cases'] for c in cfg['cases']):raise ValueError('not a nested suite')
    keys=[(g,s,c['name'],m) for g,s,c,m in jobs(cfg,tier)]
    return dict(meta,size=tier,config=cfg),{k:rows[k] for k in keys}

def stats(t):
    vals=sorted(r['score'] for r in t)
    return dict(n=len(t),mean=st.mean(vals),met=sum(r['met'] for r in t),
                tilt=sum(r['tilt_stop'] for r in t),minimum=min(vals),
                bottom10=st.mean(vals[:math.ceil(.1*len(t))]))

def summarize(meta,rows):
    result=dict(metadata=meta,splits={})
    for group in ('search','quality','stress'):
        t=[r for r in rows.values() if r['group']==group]
        seed={i:stats([r for r in t if r['seed']==i]) for i in sorted(set(r['seed'] for r in t))}
        a=sorted(r['mean'] for r in seed.values())
        result['splits'][group]=dict(**stats(t),seeds=seed,sd=st.pstdev(a),median=st.median(a),
            worst_seed=min(seed,key=lambda k:seed[k]['mean']),ci=interval(a),
            tail=st.mean(a[:math.ceil(.2*len(a))]))
    t=[r for r in rows.values() if r['group']=='quality']
    q=result['splits']['quality']
    result['overall']=geometric([q['mean'],q['tail']],[80,20])
    result['cases']={c['name']:stats([r for r in t if r['name']==c['name']]) for c in meta['config']['cases']}
    result['friction']={m:stats([r for r in t if r['domain']['mu']==m]) for m in meta['config']['mu'] if any(r['domain']['mu']==m for r in t)}
    result['worst']={}
    for metric in ['worst_tilt_deg','worst_linear_error','worst_yaw_error','near_limit','max_power']:
        result['worst'][metric]=max(rows.values(),key=lambda r:r[metric])
    result['failures']=[r for r in rows.values() if not r['met']]
    if meta['private']:
        result['reference']={}
        for name in result['cases']:
            refs=[r['reference'] for r in t if r['name']==name and r['reference'] and not r['tilt_stop']]
            if refs:result['reference'][name]=dict(n=len(refs),**{k:st.mean(x[k] for x in refs) for k in refs[0]})
    return result

def render(d,base=None):
    meta=d['metadata']
    lines=[f"# {VERSION} / {meta['size']} / {d['overall']:.2f} of 100",'',
           'PRIVATE - calibrated against robot logs' if meta['private'] else 'Synthetic parameters',
           '',f"Model {meta['model']}"]
    if base:
        if {k:v for k,v in meta.items() if k!='model'}!={k:v for k,v in base['metadata'].items() if k!='model'}:
            raise ValueError('incompatible suite, assets or calibration')
        a,b=[r['splits']['quality']['seeds'] for r in [d,base]]
        diff=[a[i]['mean']-b[i]['mean'] for i in a]
        lines+=['',f"Baseline {base['overall']:.2f}, change {d['overall']-base['overall']:+.2f}. Paired mean delta {st.mean(diff):+.2f}, CI {interval(diff)}."]
    lines+=['','|Split|Met|Tilt|Mean|SD|Worst seed|Bottom 20% seeds|95% CI mean|','|---|---|---|---|---|---|---|---|']
    for g,v in d['splits'].items():
        lines.append(f"|{g}|{v['met']}/{v['n']}|{v['tilt']}|{v['mean']:.2f}|{v['sd']:.2f}|{v['worst_seed']}|{v['tail']:.2f}|{v['ci']}|")
    for field in ['cases','friction']:
        lines+=['',f'|{field}|Met|Tilt|Mean|Bottom 10%|Delta|','|---|---|---|---|---|---|']
        for k,v in d[field].items():
            change=f"{v['mean']-base[field][k]['mean']:+.2f}" if base else '-'
            lines.append(f"|{k}|{v['met']}/{v['n']}|{v['tilt']}|{v['mean']:.2f}|{v['bottom10']:.2f}|{change}|")
    lines+=['','## Worst observed across all splits','']
    for k,r in d['worst'].items():
        p=r['domain']
        lines.append(f"- {k} {r[k]:.4g} / replay {r['group']} {r['seed']} {r['name']} {p['mu']} / delay {20*p['delay']} ms / gains {r['effective']}")
    if 'reference' in d:
        lines+=['','## Robot posture comparison on non-tilt runs','',
                '|Case|Runs|In p5-p95|Median MAE rad|','|---|---|---|---|']
        for n,r in d['reference'].items():
            lines.append(f"|{n}|{r['n']}|{r['in_band']:.1%}|{r['median_mae']:.4f}|")
    return '\n'.join(lines)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('matrix')
    p.add_argument('output',type=Path)
    p.add_argument('--base')
    p.add_argument('--tier',choices=SIZES)
    a=p.parse_args()
    def load(path):return summarize(*project(*read(path),a.tier))
    data=load(a.matrix)
    md=render(data,load(a.base) if a.base else None)
    if data['metadata']['private']:
        from local_reference import private_dir
        private_dir(a.output)
    a.output.mkdir(exist_ok=True,parents=True)
    for name,text in [('summary.md',md),('metrics.json',json.dumps(data,indent=2,allow_nan=False))]:
        with (a.output/name).open('x',encoding='utf8') as f:f.write(text+'\n')
