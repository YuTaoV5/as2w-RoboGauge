"""Versioned terrain suite and paired DR generation."""
import argparse,json,random,math,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from mj_matrix import domain,digest

VERSION='AS2W-DR-2'
SIZES={'light':[1,2,1],'regular':[2,5,2],'max':[3,13,3]}
LIGHT=('mixed','stop','slope10','slope-10','block6','up16','down','angle','fast','turn','pause','reverse')
from functools import lru_cache

@lru_cache(maxsize=1)
def policy(model):
    import as2w_fsm
    return as2w_fsm.load_policy_mem(model)


def default():
    items=[]
    def add(name,case,kind,cmd,ticks=200,stop=None):
        commands=[[ticks,cmd]] if not stop else [[stop,cmd],[ticks,[0,0,0]]]
        items.append(dict(name=name,case=case,kind=kind,commands=commands,ticks=ticks))
    add('mixed','mixed','flat',[.4,.15,-.3])
    add('stop','stop','stop',[.6,0,0],stop=100)
    for deg in [-15,-10,-5,5,10,15]:
        add('slope'+str(deg),'grade'+str(deg),'slope',[.4,.1,.1])
    for cm in (3,6,10):add('block'+str(cm),'block'+str(cm),'block',[.5,0,0],400)
    for cm in (12,14,16,18,20):add('up'+str(cm),'up'+str(cm),'up',[.55,0,0],400)
    add('down','down','down',[.3,0,0],400)
    for c in ('angle','angle_neg','fast','side','side_neg','turn','turn_neg','pause'):
        v={'fast':1.2,'angle':.75,'angle_neg':.75}.get(c,.55)
        add(c,c,'up',[v,{'side':.12,'side_neg':-.12}.get(c,0),{'turn':.2,'turn_neg':-.2}.get(c,0)],400)
    items[-1].update(commands=[[110,[.55,0,0]],[260,[0,0,0]],[550,[.55,0,0]]],ticks=550)
    add('zero','zero','flat',[0,0,0])
    add('reverse','reverse','flat',[-.3,0,0])
    add('strafe','strafe','flat',[0,.3,0])
    add('yaw','yaw','flat',[0,0,.5])
    add('forward','forward','flat',[1.2,0,0])
    add('stair_reverse','stairs','up',[.55,0,0],300)
    items[-1]['commands']=[[135,[.55,0,0]],[300,[-.28,0,0]]]
    add('continuous','mixed','flat',[0,0,0],800)
    items[-1]['commands']=[[150,[.6,.1,0]],[300,[.2,-.2,.4]],[400,[0,0,0]],[600,[-.25,0,-.3]],[800,[.5,0,0]]]
    return dict(mu=[i/10 for i in range(2,15)],cases=items)

def validate(config):
    mus=config['mu']
    if not mus or len(set(mus))!=len(mus) or not all(.05<=x<=3 and round(x,5)==x for x in mus):raise ValueError('friction')
    names=set()
    for spec in config['cases']:
        case=spec['case']
        kind=spec['kind']
        allowed=dict(flat=['mixed','forward','zero','reverse','strafe','yaw'],stop=['stop'],
                     up=['stairs','angle','angle_neg','fast','turn','turn_neg','side','side_neg','pause'],
                     down=['down'])
        ok=case in allowed.get(kind,[])
        for key,prefix in [('up','up'),('block','block'),('slope','grade')]:
            if kind==key and case.startswith(prefix):
                value=int(case[len(prefix):])
                ok=(0<abs(value)<=30 if key=='slope' else 0<value<=30)
        if not ok or spec['name'] in names:raise ValueError(spec)
        names.add(spec['name'])
        last=0
        for end,v in spec['commands']:
            if not isinstance(end,int) or end<=last or len(v)!=3 or not all(math.isfinite(x) for x in v):raise ValueError(spec)
            last=end
        if not last or last!=spec['ticks']:raise ValueError(spec)
    if not names:raise ValueError('empty')

def jobs(config,size):
    for g,start,n in zip(('search','quality','stress'),(410000,520000,630000),SIZES[size]):
        index={s['name']:i for i,s in enumerate(default()['cases'])}
        for pos,spec in enumerate(config['cases']):
            i=index.get(spec['name'],pos)
            for j in range(n):
                mus=config['mu']
                stride=next(a for a in range(7,7+len(mus)) if math.gcd(a,len(mus))==1)
                idx=(i*5+j*stride+{'search':0,'quality':3,'stress':8}[g])%len(mus)
                yield g,start+j,spec,mus[idx]

def params(g,seed,mu):
    rng=random.Random(seed+999)
    k=2 if g=='stress' else 1
    return dict(**domain(g,seed,mu),gains=[1+k*rng.uniform(-.15,.15) for _ in range(3)],
                noise=k*rng.uniform(.5,1.5),noise_seed=seed+1000000,delay=(seed%3 if k==1 else 2+seed%3))

def worker(job):
    (g,seed,spec,mu),model,cal=job
    import mj_rollout as rg
    from dr2_adapter import Experiment
    c=spec['case']
    rg.CASES.setdefault(c,(0,0,0))
    p=params(g,seed,mu)
    ex=Experiment(spec,p,cal)
    ex.policy=policy(model)
    r=rg.run(('B',.005,c),domain=p,model=model,experiment=ex)
    return dict(near_limit=ex.near/ex.count,wheel_vertical_span=(ex.wheel_max-ex.wheel_min).tolist(),
                group=g,seed=seed,name=spec['name'],domain=p,effective=ex.effective,reference=ex.reference(),**r)

if __name__=='__main__':
    import mj_rollout as rg,as2w_fsm,dynamics,onnxruntime
    from local_reference import private_dir
    parser=argparse.ArgumentParser()
    parser.add_argument('model',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--size',choices=SIZES,default='regular')
    parser.add_argument('--suite',type=Path)
    parser.add_argument('--calibration',type=Path)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--replay',nargs=4)
    args=parser.parse_args()
    cal=None
    if args.calibration:
        private_dir(args.out.parent)
        cal=json.loads(args.calibration.read_text())
    cfg=json.loads(args.suite.read_text(encoding='utf-8-sig')) if args.suite else default()
    if not args.suite and args.size=='light':
        cfg['cases']=[c for c in cfg['cases'] if c['name'] in LIGHT]
    validate(cfg)
    plan=list(jobs(cfg,args.size))
    if args.replay:
        group,seed,name,mu=args.replay
        plan=[j for j in plan if (j[0],j[1],j[2]['name'],j[3])==(group,int(seed),name,float(mu))]
        if len(plan)!=1:raise ValueError('invalid key')
    meta=dict(version=VERSION,size='replay' if args.replay else args.size,config=cfg,
              private=bool(cal),calibration=digest(args.calibration) if cal else None,
              model=digest(args.model),mujoco=rg.mj.__version__,ort=onnxruntime.__version__,
              assets={p.name:digest(p) for p in [Path(as2w_fsm.__file__),Path(dynamics.__file__),
                      Path(rg.__file__),Path(__file__),Path(__file__).with_name('dr2_adapter.py'),rg.ROOT/'flat/benchmark.xml']})
    with args.out.open('x',encoding='utf8') as out,ProcessPoolExecutor(min(len(plan),args.workers)) as pool:
        print(json.dumps(meta),file=out,flush=True)
        for r in pool.map(worker,[(j,args.model.resolve(),cal) for j in plan]):
            print(json.dumps(r,allow_nan=False),file=out,flush=True)
