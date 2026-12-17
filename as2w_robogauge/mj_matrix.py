"""Versioned paired MuJoCo benchmark. Reporting needs only Python."""
import argparse, hashlib, json, math, random
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

VERSION='AS2W-DR-1'
CASES=('mixed','stop','grade10','grade-10','block6','up16','down','angle')
MUS=(0.45,0.75,1.0)
def plan(size):
    counts={'smoke':(1,1,1),'standard':(2,5,2),'extended':(10,30,10)}[size]
    for group,start,n in zip(('search','quality','stress'),(110000,220000,330000),counts):
        for seed in range(start,start+n):
            for case in CASES:
                for mu in MUS:
                    yield group,seed,case,mu

def domain(group,seed,mu):
    rng=random.Random(seed)
    stress=group=='stress'
    k=2 if stress else 1
    return dict(mu=mu,mass=1+k*rng.uniform(-.08,.08),yaw=math.radians(k*rng.uniform(-4,4)),
                offset=k*rng.uniform(-.04,.04),push=k*rng.choice([-1,1])*rng.uniform(15,40),
                at=rng.randrange(40,101))

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def worker(task):
    from mj_rollout import run
    key,model=task
    group,seed,case,mu=key
    params=domain(group,seed,mu)
    row=run(('B',.005,case),model=model,domain=params)
    return dict(group=group,seed=seed,domain=params,**row)

def collect(args):
    import mj_rollout as rg
    import as2w_fsm, dynamics, onnxruntime
    model=args.model.resolve()
    meta=dict(version=VERSION,size=args.size,model=digest(model),mujoco=rg.mj.__version__,
              ort=onnxruntime.__version__,assets={p.name:digest(p) for p in
              [Path(as2w_fsm.__file__),Path(dynamics.__file__),rg.ROOT/'flat/benchmark.xml']})
    jobs=list(plan(args.size))
    if args.replay:
        group,seed,case,mu=args.replay
        key=group,int(seed),case,float(mu)
        if key not in jobs:
            raise ValueError('key outside plan')
        meta['size']='replay'
        jobs=[key]
    with args.out.open('x',encoding='utf8') as file:
        print(json.dumps(meta),file=file,flush=True)
        with ProcessPoolExecutor(args.workers) as pool:
            for row in pool.map(worker,[(key,model) for key in jobs]):
                print(json.dumps(row,allow_nan=False),file=file,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('model',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--size',choices=['smoke','standard','extended'],default='standard')
    parser.add_argument('--replay',nargs=4,metavar=('GROUP','SEED','CASE','MU'))
    collect(parser.parse_args())
