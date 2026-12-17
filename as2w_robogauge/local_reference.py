"""Offline only. Keep all log-derived artifacts outside Git checkouts."""
import argparse
import json
from pathlib import Path
import numpy as np

ORDER=[3,4,5,0,1,2,9,10,11,6,7,8]

def private_dir(path):
    p=Path(path).resolve()
    if any((a/'.git').exists() for a in (p,*p.parents)):
        raise ValueError('Use a private output directory outside Git')
    p.mkdir(parents=True,exist_ok=True)
    return p

def samples(file,start,end,cmd=False):
    n=110
    last=-1
    rows=[]
    with file.open('rb') as f:
        for line in f:
            if not line.startswith(b'LOWCMD_SAMPLE,' if cmd else b'LOW_SAMPLE,'):continue
            parts=line.split(b',',n)
            if len(parts)<n:continue
            ms=int(parts[1])
            if ms>end*1000:break
            if ms<start*1000 or int(parts[2])<=last:continue
            if cmd and int(parts[9])!=1:continue
            last=int(parts[2])
            rows.append([float(x) for x in parts[1:n]])
    data=np.array(rows)
    if len(data)<100 or not np.isfinite(data).all():raise ValueError(file)
    return data

def state(d,a,b):
    t=samples(d/'low_capture_fast.log',a,b)
    w,x,y,z=t[:,6:10].T
    g=np.stack([2*(w*y-x*z),-2*(w*x+y*z),2*(x*x+y*y)-1],1)
    q=t[:,13::6][:,ORDER]
    dq=t[:,14::6]
    return np.column_stack((t[:,10:13],g,q,dq[:,ORDER],dq[:,12:16]))

def gains(d,a,b):
    t=samples(d/'lowcmd_capture.log',a,b,True)
    kp=t[:,16::6];kd=t[:,17::6]
    return dict(n=len(t),kp=np.median(kp[:,ORDER],0).tolist(),
                kd=np.median(kd[:,ORDER],0).tolist(),wheel_kd=float(np.median(kd[:,12:])),
                packet_age_ms=np.percentile(t[:,2],[50,95,99]).tolist())

def noise(t):
    return [float(np.sqrt(np.mean(np.diff(part,axis=0)**2)/2))
            for part in np.split(t,[3,6,18,30],axis=1)]

def calibrate(root):
    def folder(id):
        return next(root.glob('*-'+id+'_official-capture'))
    fit=state(folder('193050'),1,3)
    hold=state(folder('190438'),0,30)
    def quiet(x):
        mask=(x[:,8]>-1.8)&(np.max(abs(x[:,30:]),1)<.45)&(np.max(abs(x[:,18:30]),1)<.2)&(np.max(abs(x[:,:3]),1)<.1)
        if mask.sum()<100:raise ValueError('insufficient quiet samples')
        edges=np.flatnonzero(np.diff(np.r_[False,mask,False]))
        a,b=max(edges.reshape(-1,2),key=lambda pair:pair[1]-pair[0])
        if b-a<100:raise ValueError('no contiguous quiet segment')
        return x[a:b]
    fit,hold=quiet(fit),quiet(hold)
    walk=folder('193050')
    bands={}
    for name,a,b in [('stairs',5,50),('flat',60,115)]:
        x=state(walk,a,b)[:,6:18]
        bands[name]=dict(q=np.percentile(x,[5,50,95],axis=0).tolist(),n=len(x),command=gains(walk,a,b))
    return dict(sigma=noise(fit),held_sigma=noise(hold),samples=[len(fit),len(hold)],
                stand_mae=float(np.mean(abs(np.median(fit[:,6:18],axis=0)-np.median(hold[:,6:18],axis=0)))),
                bands=bands)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('logs',type=Path)
    p.add_argument('out',type=private_dir)
    a=p.parse_args()
    (a.out/'calibration.json').write_text(json.dumps(calibrate(a.logs),indent=2))
