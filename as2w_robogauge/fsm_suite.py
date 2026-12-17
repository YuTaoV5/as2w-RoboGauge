"""RoboGauge FSM regression: isolate native skills and score official clips."""
import contextlib,json,sys,traceback
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import as2w_fsm as f

def build(trick='sit'):
    args=SimpleNamespace(root=str(Path.cwd()),no_auto_glide=False,trick=trick,
                         flat_policy='v449',heading_assist=False,no_heading_assist=True)
    sim,skills=f.build(args)
    machine=f.FSM(sim,skills,'FACTORY_STAND')
    machine.STAIR_ALIGN=False
    return sim,machine

def tick(s,m,cmd=(0,0,0)):
    u=m.step(np.array(cmd,float))
    if getattr(s,'self_stepped',False):
        s.self_stepped=False
    else:
        s.apply(u)
        s.step()

def native(key):
    s,m=build(key if key in f.TRICK_TAPES else 'sit')
    for _ in range(60):tick(s,m)
    name='TRICKS' if key in f.TRICK_TAPES else key
    if name=='GETUP':
        s.data.qpos[3:7]=[2**-.5,2**-.5,0,0]
        s.data.qpos[2]=.23
        f.mujoco.mj_forward(s.model,s.data)
    m.request(name)
    hist=[]
    for _ in range(550):
        tick(s,m,(.3,0,0) if name.startswith('FLATWALK') else (0,0,0))
        hist.append((m.name,float(s.upright()),float(s.base_pos()[2])))
    states=[h[0] for h in hist]
    return dict(skill=key,entered=name in states,final=m.name,active_ticks=states.count(name),
                final_upright=hist[-1][1],min_upright=min(h[1] for h in hist),
                unexpected_passive='PASSIVE' in states and name!='PASSIVE',
                status='diagnostic_only')

def emit(row):
    print(json.dumps(dict(terrain='world_origin',level=0,step_height=0,**row),allow_nan=False),file=sys.__stdout__,flush=True)

if __name__=='__main__':
    with contextlib.redirect_stdout(sys.stderr):
        s,m=build()
        if sys.argv[1]=='clips':
            player=f.AnyMotionWorld(Path.cwd(),s,m)
            for idx in range(1,105):
                before=len(player.results)
                player.request(idx)
                for _ in range(1600):
                    if player.active:player.tick()
                    elif player.busy():player.poll(np.zeros(3))
                    else:break
                    if not player.active:tick(s,m)
                if len(player.results)!=before+1:
                    raise RuntimeError(('missing clip',idx))
                row=player.results[-1]
                assert row['index']==idx
                emit(dict(skill='ANYMOTION',**row))
        else:
            for key in [k for k in m.skills if k!='TRICKS']+list(f.TRICK_TAPES):
                try:emit(native(key))
                except Exception as ex:
                    traceback.print_exc()
                    emit(dict(skill=key,status='error',error=str(ex)))
