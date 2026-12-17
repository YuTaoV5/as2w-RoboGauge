"""Run with frozen as2w_fsm.py on PYTHONPATH and v449.onnx in cwd."""
import xml.etree.ElementTree as ET
import tempfile
import sys, json, hashlib, math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import mujoco as mj
from dynamics import Dynamics,ROOT
import as2w_fsm as f

CASES={'zero':(0,0,0),'forward':(.5,0,0),'strafe':(0,.3,0),'yaw':(0,0,.5),
       'mixed':(.4,.15,-.3),'reverse':(-.3,0,0),'stop':(.6,0,0),
       'stairs':(.55,0,0),'fast':(1.2,0,0),'angle':(.75,0,0)}
CASES.update(turn_neg=(.55,0,-.2),side_neg=(.55,-.12,0),angle_neg=(.75,0,0),pause=(.55,0,0),down=(.3,0,0),turn=(.55,0,.2),side=(.55,.12,0))
for cm in (12,14,16,18,20):
    CASES['up'+str(cm)]=(.55,0,0)
for cm in (3,6,10):
    CASES['block'+str(cm)]=(.5,0,0)
for deg in (-15,-10,-5,5,10,15):
    CASES['grade'+str(deg)]=(.4,.1,.1)

def terrain(profile,case,dt):
    old=profile=='A'
    base=ROOT/'flat'/('as2w_scene.xml' if old else 'benchmark.xml')
    tree=ET.parse(base)
    world=tree.find('worldbody')
    for e in list(world):
        if e.get('name') not in ('robot/base_link','base_link','ground'):world.remove(e)
    grade=0
    heights=[]
    if case.startswith('grade'):
        grade=int(case[5:])
        world.find("geom[@name='ground']").set('euler',f'0 {math.radians(-grade)} 0')
    if case.startswith('up') or case=='down' or case.startswith('block'):
        block=case.startswith('block')
        step=.16 if case=='down' else int(case[5:] if block else case[2:])/100
        for i in range(1 if block else 4):
            width=.3 if i<3 else 3.
            h=step*(i+1)
            ET.SubElement(world,'geom',name=f'riser{i}',type='box',pos=f'{1+.3*i+width/2} 0 {h/2}',
                          size=f'{width/2} 1 {h/2}',friction='1 .005 .0001',solref='0.02 1')
            heights.append(step)
    with tempfile.TemporaryDirectory() as tmp:
        tree.find('compiler').set('meshdir',str(ROOT/'flat/meshes'))
        for mesh in tree.iter('mesh'):
            if mesh.get('file'):mesh.set('file',Path(mesh.get('file')).name)
        xml=Path(tmp)/'scene.xml'
        tree.write(xml)
        s=f.Sim(str(xml)) if old else Dynamics(profile,dt,xml)
    for i,h in enumerate(heights):
        geom=s.model.geom(f'riser{i}')
        assert abs(geom.pos[2]+geom.size[2]-h*(i+1))<1e-6
    return s,heights,grade

def run(job, *, model="v449.onnx", domain=None, experiment=None):
    profile,dt,case=job
    old=profile=='A'
    lab=case in ('stairs','fast','angle','angle_neg','pause','turn','side','turn_neg','side_neg')
    if lab:
        s=f.Sim(str(ROOT/'flat/as2w_scene.xml')) if old else Dynamics(profile,dt)
        tops=[s.model.geom('real_step_'+str(j)).pos[2]+s.model.geom('real_step_'+str(j)).size[2] for j in range(1,5)]
        heights=np.diff([0]+tops).round(5).tolist()
        grade=0
    else:
        s,heights,grade=terrain(profile,case,dt)
    stairs=bool(heights)
    m,d=s.model,s.data
    mj.mj_resetData(m,d)
    angle=math.radians({'angle':10,'angle_neg':-10,'down':180}.get(case,0))
    d.qpos[:7]=[2.8 if case=='down' else 0,-3 if lab else 0,1.09 if case=='down' else .45,math.cos(angle/2),0,0,math.sin(angle/2)]
    if grade:
        pitch=math.radians(-grade)
        d.qpos[2]=.46/math.cos(pitch)
        d.qpos[3:7]=[math.cos(pitch/2),0,math.sin(pitch/2),0]
    d.qpos[s.qadr]=f.STAND
    if domain:
        # MuJoCo mixes equal-priority contacts by max. Set both surfaces.
        m.geom_friction[:,0]=domain['mu']
        body=m.jnt_bodyid[0]
        m.body_mass[body]*=domain['mass']
        m.body_inertia[body]*=domain['mass']
        mj.mj_setConst(m,mj.MjData(m))
        d.qpos[1]+=domain['offset']
        q=np.empty(4)
        a=domain['yaw']/2
        mj.mju_mulQuat(q,np.array([math.cos(a),0,0,math.sin(a)]),d.qpos[3:7])
        d.qpos[3:7]=q
    mj.mj_forward(m,d)
    initial_penetration=max([0.]+[-float(c.dist) for c in d.contact])
    lift=0.
    if (grade or experiment) and domain and initial_penetration>.002:
        lift=(initial_penetration+.0001)/math.cos(math.radians(grade))
        d.qpos[2]+=lift
        mj.mj_forward(m,d)
        initial_penetration=max([0.]+[-float(c.dist) for c in d.contact])
    if (grade or experiment) and initial_penetration>.002:
        raise ValueError((grade,initial_penetration))
    sensor=s
    if experiment:
        sensor=experiment.setup(s)
    policy=experiment.policy if experiment else f.load_policy_mem(Path(model))
    sk=f.FlatWalkY23(sensor,dict(policy_mem=policy,heading_assist=False))
    if old:s.set_gains(sk.kp,sk.kd)
    def advance(u):
        if old:s.apply(u);s.step()
        else:s.advance(u)
    warm_mu=set()
    for _ in range(50):
        advance(f.STAND)
        if experiment and not warm_mu:
            for c in d.contact:
                if any(m.body_weldid[m.geom_bodyid[j]]==0 for j in c.geom):
                    warm_mu.add(round(float(c.friction[0]),5))
    rows=[]
    observed_mu=warm_mu
    if domain:
        for c in d.contact:
            if any(m.body_weldid[m.geom_bodyid[j]]==0 for j in c.geom):
                observed_mu.add(round(float(c.friction[0]),5))
        if observed_mu and observed_mu!={domain['mu']}:
            raise ValueError(('contact friction',observed_mu,domain))
    settled_up=float(-s.gravity_b()[2])
    ticks=550 if case=="pause" else 400 if stairs else 200
    for i in range(experiment.ticks if experiment else ticks):
        cmd=np.array(CASES[case],float)
        if (case=='stop' and i>=100) or (case=='pause' and 110<=i<260):cmd[:]=0
        if experiment:cmd=experiment.command(i)
        if domain:
            d.xfrc_applied[body,1]=domain['push'] if domain['at']<=i<domain['at']+6 else 0.
        target=sk.step(cmd)
        if experiment:
            experiment.apply(s,target)
        else:
            advance(target)
        if not np.isfinite(d.qpos).all():raise ValueError(job)
        v=d.xmat[m.jnt_bodyid[0]].reshape(3,3).T@d.qvel[:3]
        rows.append([*d.qpos[:3],*v[:2],d.qvel[5],-s.gravity_b()[2],sk.memory[0],*cmd,float(np.abs(d.qfrc_actuator[s.vadr]*s.dq16()).sum()/26)])
        if rows[-1][6]<.53 or sk.fallen:break
    t=np.array(rows)
    y0=-3 if lab else 0
    w=t[25:]
    if not len(w):w=t
    lin=np.linalg.norm(w[:,3:5]-w[:,8:10],axis=1)/np.maximum(np.linalg.norm(w[:,8:10],axis=1),.1)
    ang=np.abs(w[:,5]-w[:,10])/np.where(np.abs(w[:,10])<.001,.2,np.abs(w[:,10]))
    score=lambda v,a,b:float(np.clip((b-v)/(b-a),0,1))
    tilt=bool(t[-1,6]<.53 or sk.fallen)
    extra={}
    if experiment:
        extra=dict(worst_tilt_deg=float(np.rad2deg(np.arccos(np.clip(t[:,6].min(),-1,1)))),
                   worst_linear_error=float(np.linalg.norm(t[:,3:5]-t[:,8:10],axis=1).max()),
                   worst_yaw_error=float(abs(t[:,5]-t[:,10]).max()),
                   max_power=float(t[:,-1].max()),min_upright=float(t[:,6].min()),
                   start_x=float(t[0,0]),reverse_progress=float(t[140,0]-t[-1,0]) if len(t)>140 else None,
                   pause_x_entry=float(t[110,0]) if len(t)>110 else None,
                   pause_distance=float(np.linalg.norm(t[259,:2]-t[135,:2])) if len(t)>259 else None)
    return dict(**extra,spawn_lift=lift,contact_mu=sorted(observed_mu),initial_penetration=initial_penetration,settled_up=settled_up,
                pause_x=float(t[110,0]) if case=='pause' and len(t)>110 else None,
                block_clear=bool(case.startswith('block') and t[-1,0]>1.6 and abs(t[-1,1])<1 and not tilt),
                terrain='lab' if lab else 'grade' if grade else 'boxes' if stairs else 'plane',
                level=abs(grade) or max(heights or [0]),step_height=max(heights or [0]),risers=heights,grade=grade,
                track_lin=lin.mean(),track_ang=ang.mean(),power=w[:,-1].mean(),
                tracking=(score(lin.mean(),.02,.25)+score(ang.mean(),.05,.4))/2,
                pause_drift=float(np.linalg.norm(t[259,:2]-t[135,:2])) if case=='pause' and len(t)>259 else None,
                down_clear=bool(case=='down' and t[-1,0]<.7 and abs(t[-1,1])<1 and not tilt),
                profile=profile,dt=dt,case=case,ticks=len(t),tilt_stop=bool(t[-1,6]<.53 or sk.fallen),
                end=t[-1,:3].round(4).tolist(),max_z=round(float(t[:,2].max()),4),
                tail_velocity=t[-50:,3:6].mean(0).round(4).tolist(),
                up_ticks=int(sum(t[:,7]>0)),crest=bool(len(heights)==4 and case!='down' and np.any((t[:,0]>=2.2)&(t[:,2]>sum(heights)+.25)&(np.abs(t[:,1]-y0)<(.6 if lab else 1)))))
if __name__=='__main__':
    sha=hashlib.sha256(Path('v449.onnx').read_bytes()).hexdigest()
    if sha!='1bda23a21beb179b3a28e1770e628b147499a34728cf5be2cecead9548f9f8de':raise ValueError(sha)
    jobs=[(p,h,k) for p,h in [('A',.00125)]+[(p,h) for p in 'BC' for h in (.00125,.0025,.005)] for k in CASES]
    with ProcessPoolExecutor(6) as pool:
        for row in pool.map(run,jobs):print(json.dumps(row),flush=True)
