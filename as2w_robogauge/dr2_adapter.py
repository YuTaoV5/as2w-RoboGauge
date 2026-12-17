"""Optional DR2 adapter for the official affine actuators."""
from collections import deque
import numpy as np

class Experiment:
    def __init__(self, spec, params, calibration):
        self.spec,self.params,self.calibration=spec,params,calibration
        self.ticks=spec['ticks']
        self.rng=np.random.default_rng(params['noise_seed'])
        self.history=[]

    def setup(self,s):
        self.s=s
        self.lo=s.model.jnt_range[s.model.actuator_trnid[s.order[:12],0],0]+.03
        self.hi=s.model.jnt_range[s.model.actuator_trnid[s.order[:12],0],1]-.03
        self.near=0
        self.count=0
        self.feet=s.model.jnt_bodyid[s.model.actuator_trnid[s.order[12:],0]]
        self.wheel_min=np.full(4,np.inf)
        self.wheel_max=np.full(4,-np.inf)
        from types import SimpleNamespace
        self.data=SimpleNamespace(qpos=np.r_[np.zeros(3),self.imu_quat()])
        m=s.model
        gains=self.params['gains']
        kp,kd,wheel=gains
        if self.calibration:
            cmd=self.calibration['bands']['flat']['command']
            if min(cmd['kp']+cmd['kd']+[cmd['wheel_kd']])<=0:raise ValueError('inactive gains')
            m.actuator_biasprm[s.order[:12],1]=-np.array(cmd['kp'])
            m.actuator_biasprm[s.order[:12],2]=-np.array(cmd['kd'])
            m.actuator_biasprm[s.order[12:],2]=-cmd['wheel_kd']
        m.actuator_biasprm[s.order[:12],1]*=kp
        m.actuator_biasprm[s.order[:12],2]*=kd
        m.actuator_biasprm[s.order[12:],2]*=wheel
        s.kp=-m.actuator_biasprm[:,1]
        s.kd=-m.actuator_biasprm[:,2]
        m.actuator_gainprm[:,0]=np.where(s.kp>0,s.kp,s.kd)
        self.effective=[float(s.kp[0]),float(s.kd[0]),float(s.kd[3])]
        self.delay=deque()
        self.sigma=np.array(self.calibration['sigma'] if self.calibration else
                            [.01,.002,.001,.03,.08])*self.params['noise']
        return self

    def imu_quat(self):return self.s.data.qpos[3:7].copy()
    def angvel_b(self):return self.s.angvel_b()+self.rng.normal(0,self.sigma[0],3)
    def gravity_b(self):
        # same noisy gravity for all policy reads in a tick
        return self.gravity.copy()
    def q16(self):
        q=self.s.q16()
        q[:12]+=self.rng.normal(0,self.sigma[2],12)
        return q
    def dq16(self):
        return self.s.dq16()+self.rng.normal(0,[self.sigma[3]]*12+[self.sigma[4]]*4)

    def command(self,i):
        g=self.s.gravity_b()+self.rng.normal(0,self.sigma[1],3)
        self.gravity=g/np.linalg.norm(g)
        return np.array(next(v for end,v in self.spec['commands'] if i<end),float)

    def apply(self,s,target):
        if not self.delay:
            stand=s.q16()
            stand[12:]=0
            self.delay.extend([stand]*self.params['delay'])
        self.delay.append(target.copy())
        s.advance(self.delay.popleft())
        q=s.q16()[:12]
        self.count+=1
        self.near+=int(np.any((q<self.lo)|(q>self.hi)))
        z=s.data.xpos[self.feet,2]-s.data.qpos[2]
        self.wheel_max=np.maximum(self.wheel_max,z)
        self.wheel_min=np.minimum(self.wheel_min,z)
        if self.calibration:self.history.append(q)

    def reference(self):
        if not self.calibration:return {}
        kind=self.spec['kind']
        if kind not in ('up','down','flat'):return {}
        low,med,high=np.array(self.calibration['bands']['flat' if kind=='flat' else 'stairs']['q'])
        q=np.array(self.history)
        return dict(in_band=float(np.mean((q>=low)&(q<=high))),
                    median_mae=float(np.mean(abs(np.median(q,axis=0)-med))))
