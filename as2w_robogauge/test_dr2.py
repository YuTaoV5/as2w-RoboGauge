import tempfile
import unittest
from pathlib import Path
import numpy as np
from dr2 import LIGHT,default,validate,jobs,params
from dr2_report import geometric,project,metrics
from local_reference import private_dir
from dr2_adapter import Experiment

class TestDR2(unittest.TestCase):
    def test_design(self):
        cfg=default()
        validate(cfg)
        rows={(g,s,c['name'],m):1 for g,s,c,m in jobs(cfg,'max')}
        self.assertEqual(len(rows),608)
        for c in cfg['cases']:
            self.assertEqual(len({k[3] for k in rows if k[0]=='quality' and k[2]==c['name']}),13)
        for tier,n in [('light',48),('regular',288)]:
            meta,subset=project(dict(size='max',config=cfg),rows,tier)
            self.assertEqual(len(subset),n)
        cfg['cases'].append(cfg['cases'][0])
        with self.assertRaises(ValueError):validate(cfg)

    def test_geometric(self):
        self.assertAlmostEqual(geometric([1,.25],[1,1]),.5)
        self.assertEqual(geometric([0,1],[1,2]),0)
        self.assertEqual(metrics({},dict(tilt_stop=True)),(0.,False))
        self.assertAlmostEqual(geometric([1,.25],[3,1]),.25**.25)

    def test_private(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d)/'.git').mkdir()
            with self.assertRaises(ValueError):private_dir(Path(d)/'nested')

    def test_delay(self):
        from collections import deque
        class S:
            def q16(self):return np.zeros(16)
            def advance(self,u):self.received=u
            class data:
                xpos=np.zeros((5,3))
                qpos=np.zeros(7)
        s=S()
        for lag in range(5):
            e=Experiment(dict(ticks=5),params('quality',520000,.7),None)
            e.params['delay']=lag
            e.delay=deque()
            e.lo,e.hi=-1,1
            e.count=e.near=0
            e.feet=[1,2,3,4]
            e.wheel_max=e.wheel_min=np.zeros(4)
            for tick in range(6):
                e.apply(s,np.full(16,tick+1))
                self.assertEqual(s.received[0],max(0,tick+1-lag))
if __name__=='__main__':unittest.main()
