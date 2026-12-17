import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import mj_score as score
from mj_matrix import plan

class Protocol(unittest.TestCase):
    source=Path(__file__).resolve().parents[1]/'results/dr1/base.jsonl'

    def test_coverage(self):
        for name,n in [('smoke',72),('standard',216),('extended',1200)]:
            keys=list(plan(name))
            self.assertEqual(len(set(keys)),n)
            groups={g:{k[1] for k in keys if k[0]==g} for g in ('search','quality','stress')}
            self.assertEqual(sum(map(len,groups.values())),n//24)
            self.assertEqual(len(set.union(*groups.values())),n//24)

    def test_bad_data(self):
        raw=self.source.read_text().splitlines()
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'bad'
            for field,value in [('contact_mu',[1.2]),('ticks',2),('grade',15),('track_lin',-1)]:
                rec=json.loads(raw[1]);rec[field]=value
                p.write_text('\n'.join([raw[0],json.dumps(rec),*raw[2:]]))
                with self.assertRaises(ValueError):score.read(p)
            for lines in (raw[:-1],raw+[raw[1]]):
                p.write_text('\n'.join(lines))
                with self.assertRaises(ValueError):score.read(p)

    def test_score(self):
        self.assertEqual(score.score(dict(tilt_stop=True)),(0.,False))
        self.assertAlmostEqual(score.total([0,100,100,100,100]),64)
        m,r=score.read(self.source)
        a=score.overview(m,r)['overall']
        for k in r:
            if k[0]!='quality':r[k]=(0.,False,True)
        self.assertEqual(a,score.overview(m,r)['overall'])
        self.assertIn('Score change +0.00',score.report(self.source,self.source))

if __name__=='__main__':unittest.main()
