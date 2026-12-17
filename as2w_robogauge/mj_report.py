"""Validate complete MuJoCo matrices without importing IsaacLab."""
import json,math,sys
from pathlib import Path

def load(path):
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        json.dumps(row,allow_nan=False)
        if not all(k in row for k in ('level','step_height','terrain')):
            raise ValueError('missing terrain metadata')
    return rows

def summary(path):
    cells,native,clips=[load(path/n) for n in ('final.jsonl','native.jsonl','clips.jsonl')]
    names=set('zero forward strafe yaw mixed reverse stop stairs fast angle angle_neg pause down turn turn_neg side side_neg'.split())
    names.update('up'+str(x) for x in (12,14,16,18,20))
    names.update('block'+str(x) for x in (3,6,10))
    names.update('grade'+str(x) for x in (-15,-10,-5,5,10,15))
    expected={(p,h,n) for p in 'ABC' for h in ([.00125] if p=='A' else [.00125,.0025,.005]) for n in names}
    if len(cells)!=len(expected) or {(r['profile'],r['dt'],r['case']) for r in cells}!=expected:
        raise ValueError('missing or duplicate locomotion cells')
    if sorted(r['index'] for r in clips)!=list(range(1,105)):
        raise ValueError('missing or duplicate clips')
    required=set('PASSIVE FACTORY_STAND GETUP FLATWALK FLATWALK_OLD BACKFLIP SPIN SIDEFLIP STUNT sit shake twist jump'.split())
    required.update('STUNT'+str(i) for i in range(2,12))
    if len(native)!=len(required) or {r['skill'] for r in native}!=required:
        raise ValueError('native coverage')
    for r in cells:
        n=r['case']
        if n.startswith(('up','block')) or n=='down':
            h=.16 if n=='down' else int(n.lstrip('upblock'))/100
            if r['step_height']!=h or r['risers']!=[h]*(1 if n.startswith('block') else 4):
                raise ValueError(n)
        if r['terrain']=='lab' and r['risers']!=[.17,.15,.15,.13]:
            raise ValueError(n)
        if n.startswith('grade') and (r['grade']!=int(n[5:]) or r['initial_penetration']>.002):
            raise ValueError(n)
    out=['# L40 v449 MuJoCo regression','',
         f'{len(cells)} cells. AnyMotion strict and full {sum(r["strict"] and r["full"] for r in clips)}/104.',
         'Native diagnostic flags (missed entry, error or unexpected PASSIVE): '+', '.join(r['skill'] for r in native if not r.get('entered') or r.get('unexpected_passive')),'',
         '|Profile ms|Plane tracking mean|Lab crest without tilt stop (normal/fast)|Uniform crest cm without tilt stop|16 cm descent clear|Tilt stops|',
         '|---|---|---|---|---|---|']
    for p,h in sorted({(r['profile'],r['dt']) for r in cells}):
        rows={r['case']:r for r in cells if (r['profile'],r['dt'])==(p,h)}
        good=lambda n:rows[n]['crest'] and not rows[n]['tilt_stop']
        plane=[r['tracking'] for r in rows.values() if r['terrain']=='plane']
        heights=','.join(n[2:] for n in rows if n.startswith('up') and good(n))
        stops=', '.join(n for n,r in rows.items() if r['tilt_stop'])
        out.append(f"|{p} {h*1000:g}|{sum(plane)/len(plane):.3f}|{good('stairs')}/{good('fast')}|{heights or '-'}|{rows['down']['down_clear']}|{stops}|")
    return '\n'.join(out)

if __name__=='__main__':
    print(summary(Path(sys.argv[1])))
