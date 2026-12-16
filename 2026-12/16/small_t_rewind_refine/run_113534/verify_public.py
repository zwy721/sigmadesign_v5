"""Read-only consistency tests for the exported tables, structure count, and primary paired contrasts."""
import csv, json, gzip
from pathlib import Path
root=Path(__file__).resolve().parent
def records(path):
 with (root/path).open(newline='') as file:return list(csv.DictReader(file))
all_rows=records('PER_TRAJECTORY_RESULTS.csv')
lookup={(x['arm'],x['id'],x['seed']):x for x in all_rows}
assert len(all_rows)==len(lookup)
panels={}
for s in records('SUMMARY.csv'):
 if s['policy']!='raw' or s['scope']!='all':continue
 a=s['arm']
 p={(t['parent'],t['seed']):t for t in all_rows if t['arm']==a}
 assert len(p)==384 and len({k[0] for k in p})==128
 assert {k[1] for k in p}=={'14317','28109','46703'}
 for k in ['physical','ok_nonbond','collision_ok','region_ok','success','complete']:
  assert sum(int(t.get(k) or 0) for t in p.values())==int(s[k])
 with (root/'structures'/(a+'.sdf')).open() as file:
  assert sum(x.strip()=='$$$$' for x in file)==int(s['complete'])
 panels[a]=p
 print(a,s['ok_nonbond'],s['physical'],s['success'])
for r in records('PAIRED.csv'):
 if r['policy']!='raw' or r['scope']!='all':continue
 x,y=[panels[t] for t in r['comparison'].split(' - ')]
 assert x.keys()==y.keys()
 k=r['metric']
 d=[int(x[q][k] or 0)-int(y[q][k] or 0) for q in x]
 assert [d.count(1),d.count(-1)]==[int(r['gain']),int(r['loss'])]
 assert abs(sum(d)*100/384-float(r['pp']))<1e-8
seen=set()
with gzip.open(root/'structures/GRAPHS.jsonl.gz','rt') as stream:
 for g in map(json.loads,stream):
  key=(g['arm'],str(g['id']),str(g['seed']))
  assert key not in seen and bool(g.get('world_A'))==bool(int(lookup[key]['complete']))
  seen.add(key)
assert seen==set(lookup)
print('Matched',len(all_rows),'rows')
