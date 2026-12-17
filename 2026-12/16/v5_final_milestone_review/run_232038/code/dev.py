from review_io import *
from collections import Counter
d=MIRROR.parents[1]
sources=[d/'tree_dp_template_refresh/run_234134',d/'tree_open_guard_dev/run_152556',MIRROR,d.parents[0]/'15/fixed_graph_redenoise/run_214725']
hashes={}
for p in sources:
 h={str(Path(k)):v for v,k in (s.split('  ',1) for s in (p/'DELIVERABLES.sha256').read_text().splitlines())}
 for k in ['PERFORMANCE.csv','PER_TRAJECTORY_RESULTS.csv']:
  assert digest(p/k)==h[k];hashes[str(p/k)]=h[k]
dump(ROOT/'checks/dev_sources.json',hashes)
def pull(j,arm):
 data=listed(sources[j]/'PER_TRAJECTORY_RESULTS.csv')
 return {(int(v['id']),int(v['seed'])):v for v in data if v.get('report',v['arm'])==arm}
arms={ORIG:pull(0,ORIG),TREE:pull(1,TREE),OPEN:pull(1,OPEN),OT:pull(1,OPEN+'_RW_TRIG'),BASELINE:pull(2,'M2_BASE'),ZU:pull(2,'M2_ZERO_TRIG'),FINAL:pull(2,'M2_W1_TRIG')}
assert len(arms[ORIG])==384 and all(x.keys()==arms[ORIG].keys() for x in arms.values())
for old,new in [(OT,'P_ZERO_TRIG'),(OPEN,'P_BASE')]:
 v=pull(2,new)
 for key,r in arms[old].items():
  for m in ['success','physical','connected']:assert v[key][m]==r[m]
perf=listed(sources[1]/'PERFORMANCE.csv')
w={r['arm']:float(r['total_s']) for r in perf}
w[ORIG]=float(next(r['total_wall_s'] for r in listed(sources[3]/'PERFORMANCE.csv') if r['arm']=='OLD18'))
w[OT]=w[OPEN+'_RW_TRIG']
for a,name in [(BASELINE,'M2_BASE'),(ZU,'M2_ZERO_TRIG'),(FINAL,'M2_W1_TRIG')]:
 w[a]=float(next(r['end_to_end_s'] for r in listed(MIRROR/'PERFORMANCE.csv') if r['arm']==name and r['scope']=='all'))
results=[]
for a,data in arms.items():
 for sc in ['all','2-3','4-6','7+']:
  rs=[r for r in data.values() if sc=='all' or strata(int(r['N']))==sc];n=len(rs)
  assert n%3==0
  row=dict(dataset='dev',scope=sc,n=n,complexes=n//3,parents=n//3,arm=a)
  for k in ['physical','success','connected']:
   v=sum(int(r[k]) for r in rs);row[k]=v;row[k+'_pct']=v/n*100
  u=len({r['id'] for r in rs if int(r['success'])})
  row.update(pass3=u,pass3_pct=u*300/n,seconds=w[a] if sc=='all' else None,estimated=int(a in [OT,ZU,FINAL]))
  results.append(row)
export(ROOT/'checks/dev_summary.csv',results)
print([(r['arm'],r['success'],r['pass3'],r['seconds']) for r in results if r['scope']=='all'])
