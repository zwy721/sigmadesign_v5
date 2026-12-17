"""Cross-check aggregates from the archived readers, scheduler log, and SDF index."""
from review_io import *
from collections import Counter,defaultdict
import numpy as np
import pandas as pd
def eq(x,y):
 assert abs(float(x)-float(y))<1.e-8,(x,y)
def run(p):
 d=ROOT/p
 val=readj(d/'checks/validation.json')
 assert val['pass_all'] and val['no_numerical_abort']
 x=pd.read_csv(d/'PER_TRAJECTORY_RESULTS.csv',keep_default_na=False)
 assert (x.connected==x.eligible).all()
 if p=='holdout':assert (x.C0_SEEN==1).all()
 c={(r['arm'],r['id'],r['seed']):int(r['closed']) for r in listed(d/'checks/closure.csv')}
 for r in listed(d/'checks/historical_scores.csv'):
  if r['closed']!='':eq(c.get((r['arm'],r['id'],r['seed']),0), r['closed'])
 warnings=[]
 traces=listed(d/'checks/trace_audit.csv')
 for r in traces:
  if int(r['warnings']):
   v=readj(d/'samples'/r['arm']/(r['id']+'_'+r['seed']+'.json'))
   for step in v['steps']:
    if step['warnings']:
     warnings.append(dict(arm=r['arm'],id=r['id'],seed=r['seed'],k=step['k'],warning={k:step[k] for k in step['warnings']}))
 eq(val['warning_count'],len(warnings))
 S=pd.read_csv(d/'SUMMARY.csv')
 E=pd.read_csv(d/'EVENTS.csv')
 FF=pd.read_csv(d/'FAILURES.csv')
 R=pd.read_csv(d/'REGION.csv')
 HOP=pd.read_csv(d/'HOP_RESIDUALS.csv')
 P3=pd.read_csv(d/'PASS_AT_3.csv',keep_default_na=False)
 for scope in S.scope.unique():
  ids=P3[(P3.arm==ORIG)&(P3.scope==scope)].id.unique()
  z=x[x.id.isin(ids)].copy()
  parents=sorted(z.parent.unique());m=len(parents)
  draws=np.random.default_rng(81271).integers(0,m,(10000,m))
  view={a:r.sort_values(['parent','id','seed']).set_index(['parent','id','seed']) for a,r in z.groupby('arm')}
  for a,r in view.items():
   s=S[(S.scope==scope)&(S.arm==a)].iloc[0]
   eq(s.complexes,len(ids));eq(s.output,r.complete.sum());eq(s.trigger,r.trigger.sum());eq(s.adopt,r.adopt.sum())
   ev=E[(E.scope==scope)&(E.arm==a)].iloc[0]
   counts=Counter();fails=Counter()
   for k,t in r.iterrows():
    if int(t.complete):
     counts['cycle']+=int(len(json.loads(t['atom_pairs']))+int(t.components)>t.N)
     counts['mirror_hit']+=int(bool(json.loads(t.folds)))
    counts['closed']+=c.get((a,str(k[1]),str(k[2])),0)
    if not t.connected:
     counts['disconnected']+=1
     fails['disconnected' if t.status=='source_disconnected' or t.complete else 'no_output']+=1
     continue
    hops=[pair[2] for pair in json.loads(t.contacts)]
    counts['any2']+=int(2 in hops);counts['any3plus']+=int(max(hops,default=0)>=3)
    counts['protein']+=int(not t.ok_protein)
    if t.success:continue
    if t.physical:
     assert not (t.ok_direction and t.ok_target)
     counts['physical_'+('direction' if t.ok_target else 'target' if t.ok_direction else 'both')]+=1
     fails['geometry_only']+=1
    elif not t.ok_nonbond:fails['hop2' if 2 in hops else 'hop3plus']+=1
    elif not t.ok_protein:fails['protein']+=1
    elif not t.ok_overlap:fails['overlap']+=1
    elif int(t.short) or int(t.long):fails['absolute_length']+=1
    elif not t.region_ok:fails['region']+=1
    else:fails['other']+=1
   for name in E.columns[6:]:eq(ev[name],counts[name])
   for t in FF[(FF.scope==scope)&(FF.arm==a)].itertuples():
    eq(t.count,fails[t.category]);eq(t.failed,sum(fails.values()));eq(t.pct_all,t.count*100/len(r))
    if t.failed:eq(t.pct_failed,100*t.count/t.failed)
   for h in HOP[(HOP.scope==scope)&(HOP.arm==a)].itertuples():
    valid=r[r['connected' if h.subset=='connected' else 'complete']==1]
    eq(h.observed,len(valid))
    if len(valid):
     eq(h.unlinked_pairs,valid.unlinked.astype(int).sum());eq(h.any_unlinked,(valid.unlinked.astype(int)>0).sum())
  for q in R[R.scope==scope].itertuples():
   l=view[q.left];b=view[q.right]
   ok=(l.complete==1)&(b.complete==1)
   for side,item in [('left',l),('right',b)]:
    eq(getattr(q,side+'_missing'),len(item)-item.complete.sum())
    eq(getattr(q,side+'_disconnected'),len(item)-item.connected.sum())
   diff=np.column_stack([(l.loc[ok,k].astype(float)-b.loc[ok,k].astype(float)).values for k in ['raw_region_ok','max_radius_A','max_nearest_pocket_A']])
   diff[:,0]*=100
   agg=pd.DataFrame(diff,index=l.index[ok].get_level_values(0)).assign(cnt=1).groupby(level=0).sum().reindex(parents,fill_value=0).to_numpy()
   sample=np.vstack([agg[idx].sum(1) for idx in np.array_split(draws,24)])
   sample=sample[sample[:,-1]>0]
   lo,hi=np.percentile(sample[:,:3]/sample[:,3,None],[2.5,97.5],axis=0)
   for j,keys in enumerate([('raw_pp','raw_lo95','raw_hi95'),('mean_radius_delta','radius_lo','radius_hi'),('mean_nearest_delta','nearest_lo','nearest_hi')]):
    for key,num in zip(keys,[diff[:,j].mean(),lo[j],hi[j]]):eq(getattr(q,key),num)
 waves={(r['panel'],r['arm']):r for r in map(json.loads,open(d/'logs/performance.jsonl'))}
 performance=listed(d/'PERFORMANCE.csv')
 for group in sorted({r[0] for r in waves}):
  group0=x[x.N==1] if group=='singles' else x[x.N>1]
  old=next(float(t['wall_s']) for t in performance if t['panel']==group and t['arm']==ORIG)
  sig=group0[group0.arm==FINAL]
  feeds=readj(d/'checks'/(group+'_trigger.json'))
  assert sorted(feeds)==sorted([list(k) for k in sig[sig.trigger==1][['id','seed']].values])
  if feeds:
   assert sorted(readj(d/'checks'/(group+'_adopt.json')))==sorted([list(k) for k in sig[sig.trigger==1][['id','seed','adopt']].values])
  for t in performance:
   if t['panel']!=group or not t['kind'].startswith('measured'):continue
   a=t['arm'];wave=waves[group,SP if a==FINAL else a]
   suffix=0 if a==BASELINE else wave['wall_s']
   eq(t['wall_s'],waves[group,BASELINE]['wall_s']+suffix)
   eq(t['relative_pct'],100*float(t['wall_s'])/old)
   eq(wave['n'],len(feeds) if a==FINAL else len(sig))
   expected=len(sig)*17 if a==BASELINE else len(feeds)*9 if a==FINAL else sig.connected.sum()*9
   eq(wave['steps'],expected)
 out=dict(warnings=warnings,events=len(E),region_contrasts=len(R),failure_rows=len(FF),timed_waves=len(waves),source_closed_checked=True)
 print(p,out);dump(d/'checks/crosscheck.json',out)
if __name__=='__main__':
 for name in sys.argv[1:] or panels:run(name)
