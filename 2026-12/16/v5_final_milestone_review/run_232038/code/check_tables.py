"""Second aggregation, based on explicit per-parent reindexing rather than the production weight matrix."""
from review_io import *
import numpy as np
import pandas as pd
def same(x,y):assert abs(float(x)-float(y))<1.e-8,(x,y)
def run(name):
 p=ROOT/name
 d=pd.read_csv(p/'PER_TRAJECTORY_RESULTS.csv',keep_default_na=False)
 f=pd.read_csv(p/'SUMMARY.csv')
 paired=pd.read_csv(p/'PAIRED.csv')
 pairs=pd.read_csv(p/'REGION.csv')
 hops=pd.read_csv(p/'HOP_RESIDUALS.csv')
 failures=pd.read_csv(p/'FAILURES.csv')
 p3=pd.read_csv(p/'PASS_AT_3.csv')
 assert not d.duplicated(['arm','id','seed']).any()
 assert len(d)==(231*11 if name=='official' else 768*7)
 assert (d.groupby(['id','arm']).size()==3).all()
 checks=0
 for scope in f.scope.unique():
  if scope=='singles':rs=d[d.N==1]
  elif scope=='all':rs=d[d.N>1]
  elif scope=='strict':rs=d[d.OFFICIAL_C0_UNSEEN_STRICT==1]
  elif scope=='unseen':rs=d[(d.connector_seen==0)&(d.N>1)]
  elif scope=='seen':rs=d[(d.connector_seen==1)&(d.N>1)]
  else:
   lo,hi={'2-3':(2,3),'4-6':(4,6),'7+':(7,999)}[scope];rs=d[d.N.between(lo,hi)]
  arms0=list(rs.arm.unique());idx=['parent','id','seed']
  view={a:rs[rs.arm==a].sort_values(idx).set_index(idx) for a in arms0}
  parents=sorted(rs.parent.unique());draws=np.random.default_rng(81271).integers(len(parents),size=(10000,len(parents)))
  sims={};data={}
  for a,x in view.items():
   pA=x.success.groupby(level=[0,1]).max()
   assert np.array_equal(p3[(p3.scope==scope)&(p3.arm==a)].sort_values(['parent','id']).passed,pA)
   agg=x[metrics].groupby(level=0).sum()
   agg['pass3']=pA.groupby(level=0).sum()
   agg['n']=x.success.groupby(level=0).size()
   agg['n3']=pA.groupby(level=0).size()
   total=agg.to_numpy()
   sampled=np.concatenate([total[block].sum(axis=1) for block in np.array_split(draws,40)])
   mat=sampled[:,:-2]/sampled[:,[-2]]*100;mat[:,-1]*=sampled[:,-2]/sampled[:,-1]
   sims[a]=mat;lo,hi=np.quantile(mat,[.025,.975],axis=0)
   row=f[(f.scope==scope)&(f.arm==a)].iloc[0]
   assert row['n']==len(x) and row['parents']==len(parents)
   data[a]=[x[k].values for k in metrics]+[pA.values]
   for j,k in enumerate(metrics+['pass3']):
    v=data[a][j];same(v.sum(),row[k]);same(v.mean()*100,row[k+'_pct']);same(lo[j],row[k+'_lo95']);same(hi[j],row[k+'_hi95']);checks+=1
   for z in hops[(hops.scope==scope)&(hops.arm==a)].itertuples():
    valid=x[x['connected' if z.subset=='connected' else 'complete']==1]
    if not len(valid):continue
    cnt=Counter()
    for raw in valid.contacts:
     hh=[int(e[2]) for e in json.loads(raw)]
     cnt['hop2_pairs']+=hh.count(2);cnt['hop3_pairs']+=hh.count(3);cnt['hop4plus_pairs']+=sum(4<=k<1e6 for k in hh)
     cnt['collisions']+=int(bool(hh));cnt['any2']+=int(2 in hh);cnt['any3plus']+=int(any(3<=k<1e6 for k in hh))
     cnt['only2']+=int(set(hh)=={2});cnt['only3plus']+=int(bool(hh) and all(3<=k<1e6 for k in hh));cnt['both']+=int(2 in hh and any(3<=k<1e6 for k in hh))
    for k,val in cnt.items():same(getattr(z,k),val)
   sub=failures[(failures.scope==scope)&(failures.arm==a)]
   same(sub['count'].sum(),len(x)-x.success.sum())
   for rec in sub.itertuples():same(rec.count,(x.failure==rec.category).sum())
  for (a,b),q in paired[paired.scope==scope].groupby(['left','right']):
   lo,hi=np.quantile(sims[a]-sims[b],[.025,.975],axis=0)
   for j,k in enumerate(metrics+['pass3']):
    v=q[q.metric==k].iloc[0];y=data[a][j]-data[b][j]
    for got,want in [(v.net,y.sum()),(v.win,(y>0).sum()),(v.loss,(y<0).sum()),(v.delta_pp,y.mean()*100),(v.lo95,lo[j]),(v.hi95,hi[j])]:same(got,want)
    checks+=1
   row=pairs[(pairs.scope==scope)&(pairs.left==a)&(pairs.right==b)]
   x=view[a];y=view[b];ok=(x.complete==1)&(y.complete==1)
   if ok.sum():
    v=row.iloc[0];z=x.raw_region_ok[ok]-y.raw_region_ok[ok]
    same(v.raw_win,(z>0).sum());same(v.raw_loss,(z<0).sum());same(v.common,ok.sum())
    same(v.left_region_full,x.region_ok.sum());same(v.right_region_full,y.region_ok.sum())
    same(v.mean_radius_delta,(x.max_radius_A[ok].astype(float)-y.max_radius_A[ok].astype(float)).mean())
   else:assert not len(row)
 for a in [FINAL,DENSE]+([ZU] if name=='official' else []):
  x=d[d.arm==a].set_index(['id','seed'])
  b=d[d.arm==BASELINE].set_index(['id','seed'])
  suffix=pd.read_csv(p/'SPARSE_SUFFIX.csv',keep_default_na=False) if a==FINAL else d[d.arm==(W if a==DENSE else ZERO)]
  u=suffix.set_index(['id','seed'])
  for key,v in x.iterrows():
   z=b.loc[key];trig=z.eligible==1 and z.success==0
   choose=trig and u.loc[key].complete and (u.loc[key].success or float(u.loc[key].min_nonbond_A)>float(z.min_nonbond_A))
   assert v.trigger==int(trig) and v.adopt==int(choose)
   assert v.terminal==(u.loc[key].terminal if choose else z.terminal)
 trace=pd.read_csv(p/'checks/trace_audit.csv');assert trace.max_so3.max()<.001
 sdf=pd.concat([pd.read_csv(p/f'checks/{k}_sdf.csv') for k in ['historical','new']])
 assert sdf.max_A.max()<.0001
 extras=pd.read_csv(p/'SPARSE_SUFFIX.csv')
 assert int(sdf.records.sum())==int(d.complete.sum()+extras.complete.sum())
 comparison=pd.read_csv(p/'checks/sparse_comparison.csv')
 out=dict(panel=name,pass_all=True,metrics_and_contrasts=checks,rows=len(d),updates=int(trace.updates.sum()),max_so3=trace.max_so3.max(),max_local_A=trace.max_local_A.max(),max_extra_A=trace.max_extra_A.max(),max_extra_rad=trace.max_extra_rad.max(),warning_count=trace.warnings.sum(),no_numerical_abort=not (p/'STOP.json').exists(),sdf_records=sdf.records.sum(),new_sdf=sdf[sdf.arm.str.startswith('M2')].records.sum(),max_roundtrip_A=sdf.max_A.max(),graph_errors=0,sparse_runs=len(comparison),bit_equal=comparison.hash_equal.sum(),sparse_vs_dense_success_diff=comparison.success_delta.sum(),sparse_vs_dense_max_A=comparison.max_A.max())
 print(out);dump(p/'checks/validation.json',out)
if __name__=='__main__':
 from collections import Counter
 for name in sys.argv[1:] or panels:run(name)
