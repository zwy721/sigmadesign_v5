from common_io import *
import numpy as np
from collections import defaultdict, Counter
C=O/'checks'
binary='connected ok_nonbond ok_overlap ok_protein ok_target ok_direction region_ok physical success complete'.split()
metrics=binary+['pred_MAE','single_s','refine_s','end_to_end_s']
def prepare(raw,arm,suffix,name,trig=False):
 b=raw[arm];u=raw.get(suffix)
 run=bool(u and b.get('eligible') and (not trig or not b['success']))
 adopt=bool(run and u['complete'] and (not trig or u['success'] or (u.get('min_nonbond_A') or 0)>(b.get('min_nonbond_A') or 0)))
 key=arm if suffix is None or (trig and b.get('eligible') and not adopt) else suffix
 r=dict(raw[key])
 rwcost=u['elapsed'] if u and (not trig or run) else 0.
 r.update(report=name,main_arm=arm,suffix_arm=suffix or '',selected=key,refined=int(run),adopt=int(adopt),single_s=b['elapsed'],refine_s=rwcost,end_to_end_s=b['elapsed']+rwcost,logical_steps=b['steps']+(u['steps'] if run else 0),logical_heads=b['heads']+(u['heads'] if run else 0))
 return r
def collect():
 table=defaultdict(dict)
 for r in readj(C/'baseline_replayed.json'):table[r['id'],r['seed']][r['report']]=r
 for group in ['first32','next96']:
  for raw in readj(C/(group+'_replayed.json')):
   assert set(raw)==set(readj(O/'PROTOCOL.json')['arms'])
   i,sd=raw['M1_MAIN']['id'],raw['M1_MAIN']['seed']
   t=table[i,sd]
   def add(a,b,n,trig=False):
    assert n not in t
    r=prepare(raw,a,b,n,trig)
    assert (r['id'],r['seed'],r['parent'],r['panel'],r['stratum'])==(i,sd,t['P_BASE']['parent'],group,t['P_BASE']['stratum'])
    t[n]=r
   for mode in ['M1','M2']:
    a=mode+'_MAIN';add(a,None,mode+'_BASE')
    assert raw[a]['init']==t['P_BASE']['init']
    for g in ['ZERO','W1']:
     for policy in ['TRIG','UNCOND']:add(a,mode+'_'+g,mode+'_'+g+'_'+policy,policy=='TRIG')
   add('R_M2_MAIN',None,'R_M2_BASE')
   add('R_M2_MAIN','R_M2_W1','R_M2_W1')
   add('R_M2_W2_MAIN','R_M2_W2','R_M2_W2')
   assert raw['R_M2_MAIN']['init']==raw['R_M2_W2_MAIN']['init']==t['R_BASE']['init']
   assert len(t)==21
 assert len(table)==384 and all(len(t)==21 for t in table.values())
 return list(table.values())
def compare():
 pairs=[('R_M2_W1','R_W1'),('R_M2_W2','R_W2'),('R_M2_W2','R_M2_W1'),('R_M2_BASE','R_BASE'),('R_M2_W1','R_BASE'),('R_M2_W2','R_BASE'),('M2_BASE','M1_BASE'),('M1_BASE','P_BASE'),('M2_BASE','P_BASE')]
 for mode in ['TRIG','UNCOND']:
  for m in ['M1','M2']:
   pairs.extend([(m+'_'+g+'_'+mode,'P_'+g+'_'+mode) for g in ['ZERO','W1']])
   pairs.extend([(m+'_W1_'+mode,k+'_ZERO_'+mode) for k in ['P',m]])
  pairs.extend([('M2_'+g+'_'+mode,'M1_'+g+'_'+mode) for g in ['ZERO','W1']])
  pairs.append(('P_W1_'+mode,'P_ZERO_'+mode))
 return pairs
def scopes(data):
 yield 'all',data
 for g in ['2-3','4-6','7+','first32','next96']:
  yield g,[t for t in data if g in (t['P_BASE']['panel'],t['P_BASE']['stratum'])]
def cluster(sub):
 ids=sorted({t['P_BASE']['parent'] for t in sub});n=len(ids)
 index=np.array([ids.index(t['P_BASE']['parent']) for t in sub])
 assert (np.bincount(index)==3).all()
 draws=np.random.default_rng(81271).integers(0,n,(10000,n))
 weight=np.zeros((10000,n),dtype=float)
 np.add.at(weight,(np.arange(10000)[:,None],draws),1)
 def ci(delta):
  good=np.isfinite(delta)
  agg=np.zeros((n,delta.shape[1]));num=np.zeros_like(agg)
  np.add.at(agg,index,np.where(good,delta,0));np.add.at(num,index,good)
  with np.errstate(invalid='ignore',divide='ignore'):sim=(weight@agg)/(weight@num)
  return np.nanpercentile(sim,[2.5,97.5],axis=0)
 return ci
def contacts(r):return {(i,j) for i,j,h in json.loads(r['contacts'])}
def edges(r):return set(map(tuple,json.loads(r['atom_pairs'])))
def report(data):
 output=defaultdict(list)
 for t in data:
  for a,r in t.items():
   output['PER_TRAJECTORY_RESULTS'].append(r)
   if not r['complete']:continue
   c=dict(arm=a,**{k:r[k] for k in ['id','parent','seed','N','stratum','panel','nonbond_clashes','hop2','hop3','hop4plus','contacts']})
   c.update(only_excluded=int(r['hop2']>0 and not r['hop3']+r['hop4plus']),any_eligible=int(r['hop3']+r['hop4plus']>0))
   output['checks/hops_by_endpoint'].append(c)
 for scope,sub in scopes(data):
  ci=cluster(sub);meta=dict(scope=scope,n=len(sub),parents=len(sub)//3)
  matrix={a:np.array([[t[a][k] for k in metrics] for t in sub],float) for a in sub[0]}
  for a,x in matrix.items():
   rr=[t[a] for t in sub];observed=[r for r in rr if r['complete']]
   z=dict(**meta,arm=a,origin=rr[0]['origin'])
   y={k:sum(r[k] for r in rr) for k in binary+['refined','adopt','logical_steps','logical_heads']}
   for k in binary:y[k+'_pct']=100*y[k]/len(rr)
   for k in ['single_s','refine_s','end_to_end_s']:y[k]=sum(r[k] for r in rr)
   y['pred_MAE']=float(np.nanmean(x[:,metrics.index('pred_MAE')]))
   y['pred_MAE_n']=int(np.isfinite(x[:,metrics.index('pred_MAE')]).sum())
   output['SUMMARY'].append(dict(**z,**y))
   output['PERFORMANCE'].append(dict(**z,**{k:y[k] for k in ['complete','single_s','refine_s','end_to_end_s','refined','adopt','logical_steps','logical_heads']}))
   bounds=ci(x)
   for j,k in enumerate(metrics):
    factor=100 if k in binary else 1
    output['METRICS_CI'].append(dict(**z,metric=k,measured=int(np.isfinite(x[:,j]).sum()),mean=np.nanmean(x[:,j])*factor,lo95=bounds[0,j]*factor,hi95=bounds[1,j]*factor,unit='%' if k in binary else 'A' if k=='pred_MAE' else 's/plan'))
   hh=Counter()
   for r in observed:
    small=r['hop2'];big=r['hop3']+r['hop4plus']
    hh['h2']+=small;hh['h3']+=r['hop3'];hh['h4']+=r['hop4plus']
    hh['mixed' if small and big else 'only2' if small else 'only3plus' if big else 'free']+=1
   n=len(observed)-hh['free']
   assert n==len(observed)-y['ok_nonbond']
   output['HOP_RESIDUALS'].append(dict(**z,observed=len(observed),missing=len(rr)-len(observed),failed=n,fail_pct_observed=100*n/len(observed),fail_pct_all=100*n/len(rr),only_hop2=hh['only2'],only_hop3plus=hh['only3plus'],mixed=hh['mixed'],any_hop2=hh['only2']+hh['mixed'],any_hop3plus=hh['only3plus']+hh['mixed'],pairs2=hh['h2'],pairs3=hh['h3'],pairs4plus=hh['h4']))
  for a,b in compare():
   x=matrix[a];y=matrix[b];delta=x-y;bounds=ci(delta)
   z=dict(**meta,left=a,right=b)
   for j,k in enumerate(metrics):
    factor=100 if k in binary else 1
    good=np.isfinite(delta[:,j]);d=delta[good,j]
    output['PAIRED'].append(dict(**z,metric=k,measured=len(d),left_sum=x[good,j].sum(),right_sum=y[good,j].sum(),increased=int((d>0).sum()),decreased=int((d<0).sum()),net=d.sum(),delta_mean=d.mean()*factor,lo95=bounds[0,j]*factor,hi95=bounds[1,j]*factor,unit='pp' if k in binary else 'A' if k=='pred_MAE' else 's/plan'))
   cl=Counter();ed=Counter()
   for t in sub:
    l,r=t[a],t[b]
    if not l['complete'] or not r['complete']:
     cl['missing_left']+=1-l['complete'];cl['missing_right']+=1-r['complete']
     ed['only_left']+=l['complete'];ed['only_right']+=r['complete'];continue
    u,v=contacts(l),contacts(r);cl['both']+=1
    cl['persistent' if u and v else 'new' if u else 'resolved' if v else 'clean']+=1
    cl['added']+=len(u-v);cl['removed']+=len(v-u);cl['shared']+=len(u&v)
    new,old=edges(l),edges(r)
    ed['both']+=1;ed['changed']+=int(new!=old);ed['added']+=len(new-old);ed['removed']+=len(old-new)
    for k in ['success','physical']:
     diff=l[k]-r[k]
     ed[k+'_wins']+=int(diff>0);ed[k+'_losses']+=int(diff<0)
     ed[k+'_net_changed']+=diff*int(new!=old);ed[k+'_net_same']+=diff*int(new==old)
    if scope=='all' and new!=old:
     output['checks/edge_changes'].append(dict(left=a,right=b,id=l['id'],seed=l['seed'],parent=l['parent'],added=json.dumps(sorted(new-old)),removed=json.dumps(sorted(old-new))))
   output['CLASH_TRANSITIONS'].append(dict(**z,**{k:cl[k] for k in 'both missing_left missing_right persistent new resolved clean added removed shared'.split()}))
   output['EDGE_CHANGES'].append(dict(**z,**ed))
  for mode in ['TRIG','UNCOND']:
   for m in ['M1','M2']:
    interaction=matrix[m+'_W1_'+mode]-matrix[m+'_ZERO_'+mode]-matrix['P_W1_'+mode]+matrix['P_ZERO_'+mode]
    bounds=ci(interaction)
    for k in ['physical','success']:
     j=metrics.index(k);v=interaction[:,j]
     output['INTERACTIONS'].append(dict(**meta,model=m,policy=mode,metric=k,net=v.sum(),pp=v.mean()*100,lo95=bounds[0,j]*100,hi95=bounds[1,j]*100))
 for key,items in output.items():export(O/(key+'.csv'),items)
 print({k:len(rows) for k,rows in output.items()})
if __name__=='__main__':report(collect())
