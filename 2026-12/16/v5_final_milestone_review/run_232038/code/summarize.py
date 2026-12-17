from review_io import *
from collections import defaultdict,Counter
import numpy as np
from itertools import combinations
def groups(panel):
 if panel=='official':return ['all','strict','unseen','seen','singles','2-3','4-6','7+']
 return ['all','2-3','4-6','7+']
def include(r,scope):
 if scope=='singles':return r['N']==1
 if r['N']==1:return False
 return bool(scope=='all' or r['stratum']==scope or scope=='strict' and r['OFFICIAL_C0_UNSEEN_STRICT'] or scope=='unseen' and r['OFFICIAL_C0_UNSEEN_PARENT'] or scope=='seen' and r['C0_SEEN'])
def asint(r):
 keys=['id','parent','seed','N','complete','eligible','trigger','adopt','cycles','hop2','hop3','hop4plus','unlinked','mirror_pairs','raw_region_ok','C0_SEEN','OFFICIAL_C0_UNSEEN_STRICT','OFFICIAL_C0_UNSEEN_PARENT','closed','bad_direction','n_targets_bad','pocket_clashes','nonbond_clashes','short','long','hard_overlaps']+metrics
 return {k:int(v or 0) if k in keys else v for k,v in r.items()}
def failure(r):
 if r['success']:return 'success'
 if not r['connected']:return 'disconnected' if r.get('status') in ['ok','source_disconnected'] else 'no_output'
 if r['physical']:return 'geometry_only'
 if r['hop2']:return 'hop2'
 if r['hop3']+r['hop4plus']:return 'hop3plus'
 if r['pocket_clashes']:return 'protein'
 if r['hard_overlaps']:return 'overlap'
 if r['short']+r['long']:return 'absolute_length'
 if not r['raw_region_ok']:return 'region'
 return 'other'
def readpanel(panel):
 folder=ROOT/panel;idx=defaultdict(dict)
 closed={(r['arm'],r['id'],r['seed']):int(r['closed']) for r in listed(folder/'checks/closure.csv')}
 for f in ['new','historical']:
  for v in listed(folder/'checks'/(f+'_scores.csv')):
   r=asint(v);a=r['arm'];r['dataset']=panel
   if panel=="holdout":r["C0_SEEN"]=r["connector_seen"]
   r['closed']=closed.get((a,v['id'],v['seed']),0)
   r['failure']=failure(r)
   r['failure_detail']='both' if r['bad_direction'] and r['n_targets_bad'] else 'direction' if r['bad_direction'] else 'target' if r['n_targets_bad'] else ''
   j=idx[r['id'],r['seed']];assert a not in j;j[a]=r
 arms=oldarms(panel)+tarms(panel)
 for u in idx.values():
  assert set(u)-{SP}==set(arms)
  assert len({r['prior'] for r in u.values()})==1
  assert (SP in u)==bool(u[FINAL]['trigger'])
  assert u[BASELINE]['connected']==u[FINAL]['connected']==u[W]['connected']
 return idx,arms
def shrink(a):return a.replace('OLD18_','')
def summarize(panel):
 idx,arms=readpanel(panel);o=ROOT/panel;files=defaultdict(list)
 for x in idx.values():
  for a in arms:files['PER_TRAJECTORY_RESULTS'].append(x[a])
  if SP in x:files['SPARSE_SUFFIX'].append(x[SP])
 for scope in groups(panel):
  sub=[idx[k] for k in sorted(idx) if include(idx[k][ORIG],scope)]
  u=sorted(set(j[ORIG]['parent'] for j in sub));m=len(u);n=len(sub)
  ii=sorted(set(j[ORIG]['id'] for j in sub));assert n==3*len(ii)
  pidx=np.array([u.index(j[ORIG]['parent']) for j in sub])
  rng=np.random.default_rng(81271);boot=rng.integers(0,m,(10000,m));w=np.zeros((10000,m))
  np.add.at(w,(np.arange(10000)[:,None],boot),1)
  def calc(mat,lab):
   arr=np.zeros((m,mat.shape[1]))
   np.add.at(arr,lab,mat)
   return w@arr/(w@np.bincount(lab,minlength=m))[:,None]*100
  def ci(s):return np.percentile(s,[2.5,97.5],axis=0)
  info=dict(dataset=panel,scope=scope,n=n,parents=m,complexes=len(ii))
  sims={};values={};rg={}
  for a in arms:
   rows=[j[a] for j in sub];meta=dict(**info,arm=a)
   t=np.asarray([[r[k] for k in metrics] for r in rows])
   passed=t[:,metrics.index('success')].reshape(-1,3).max(1)
   assert all(len({x['id'] for x in rows[j:j+3]})==1 for j in range(0,n,3))
   sim=calc(t,pidx);p3=calc(passed[:,None],pidx[::3])
   sims[a]=np.column_stack([sim,p3])
   values[a]=list(t.T)+[passed];rg[a]=rows;z=meta.copy()
   lo,hi=ci(sims[a])
   for k,h,y,l in zip(metrics+['pass3'],values[a],hi,lo):
    z.update({k:int(h.sum()),k+'_pct':h.mean()*100,k+'_lo95':l,k+'_hi95':y})
   z.update(output=sum(r['complete'] for r in rows),trigger=sum(r['trigger'] for r in rows),adopt=sum(r['adopt'] for r in rows))
   files['SUMMARY'].append(z)
   for j0 in range(0,n,3):
    trio=rows[j0:j0+3];files['PASS_AT_3'].append(dict(**meta,id=trio[0]['id'],parent=trio[0]['parent'],N=trio[0]['N'],passed=passed[j0//3],successful_seeds=' '.join(str(x['seed']) for x in trio if x['success'])))
   ev=Counter(r['failure'] for r in rows)
   def total(f):return sum(int(f(x)) for x in rows)
   observed=[r for r in rows if r['complete']];conn=[r for r in rows if r['connected']]
   for label,rs in [('connected',conn),('all_coordinates',observed)]:
    h=Counter()
    for r in rs:
     low=r['hop2'];high=r['hop3']+r['hop4plus'];unt=r['unlinked']
     h['hop2_pairs']+=low;h['hop3_pairs']+=r['hop3'];h['hop4plus_pairs']+=r['hop4plus'];h['unlinked_pairs']+=unt
     h['collisions']+=int(low+high+unt>0);h['only2']+=int(low>0 and not high+unt);h['only3plus']+=int(high>0 and not low+unt)
     h['both']+=int(low>0 and high>0);h['any2']+=int(low>0);h['any3plus']+=int(high>0);h['any_unlinked']+=int(unt>0)
    files['HOP_RESIDUALS'].append(dict(**meta,subset=label,observed=len(rs),**h))
   failures=n-ev['success']
   for k in 'disconnected no_output geometry_only hop2 hop3plus protein overlap absolute_length region other'.split():
    files['FAILURES'].append(dict(**meta,failed=failures,category=k,count=ev[k],pct_failed=100*ev[k]/failures if failures else '',pct_all=100*ev[k]/n))
   files['EVENTS'].append(dict(**meta,cycle=total(lambda r:r['cycles']>0),closed=total(lambda r:r['closed']),disconnected=total(lambda r:not r['connected']),mirror_hit=total(lambda r:r['mirror_pairs']>0) if a in oldarms(panel) else 0,any2=total(lambda r:r['connected'] and r['hop2']>0),any3plus=total(lambda r:r['connected'] and r['hop3']+r['hop4plus']>0),protein=total(lambda r:r['connected'] and r['pocket_clashes']>0),physical_direction=total(lambda r:r['failure']=='geometry_only' and r['failure_detail']=='direction'),physical_target=total(lambda r:r['failure']=='geometry_only' and r['failure_detail']=='target'),physical_both=total(lambda r:r['failure']=='geometry_only' and r['failure_detail']=='both')))
  for b,a in combinations(arms,2):
   meta=dict(**info,left=a,right=b)
   lo,hi=ci(sims[a]-sims[b])
   for k,x,y,h,l in zip(metrics+['pass3'],values[a],values[b],hi,lo):
    d=x-y
    files['PAIRED'].append(dict(**meta,metric=k,denom=len(d),left_count=x.sum(),right_count=y.sum(),win=(d>0).sum(),loss=(d<0).sum(),net=d.sum(),delta_pp=d.mean()*100,lo95=l,hi95=h))
   xx=rg[a];yy=rg[b]
   common=[(x,y) for x,y in zip(xx,yy) if x['complete'] and y['complete']]
   wins=sum(x['raw_region_ok']>y['raw_region_ok'] for x,y in common);losses=sum(x['raw_region_ok']<y['raw_region_ok'] for x,y in common)
   radial=np.array([float(x['max_radius_A'])-float(y['max_radius_A']) for x,y in common])
   near=np.array([float(x['max_nearest_pocket_A'])-float(y['max_nearest_pocket_A']) for x,y in common])
   if len(common):
    jj=np.array([u.index(x['parent']) for x,y in common]);arr=np.zeros((m,3))
    np.add.at(arr,jj,np.column_stack([radial,near,[x['raw_region_ok']-y['raw_region_ok'] for x,y in common]]))
    den=w@np.bincount(jj,minlength=m);lim=ci((w@arr)[den>0]/den[den>0,None])
    files['REGION'].append(dict(**meta,common=len(common),raw_win=wins,raw_loss=losses,raw_pp=100*(wins-losses)/len(common),raw_lo95=100*lim[0,2],raw_hi95=100*lim[1,2],mean_radius_delta=radial.mean(),radius_lo=lim[0,0],radius_hi=lim[1,0],mean_nearest_delta=near.mean(),nearest_lo=lim[0,1],nearest_hi=lim[1,1],left_region_full=sum(x['region_ok'] for x in xx),right_region_full=sum(y['region_ok'] for y in yy),left_missing=n-sum(x['complete'] for x in xx),right_missing=n-sum(y['complete'] for y in yy),left_disconnected=n-sum(x['connected'] for x in xx),right_disconnected=n-sum(y['connected'] for y in yy)))
  print(scope,n,m,[(r['arm'],r['success'],r['pass3']) for r in files['SUMMARY'] if r['scope']==scope])
 for k,items in files.items():export(o/(k+'.csv'),items)
def speed(panel):
 p=ROOT/panel;src=Path(os.environ['OFF' if panel=='official' else 'HOLD'])
 data=list(map(json.loads,open(p/'logs/performance.jsonl')));out=[]
 for group in ['test','singles'] if panel=='official' else ['test']:
  old={r['arm']:r for r in listed(src/'PERFORMANCE.csv') if r.get('panel','test')==group}
  wave={z['arm']:z for z in data if z['panel']==group}
  base=wave[BASELINE]['wall_s'];ref=float(old[ORIG]['measured_wall_s'])
  for a in oldarms(panel)+tarms(panel):
   t=None;est=None;cost=None;nt=None;method=''
   if a in old:
    if old[a]['measured_wall_s']:t=float(old[a]['estimated_total_s']);method='historical measured'
    else:est=float(old[a]['estimated_total_s']);method='historical estimate'
   elif a in [FINAL,W,ZERO,BASELINE]:
    k=SP if a==FINAL else a
    cost=0 if k==BASELINE else wave[k]['wall_s'];t=base+cost;nt=wave[k]['steps']//9 if k!=BASELINE else 0
    method='measured sparse' if k==SP else 'measured'
   else:method='derived only'
   out.append(dict(dataset=panel,panel=group,arm=a,kind=method,wall_s=t,estimate_s=est,relative_pct=t/ref*100 if t else '',new_suffix_s=cost,refined=nt))
 export(p/'PERFORMANCE.csv',out)
if __name__=='__main__':
 for panel in sys.argv[1:] or panels:summarize(panel);speed(panel)
