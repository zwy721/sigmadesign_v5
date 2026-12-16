"""Post-run diagnostics. No model input, no sampling, no changes to quality flags."""
from results import pair, val, grp, A,B,C,REF,NOISE,FIFTY
from common_io import *
from collections import defaultdict,Counter
from rdkit import Chem
import gzip,numpy as np

def rec(t):
 for f in ('parent','id','seed','N'):t[f]=int(t[f])
 return t
def extra():
 guardfiles()
 for k,h in readj(O/'SAMPLER_LOCK.json').items():assert digest(O/k)==h,k
 p=defaultdict(dict)
 for row in listed(O/'PER_TRAJECTORY_RESULTS.csv'):
  a=row['arm'];rec(row)
  assert grp(row) not in p[a]
  p[a][grp(row)]=row
 dev=set(p[A])
 assert len(dev)==384 and len({k[0] for k in dev})==128
 assert Counter(k[1] for k in dev)=={14317:128,28109:128,46703:128}
 old='REF25_ORIG';orige='EDM25_ORIG';origp='OLD18_ORIG'
 for a,g in p.items():
  assert set(g)==(dev if a not in [NOISE,FIFTY] else {k for k in dev if p[A][k]['N']>=7})
  assert all(r['init']==p[A][k]['init'] for k,r in g.items())
  for k,r in g.items():
   if not val(r,'complete'):
    assert not val(r,'success') and not val(r,'physical')
    continue
   if a.endswith('_T2'):
    u=p[a[:-3]][k]
    assert r['terminal']==u['terminal'] and set(json.loads(u['output']))<=set(json.loads(r['output']))
   if a in (C,REF,NOISE,FIFTY):
    assert json.loads(r['last']).keys()==json.loads(r['output']).keys()
    assert val(r,'physical')==val(r,'last_physical')
 for arm,n in ((orige,162),(origp,169),(old,185)):assert sum(val(t,'success') for t in p[arm].values())==n
 dp=listed(O/'checks/reference_dp.csv')
 before=[rec(r) for r in dp if r['old']=='reference_incompatible']
 sub={grp(r) for r in before};assert len(sub)==27
 hist={k for k,r in p[old].items() if val(r,'complete')};assert len(hist)==354
 diag={}
 for mode in 'abc':
  lab='REF25_offline_'+mode
  diag[lab]={grp(rec(t)):t for t in listed(O/'OFFLINE_DIRECTION_DIAG.csv') if t['arm']=='REF25' and t['mode']==mode}
  assert set(diag[lab])==hist
  for k,t in diag[lab].items():assert t['terminal']==p[old][k]['terminal']
 pairs=[]
 def add(name,ids,left,right):
  ids=sorted(ids)
  if not ids:return
  l,r=[[ (p[a] if a in p else diag[a])[k] for k in ids] for a in [left,right]]
  pairs.extend(pair(l,r,name,left+' - '+right,['success','physical','absolute','ok_direction','ok_target','ok_nonbond','ok_protein','collision_ok','connected','region_ok']))
 for m in 'abc':add('historical_REF_complete',hist,REF,'REF25_offline_'+m)
 add('previously_unassigned',sub,REF,old)
 for n in ('2-3','4-6','7+','all'):
  ids={k for k in dev if n=='all' or p[B][k]['stratum']==n}
  add('N'+n,ids,A,origp)
  add('N'+n,ids,C,A)
  add('N'+n,ids,REF,B)
  for actor,orig in ((B,orige),(A,origp)):
   for typ in ('cycle','tree','forest'):
    add('N'+n+'_old_'+typ,{k for k in ids if p[orig][k]['topology'].endswith(typ)},actor,orig)
  add('N'+n+'_same_ref_and_lock',{k for k in ids if val(p[C][k],'complete') and val(p[REF][k],'complete')},REF,C)
 for sd in [14317,28109,46703]:
  if NOISE in p:
   ids={k for k in p[NOISE] if k[1]==sd}
   add('seed'+str(sd),ids,NOISE,REF);add('seed'+str(sd),ids,FIFTY,NOISE)
 export(O/'checks/secondary_pairs.csv',pairs)
 guard=readj(O/'GEOMETRY_GUARDS.json')
 motion=[];alerts=[]
 for a in (A,B,C,REF,NOISE,FIFTY):
  if a not in p:continue
  for k,t in p[a].items():
   j=readj(O/'samples'/a/(str(t['id'])+'_'+str(t['seed'])+'.json'))
   steps=j['steps']
   if not val(t,'complete'):continue
   assert steps[-1]['post']==t['terminal']
   cnt=sum(x['switches'] for x in steps)
   assert cnt+j['decisions'][t['final_k']]['changes']==val(t,'changes')
   record=dict(arm=a,id=t['id'],seed=t['seed'],N=t['N'],parent=t['parent'],steps=len(steps),
        switches_during_motion=cnt,changed_at_terminal=j['decisions'][t['final_k']]['changes'],
        **{q:max(v[q] for v in steps) for q in ('ortho_det_max','reset_A','centroid_step_A','atom_step_A','max_radius_A')})
   motion.append(record)
   for v in steps:
    for w in v['warnings']:
     limit=guard['stages'][v['guard_phase']]
     z=readj(H/'samples'/('OLD18' if a==A else 'EDM25')/(str(t['id'])+'_'+str(t['seed'])+'.json'))
     alerts.append(dict(arm=a,id=t['id'],seed=t['seed'],step=v['k'],metric=w,actual=v[w],warning=limit['warning'][w],severe=limit['severe'][w],historical=z['steps'][v['k']][w],success=t['success'],region_ok=t['region_ok']))
 export(O/'checks/motion_checks.csv',motion)
 if alerts:export(O/'checks/alert_values.csv',alerts)
 report=[];qc=[];mx=0.;tot=0
 byarm=defaultdict(dict)
 with gzip.open(O/'structures/GRAPHS.jsonl.gz','rt') as fh:
  for line in fh:
   r=json.loads(line);byarm[r['arm']][r['name']]=r
 for a,g in p.items():
  assert len(g)==len(byarm[a])
  file=O/'structures'/(a+'.sdf')
  names=set();err=0.
  for mol in Chem.SDMolSupplier(str(file),sanitize=False,removeHs=False,strictParsing=True):
   assert mol is not None
   nm=mol.GetProp('_Name')
   assert nm not in names;names.add(nm)
   graph=byarm[a][nm]
   assert graph['seed']==int(mol.GetProp('seed')) and graph['id']==int(mol.GetProp('id'))
   x=mol.GetConformer().GetPositions()
   d=x-np.asarray(graph['world_A'])
   err=max(err,float(np.linalg.norm(d,axis=1).max()))
   assert all(mol.GetBondBetweenAtoms(e['atom_a'],e['atom_b']) is not None for e in graph['edges'])
  assert err<.0001 and len(names)==sum(val(r,'complete') for r in g.values())
  mx=max(mx,err);tot+=len(names)
  qc.append(dict(arm=a,sdf_count=len(names),max_atom_euclidean_A=err))
  for st in ('all','2-3','4-6','7+'):
   rr=[r for r in g.values() if st=='all' or r['stratum']==st]
   if not rr:continue
   info=dict(arm=a,stratum=st,n=len(rr),active_templates_changed=sum(val(t,'changes')>0 for t in rr),total_replacements=sum(val(t,'changes') for t in rr),
            fail_to_pass=sum(val(t,'success')>val(t,'last_success') for t in rr),pass_to_fail=sum(val(t,'success')<val(t,'last_success') for t in rr),
            physical_no_direction=sum(val(t,'physical') and not val(t,'ok_direction') for t in rr),
            nonbond_only_blocker=sum(val(t,'complete') and not val(t,'ok_nonbond') and all(val(t,f) for f in ['valid','connected','absolute','ok_protein','ok_overlap','region_ok']) for t in rr))
   info['physical_fail_with_nonbond']=sum(val(t,'complete') and not val(t,'physical') and not val(t,'ok_nonbond') for t in rr)
   info['physical_failed']=sum(1-val(t,'physical') for t in rr)
   info['same_endpoint_ref']=sum(val(t,'complete') and val(p[REF][grp(t)],'complete') and set(json.loads(t['output']))==set(json.loads(p[REF][grp(t)]['output'])) for t in rr)
   info['status']=dict(Counter(t['status'] for t in rr))
   if a.endswith(('_ORIG','_T2')):info['active_templates_changed']=info['total_replacements']=''
   report.append(info)
 export(O/'checks/sdf_readback.csv',qc)
 export(O/'checks/secondary_counts.csv',report)
 assert not (O/'STOP.json').exists()
 meta=readj(O/'checks/verification.json')
 assert sum(meta['records'].values())==tot
 meta.update(movements=sum(x["steps"] for x in motion),max_ortho_det_error=max(x["ortho_det_max"] for x in motion),strict_disk_readback_molecules=tot,max_atom_euclidean_A=mx,group_keys_valid=True,T1_subset_T2=True,old_REF_complete=len(hist),old_REF_recovered=len(sub),
   no_holdout=True,verified_sampler_sha=True)
 dump(O/'checks/verification.json',meta)
 print(json.dumps(meta))
if __name__=='__main__':extra()
