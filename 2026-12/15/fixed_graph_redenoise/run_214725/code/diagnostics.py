"""Cross-check diagnostic conditions and classify paired failures; all inference is already frozen."""
from common_io import *
from collections import Counter
def run():
 for path,sha in readj(O/'checks/reference_lock.json')['sha'].items():assert digest(O/path)==sha
 ref=readj(O/'checks/reference_endpoints.json')
 rec=listed(O/'PER_TRAJECTORY_RESULTS.csv')
 ed=listed(O/'structures/CONNECTIONS.csv')
 idx={}
 for e in ed:
  idx.setdefault(e['name'],set()).add((int(e['atom_a']),int(e['atom_b']),e['bond']))
 for r in rec:
  if r['arm']=='REF25' and r['complete']=='1':
   name='REF25_'+r['id']+'_'+r['seed']
   assert idx[name]==set(map(tuple,ref[r['id']]))
 panels={a:{(r['parent'],r['seed']):r for r in rec if r['arm']==a} for a in {r['arm'] for r in rec}}
 assert all(len(p)==384 for p in panels.values())
 A,B,C,U=readj(O/'PROTOCOL.json')['arms']
 R='REF25'
 detail=[];results=[]
 for key in panels[B]:
  allrows={a:v[key] for a,v in panels.items()}
  x,y,z,diag=[allrows[a] for a in (B,C,U,R)]
  rec0={k:x[k] for k in ['id','parent','seed','N','stratum']}
  truth=set(map(tuple,ref[x['id']]))
  pred=idx.get(B+'_'+x['id']+'_'+x['seed'],set())
  rec0.update(source_ok=int(x['eligible']),diagnostic_ok=int(diag['complete']),
     ref_identical=int(truth==pred),n_reference=len(truth),n_pred=len(pred),
     missed=len(truth-pred),extra=len(pred-truth),ref_symmetric=x['exact_sym'],
     c_vs_d='unavailable' if z['complete']=='0' else 'endpoints_changed' if z['source_endpoint_changed']=='1' else 'templates_changed' if z['source_template_only_changed']=='1' else 'same')
  for name,record in allrows.items():
   rec0[name+'_state']=record['terminal_state']
   rec0[name+'_failures']=record['quality_failures'] if record['complete']=='1' else record['status']
   rec0[name+'_success']=record['success']
  detail.append(rec0)
 scopes={'all':detail,'eligible':[r for r in detail if r['source_ok']],
         'rejected_source':[r for r in detail if not r['source_ok']]}
 both=[r for r in detail if r['source_ok'] and r['diagnostic_ok']]
 scopes.update(common_ref=both,common_ref_identical=[r for r in both if r['ref_identical']],
   common_ref_symmetry_only=[r for r in both if not r['ref_identical'] and r['ref_symmetric']=='1'],
   common_ref_different=[r for r in both if r['ref_symmetric']=='0'],
   gained_from_rerun=[r for r in both if r[C+'_success']=='1' and r[B+'_success']=='0'],
   lost_from_rerun=[r for r in both if r[C+'_success']=='0' and r[B+'_success']=='1'])
 for st in ['2-3','4-6','7+']:scopes['N'+st+'_common_ref']=[r for r in both if r['stratum']==st]
 for mode in ['endpoints_changed','templates_changed','same']:
  scopes['final_'+mode]=[r for r in detail if r['c_vs_d']==mode]
 for scope,entries in scopes.items():
  for arm in [A,B,C,U,R]:
   ex=[panels[arm][r['parent'],r['seed']] for r in entries]
   def count(k):return sum(int(r[k] or 0) for r in ex)
   complete=[r for r in ex if r['complete']=='1']
   results.append(dict(scope=scope,arm=arm,planned=len(ex),complete=len(complete),success=count('success'),physical=count('physical'),
        disconnected=len(complete)-count('connected'),fail_absolute=len(complete)-count('absolute'),
        fail_collision=len(complete)-count('collision_ok'),fail_direction=len(complete)-count('ok_direction'),fail_target=len(complete)-count('ok_target'),
        fail_region=len(complete)-count('region_ok'),physical_not_success=count('physical')-count('success'),
        physical_fail_direction=sum(r['physical']=='1' and r['ok_direction']=='0' for r in complete),
        physical_fail_target=sum(r['physical']=='1' and r['ok_target']=='0' for r in complete),
        terminal_template_win=sum(r['template_only_change']=='1' and r['last_success']=='0' and r['success']=='1' for r in complete),
        terminal_template_loss=sum(r['template_only_change']=='1' and r['last_success']=='1' and r['success']=='0' for r in complete)))
 export(O/'MECHANISM.csv',results);export(O/'checks/paired_failures.csv',detail)
 alerts=[];totals=Counter()
 for r in rec:
  a=r['arm']
  d=readj(O/'samples'/a/(r['id']+'_'+r['seed']+'.json'))
  for v in d['steps']:
   totals[a]+=1
   for m in v['warnings']:
    g=readj(O/'GEOMETRY_GUARDS.json')['stages'][v['guard_phase']]
    alerts.append(dict(arm=a,id=r['id'],seed=r['seed'],step=v['k'],time=v['t'],measure=m,value_A=v[m],
      warning_A=g['warning'][m],severe_A=g['severe'][m],terminal_state=r['terminal_state']))
 export(O/'checks/WARNINGS.csv',alerts)
 print('verified motions',dict(totals),'alerts',len(alerts))
if __name__=='__main__':run()
