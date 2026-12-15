"""Independent arithmetic checks, raw SDF inventory and failure counts on the frozen denominator."""
from common_io import *
import gzip
from collections import Counter
def n(r,k):return int(r.get(k) or 0)
def one(d,key):return sum(n(v,key) for v in d)
def run():
 cfg=readj(O/'PROTOCOL.json');A,B,C,U=cfg['arms']
 for p,h in readj(O/'FROZEN.json').items():assert digest(O/p)==h,p
 for p,h in readj(O/'checks/engineering.json')['lock'].items():assert digest(O/p)==h,p
 for p,h in readj(O/'ENVIRONMENT.json')['source_sha256'].items():assert digest(p)==h,p
 data=listed(O/'PER_TRAJECTORY_RESULTS.csv');smiles=listed(O/'structures/SMILES.csv')
 assert len(data)==len(smiles)
 ids=[int(r['id']) for r in listed(O/'INPUT_MANIFEST.csv') if r['split']=='dev']
 assert ids==cfg['first32']+cfg['next96']
 wanted={(i,sd) for i in ids for sd in cfg['seeds']}
 assert len(wanted)==384
 arms=list(dict.fromkeys(r['arm'] for r in data));assert arms in [cfg['arms'],cfg['arms']+['REF25']]
 assert len(data)==len(wanted)*len(arms)
 panel={a:{(int(r['id']),int(r['seed'])):r for r in data if r['arm']==a} for a in arms}
 summary=listed(O/'SUMMARY.csv')
 per_arm={};changes=[]
 for a in arms:
  assert set(panel[a])==wanted
  r=list(panel[a].values());c=one(r,'complete')
  counts=Counter(z['status'] for z in r)
  v=next(y for y in summary if y['scope']=='all' and y['arm']==a)
  assert n(v,'n')==len(r)
  for k in ['valid','connected','success','complete','physical','region_ok','collision_ok','ok_direction','ok_target','absolute']:
   assert n(v,k)==one(r,k),(a,k)
  sdf=O/'structures'/f'{a}.sdf'
  assert sum(line=='$$$$\n' for line in sdf.open())==c
  assert len([x for x in smiles if x['arm']==a and x['record']])==c
  per_arm[a]=dict(completed=c,counts=dict(counts),steps=one(r,'steps'),warnings=one(r,'warnings'),fallbacks=one(r,'fallbacks'),heads=one(r,'heads'),
   max_atomic_step_A=max(float(v['max_atom_step_A'] or 0) for v in r),max_rotation_error=max(float(v['max_rigid_err'] or 0) for v in r))
  for item in r:
   if n(item,'complete'):
    assert n(item,'steps')==(17 if a==A else 24)
    assert n(item,'connector_nfe')=={A:10,B:10,C:0,U:9,'REF25':0}[a]
    assert n(item,'success')==int(all(n(item,k) for k in ['all_atoms','valid','connected','geometry','collision_ok','region_ok']))
    assert n(item,'physical')==int(all(n(item,k) for k in ['all_atoms','valid','connected','absolute','collision_ok','region_ok']))
    if a in [C,'REF25']:assert n(item,'locked_checks')==24 and item['last']==item['output']
   else:assert not n(item,'success') and not n(item,'physical') and not item['sdf']
 for key in sorted(wanted):
  old,onepass,lock,upd=[panel[a][key] for a in (A,B,C,U)]
  assert len({panel[a][key]['init'] for a in arms})==1
  el=n(onepass,'eligible')
  assert el==n(lock,'complete')
  if el:
   assert lock['output']==onepass['output'] and lock['start_graph']==upd['start_graph']==onepass['output_hash']
   assert lock['first_motion']==upd['first_motion'] and n(upd,'locked_checks')==3
   assert lock['init']!=onepass['terminal']
   assert n(lock,'success')==n(lock,'same_c_success') and n(onepass,'success')==n(onepass,'same_c_success')
  else:assert n(lock,'steps')==n(upd,'steps')==0
  for lhs,rhs in [(B,A),(C,B),(C,U),(U,B)]:
   l,r=panel[lhs][key],panel[rhs][key]
   mode='not_applicable'
   if el and n(upd,'complete'):
    mode='endpoint' if n(upd,'source_endpoint_changed') else 'template' if n(upd,'source_template_only_changed') else 'identical'
   changes.append(dict(id=key[0],seed=key[1],N=lock['N'],parent=lock['parent'],comparison=lhs+'-'+rhs,eligible=el,
     lock_vs_updated_output=mode,delta_success=n(l,'success')-n(r,'success'),delta_physical=n(l,'physical')-n(r,'physical'),
     left_status=l['terminal_state'],right_status=r['terminal_state'],left_failures=l['quality_failures'] or l['status'],
     right_failures=r['quality_failures'] or r['status'],left_graph=l['output_hash'],right_graph=r['output_hash']))
 with gzip.open(O/'structures/GRAPHS.jsonl.gz','rt') as f:
  for k,line in enumerate(f,1):
   z=json.loads(line);r=panel[z['arm']][z['id'],z['seed']]
   assert z['success']==n(r,'success') and z['output']==json.loads(r['output'])
   if n(r,'complete'):assert len(z['atom_fragment'])==len(z['xyz_world_A'])==len(z['xyz_local_A']) and len(z['edges'])==n(r,'edges')
  assert k==len(data)
 export(O/'TRANSITIONS.csv',changes)
 v=dict(validation='PASS',plans=len(data),per_arm=per_arm,parents=len(set(r['parent'] for r in data)),
        paired_sources=sum(n(z,'eligible') for z in panel[B].values()),same_initial_prediction_1_2=sum(panel[A][k]['start_graph']==panel[B][k]['start_graph'] for k in wanted),
        unchanged_core_on_build=True,lock_check='edge, option, masked graph, geometry targets each step, unchanged through output',prefix_3_4='all first 3 updates checked bitwise',clock=time.strftime('%F %T %z'))
 dump(O/'checks/verification.json',v)
 print(v)
if __name__=='__main__':run()
