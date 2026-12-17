from probe import *
from review_io import *
from collections import Counter,defaultdict
from contextlib import ExitStack
from itertools import combinations
from tree_decode import domain
from rdkit import Chem
import networkx as nx
def topo(m):
 return ([(a.GetAtomicNum(),a.GetFormalCharge(),a.GetTotalNumHs(),a.GetIsAromatic(),a.GetIsotope(),a.GetNumRadicalElectrons()) for a in m.GetAtoms()],sorted((min(b.GetBeginAtomIdx(),b.GetEndAtomIdx()),max(b.GetBeginAtomIdx(),b.GetEndAtomIdx()),b.GetBondTypeAsDouble()) for b in m.GetBonds()))
def choose(b,v):
 if not v:return False
 dist=lambda r:float('inf') if r.get('min_nonbond_A') is None else r['min_nonbond_A']
 return bool(b['eligible'] and not b['success'] and v['complete'] and (v['success'] or dist(v)>dist(b)))
def audit(t,r,arm,raw):
 u=r['init'];mx=0.;m=0.;rn=0.;dt=0.
 assert len(t['steps'])==r['steps']
 for j,x in enumerate(t['steps']):
  g=spec(arm);k=g['start']+j
  assert x['pre']==u and x['k']==k and x['reset_A']==0
  assert x['ortho_det_max']<.001 and x['local_error_A']<.002
  for key,var in [('noise','noise'),('t','time'),('dt','dt')]:assert x[key]==g[var][k]
  for key in ['native_frame','reverse']:assert x[key]==rng(r['id'],r['seed'],k,key)
  a=gains()['alpha']['L'] if arm in proto['repulsion'] and x['t']<=.35 else 0.
  assert x['alpha']==a and x['dT_bound_A']<=.2 and x['dR_bound_rad']<=.12
  if a==0:assert x['rep_max']==0
  if arm in fixed and x['refresh']:assert edgehash(sample(r['id']),map(int,x['graph']))==r['locked_hash']
  mx=max(mx,x['ortho_det_max']);m=max(m,x['local_error_A']);dt=max(dt,x['dT_bound_A']);rn=max(rn,x['dR_bound_rad']);u=x['post']
 if r['complete']:
  assert r['terminal']==u and r['steps']==17-g['start']
  if arm in fixed:assert r['init']==raw[BASELINE]['terminal'] and r['locked_checks']==9
 else:assert r['status']=='source_disconnected' and r['steps']==0
 return dict(id=r['id'],arm=arm,seed=r['seed'],updates=r['steps'],heads=r['heads'],warnings=r['warnings'],max_so3=mx,max_local_A=m,max_extra_A=dt,max_extra_rad=rn,complete=r['complete'])
def graph_events(s,v,ob,m,sel,legacy):
 dist=Chem.GetDistanceMatrix(m,useBO=False,force=True)
 x=ob.core_pos;aa=s.ii;bb=s.jj
 cuts={tuple(sorted(s.atoms[e].tolist())):e for e in sel}
 clashes=[];folds=[]
 for w in (norm(x[aa]-x[bb])<1.60).nonzero().flatten().tolist():
  a,b=int(aa[w]),int(bb[w]);h=int(dist[a,b])
  if h==1:continue
  clashes.append([a,b,h,float(norm(x[a]-x[b]))])
  if h!=2 or not legacy:continue
  for hub in np.flatnonzero((dist[a]==1)&(dist[b]==1)).tolist():
   for peer,other in [(a,b),(b,a)]:
    e=cuts.get(tuple(sorted([hub,peer])))
    if e is None or s.f[other]!=s.f[hub]:continue
    side=s.atoms[e].tolist().index(hub);f=int(s.f[hub]);key=s.keys[f]
    cand=int(s.l.options[e][sel[e],side]);idx=cand-s.l.candidate_offsets[f]
    if (key,idx) in masked:
     r=masked[key,idx];ref=reject[r['row_id'],r['order_id'],r['port']]
     folds.append(dict(body=key,hub=hub,peer=peer,other=other,idx=idx,donor=r['row_id'],order=r['order_id'],shift=float(ref['max_angle_shift_deg']),donor_deg=float(ref['min_13_angle_donor']),mapped_deg=float(ref['min_13_angle_mapped']),tip_A=float(norm(ob.tips[cand]-x[other])),actual_A=float(norm(x[a]-x[b])),cos=float(unit(ob.tips[cand]-x[hub])@unit(x[peer]-x[hub]))))
 return dict(hop2=sum(h==2 for a,b,h,d in clashes),hop3=sum(h==3 for a,b,h,d in clashes),hop4plus=sum(4<=h<1e6 for a,b,h,d in clashes),unlinked=sum(h>=1e6 for a,b,h,d in clashes),mirror_pairs=len(folds),folds=json.dumps(folds),contacts=json.dumps(clashes),atom_pairs=json.dumps(sorted(cuts)))
def verify_sdf(path,exp):
 err=[];seen=set()
 if not exp:assert not path.stat().st_size;return dict(arm=path.stem,records=0,max_A=0)
 for m in Chem.SDMolSupplier(str(path),sanitize=True,removeHs=False,strictParsing=True):
  assert m is not None,path
  name=m.GetProp('_Name');assert name not in seen;seen.add(name)
  sig,x=exp[name];assert topo(m)==sig,(path,name)
  err.append(np.linalg.norm(m.GetConformer().GetPositions()-x,axis=1).max())
 assert seen==set(exp) and max(err)<.0001
 return dict(arm=path.stem,records=len(seen),max_A=max(err),graph_errors=0)
def independently(s,v,sel,ob,m,q):
 # Independent geometry and pass definitions, in the model-local frame.
 x=ob.core_pos.numpy().astype(float);t=ob.tips.numpy().astype(float)
 f=s.f.numpy();p=s.p.numpy().astype(float);atoms=s.atoms.numpy()
 pairs={tuple(sorted(atoms[e])) for e in sel}
 cross=[np.linalg.norm(x[i]-x[j]) for i,j in combinations(range(len(x)),2) if f[i]!=f[j]]
 nonbond=[np.linalg.norm(x[i]-x[j]) for i,j in combinations(range(len(x)),2) if f[i]!=f[j] and (i,j) not in pairs]
 pocket=np.linalg.norm(x[:,None]-p,axis=-1)
 d=[];e0=[];bad=0
 for k,j in sel.items():
  a,b=atoms[k];u,w=s.l.options[k][j,:2].tolist()
  D=x[b]-x[a];dist=np.linalg.norm(D)
  tgt=(np.linalg.norm(t[u]-x[a])+np.linalg.norm(t[w]-x[b]))/2
  d.append(dist);e0.append(abs(dist-tgt))
  def wrong(i,port,vec):
   dr=t[port]-x[i];return s.rank[f[i]]>=2 and (dr@vec)/(max(np.linalg.norm(dr),1e-6)*max(dist,1e-6))<.35
  bad+=int(wrong(a,u,D) or wrong(b,w,-D))
 g=nx.Graph();g.add_nodes_from(range(s.n));g.add_edges_from((f[a],f[b]) for a,b in pairs)
 center=p.mean(0);radius=.85*np.sqrt(np.mean(np.sum((p-center)**2,axis=1)))
 region=all(np.linalg.norm(v['T'][j].numpy()*SCALE-center)<=radius+1 and pocket[f==j].min()<=5 for j in range(s.n))
 valid=Chem.SanitizeMol(Chem.Mol(m),catchErrors=True)==Chem.SanitizeFlags.SANITIZE_NONE and all(c0<=s.cap[k] for k,c0 in Counter(n for pair in pairs for n in pair).items())
 conn=nx.is_connected(g);nb=min(nonbond,default=9)>=1.60;prot=pocket.min()>=1.5;ov=min(cross,default=9)>=1.10
 ok=conn and valid and nb and prot and ov and region and all(1.10<=h<=2. for h in d)
 target=max(e0,default=0)<=.35
 result=dict(connected=conn,ok_nonbond=nb,ok_overlap=ov,ok_protein=prot,ok_target=bool(d) and target,ok_direction=bool(d) and not bad,region_ok=region,physical=bool(d) and ok,success=ok and target and not bad)
 for k,val in result.items():assert int(val)==q[k],(s.i,k,val,q[k])
 assert q['nonbond_clashes']==sum(a<1.6 for a in nonbond) and q['pocket_clashes']==(pocket<1.50).sum()
 if e0:assert abs(q['pred_MAE']-np.mean(e0))<1e-5
def main(legacy):
 global masked,reject
 masked={(r['body'],int(r['idx'])):r for r in listed(MIRROR/'checks/mask.csv')}
 reject={(r['row_id'],r['order_id'],r['port']):r for r in listed(MIRROR/'checks/rejected_orders.csv')}
 guardfiles();c.archive=PREV;setup('cpu',False);activate(BASELINE)
 if not legacy:select_bank(BASELINE)
 source=PREV if legacy else O;part='historical' if legacy else 'new'
 selected=oldarms(O.name) if legacy else tarms(O.name)+[SP]
 records=[];auditrows=[];cross=[];expected=defaultdict(dict);summary=[]
 if legacy:
  archive={(int(r['id']),int(r['seed']),r['arm']):r for r in listed(PREV/'PER_TRAJECTORY_RESULTS.csv')}
  assert digest(PREV/'PER_TRAJECTORY_RESULTS.csv')==proto['assets']['hashes']['PER_TRAJECTORY_RESULTS.csv']
 with ExitStack() as st:
  files={a:st.enter_context(open(O/'structures'/(a+'.sdf'),'w')) for a in selected}
  for i in proto['test']+proto['singles']:
   s=sample(i);g=rows[i]
   frame=saved(PREV/'frames'/f'{i}.pt');ax=frame['axes'].double();origin=frame['origin'].double()
   assert (ax.T@ax-torch.eye(3)).abs().max()<1e-6
   for sd in proto['seeds']:
    TT0,RR=prior(i,sd,False);init=hash_t(TT0,RR)
    raw={};selection={};state={};matrix={}
    if legacy:
     for a in selected:
      ar=archive[i,sd,a];key=ar['selected'] or a
      selection[a]=(key,int(ar['trigger'] or 0),int(ar['adopt'] or 0))
    else:
     for a in arms:
      path=loc(a,i,sd)
      if a==SP and not path.exists():continue
      it=readj(path);assert it['protocol']==version
      r=it['row'];raw[a]=r
      if a==BASELINE:assert r['init']==init
      auditrows.append(audit(it,r,a,raw))
      selection[a]=(a,0,0)
     b=raw[BASELINE];trigger=bool(b['eligible'] and not b['success'])
     assert trigger==(SP in raw)
     for dest,suffix in [(FINAL,SP),(DENSE,W)]+([(ZU,ZERO)] if ZERO in raw else []):
      take=trigger and choose(b,raw.get(suffix))
      selection[dest]=(suffix if take else BASELINE,int(trigger),int(take))
    for key,_,_ in set(selection.values()):
     path=source/'samples'/key/pkey(i,sd);rec=readj(path.with_suffix('.json'))
     assert rec['protocol']==(proto['old_protocol'] if legacy else version)
     r=rec['row']
     if legacy and key in [ORIG,TREE,OPEN]:assert r['init']==init
     if not r['complete']:
      assert r['status']=='source_disconnected';state[key]=(r,None,{});continue
     v=saved(path.with_suffix('.pt'));sel=v['output']
     assert v['protocol']==rec['protocol'] and hash_t(v['T'],v['R'])==r['terminal']
     ob=pose(s,v['T'],v['R'],17);assert torch.equal(ob.core_pos,v['core_A'])
     q=rawscore(s,SimpleNamespace(**v),sel,ob)
     for k,x in q.items():assert r[k]==x,(i,sd,key,k,r[k],x)
     world=ob.core_pos.double()@ax.T+origin
     assert torch.allclose((world-origin)@ax,ob.core_pos.double(),atol=1e-7,rtol=1e-7)
     mol=assess.compose(s,sel,world);Chem.SanitizeMol(mol)
     independently(s,v,sel,ob,mol,q)
     ev=graph_events(s,v,ob,mol,sel,legacy)
     assert sum(ev[k] for k in ['hop2','hop3','hop4plus','unlinked'])==q['nonbond_clashes']
     ev.update(cycles=len(sel)+q['components']-s.n,raw_region_ok=q['region_ok'])
     state[key]=(r,(mol,world.numpy(),v),ev)
    for a,(key,trigger,take) in selection.items():
     r,z,ev=state[key]
     cols=['id','parent','seed','complex','N','stratum','status','complete','eligible','steps','heads','warnings','region_ok','connected','physical','success','ok_nonbond','ok_protein','ok_overlap','ok_target','ok_direction','min_nonbond_A','min_pocket_A','pocket_clashes','nonbond_clashes','bad_length','bad_direction','n_targets_bad','pred_MAE','max_radius_A','max_nearest_pocket_A','wall_radius_A','escaped','short','long','valid','hard_overlaps','terminal','output','output_hash','components','ortho_error','det_error']
     rr={k:r.get(k) for k in cols};rr.update(ev)
     rr.update(arm=a,selected=key,trigger=trigger,adopt=take,source=part,panel=g['panel'],prior=init,eligible=int(r.get('eligible',0)))
     for k in metrics:rr['raw_'+k]=int(r.get(k,0));rr[k]=int(rr['raw_'+k] and rr['eligible'])
     for k in ['connector_seen','OFFICIAL_C0_UNSEEN_STRICT','OFFICIAL_C0_UNSEEN_PARENT','C0_SEEN']:rr[k]=int(g.get(k) or 0)
     if legacy:
      ar=archive[i,sd,a]
      for k in metrics+['complete','eligible']:assert rr[k]==int(ar[k]),(a,i,sd,k,rr[k],ar[k])
      rr['closed']=ar.get('closed','')
     if z:
      mol,x,_=z;name=f'{a}_{i}_{sd}';rr['sdf_name']=name;mol.SetProp('_Name',name);mol.GetConformer().Set3D(True)
      fs=files[a];fs.write(Chem.MolToMolBlock(mol,kekulize=True))
      for k in ['arm','selected','id','seed','parent','N','status','connected','physical','success','output_hash']:
       fs.write(f'>  <{k}>\n{rr[k]}\n\n')
      fs.write('>  <FRAME>\nprotein world angstrom\n\n$$$$\n')
      expected[a][name]=topo(mol),x
     records.append(rr);matrix[a]=rr
    if not legacy and SP in raw:
     l=state[SP][1][2];h=state[W][1][2]
     cross.append(dict(id=i,seed=sd,parent=g['parent'],N=s.n,hash_equal=int(raw[SP]['terminal']==raw[W]['terminal']),max_A=float(norm(l['core_A']-h['core_A']).max()),selected_equal=int(selection[FINAL][2]==selection[DENSE][2]),success_delta=matrix[FINAL]['success']-matrix[DENSE]['success'],physical_delta=matrix[FINAL]['physical']-matrix[DENSE]['physical']))
 for a in selected:summary.append(verify_sdf(O/'structures'/(a+'.sdf'),expected[a]))
 export(O/'checks'/(part+'_scores.csv'),records)
 export(O/'checks'/(part+'_sdf.csv'),summary)
 print(part,len(records),summary)
 if not legacy:
  export(O/'checks/trace_audit.csv',auditrows);export(O/'checks/sparse_comparison.csv',cross)
  assert sum(t['updates'] for t in auditrows)==sum(v['steps'] for v in map(json.loads,open(O/'logs/performance.jsonl')))
if __name__=='__main__':main(sys.argv[1]=='old')
