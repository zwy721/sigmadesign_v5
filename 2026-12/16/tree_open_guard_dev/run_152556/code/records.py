from analysis_io import *
from tree_decode import domain,assign,forest,forest_open,open_components,capacity
metrics='success physical connected collision_ok ok_nonbond ok_protein ok_overlap absolute ok_direction ok_target region_ok geometry valid all_atoms'.split()
hashes={a:{f:h for h,f in (line.split('  ',1) for line in (a/'SAMPLES.sha256').read_text().splitlines())} for a in [H,W]}
def record(a,i,sd):
 p=H if a in [BASE,'REF25_REFRESH_T'] else W if a==ORW else O
 f=Path('samples')/a/pkey(i,sd)
 def read(ext):
  x=f.with_suffix(ext)
  if p!=O:assert digest(p/x)==hashes[p][str(x)],x
  return saved(p/x) if ext=='.pt' else readj(p/x)
 obj=read('.json');r=obj['row']
 assert r['id']==i and r['seed']==sd and r['arm']==a
 assert obj['protocol']==(proto['archives'][rel(p/'PROTOCOL.json')] if p!=O else version)
 if not r['complete']:return obj,None
 st=read('.pt')
 assert st['protocol']==obj['protocol'] and (st['id'],st['seed'])==(i,sd)
 assert hash_t(st['T'],st['R'])==r['terminal']==obj['steps'][-1]['post']
 assert st['output']==assess.signature(json.loads(r['output']))
 s=sample(i);check(s,st['output'])
 assert torch.equal(validate(s,st['T'],st['R'])[0],st['core_A'])
 return obj,st
def tasks():
 for i in proto['first32']+proto['next96']:
  for sd in proto['seeds']:yield i,sd
def zeros(s):return [np.zeros(n) for n in s.count]
def closed(s,sel):
 # Independent full-forest DP, including isolated components.
 y=nx.Graph();y.add_nodes_from(range(s.n));y.add_edges_from(s.f[s.atoms[e]].tolist() for e in sel)
 parts=list(nx.connected_components(y))
 if len(parts)==1:return '()',0,0,0
 own={f:j for j,part in enumerate(parts) for f in part}
 z=zeros(s);ok=set();caps=set()
 for e,(a,b) in enumerate(s.f[s.atoms].tolist()):
  u,v=own[a],own[b]
  if u==v:continue
  if not capacity(s,[*sel,e]):continue
  caps.update([u,v])
  if u in ok and v in ok:continue
  if assign(s,[*sel,e],z) is not None:ok.update([u,v])
 assert len(parts)-len(ok)==len(open_components(s,sel))
 return str(tuple(sorted(map(len,parts)))),len(parts)-len(ok),int(not ok),len(parts)-len(caps)
def policy(base,rw):
 if not base.get('connected') or not base.get('buildable',1):return rw,0,0
 if base['success']:return base,0,0
 use=int(rw['complete'] and (rw['success'] or (rw.get('min_nonbond_A') or 0)>(base.get('min_nonbond_A') or 0)))
 return (rw if use else base),1,use
