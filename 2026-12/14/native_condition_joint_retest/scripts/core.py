"""Read-only, real-atom connector view. No label or reference geometry inputs."""
from shared import *
from sigmadesign5.connection_input import HPARAMS,Observation
import sigmadesign5.net.model as equiv
from sigmadock.diff import so3_utils as so
from logit_d import occupancy,greedy
from rdkit import Chem,rdBase
from functools import lru_cache
from types import SimpleNamespace
import hashlib,time,math,copy,sys
from scipy.special import expit
rdBase.DisableLog('rdApp.warning')
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
archive=Path('2026-12/14/joint_docking_connection_validation')
cfg=read(out/'CONFIG_FROZEN.yaml')
rows={int(x['id']):x for x in csv.DictReader(open(out/'INPUT_MANIFEST.csv'))}
ts=torch.linspace(1.,.001,18)**3
ns=torch.linspace(.1**.5,0.,18)**2
assert SCALE==2.7 and pol=={k:cfg['final'][k] for k in pol}
def load(path):return torch.load(path,weights_only=True,map_location='cpu')
def sid(i,mode,seed,k,stream):
 return int.from_bytes(hashlib.sha256(f'v1/{i}/{mode}/{seed}/{k}/{stream}'.encode()).digest()[:4],'little')
def hash_t(*tensors):
 h=hashlib.sha256()
 for x in tensors:h.update(x.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def setup(device='cpu',net=True):
 global enc,dec,d,layouts,refs,dev
 dev=torch.device(device)
 assert all(sha(out/k)==v for k,v in read(out/'FROZEN.json').items())
 env=read(out/'ASSETS.json')
 for p in [ck,paths()['checkpoint'],fix/'bodies.pt',fix/'adapted_refs.json']:assert sha(p)==env['assets'][str(p)]
 layouts=Layouts(load(fix/'bodies.pt'));refs=read(fix/'adapted_refs.json')
 if net:
  enc,dec=models();dec.requires_grad_(False);d=enc.native
  enc.to(dev);dec.to(dev)
  if dev.type=='cuda':d.diffuser._so3_diffuser.set_device(dev)
  assert not any(p.requires_grad for m in [enc,dec] for p in m.parameters())
  assert not any(m.training for m in [enc,dec])
  assert d.model.rel_distance
  print('runtime',device,d.rot_score_method,d.rot_score_scaling,d.reverse_rotations,SCALE,flush=True)
def combined(keys):
 mol=Chem.Mol(bytes.fromhex(refs[keys[0]]))
 for k in keys[1:]:mol=Chem.CombineMols(mol,Chem.Mol(bytes.fromhex(refs[k])))
 mol.RemoveAllConformers();mol.UpdatePropertyCache(strict=True)
 return mol
def norm(x):return torch.linalg.vector_norm(x,dim=-1)
def unit(x):return x/norm(x).clamp_min(1.e-6)[...,None]
@lru_cache(5)
def sample(i):
 fp=archive/'inputs'/f'{i}.pt'
 assert sha(fp)==rows[i]['input_sha']
 r=load(fp);assert set(r)=={'keys','graph','element'}
 keys=tuple(r['keys']);l=layouts.get(keys);n=len(keys);f=l.atom_fragment
 assert torch.equal(f[l.edge[0]],f[l.edge[1]])
 assert not len(l.pairs) or l.allowed[:,:2].all() and not l.allowed[:,2:].any()
 pk=SimpleNamespace(graph=r['graph'],xyz=r['graph']['pos'])
 p=pk.xyz[(r['element']>1)&pk.graph['mask']&(pk.graph['node_entity']==HPARAMS.get_node_idx('protein_atom'))]
 center=p.mean(0);radius=.85*float((p-center).square().sum(1).mean().sqrt())
 mol=combined(keys);assert mol.GetNumAtoms()==len(f)
 cap=np.array([a.GetTotalNumHs() for a in mol.GetAtoms()])
 a=l.site_atom[l.pairs]
 opts=torch.cat(l.options) if l.options else torch.empty(0,3,dtype=torch.long)
 count=[len(x) for x in l.options];off=np.r_[0,np.cumsum(count)].astype(int)
 col=torch.repeat_interleave(torch.arange(len(count)),torch.tensor(count,dtype=torch.long))
 lengths=norm(l.tips-l.q[l.site_atom[l.candidate_site]])
 target=lengths[opts[:,:2]].mean(1)
 ai,aj=torch.triu_indices(len(f),len(f),offset=1)
 cross=f[ai]!=f[aj];ii=ai[cross];jj=aj[cross]
 assert float(torch.stack([b['q'].mean(0).norm() for b in l.bodies]).max())<.0001
 st=place(l,pk,torch.eye(3).expand(n,-1,-1),torch.zeros(n,3),ts[0]).graph
 assert (st.frag_idx_map[:len(pk.xyz)]==-1).all() and torch.equal(st.frag_idx_map[len(pk.xyz):],f)
 assert not torch.isin(st.edge_entity,torch.tensor(HPARAMS.get_edge_group_indices('boundary'))).any()
 return SimpleNamespace(i=i,l=l,keys=keys,f=f,n=n,atoms=a,opt=opts,off=off,count=count,col=col,lengths=lengths,
  target=target,cap=cap,mol=mol,pk=pk,p=p,center=center,radius=radius,ii=ii,jj=jj,
  static=st,tipf=f[l.site_atom[l.candidate_site]],rank=torch.tensor([b['rank'] for b in l.bodies]))
def pose(s,T,R,k):
 def xyz(q,f):return (R[f]@q.unsqueeze(-1)).squeeze(-1)+SCALE*T[f]
 x=xyz(s.l.q,s.f);tips=xyz(s.l.tips,s.tipf)
 # Reuse only constant local edges and descriptors. Refresh ref_pos AND pos_0/pos_t.
 g=copy.copy(s.static);g.ref_pos=torch.cat((s.pk.xyz,x))
 return Observation(s.l,g,x,tips,s.pk.xyz,ts[k])
def connector_features(batch,stream,k):
 # Match the original random edge-frame initialization per graph, independent of batch order.
 b=enc.graph(batch)
 src,dst=b.edge_index
 assert (b.batch[src]==b.batch[dst]).all()
 assert torch.equal(b.pos_t,b.pos_0) and torch.equal(b.ref_pos/SCALE,b.pos_t)
 groups=b.batch[src[b.mask[src]&b.mask[dst]]]
 splits=[torch.where(groups==i)[0].to(dev) for i in range(len(batch))]
 base_init=equiv.init_edge_rot_mat
 def frame(x):
  out=x.new_empty((len(x),3,3))
  for ix,seed in zip(splits,stream):
   torch.manual_seed(seed)
   out[ix]=base_init(x[ix])
  return out
 equiv.init_edge_rot_mat=frame
 h=[]
 def hook(m,args,y):h.append(y[:,0,:])
 assert len(d.model.lmax_list)==1
 handle=d.model.norm.register_forward_hook(hook)
 try:
  times=ts[k].expand(len(batch)).to(dev)
  y,idx=d._compute_forces(b.to(dev),times)
 finally:
  handle.remove();equiv.init_edge_rot_mat=base_init
 assert torch.isfinite(y).all()
 sizes=[len(o.core_pos) for o in batch]
 expected=[];offset=0
 for ob in batch:
  offset+=len(ob.pocket_pos);expected.extend(range(offset,offset+len(ob.core_pos)));offset+=len(ob.core_pos)
 assert torch.equal(idx.cpu(),torch.tensor(expected))
 return list(zip(y.cpu().split(sizes),h[0].split([len(o.graph.x) for o in batch])))
def heads(s,ob,h):
 if not len(s.atoms):return np.empty(0,np.float32),[]
 ctx,=dec([ob],[h]);b=dec.predict_bonds(ctx)[:,:2]
 diff=b[:,1]-b[:,0]
 # Vectorized v5 template heads, canonical edge and option order.
 blocks=torch.cat((s.l.pairs[s.col],s.opt),1).to(dev)
 scores=[]
 for block in blocks.split(8192):
  a,v,i,j,t=block.T
  scores.append(.5*(dec._template_score(ctx,a,v,i,j,t)+dec._template_score(ctx,v,a,j,i,t)))
 z=torch.cat(scores)
 both=torch.cat((diff,z)).cpu().numpy()
 if not np.isfinite(both).all():raise ValueError('nonfinite logits')
 return both[:len(b)],np.split(both[len(b):],s.off[1:-1])
def params(s,ids,x,y):
 a,b=s.atoms[s.col[ids]].T;u,v=s.opt[ids,:2].T
 dx=x[b]-x[a];dir=unit(dx)
 return norm(dx),s.target[ids],(dir*unit(y[u]-x[a])).sum(1),(-dir*unit(y[v]-x[b])).sum(1)
