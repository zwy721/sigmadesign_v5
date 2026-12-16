from banklib import *
import importlib.util,sys
snippet='''
def _compatible_order(core, molecule, source, q, order, rotation, rmsd, delta, multiple):
    """Preserve complete donor states. Do not reject an intrinsically acute donor."""
    inverse = np.argsort(order)

    def geometry(v, neighbors):
        cosine = (neighbors @ v) / (np.linalg.norm(neighbors, axis=1) * np.linalg.norm(v))
        angles = np.degrees(np.arccos(np.clip(cosine, -1., 1.)))
        return angles, np.linalg.norm(neighbors - v, axis=1).min()

    for port in core.ports:
        anchor = port.anchor
        linked = [n.GetIdx() for n in molecule.GetAtomWithIdx(anchor).GetNeighbors()]
        if not linked:
            continue
        tip = np.asarray(port.dummy) - source[anchor]
        before, dist0 = geometry(tip, source[linked] - source[anchor])
        after, dist1 = geometry(tip @ rotation, q[inverse[linked]] - q[inverse[anchor]])
        shift = np.abs(after - before).max()
        if not np.isfinite(shift):
            raise ValueError("Invalid port geometry")
        # A unique mapping cannot be a permutation artifact. For an acute
        # angle in another conformer, allow for one full tip merge radius.
        acute = after.min() < 80. <= before.min() and (multiple or dist1 < 1.75 + MERGE_ANGSTROM)
        if shift > 10. and (acute or dist1 < 1.75 <= dist0):
            return False
        if multiple and shift > 25. and (delta > 0.16 or rmsd > 0.30):
            return False
    return True

'''
src=Path('sigmadesign5/templates.py').read_text()
mod=src.replace('class TemplateBank:',snippet+'\nclass TemplateBank:').replace('            for order, rotation in zip(orders, rotations):','''            errors = np.sqrt(np.square(source[orders] @ rotations - q).sum(axis=2).mean(axis=1))
            for order, rotation, rmsd in zip(orders, rotations, errors, strict=True):
                if not _compatible_order(core, self.molecules[row_id], source, q, order, rotation,
                                         rmsd, rmsd - errors.min(), len(orders) > 1):
                    continue''')
dst=O/'code/templates_fixed.py'
dst.write_text(mod)
import templates_fixed as fixed
b=bank()
old=pt(F/'bodies.pt');assert set(b.groups)==set(old)
ban=defaultdict(set)
for r in listed(C/'rejected_orders.csv'):ban[int(r['row_id'])].add(int(r['order_id']))
# Attach original row/order provenance to the merged representative, without editing the release.
trace=src.replace('for order, rotation in zip(orders, rotations):','for j, (order, rotation) in enumerate(zip(orders, rotations)):').replace('patterns.append([])','patterns.append([]); provenance[state]=(row_id,j)').replace('origins.append(dict(kind=', 'representatives.append(provenance[donors[i][1]]); origins.append(dict(kind=')
g={};exec(compile(trace,'trace_old','exec'),g)
clean={};masked={};log=[];detail=[];n=0;sc=Counter();proof=[]
for key,z in old.items():
 g['provenance']={};g['representatives']=[]
 raw=g['TemplateBank']._build(b,key)
 for k,y in raw.items():
  if torch.is_tensor(y):assert torch.equal(y,z[k]),(k,key)
  else:assert y==z[k],(k,key)
 y=fixed.TemplateBank._build(b,key);y['single_only']=True
 clean[key]=y
 for k in ['q','edge','attr','permutations','x']:assert torch.equal(z[k],y[k]),key
 keep=[]
 for r in b.groups[key]:
  core=b.library.cores[r];s=core.xyz.double().numpy();q=z['q'].double().numpy()
  orders=atom_orders(b.molecules[r],b.reference_mol(key));rots=alignment(s[orders],np.broadcast_to(q,s[orders].shape))
  err=np.sqrt(np.square(s[orders]@rots-q).sum(axis=2).mean(axis=1))
  for j,(o,rot,e) in enumerate(zip(orders,rots,err)):
   assert fixed._compatible_order(core,b.molecules[r],s,q,o,rot,e,e-err.min(),len(orders)>1)==(j not in ban[r])
 for j,(r,i) in enumerate(g['representatives']):
  if i in ban[r]:
   detail.append(dict(body=key,idx=j,row_id=r,order_id=i,port=z['origins'][j]['port']))
   keep.append(j)
 masked[key]=keep
 def pats(z):
  loc=np.repeat(z['site'].numpy(),np.diff(z['offsets']))
  return {tuple(sorted((int(loc[i]),*z['codes'][i].tolist()) for i in p)) for p in z['patterns']}
 before,after=map(pats,[z,y])
 assert after<=before
 log.append(dict(body=key,old=len(z['tip']),masked=len(keep),new=len(y['tip']),old_patterns=len(z['patterns']),new_patterns=len(y['patterns']),lost_chemical_patterns=len(before-after),lost_sites=len(z['site'])-len(y['site'])))
 if before-after:proof.append(dict(body=key,lost=list(before-after)))
 n+=1
 if n%500==0:print(n)
export(C/'catalog.csv',log);export(C/'mask.csv',detail);write(C/'lost_states.json',proof)
print('lost',len(proof),'mask',len(detail))
torch.save(clean,O/'bodies_clean.pt');write(O/'mask.json',masked)
