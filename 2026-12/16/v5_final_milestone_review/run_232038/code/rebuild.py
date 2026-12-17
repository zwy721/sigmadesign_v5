from banklib import *
import sigmadesign5.templates as t
M=Path(os.environ['MIRROR'])
assert Path(t.__file__)==Path(os.environ['ROOT'])/'patch/sigmadesign5/templates.py'
assert sha(Path(t.__file__))==sha(M/'code/templates_fixed.py')
b=bank();ref=pt(M/'bodies_clean.pt');clean={}
assert set(b.groups)==set(ref) and len(ref)==3578
for k,v in ref.items():
 z=b._build(k);z['single_only']=True
 assert z.keys()==v.keys()
 for attr,q in z.items():
  assert (torch.equal(q,v[attr]) if torch.is_tensor(q) else q==v[attr]),(k,attr)
 clean[k]=z
torch.save(clean,O/'bodies_clean.pt')
write(C/'bank.json',dict(bodies=len(clean),directions=sum(len(z['tip']) for z in clean.values()),code=sha(Path(t.__file__)),new=sha(O/'bodies_clean.pt'),pinned=sha(M/'bodies_clean.pt'),all_fields_equal=True))
print(read(C/'bank.json'))
