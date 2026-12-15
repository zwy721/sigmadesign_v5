"""Allocation unit test. No test records or mock tensors are written to acquisition or training caches."""
import streams as s
from unittest.mock import patch
def test():
 s.index('train')
 def fake(folder):
  out={}
  pop=s.ids_for('train')
  if folder=='window':pop=pop[:256]
  for j,i in enumerate(pop):
   for sd in s.proto['train_seeds'][:1 if folder=='window' else 2]:
    ks=s.proto['training']['state_keys'][:(1 if j<5 else 6 if j<10 else 10)]
    out[s.pkey(i,sd)]={'id':i,'seed':sd,'steps':ks}
  return {'rows':out}
 with patch.object(s,'state_index',fake):
  for block in (1,2,3,4,6,10,20,30):
   a,m=s.schedule(block)
   b,n=s.schedule(block,'window')
   assert all(x['ctrl']==y['ctrl'] for x,y in zip(a,b))
   assert all(row[3]==0 for x in a for row in x['full'] if row[2]==0)
  print('quota, missing-prefix handling, CTRL invariance',m['full']['quota'],n['full']['quota'])
if __name__=='__main__':test()
