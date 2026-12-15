"""Concordance check only. These CSVs never feed the main inference or its estimates."""
from common_io import *
def compare():
 output=[]
 for folder in ['dev0_C0','dev1_C0']:
  for x in listed(PREV/'samples'/folder/'results.csv'):
   p=O/'samples/OLD18'/(x['id']+'_'+x['seed']+'.json')
   d=readj(p);r=d['row']
   assert r['id']==int(x['id']) and r['parent']==int(x['parent']) and r['seed']==int(x['seed'])
   output.append(dict(id=x['id'],parent=x['parent'],seed=x['seed'],N=r['N'],history=folder,init_equal=int(x['init']==r['init']),
     output_equal=int(json.loads(x['output'])==d['output']),terminal_bits_equal=int(x['terminal']==r['terminal']),
     old_success=int(x['success']),rerun_success=r['success'],old_physical=int(x['physical']),rerun_physical=r['physical']))
 assert len(output)==len({(r['parent'],r['seed']) for r in output})==384
 export(O/'checks/history_concordance.csv',output)
 info={k:sum(r[k] for r in output) for k in list(output[0])[5:]}
 info.update(success_flip=sum(r['old_success']!=r['rerun_success'] for r in output),physical_flip=sum(r['old_physical']!=r['rerun_physical'] for r in output))
 dump(O/'checks/history_concordance.json',info)
 print(info)
if __name__=='__main__':compare()
