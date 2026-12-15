"""Read-only first-incident reproducer on the original co-batch."""
from verify import *
def reproduce():
 incident=readj(O/'STOP.json')
 snapshot=saved(Path(incident['path'])/'failure.pt')
 jobs=snapshot['jobs']
 test=any(j['i'] in ids_for('test') for j in jobs)
 setup_gpu(test=test)
 tag=incident['model']
 if tag!='C0':
  arm,n=tag.rsplit('_',1)
  fp=path_for(arm,int(n))
  assert readj(fp.with_suffix('.json'))['sha']==digest(fp)
  c.dec.load_state_dict(saved(fp)['decoder'])
 group=[];report=dict(source=incident['path'],model=tag,batch=[],expected=incident['reason'])
 for j in jobs:
  s=sample(j['i'])
  assert j['version']==version and s.keys==tuple(j['keys'])
  _,err=validate(s,j['T'],j['R'])
  assert j['k']==incident['step']
  group.append((j['i'],j['seed']))
  report['batch'].append(dict(i=j['i'],seed=j['seed'],orthogonality=err,pre=hash_t(j['T'],j['R']),T_A=(j['T']*SCALE).tolist(),last=j['trace'][-1] if j['trace'] else None))
 try:simulate(group,jobs[0]['mode'],tag,readj(O/'GEOMETRY_GUARDS.json'),True,reg=True)
 except Exception:
  report['raised']=traceback.format_exc()
  report['same_error']=report['raised'].splitlines()[-1]==incident['reason'].splitlines()[-1]
 else:report['same_error']=False
 dump(Path(incident['path'])/'diagnosis.json',report)
 print(report.get('same_error'))
if __name__=='__main__':
 if sys.argv[1]=='diagnose':reproduce()
 else:
  from compare_build import run
  run()
