"""Read-only checks on previous runs. Create a manifest only after all checks succeed."""
from review_io import *
from pathlib import Path
from collections import Counter
import subprocess,platform,importlib.metadata,re
from zipfile import ZipFile, ZIP_DEFLATED
from PIL import Image
from pptx import Presentation
def check(data,base):
 for k,h in data.items():
  assert digest(base/k)==h,k
def archive():
 m=readj(ROOT/'checks/history.json')
 paths=[Path(os.environ['OFF']),Path(os.environ['HOLD']),MIRROR]
 lst={}
 for p,fs in zip(paths,[['ARCHIVE.sha256'],['DELIVERABLES.sha256','SAMPLES.sha256'],['DELIVERABLES.sha256','SAMPLES.sha256']]):
  n=0
  for f in fs:
   subprocess.run(['sha256sum','--check','--quiet',f],cwd=p,check=True)
   n+=len((p/f).read_text().splitlines())
  lst[p.name]=n
  if p==MIRROR:continue
  meta=m[paths.index(p)]
  assert meta['files_verified']==n
  check(meta['seals'],p);check(meta['hashes'],p)
  check(readj(p/'TEST_LOCK.json')['files'],p)
  assert readj(p/'OPENED.json')['test_lock']==digest(p/'TEST_LOCK.json')
  check(readj(p/'ASSETS.json')['assets'],Path.cwd())
  assert digest(paths[0]/'checks/C0_blacklist.csv')==meta['blacklist']
 for file in [MIRROR/'checks/main.sha256',ROOT/'checks/source.sha256']:
  subprocess.run(['sha256sum','--check','--quiet',str(file)],check=True)
 check(readj(ROOT/'checks/dev_sources.json'),Path.cwd())
 subprocess.run(['patch','--batch','--dry-run','--reverse','-p1','-i','templates_fix.patch'],cwd=ROOT/'patch',check=True)
 assert (ROOT/'patch/templates_fix.patch').read_bytes()==(MIRROR/'templates_fix.patch').read_bytes()
 assert (ROOT/'patch/sigmadesign5/templates.py').read_bytes()==(MIRROR/'code/templates_fixed.py').read_bytes()
 assert digest(ROOT/'bodies_clean.pt')==digest(MIRROR/'bodies_clean.pt')==readj(ROOT/'checks/bank.json')['pinned']
 return lst
def panel(p):
 d=ROOT/p
 for base,name in [(ROOT,'SAMPLER_LOCK'),(d,'FROZEN')]:check(readj(d/(name+'.json')),base)
 assert (d/'PROGRESS.json').exists() and readj(d/'PROGRESS.json')['stage']=='INFERENCE_COMPLETE'
 assert not (d/'STOP.json').exists() and not (d/'logs/oom.log').exists()
 assert digest(d/'PROTOCOL.json')==readj(ROOT/'checks/stage0.json')[p]['protocol']
 proto=readj(d/'PROTOCOL.json');assert not proto['training']
 check(proto['priors'],d/'prior')
 stage=(d/'checks/gpu0_before.csv').read_text().splitlines()[1].split(', ')[:4]
 assert stage==['0','NVIDIA A100-SXM4-80GB','GPU-97064dc3-a6e1-49aa-a982-c64211930d9f','00000000:27:00.0']
 workers=readj(d/'checks/full_complete.json')['worker_pids']
 raw=(ROOT/'logs'/(p+'_gpu.log')).read_text()
 assert 'Traceback' not in raw and len(workers)==4
 assert all('fp32 tf32 off '+str(z) in raw and 'worker '+str(z)+' cuda:0' in raw for z in workers)
 v=readj(d/'checks/validation.json');cross=readj(d/'checks/crosscheck.json')
 assert v['pass_all'] and not v['graph_errors'] and v['max_so3']<.001 and v['max_roundtrip_A']<1e-4 and v['no_numerical_abort']
 assert v['rows']==len(listed(d/'PER_TRAJECTORY_RESULTS.csv'))
 assert len(listed(d/'checks/prior.csv'))==len(proto['priors'])==(231 if p=='official' else 768)
 assert len(listed(d/'checks/coverage.csv'))==(77 if p=='official' else 256)
 assert len(listed(d/'SPARSE_SUFFIX.csv'))==v['sparse_runs']
 assert len(listed(d/'REGION.csv'))==cross['region_contrasts']
 sdfs=listed(d/'checks/historical_sdf.csv')+listed(d/'checks/new_sdf.csv')
 assert len(sdfs)==len(list((d/'structures').glob('*.sdf')))
 for row in sdfs:
  assert not int(row['graph_errors'] or 0)
  assert (d/'structures'/(row['arm']+'.sdf')).read_bytes().count(b'$$$$\n')==int(row['records'])
 for f in (d/'samples').rglob('*.json'):
  info=readj(f);q=info['row']
  assert f.with_suffix('.pt').exists()==bool(q['complete'])
  assert q['status'] in ('ok','source_disconnected')
  assert info['protocol']==digest(d/'PROTOCOL.json')
 sums={q['arm']:q for q in listed(d/'SUMMARY.csv') if q['scope']=='all'}
 assert len(sums)==(11 if p=='official' else 7)
 if p=='official':
  assert [(int(sums[k]['physical']),int(sums[k]['success']),int(sums[k]['pass3'])) for k in [ORIG,OT,BASELINE,ZU,W,FINAL]]==[(100,96,41),(155,143,61),(150,142,57),(165,157,61),(168,158,62),(170,161,62)]
 numerical=readj(d/'checks/batch_diagnostics.json')
 assert numerical['n']==v['sparse_runs'] and numerical['identical_init_edges_rng']
 assert not numerical['flag_changes'].get('success',0)
 assert numerical['adopt_changes']==(0 if p=='official' else 1)
 assert numerical['flag_changes'].get('physical',0)==(0 if p=='official' else 1)
 return dict(batch_diagnostics=numerical,device=stage,frozen=True,fp32=True,tf32=False,workers=workers,validation=v,crosscheck=cross)
def presentation():
 p=ROOT/'presentation';files=sorted((p/'figures').glob('*.png'))
 assert [q.name for q in files]==['fig1_ablation_ladder.png','fig2_stratified_by_N.png','fig3_failure_funnel.png','fig4_speed_vs_accuracy.png']
 for path in files:
  with Image.open(path) as im:
   assert im.size==(4800,2700) and all(abs(v-300)<.1 for v in im.info['dpi']);im.verify()
 for doc in [ROOT/'README_ZH.md',*list(p.glob('*.md'))]:
  for relpath in re.findall(r'\]\(([^)]+)\)',re.sub(r'`[^`]*`','',doc.read_text())):
   if relpath not in ['presentation.zip','checks/final.json']:assert (doc.parent/relpath).is_file(),relpath
 deck=p/'SigmaDesign_v5_ZH.pptx'
 ppt=Presentation(deck);assert len(ppt.slides)==10
 with ZipFile(deck) as z:
  assert z.testzip() is None
  for f in files:assert any(z.read(n)==f.read_bytes() for n in z.namelist() if n.startswith('ppt/media/'))
 cs=listed(p/'cases/index.csv')
 assert Counter(r['kind'] for r in cs)=={'W1':2,'倒伞':2,'双未见':2} and len(set(r['id'] for r in cs))==6
 assert all(r['strict']=='1' for r in cs if r['kind']=='双未见') and max(int(r['N']) for r in cs if r['kind']=='双未见')>=6
 for item in cs:
  directory=p/'cases'/item['folder']
  for fn in ['before.sdf','after.sdf','pocket.pdb','reference.sdf','view.pml']:assert (directory/fn).stat().st_size>0
  for side,fn in [('left','before.sdf'),('right','after.sdf')]:
   assert (directory/fn).read_bytes() in (ROOT/'official/structures'/(item[side]+'.sdf')).read_bytes()
 return dict(images=4,dpi=300,pptx_slides=10,case_pairs=6,checked_coordinates_and_files=True,pymol_rendered=False,powerpoint_rendered=False)
def pack():
 path=ROOT/'presentation.zip'
 with ZipFile(path,'w',compression=ZIP_DEFLATED) as z:
  for f in sorted((ROOT/'presentation').rglob('*')):
   if f.is_file():z.write(f,str(f.relative_to(ROOT)))
 with ZipFile(path) as z:
  assert z.testzip() is None
  assert all(z.read(k)==(ROOT/k).read_bytes() for k in z.namelist())
 return digest(path)
def seal():
 path=ROOT/'DELIVERABLES.sha256'
 assert not path.exists()
 previous=archive();results={p:panel(p) for p in panels};show=presentation()
 for fn in 'SUMMARY PAIRED PASS_AT_3 PERFORMANCE REGION FAILURES EVENTS HOP_RESIDUALS PER_TRAJECTORY_RESULTS SPARSE_SUFFIX'.split():
  assert listed(ROOT/(fn+'.csv'))==[r for p in panels for r in listed(ROOT/p/(fn+'.csv'))]
 versions={k:importlib.metadata.version(k) for k in ['numpy','torch','pandas','networkx','matplotlib','python-pptx','Pillow']}
 from rdkit import rdBase
 versions.update(python=platform.python_version(),rdkit=rdBase.rdkitVersion)
 out=dict(completed=time.strftime('%F %T %z'),prior_files_verified=previous,main_and_old_cache_hash_unchanged=True,template_patch_exact=True,reconstructed_bank_exact=True,training=False,panels=results,presentation=show,versions=versions,presentation_sha256=pack())
 dump(ROOT/'checks/final.json',out)
 fs=[f for f in sorted(ROOT.rglob('*')) if f.is_file() and f.relative_to(ROOT).parts[0]!='tmp']
 assert not any(f.is_symlink() for f in fs)
 lines=['%s  ./%s\n'%(digest(f),f.relative_to(ROOT)) for f in fs]
 tmp=ROOT/'tmp/ready.sha256';tmp.write_text(''.join(lines))
 subprocess.run(['sha256sum','--check','--quiet',str(tmp)],cwd=ROOT,check=True)
 tmp.replace(path)
 print(len(fs),'verified files',digest(path))
if __name__=='__main__':
 if sys.argv[1:]:print(archive(),panel('official')['validation'])
 else:seal()
