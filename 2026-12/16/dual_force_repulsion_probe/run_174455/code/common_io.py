from pathlib import Path
import os,hashlib,time,csv,json,sys
O=Path(os.environ['OUT'])
D=Path(os.environ['BASE'])
PREV=Path(os.environ['PREV'])
def digest(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def side(p):return hashlib.sha256(str(p).encode()).hexdigest()
def readj(p):return json.loads(Path(p).read_text())
def dump(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 q=p.with_suffix('.tmp'+str(os.getpid()))
 q.write_text(json.dumps(d,ensure_ascii=False,allow_nan=False,indent=1,default=lambda x:x.item())+'\n')
 q.replace(p)
def listed(p):
 with open(p) as f:return list(csv.DictReader(f))
def export(p,rows):
 p=Path(p);q=p.with_suffix('.tmp'+str(os.getpid()))
 with q.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
  w.writeheader();w.writerows(rows)
 q.replace(p)
def progress(stage,**kw):
 dump(O/'PROGRESS.json',dict(stage=stage,clock=time.strftime('%F %T %z'),pid=os.getpid(),**kw))
def strata(n):return '2-3' if n<=3 else '4-6' if n<=6 else '7+'
def rel(p):return os.path.relpath(p,Path.cwd())
H=Path(os.environ['HIST'])
def note(msg):
 with (O/'DECISIONS.md').open('a') as f:print('- '+time.strftime('%F %T %z')+' '+msg,file=f)
def guardfiles():
 for k,v in readj(O/'FROZEN.json').items():assert digest(O/k)==v,k
 assert not (O/'STOP.json').exists()
W=H.parents[1]/'small_t_rewind_refine/run_113534'
F=H.parents[2]/'15/fixed_graph_redenoise/run_214725'
BASE='OLD18_TREE'
NEW='OLD18_TREE_OPEN'
ORW='OLD18_RW_T15_ORIGNOISE'
NRW='OLD18_TREE_OPEN_RW'
DEV=H.parents[1]/'tree_open_guard_dev/run_152556'
REF='REF25_REFRESH_T'
ARCH={REF:H,NEW:DEV,NRW:DEV}
TWINS=['P','R']
def variants(prefix):
 return [prefix+'_'+a for a in ['W1_L','W1_M','W1_H','W2_MAIN','W2_RW']]
