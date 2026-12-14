from pathlib import Path
import time,os,json,csv,hashlib,sys,shutil
from datetime import datetime
from statistics import mean,pstdev
SCRIPTS=Path(__file__).resolve().parent
O=SCRIPTS.parent/'runs'
OLD=SCRIPTS.parents[1]/'connection_training_route/runs'
DEV='calibration_check'
DIAG='diagnostic'
LEVELS=['low','medium','high']
B=[910001,910002,910003]
FINAL=list(range(920001,920006))
BASE='base_D'
def now():return datetime.now().astimezone().isoformat(timespec='seconds')
def get(path,default=None):
    p=O/path
    return json.loads(p.read_text()) if p.exists() else default
def save(path,obj):
    p=O/path
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp'+str(os.getpid()))
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    tmp.replace(p)
def lock(path,obj):
    if (O/path).exists():assert get(path)==obj,path
    else:save(path,obj)
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def table(path,rows):
    rows=list(rows)
    if not rows:return
    p=O/path
    t=p.with_suffix('.csv.tmp')
    with t.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for v in rows for k in v)))
        w.writeheader()
        w.writerows(rows)
    t.replace(p)
def note(rule,reason,**kw):
    v=dict(at=now(),rule=rule,reason=reason,**kw)
    with (O/'DECISIONS.jsonl').open('a') as f:print(json.dumps(v,ensure_ascii=False,allow_nan=False),file=f)
    print(now(),rule,reason,str(kw)[:350],flush=True)
def state(**kw):
    s=get('RUN_STATE.json',{})
    s.update(kw,updated=now())
    if s:
        s.update(remaining_s=max(0,s['deadline']-time.time()),remaining_updates=60000-s.get('updates',0))
    save('RUN_STATE.json',s)
    return s
def left():return get('RUN_STATE.json')['deadline']-time.time()
def progress(*args,**kw):
    print(now(),*args,flush=True)
    state(activity=' '.join(map(str,args)),**kw)
def initialize():
    if not get('RUN_STATE.json'):
        t=time.time()
        state(start=now(),started=t,deadline=t+28800,deadline_iso=datetime.fromtimestamp(t+28800).astimezone().isoformat(),updates=0,
            status='running',phase='prepare',next='A',retries={},steps={},done=[],reason=None,gpu=7)
    lock('CONFIG.json',dict(upstream=str(OLD),new_dev=B,final=FINAL,levels=[[.01,1/3],[1/3,2/3],[2/3,1.]],
      seed='base + 10007 * official_id + 1009 * level_index + (2000000000 if diagnostic else 0)',
      gpu=7,batch=4,weight_decay=.0001,clip=1.,lr=dict(shared=0,H=1e-4,Hslow=3e-5),optimizer='AdamW',scaler=None,
      objective='edge CE + rms-soft-ce-v1, tau 0.43945141729210935; no template gradient to S',
      train_n=91146,parents=8200,precision='FP32, deterministic decoder',inference='archived fixed, singleton recomputed for fresh inputs',
      budget=dict(seconds=28800,updates=60000,reserve_final=5400,reserve_report=300)))
    lock('DECISION_RULES.json',dict(prompt_sha256=sha(next(SCRIPTS.parent.glob('Sigma*.md'))),
      Q='dev exact / (384 * seed count)',G='vs base_D, Q >= +.02; 2/3 nonnegative; worst >= -2 per seed; each level mean F1 >= ref-.02, paired valid',
      GD='same weight D+ vs D >=.01, same safeguards; both fixed and 3 new seeds for G and GD',
      training_evidence='C passes both G plus >=.01 vs same decoder both panels',
      eligible='base_D always, base_plus if GD, C adopted decoder if G. Order new Q, fixed Q, new F1, prefer D then base',
      branch='1 C winner with evidence or 3 baseline winner => short; 2 other winner => final',
      short='C1500 optimizer and RNG + 500/1000/1500 paired. G at +1000,+1500 fixed and +1500 new, both endpoints vs C >=-.01 with safeguards. ties prefer slow after Qnew Qfixed F1new',
      long='first pass every 1500 and boundary, second every 3000 and boundary; stop 2 G failures; pass2 if last2 G and last3 new Q, stop after 3 stale; best G by fixed Q,F1,earlier. one reconfirmation vs BEST_CONFIRMED',
      plus='s>=0 stable, sum(s+z-max z), beam32 skip/add/single swap, stable s,z and lexical edge set. each outer proposal and inner template visit charged 32768 per input, 4096 per assignment. D computed separately and preferred within 1e-10',
      final='freeze before evaluation. ordered five seeds, same candidate runs once. no retuning. no independent generalization claim',
      failure='1 recoverable retry per phase, 2 total, then skip to legal final. 8h absolute timeout, final reserve 90min, finish report starts at least 5min before deadline.'))
    lock('SEEDS.json',dict(development=B,final=FINAL))
