from pathlib import Path
import csv, json, os, gzip, hashlib
from types import SimpleNamespace
from collections import Counter,defaultdict
from sigmadesign5.templates import *
from sigmadesign.joint.release_templates import load
from sigmadesign.joint.release_graphs import publication_scripts
from rdkit import rdBase
rdBase.DisableLog('rdApp.warning')
O=Path(os.environ['OUT']);X=Path(os.environ['ARCHIVE']);P=Path(os.environ['PREV'])
F=Path('experiments/2026-12/12/library_label_fix/runs')
DEV=Path('experiments/2026-12/16/tree_open_guard_dev/run_152556')
T=Path(os.environ['HIST']); L=Path(os.environ['SIGMADESIGN_LIBRARY'])
C=O/'checks'
def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False,ensure_ascii=False,default=lambda a:a.item())+'\n')
def sha(p):
 with p.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def pt(p):return torch.load(p,weights_only=True,map_location='cpu')
def listed(p):
 with p.open() as f:return list(csv.DictReader(f))
def export(p,items):
 with p.open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in items for k in r)))
  w.writeheader();w.writerows(items)
def bank():
 publication_scripts()
 from slot_codec import decode
 lib=load(L)
 b=TemplateBank(lib)
 n=len(b.molecules)
 b.library=SimpleNamespace(cores=list(lib.cores),rows=list(lib.rows))
 aliases=read(F/'aliases.json')
 gids={a['witnesses'][-1]['graph'] for a in aliases}
 parts={d['graph']:d for d in map(json.loads,gzip.open(F/'partitions.jsonl.gz')) if d['graph'] in gids}
 docs={d['graph_id']:d for d in map(json.loads,gzip.open(L/'library/molecules.jsonl.gz')) if d['graph_id'] in gids}
 for a in sorted(aliases,key=lambda a:(a['key'],a['row'])):
  w=a['witnesses'][-1];g=w['graph'];slot=parts[g]['slots'][w['slot']]
  m=Chem.RenumberAtoms(isolated_core(decode(docs[g]),slot['atoms']),w['atom_order'])
  assert body_key(slot['core'],m)==a['key']
  b.groups[a['key']].append(len(b.molecules));b.molecules.append(m)
  b.library.cores.append(lib.cores[a['row']]);b.library.rows.append(lib.rows[a['row']])
 print('bank',len(b.groups),n,len(aliases))
 return b
def dev():
 proto=read(X/'PROTOCOL.json')
 ids=proto['first32']+proto['next96']
 rows={int(r['id']):r for r in listed(X/'INPUT_MANIFEST.csv') if r['split']=='dev'}
 assert len(set(ids))==len(rows)==len(set(r['parent'] for r in rows.values()))==128 and set(ids)==set(rows)
 return ids,rows,proto['seeds']
