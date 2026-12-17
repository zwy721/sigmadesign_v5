from pathlib import Path
import hashlib, sys, csv, json
here=Path(__file__).resolve().parent
root=Path(sys.argv[1]).resolve()
expected=json.loads((here/'input_sha256.json').read_text())
pending=[]
for row in csv.DictReader((here/'index.csv').open()):
    for key,fn in [('ligand','reference.sdf'),('protein','pocket.pdb')]:
        src=(root/row[key]).resolve()
        rel=row['folder']+'/'+fn
        out=(here/rel).resolve()
        if not src.is_relative_to(root) or not out.is_relative_to(here):
            raise ValueError(rel)
        content=src.read_bytes()
        if hashlib.sha256(content).hexdigest()!=expected[rel]:
            raise ValueError(src)
        if out.exists() and out.read_bytes()!=content:
            raise FileExistsError(out)
        if not out.exists():
            pending.append((out,content))
for out,data in pending:
    with out.open('xb') as f:
        f.write(data)
print('Verified 12 source files. Added',len(pending))
