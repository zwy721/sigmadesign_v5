"""Server-side compression of the 17 raw motion observations per trajectory."""
import csv
import gzip
import io
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
fields = 'k t dt noise centroid_step_A atom_step_A max_radius_A atom_radius_A edges dummy switches refresh'.split()
motion = root/'analysis/MOTION_STEPS.csv.gz'
counts = {}
with (root/'CACHE_COVERAGE.csv').open() as f:
    for x in csv.DictReader(f):
        counts[x['source']] = int(x['complete'])
with motion.open('wb') as raw, gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as g:
    with io.TextIOWrapper(g, encoding='utf-8', newline='') as out:
        writer=csv.writer(out,lineterminator='\n')
        writer.writerow(['source','id','seed']+fields+['warnings'])
        for name,n in counts.items():
            files=sorted((root/'samples'/name).glob('[0-9]*_*.json'))
            assert len(files)==n
            for p in files:
                v=json.loads(p.read_text())
                assert len(v['steps'])==17
                for k,step in enumerate(v['steps']):
                    assert k==step['k'] and step['reset_A']==0
                    writer.writerow([name,v['id'],v['seed']]+[step[x] for x in fields]+['|'.join(step['warnings'])])
print(sum(counts.values())*17, 'updates, bytes',motion.stat().st_size)
