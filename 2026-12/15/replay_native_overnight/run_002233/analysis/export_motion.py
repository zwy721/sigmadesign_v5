"""Export compact per-step evidence from the server shards. No atom coordinates."""
import csv
import gzip
import io
import json
import sys
from pathlib import Path

FIELDS = ['k','t','dt','noise','centroid_step_A','atom_step_A','max_radius_A','atom_radius_A',
          'edges','dummy','switches','refresh','warnings']


def export(root, dest):
    with (root/'PROGRESS_COUNTS.csv').open() as f:
        plans = list(csv.DictReader(f))
    with dest.open('wb') as raw, gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as z:
        with io.TextIOWrapper(z,encoding='utf-8',newline='') as out:
            writer = csv.writer(out,lineterminator='\n')
            writer.writerow(['group','id','seed']+FIELDS)
            for p in plans:
                n = steps = warnings = 0
                for f in sorted((root/'samples'/p['group']).glob('[0-9]*_*.json')):
                    v = json.loads(f.read_text())
                    n += 1
                    for k,step in enumerate(v['steps']):
                        assert k==step['k'] and step['reset_A']==0
                        writer.writerow([p['group'],v['id'],v['seed']]+[step[key] for key in FIELDS[:-1]]+['|'.join(step['warnings'])])
                        steps += 1
                        warnings += bool(step['warnings'])
                assert [n,steps,warnings] == [int(p[k]) for k in ('attempted','NFE','warnings')]
    print('Exported', sum(int(p['NFE']) for p in plans), 'motion steps')


if __name__=='__main__':
    export(Path(__file__).resolve().parents[1],Path(sys.argv[1]))
