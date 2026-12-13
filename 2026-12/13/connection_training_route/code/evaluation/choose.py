"""Run both policies on the same read-only score arrays. No ground truth is loaded here."""
from pathlib import Path
import gc,time,os,json,hashlib,statistics
import torch
import numpy as np
from common import load_pt,sha,layout_hash,write_json,read_json
from sigmadesign5.connection_input import Layouts
from lookback import Problem,decode,occupancy

CASE=Path(__file__).resolve().parents[1]
OUT=CASE/'runs'
FIX=CASE.parent/'library_label_fix/runs'

def problems(layout,chunk,policy):
    a=chunk['scores'].tolist()
    order=sorted([i for i,p in enumerate(a) if p>=policy['threshold']],key=lambda e:-a[e])
    ends={e:tuple(layout.ends[s] for s in layout.pairs[e].tolist()) for e in order}
    scores={e:a[e] for e in order}
    options={}
    for e in order:
        offsets=[layout.candidate_offsets[f] for f,s in ends[e]]
        options[e]=layout.options[e][:,:2].numpy()-np.array(offsets)
    patterns={f:[frozenset(row) for row in b['patterns']] for f,b in enumerate(layout.bodies)}
    sites={f:np.repeat(np.arange(len(b['site'])),np.diff(b['offsets'])).tolist() for f,b in enumerate(layout.bodies)}
    for name in ('pre','post'):
        slices=chunk[name].split([len(opt) for opt in layout.options])
        logits={e:slices[e].numpy() for e in order}
        yield Problem(order,scores,ends,options,logits,patterns,sites)

def pack(layout,p,result,times):
    selected,events=result
    occupancy(p,selected)
    links=[]
    for e,k in selected.items():
        assert e in p.order
        opt=layout.options[e][k].tolist()
        assert opt[2]==1
        links.append([e,k,opt[:2]])
    return dict(links=links,events=events,median_ms=statistics.median(times),times_ms=times)

def run():
    torch.set_num_threads(1)
    policy=read_json(CASE/'protocol.json')
    capture=read_json(OUT/'capture.json')
    assert sha(CASE/'protocol.json')==capture['protocol_sha256']==(OUT/'protocol_locked.txt').read_text().splitlines()[1].split()[0]
    assert sha(FIX/'bodies.pt')==read_json(FIX/'adapter.json')['files']['bodies.pt']
    layouts=Layouts(load_pt(FIX/'bodies.pt'))
    before=time.perf_counter()
    rows=[]
    for j,record in enumerate(capture['records']):
        path=OUT/record['path']
        assert sha(path)==record['sha256']
        chunk=load_pt(path)
        layout=layouts.get(tuple(chunk['keys']))
        assert layout_hash(layout)==record['layout']==chunk['layout']
        row=dict(id=record['id'],noise=record['noise'])
        for offset,p in enumerate(problems(layout,chunk,policy)):
            modes=[None,policy]
            timings=[[],[]]
            results=[decode(p,m) for m in modes]
            gc.disable()
            try:
                for rep in range(3):
                    for v in ([0,1] if (j+offset+rep)%2==0 else [1,0]):
                        t=time.perf_counter_ns()
                        res=decode(p,modes[v])
                        timings[v].append((time.perf_counter_ns()-t)/1e6)
                        assert res==results[v]
            finally:gc.enable()
            for v in (0,1):
                row['ABCD'[offset+2*v]]=pack(layout,p,results[v],timings[v])
        rows.append(row)
        if len(rows)%25==0:print('sealed inputs',len(rows),'s',round(time.perf_counter()-before,1))
    assert len(rows)==219
    result=dict(protocol_sha256=sha(CASE/'protocol.json'),score_index_sha256=sha(OUT/'capture.json'),
                code={f:sha(CASE/'scripts'/f) for f in ('choose.py','lookback.py')},rows=rows,
                decoder_time_s=time.perf_counter()-before,cpu_threads=1)
    write_json(OUT/'blind_choices.json',result)
    (OUT/'choices.sha256').write_text(sha(OUT/'blind_choices.json')+'  blind_choices.json\n')
    print('Frozen predictions',len(rows),result['decoder_time_s'])

if __name__=='__main__':run()
