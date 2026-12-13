"""Recover full U scores. Load inputs only from the database, never targets."""
import argparse,json,time
from pathlib import Path
from types import SimpleNamespace
import torch
from common import ROOT,SNAPSHOT,read_json,write_json,sha,load_pt,save_pt,layout_hash,content_hash,tensors_hash
from sigmadesign5.connection_data import Dataset
from sigmadesign5.connection_input import Layouts
from sigmadesign5.net.connection_decoder import ConnectionDecoder
from sigmadesign5.decoding import select_links
from capture import score_heads

CASE=Path(__file__).resolve().parents[1]
OUT=CASE/'runs'
PRE=CASE.parent/'template_only_soft_3000/runs'
FIX=CASE.parent/'library_label_fix/runs'
NOISE=('low','medium','high')

def check_protocol():
    assert sha(CASE/'protocol.json')==(OUT/'protocol_locked.txt').read_text().splitlines()[1].split()[0]
    return read_json(CASE/'protocol.json')

def input_only(ds,i):
    return json.loads(ds.db.execute("SELECT json_extract(record,'$.inputs') FROM examples WHERE id=?",(i,)).fetchone()[0])

def sources():
    check_protocol()
    manifest=read_json(PRE/'manifest.json')
    for k,v in manifest['sources'].items():assert sha(ROOT/k)==v,k
    for k in ['baseline.json','endpoint.json','fixed_scope.json','config.json']:
        assert sha(PRE/k)==manifest['artifacts']['runs/'+k]
    assert sha(FIX/'manifest.json')==manifest['config']['fix_manifest_sha256']
    ds=Dataset(FIX/'data/test')
    assert ds.manifest['files']==manifest['config']['test_files']
    assert ds.manifest['fingerprint']==manifest['config']['label_fingerprint']
    return manifest,ds,Layouts(ds.bodies)

class Replay:
    def __init__(self,layout,flat):
        self.slices=flat.split([len(opt) for opt in layout.options])
    def predict_templates(self,c,e,b):
        assert b==1
        return c.obs.layout.options[e][:,:2],self.slices[e]

def archived_order(r):
    return sorted((e for e,p in enumerate(r['scores']) if p>=.5),key=lambda e:-r['scores'][e])

@torch.no_grad()
def capture(device):
    torch.set_num_threads(1)
    if device.startswith('cuda'):torch.cuda.set_device(device)
    start=time.perf_counter()
    manifest,ds,layouts=sources()
    archive=[read_json(PRE/f) for f in ('baseline.json','endpoint.json')]
    saved=read_json(SNAPSHOT/'SCORE_CACHE.json')
    assert saved['checkpoints']['30000']==manifest['config']['start_sha256']
    assert saved['native_sha256']==manifest['config']['native_sha256']
    assert saved['model_files']['net/connection_decoder.py']==sha(ROOT/'sigmadesign5/net/connection_decoder.py')
    prior={(r['noise'],r['id']):r for r in saved['records']}
    models=[]
    for step in [0,3000]:
        path=PRE/f'step_{step:06d}/checkpoint.pt'
        assert sha(path)==manifest['checkpoint_verification'][str(step)]['sha256']
        state=load_pt(path)
        assert state['step']==step and state['config']==manifest['config']
        width=state['decoder']['pocket_proj.0.weight'].shape[1]-10
        dec=ConnectionDecoder(width)
        dec.load_state_dict(state['decoder'],strict=True)
        models.append(dec.requires_grad_(False).eval().to(device))
    info=dict(device=device,pre_sha256=sha(PRE/'manifest.json'),protocol_sha256=sha(CASE/'protocol.json'),
              reused_A=0,forward_A=0,forward_B=0,forward_s=0.,max_archive_bond_delta=0.,max_replay_bond_delta=0.,
              options=0,exact_original_greedy_replays=0,records=[])
    for level in NOISE:
        for i in range(100):
            a,b=[report['rows'][level][i] for report in archive]
            for k in ('id','noise','status','seed','t','layout','geometry','inputs','pairs','site_ends','offsets'):
                assert a.get(k)==b.get(k)
            if not a['scores']:
                assert not b['scores'] and a['status'] in ['input_unavailable','no_candidates']
                continue
            assert a['id']==i and a['noise']==level and archived_order(a)==archived_order(b)
            scores=torch.tensor(a['scores'],dtype=torch.float32)
            delta=float((scores-torch.tensor(b['scores'])).abs().max())
            assert delta<=1e-6
            info['max_archive_bond_delta']=max(delta,info['max_archive_bond_delta'])
            inputs=input_only(ds,i)
            assert content_hash(inputs)==a['inputs']
            keys=tuple(f['body'] for f in inputs['fragments'])
            layout=layouts.get(keys)
            assert layout_hash(layout)==a['layout'] and layout.pairs.tolist()==a['pairs']
            assert layout.allowed[:,1].all() and not layout.allowed[:,2:].any()
            fp=PRE/'fixed'/f'{i:03d}_{level}.pt'
            assert sha(fp)==a['cache_sha256']==manifest['artifacts'][str(fp.relative_to(PRE.parent))]
            x=load_pt(fp)
            assert tensors_hash(x['pocket'],x['pos'],x['tips'])==a['geometry']
            pocket,_=ds.pocket(inputs)
            assert torch.equal(x['pocket'],pocket.xyz)
            obs=SimpleNamespace(layout=layout,core_pos=x['pos'],pocket_pos=x['pocket'],tips=x['tips'],
                time=torch.tensor(a['t']),graph=SimpleNamespace(x=pocket.graph['x']))
            features=[x['features'].to(device)]
            old=prior[level,i]
            use_cache=all(old[k]==a[j] for k,j in [('inputs_sha256','inputs'),('noisy_xyz_sha256','geometry'),
                              ('layout_sha256','layout'),('t','t'),('seed','seed')])
            flat=[]
            for n,hist in enumerate([a,b]):
                if n==0 and use_cache:
                    path=SNAPSHOT/'cache/scores'/f'{i:03d}/{level}.pt'
                    assert sha(path)==old['sha256']
                    data=load_pt(path)
                    assert data['key']==old['key']
                    values=data['scores'][30000]
                    info['reused_A']+=1
                else:
                    t=time.perf_counter()
                    values=score_heads(models[n],obs,features)
                    info['forward_s']+=time.perf_counter()-t
                    info['forward_'+'AB'[n]]+=1
                discrepancy=float((values['score']-torch.tensor(hist['scores'])).abs().max())
                assert discrepancy<1e-5,(level,i,n,discrepancy)
                info['max_replay_bond_delta']=max(info['max_replay_bond_delta'],discrepancy)
                z=values['templates']
                assert z.isfinite().all() and z.numel()==sum(len(o) for o in layout.options)
                links=select_links(Replay(layout,z),SimpleNamespace(obs=obs),.5,(scores,torch.ones_like(scores,dtype=torch.long)))
                assert [(l[0],l[3]) for l in links]==[(l[0],l[3]) for l in hist['links']],(i,level,n,'greedy mismatch')
                info['exact_original_greedy_replays']+=1
                flat.append(z)
            info['options']+=flat[0].numel()
            path=OUT/'scores'/f'{level}_{i:03d}.pt'
            # Persist layout references and full logits only. No archived labels or predictions.
            save_pt(path,dict(keys=keys,layout=a['layout'],scores=scores,pre=flat[0],post=flat[1]))
            info['records'].append(dict(id=i,noise=level,path=str(path.relative_to(OUT)),sha256=sha(path),
                geometry=a['geometry'],layout=a['layout'],reused_A=use_cache,options=len(flat[0])))
        print(level, {k:v for k,v in info.items() if k!='records'},flush=True)
    assert len(info['records'])==219
    info['seconds']=time.perf_counter()-start
    write_json(OUT/'capture.json',info)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',choices=('cpu','cuda:7'),required=True)
    capture(parser.parse_args().device)
