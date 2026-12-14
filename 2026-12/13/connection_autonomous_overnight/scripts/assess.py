from control import *
from collections import Counter,defaultdict
from types import SimpleNamespace
import numpy as np,torch,math,gzip
import run as ab
import paired_train as pt
import joint_eval as je
from report import read
from common import save_pt,load_pt,layout_hash,tensors_hash,content_hash
from joint import rng,restore,frozen,mode,head_state,seed_all,save_checkpoint,supervision
from cohort import FIX,CAL
from search_plus import Search,test,TOL
from scipy.special import expit
import routing_eval as prior
from logit_d import decode,occupancy
from choose import problems,pack
from evaluate import project
from sigmadesign5.evaluation import precision_recall_curve
from sigmadesign5.connection_input import build_connection_inputs
ab.OUT=O
ab.update=lambda **kw:progress('verify',str(kw))
def checkpoint(name):
    if name=='base':return ab.SRC/'step_000000/checkpoint.pt'
    if name in ('C','C3'):return OLD/('C_001500' if name=='C' else 'C_003000')/'checkpoint.pt'
    return O/'checkpoints'/(name+'.pt')
def capacity(ctx):
    from sigmadesign.joint.release_templates import load
    from rdkit import rdBase
    rdBase.DisableLog('rdApp.warning')
    lib=load(ab.paths()['library'])
    adapter=read(FIX/'adapter.json')
    for k in ('published.jsonl.gz','aliases.json','bodies.pt'):assert sha(FIX/k)==adapter['files'][k]
    data=list(map(json.loads,gzip.open(FIX/'published.jsonl.gz')))
    assert len(data)==len(lib.cores)
    alias=read(FIX/'aliases.json')
    counts=Counter()
    hist=Counter()
    for r in data:
        core=lib.cores[r['index']]
        assert len(core.ports)==len(r['ports'])
        assert len({x.key for x in core.ports})==len(core.ports)
        counts['multi_on_atom']+=int(len({x.anchor for x in core.ports})!=len(core.ports))
        for x,y in zip(core.ports,r['ports']):
            hist[len(x.accepts)]+=1
            assert x.key==y['key'] and tuple(x.accepts)==(y['signature'],)
    assert all(len(p.accepts)==1 for r in alias for p in lib.cores[r['row']].ports)
    for b in ctx.train.bodies.values():
        for pat in b['patterns']:
            counts['joint_patterns']+=1
            counts['direction_entries']+=len(pat)
            counts['duplicate_id_patterns']+=int(len(pat)!=len(set(pat)))
            assert all(0<=v<len(b['tip']) for v in pat)
    save('PORT_CAPACITY.json',dict(records=len(data),physical_ports=sum(hist.values()),accepts_histogram=hist,
       multi_accepts=0,false_capacity_pairs=0,alias_records=len(alias),keys=len(ctx.train.bodies),**counts,
       rule='Every port of every loaded core has a single signature. Each mapped record emits once per slot; clustering may merge but cannot split one slot within a record. No use of representative origins.',
       changed=False,adapter=adapter['files'],build_core=sha(Path('../sigmadesign_v4/sigmadesign/joint/release_chemistry.py'))))
    print(now(),'capacity',hist,counts,flush=True)
def prepare():
    ctx=ab.initialize()
    ctx.graphs=dict(zip(ctx.manifest['ids'],ctx.manifest['graph_by_id'],strict=True))
    assert sha(OLD/'SOURCE.json')==sha(O/'SOURCE.json')
    assert sha(OLD/'manifest.json')==sha(O/'manifest.json')
    ctx.plan=read(OLD/'PLAN.json')['ids']
    ctx.policy=je.check_protocol()
    assert (ctx.policy['threshold'],ctx.policy['per_conflict_nodes'],ctx.policy['per_input_nodes'])==(.5,4096,32768)
    ctx.levels=read(CAL/'SPLIT.json')['levels']
    assert [v[1:] for v in ctx.levels]==get('CONFIG.json')['levels']
    tags={k:h for h,k in [line.split(maxsplit=1) for line in (OLD.parent/'FILES.sha256').read_text().splitlines()]}
    for n in ['SOURCE.json','SOURCE_CHECKPOINTS.json','PLAN.json','PARENT_HISTORY.csv','CONFIG.json','VERIFICATION.json','C_training.jsonl']:
        assert sha(OLD/n)==tags['runs/'+n]
    ctx.tags=tags
    with (OLD/'PARENT_HISTORY.csv').open() as f:ctx.history={(v['split'],int(v['id'])):v for v in csv.DictReader(f)}
    ctx.valid={}
    prov={}
    for name,dirn,n in [('base','baseline',[39,26,27]),('C','C_001500',[40,32,31]),('C3','C_003000',[37,28,27])]:
        path=OLD/dirn
        w=checkpoint(name)
        digest=sha(w)
        assert digest==(read(OLD/'SOURCE_CHECKPOINTS.json')['step0'] if name=='base' else read(OLD/'VERIFICATION.json')['results'][dirn]['checkpoint'])
        result=read(path/'eval.json')
        seal=read(path/'sealed.json')
        assert seal==result['sealed'] and [m['exact'] for m in result['metrics'][:3]]==n
        assert sha(path/'scores.pt')==seal['score_sha256'] and sha(path/'predictions.json')==seal['prediction_sha256']
        assert seal['encoder_sha256']==sha(O/'encoder_index.json') and seal['input_sha256']==sha(O/'evaluation_inputs.json')
        assert read(OLD/'VERIFICATION.json')['results'][dirn]['seal']==sha(path/'sealed.json')
        ctx.valid[name]=path
        prov[name]=dict(checkpoint=str(w),sha256=digest,weights=result['weights'],archived=str(path),seal=seal)
    ctx.prov=prov
    lock('SOURCE_CHECKPOINTS.json',prov)
    lock('PROTOCOL.json',dict(frozen=ctx.cfg['frozen'],inputs=sha(O/'evaluation_inputs.json'),manifest=sha(O/'manifest.json'),
         label=ctx.cfg['label_fingerprint'],library=ctx.cfg['release'],train=ctx.cfg['train_files'],test=ctx.cfg['test_files'],
         sampler=sha(OLD/'PLAN.json'),history=sha(OLD/'PARENT_HISTORY.csv'),archive=sha(OLD/'SOURCE.json')))
    if not get('PORT_CAPACITY.json'):capacity(ctx)
    assert get('PORT_CAPACITY.json')['false_capacity_pairs']==0
    lock('SEARCH_TESTS.json',test())
    return ctx

def weight(model):return content_hash(head_state(dict(model.named_parameters())))
def net(ctx,name):
    m=ctx.model()
    if name!='base':m.load_state_dict(load_pt(checkpoint(name))['decoder'])
    if name in ctx.prov:assert weight(m)==ctx.prov[name]['weights']
    assert frozen(ctx.enc,m)==ctx.cfg['frozen']
    return m
def tag(r):return f"{r['split']}_{r['id']}_{r['noise']}"
def subset(ctx,base,both):
    return [r for r in ctx.records if r['split']==DEV or both]
def tagpath(base):return O/'inputs'/str(base)
class Trace:
    def __init__(self,enc):self.d=enc.native.diffuser
    def forward_marginal(self,*a):
        z=self.d.forward_marginal(*a)
        self.values={k:z[k].detach().cpu().clone() for k in ('R_t','T_t')}
        return z
def inputs(ctx,base,both):
    if base==0:return sha(O/'encoder_index.json')
    if base in FINAL:assert get('FINAL_SELECTION.json')
    folder=tagpath(base)
    folder.mkdir(parents=True,exist_ok=True)
    fp=folder/'index.json'
    if fp.exists():
        assert sha(fp)==get(folder/'seal.json')['sha256']
        return sha(fp)
    recs=subset(ctx,base,both)
    rows={}
    start=time.monotonic()
    for j,r in enumerate(recs,1):
        key=tag(r)
        i=r['id']
        ds=ctx.test if r['split']==DIAG else ctx.train
        idx=LEVELS.index(r['noise'])
        seed=base+10007*i+1009*idx+(2000000000 if ds is ctx.test else 0)
        seed_all(seed)
        _,lo,hi=ctx.levels[idx]
        t=lo+(hi-lo)*torch.rand(1)
        row=dict(seed=seed,t=float(t.item()),status=r['status'])
        rows[key]=row
        if not r['n']:continue
        item=je.input_only(ds,i)
        assert content_hash(item)==r['inputs']
        trace=Trace(ctx.enc)
        obs,=build_connection_inputs([item],ds,ctx.layouts,trace,t)
        assert layout_hash(obs.layout)==r['layout']
        h,=ctx.enc([obs])
        x=dict(core=obs.core_pos,tips=obs.tips,pocket=obs.pocket_pos,time=t[0],h=h.detach().cpu().clone(),**trace.values)
        f=folder/(key+'.pt')
        save_pt(f,x)
        row.update(file=sha(f),geometry=tensors_hash(x['pocket'],x['core'],x['tips']),features=tensors_hash(x['h']),
            rotation=tensors_hash(x['R_t']),translation=tensors_hash(x['T_t']),layout=r['layout'],inputs=r['inputs'])
        if j%64==0:progress('encode',base,j,len(recs))
    assert len(rows)==len(recs)
    save(fp,rows)
    save(folder/'seal.json',dict(sha256=sha(fp),inputs=len(rows),seconds=time.monotonic()-start))
    return sha(fp)
@torch.no_grad()
def scores(ctx,name,model,base,both,identity):
    folder=O/'scores'/str(base)
    folder.mkdir(exist_ok=True,parents=True)
    w=weight(model)
    if not base and name in ctx.valid:
        assert w==ctx.prov[name]['weights']
        return ctx.valid[name]/'scores.pt'
    path=folder/(name+'.pt')
    seal=path.with_suffix('.json')
    if seal.exists():
        d=read(seal)
        assert d['weights']==w and d['inputs']==identity and sha(path)==d['sha256']
        return path
    mode(ctx.enc,model,False)
    values={}
    index=read(tagpath(base)/'index.json' if base else O/'encoder_index.json')
    start=time.monotonic()
    for j,r in enumerate(subset(ctx,base,both),1):
        if not r['n']:continue
        key=tag(r)
        d=index[key]
        if not base:
            obs,h=je.observation(r,ctx.train,ctx.layouts,ctx.tm)
            if h is None:h=load_pt(ab.checked(O/'encoder_only'/(key+'.pt'),d['file']))
        else:
            x=load_pt(ab.checked(tagpath(base)/(key+'.pt'),d['file']))
            l=ctx.layouts.get(tuple(r['keys']))
            ds=ctx.test if r['split']==DIAG else ctx.train
            pocket,_=ds.pocket(je.input_only(ds,r['id']))
            assert torch.equal(pocket.xyz,x['pocket']) and tensors_hash(x['pocket'],x['core'],x['tips'])==d['geometry']
            obs=je.Observation(l,SimpleNamespace(x=pocket.graph['x']),x['core'],x['tips'],x['pocket'],x['time'])
            h=x['h']
        assert tensors_hash(h)==d['features'] and layout_hash(obs.layout)==r['layout']
        torch.use_deterministic_algorithms(True)
        try:v=je.score_heads(model,obs,[h.cuda()])
        finally:torch.use_deterministic_algorithms(False)
        assert len(v['templates'])==r['n_templates']
        values[key]=dict(bond=v['bond_logits'],templates=v['templates'])
        if j%96==0:progress('forward',name,base,j)
    save_pt(path,values)
    save(seal,dict(weights=w,inputs=identity,sha256=sha(path),seconds=time.monotonic()-start))
    return path

def problem(l,v):
    b=v['bond'].double()
    s=(b[:,1]-b[:,0]).numpy()
    assert np.isfinite(s).all() and torch.isfinite(v['templates']).all()
    return next(problems(l,dict(scores=s,pre=v['templates']),dict(threshold=0.))),s
def blind(ctx,l,v,plus):
    p,s=problem(l,v)
    t=time.perf_counter()
    original,events=decode(p,ctx.policy)
    dms=1000*(time.perf_counter()-t)
    d=pack(l,p,(original,events),[dms])
    assert all(ev['nodes']<=4096 for ev in events) and sum(ev['nodes'] for ev in events)<=32768
    t=time.perf_counter()
    search=Search(p)
    score=search.score(original)
    result=dict(D=d,D_score=score,threshold=p.order)
    if plus:
        selected,stats=search.choose(original)
        ms=1000*(time.perf_counter()-t)
        result.update(plus=pack(l,p,(selected,[]),[dms+ms]),search=dict(stats,extra_ms=ms))
    return result
def counts(rows):
    n=sum(x['singles'] for x in rows)
    v=dict(total=len(rows),truth=n,exact=sum(x['exact'] for x in rows),nonempty=sum(x['exact'] for x in rows if x['singles']),
        supported=sum(x['exact'] for x in rows if x['supported']),nonempty_n=sum(bool(x['singles']) for x in rows),
        support_n=sum(x['supported'] for x in rows),Q=mean(x['exact'] for x in rows))
    for prefix in ['','raw_']:
        tp,fp=[sum(x[prefix+k] for x in rows) for k in ['tp','fp']]
        v.update({prefix+k:w for k,w in dict(tp=tp,fp=fp,fn=n-tp,precision=tp/(tp+fp) if tp+fp else None,recall=tp/n if n else None,
           f1=2*tp/(n+tp+fp) if n+tp+fp else None).items()})
    return v
def measure(ctx,name,base,mode_name,records,fp,path,seal):
    assert sha(fp)==seal['scores'] and sha(path)==seal['predictions']
    preds=read(path)
    if not hasattr(ctx,"targets"):
        with (FIX/"label_before_after.csv").open() as stream:
            ctx.targets={(DEV if r["split"]=="train" else DIAG,int(r["id"])):r for r in csv.DictReader(stream) if r["split"] in ("train","test")}
    scores_all=load_pt(fp)
    cases=[]
    errors=[]
    metrics=[]
    ref={}
    if not base and name in ctx.valid:
        ref={tag(r):r for r in read(ctx.valid[name]/'eval.json')['cases']}
    for split in [DEV,DIAG]:
        subset_r=[r for r in records if r['split']==split]
        if not subset_r:continue
        ds=ctx.test if split==DIAG else ctx.train
        for level in LEVELS:
            probs=[]
            labels=[]
            start=len(cases)
            for r in subset_r:
                if r['noise']!=level:continue
                k=tag(r)
                i=r['id']
                t=ctx.targets[split,i]
                n=int(t['singles'])
                h=ctx.history['dev' if split==DEV else 'diagnostic',i]
                group='seen' if int(h['connector_seen']) else 'library_only' if int(h['poses']) or int(h['observations']) else 'unmatched'
                meta=dict(model=name+'_'+mode_name,seed=base,split=split,noise=level,id=i,parent=r.get('graph'),history=group)
                pos=set()
                raw=set()
                v=preds.get(k)
                l=None
                lab=[]
                s=np.empty(0)
                choice=None
                info={}
                if v is not None:
                    l=ctx.layouts.get(tuple(r['keys']))
                    lab=(supervision(l,ds[i]['targets'])[0]>0).tolist()
                    pos={e for e,y in enumerate(lab) if y}
                    b=scores_all[k]['bond'].double()
                    s=(b[:,1]-b[:,0]).numpy()
                    labels.extend(lab)
                    probs.extend(s.tolist())
                    raw=set(np.flatnonzero(s>=0).tolist())
                    assert raw==set(v['threshold'])
                    choice=v[mode_name]
                    if mode_name=='plus':info=v['search']
                    if ref:
                        assert sorted(x[0] for x in v['D']['links'])==ref[k]['D'] and sorted(raw)==ref[k]['raw']
                dec=project(l,dict(truth=lab,scores=expit(s).tolist(),status=r['status'],singles=n,layout=r.get('layout')),choice)
                chosen=sorted(dec['selected'])
                events=v['D']['events'] if v else []
                if ref and mode_name=='D':assert dec['exact']==ref[k]['exact']
                row=dict(**meta,singles=n,status=r['status'],supported=int(t['supervised_joint']=='1'),positive=sorted(pos),raw=sorted(raw),
                    selected=chosen,exact=dec['exact'],tp=dec['tp'],fp=dec['fp'],fn=n-dec['tp'],raw_tp=len(raw&pos),raw_fp=len(raw-pos),
                    missing=n-len(pos),threshold_pass=len(raw),below=len(pos-raw),blocked=len((pos&raw)-set(chosen)),
                    D_nodes=sum(x['nodes'] for x in events),D_limit=int(any(x['limited'] for x in events)),conflicts=len(events),
                    score=info.get('score',v['D_score'] if v else 0.),D_score=v['D_score'] if v else 0.,
                    D_ms=v['D']['median_ms'] if v else 0.,decode_ms=dec['ms'] or 0.,plus_ms=info.get('extra_ms',0.),
                    plus_limit=info.get('truncated',0),plus_nodes=info.get('nodes',0),outer=info.get('outer',0),visits=info.get('visits',0),
                    pruned=info.get('pruned',0),checks=info.get('checks',0),scored=info.get('scored',0),fallback=info.get('fallback',0))
                row['limited']=int(row['D_limit'] or row['plus_limit'])
                row['D']=chosen
                cases.append(row)
                origin={e['edge']:e for e in events}
                for x in prior.rank_info(l,s,row,choice):
                    e=x['edge']
                    errors.append(dict(**meta,**x,D_reason=origin.get(e,{}).get('result',''),
                        D_limit=origin.get(e,{}).get('limited',False),method=mode_name,
                        index_block=int(e in raw and e not in chosen),plus_cut=row['plus_limit']))
            rows=cases[start:]
            m=counts(rows)
            missing=m['truth']-sum(labels)
            assert (m['total'],m['truth'],missing,m['support_n'],m['nonempty_n'])==((128,531,0,128,128) if split==DEV else (100,353,95,56,94))
            ap=precision_recall_curve(np.array(labels,dtype=bool),np.array(probs),missing)[1]
            m.update(model=name+'_'+mode_name,seed=base,split=split,noise=level,ap=ap,
              unavailable=sum(r['status']=='input_unavailable' for r in rows),empty=sum(r['status']=='no_candidates' for r in rows))
            for key in ['missing','threshold_pass','below','blocked','D_nodes','D_limit','conflicts','score','D_score','D_ms','decode_ms',
                        'plus_ms','plus_limit','plus_nodes','outer','visits','pruned','checks','scored','fallback','limited']:
                m[key]=sum(r[key] for r in rows)
            m.update(limit_rate=m['limited']/len(rows),plus_limit_rate=m['plus_limit']/len(rows))
            metrics.append(m)
    return dict(metrics=metrics,cases=cases,errors=errors,seal=seal)
def evaluate(ctx,name,m,base,plus=False,both=False,decoder='D'):
    before=rng()
    w=weight(m)
    train=m.training
    try:
        identity=inputs(ctx,base,both)
        modes=['D','plus'] if plus else [decoder]
        folder=O/'eval'/str(base)/name
        folder.mkdir(exist_ok=True,parents=True)
        if all((folder/(d+'.json')).exists() for d in modes):
            for d in modes:
                r=read(folder/(d+'.json'))
                assert r['seal']['weights']==w and r['seal']['inputs']==identity
            return
        fp=scores(ctx,name,m,base,both,identity)
        path=folder/'predictions.json'
        if (folder/'sealed.json').exists():
            seal=read(folder/'sealed.json')
            assert seal['weights']==w and seal['inputs']==identity and seal['method']==modes
            for d in modes:
                result=measure(ctx,name,base,d,subset(ctx,base,both),fp,path,seal)
                save(folder/(d+'.json'),result)
                progress('rescored',base,name,d,[v['exact'] for v in result['metrics']])
            return
        tensors=load_pt(fp)
        recs=subset(ctx,base,both)
        pred={}
        start=time.monotonic()
        archive={tag(v):v for v in read(ctx.valid[name]/'predictions.json')} if not base and name in ctx.valid else {}
        for j,r in enumerate(recs,1):
            if not r['n']:continue
            k=tag(r)
            l=ctx.layouts.get(tuple(r['keys']))
            assert layout_hash(l)==r['layout']
            x=blind(ctx,l,tensors[k],'plus' in modes)
            if archive:
                assert x['D']['links']==archive[k]['choice']['links'] and x['D']['events']==archive[k]['choice']['events']
            pred[k]=x
            if j%96==0:progress('decode',base,name,j,len(recs))
        save(path,pred)
        seal=dict(weights=w,inputs=identity,scores=sha(fp),predictions=sha(path),selection_s=time.monotonic()-start,method=modes)
        save(folder/'sealed.json',seal)
        print(now(),'sealed',base,name,seal,flush=True)
        assert w==weight(m) and frozen(ctx.enc,m)==ctx.cfg['frozen']
        for d in modes:
            result=measure(ctx,name,base,d,recs,fp,path,seal)
            save(folder/(d+'.json'),result)
            progress('measured',base,name,d,[v['exact'] for v in result['metrics']])
    finally:
        mode(ctx.enc,m,train)
        restore(before)
        assert pt.random_digest(before)==pt.random_digest(rng())
def counterfactual(ctx):
    a,b=[read(ctx.valid[name]/'eval.json')['cases'] for name in ['C','C3']]
    losses=[tag(r) for r,v in zip(a,b,strict=True) if r['split']==DEV and r['exact'] and not v['exact']]
    preds=[{tag(x):x for x in read(ctx.valid[name]/'predictions.json')} for name in ['C','C3']]
    values=load_pt(ctx.valid['C3']/'scores.pt')
    former=load_pt(ctx.valid['C']/'scores.pt')
    lost=[]
    four=[]
    for r in ctx.records:
        key=tag(r)
        if key not in losses:continue
        l=ctx.layouts.get(tuple(r['keys']))
        p,s=problem(l,values[key])
        prev=problem(l,former[key])[1]
        old,cur=[{e:k for e,k,_ in a[key]['choice']['links']} for a in preds]
        outside=[e for e in old if e not in p.order]
        d=blind(ctx,l,values[key],True)
        assert d['D']['links']==preds[1][key]['choice']['links']
        info=dict(id=r['id'],noise=r['noise'],tag=key)
        lost.append(dict(**info,old=old,new=cur,exits=len(outside),below=outside,old_s={e:float(prev[e]) for e in old},
              new_s={e:float(s[e]) for e in old},new_chosen_s={e:float(s[e]) for e in cur},
              limited=any(e['limited'] for e in d['D']['events'])))
        if outside:continue
        for case,seed,opt in [('old_reoptimized',old,True),('D',cur,False),('D_reoptimized',cur,True),('Dplus',{e:k for e,k,_ in d['plus']['links']},False)]:
            search=Search(p)
            if opt:
                sol,val,cut=search.assign(tuple(seed),seed)
                status='最佳已找到' if cut else '固定边集最优'
                nodes=search.stats['nodes']
            else:
                sol=seed
                val=search.score(sol)
                cut=bool(d['search']['truncated']) if case=='Dplus' else any(e['limited'] for e in d['D']['events'])
                status='最佳已找到' if case=='Dplus' else '原始输出'
                nodes=d['search']['nodes'] if case=='Dplus' else sum(e['nodes'] for e in d['D']['events'])
            occupancy(p,sol)
            four.append(dict(**info,case=case,edges=sorted(sol),templates=sol,score=val,limited=cut,status=status,nodes=nodes))
    table('LOST_13.csv',lost)
    table('FOUR_CASE_COUNTERFACTUAL.csv',four)
    assert len(lost)==13 and sum(v['exits']>0 for v in lost)==9 and not any(v['limited'] for v in lost)
    assert {(v['noise'],v['id']) for v in four}=={('low',35088),('medium',80939),('medium',58941),('high',40493)}
