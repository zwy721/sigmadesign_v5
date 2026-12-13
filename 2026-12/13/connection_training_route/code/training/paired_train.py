"""Both arms see the same actual noisy observations and frozen encoder output."""
from pathlib import Path
import time,random,json,os,math,hashlib
from types import SimpleNamespace
import torch
from common import load_pt,sha,content_hash,tensors_hash,write_table
from report import read,write,stamp
from joint import (DEVICE,setup_optimizer,frozen,mode,head_state,seed_all,rng,restore,
                   connection_loss,build_connection_inputs,supervision,entropy,norms,save_checkpoint,signature)
OUT=Path(__file__).resolve().parents[1]/'runs'

def arm(ctx,name):
    model=ctx.model()
    named,parts,opt,params=setup_optimizer(ctx.enc,model)
    assert params==read(ctx.SRC/'parameters.json')
    assert not opt.state and opt.state_dict()==ctx.init['optimizer']
    assert head_state(named)==ctx.info['initial_state']
    assert all(m.p==0 for m in model.modules() if isinstance(m,torch.nn.Dropout))
    assert all(m.dropout==0 for m in model.modules() if isinstance(m,torch.nn.MultiheadAttention))
    return SimpleNamespace(**locals())

def random_digest(d):
    return content_hash([d['python'],d['numpy'],tensors_hash(d['torch'],*d['cuda'])])

def derive(loss,a,keys,retain=True):
    g=torch.autograd.grad(loss,[a.named[k] for k in keys],allow_unused=True,retain_graph=retain)
    return dict(zip(keys,g,strict=True))

def backward(a,loss,edge,templ):
    if a.name=='A':
        loss.backward()
    else:
        # Compute only requested derivatives. An unused parameter keeps grad=None.
        grads=derive(edge,a,a.parts['shared']+a.parts['edge'])
        grads.update(derive(templ,a,a.parts['template'],False))
        assert grads.keys()==a.named.keys()
        for k,p in a.named.items():
            p.grad=grads[k]

def forward(a,obs,h,ys,trace=False):
    # Capture the actual logits passed into the original objective on the check batch.
    recorded={'edge':[],'template':[]}
    def record(fun,key):
        def call(*args,**kwargs):
            z=fun(*args,**kwargs)
            recorded[key].append((z if key=='edge' else z[1]).detach().clone())
            return z
        return call
    if trace:
        a.model.predict_bonds=record(a.model.predict_bonds,'edge')
        a.model.predict_templates=record(a.model.predict_templates,'template')
    try:
        result=connection_loss(a.model,a.model(obs,h),ys,template_weight=1.)
    finally:
        if trace:
            del a.model.predict_bonds,a.model.predict_templates
    assert torch.isfinite(torch.stack(result)).all()
    return result,recorded

def clip(a):
    n=torch.nn.utils.clip_grad_norm_(list(a.named.values()),1.,error_if_nonfinite=True).item()
    return n,min(1.,1./(n+1e-6))

def check(ctx,arms,obs,h,ys,start):
    data={}
    for a in arms:
        restore(start)
        a.opt.zero_grad(set_to_none=True)
        losses,logits=forward(a,obs,h,ys,True)
        edge=derive(losses[1],a,list(a.named))
        templ=derive(losses[2],a,list(a.named))
        assert {k for k,v in edge.items() if v is not None}==set(a.parts['shared']+a.parts['edge'])
        assert {k for k,v in templ.items() if v is not None}==set(a.parts['shared']+a.parts['template'])
        assert all(p.grad is None for p in a.named.values())
        backward(a,*losses)
        direct={k:p.grad.detach().clone() if p.grad is not None else None for k,p in a.named.items()}
        assert all(v is not None for v in direct.values())
        errs={}
        for branch,keys in a.parts.items():
            err=[]
            for k in keys:
                if branch=='template':expected=templ[k]
                elif branch=='edge' or a.name=='B':expected=edge[k]
                else:expected=edge[k]+templ[k]
                torch.testing.assert_close(direct[k],expected,rtol=1e-4,atol=1e-6)
                err.append((direct[k]-expected).abs().max().item())
            errs[branch]=max(err)
        ne,nt,ng=[norms(a.named,a.parts,x) for x in (edge,templ,direct)]
        assert ne['shared']>0 and nt['shared']>0 and all(v>0 for v in ng.values())
        gn,coef=clip(a)
        assert not a.opt.state and head_state(a.named)==ctx.info['initial_state']
        assert frozen(ctx.enc,a.model)==ctx.cfg['frozen']
        data[a.name]=dict(losses=[v.item() for v in losses],edge=ne,template=nt,applied=ng,
                          max_abs_error=errs,global_norm=gn,clip_factor=coef,optimizer_steps=0,
                          frozen_verified=True,logits={k:tensors_hash(*v) for k,v in logits.items()},
                          template_to_shared=nt['shared'] if a.name=='A' else 0.)
        a.opt.zero_grad(set_to_none=True)
    write(OUT/'precheck.json',data)
    assert data['A']['logits']==data['B']['logits'] and data['A']['losses']==data['B']['losses']
    assert data['B']['max_abs_error']['shared']==0.
    write(OUT/'GRADIENT_ROUTING_CHECK.json',dict(arms=data,identical_forward=True,rng=random_digest(start),
        routing='A uses original loss.backward. B uses grad(edge,S+E), grad(template,T); None preserved.'))
    print('Verified before clipping',data)
    restore(start)

class TraceNoise:
    def __init__(self,diffuser):
        self.diffuser=diffuser
    def forward_marginal(self,*args):
        noisy=self.diffuser.forward_marginal(*args)
        self.rotation=tensors_hash(noisy['R_t'])
        self.translation=tensors_hash(noisy['T_t'])
        return noisy

def inputs(ctx,ids,seed):
    rows=[ctx.train[i] for i in ids]
    for i,r in zip(ids,rows):
        assert r['source']['graph_id']==ctx.graphs[i]
    seed_all(seed)
    times=.01+.99*torch.rand(4)
    noise=TraceNoise(ctx.enc.native.diffuser)
    obs=build_connection_inputs([r['inputs'] for r in rows],ctx.train,ctx.layouts,noise,times)
    ys=[r['targets'] for r in rows]
    ent=0.
    pos=neg=valid=multi=missing=0
    for o,y in zip(obs,ys):
        lab,signals=supervision(o.layout,y)
        assert len(lab)>0 and (lab<=1).all()
        n=int((lab>0).sum())
        pos+=n
        neg+=len(lab)-n
        missing+=sum('ends' not in v for v in y['unreachable'])
        valid+=len(signals)
        terms=[entropy(t) for t in signals.values() if len(t.mask)>1]
        multi+=len(terms)
        ent+=sum(terms)/max(1,len(terms))/4
    before=rng()
    h=ctx.enc(obs)
    assert len(h)==4 and not any(t.requires_grad for t in h)
    shared_rng=rng()
    proof=dict(ids=ids,seed=seed,times=times.tolist(),rotation=noise.rotation,translation=noise.translation,
        coordinates=tensors_hash(*(t for o in obs for t in (o.core_pos,o.tips,o.pocket_pos))),
        encoder_input_rng=random_digest(before),pre_decoder_rng=random_digest(shared_rng),
        features=tensors_hash(*h),positives=pos,negatives=neg,valid_templates=valid,learnable=multi,
        no_candidate=missing,missing_template=pos-valid,H=ent)
    return obs,h,ys,shared_rng,proof

def train_step(a,obs,h,ys,start,proof):
    restore(start)
    a.opt.zero_grad(set_to_none=True)
    assert all(m.training for m in a.model.modules())
    losses,_=forward(a,obs,h,ys)
    backward(a,*losses)
    stats=norms(a.named,a.parts,{k:p.grad for k,p in a.named.items()})
    gn,coef=clip(a)
    assert stats['shared']>0 and stats['edge']>0
    a.opt.step()
    assert torch.isfinite(torch.cat([t.detach().flatten() for t in a.named.values()])).all()
    return dict(loss=losses[0].item(),edge=losses[1].item(),template_ce=losses[2].item(),
       kl=losses[2].item()-proof['H'],grad_norm=gn,clip_factor=coef,grad=stats,
       lrs=[g['lr'] for g in a.opt.param_groups],end_rng=random_digest(rng()))

def health(ctx,a,step):
    assert frozen(ctx.enc,a.model)==ctx.cfg['frozen']
    assert all(signature(Path(k))==v for k,v in ctx.cfg['data'].items())
    assert [g['lr'] for g in a.opt.param_groups]==[1e-5,1e-4]
    for k in a.parts['shared']+a.parts['edge']:
        assert int(a.opt.state[a.named[k]]['step'])==step
    assert all(0<int(v['step'])<=step for v in a.opt.state.values())
    digest=head_state(a.named)
    changes={b:sum(digest[k]!=ctx.info['initial_state'][k] for k in keys) for b,keys in a.parts.items()}
    assert all(changes.values())
    return dict(changed=changes,weights=content_hash(digest),frozen=ctx.cfg['frozen'],
                optimizer_steps={k:int(a.opt.state[p]['step']) for k,p in a.named.items() if p in a.opt.state})

def save(ctx,arms,step):
    stamp_rng=rng()
    files={}
    for a in arms:
        folder=OUT/a.name
        folder.mkdir(exist_ok=True)
        path=folder/('checkpoint.pt' if step==3000 else f'rolling_{step//250%2}.pt')
        check=health(ctx,a,step)
        save_checkpoint(path,dict(step=step,arm=a.name,decoder=a.model.state_dict(),optimizer=a.opt.state_dict(),
            rng=stamp_rng,health=check,source=sha(OUT/'SOURCE.json'),plan=sha(OUT/'PLAN.json')))
        files[a.name]=dict(path=str(path.relative_to(OUT)),sha256=sha(path),health=check)
        if step==3000:
            ck=load_pt(path)
            assert ck['step']==3000 and all(torch.equal(v.cpu(),ck['decoder'][k]) for k,v in a.model.state_dict().items())
    write(OUT/'latest.json',dict(step=step,files=files))
    print(stamp(),'paired checkpoint',step)

def train_pair(ctx,evaluate,update):
    arms=[arm(ctx,s) for s in ('A','B')]
    assert {v.data_ptr() for v in arms[0].named.values()}.isdisjoint({v.data_ptr() for v in arms[1].named.values()})
    write(OUT/'PARAMETERS.json',arms[0].params)
    ids=ctx.manifest['ids'].copy()
    ctx.graphs=dict(zip(ids,ctx.manifest['graph_by_id'],strict=True))
    random.Random(2026).shuffle(ids)
    ids=ids[:12000]
    assert len(set(ids))==12000
    with (ctx.SRC/'training.jsonl').open() as f:
        original=[json.loads(next(f)) for _ in range(3000)]
    assert all(v['ids']==ids[j*4:j*4+4] and v['microbatch']==4 for j,v in enumerate(original))
    plan=dict(deterministic_decoder=True,ids=ids,steps=3000,seed=2026,seed_rule='2026 + 1000003 * step (one-based)',batch=4,
              inputs='One noisy batch and frozen encoder call per step, identical tensors for both arms',
              initial=sha(ctx.SRC/'step_000000/checkpoint.pt'),manifest=sha(ctx.SRC/'manifest.json'),
              code={p.name:sha(p) for p in Path(__file__).parent.glob('*.py') if p.name!='results.py'},
              scope='full_joint A vs template_head_only_gradient B',lr=ctx.cfg['lr'],clip=1.,weight_decay=1e-4)
    if (OUT/'PLAN.json').exists():assert plan==read(OUT/'PLAN.json')
    write(OUT/'PLAN.json',plan)
    restore(ctx.init['rng'])
    journal=OUT/'training.jsonl'
    start=0
    if (OUT/'latest.json').exists():
        latest=read(OUT/'latest.json')
        start=latest['step']
        for a in arms:
            v=latest['files'][a.name]
            assert sha(OUT/v['path'])==v['sha256']
            ck=load_pt(OUT/v['path'])
            assert ck['step']==start and ck['arm']==a.name and ck['plan']==sha(OUT/'PLAN.json') and ck['source']==sha(OUT/'SOURCE.json')
            a.model.load_state_dict(ck['decoder'],strict=True)
            a.opt.load_state_dict(ck['optimizer'])
            assert health(ctx,a,start)==ck['health']
            restore(ck['rng'])
    if not (OUT/'baseline/eval.json').exists():
        baseline=evaluate(ctx,ctx.model(),'baseline',0)
        old=read(ctx.SRC/'eval_000000.json')
        assert baseline['supervision_sha256']==old['supervision_sha256']
        for r,s in zip(baseline['cases'],old['cases'],strict=True):
            assert all(r[k]==s[k] for k in ('id','noise','split','raw','D','exact'))
    else:
        baseline=read(OUT/'baseline/eval.json')
    assert baseline['weights']==content_hash(ctx.info['initial_state'])
    write(OUT/'eval_000000.json',baseline)
    if journal.exists():
        rows=journal.read_text().splitlines(keepends=True)
        assert len(rows)>=start
        if len(rows)>start:
            (OUT/f'uncommitted_{time.time_ns()}.jsonl').write_text(''.join(rows[start:]))
            journal.write_text(''.join(rows[:start]))
    update(phase='paired_train',step_A=start,step_B=start)
    t0=time.monotonic()
    with journal.open('a',buffering=1) as f:
        for i in range(start+1,3001):
            batch=ids[(i-1)*4:i*4]
            obs,h,ys,pre,proof=inputs(ctx,batch,2026+1000003*i)
            assert all(proof[k]==original[i-1][k] for k in ('ids','times','seed','positives','negatives','learnable','valid_templates'))
            torch.use_deterministic_algorithms(True)
            if i==1:
                assert proof['learnable']>0
                check(ctx,arms,obs,h,ys,pre)
            results={a.name:train_step(a,obs,h,ys,pre,proof) for a in arms}
            torch.use_deterministic_algorithms(False)
            assert results['A']['end_rng']==results['B']['end_rng']
            assert proof['features']==tensors_hash(*h)
            assert proof['coordinates']==tensors_hash(*(t for o in obs for t in (o.core_pos,o.tips,o.pocket_pos)))
            if i==1:
                assert results['A']['loss']==results['B']['loss']
                for a in arms:health(ctx,a,1)
            print(json.dumps(dict(step=i,inputs=proof,**results),allow_nan=False),file=f)
            if i<=3 or i%25==0:
                update(step_A=i,step_B=i,elapsed=time.monotonic()-t0)
                print(stamp(),i,[(a,round(r['edge'],6),round(r['kl'],6)) for a,r in results.items()])
            if i%250==0:
                f.flush()
                os.fsync(f.fileno())
                save(ctx,arms,i)
    history=[json.loads(row) for row in journal.open()]
    assert len(history)==3000
    assert all(d['step']==j+1 and d['inputs']['ids']==ids[4*j:4*j+4] for j,d in enumerate(history))
    coverage={k:sum(r['inputs'][k] for r in history) for k in ('positives','negatives','learnable','valid_templates','missing_template','no_candidate')}
    coverage.update(examples=len(ids),unique=len(set(ids)),parents=len({ctx.graphs[i] for i in ids}),excluded_seen=0)
    write(OUT/'PAIRED_INPUTS.json',dict(coverage=coverage,plan=sha(OUT/'PLAN.json'),journal=sha(journal),
        mode=plan['inputs'],batches=[r['inputs'] for r in history],pairs=3000,post_rng_equal=True))
    for a in arms:
        h=health(ctx,a,3000)
        report=evaluate(ctx,a.model,a.name,3000)
        assert report['weights']==h['weights'] and report['supervision_sha256']==baseline['supervision_sha256']
        assert health(ctx,a,3000)==h
    update(phase='report',coverage=coverage)
