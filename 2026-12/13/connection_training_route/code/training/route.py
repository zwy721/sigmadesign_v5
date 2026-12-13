from pathlib import Path
import json,os,time,random,traceback,shutil,sys,math,copy
from types import SimpleNamespace
from report import read,write,stamp,table
ROOT=Path(__file__).resolve().parent
O=ROOT.parent/'runs'
start=int(os.environ.get('ROUTE_START',time.time()))
def get(name,default=None):
    return read(O/name) if (O/name).exists() else default
def lock(name,data):
    if (O/name).exists():assert read(O/name)==data,name
    else:write(O/name,data)
    return data
config=lock('CONFIG.json',dict(start=get('CONFIG.json',{}).get('start',start),gpu=7,seed=2026,
    dataset='CrossDocked2020 soft-2 rms-soft-ce-v1',tau_A=.43945141729210935,manifest_n=91146,parents=8200,
    optimizer='AdamW',lr_S=0,lr_ET=.0001,lr_B_S=.00001,weight_decay=.0001,clip_all=1,batch=4,effective=4,
    precision='FP32, original backend, decoder deterministic',scaler=None,F='SigmaDock eval frozen',SET='train, dropout 0',
    route='grad(edge+0.1*rank_if_R,S+E), grad(soft CE,T)',threshold=0,decoder='original singleton logit D',
    per_conflict=4096,per_input=32768,branch_steps=3000,probe='first 4 plan batches frozen, noise thirds by actual t',
    noise='2026+1000003*global_sampler_step',shuffle='random.Random(2026+epoch_index), continuous stream',
    baseline='joint step 0 = overnight edge 30000',prompt=next(ROOT.parent.glob('*.md')).name))
rules=lock('DECISION_RULES.json',dict(updates_all=80000,wall_seconds=86400,epochs_max=3,
    primary='sum exact dev low/medium/high /384',gate='delta >=8, >=2 levels nondecreasing, worst >=-2, each D F1 delta >=-.02, all validity checks',
    eval='1500,3000, then every 3000 and epoch boundaries; complete short pair before any decision',
    epoch='ceil(N*epoch/4), last floor(3*N/4) to respect hard cap',
    stop='before epoch 1 two consecutive R deltas <= -3pp; after coverage last 2 G and new R in last 3 at boundary, plateau after 3 without new R',
    choice='eligible G only, exact sum then mean D F1 then earliest. C failure -> step0',
    attribution='unique dev parents across noise with missed truth orbit and strictly higher same-port mutually exclusive wrong candidate; vs above threshold D block without such competitor or limit. Exclude all images of any true edge under whole-fragment automorphisms. Ambiguous partial matches abstain. Nonzero max wins; tie R. Neither -> stop.',
    R='mean molecule mean softplus(negative-positive), top4 descending, stable candidate id, zero if none, 0.1, G and +4 exact vs matched control',
    Dplus='beam 32 edge sets, add/skip/single replacement; DFS reassign templates, sum(s+z-max U z), stable descending s,z then index, lexical ties; each proposed state + each template visit costs one unit, 4096 per assignment / 32768 per input. G vs D.',
    pairing='regenerate from actual seeds, compare all hashes, fallback fresh BC on first mismatch. Cache exact CPU h and RNG for matched R when possible.',
    reserve='short pair 6000 steps and 5400s incl eval, long reserve 900s at evaluation, 180s final report'))
S=get('STATUS.json',dict(updates=0,arms={},coverage={},choice=None,stop=None))
def update(**kw):
    S.update(kw,updated=stamp(),elapsed_s=time.time()-config['start'],pid=os.getpid())
    S.update(remaining_updates=80000-S['updates'],remaining_s=max(0,86400-S['elapsed_s']))
    write(O/'STATUS.json',S)
    if 'phase' in kw or 'status' in kw:print(stamp(),kw,flush=True)
if S.get('status')=='COMPLETED':sys.exit(0)
update(status='RUNNING',phase='imports')
import run as ab
import paired_train as pt
import torch,numpy as np
from common import tensors_hash,sha,load_pt,content_hash,save_pt
from joint import rng,restore,head_state,frozen,mode,save_checkpoint,supervision
import routing_eval as ev
AB=ab.OUT
ab.OUT=O
ab.update=update
memory={}
reports={}
class Budget(Exception):pass
def preflight():
    global ctx,plan,old,proofs
    ctx=ab.initialize()
    ctx.graphs=dict(zip(ctx.manifest['ids'],ctx.manifest['graph_by_id'],strict=True))
    origin=read(AB/'PLAN.json')
    assert origin['initial']==sha(ctx.SRC/'step_000000/checkpoint.pt') and origin['manifest']==sha(O/'manifest.json')
    for k,h in origin['code'].items():ab.checked(AB.parent/'scripts'/k,h)
    assert read(AB/'EVAL_PARITY_30K.json')['pass_check']
    assert sha(AB/'training.jsonl')==read(AB/'PAIRED_INPUTS.json')['journal']
    old=[json.loads(line) for line in (AB/'training.jsonl').open()]
    plan=[]
    for epoch in range(6):
        ids=list(ctx.manifest['ids'])
        random.Random(2026+epoch).shuffle(ids)
        plan.extend(ids)
    assert plan[:12000]==origin['ids'] and len(old)==3000
    lock('PLAN.json',dict(ids=plan[:320000],seed=config['noise'],batch=4,epoch_n=len(ids),
         initial=origin['initial'],manifest=origin['manifest'],baseline_plan=sha(AB/'PLAN.json')))
    files=['report.md','PLAN.json','training.jsonl','latest.json','PAIRED_INPUTS.json','EVAL_PARITY_30K.json']
    for name in ['baseline','A','B']:
        src=AB/name
        if not (O/name).exists():(O/name).symlink_to(src)
        assert (O/name).resolve()==src.resolve()
        val=read(src/'eval.json')
        seal=read(src/'sealed.json')
        assert seal==val['sealed'] and seal['input_sha256']==sha(O/'evaluation_inputs.json') and seal['encoder_sha256']==sha(O/'encoder_index.json')
        ab.checked(src/'scores.pt',seal['score_sha256'])
        ab.checked(src/'predictions.json',seal['prediction_sha256'])
        files.extend(name+'/'+k for k in ['sealed.json','eval.json','TEMPLATES.csv'])
        if name!='baseline':
            v=read(AB/'latest.json')['files'][name]
            ab.checked(src/'checkpoint.pt',v['sha256'])
            assert val['weights']==v['health']['weights']
        reports[name]=val
    base=reports['baseline']
    assert base['weights']==content_hash(ctx.info['initial_state'])
    assert [m['nonempty'] for m in base['metrics']]==[39,26,27,25,17,21]
    assert [round(m['ap'],5) for m in base['metrics'][:3]]==[.55179,.34742,.34713]
    lock('eval_000000.json',base)
    assert sha(AB/'report.md')=='328e83550a0b21aba9c95abd7d7f4e55c07b60bf5e355d07ed28facae91cb7fd'
    prov=dict(archived=ctx.info,prior=str(AB),prior_files={k:sha(AB/k) for k in files},
        prompt=sha(ROOT.parent/config['prompt']),plan=sha(O/'PLAN.json'),rules=sha(O/'DECISION_RULES.json'),
        config=sha(O/'CONFIG.json'),source=sha(O/'SOURCE.json'),revision={p.name:sha(p) for p in ROOT.glob('*') if p.is_file()})
    write(O/'PROVENANCE.json',prov)
    lock('SOURCE_CHECKPOINTS.json',dict(step0=origin['initial'],edge=ctx.info['upstream_sha256'],archived_AB=read(AB/'latest.json')['files']))
    params=read(AB/'PARAMETERS.json')
    for t in params['tensors']:
        t.update(backprop=t['trainable'],allow_update_C_R=t['branch'] in ['edge','template'],lr_B=t['lr'])
        if t['branch']=='shared':t['lr']=0.
    lock('PARAMETERS.json',params)
    print('confirmed',base['weights'],params['counts'])
    restore(ctx.init['rng'])

def arm(name,source='baseline'):
    a=pt.arm(ctx,name)
    if name!='Bnew':a.opt.param_groups[0]['lr']=0.
    if source!='baseline':reload_arm(a,O/source/'checkpoint.pt')
    return a
def reload_arm(a,path):
    ck=load_pt(path)
    assert ck['plan']==sha(O/'PLAN.json') and ck['source']==sha(O/'SOURCE.json')
    a.model.load_state_dict(ck['decoder'],strict=True)
    a.opt.load_state_dict(ck['optimizer'])
    restore(ck['rng'])
    assert health(a,ck['sampler'])==ck['health']
    return ck
def health(a,i):
    assert frozen(ctx.enc,a.model)==ctx.cfg['frozen']
    assert [g['lr'] for g in a.opt.param_groups]==[1e-5 if a.name=='Bnew' else 0.,1e-4]
    dig=head_state(a.named)
    changes={k:sum(dig[n]!=ctx.info['initial_state'][n] for n in keys) for k,keys in a.parts.items()}
    assert bool(changes['shared'])==(a.name=='Bnew' and i>0)
    if i:
        assert changes['edge'] and changes['template']
        assert all(int(a.opt.state[a.named[k]]['step'])==i for k in a.parts['shared']+a.parts['edge'])
    return dict(changed=changes,weights=content_hash(dig),frozen=ctx.cfg['frozen'],step=i)
def initial_check(b,c,batch):
    obs,h,ys,pre,_=batch
    assert {v.data_ptr() for v in b.named.values()}.isdisjoint(v.data_ptr() for v in c.named.values())
    data={}
    for a in [b,c]:
        restore(pre)
        losses,logits=pt.forward(a,obs,h,ys,True)
        edge,temp=[pt.derive(x,a,list(a.named)) for x in losses[1:]]
        for task,k in [(edge,'edge'),(temp,'template')]:
            assert {n for n,v in task.items() if v is not None}==set(a.parts['shared']+a.parts[k])
        pt.backward(a,*losses)
        grad={n:p.grad for n,p in a.named.items()}
        assert all(torch.equal(v,(temp if n in a.parts['template'] else edge)[n]) for n,v in grad.items())
        d=dict(logits={k:tensors_hash(*v) for k,v in logits.items()},losses=[x.item() for x in losses],
            gradient_hashes=[tensors_hash(*(x for x in g.values() if x is not None)) for g in [edge,temp,grad]],
            norms=[pt.norms(a.named,a.parts,g) for g in [edge,temp,grad]],clip=pt.clip(a),optimizer_steps=0,
            initial=health(a,0),end_rng=pt.random_digest(rng()))
        assert not a.opt.state and all(v>0 for v in d['norms'][-1].values())
        data[a.name]=d
        a.opt.zero_grad(set_to_none=True)
    assert data[b.name]==data[c.name]
    restore(pre)
    write(O/'FREEZE_AND_GRADIENT_CHECK.json',dict(before=data,equal=True,route='S/E edge only, T template only, all clipped together',F_eval=True,dropout=0))
def inputs(i,cache=False):
    ids=plan[4*(i-1):4*i]
    seed=2026+1000003*i
    fp=O/'paired_h'/f'{i:04}.pt'
    if i not in memory and fp.exists():memory[i]=load_pt(fp)
    if i not in memory:
        data=pt.inputs(ctx,ids,seed)
        if cache:
            memory[i]=([v.detach().cpu().contiguous().clone() for v in data[1]],data[3],data[4])
            if shutil.disk_usage(O).free>1600000000:save_pt(fp,memory[i])
        return data
    hs,pre,proof=memory[i]
    def replay(obs):
        assert pt.random_digest(rng())==proof['encoder_input_rng']
        assert tensors_hash(*(t for o in obs for t in (o.core_pos,o.tips,o.pocket_pos)))==proof['coordinates']
        restore(pre)
        return [x.cuda() for x in hs]
    proxy=SimpleNamespace(train=ctx.train,layouts=ctx.layouts,graphs=ctx.graphs,enc=SimpleNamespace(native=ctx.enc.native))
    class Cached:
        native=ctx.enc.native
        def __call__(self,obs):return replay(obs)
    proxy.enc=Cached()
    data=pt.inputs(proxy,ids,seed)
    assert data[4]==proof
    return data
def pairing():
    restore(ctx.init['rng'])
    if not (O/'PAIRING.json').exists():
        update(phase='check_B_replay')
        for i in range(1,3001):
            batch=inputs(i,True)
            diff=[k for k,v in batch[4].items() if old[i-1]['inputs'][k]!=v]
            if diff:break
            if i%100==0:update(replay_verified=i)
        write(O/'PAIRING.json',dict(reuse_B=not diff,checked=i,difference=diff,actual=batch[4],archived=old[i-1]['inputs']))
    if (O/'C_latest.json').exists():
        for j in range(1,3001):
            fp=O/'paired_h'/f'{j:04}.pt'
            if fp.exists() and j not in memory:memory[j]=load_pt(fp)
    p=read(O/'PAIRING.json')
    print('reuse B',p['reuse_B'],p['difference'])
    restore(ctx.init['rng'])
    return ['C'] if p['reuse_B'] else ['Bnew','C']
def ranked(a,obs,h,ys,pre,proof):
    restore(pre)
    a.opt.zero_grad(set_to_none=True)
    contexts=a.model(obs,h)
    _,ce,temp=pt.connection_loss(a.model,contexts,ys,template_weight=1.)
    terms=[]
    count=[]
    for c,y in zip(contexts,ys):
        lab,_=supervision(c.obs.layout,y)
        raw=a.model.predict_bonds(c)
        s=raw[:,1]-raw[:,0]
        scores=s.detach().cpu().tolist()
        pos=torch.where(lab>0)[0].tolist()
        neg,_=ev.competitors(c.obs.layout,pos)
        pairs=[(j,k) for j in pos for k in sorted(neg[j],key=lambda k:(-scores[k],k))[:4]]
        count.append(len(pairs))
        if pairs:
            p,n=zip(*pairs)
            terms.append(torch.nn.functional.softplus(s[list(n)]-s[list(p)]).mean())
        else:terms.append(s.sum()*0)
    rank=torch.stack(terms).mean()
    edge=ce+0.1*rank
    loss=edge+temp
    assert torch.isfinite(torch.stack([loss,ce,rank,temp])).all()
    pt.backward(a,loss,edge,temp)
    stats=pt.norms(a.named,a.parts,{k:p.grad for k,p in a.named.items()})
    gn,coef=pt.clip(a)
    assert stats['shared']>0 and stats['edge']>0
    a.opt.step()
    assert all(torch.isfinite(p).all() for p in [torch.cat([x.detach().flatten() for x in a.named.values()])])
    return dict(loss=loss.item(),edge=ce.item(),rank=rank.item(),pairs=count,template_ce=temp.item(),
        grad=stats,grad_norm=gn,clip_factor=coef,end_rng=pt.random_digest(rng()))

def coverage(offset,i):
    ids=plan[offset*4:(offset+i)*4]
    return dict(visits=len(ids),unique=len(set(ids)),parents=len({ctx.graphs[j] for j in ids}),excluded_seen=0)
def save(arms,branch,i,offset,evalstep):
    states={}
    for a in arms:
        tag=f'{a.name}_{i:06d}' if evalstep else f'{a.name}_rolling_{(i//250)%2}'
        path=O/tag/'checkpoint.pt'
        path.parent.mkdir(exist_ok=True)
        h=health(a,i+offset)
        save_checkpoint(path,dict(step=i,sampler=i+offset,global_updates=S['updates'],arm=a.name,decoder=a.model.state_dict(),
              optimizer=a.opt.state_dict(),scaler=None,rng=rng(),health=h,source=sha(O/'SOURCE.json'),plan=sha(O/'PLAN.json')))
        states[a.name]=dict(tag=tag,sha256=sha(path),health=h)
        write(path.with_suffix('.json'),states[a.name])
    write(O/(branch+'_latest.json'),dict(step=i,offset=offset,states=states,updates=S['updates']))
    S['coverage'][branch]=coverage(offset,i)
    update(checkpoint=i)
    print(stamp(),'checkpoint',branch,i,S['coverage'][branch])
def evaluate(a,i,offset):
    tag=f'{a.name}_{i:06d}'
    folder=O/tag
    if not (folder/'eval.json').exists():
        if S['remaining_s']<540:raise Budget('评价预留不足')
        result=ab.evaluate(ctx,a.model,tag,i+offset)
    else:result=read(folder/'eval.json')
    assert result['weights']==read(folder/'checkpoint.json')['health']['weights']
    assert result['supervision_sha256']==reports['baseline']['supervision_sha256']
    reports[tag]=result
    if not (O/'probe'/(tag+'.json')).exists():
        model=ctx.model()
        model.load_state_dict(load_pt(folder/'checkpoint.pt')['decoder'])
        ev.probe(O,ctx,model,tag,probes)
    assert frozen(ctx.enc,a.model)==ctx.cfg['frozen']
def stats(tag):
    m=reports[tag]['metrics'][:3]
    return [v['exact'] for v in m],[v['D_f1'] for v in m]
def total(tag):return sum(stats(tag)[0])
def gate(tag,ref):
    x,y=stats(tag)
    u,v=stats(ref)
    diff=[j-k for j,k in zip(x,u)]
    f=[j-k for j,k in zip(y,v)]
    return dict(pass_G=sum(diff)>=8 and sum(d>=0 for d in diff)>=2 and min(diff)>=-2 and min(f)>=-.02,
        model=tag,ref=ref,exact=x,delta=diff,delta_R_pp=sum(diff)*100/384,delta_f1=f)
def segment(branch,source,names,offset):
    global probes
    latest=get(branch+'_latest.json',{})
    i0=latest.get('step',0)
    if i0 and latest['updates']>S['updates']:S['updates']=latest['updates']
    if not latest and (S['remaining_s']<5400 or S['remaining_updates']<3000*len(names)):raise Budget('配对预算不足')
    arms=[arm(n,source) for n in names]
    restore(ctx.init['rng'] if source=='baseline' else load_pt(O/source/'checkpoint.pt')['rng'])
    if latest:
        for a in arms:
            data=latest['states'][a.name]
            path=O/data['tag']/'checkpoint.pt'
            ab.checked(path,data['sha256'])
            reload_arm(a,path)
    journal=O/(branch+'_training.jsonl')
    if journal.exists():
        rows=journal.read_text().splitlines(keepends=True)
        assert len(rows)>=i0
        if len(rows)>i0:
            (O/f'{branch}_uncommitted_{time.time_ns()}.jsonl').write_text(''.join(rows[i0:]))
            journal.write_text(''.join(rows[:i0]))
    if branch=='C':
        pre=rng()
        probes=[inputs(i,True) for i in range(1,5)]
        if not (O/'probe/inputs.pt').exists():
            save_pt(O/'probe/inputs.pt',[([t.cpu().clone() for t in b[1]],b[3],b[4]) for b in probes])
        else:
            for i,v in enumerate(load_pt(O/'probe/inputs.pt'),1):memory[i]=v
            probes=[inputs(i) for i in range(1,5)]
        ev.probe(O,ctx,ctx.model(),'baseline',probes)
        restore(pre)
    milestones=[1500,3000]
    epochs=[22787,45573,68359]
    milestones+=sorted(set(range(6000,68360,3000))|set(epochs))
    history=[]
    best=source
    reason='三遍上限'
    for end in milestones:
        active=[a for a in arms if a.name==branch or end<=3000]
        if end>i0:
            update(phase='train_'+branch,branch=branch,target=end,step=i0)
            with journal.open('a',buffering=1) as stream:
                for i in range(i0+1,end+1):
                    if time.time()-config['start']>85500 or S['updates']+len(active)>80000 or (i%250==1 and shutil.disk_usage(O).free<420_000_000):
                        if i>1 and (i-1)%250 and (i-1) not in milestones:save(active,branch,i-1,offset,False)
                        raise Budget('达到总预算或剩余磁盘不足')
                    data=inputs(offset+i,branch=='C' and i<=3000)
                    obs,h,ys,pre,proof=data
                    if branch=='C' and i<=3000:
                        orig=old[i-1]['inputs']
                        if 'Bnew' not in names:assert proof==orig
                        assert proof['ids']==orig['ids']
                    torch.use_deterministic_algorithms(True)
                    if branch=='C' and i==1:
                        initial_check(arms[0] if len(arms)==2 else arm('Bnew'),arms[-1],data)
                    results={}
                    for a in active:
                        results[a.name]=(ranked if a.name=='R' else pt.train_step)(a,*data)
                        S['updates']+=1
                        S['arms'][a.name]=i
                    torch.use_deterministic_algorithms(False)
                    assert len({v['end_rng'] for v in results.values()})==1
                    if branch=='C' and 'Bnew' not in names and i<=3000:assert results['C']['end_rng']==old[i-1]['B']['end_rng']
                    if branch=='R' and names==['R'] and i<=3000:
                        row=proofs[i-1]
                        assert proof==row['inputs'] and results['R']['end_rng']==row['C']['end_rng']
                    assert proof['features']==tensors_hash(*h)
                    assert proof['coordinates']==tensors_hash(*(t for o in obs for t in (o.core_pos,o.tips,o.pocket_pos)))
                    print(json.dumps(dict(step=i,sampler=offset+i,updates=S['updates'],inputs=proof,**results),allow_nan=False),file=stream)
                    if i==1:
                        checks=read(O/'FREEZE_AND_GRADIENT_CHECK.json')
                        checks[branch+'_step1']={a.name:health(a,offset+1) for a in active}
                        if branch=='C' and len(active)==2:assert results['C']['loss']==results['Bnew']['loss']
                        write(O/'FREEZE_AND_GRADIENT_CHECK.json',checks)
                    if i<=3 or i%25==0 or i==end:
                        update(step=i,sampler_step=offset+i)
                        print(stamp(),branch,i,S['updates'],[(k,round(v['edge'],6),v.get('rank')) for k,v in results.items()])
                    if i%250==0 or i==end:
                        stream.flush()
                        os.fsync(stream.fileno())
                        save(active,branch,i,offset,i==end)
            i0=end
        restore_before=rng()
        for a in active:evaluate(a,end,offset)
        restore(restore_before)
        tag=f'{branch}_{end:06d}'
        g=gate(tag,source)
        if end==3000 and branch=='R':
            control='C_003000' if len(names)==1 else 'control_003000'
            g.update(control=control,delta_control=total(tag)-total(control))
        g['new_best']=total(tag)>max([total(source)]+[sum(v['exact']) for v in history])
        g['coverage']=coverage(offset,end)
        history.append(g)
        write(O/(branch+'_gates.json'),history)
        print(stamp(),g)
        if end==1500:continue
        if end==3000 and (not g['pass_G'] or g.get('delta_control',4)<4):
            reason='3k 未通过续训条件'
            break
        eligible=[v['model'] for v in history if v['pass_G']]
        best=max(eligible,key=lambda t:(total(t),sum(stats(t)[1])))
        if end<epochs[0] and all(v['delta_R_pp']<=-3 for v in history[-2:]):
            reason='连续两次下降至少 3 个百分点'
            break
        if end>=epochs[0] and (not any(v['new_best'] for v in history[-3:]) or (end in epochs and not all(v['pass_G'] for v in history[-2:]))):
            reason='平台或轮末未持续过门槛'
            break
    write(O/(branch+'_result.json'),dict(source=source,names=names,step=end,best=best,reason=reason))
    return best,reason
def main():
    global proofs
    preflight()
    names=pairing()
    ref,reason=segment('C','baseline',names,0)
    decision=dict(reference=ref,C_stop=reason,choice='none',C_arms=names)
    best=ref
    if reason!='三遍上限':
        update(phase='attribution')
        d=ev.annotate(O,ctx,ref,reports[ref],True)
        reuse=ref=='baseline' and all(i in memory for i in range(1,3001))
        decision.update(**d,configuration=rules.get(d['choice']),criterion=rules['attribution'],reuse_C=reuse)
        if get('DECISION.json'):
            prior=get('DECISION.json')
            assert prior['choice']==d['choice'] and prior['reference']==ref
            if get('R_latest.json'):reuse=prior['reuse_C']
            decision.update(reuse_C=reuse)
        write(O/'DECISION.json',decision)
        update(choice=d['choice'],phase='decision',counts=d)
        if d['choice']=='R':
            proofs=[json.loads(line) for line in (O/'C_training.jsonl').open()][:3000]
            if reuse and len(memory)<3000:
                # Restore exact pairing only if the full original inputs reproduce.
                for i in range(get('R_latest.json')['step']+1,3001):
                    assert inputs(i,True)[4]==proofs[i-1]['inputs']
            best,reason=segment('R',ref,['R'] if reuse else ['control','R'],0 if ref=='baseline' else int(ref.split('_')[1]))
        elif d['choice']=='Dplus':
            reports['Dplus']=ev.plus(O,ctx,ref) if not get('Dplus/eval.json') else get('Dplus/eval.json')
            g=gate('Dplus',ref)
            write(O/'Dplus_gates.json',[g])
            model=ctx.model()
            if ref!='baseline':model.load_state_dict(load_pt(O/ref/'checkpoint.pt')['decoder'])
            ev.probe(O,ctx,model,'Dplus',probes,True)
            best='Dplus' if g['pass_G'] else ref
            reason='D+ 通过' if g['pass_G'] else 'D+ 未通过'
        else:reason='无足够证据'
    else:write(O/'DECISION.json',decision)
    checkpoint=ref if best=='Dplus' else best
    path=ctx.SRC/'step_000000/checkpoint.pt' if checkpoint=='baseline' else O/checkpoint/'checkpoint.pt'
    lock('FINAL.json',dict(selected=best,checkpoint=str(path),sha256=sha(path),weights=reports[best]['weights'],
         decoder='D+' if best=='Dplus' else 'D',sealed=reports[best]['sealed'],reason=reason))
    update(phase='report',selected=best,stop=reason)
    for name,val in reports.items():ev.annotate(O,ctx,name,val)
    import deliver
    deliver.publish(O,reports,S,decision)
    update(status='COMPLETED',phase='done')
if __name__=='__main__':
    try:main()
    except BaseException as exc:
        traceback.print_exc()
        update(status='BUDGET' if isinstance(exc,Budget) else 'FAILED',stop=repr(exc))
        if not (O/'REPORT_ZH.md').exists():(O/'REPORT_ZH.md').write_text('# 尚未完成\n\n'+repr(exc)+'\n\n详见 STATUS.json、各阶段日志及检查点。未完成的对照不下结论。\n')
        raise
