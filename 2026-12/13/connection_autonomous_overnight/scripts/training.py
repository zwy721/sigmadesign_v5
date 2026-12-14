from assess import *
from decision import gate,pair,calc,confirm,order,selectShort
import random
class Reserve(Exception):pass
def loadarm(ctx,name,path,lr):
    a=pt.arm(ctx,name)
    ck=load_pt(path)
    a.model.load_state_dict(ck['decoder'])
    a.opt.load_state_dict(ck['optimizer'])
    assert ck['sampler']>=1500 and a.opt.state and a.opt.param_groups[0]['lr']==0
    assert a.opt.param_groups[1]['lr']==(1.e-4 if ck['sampler']==1500 else lr)
    a.opt.param_groups[1]['lr']=lr
    a.lr=lr
    restore(ck['rng'])
    health(ctx,a,ck['sampler'])
    return a
def health(ctx,a,i):
    assert frozen(ctx.enc,a.model)==ctx.cfg['frozen']
    assert [g['lr'] for g in a.opt.param_groups]==[0,a.lr] and all(g['weight_decay']==1.e-4 for g in a.opt.param_groups)
    hashes=head_state(a.named)
    assert all(ctx.info['initial_state'][k]==hashes[k] for k in a.parts['shared'])
    assert all(int(a.opt.state[a.named[k]]['step'])==i for k in a.parts['shared']+a.parts['edge'])
    return content_hash(hashes)
def replay(ctx,i):
    ids=ctx.plan[i*4-4:i*4]
    seed=2026+1000003*i
    if i>3000:return pt.inputs(ctx,ids,seed)
    key=f'paired_h/{i:04}.pt'
    f=OLD/key
    hs,pre,proof=load_pt(ab.checked(f,ctx.tags['runs/'+key]))
    class Reuse:
        native=ctx.enc.native
        def __call__(self,obs):
            assert pt.random_digest(rng())==proof['encoder_input_rng']
            assert tensors_hash(*(t for o in obs for t in (o.core_pos,o.tips,o.pocket_pos)))==proof['coordinates']
            restore(pre)
            return [v.cuda() for v in hs]
    data=pt.inputs(SimpleNamespace(enc=Reuse(),graphs=ctx.graphs,train=ctx.train,layouts=ctx.layouts),ids,seed)
    assert data[4]==proof==ctx.journal[i-1]['inputs']
    return data
def coverage(ctx,i):
    seen=set(ctx.plan[:i*4])
    return dict(sampler=i,visits=i*4,unique=len(seen),parents=len({ctx.graphs[k] for k in seen}),excluded=0)
def persist(ctx,arms,i,phase,formal):
    s=get('RUN_STATE.json')
    files={}
    snap=rng()
    for a in arms:
        tag=a.name+str(i) if formal else a.name+phase+'_latest'+str(i//250%2)
        p=checkpoint(tag)
        p.parent.mkdir(exist_ok=True)
        h=health(ctx,a,i)
        save_checkpoint(p,dict(arm=a.name,step=i-1500,sampler=i,visited=sorted(set(ctx.plan[:4*i])),lr=a.lr,
           decoder=a.model.state_dict(),optimizer=a.opt.state_dict(),rng=snap,scaler=None,updates=s['updates'],
           deadline=s['deadline'],protocol=get('PROTOCOL.json'),best=get('BEST_CONFIRMED.json'),long_state=get('LONG_TRACK.json')))
        files[a.name]=dict(name=tag,path=str(p),sha256=sha(p),weights=h,lr=a.lr)
    latest=dict(i=i,coverage=coverage(ctx,i),arms=files)
    if formal:save('checkpoints/'+phase+str(i)+'.json',latest)
    save(phase+'_latest.json',latest)
    progress('checkpoint',phase,i,latest['coverage'],coverage=latest['coverage'])
def setup(ctx,names,phase):
    ctx.journal=[json.loads(x) for x in (OLD/'C_training.jsonl').open()]
    orig=ctx.manifest['ids'].copy()
    random.Random(2026).shuffle(orig)
    assert orig==ctx.plan[:91146] and len(set(ctx.plan[91146:182292]))==91146
    latest=get(phase+'_latest.json')
    i=latest['i'] if latest else (1500 if phase=='short' else 3000)
    arms=[]
    for name in names:
        if latest:
            p=latest['arms'][name]
            path=ab.checked(Path(p['path']),p['sha256'])
        elif phase=='short':path=checkpoint('C')
        else:
            p=get('checkpoints/short3000.json')['arms'][name]
            path=ab.checked(Path(p['path']),p['sha256'])
        a=loadarm(ctx,name,path,get('CONFIG.json')['lr'][name])
        arms.append(a)
    assert len({v.data_ptr() for a in arms for v in a.named.values()})==sum(len(a.named) for a in arms)
    if i==1500:assert all(weight(a.model)==ctx.prov['C']['weights'] for a in arms)
    return i,arms
def block(ctx,phase,arms,start,end):
    if start>=end:return
    progress('training',phase,start,end)
    for i in range(start+1,end+1):
        s=get('RUN_STATE.json')
        if left()<5450 or s['updates']+len(arms)>60000:
            if i>start+1:persist(ctx,arms,i-1,phase,False)
            raise Reserve('训练时间或更新预算已到预留线')
        data=replay(ctx,i)
        records={}
        torch.use_deterministic_algorithms(True)
        try:
            for a in arms:
                # Reserve before stepping, so a crash cannot create unaccounted updates.
                state(inflight=dict(arm=a.name,i=i),updates=s['updates']+1)
                v=pt.train_step(a,*data)
                s['updates']+=1
                s['steps'][a.name]=i-1500
                state(steps=s['steps'],inflight=None)
                records[a.name]=v
        finally:torch.use_deterministic_algorithms(False)
        assert len({r['end_rng'] for r in records.values()})==1
        assert data[4]['features']==tensors_hash(*data[1])
        if i<=3000:
            ref=ctx.journal[i-1]['C']
            assert records['H']['end_rng']==ref['end_rng'] and records['H']['loss']==ref['loss']
            if i==1501:assert records['H']['loss']==records['Hslow']['loss']
        for a in arms:
            with (O/(a.name+'_training.jsonl')).open('a') as f:
                print(json.dumps(dict(step=i-1500,sampler=i,global_updates=s['updates'],inputs=data[4],**records[a.name]),allow_nan=False),file=f)
        if i%50==0 or i==start+1:progress('updates',phase,i,s['updates'],[round(v['loss'],6) for v in records.values()])
        if i%250==0 or i==end:persist(ctx,arms,i,phase,i==end)
def evaluate_at(ctx,a,i,d,bases):
    saved=rng()
    try:
        info=get('checkpoints/'+('short' if i<=3000 else 'long')+str(i)+'.json')['arms'][a.name]
        tag=info['name']
        assert sha(checkpoint(tag))==info['sha256']
        if all((O/f'eval/{b}/{tag}/{d}.json').exists() for b in bases):return
        m=net(ctx,tag)
        assert weight(m)==info['weights']
        if tag=='H3000':assert weight(m)==ctx.prov['C3']['weights']
        for b in bases:
            if left()<5510:raise Reserve('未完成所有开发对照，停止训练并进入最终评价')
            evaluate(ctx,tag,m,b,decoder=d)
    finally:restore(saved)
def short(ctx):
    d=get('B_SELECTION.json')['C_decoder']
    start,arms=setup(ctx,['H','Hslow'],'short')
    for i in (2000,2500,3000):
        block(ctx,'short',arms,start,i)
        start=max(i,start)
        for a in arms:evaluate_at(ctx,a,i,d,[0])
    for b in B:
        for a in arms:evaluate_at(ctx,a,3000,d,[b])
    return selectShort()
def long(ctx):
    selected=get('SHORT_SELECTION.json')['winner']
    name,d=selected.rsplit('_',1)
    start,arms=setup(ctx,[name[:-4]],'long')
    a=arms[0]
    initial=gate(selected,BASE,[0])
    candidates=[(selected,3000,initial['model'])]
    peak=initial['model']['q']
    history=[]
    reason='完成两遍'
    for i in [*range(4500,22787,1500),22787,*range(25787,45573,3000),45573]:
        if left()<5400+850+(i-start)*.60 and i>start:
            reason='预留最佳复验与最终长测时间'
            break
        block(ctx,'long',arms,start,i)
        start=max(start,i)
        evaluate_at(ctx,a,i,d,[0])
        n=a.name+str(i)+'_'+d
        g=gate(n,BASE,[0])
        if g['qualified']:candidates.append((n,i,g['model']))
        g.update(new=g['model']['q']>peak,coverage=coverage(ctx,i))
        peak=max(peak,g['model']['q'])
        history.append(g)
        save('LONG_TRACK.json',history)
        if i in (22787,45573):assert coverage(ctx,i)['unique']==91146
        if len(history)>=2 and not any(x['qualified'] for x in history[-2:]):
            reason='连续两次未通过 G'
            break
        if i==22787 and not (all(x['qualified'] for x in history[-2:]) and any(x['new'] for x in history[-3:])):
            reason='一遍后未达下一遍条件'
            break
        if i>22787 and not any(x['new'] for x in history[-3:]):
            reason='第二遍连续三次未刷新'
            break
    n,i,_=max(candidates,key=lambda t:(t[2]['q'],t[2]['mean_f1'],-t[1]))
    if i>3000:
        evaluate_at(ctx,a,i,d,B)
        g=pair(n,BASE)
        if g['passed']:confirm(max([get('BEST_CONFIRMED.json')['winner'],n],key=order))
    else:g=pair(n,BASE)
    save('LONG_SELECTION.json',dict(reason=reason,selected=n,recheck=g,coverage=coverage(ctx,start)))
    note('9',reason,selected=n,passed=g['passed'],coverage=coverage(ctx,start))
