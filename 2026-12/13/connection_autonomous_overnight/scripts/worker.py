from control import *
os.environ["SIGMADOCK_CHECKPOINT"]="${ARCHIVE_ROOT}/dock_artifacts_20261022/checkpoints/sigmadock_1/checkpoint/sample_checkpoint_0.ckpt"
os.environ["SIGMADOCK_CACHE"]=str(O/"igso_cache")
from training import *
from decision import selectB
def freeze():
    best=get('BEST_CONFIRMED.json',{'winner':BASE})
    w,d=best['winner'].rsplit('_',1)
    prov=get('SOURCE_CHECKPOINTS.json')
    path=checkpoint(w)
    lock('FINAL_SELECTION.json',dict(winner=best['winner'],weight=w,decoder=d,checkpoint=str(path),sha256=sha(path),
        baseline=prov['base'],source=best,protocol=sha(O/'PROTOCOL.json'),seeds=FINAL))
def runphase(ctx,phase):
    if phase=='prepare':return 'A'
    if phase=='A':
        for name in ['base','C']:evaluate(ctx,name,net(ctx,name),0,True,True)
        counterfactual(ctx)
        note('5','完成固定 2×2 及 C3k 案例，继续新噪声复验')
        return 'B'
    if phase=='B':
        for b in B:
            for name in ['base','C']:evaluate(ctx,name,net(ctx,name),b,True)
        return selectB()['follow']
    if phase=='short':return short(ctx)['follow']
    if phase=='long':
        long(ctx)
        return 'final'
    if phase=='final':
        freeze()
        sel=get('FINAL_SELECTION.json')
        assert sha(checkpoint(sel['weight']))==sel['sha256']
        models={w:net(ctx,w) for w in dict.fromkeys(['base',sel['weight']])}
        completed=[]
        for b in FINAL:
            if left()<330:break
            evaluate(ctx,'base',models['base'],b,both=True,plus=sel['winner']=='base_plus')
            if sel['weight']!='base':evaluate(ctx,sel['weight'],models[sel['weight']],b,both=True,decoder=sel['decoder'])
            completed.append(b)
            state(final_seeds=completed)
        note('10','最终预留种子配对测试，无后续调参',winner=sel['winner'],completed=completed)
        return 'report'
    raise ValueError(phase)
def main():
    s=get('RUN_STATE.json')
    phase='prepare' if s['phase']=='preflight' else s['phase']
    ctx=prepare()
    while phase!='report':
        s=get('RUN_STATE.json')
        required={'prepare':60,'A':1200,'B':4500,'short':5000,'long':1900,'final':0}[phase]
        if phase!='final' and (left()<=5400+required or (phase=='short' and s['remaining_updates']<3000)):
            note('3','预留时间不足，跳过新增开发分支',stage=phase,seconds=left(),estimate=required)
            state(phase='final',next='report',budget_stop=True)
            phase='final'
            continue
        progress('phase',phase,os.getpid(),phase=phase,worker_pid=os.getpid(),
            next=dict(prepare='A',A='B',B='short/final',short='long/final',long='final',final='report')[phase])
        t=time.monotonic()
        note('3','阶段预算检查',stage=phase,estimate=required,remaining=left(),updates=s['updates'])
        try:nxt=runphase(ctx,phase)
        except Reserve as e:
            note('3',str(e),stage=phase)
            state(budget_stop=True)
            nxt='final'
        s=get('RUN_STATE.json')
        state(phase=nxt,next=nxt,done=s['done']+[phase])
        print(now(),'stage finished',phase,round(time.monotonic()-t,1),flush=True)
        phase=nxt
if __name__=='__main__':main()
