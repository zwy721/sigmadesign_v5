"""Small ablation-specific test only. No test-set labels, tuning or Oracle."""
from rollout import *
from device import verify_gpu
from itertools import product
import io

@torch.no_grad()
def check(gpu):
    if gpu: verify_gpu()
    setup('cuda:0' if gpu else 'cpu')
    proof=dict(passed=False,device=str(c.dev),head=str(next(c.dec.parameters()).device),
        encoder=str(next(c.enc.parameters()).device),config=sha(out/'FROZEN.json'),
        sources={f:sha(out/'scripts'/f) for f in ('rematch.py','rollout.py','check_ablation.py')})
    original=initialize((13,14317))
    connector([original],0,4)
    assert not original.error
    integrate([original],0,4);integrate([original],1,4)
    t=copy.deepcopy(original);t.arm=TPL;s=sample(t.i)
    x=pose(s,t.T,t.R,2).core_pos.clone()
    vals=predict([t],2)[0];z=vals[1]
    baseline=t.k0.copy()
    limited,le=rematch_fixed_edges(s,t.e0,z,baseline,dict(per_conflict_nodes=0,per_input_nodes=0))
    tied,te=rematch_fixed_edges(s,t.e0,[np.zeros_like(v) for v in z],baseline)
    assert limited==tied==baseline and le['reason']=='budget_keep' and te['reason']=='no_improvement'
    assert rematch_fixed_edges(s,(),z,{})[0]=={}
    assert t.e0 and len(t.e0)>=2
    prepare(t,vals,2)
    assert not t.error and baseline==original.h.sel
    natural=copy.deepcopy(t.info['rematch'])
    print('native rematch',baseline,t.h.sel,natural)
    if t.h.sel==baseline:
        # A lawful no-change step is not a failed interface. Isolate a legal
        # change with controlled scores for this response test only.
        for j in sorted(baseline):
            altered=[np.zeros_like(v) for v in z]
            altered[j][:]=1
            altered[j][baseline[j]]=0
            t=copy.deepcopy(original);t.arm=TPL
            prepare(t,(vals[0],altered),2)
            if t.h.sel!=baseline:break
    assert t.h.sel!=baseline and baseline==original.h.sel
    assert not t.info['rematch']['limited'] and t.info['rematch']['gain']>0
    assert physical_edges(s,t.h.sel)==t.e0
    assert torch.equal(x,rigid(t.h.q,t.h.f,t.T,t.R)[:len(x)])
    options(s,t.h.sel)
    old,oldlog=advance([original],2,capture=True)
    new,newlog=advance([t],2,capture=True)
    assert oldlog['inputs']!=newlog['inputs'] and t.info['input_changed']
    dt=float((old[0][0]-new[0][0]).abs().max())*SCALE
    dr=float((old[0][1]-new[0][1]).abs().max())
    assert max(dt,dr)>1e-6
    # A second check constructs an intentionally incompatible pair of option maxima.
    # No use of reference edges. Use only a small native predicted pair.
    conflict=None
    for j in sorted(baseline):
        for opt in range(s.count[j]):
            test=baseline|{j:opt}
            try: options(s,test)
            except (AssertionError,StopIteration,RuntimeError):
                conflict=(j,opt);break
        if conflict:break
    assert conflict
    synthetic=[np.zeros_like(v) for v in z]
    for e in baseline:synthetic[e][baseline[e]]=1.
    synthetic[conflict[0]][conflict[1]]=4.
    repaired,info=rematch_fixed_edges(s,t.e0,synthetic,baseline)
    assert repaired!=(baseline|{conflict[0]:conflict[1]})
    options(s,repaired)
    torch.load(_buffer(t.raw()),map_location='cpu',weights_only=True)
    proof.update(case=13,seed=14317,natural=natural,controlled_logits_for_swap=natural['changes']==0,first=baseline,updated=t.h.sel,physical=t.e0,
        reset_A=t.info['reset_A'],budget=le,tie=te,search=t.info['rematch'],
        independent_max_conflict=conflict,joint_legal=repaired,conflict_result=info,
        input_hashes=[oldlog['inputs'],newlog['inputs']],
        changed_embedding=not torch.equal(oldlog['embedding'],newlog['embedding']),
        changed_force=not torch.equal(oldlog['force'],newlog['force']),
        max_delta_T_A=dt,max_delta_R=dr,empty_preserved=True,passed=True)
    assert proof['changed_embedding'] and proof['changed_force']
    return proof

def _buffer(r):
    f=io.BytesIO();torch.save(r,f);f.seek(0);return f

if __name__=='__main__':
    gpu=sys.argv[1]=='check'
    proof=check(gpu)
    save(out/('INTERFACE_CHECK.json' if gpu else 'checks/cpu.json'),proof)
    print('PASS',proof['device'],proof['first'],proof['updated'],proof['max_delta_T_A'])
