"""One native state shared until k=2. Only the middle arm rematches E0."""
from trajectory import PathState, joint_chunks, paths_for, key, record
from move import *
from rematch import physical_edges, endpoint_hash, rematch_fixed_edges, score_at
from time import perf_counter as clock
import traceback

FIX,TPL,DYN=cfg['arms']
BASE=Path(os.environ['BASE'])

def qmeasure(s,h,T,R):
    ans=snapshot(h,T,R)
    x=rigid(s.l.q,s.f,T,R)
    tips=rigid(s.l.tips,s.tipf,T,R)
    if h.sel:
        e=list(h.sel)
        idx=torch.tensor([int(s.off[j])+h.sel[j] for j in e])
        d,tar,ca,cb=params(s,idx,x,tips)
        a,b=s.atoms[e].T
        bad=((ca<.35)&(s.rank[s.f[a]]>=2))|((cb<.35)&(s.rank[s.f[b]]>=2))
        ans.update(direction_fail=int(bad.sum()),short=int((d<1.10).sum()),long=int((d>2.).sum()))
    else:
        ans.update(direction_fail=0,short=0,long=0)
    return ans

def effective_hash(h,T,R):
    # Masked-out dummies are not counted as actual geometric intervention.
    x=rigid(h.q,h.f,T,R)/SCALE
    valid=h.g.mask[h.offset:h.offset+len(x)]
    cur=norm(x[h.ends[:,0]]-x[h.ends[:,1]])
    return hash_t(x[valid],h.ends,h.types,h.target,(cur-h.target).abs(),h.delta)

def initialize(job):
    i,seed=job
    T,R=start(i,seed)
    t=PathState(i,seed,FIX,T,R,hash_t(T,R))
    t.k0={};t.e0=None;t.failure={};t.search_s=0.;t.build_s=0.;t.predict_s=0.;t.pose_s=0.
    return t

def prepare(t,values,k):
    s=sample(t.i);score,z=values
    previous=t.h
    begin=clock()
    rematch=k>0 and t.arm==TPL
    if rematch:
        sel,detail=rematch_fixed_edges(s,t.e0,z,previous.sel)
        cc=components(s,sel)
        info=dict(status='single' if s.n==1 else 'no_condition' if not sel else 'partial' if cc>1 else 'connected',
                  components=cc,rematch=detail,joint_patterns=detail['joint_patterns'],
                  search_nodes=detail['nodes'],rejections={},weak_edges=sum(int(score[e]<0) for e in sel))
    else:
        assert k==0 or t.arm==DYN
        sel,info=select(s,values)
    search_time=clock()-begin;t.search_s+=search_time
    t.clock+=search_time
    edges=physical_edges(s,sel)
    if k==0:
        t.k0=sel.copy();t.e0=edges;t.first=graph_id(t.k0)
    if t.arm!=DYN:assert edges==t.e0
    info.update(k=k,selected=sel,condition_hash=graph_id(sel),endpoint_hash=endpoint_hash(edges),
                edge_atoms=edges,search_s=search_time,score_new=score_at(z,sel),
                score_old=score_at(z,previous.sel) if previous is not None else None,
                pair_logits={e:float(score[e]) for e in sel},
                option_logits={e:float(z[e][v]) for e,v in sel.items()})
    if previous is not None:
        info.update(old=previous.sel,old_hash=graph_id(previous.sel),old_condition_input=effective_hash(previous,t.T,t.R),
                    Q_old=qmeasure(s,previous,t.T,t.R))
    before=pose(s,t.T,t.R,k).core_pos
    tic=clock()
    try:
        h=build(s,sel)
    except Exception:
        t.fail('condition_error')
        t.failure=info
        return
    finally:
        info['build_s']=clock()-tic;t.build_s+=info['build_s'];t.clock+=info['build_s']
    after=rigid(h.q,h.f,t.T,t.R)[:len(before)]
    info.update(reset_A=float(norm(after-before).max()),new_condition_input=effective_hash(h,t.T,t.R))
    assert torch.equal(before,after) and torch.equal(s.l.q,h.q[:len(before)])
    if previous is not None:
        info.update(input_changed=info['old_condition_input']!=info['new_condition_input'])
        if previous.sel==sel:assert not info['input_changed']
    t.h=h;t.info=info

def connector(paths,k,batch):
    distinct=defaultdict(list)
    for t in paths:
        if t.error:continue
        distinct[t.key(),hash_t(t.T,t.R)].append(t)
    # Physical evaluation shared only for identical connector inputs.
    work=[g for g in distinct.values() if len(sample(g[0].i).atoms)]
    def deliver(group,v,per):
        for t in group:
            if len(v[0]):
                t.heads+=1;t.connector_nfe+=1;t.clock+=per;t.predict_s+=per
            if k==17:
                t.logits=dict(diff=torch.tensor(v[0]),z=torch.tensor(np.concatenate(v[1])) if v[1] else torch.empty(0))
            else:prepare(t,v,k)
    for group in distinct.values():
        if not len(sample(group[0].i).atoms):deliver(group,(np.empty(0,np.float32),[]),0.)
    for j in range(0,len(work),batch):
        chunk=work[j:j+batch];tic=clock()
        values=predict([g[0] for g in chunk],k)
        sec=(clock()-tic)/len(chunk)
        for group,v in zip(chunk,values):deliver(group,v,sec)
    return len(work)

def step_record(t,k):
    h=t.h;s=sample(t.i)
    if t.arm in (FIX,TPL):assert physical_edges(s,h.sel)==t.e0
    if t.arm==FIX:assert h.sel==t.k0
    fresh=t.info['k']==k
    assert fresh==(k==0 or (t.arm!=FIX and k in cfg['refresh_steps']))
    row=dict(k=k,refreshed=fresh,selected=h.sel,endpoint_hash=endpoint_hash(physical_edges(s,h.sel)),
        state=hash_t(t.T,t.R),status=t.info['status'],components=t.info['components'],
        Q_new=qmeasure(s,h,t.T,t.R),**h.stats)
    if fresh:row.update(t.info)
    t.trace.append(row)
    if k in (0,2,8,16):record(t,k)

def integrate(paths,k,batch):
    groups=defaultdict(list)
    for t in paths:
        if t.error:continue
        step_record(t,k)
        groups[t.key(),t.h.stats['condition_hash'],t.trace[-1]['state']].append(t)
    count=0
    for pack in joint_chunks(list(groups.values()),batch):
        tic=clock()
        changes,_=advance([g[0] for g in pack],k)
        sec=(clock()-tic)/len(pack);count+=len(pack)
        for group,(T,R) in zip(pack,changes):
            for t in group:
                t.nfe+=1;t.clock+=sec;t.pose_s+=sec;t.noise.append(rng(t.i,t.seed,k,'reverse'))
                t.trace[-1].update(motion(t.T,T,t.R,R),Q_after=qmeasure(sample(t.i),t.h,T,R),next_state=hash_t(T,R))
                t.T,t.R=T.clone(),R.clone()
                if k==16:record(t,17)
    return count

@torch.no_grad()
def simulate(jobs,batch):
    tic=clock()
    starts=[initialize(j) for j in jobs]
    actual_conn=connector(starts,0,batch)
    actual_dock=sum(integrate(starts,k,batch) for k in range(2))
    packs={}
    for origin in starts:
        paths=[origin,copy.deepcopy(origin),copy.deepcopy(origin)]
        for arm,t in zip(cfg['arms'],paths):t.arm=arm
        assert len({t.T.data_ptr() for t in paths})==3
        assert len({id(t.k0) for t in paths})==len({id(t.trace) for t in paths})==3
        if not origin.error:
            assert len({id(t.h.sel) for t in paths})==3 and len({t.h.q.data_ptr() for t in paths})==3
        packs[origin.key()]=paths
    flat=sum(packs.values(),[])
    for k in range(2,17):
        if k in cfg['refresh_steps']:
            actual_conn+=connector([t for t in flat if t.arm in (TPL,DYN)],k,batch)
        actual_dock+=integrate(flat,k,batch)
    actual_conn+=connector(flat,17,batch)
    for g in packs.values():
        assert len({t.first for t in g})==1
        for t in g:
            assert t.noise==[rng(t.i,t.seed,k,'reverse') for k in range(t.nfe)]
            if not t.error:assert t.nfe==17
    return {j:[r.raw() for r in g] for j,g in packs.items()},dict(seconds=clock()-tic,physical_pose=actual_dock,physical_connector=actual_conn)
