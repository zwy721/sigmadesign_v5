"""Paired trajectory queue. This module has no reference lookup or loss function."""
from move import *
from dataclasses import dataclass,field
import traceback
@dataclass
class PathState:
    i:int
    seed:int
    arm:str
    T:torch.Tensor
    R:torch.Tensor
    init:str
    h:object=None
    info:dict=field(default_factory=dict)
    nfe:int=0
    heads:int=0
    connector_nfe:int=0
    clock:float=0.
    trace:list=field(default_factory=list)
    frames:list=field(default_factory=list)
    error:str=''
    status:str='ok'
    logits:object=None
    first:str=''
    noise:list=field(default_factory=list)
    def key(self):return self.i,self.seed
    def fail(self,status):
        self.error=traceback.format_exc()
        self.status=status
    def raw(self):
        return {k:v for k,v in vars(self).items() if k!='h'}|dict(last=self.h.sel if self.h else {})
def key(job):return f'{job[0]:03d}_{job[1]}'
def paths_for(dest,job):return [Path(dest)/(key(job)+suffix) for suffix in ('.pt','.json')]
def joint_chunks(groups,batch):
    pack=[];nodes=edges=0
    for group in sorted(groups,key=lambda g:(len(g[0].h.g.x)//120,len(g[0].h.g.edge_entity)//600)):
        h=group[0].h
        n,e=len(h.g.x),len(h.g.edge_entity)
        if pack and (nodes+n>cfg['bench']['max_nodes'] or edges+e>cfg['bench']['max_edges'] or len(pack)>=batch):
            yield pack;pack=[];nodes=edges=0
        pack.append(group);nodes+=n;edges+=e
    if pack:yield pack
def window(t,k):
    return dict(k=k,**snapshot(t.h,t.T,t.R),**t.h.stats,
           selected=t.h.sel,condition=t.info,refreshed=(k==0 or (t.arm=='PRED_DYNAMIC' and k in cfg['refresh_steps'])),
           state=hash_t(t.T,t.R),position_reset_A=0.)
def record(t,k):
    t.frames.append(dict(k=k,graph=t.h.sel,**snapshot(t.h,t.T,t.R,full=True)))
def prepare_condition(group,values,oracle_info,k):
    t=group[0];s=sample(t.i);stamp=time.perf_counter()
    try:
        if oracle_info is not None:sel,info=oracle_info
        else:
            sel,info=select(s,values)
            score,z=values
            info['pair_logit']=torch.tensor(score)
            info['template_top']=torch.tensor(np.array([v.max() for v in z],dtype=np.float32))
        h=build(s,sel)
        for r in group:
            before=pose(s,r.T,r.R,k).core_pos
            after=rigid(h.q,h.f,r.T,r.R)[:len(before)]
            assert torch.equal(before,after)
            if r.h is not None and r.h.sel!=h.sel:assert r.h.stats['condition_hash']!=h.stats['condition_hash']
            r.h=h;r.info=info
            if not k:r.first=h.stats['condition_hash']
    except Exception:
        for r in group:r.fail('condition_error')
    for r in group:r.clock+=time.perf_counter()-stamp
def evaluate_connector(groups,k,batch):
    subset=[g for g in groups if len(sample(g[0].i).atoms)]
    for group in groups:
        if not len(sample(group[0].i).atoms):
            if k==17:
                for t in group:t.logits=dict(diff=torch.empty(0),z=torch.empty(0))
            else:prepare_condition(group,(np.empty(0,np.float32),[]),None,k)
    for j in range(0,len(subset),batch):
        part=subset[j:j+batch];tic=time.perf_counter()
        values=predict([g[0] for g in part],k)
        elapsed=(time.perf_counter()-tic)/len(part)
        for g,val in zip(part,values):
            for t in g:
                t.heads+=1;t.connector_nfe+=1;t.clock+=elapsed
            if k==17:
                for t in g:t.logits=dict(diff=torch.tensor(val[0]),z=torch.tensor(np.concatenate(val[1])))
            else:prepare_condition(g,val,None,k)
    return len(subset)
@torch.no_grad()
def simulate(jobs,batch,oracle_lookup):
    tic=time.perf_counter();packs={};actual_conn=actual_dock=0
    for job in jobs:
        i,seed=job;T,R=start(*job);initial=hash_t(T,R)
        packs[job]=[PathState(i,seed,a,T,R,initial) for a in cfg['arms']]
    # Prediction path has no oracle argument. The oracle is added only after both initial hypotheses exist.
    actual_conn+=evaluate_connector([g[1:] for g in packs.values()],0,batch)
    for job,g in packs.items():
        try:
            stamp=time.perf_counter();given=oracle_lookup(job[0])
            g[0].clock+=time.perf_counter()-stamp
            prepare_condition(g[:1],None,given,0)
        except Exception:g[0].fail('oracle_input_error')
        assert g[1].first==g[2].first
    flat=sum(packs.values(),[])
    for k in range(17):
        if k>0 and k in cfg['refresh_steps']:
            actual_conn+=evaluate_connector([[t] for t in flat if not t.error and t.arm=='PRED_DYNAMIC'],k,batch)
        groups=defaultdict(list)
        for t in flat:
            if t.error:continue
            t.trace.append(window(t,k))
            if k in (0,2,8,16):record(t,k)
            groups[t.key(),t.h.stats['condition_hash'],hash_t(t.T,t.R)].append(t)
        for pack in joint_chunks(list(groups.values()),batch):
            start_time=time.perf_counter()
            updates,_=advance([g[0] for g in pack],k)
            sec=(time.perf_counter()-start_time)/len(pack)
            actual_dock+=len(pack)
            for group,(T,R) in zip(pack,updates):
                for t in group:
                    t.clock+=sec;t.nfe+=1;t.noise.append(rng(t.i,t.seed,k,'reverse'))
                    t.trace[-1].update(motion(t.T,T,t.R,R))
                    t.trace[-1]['post_same_edges']=snapshot(t.h,T,R)
                    t.T=T;t.R=R
                    if k==16:record(t,17)
        if k<2:
            for g in packs.values():
                assert all(torch.equal(getattr(g[1],key),getattr(g[2],key)) for key in ('T','R'))
    preds=[[t] for t in flat if not t.error and t.arm!='ORACLE_NATIVE']
    actual_conn+=evaluate_connector(preds,17,batch)
    for g in packs.values():
        ok=[t for t in g if not t.error]
        assert len({tuple(t.noise) for t in ok})<=1
    return {j:[r.raw() for r in g] for j,g in packs.items()},dict(seconds=time.perf_counter()-tic,physical_pose=actual_dock,physical_connector=actual_conn)
