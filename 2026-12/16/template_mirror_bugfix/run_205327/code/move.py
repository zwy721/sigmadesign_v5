"""SigmaDock backbone, power Euler and native rigid mechanics. Optional real-atom pair forces, no changes to the native model."""
from native import *
from contextlib import ExitStack
from unittest.mock import patch

def rng(i,seed,k,stream):return sid(i,cfg['init_mode'],seed,k,stream)
@torch.no_grad()
def start(i,seed):
    torch.manual_seed(rng(i,seed,0,'prior'))
    T,R=c.d.diffuser.sample_ref(sample(i).n,c.dev)
    return T.float().cpu(),R.float().cpu()

@torch.no_grad()
def predict(tasks,k):
    obs=[pose(sample(t.i),t.T,t.R,k) for t in tasks]
    feat=connector_features(obs,[rng(t.i,t.seed,k,'connection_frame') for t in tasks],k)
    return [heads(sample(t.i),o,h) for t,o,(_,h) in zip(tasks,obs,feat)]

def make_batch(states,k,direct=None):
    graphs=[t.h.g for t in states] if direct is None else [direct]
    b=Batch.from_data_list(graphs)
    arrays=[]
    for t in states:
        s=sample(t.i)
        x=rigid(t.h.q,t.h.f,t.T,t.R)
        assert torch.allclose(x[:len(s.f)],pose(s,t.T,t.R,k).core_pos,atol=1e-6,rtol=1e-6)
        arrays.extend([s.pk.xyz,x])
    b=c.d._update_batch(b,b.ref_pos/SCALE,torch.cat(arrays)/SCALE)
    a,j=b.edge_index
    assert torch.equal(b.batch[a],b.batch[j])
    keep=b.mask[a]&b.mask[j]
    chosen=keep&torch.isin(b.edge_entity,boundary)
    expected=torch.cat([t.h.ends+t.h.offset+int(b.ptr[i]) for i,t in enumerate(states)])
    assert torch.equal(b.edge_index[:,chosen].T,expected)
    assert torch.equal(b.edge_entity[chosen],torch.cat([t.h.types for t in states]))
    groups=b.batch[a[keep]]
    splits=[torch.where(groups==i)[0].to(c.dev) for i in range(len(states))]
    target=torch.cat([t.h.target for t in states])
    if direct is not None:
        target=norm(b.pos_0[a[chosen]]-b.pos_0[j[chosen]])
    diff=(norm(b.pos_t[a[chosen]]-b.pos_t[j[chosen]])-target).abs()
    by_type={key:diff[b.edge_entity[chosen]==EID(key)].to(c.dev) for key in names}
    return b,splits,by_type,target

@torch.no_grad()
def advance(states,k,*,direct=None,capture=False):
    d,dev=c.d,c.dev
    b,splits,delta,target=make_batch(states,k,direct)
    mass,I=d.get_fragment_mass_inertia(b.pos_t,b)
    assert torch.equal(mass.long(),torch.cat([t.h.mass for t in states]))
    flat=d.get_flat_fragment_index(b).to(dev)
    shifts=torch.cat([t.h.delta for t in states]).to(dev)
    T=torch.cat([t.T for t in states]).to(dev)
    R=torch.cat([t.R for t in states]).to(dev)
    Tnative=T+(R@shifts[:,:,None]).squeeze(-1)
    part=[len(t.T) for t in states]
    # Retain native mass and inertia. Resolve only unobservable rotation directions.
    w,U=torch.linalg.eigh(I)
    null=w<=(1e-6*w[:,-1:]).clamp_min(1e-10)
    P=(U*null[:,None,:].float())@U.mT
    base=equiv.init_edge_rot_mat
    def frame(v):
        r=v.new_empty(len(v),3,3)
        for t,ix in zip(states,splits):
            torch.manual_seed(rng(t.i,t.seed,k,'native_frame'))
            r[ix]=base(v[ix])
        return r
    received={};debug={}
    def replace(name):
        def call(module,args):
            assert delta[name].shape==args[0].shape
            received[name]=len(args[0])
            return (delta[name],)
        return call
    b=b.to(dev)
    with ExitStack() as context:
        context.enter_context(patch.object(equiv,'init_edge_rot_mat',frame))
        if direct is None:
            for name in names:
                h=d.model.distance_encoders[name].register_forward_pre_hook(replace(name))
                context.callback(h.remove)
        if capture:
            base_emb=d.model.compute_edge_embedding
            def check(*args,**kwargs):
                z=base_emb(*args,**kwargs);debug['embedding']=z.detach().cpu();return z
            context.enter_context(patch.object(d.model,'compute_edge_embedding',check))
        force,idx=d._compute_forces(b,ts[k].expand(len(states)).to(dev))
    if direct is None:assert all(received.get(key,0)==len(x) for key,x in delta.items())
    assert len(force)==int(mass.sum())
    if direct is not None:
        dyn=d._compute_fragment_dynamics(b,R,R,Tnative,force,idx)
    else:
        ff,tor=d.linear_mechanics(b.pos_t[idx],force,flat[idx],Tnative)
        if null.any():
            tor=tor-(P.to(dev)@tor[:,:,None]).squeeze(-1)
            I=I+P
        dyn=(ff,tor,mass.to(dev),I.to(dev))
    update=d._predict_fragment_updates(*dyn)
    t=ts[k].to(dev);dt=(ts[k]-ts[k+1]).to(dev)
    sc=d._compute_scores(dict(T_t=Tnative,R_t=R),update,t.expand(len(T)))
    from dual import combine
    sc=combine(states,k,b,idx,flat,force,Tnative,R,shifts,P.to(dev),mass.to(dev),I.to(dev),t,dt,sc,d)
    pos=[];rot=[]
    for task,tx,rx,st,sr in zip(states,Tnative.split(part),R.split(part),sc['pred_T_score'].split(part),sc['pred_R_score'].split(part)):
        torch.manual_seed(rng(task.i,task.seed,k,'reverse'))
        tt,rr=d.diffuser.reverse(tx,rx,st,sr,t,dt,noise_scale=ns[k].to(dev))
        pos.append(tt);rot.append(rr)
    R2=torch.cat(rot);T2=torch.cat(pos)-(R2@shifts[:,:,None]).squeeze(-1)
    if capture:
        debug.update(target=target,delta=torch.cat(list(delta.values())).cpu(),force=force.cpu(),
          inputs=hash_t(b.x,b.edge_index,b.edge_attr,b.edge_entity,b.node_entity,b.frag_idx_map,b.mask,b.pos_t,b.pos_0,target),
          boundaries=b.edge_index[:,torch.isin(b.edge_entity,boundary.to(dev))].cpu(),
          device=str(b.x.device),motion_device=str(T2.device),mass=mass.tolist(),null_axes=int(null.sum()))
    T2,R2=T2.cpu(),R2.cpu()
    if not torch.isfinite(T2).all() or not torch.isfinite(R2).all():raise ValueError('nonfinite_rigid_update')
    return list(zip(T2.split(part),R2.split(part))),debug

def state(i,seed,sel,T=None,R=None):
    if T is None:T,R=start(i,seed)
    return SimpleNamespace(i=i,seed=seed,T=T,R=R,h=build(sample(i),sel))

def motion(a,b,r,q):
    angle=((r.mT@q).diagonal(dim1=-2,dim2=-1).sum(-1)-1)*.5
    return dict(translation_A=float(norm(a-b).mean()*SCALE),rotation_rad=float(torch.acos(angle.clamp(-1,1)).mean()))
