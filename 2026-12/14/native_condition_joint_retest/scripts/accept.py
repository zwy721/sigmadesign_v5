"""Gate for semantic equivalence, state isolation, rewiring, pairing and native feedback."""
from move import *
import assess
from device import verify_gpu
from scipy.spatial.transform import Rotation
import traceback
def diff(x,y):
    return float((x-y).abs().max()) if x.numel() else 0.
def aligned():
    import sigmadock.data as ds
    # Construct an exactly realizable two-body unit fixture from the closest matching reciprocal radii.
    s=copy.copy(sample(43));s.l=copy.copy(s.l);s.l.tips=s.l.tips.clone()
    idx=int((s.lengths[s.opt[:,0]]-s.lengths[s.opt[:,1]]).abs().argmin())
    e=int(s.col[idx]);k=idx-int(s.off[e]);u,v=s.opt[idx,:2].tolist();a,b=s.atoms[e].tolist()
    da,db=unit(s.l.tips[[u,v]]-s.l.q[[a,b]])
    mismatch=float(abs(s.lengths[u]-s.lengths[v]))
    s.l.tips[[u,v]]=s.l.q[[a,b]]+s.target[idx]*torch.stack([da,db])
    rb=torch.tensor(Rotation.align_vectors(-da.numpy(),db.numpy())[0].as_matrix(),dtype=torch.float32)
    world=s.l.q.clone()
    world[s.f==1]=(world[s.f==1]-s.l.q[b])@rb.T+s.l.tips[u]
    sel={e:k};mol=compose(s,sel,world);Chem.SanitizeMol(mol)
    cut=mol.GetBondBetweenAtoms(a,b).GetIdx()
    def cut_only(mol,**kwargs):return fr.fragment_on_bonds_with_mapping(mol,[cut],False)
    params=SimpleNamespace(fragmentation_strategy='fixed-test-cut',ignore_conjugated_torsion=False,verbose=False,triangulate_dummies=False)
    with patch.object(ds,'fragment_molecule',cut_only):
        frag,ann,extra=ds.SigmaDataset.fragment_and_annotate(params,mol,0)
    lg=get_global_ligand_graph(frag,**ann,**extra)
    original=Data(**get_global_interaction_graph(s.pk.graph,lg))
    h=build(s,sel)
    keys=['x','edge_index','edge_attr','node_entity','edge_entity','frag_idx_map','mask','frag_atom_idx','frag_counter']
    for key in keys:assert torch.equal(original[key],h.g[key]),key
    T,R=start(43,14317)
    t=SimpleNamespace(i=43,seed=14317,h=h,T=T,R=R)
    got,new=advance([t],0,capture=True)
    exp,old=advance([t],0,capture=True,direct=original)
    errs={key:diff(new[key],old[key]) for key in ['target','delta','embedding','force']}
    errs.update(T=diff(got[0][0],exp[0][0]),R=diff(got[0][1],exp[0][1]))
    print('native errors',errs,flush=True)
    assert errs['target']<2e-5 and errs['embedding']<2e-4 and max(errs.values())<.003
    assert new['delta'].max()>.01
    return dict(case=43,fields=keys,pre_fixture_radius_difference_A=mismatch,
        calibrated_fixture_only=True,original='SigmaDataset.fragment_and_annotate with fixed cut; stock compute_edge_embedding and dynamics',
        max_abs_errors=errs,max_gap_A=float(new['delta'].max()*SCALE),nodes=len(h.g.x),edges=len(h.g.edge_entity))
def swap_case():
    for i in [13,29,1,2,55,43]:
        s=sample(i)
        for a,b in combinations(range(len(s.atoms)),2):
            if graph_recovered(s.l,edges(s.l,[a]),edges(s.l,[b])):continue
            return i,{a:0},{b:0}
    raise AssertionError('no asymmetric case')
def swap():
    i,a,b=swap_case();s=sample(i)
    t=state(i,14317,a)
    T,R=t.T.clone(),t.R.clone()
    x=pose(s,T,R,0).core_pos.clone()
    first,old=advance([t],0,capture=True)
    h=t.h;t.h=build(s,b)
    after,new=advance([t],0,capture=True)
    fresh=state(i,14317,b,T,R);_,gold=advance([fresh],0,capture=True)
    assert new['inputs']==gold['inputs']!=old['inputs']
    assert torch.equal(x,rigid(t.h.q,t.h.f,t.T,t.R)[:len(x)])
    assert torch.equal(T,t.T) and torch.equal(R,t.R)
    assert h.dummy!=t.h.dummy and all(d['edge'] in b for d in t.h.dummy)
    assert not torch.equal(old['boundaries'],new['boundaries'])
    change=[diff(x,y) for x,y in zip(first[0],after[0])]
    assert max(change)>1e-5 and hash_t(old['embedding'])!=hash_t(new['embedding'])
    return dict(case=i,old=a,new=b,non_equivalent=True,core_shift_A=0.,fresh_rebuild_equal=True,
        input=[old['inputs'],new['inputs']],edge_embedding=[hash_t(z['embedding']) for z in (old,new)],
        changed_boundary=True,force_sha=[hash_t(z['force']) for z in (old,new)],motion_max_delta=change)
def cycle():
    i=13;s=sample(i);seed=14317
    continuous=[]
    def run():
        T,R=start(i,seed)
        t=SimpleNamespace(i=i,seed=seed,T=T,R=R)
        z=predict([t],0)[0]
        sel,info=select(s,z);assert sel,info
        t.h=build(s,sel)
        pre=hash_t(T,R);out0,debug=advance([t],0,capture=True)
        mark=hash_t(*out0[0])
        t.T,t.R=out0[0]
        t.T,t.R=advance([t],1)[0][0]
        before=hash_t(t.T,t.R);old=t.h
        val=predict([t],2)[0];sel2,detail=select(s,val)
        t.h=build(s,sel2);assert hash_t(t.T,t.R)==before
        out2,second=advance([t],2,capture=True)
        continuous.append(dict(T1=out0[0][0],R1=out0[0][1],T2=t.T,R2=t.R,T3=out2[0][0],R3=out2[0][1],
            bond0=torch.tensor(z[0]),template0=torch.tensor(np.concatenate(z[1])),bond2=torch.tensor(val[0]),
            template2=torch.tensor(np.concatenate(val[1])),force0=debug['force']))
        hit=assess.compare(s,sel,dict(valid=1,connected=0,success=0))['truth']
        return dict(initial=pre,first=info,first_graph=old.stats,second=detail,second_graph=t.h.stats,
                    network_input=[debug['inputs'],second['inputs']],output=[mark,hash_t(*out2[0])],
                    endpoints_motion_before=snapshot(old,T,R),endpoints_motion_after=snapshot(old,t.T,t.R),
                    device=debug['device'],rigid_device=debug['motion_device'],eval_count=hit,
                    logits=[hash_t(torch.tensor(x[0]),torch.tensor(np.concatenate(x[1]))) for x in (z,val)],
                    reverse_keys=[rng(i,seed,k,'reverse') for k in range(3)])
    a=run();unmodified=run()
    with patch.object(assess,'reference',return_value=(s.keys,{})):b=run()
    old,new=a.pop('eval_count'),b.pop('eval_count')
    print('isolation',old,new,a['first_graph'],a['second_graph'],flush=True)
    def max_change(j):return {name:diff(x,continuous[j][name]) for name,x in continuous[0].items()}
    a['repeat_fp32_max']=max_change(1);a['substitution_fp32_max']=max_change(2)
    print('no intervention vs intervention',a['repeat_fp32_max'],a['substitution_fp32_max'],flush=True)
    assert old>0 and new==0
    for other in (unmodified,b):
        assert a['initial']==other['initial'] and a['network_input'][0]==other['network_input'][0]
        assert a['first_graph']==other['first_graph'] and a['second_graph']==other['second_graph']
        assert a['reverse_keys']==other['reverse_keys']
    tol=.003 if c.dev.type=='cuda' else 0.
    assert max(max(a[x].values()) for x in ['repeat_fp32_max','substitution_fp32_max'])<=tol
    a['absolute_tolerance']=tol
    a['bitwise_identical']=a['output']==b['output'] and a['logits']==b['logits']
    return dict(**a,reference_replaced=[old,new],fixed_dynamic_initial_equal=True)
def isolation():
    pack=[state(i,14317,{}) for i in [2,43]]
    pack[1].h=build(sample(43),{0:0})
    batch,db=advance(pack,0,capture=True)
    single=[advance([t],0)[0][0] for t in pack]
    error=max(diff(a,b) for x,y in zip(single,batch) for a,b in zip(x,y))
    print('batch vs single',error,flush=True)
    assert error<.02 and 1 in db['mass'] and db['null_axes']
    return dict(cases=[2,43],ranks=[sample(t.i).rank.tolist() for t in pack],cross_edges=0,
        null_axes=db['null_axes'],mass=db['mass'],output_max_delta=error,finite=True,empty_explicit_test_only=True)
@torch.no_grad()
def main():
    cuda=sys.argv[1]=='accept'
    dest=out/('INTERFACE_CHECK.json' if cuda else 'checks/cpu.json')
    result=dict(passed=False,device='cuda:0' if cuda else 'cpu')
    try:
        if cuda:verify_gpu()
        setup(result['device'])
        result.update(backbone=str(next(c.enc.parameters()).device),head=str(next(c.dec.parameters()).device),
            relative_distance=bool(c.d.model.rel_distance),cutoffs=[c.d.cutoff_complex_interactions,c.d.cutoff_complex_virtual,c.d.cutoff_fragment_interactions])
        for fn in (aligned,swap,cycle,isolation):
            result[fn.__name__]=fn();print(fn.__name__,'PASS',flush=True)
        if cuda:torch.cuda.synchronize()
        result.update(passed=True,config=sha(out/'FROZEN.json'),sources={p.name:sha(p) for p in Path(__file__).parent.glob('*.py') if p.stem in ('core','native','move','assess','accept')})
    except Exception:
        result['error']=traceback.format_exc();raise
    finally:save(dest,result)
if __name__=='__main__':main()
