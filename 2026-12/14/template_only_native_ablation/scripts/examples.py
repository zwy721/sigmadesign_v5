"""Paired raw structures at prespecified main-panel outcomes. CPU, no model calls."""
from process_ablation import (setup,sample,load,pose,build,snapshot,assess,store_json,clean,
                              paths_for,key,out,cfg,FIX,TPL,DYN,Chem)
import json
from collections import defaultdict

def examples(g):
    setup(net=False)
    cases=defaultdict(dict)
    for row in g:
        if row['split']=='MAIN' and row['N']>1:
            cases[row['id'],row['seed']][row['arm']]=row
    index={}
    viewer=(out.parent/'native_condition_joint_retest'/'scripts'/'viewer.html').read_text()
    viewer=viewer.replace("Oracle 始终展示条件图。","三组末帧均为共同自由终读。")
    viewer=viewer.replace("五项联合检查","联合检查").replace("(i===0&&+step.value===5?'终态 · 条件复核':f.title)","f.title")
    viewer=viewer.replace(" 个有效 dummy';"," 个有效 dummy  ·  边→选项 '+Object.entries(f.graph).map(([e,o])=>e+'→'+o).join('，');")
    viewer=viewer.replace('原生条件 · 三组配对检查点','固定端点模板消融 · 三组配对检查点')
    for outcome,label in [((1,0),'template_win'),((0,1),'template_loss'),((0,0),'both_failed')]:
        job=next((j for j,v in sorted(cases.items()) if all(r['status']=='ok' for r in v.values()) and
                  (v[TPL]['success'],v[FIX]['success'])==outcome),None)
        if not job:
            index[label]=None
            continue
        name=label+'_'+key(job)
        index[label]=name
        dest=out/'examples'/name
        dest.mkdir(exist_ok=True)
        s=sample(job[0])
        raw=load(paths_for(out/'shards',job)[0])
        data=dict(id=job[0],seed=job[1],atoms=[a.GetSymbol() for a in s.mol.GetAtoms()],frag=s.f.tolist(),
                  inside=[(b.GetBeginAtomIdx(),b.GetEndAtomIdx()) for b in s.mol.GetBonds()],
                  pocket_A=s.p.tolist(),E0=raw[0]['e0'],K0=raw[0]['k0'],arms={})
        with Chem.SDWriter(str(dest/'terminal.sdf')) as writer:
            writer.SetKekulize(False)
            for v in raw:
                arm=v['arm']
                result=cases[job][arm]
                sel=assess.signature(json.loads(result['output']))
                x=pose(s,v['T'],v['R'],17).core_pos
                frames=v['frames']
                for f in frames:f['title']='k='+str(f['k']) if f['k']<17 else '终态 · 最后运动条件'
                def final_frame(graph,title):
                    frame=dict(k=17,title=title,graph=graph,**snapshot(build(s,graph),v['T'],v['R'],True))
                    assert frame['real_A']==x.tolist()
                    return frame
                frames.append(final_frame(sel,'终态 · 共同自由终读'))
                obs=dict(frames=frames,success=result['success'],reason=result['reasons'],last_success=result['last_success'])
                data['arms'][arm]=obs
                graphs=[('last',v['last']),('free',sel)]
                if arm!=DYN:
                    restricted=assess.signature(json.loads(result['restricted_assignment']))
                    obs.update(restricted=final_frame(restricted,'终态 · 共同受限终读'),restricted_success=result['restricted_success'])
                    graphs.append(('restricted',restricted))
                for tag,graph in graphs:
                    mol=assess.compose(s,graph,x)
                    mol.SetProp('_Name',f'{job[0]}_{job[1]}_{arm}_{tag}')
                    mol.SetProp('arm',arm)
                    mol.SetProp('graph',tag)
                    mol.SetProp('fragments',json.dumps(s.f.tolist()))
                    mol.SetProp('edge_option_ids',json.dumps(graph,sort_keys=True))
                    mol.SetProp('joint_pass',str(result['success' if tag=='free' else tag+'_success']))
                    writer.write(mol)
        store_json(dest/'trajectory.json',data)
        html=viewer.replace('/*DATA*/',json.dumps(clean(data),ensure_ascii=False,allow_nan=False))
        (dest/'view.html').write_text(html)
        assert all(m is not None and m.GetNumAtoms()==len(s.f) for m in Chem.SDMolSupplier(str(dest/'terminal.sdf'),sanitize=False,removeHs=False))
    store_json(out/'examples'/'index.json',index)
    return index
