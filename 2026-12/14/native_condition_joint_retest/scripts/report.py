"""Reconstruct the complete denominator, paired uncertainty, trajectories and timing."""
from postprocess import *
from datetime import datetime,timezone,timedelta
from pathlib import Path
import statistics
A,F,D=cfg['arms']
def db(path):
    with open(path,newline='') as f:return list(csv.DictReader(f))
def num(a,k):return sum((r.get(k) or 0) for r in a)
def div(a,b):return a/b if b else None
def resample(g,vals):
    q=defaultdict(list)
    for r,v in zip(g,vals):q[r['parent']].append(v)
    a=[q[k] for k in sorted(q)];n=len(a)
    if n<2:return None,None
    idx=np.random.default_rng(81271).integers(n,size=(10000,n))
    arr=np.array([sum(z) for z in a])[idx].sum(1)/np.array(list(map(len,a)))[idx].sum(1)
    return list(map(float,np.percentile(arr,[2.5,97.5])))
def pctl(g,k,p):
    a=[r[k] for r in g if r.get(k) is not None]
    return float(np.percentile(a,p)) if a else None
def common(g,axis,label):
    return dict(split=g[0]['split'],stratum=axis,value=label,n=len(g),ids=len({r['id'] for r in g}),parents=len({r['parent'] for r in g}))
def summarize(g,axis,label):
    arm=g[0]['arm'];n=len(g)
    ok=[r for r in g if r['status']=='ok']
    v=common(g,axis,label)
    v.update(arm=arm,readout=g[0]['readout'],completed=len(ok),errors=n-len(ok),successes=num(g,'success'),rate=num(g,'success')/n)
    v['lo95'],v['hi95']=resample(g,[r['success'] for r in g])
    for k in ['valid','connected','all_atoms','geometry','rigid','collision_ok','region_ok','last_success','last_valid','last_connected',
              'last_geometry','last_collision_ok','last_region_ok','graph_changed','assignment_changed','first_connected']:
        v[k]=num(ok,k)
    for k in ['nonbond_clashes','pocket_clashes','short','long','bad_length','bad_direction','empty_steps','partial_steps',
              'incompatible_steps','budget_steps','weak_steps','masked_steps']:
        v['any_'+k]=sum(r[k]>0 for r in ok)
    v['no_output_edges']=sum(r['output_n']==0 for r in ok)
    v['connected_geometry']=sum(r['connected'] and r['geometry'] for r in ok)
    v['connected_geometry_no_clash']=sum(r['connected'] and r['geometry'] and r['collision_ok'] for r in ok)
    v['disconnected_support']=sum(r['support_components']>1 for r in ok)
    v['no_start']=sum(r['first_n']==0 for r in ok)
    v['no_last']=sum(r['last_n']==0 for r in ok)
    v['all_empty']=sum(r['empty_steps']==17 for r in ok)
    v['empty_after_start']=sum(r['first_n']>0 and not r['last_n'] for r in ok)
    v['one_or_more_changes']=sum(bool(r.get('added') or r.get('removed') or r.get('swaps')) for r in ok)
    v['condition_connected_steps']=num(ok,'connected_steps')
    v['condition_empty_steps']=num(ok,'empty_steps')
    v['condition_partial_steps']=num(ok,'partial_steps')
    v['docking_NFE']=num(g,'NFE');v['connector_calls']=num(g,'head_calls')
    v['total_NFE']=v['docking_NFE']+num(g,'connector_backbone')
    for key in ['chem_template_support','full_joint_reference','truth_n','supported']:
        v['planned_'+key]=num(g,key)
    for phase in ['initial','motion_last','output']:
        denom=num(ok,phase+'_template_evaluable')
        hits=num(ok,phase+'_template_hits')
        v[phase+'_template_evaluable']=denom
        v[phase+'_template_hits']=hits
        v[phase+'_template_accuracy']=div(hits,denom)
    for k in ['condition_error','inference_error','geometry_error','decode_error','unfinished']:
        v[k]=sum(r['status']==k for r in g)
    for k in ['first_n','last_n','output_n','mean_dummy','mean_dummy_active','mean_virtual','mean_anchor',*['mean_'+s for s in names],
        'mean_translation_A','mean_rotation_rad','same_bond_mae_A_change','same_dummy_mae_A_change','same_tri_mae_A_change',
        'start_dummy_A','first_after2_dummy_A','first_at_end_dummy_A','first_at_end_bond_A','start_bond_A','start_tri_A','first_at_end_tri_A',
        'last_pred_MAE','pred_MAE','region_max_A','final_radius_A','sampling_s','total_s','decode_s','stability']:
        v[k+'_avg']=avg(ok,k)
    for k in ['decode_s','total_s']:
        for p in [50,95]:v[k+'_p'+str(p)]=pctl(ok,k,p)
    if arm==A:
        v['oracle_complete']=num(ok,'oracle_complete')
        v['oracle_endpoint_deficit']=num(ok,'unrepresented')
    else:
        for k in ['truth','supported','pred','tp','fp','fn','correct_type','exact_index','exact_sym','novel_valid_connected',
                'novel_success','reference_success','last_pred','last_tp','last_fp','last_fn','last_exact_sym',
                'added','removed','replaced','swaps','added_true','lost_true','added_wrong','removed_wrong','wrong_survived',
                'first_tp','last_condition_tp','first_n','last_n','second_tp','second_n','readout_added','readout_removed','readout_swaps']:
            v[k]=num(ok,k)
        for k in ['first_truth_prob','second_truth_prob','last_condition_truth_prob','terminal_truth_prob','first_template_logit',
                  'last_template_logit','terminal_template_logit']:
            v[k+'_avg']=avg(ok,k)
        v.update(precision=div(v['tp'],v['pred']),recall=div(v['tp'],v['truth']),F1=div(2*v['tp'],v['pred']+v['truth']),
            type_acc=div(v['correct_type'],v['tp']),last_F1=div(2*v['last_tp'],v['last_pred']+v['truth']),
            first_F1=div(2*v['first_tp'],v['first_n']+v['truth']),candidate_recall=div(v['supported'],v['truth']))
        if arm==D:v['second_F1']=div(2*v['second_tp'],v['second_n']+v['truth'])
        v['planned_truth']=num(g,'truth_n')
        v['planned_supported']=num(g,'supported')
        v['planned_fn']=v['planned_truth']-v['tp']
        v['recall_including_failures']=div(v['tp'],v['planned_truth'])
        v['F1_including_failures']=div(2*v['tp'],v['planned_truth']+v['pred'])
    return v
def paired(a,b,x,y):
    key=lambda r:(r['id'],r['seed'])
    a=sorted(a,key=key);b=sorted(b,key=key)
    assert list(map(key,a))==list(map(key,b))
    v=common(a,x,y);n=len(a)
    delta=[100*(l['success']-r['success']) for l,r in zip(a,b)]
    v.update(arm='DYNAMIC-FIXED',dynamic_n=num(a,'success'),fixed_n=num(b,'success'),win=delta.count(100),loss=delta.count(-100),tie=delta.count(0),delta_pp=float(np.mean(delta)))
    v['lo95_pp'],v['hi95_pp']=resample(a,delta)
    for k in ['connected','geometry','collision_ok','region_ok','last_success','exact_sym','novel_success']:
        v['delta_'+k+'_pp']=100*(num(a,k)-num(b,k))/n
    v['same_terminal']=sum(l.get('terminal_sha')==r.get('terminal_sha') for l,r in zip(a,b) if l['status']==r['status']=='ok')
    v['both_ok']=sum(l['status']==r['status']=='ok' for l,r in zip(a,b))
    v['both_pass']=sum(l['success'] and r['success'] for l,r in zip(a,b))
    v['both_fail']=v['tie']-v['both_pass']
    return v
def aggregate(allr):
    for split in ('DEV','MAIN'):
        g=[r for r in allr if r['split']==split]
        groups=defaultdict(list)
        for v in g:
            groups['all','all'].append(v)
            if v['N']==1:
                groups['single','N=1'].append(v);continue
            groups['multi','N>=2'].append(v)
            for k in ('Nbin','seed','seen','low_rank','mono','N'):
                groups[k,str(v[k])].append(v)
        for (x,y),u in sorted(groups.items()):
            by={arm:[v for v in u if v['arm']==arm] for arm in cfg['arms']}
            for arm in cfg['arms']:yield summarize(by[arm],x,y)
            yield paired(by[D],by[F],x,y)
        for flag in (0,1):
            g0=[r for r in g if r['arm']==A and r['N']>1 and r.get('oracle_complete')==flag]
            if g0:yield summarize(g0,'oracle_complete',str(flag))
def enrich(s,r,raw,events):
    # Evaluate the ORIGINAL endpoint and dummy IDs throughout, even if D later removed them.
    first=raw['frames'][0];t0=raw['trace'][0]['selected']
    assert first['graph']==t0
    end=raw['frames'][-1]
    assert end['graph']==raw['last']
    assert len(raw['trace'])==17 and len(events)==18
    assert all(a['position_reset_A']==0. for a in events[:-1])
    h=build(s,t0)
    def measure(frame):
        return snapshot(h,torch.tensor(frame['T_A'])/SCALE,torch.tensor(frame['R']))
    for label,frame in [('start',first),('first_after2',raw['frames'][1]),('first_at_end',end)]:
        for kind,val in measure(frame).items():r[label+'_'+kind.replace('_mae','')]=val
    r['final_radius_A']=float(norm(raw['T']*SCALE-s.center).mean())
    r['region_max_A']=r['max_radius_A']
    if r['arm']==D:
        r['second_tp']=events[2]['tp'];r['second_n']=events[2]['condition_count'];r['second_truth_prob']=events[2]['truth_prob']
    if r['arm']!=A:
        assert r['head_calls']==((2 if r['arm']==F else 10) if len(s.atoms) else 0)
    if r['arm']!=D:assert len({a['condition_hash'] for a in events[:-1]})==1
    assert all(q['dummy']==2*len(q['selected']) for q in events[:-1])
    assert r['success']==int(all(r[k] for k in ['valid','connected','geometry','collision_ok','region_ok','all_atoms']))
def interrupted(s,item,rec):
    # Restore only observations that really ran. Do not impute a k=17 output.
    truth=assess.reference(s.i)[1]
    pos={j for j,a in enumerate(s.atoms.tolist()) if tuple(a) in truth}
    item.update(truth_n=len(truth),supported=len(pos),candidate_pairs=len(s.atoms),
                support_components=components(s,range(len(s.atoms))),failure_step=item.get('NFE'),
                error_type=item['error'].strip().splitlines()[-1] if item.get('error') else item['status'])
    key={k:item[k] for k in ['id','split','seed','arm']}
    events=[]
    for v in rec.get('trace',[]):
        a=v.copy()
        b=a.pop('condition').copy()
        b['condition_count']=b.pop('selected')
        logits=b.pop('pair_logit',None);tops=b.pop('template_top',None)
        a.update(b,**key)
        if item['arm']!=A:
            sel=a['selected']
            a.update(tp=len(pos&sel.keys()),fp=len(sel.keys()-pos),missing=len(truth)-len(pos&sel.keys()))
            if logits is not None:
                a.update(truth_prob=float(logits[sorted(pos)].sigmoid().mean()) if pos else None,
                         true_score=float(logits[sorted(pos)].mean()) if pos else None,
                         highest_template_on_true=float(tops[sorted(pos)].mean()) if pos else None,
                         truth_max_template_logits={e:float(tops[e]) for e in pos},
                         selected_pair_logits={e:float(logits[e]) for e in sel})
        events.append(clean(a))
    events.append(dict(**key,k=item.get('NFE'),status=item['status'],error=item['error_type'],aborted=True))
    return events
def collect(preview=False):
    g=[];traces=[];checks=0
    for i,meta in rows.items():
        s=sample(i)
        # Offline chemical domains only. No test conformer or template labels enter the sampler.
        z=load(assess.audit/'layouts'/f'{i}.pt')
        assert z['keys']==list(s.keys) and torch.equal(z['pairs'],s.l.pairs)
        assert len(z['options'])==len(s.l.options) and all(torch.equal(x,y) for x,y in zip(z['options'],s.l.options))
        domains={int(e):set(opts) for e,opts in z['domains'].items()}
        full=int(z['witness'] is not None and len(z['links'])==len(domains))
        for seed in cfg['seeds']:
            fp,jp=paths_for(out/'shards',(i,seed))
            if not jp.exists():
                g.extend([header(i,seed,arm) for arm in cfg['arms']]);continue
            obj=read(jp);data=obj['results']
            assert len(data)==3 and [q['arm'] for q in data]==cfg['arms']
            raw=load(fp) if fp.exists() else [{},{},{}]
            for item,rec in zip(data,raw):
                if item['status']!='ok':
                    obj['trace'].extend(interrupted(s,item,rec))
                    continue
                evt=[v for v in obj['trace'] if v['arm']==item['arm']]
                enrich(s,item,rec,evt)
            for item in data:
                item.update(chem_template_support=len(domains),full_joint_reference=full)
                evt=[v for v in obj['trace'] if v['arm']==item['arm'] and not v.get('aborted')]
                for event in evt:
                    selected=assess.signature(event['selected'])
                    event['template_evaluable']=len(selected.keys()&domains.keys())
                    event['template_hits']=sum(j in domains[e] for e,j in selected.items() if e in domains)
                if item['status']=='ok':
                    for phase,j in [('initial',0),('motion_last',16),('output',17)]:
                        for field in ['template_evaluable','template_hits']:
                            item[phase+'_'+field]=evt[j][field]
            if all(rec for rec in raw):
                assert len({r['initial_sha'] for r in data})==1
                assert data[1]['first_sha']==data[2]['first_sha']
                for rec in raw:
                    assert rec['noise']==[rng(i,seed,k,'reverse') for k in range(rec['nfe'])]
                if min(len(r['trace']) for r in raw[1:])>2:
                    assert raw[1]['trace'][2]['state']==raw[2]['trace'][2]['state']
            if all(r['status']=='ok' for r in data):
                for k in ('initial_sha','noise_sha'):
                    assert len({v[k] for v in data})==1
                assert data[1]['first_sha']==data[2]['first_sha']
                assert raw[1]['trace'][2]['state']==raw[2]['trace'][2]['state']
                checks+=1
            g.extend(data);traces.extend(obj['trace'])
    assert len(g)==666
    expected={(r['split'],int(r['id']),int(r['seed']),r['arm']) for r in db(out/'TASKS.csv')}
    assert {(r['split'],r['id'],r['seed'],r['arm']) for r in g}==expected
    results=list(aggregate(g))
    target=out/'tmp' if preview else out
    csvout(target/'PER_TRAJECTORY_RESULTS.csv',g)
    csvout(target/'SUMMARY.csv',results)
    with open(target/'CONDITION_TRACE.jsonl','w') as f:
        for v in traces:f.write(json.dumps(v,allow_nan=False,separators=(',',':'))+'\n')
    print('pair checks',checks,'events',len(traces),Counter(v['status'] for v in g))
    return g,results

def examples(g):
    cases=defaultdict(dict)
    for v in g:
        if v['split']=='MAIN' and v['N']>1:cases[v['id'],v['seed']][v['arm']]=v
    index={}
    for pair,label in [((1,0),'dynamic_win'),((0,1),'dynamic_loss'),((0,0),'both_failed'),((1,1),'both_succeeded')]:
        job=next((j for j,v in sorted(cases.items()) if all(x['status']=='ok' for x in v.values()) and (v[D]['success'],v[F]['success'])==pair),None)
        if not job:index[label]=None;continue
        name=label+'_'+key(job);index[label]=name
        dest=out/'examples'/name;dest.mkdir(exist_ok=True)
        s=sample(job[0]);raw=load(paths_for(out/'shards',job)[0])
        atoms=[a.GetSymbol() for a in s.mol.GetAtoms()]
        bonds=[(b.GetBeginAtomIdx(),b.GetEndAtomIdx()) for b in s.mol.GetBonds()]
        data=dict(id=job[0],seed=job[1],atoms=atoms,frag=s.f.tolist(),inside=bonds,pocket_A=s.p.tolist(),arms={})
        with Chem.SDWriter(str(dest/'terminal.sdf')) as writer:
            writer.SetKekulize(False)
            for v in raw:
                namearm=v['arm'];result=cases[job][namearm]
                sel=assess.signature(json.loads(result['output']))
                x=pose(s,v['T'],v['R'],17).core_pos
                frms=v['frames']
                for a in frms:a['title']='k='+str(a['k']) if a['k']<17 else '终态 · 最后条件'
                hh=build(s,sel)
                frms.append(dict(k=17,title='终态 · '+('条件复核' if namearm==A else '共同读出'),graph=sel,**snapshot(hh,v['T'],v['R'],True)))
                data['arms'][namearm]=dict(frames=frms,success=result['success'],reason=result['final_bad'])
                for tag,graph in [('last',v['last']),('output',sel)]:
                    if namearm==A and tag=='output':continue
                    mol=assess.compose(s,graph,x)
                    mol.SetProp('_Name',f'{job[0]}_{job[1]}_{namearm}_{tag}')
                    mol.SetProp('arm',namearm);mol.SetProp('graph',tag)
                    mol.SetProp('fragments',json.dumps(s.f.tolist()))
                    mol.SetProp('joint_pass',str(result['last_success' if tag=='last' else 'success']))
                    writer.write(mol)
        store_json(dest/'trajectory.json',data)
        html=(out/'scripts'/'viewer.html').read_text().replace('/*DATA*/',json.dumps(clean(data),ensure_ascii=False,allow_nan=False))
        (dest/'view.html').write_text(html)
    save(out/'examples'/'index.json',index)
    return index

def performance():
    b=read(out/'BENCHMARK.json');win=b['selected'];base=b['trials'][0]
    stages=[read(p) for p in sorted((out/'logs').glob('*.json')) if p.name.startswith(('MAIN_','DEV_'))]
    rows1=[]
    for job in b['trials']+stages:
        rows1.append(f"| {job['tag']} | {job['workers']} | {job['batch']} | {job['group']} | {job['count']} | {job['seconds']:.2f} | {job['per_minute']:.2f} | {job['peak_device_MiB']} | {job['errors']} / {job['oom']} |")
    total=sum(r['seconds'] for r in stages)
    totalcount=sum(r['count'] for r in stages)
    details=read(out/'ENVIRONMENT.json')
    msg=f"""# GPU 运行与并行基准

本轮新入口通过独立执行审批。物理 7，UUID 为 `{details['allocation']['uuid']}`，进程逻辑设备 cuda:0。NVIDIA A100-SXM4-80GB，81920 MiB，MIG 关闭。单独探针中记录的 492 MiB 为探针进程。另见 checks/gpu_during_main.csv 中正式运行时的 4 个计算进程与父进程。INTERFACE_CHECK.json 确认两个网络、条件输入和刚体积分在 cuda:0 上的前向与刷新闭环。CPU 亲和集合含 {len(details['allocation']['affinity'])} 个逻辑核，不保证独占。

| 阶段 | GPU 进程 | 图批上限 | 每项配对包 | 轨迹 | 秒 | 轨迹/分钟 | 设备峰值 MiB | 错误 / OOM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows1)}

最快观测配置为 {win['workers']} 个常驻 GPU 进程，图批上限 {win['batch']}。相同 12 条完整轨迹比单进程单图节省 {base['seconds']-win['seconds']:.2f} 秒，降幅 {100*(1-win['seconds']/base['seconds']):.1f}%，吞吐为 {base['seconds']/win['seconds']:.2f} 倍。四进程和双进程相差很小，单次短测不足以证明在所有负载上稳定领先。正式采样与评价 {totalcount} 条，阶段用时合计 {total/60:.2f} 分钟，折合 {60*totalcount/total:.2f} 条/分钟。正式阶段实际位姿骨干前向图数 {sum(r['physical_docking'] for r in stages)}，连接视图骨干前向图数 {sum(r['physical_connector'] for r in stages)}。同状态复用按每图计，和逻辑 NFE 分开。未另跑完整单进程基线，不外推整轮节时。

每个基准配置先预热，统一用开发 ID 43、2、1、81，种子 14317，三组均执行 17 步和完整评价。基准 48 条只计时，不混入开发和主分析。表内时间从任务入队到评价落盘，包括构图、CPU/GPU 传输、推断、终态解码、化学检查及结果分片，不含模型冷启动、接口验收及离线汇总。显存取 torch.cuda.mem_get_info 定期采样的全卡占用峰值，短暂峰值可能漏记。每进程另按卡内存余量限制缓存分配，监测 15% 底线，OOM 时先缩批重试。

进程使用 spawn，模型常驻，GPU 计算进程在 CPU 上完成本批 RDKit 条件构造、模板选择、惯性计算和动态图组批，原生 GNN、力矩投影、得分换算与 reverse 在 GPU 上执行。共享 4 个单线程 CPU 后处理进程承担末态解码、RDKit、指标和 JSON 分片。任务队列先按预计节点、边、候选数排序，位姿前向按实际展开图节点和边再次分桶，上限 3600 节点和 30000 静态边。位姿步骤严格串行。每条轨迹记录逻辑骨干 NFE、头调用和分摊同批前向用时。sampling_s 不计排队、模型加载、初始化和逐步日志整理，total_s 加入 CPU 解码及评价，共用前向在各参与轨迹中记账。因此不可将单轨迹秒数相加当作墙钟。FP32、确定性算法、无 TF32 或 BF16，无 torch.compile。
"""
    cmp=read(out/'checks/benchmark_differences_vs_1x1.json')[win['tag']]
    msg+=f"""
## 数值一致性与运行分母

短测中的 12 条轨迹以 1×1 作对照，所选配置的初态、随机流、首次条件哈希分别有 {cmp['initial_sha']}、{cmp['noise_sha']}、{cmp['first_sha']} 条不同。终态位姿的逐字节哈希有 {cmp['terminal_sha']} 条不同，最后条件分配、读出分配及联合成败分别有 {cmp['last']}、{cmp['output']}、{cmp['success']} 条不同。确定性设置不保证不同批量下浮点归约的逐位一致。正式运行在统一配置下完成，不能把很小的组间差距当成稳健收益。详细差异见 checks/benchmark_differences_vs_1x1.json。

正式阶段表内的轨迹表示提交的计划条数，含中途构图失败。到达完整终态的数量按结果表 status=ok 统计。errors 与 GPU OOM 单列，构图失败也占用墙钟。四进程短测一次只排入 4 个配对包，每个队列项一个包。正式阶段每项两个包。短测与正式吞吐不可直接换算。
"""
    (out/'PERFORMANCE.md').write_text(msg)
def verify():
    assert read(out/'INTERFACE_CHECK.json')['passed']
    for f,h in read(out/'RUNTIME_LOCK.json').items():assert sha(out/('scripts/'+f if f!='run.sh' else f))==h
    for p,v in read(out/'ASSETS.json')['assets'].items():assert sha(p)==v
    for i,r in rows.items():
        assert sha(archive/'inputs'/f'{i}.pt')==r['input_sha'] and sha(assess.audit/'layouts'/f'{i}.pt')==r['eval_sha']
    g=db(out/'PER_TRAJECTORY_RESULTS.csv')
    expected=db(out/'TASKS.csv')
    def ident(r):return (r['id'],r['arm'],r['seed'],r['split'])
    assert Counter(map(ident,g))==Counter(map(ident,expected)) and len(g)==666
    trace=Counter()
    for line in open(out/'CONDITION_TRACE.jsonl'):
        ev=json.loads(line);trace[ev['id'],ev['seed'],ev['arm']]+=1
    for v in g:
        count=trace[int(v['id']),int(v['seed']),v['arm']]
        if v['status']=='ok':assert count==18
        if v['status']=='condition_error':assert count==int(v['NFE'])+1
    for item in db(out/'SUMMARY.csv'):
        if item['arm']=='DYNAMIC-FIXED' or item['stratum']!='multi':continue
        sub=[v for v in g if v['arm']==item['arm'] and v['split']==item['split'] and int(v['N'])>1]
        assert len(sub)==int(item['n'])
        for k in ['success','valid','connected','collision_ok','geometry','region_ok','last_success']:
            assert sum(int(v[k] or 0) for v in sub)==int(item['successes' if k=='success' else k])
    for p in (out/'examples').glob('*/trajectory.json'):
        a=read(p);mols=list(Chem.SDMolSupplier(str(p.with_name('terminal.sdf')),sanitize=False,removeHs=False))
        assert len(mols)==5
        for m in mols:
            arm=m.GetProp('arm');assert m.GetNumAtoms()==len(a['atoms'])
            f=a['arms'][arm]['frames']
            assert f[-1]['real_A']==f[-2]['real_A']
            assert np.abs(m.GetConformer().GetPositions()-f[-1]['real_A']).max()<.0001
    from verify import checks
    checks(out)
    print('PASS',len(g),len(trace),sum(trace.values()),len(list((out/'examples').glob('*/view.html'))))
if __name__=='__main__':
    setup(net=False)
    if sys.argv[1]=='verify':verify()
    elif sys.argv[1]=='preview':collect(True)
    else:
        data,summary=collect()
        if not any(r['status']=='unfinished' for r in data):
            examples(data);verify();performance()
