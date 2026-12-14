from control import *
from decision import calc
from collections import Counter,defaultdict
def pct(x):return f'{x:.2%}'
def triple(l):return ' / '.join(map(str,l))
def key(r):return r['seed'],r['split'],r['noise'],r['id']
def aggregate():
    metrics=[];cases=[];errors=[]
    for p in sorted((O/'eval').glob('*/*/*.json')):
        if p.name not in ('D.json','plus.json'):continue
        obj=get(p)
        assert obj['seal']['predictions']==sha(p.parent/'predictions.json')
        metrics.extend(obj['metrics'])
        cases.extend(obj['cases'])
        errors.extend(obj['errors'])
    lookup={(r['model'],*key(r)):r for r in cases}
    changes=[]
    for r in cases:
        ref=lookup.get((BASE,*key(r)))
        if not ref:continue
        r['delta']=r['exact']-ref['exact']
        for control in dict.fromkeys([BASE,r['model'].rsplit('_',1)[0]+'_D']):
            x=lookup.get((control,*key(r)))
            if x is None:continue
            changes.append(dict(control=control,**{k:r[k] for k in ('model','seed','split','noise','id','parent','singles')},
                old=x['exact'],new=r['exact'],delta=r['exact']-x['exact'],tp_delta=r['tp']-x['tp'],fp_delta=r['fp']-x['fp']))
    by=defaultdict(list)
    for r in cases:
        for f,g in [('edges','0' if not r['singles'] else '1' if r['singles']==1 else '2-3' if r['singles']<4 else '4+'),('history',r['history'])]:
            by[r['model'],r['seed'],r['split'],r['noise'],f,g].append(r)
    strata=[dict(model=m,seed=b,split=k,noise=z,kind=f,group=g,n=len(v),exact=sum(x['exact'] for x in v),nonempty=sum(bool(x['singles']) for x in v),
                 supported=sum(x['supported'] for x in v),tp=sum(x['tp'] for x in v),fp=sum(x['fp'] for x in v),fn=sum(x['fn'] for x in v)) for (m,b,k,z,f,g),v in by.items()]
    search=[{k:r[k] for k in ('model','seed','split','noise','id','D_score','score','D_ms','plus_ms','decode_ms','D_nodes','D_limit','plus_nodes','plus_limit','outer','visits','pruned','checks','scored','fallback')} for r in cases]
    for t in metrics:
        sub=[r for r in cases if all(r[k]==t[k] for k in ['model','seed','split','noise'])]
        t.update(gained=sum(r.get('delta')==1 for r in sub),lost=sum(r.get('delta')==-1 for r in sub))
        assert sum(r['exact'] for r in sub)==t['exact'] and all(r['score']+1e-10>=r['D_score'] for r in sub)
    for n,v in [('METRICS',metrics),('PER_COMPLEX',cases),('ERROR_ATTRIBUTION',errors),('PAIRED_CHANGES',changes),('SEARCH',search),('STRATA',strata)]:
        table(n+'.csv',v)
    for arm in ['H','Hslow']:
        path=O/(arm+'_training.jsonl')
        if path.exists():
            rows=[]
            for x in map(json.loads,path.open()):
                t=x.pop('inputs')
                rows.append(dict(**x,ids=t['ids'],features=t['features'],coordinates=t['coordinates']))
            table(arm+'_steps.csv',rows)
    return metrics,cases,strata
def render(metrics,cases,strata):
    s=get('RUN_STATE.json')
    b=get('B_SELECTION.json',{})
    short=get('SHORT_SELECTION.json',{})
    f=get('FINAL_SELECTION.json',{})
    winner=f.get('winner','无')
    completed=s.get('final_seeds',[])
    cap=get('PORT_CAPACITY.json',{})
    lines=['# SigmaDesign v5 过夜实验','',f"最终选择 **{winner}**。预留长测完成 {len(completed)}/5 组，新增优化器更新 {s['updates']} 次。状态为 {s.get('outcome','运行中')}。",'']
    if b:
        lines+=[f"固定输入和三组复验比较起点、C1.5k 分别搭配 D、D+。开发胜者为 {b['winner']}，执行分支 {b['branch']}。C 组合通过两轮 G 为 {b['G']['passed']}，同解码训练证据为 {b['C_training_evidence']}。",
        f"固定与新噪声复验中，C 组合比起点 D 分别净增 {b['G']['fixed']['delta_cases']} 和 {b['G']['dev']['delta_cases']} 张图。"]
        for w in ['base','C']:
            v=b['GD'][w]
            lines.append(f"- {w} 的 D+ 对 D 净增 {v['fixed']['delta_cases']} /384、{v['dev']['delta_cases']} /1152，采用条件通过为 {v['passed']}。")
        for d,v in b['same_decoder'].items():
            lines.append(f"- 同用 {d}，C 权重相对起点在固定与新噪声上分别改变 {v['fixed']['delta_cases']}、{v['dev']['delta_cases']} 个组合。")
    lines+=['',f"训练臂实际新增步数为 {s['steps']}。短训入选臂为 {short.get('winner') or '无'}。长训{'已启动' if 'long' in s['done'] else '未启动'}。路线覆盖（计入 C1.5k，配对另一臂不重复累加）为 {s.get('coverage','未增加训练覆盖')}。"]
    if short:
        for name,v in short['arms'].items():
            lines.append(f"- {name} 固定 +1000、固定终点、三种子终点相对基线分别变化 {v['at1000']['delta_cases']}、{v['endpoint']['fixed']['delta_cases']}、{v['endpoint']['dev']['delta_cases']}。相对 C 保留通过 {v['retention']['passed']}，总体合格 {v['qualified']}。")
    if f:
        lines+=['',f"建议保留 {f['decoder']}，检查点为 {f['checkpoint']}，SHA256 为 {f['sha256']}。"]
    if completed:
        q=calc(winner,completed)
        base=calc(BASE,completed)
        lines+=[f"预留长测 Q 为 {pct(q['q'])}，起点 {pct(base['q'])}，差值 {(q['q']-base['q'])*100:+.3f} 个百分点。"+('未选出更优候选，基线只运行一次。' if winner==BASE else '长测结果不回调选择。')]
    lines+=['',f"故障记录为 {s.get('error') or '无未恢复故障'}，重试 {s['retries']}，预算停止 {s.get('budget_stop',False)}。缺失步骤不能解释为模型负结果。",
        '','## 分档结果','',
        '固定开发 0，开发复验 910001–910003，最终长测 920001–920005。Q 为每档 128 例等权，诊断各列为非空 /94、可表示 /56、全体 /100。每档 95 条缺候选真边继续计入诊断漏连和 AP。','',
        '|种子|模型|集合|完整图低中高|非空低中高|可表示低中高|平均 AP|平均 P/R/F1|救回/丢失|触限输入|目标和|解码秒|',
        '|---|---|---|---|---|---|---:|---|---|---:|---:|---:|']
    grouped=defaultdict(list)
    for m in metrics:grouped[m['seed'],m['model'],m['split']].append(m)
    for (seed,name,sp),rows in sorted(grouped.items()):
        def seq(k):return triple(v[k] for v in rows)
        def avg(k):return mean(v[k] for v in rows)
        def total(k):return sum(v[k] for v in rows)
        lines.append(f"|{seed}|{name}|{'开发' if sp==DEV else '诊断'}|{seq('exact')}|{seq('nonempty')}|{seq('supported')}|{avg('ap'):.5f}|{triple(pct(avg(k)) for k in ['precision','recall','f1'])}|{total('gained')}/{total('lost')}|{total('limited')}|{total('score'):.2f}|{total('decode_ms')/1000:.2f}|")
    if completed:
        lines+=['','## 五组预留噪声的稳定性与分层','']
        for name in dict.fromkeys([BASE,winner]):
            for split in (DEV,DIAG):
                sub=[r for r in metrics if r['seed'] in completed and r['split']==split and r['model']==name]
                vals=[mean(x['Q'] for x in sub if x['seed']==i) for i in completed]
                lines.append(f"- {name} {split} 全体恢复率均值 {pct(mean(vals))}，种子间总体标准差 {pct(pstdev(vals))}。按档均值与标准差 "+'、'.join(f"{z} {pct(mean(x['Q'] for x in sub if x['noise']==z))} ± {pct(pstdev(x['Q'] for x in sub if x['noise']==z))}" for z in LEVELS)+'。')
                sub=[v for v in strata if v['seed'] in completed and v['split']==split and v['model']==name]
                for typ in ['edges','history']:
                    lines.append('  - '+typ+' '+'，'.join(str(g)+' '+str(sum(r['exact'] for r in sub if r['group']==g))+'/'+str(sum(r['n'] for r in sub if r['group']==g)) for g in sorted({r['group'] for r in sub if r['kind']==typ})))
    lines+=['','## 核查与解释','',f"实际加载 {cap.get('records')} 条记录，{cap.get('physical_ports')} 个物理端口，多接受条件数 {cap.get('multi_accepts')}。同原子不同槽保留。详见 PORT_CAPACITY.json。",
       'D+ 以合法 D 为回退，同分保留 D，另外计费 beam 32，每次联合重分配 4096、合计 32768 节点。解码耗时包含 D。搜索上限与 D 节点含义不同，数值目标提高不能保证正确率更高。固定边集合反事实只讨论旧表示，不能推断所有等价解。',
       '索引 AP、P/R/F1 依赖固定候选映射。完整图允许全图一致的化学同构。未用独立边映射替换指标。错误原因可重叠，门槛、索引阻塞和同构错误须区分。seen 代表上游连接训练命中，library_only 仅建库记录命中，unmatched 为已核来源未命中。未证明冻结编码器来源完整，未完成严格独立泛化验证。新噪声稳定性不能代表真实生成能力。',
       '','下一步建议在四个仍过门槛的丢图案例上逐一比较正确边集和错误边集的固定分差与模板代价，先判断限制来自模型打分还是有界搜索。9 个旧表示掉出门槛的案例单独检查，不推断全部正确方案不可达。']
    (O/'REPORT_ZH.md').write_text('\n\n'.join(lines[:3])+'\n'+'\n'.join(lines[3:])+'\n')
    (O/'README.md').write_text('\n'.join(lines[:12])+'\n\n[完整报告](REPORT_ZH.md) · [指标](METRICS.csv) · [逐例](PER_COMPLEX.csv) · [分层](STRATA.csv) · [决策](DECISIONS.jsonl)\n')
def main():
    render(*aggregate())
    paths=[str(p.relative_to(O)) for p in O.rglob('*') if p.is_file() and 'review' not in p.parts and 'inputs' not in p.parts]
    save('ARTIFACTS.json',dict(files=sorted(paths),inputs='inputs/{seed}/index.json',upstream=str(OLD),scripts=str(SCRIPTS)))
    review=O/'review'
    review.mkdir(exist_ok=True)
    import gzip
    for p in O.iterdir():
        if p.is_file() and p.suffix in ['.md','.json','.csv','.jsonl','.txt'] and p.name not in ['manifest.json','evaluation_inputs.json','encoder_index.json','SOURCE.json','H_training.jsonl','Hslow_training.jsonl']:
            if p.stat().st_size>1000000:
                with gzip.open(review/(p.name+'.gz'),'wb') as f:f.write(p.read_bytes())
            else:shutil.copyfile(p,review/p.name)
    print(now(),'review complete',flush=True)
if __name__=='__main__':main()
