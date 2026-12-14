"""Offline checks only. Re-read predictions at the original checkpoints with no new network calls."""
import json, csv
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
def checks(out):
    def write(name,data):
        (out/'checks'/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False))
    def mean(vals):
        v=[x for x in vals if x is not None]
        return float(np.mean(v)) if v else None
    def load(x):return json.loads(x.read_text())
    def read(root):
        return {(x['id'],x['seed'],x['arm']):x for p in sorted(root.glob('*.json')) for x in load(p)['results']}
    bench=out/'benchmark'
    base=read(bench/'1x1')
    comparison={}
    for tag in ('1x1','1x4','2x4','4x4'):
        other=read(bench/tag)
        assert base.keys()==other.keys() and len(base)==12
        comparison[tag]={k:sum(base[j][k]!=other[j][k] for j in base)
                         for k in ('initial_sha','noise_sha','first_sha','last','terminal_sha','output','success')}
        assert not any(comparison[tag][k] for k in ('initial_sha','noise_sha'))
    write('benchmark_differences_vs_1x1.json',comparison)
    a,f,d='ORACLE_NATIVE','PRED_FIXED','PRED_DYNAMIC'
    raw=read(out/'shards')
    def tag(r):return r['id'],r['seed'],r['arm']
    mult={t:v for t,v in raw.items() if v['split']=='MAIN' and v['N']>1}
    paired=[t[:2] for t,v in sorted(mult.items()) if t[2]==d and v['status']=='ok' and mult[t[:2]+(f,)]['status']=='ok']
    events=defaultdict(list)
    with (out/'CONDITION_TRACE.jsonl').open() as stream:
        for line in stream:
            e=json.loads(line)
            if tag(e) in mult:events[tag(e)].append(e)
    assert set(events)==set(mult)
    byphase=[]
    for arm in [d,f]:
        for k in (list(range(0,17,2))+[17] if arm==d else [0,17]):
            es=[events[t+(arm,)][k] for t in paired]
            assert all(e['k']==k and (k==17 or e['refreshed']) for e in es)
            pos=sum(e['missing']+e['tp'] for e in es)
            n=sum(len(e['selected']) for e in es)
            tp=sum(e['tp'] for e in es)
            true_threshold=sum(e['true_positive_threshold'] for e in es)
            above=sum(e['above_half'] for e in es)
            byphase.append(dict(arm=arm,k=k,n=len(paired),truth=pos,pred=n,tp=tp,fp=n-tp,fn=pos-tp,
              F1=2*tp/(n+pos),true_score=mean([e['true_score'] for e in es]),
              true_prob=mean([e['truth_prob'] for e in es]),n_prob=sum(e['truth_prob'] is not None for e in es),
              top_template_true=mean([e['highest_template_on_true'] for e in es]),above_half=above,
              template_hits=sum(e['template_hits'] for e in es),template_evaluable=sum(e['template_evaluable'] for e in es),
              above_half_tp=true_threshold,above_half_F1=2*true_threshold/(pos+above),
              connected=sum((e.get('components')==1 if k<17 else e['geometry']['connected']) for e in es),
              joint_correct=sum(e['tp']==len(e['selected']) and not e['missing'] for e in es),
              empty=sum(not e['selected'] for e in es)))
    steps=Counter();sites=Counter();gaps=defaultdict(list);rejected=Counter()
    for t in paired:
        def score(p,truth):
            return 2*p['tp']/(truth+len(p['selected']))
        ef,ed=[events[t+(arm,)] for arm in [f,d]]
        assert ef[0]['selected']==ed[0]['selected'] and ef[0]['selected_logits']==ed[0]['selected_logits']
        assert ef[0]['state']==ed[0]['state'] and ef[2]['state']==ed[2]['state']
        truth=ed[0]['tp']+ed[0]['missing']
        for k in [2,8,16,17]:
            delta=score(ed[k],truth)-score(ed[0],truth)
            steps[f'k{k}_vs_start_'+('win' if delta>0 else 'loss' if delta<0 else 'tie')]+=1
        true=set(ed[0]['truth_max_template_logits'])
        first=set(ed[0]['selected']);last=set(ed[16]['selected'])
        always=set.intersection(*(set(ed[j]['selected']) for j in range(0,17,2)))
        for case,subset in [('true',true&first),('false',first-true)]:
            sites[case+'_start']+=len(subset);sites[case+'_last']+=len(subset&last)
            sites[case+'_always']+=len(subset&always)
            for e in subset&always:
                diff=ed[16]['selected_pair_logits'][e]-ed[0]['selected_pair_logits'][e]
                gaps[case].append(diff)
                sites[case+'_always_strengthened']+=int(diff>0)
        for j in range(0,17,2):
            r=ed[j]
            rejected.update(r['rejections'])
            if j>0:
                old=ed[j-2]['selected']
                typ='endpoint' if set(r['selected'])!=set(old) else 'option_only' if r['selected']!=old else 'same'
                steps['change_'+typ]+=1
    breakdown={}
    for arm in (a,f,d):
        row=[r for t,r in mult.items() if t[2]==arm and r['status']=='ok']
        ev=[e for r in row for e in events[tag(r)][:17]]
        switches=Counter()
        for r in row:switches[str(r['last_success'])+'->'+str(r['success'])]+=1
        breakdown[arm]=dict(step_status=Counter(e['status'] for e in ev),last_to_terminal=switches,
            checking=len(ev),no_output_geometry_pass=sum(not r['output_n'] and r['geometry'] for r in row),
            active=sum(e['dummy_active'] for e in ev),dummy=sum(e['dummy'] for e in ev),
            rejected_at_start=sum(('incompatible' in e['rejections']) for e in ev if e['k']==0),
            inactive_all_steps=sum(all(e['dummy_active']==0 for e in events[tag(r)][:17]) for r in row),
            first_connected=sum(r['first_connected'] for r in row),last_connected=sum(r['last_connected'] for r in row),
            hard_short=sum(r['hard_overlaps']>0 for r in row),
            changed_indices=sum(bool(r['graph_changed']) for r in row),
            changed_templates_only=sum(bool(r['assignment_changed'] and not r['graph_changed']) for r in row),
            n_edge_changes=sum(bool(r.get('added') or r.get('removed')) for r in row),
            n_option_changes=sum(bool(r.get('swaps')) for r in row),
            n_endpoints_only_same=sum(not r.get('added') and not r.get('removed') and bool(r.get('swaps')) for r in row),
            correct_order=Counter(r['final_bad'] for r in row))
    write('main_diagnostics.json',dict(common_completed=len(paired),by_phase=byphase,steps=steps,
          held_pairs=sites,mean_logit_change_k16={k:mean(v) for k,v in gaps.items()},rejections_dynamic=rejected,by_arm=breakdown))
    return comparison
