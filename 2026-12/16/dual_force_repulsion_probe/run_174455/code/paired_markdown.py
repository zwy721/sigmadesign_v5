from common_io import *
scope_names={'all':'全部开发父体','2-3':'2–3 个片段','4-6':'4–6 个片段','7+':'至少 7 个片段','first32':'用于选档的 32 个父体','next96':'未用于选档的 96 个父体'}
out=['# 配对结果附表','', 'R 表示已知参考树，P 表示预测树。BASE 是单遍，ZERO 是同预算零排斥精修。W1 仅在精修中启用，W2 在主去噪后期及精修中启用。MAIN 表示 W2 尚未精修的单遍。计数按计划分母，MAE 为可测输出均值（Å）。时间为整层的秒数，TRIG 和分层按批内工作量分摊。','']
def table(header,rows):
 out.append('| '+' | '.join(header)+' |')
 out.append('|'+'|'.join(['---']*len(header))+'|')
 for row in rows:out.append('| '+' | '.join(map(str,row))+' |')
 out.append('')
summary=listed(O/'SUMMARY.csv');paired=listed(O/'PAIRED.csv')
for sc,txt in scope_names.items():
 rows=[r for r in summary if r['scope']==sc]
 out.extend(['## '+txt+'，每组 '+rows[0]['n']+' 条',''])
 metrics='connected ok_nonbond ok_overlap ok_protein absolute ok_target ok_direction region_ok physical success'.split()
 table('组别 连通 非键 重叠 蛋白 绝对键长 目标 方向 区域 physical success MAE 首遍秒 精修秒'.split(),
  [[r['arm']]+[r[k] for k in metrics]+[f"{float(r['pred_MAE']):.4f}",f"{float(r['single_s']):.1f}",f"{float(r['refine_s']):.1f}"] for r in rows])
 out.extend(['差值为左减右（百分点），括号内为按父体聚类的 95% 区间。计数为完整组装独赢和独输。',''])
 g={}
 for r in paired:
  if r['scope']==sc:g.setdefault((r['left'],r['right']),{})[r['metric']]=r
 def f(r):return f"{float(r['delta_mean']):+.2f} [{float(r['lo95']):+.2f}, {float(r['hi95']):+.2f}]"
 table(['比较','非键','physical','success','独赢 / 独输'],[[a+' − '+b]+[f(v[k]) for k in ['ok_nonbond','physical','success']]+[v['success']['increased']+' / '+v['success']['decreased']] for (a,b),v in g.items()])
(O/'PAIRED_ZH.md').write_text('\n'.join(out)+'\n')
