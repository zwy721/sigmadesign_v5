from review_io import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyBboxPatch
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from PIL import Image
P=ROOT/'presentation/figures'
navy='#102F49';muted='#46627A';light='#DBE7EE';aqua='#007B75';blue='#3460B9';orange='#C55A20';slate='#68879E';gold='#EFAF45';rose='#AE5160';paper='#F7FAFC'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'text.color':navy,'axes.labelcolor':navy,'axes.titlecolor':navy,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':muted,'ytick.color':muted,'xtick.major.size':0,'ytick.major.size':0,'axes.facecolor':'white','axes.axisbelow':True,'axes.titleweight':'bold','axes.titlelocation':'left'})
D=pd.concat([pd.read_csv(ROOT/x/'SUMMARY.csv') for x in panels]+[pd.read_csv(ROOT/'checks/dev_summary.csv')],ignore_index=True)
times=pd.concat([pd.read_csv(ROOT/x/'PERFORMANCE.csv') for x in panels])
def data(panel,arm,sc='all'):
 if panel=='strict':panel='official';sc='strict'
 return D[(D.dataset==panel)&(D.arm==arm)&(D.scope==sc)].iloc[0]
def page(num,title,sub,foot):
 f=plt.figure(figsize=(16,9),facecolor='white',dpi=100)
 f.text(.05,.95,f'SIGMADESIGN  v5    /    FROZEN C0     +     SIGMADOCK EMA                                    {num:02d}   /   04',color=aqua,weight='bold',size=11)
 f.text(.048,.876,title,weight='bold',fontsize=25)
 f.text(.05,.827,sub,color=muted,fontsize=13)
 f.add_artist(Line2D([.05,.95],[.065,.065],color=light,lw=1,transform=f.transFigure))
 f.text(.05,.026,foot,color=muted,fontsize=10.7)
 return f
def save(f,name):
 f.savefig(P/name,dpi=300,facecolor='white')
 mini=ROOT/'tmp'/(name+'_preview.png')
 f.savefig(mini,dpi=65)
 plt.close(f)
 with Image.open(P/name) as im:assert im.size==(4800,2700) and abs(im.info['dpi'][0]-300)<.1
groups=['official','strict','holdout','dev']
titles=['Official    /    219 runs','Double-unseen    /    51 runs','Holdout    /    768 runs','Development    /    384 runs']
def one():
 f=page(1,'Assembly success across the ablation sequence','Bars show single-run success. The last three columns are percentages. Changes refer to the previous row in each panel.','Pass@3 counts complexes with at least one self-check pass. Holdout used TREE + TRIG historically. Its final step combines OPEN, M2 and W1.')
 for j,panel in enumerate(groups):
  x=.05+(j%2)*.465;y=.462-(j//2)*.359
  ax=f.add_axes([x,y,.432,.313]);ax.axis('off');ax.set_xlim(0,100);ax.set_ylim(-.65,6.35)
  ax.text(0,5.95,titles[j],size=14.5,weight='bold')
  steps=[('Original',ORIG),('Tree',TREE)]+([('Tree + TRIG',TT)] if panel=='holdout' else [('Open',OPEN),('Open + TRIG',OT)])+[('M2 + W1 TRIG',FINAL)]
  for xx,label in [(0,'RECIPE'),(31,'Δ SUCCESS (pp)'),(65,'SUCCESS'),(81,'PHYSICAL'),(96,'PASS@3')]:
   ax.text(xx,5.07,label,size=9.2,weight='bold',color=muted,ha='left' if not xx else 'center')
  prev=None
  for k,(label,a) in enumerate(steps):
   yy=4.32-k*1.04;r=data(panel,a);v=r.success_pct
   c=aqua if a==FINAL else slate if a==ORIG else blue
   if a==FINAL:ax.add_patch(Rectangle((0,yy-.47),100,.94,fc='#E4F4F0',ec='none'))
   ax.text(.3,yy,label,va='center',size=11.5,weight='bold' if a==FINAL else 'normal')
   ax.text(31,yy,'—' if prev is None else f'{v-prev:+.1f}',color=muted if prev is None else aqua if v>=prev else orange,va='center',ha='center',weight='bold',size=11.6)
   ax.barh(yy,19,left=39,height=.36,color='#E2EBF0');ax.barh(yy,19*v/100,left=39,height=.36,color=c)
   for xx,q in [(65,v),(81,r.physical_pct),(96,r.pass3_pct)]:ax.text(xx,yy,f'{q:.1f}',ha='center',va='center',weight='bold' if xx==65 or a==FINAL else 'normal',color=c if xx==65 else navy,size=12)
   prev=v
 save(f,'fig1_ablation_ladder.png')
def two():
 f=page(2,'Where fragment count still matters','Single-run success (%) by number of input fragments. The denominators below each cluster include disconnected runs.','Holdout has no archived OPEN + TRIG. Orange shows TREE + TRIG there. Bar labels are rounded to the nearest percentage point.')
 for j,panel in enumerate(['official','holdout','dev']):
  ax=f.add_axes([.066+j*.31,.21,.268,.50]);ax.set_title(['Official','Holdout','Development'][j],fontsize=16,pad=12)
  ax.set_ylim(0,113);ax.set_yticks(range(0,101,20));ax.grid(axis='y',color=light,linewidth=.8)
  if j:ax.set_yticklabels([])
  ax.set_xlim(-.48,2.48);scopes=['2-3','4-6','7+']
  ax.set_xticks(range(3),[f"N = {g.replace('-', '–')}\nn = {int(data(panel,ORIG,g).n)}" for g in scopes],fontsize=12)
  for l,a in enumerate([ORIG,TT if j==1 else OT,FINAL]):
   vals=[data(panel,a,g).success_pct for g in scopes];xx=np.arange(3)+(l-1)*.285
   col=[slate,orange if j==1 else blue,aqua][l]
   ax.bar(xx,vals,.255,color=col)
   for k,v in enumerate(vals):ax.text(xx[k],v+2.2,f'{v:.0f}',ha='center',color=col,fontsize=11,weight='bold')
 for x,c,label in [(.158,slate,'Original'),(.348,blue,'Open + TRIG'),(.557,orange,'Tree + TRIG'),(.755,aqua,'M2 + W1 TRIG')]:
  f.add_artist(Rectangle((x,.107),.012,.021,fc=c,transform=f.transFigure));f.text(x+.018,.107,label,size=12)
 save(f,'fig2_stratified_by_N.png')
def three():
 f=page(3,'What remains after each intervention','Official multi-fragment panel  /  219 paired runs. Each failed trajectory is assigned once on the left. Event counts on the right can overlap.','Priority starts with disconnection → geometry-only → hop 2 → hop 3+ → protein → other. Port hits indicate exposure only.')
 fail=pd.read_csv(ROOT/'official/FAILURES.csv');events=pd.read_csv(ROOT/'official/EVENTS.csv')
 ax=f.add_axes([.16,.24,.38,.48]);ax.set_xlim(0,135);ax.set_ylim(-.6,5.7);ax.invert_yaxis()
 ax.set_title('Failures per 219 runs',pad=14,fontsize=15)
 recipes=[ORIG,TREE,OPEN,OT,ZU,FINAL];labels=['Original','Tree','Open','Open + TRIG','M2 + TRIG','M2 + W1 TRIG']
 ax.set_yticks(range(6),labels,fontsize=12);ax.set_xticks(range(0,126,25));ax.grid(axis='x',color=light)
 cats=['disconnected','geometry_only','hop2','hop3plus','protein','other']
 colors=[slate,'#7361A1',orange,'#DBC064',rose,'#9ABDBB']
 mx=f.add_axes([.587,.24,.36,.48]);mx.set_xlim(-.55,5.55);mx.set_ylim(-.6,5.7);mx.invert_yaxis();mx.set_xticks([]);mx.set_yticks([])
 for z,lab in enumerate(['Cycle','Closed\nend','Port\nhit','Hop 2','Hop 3+','Protein']):
  mx.text(z,-.95,lab,fontsize=11,ha='center',weight='bold')
 for j,a in enumerate(recipes):
  df=fail[(fail.scope=='all')&(fail.arm==a)];counts=dict(zip(df.category,df['count']))
  start=0
  for k,cat in enumerate(cats):
   n=counts[cat] if k<5 else sum(counts.values())-start
   ax.barh(j,n,left=start,height=.61,color=colors[k],edgecolor='white',linewidth=.6)
   if n>=10:ax.text(start+n/2,j,str(n),ha='center',va='center',color=navy if k in [3,5] else 'white',size=10.7,weight='bold')
   start+=n
  ax.text(start+2,j,str(start),va='center',weight='bold',fontsize=12)
  v=events[(events.scope=='all')&(events.arm==a)].iloc[0]
  for k,name in enumerate(['cycle','closed','mirror_hit','any2','any3plus','protein']):
   val=v[name];mx.add_patch(Rectangle((k-.46,j-.38),.92,.76,color=blue,alpha=.04+.62*min(1,val/60),lw=0))
   mx.text(k,j,str(int(val)),ha='center',va='center',color=navy if val<48 else 'white',size=13,weight='bold')
 for j,lab in enumerate(['Disconnected','Geometry only','Hop 2','Hop 3+','Protein','Other']):
  x=[.115,.284,.46,.572,.693,.824][j];f.add_artist(Rectangle((x,.115),.012,.019,fc=colors[j],transform=f.transFigure));f.text(x+.018,.114,lab,size=11.2)
 save(f,'fig3_failure_funnel.png')
def four():
 f=page(4,'Measured speed and assembly quality','Each panel uses its original runtime as 100%. Final TRIG includes a separately timed sparse refinement pass.','Measured waves only. Dotted lines follow the observed Pareto frontier. The historical estimated TRIG times are omitted. Timing has no repeated-run CI.')
 for j,panel in enumerate(['official','holdout']):
  ax=f.add_axes([.09+.465*j,.359,.367,.377])
  t=times[(times.dataset==panel)&(times.panel=='test')].set_index('arm')
  base=t.loc[ORIG,'wall_s']
  ax.set_title(('Official   /   ' if not j else 'Holdout   /   ')+f'100% = {base:.1f} s',fontsize=15,pad=13)
  recipes=[ORIG,TREE]+([OPEN] if not j else [])+[BASELINE,W,FINAL]
  points=[]
  for a in recipes:
   x=t.loc[a,'relative_pct'];y=data(panel,a).success_pct
   c={ORIG:slate,TREE:'#755499',OPEN:'#0E95AF',BASELINE:blue,W:orange,FINAL:aqua}[a]
   points.append((x,y,c,a))
  ax.axvline(100,ls='--',lw=1,color=slate)
  ax.set_xlim(min(x for x,y,c,a in points)-7,max(x for x,y,c,a in points)+8)
  ax.set_ylim(min(y for x,y,c,a in points)-6,max(y for x,y,c,a in points)+6)
  ax.grid(color=light,alpha=.72)
  ax.set_xlabel('Wall time relative to original (%)',fontsize=12,labelpad=6)
  ax.set_ylabel('Success (%)',fontsize=12)
  frontier=[]
  for x,y,c,a in sorted(points):
   if not frontier or y>frontier[-1][1]:frontier.append([x,y])
  ax.plot(*zip(*frontier),ls=':',lw=2,color=aqua,zorder=2)
  labels={ORIG:'Original',TREE:'Tree',OPEN:'Open',BASELINE:'M2 base',W:'M2 W1 all',FINAL:'M2 W1 TRIG'}
  for k,(x,y,c,a) in enumerate(points):
   ax.scatter(x,y,c=c,s=184 if a==FINAL else 58 if j==0 and a in [TREE,OPEN] else 128,marker='D' if a==FINAL else 'o',lw=.9,edgecolor='white',zorder=4)
   xx=.07+j*.465+int(k//3)*.207;yy=.232-(k%3)*.053
   f.add_artist(Rectangle((xx,yy),.01,.018,fc=c,transform=f.transFigure))
   f.text(xx+.014,yy,labels[a],size=10.7,weight='bold' if a==FINAL else 'normal')
   f.text(xx+.195,yy,f'{x:.1f}%  /  {y:.1f}%',ha='right',color=c,weight='bold',size=10.8)
 save(f,'fig4_speed_vs_accuracy.png')
if __name__=='__main__':one();two();three();four()
