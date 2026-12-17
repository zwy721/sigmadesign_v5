"""Editable summary slides, embedded full-resolution figures and speaker notes."""
from review_io import *
import report as R
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_AUTO_SIZE,MSO_ANCHOR,PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.oxml.ns import qn
from zipfile import ZipFile
import unicodedata
P=ROOT/'presentation';presentation=Presentation()
presentation.slide_width=12192000;presentation.slide_height=6858000
C=RGBColor.from_string
navy='102F49';teal='007B75';muted='44627A';blue='3460B9';orange='AE501B';light='E2EBF1';white='FFFFFF'
def rect(s,x,y,w,h,color):
 z=s.shapes.add_shape(MSO_SHAPE.RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h))
 z.fill.solid();z.fill.fore_color.rgb=C(color);z.line.fill.background();z.shadow.inherit=False
def txt(s,x,y,w,h,t,sz=15,col=navy,b=False,right=False):
 v=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h));tf=v.text_frame
 tf.auto_size=MSO_AUTO_SIZE.NONE;tf.word_wrap=False;tf.vertical_anchor=MSO_ANCHOR.MIDDLE
 tf.margin_bottom=tf.margin_top=tf.margin_left=tf.margin_right=0
 para=tf.paragraphs[0];para.alignment=PP_ALIGN.RIGHT if right else PP_ALIGN.LEFT
 para.space_before=para.space_after=Pt(0)
 run=para.add_run();run.text=t
 run.font.size=Pt(sz);run.font.name='Aptos';run.font.color.rgb=C(col);run.font.bold=b
 props=run._r.get_or_add_rPr()
 a=OxmlElement('a:ea');a.set('typeface','Microsoft YaHei');props.append(a)
 # Conservative width allowance for CJK and Latin fallback.
 width=sum(1.02 if unicodedata.east_asian_width(k) in 'WF' else .65 if k.isupper() else .57 if k.isdigit() else .53 for k in t)
 assert width*sz<72*w,(t,width*sz/72,w)
def new(note):
 s=presentation.slides.add_slide(presentation.slide_layouts[6]);s.notes_slide.notes_text_frame.text=note;return s
def header(title,sub,note,foot):
 s=new(note);txt(s,.65,.25,11,.24,'SIGMADESIGN  v5     /     FROZEN C0   +   SIGMADOCK EMA',10,teal,True)
 txt(s,.65,.65,12,.65,title,28,navy,True);txt(s,.65,1.31,12,.43,sub,14,muted)
 rect(s,.65,6.91,12,.016,light);txt(s,.65,6.985,12,.26,foot,10.6,muted)
 return s
def rows(s,head,data,widths,hi=None,y=2.03,line=.68,sz=14):
 for j,row in enumerate([head]+data):
  y0=y+line*j
  if j==0 or j==hi:rect(s,.65,y0,12,line,navy if not j else 'E4F4F0')
  else:rect(s,.65,y0+line-.01,12,.01,light)
  x=.67
  for k,(value,w) in enumerate(zip(row,widths)):
   txt(s,x+.07,y0+.04,w-.16,line-.08,str(value),12 if j==0 else sz,white if j==0 else teal if j==hi else navy,j==0 or j==hi or k==0,k>0)
   x+=w
def fig(i,note):
 s=new(note);f=list((P/'figures').glob('fig'+str(i)+'_*.png'));assert len(f)==1
 s.shapes.add_picture(str(f[0]),0,0,width=presentation.slide_width,height=presentation.slide_height)
def main():
 R.load()
 get=lambda p,sc='all',a=FINAL:R.s[p,sc,a]
 a=get('official');b=get('holdout')
 s=header('已知片段组装，单轨迹通过率达到 73.5%','官方多片段复核  ·  73 个复合物  ×  3 种子  ·  物理 GPU 0  ·  FP32  ·  零训练',
 '本次固定 C0 与 SigmaDock EMA。主候选采用真实稀疏执行。完整通过只使用无标签的图和几何自检，不度量真实结构恢复或亲和力。',
 '最终候选   M2_OPEN_W1_TRIG     /     真实稀疏触发，计时不含模型加载和离线导出')
 for j,(title,big,sub) in enumerate([('完整通过','161 / 219','原始组 96 / 219'),('分子级 Pass@3','62 / 73','原始组 41 / 73'),('实测推理墙钟','286.20 s','相对原始组 +12.01%')]):
  x=.65+4.08*j;rect(s,x,2.25,3.82,2.08,'F1F6FA');rect(s,x,2.25,3.82,.055,[teal,blue,orange][j])
  txt(s,x+.2,2.42,3.4,.39,title,14,muted,True);txt(s,x+.2,2.9,3.45,.64,big,30,navy,True)
  txt(s,x+.2,3.7,3.4,.36,sub,14,muted)
 txt(s,.65,4.93,12,.49,'官方净增 65 条，配对提高 29.68 个百分点，95% 区间为 [20.55, 39.11]。',19,teal,True)
 txt(s,.65,5.65,12,.47,'严格双未见仍为 26 / 51，与历史 OPEN_TRIG 持平。',17)
 s=header('三个面板回答三个问题','按父体聚类，保留相同种子和先验。所有分母在推理前锁定。','开发面板来自 run_205327。留出未用于此次开发选档，已在 run_131425 评价过 TREE。官方在 run_160847 开封，另有更早的 FIXED/DYNAMIC 历史。','C0 黑名单有 8,358 个父体、4,644 个无手性 Murcko 骨架。官方多片段覆盖 69 个规范父体。')
 rows(s,['角色','复合物','轨迹','终版通过','解释边界'],[['开发消融',128,384,'282 / 384','用于开发与消融'],['冻结配方留出',256,768,b['success']+' / 768','256 个父体均命中早期 C0'],['官方基准复核',73,219,'161 / 219','已开封，本轮零调参'],['其中双未见',17,51,'26 / 51','只相对于 C0 父体和骨架']],[2.8,1.3,1.3,2.15,4.45],3,line=.74)
 txt(s,.7,6.03,11.9,.49,'官方另外 4 个单片段复合物单列，23 个无库支持。三个种子中任一通过即计入 Pass@3。',14,muted)
 s=header('只改变模板、图解码和短程精修','冻结模型权重和评分规则。M2 首遍连接 193 条，只对其中 51 条失败轨迹启动后缀。','合格且首遍自检通过的轨迹原样保留。稀疏组实际运行 51 次，采用 46 次，新增 19 条完整成功。','独立副本应用补丁，与 run_205327 的代码及模板缓存逐字节核对。')
 for j,(tag,title,detail) in enumerate([('01','M2 干净模板','静态库识别 622 次映射引入的自碰撞。重建后保留 19,227 个方向。'),('02','OPEN 无环树','Tree DP 联合选择模板，防止封闭死端，终读阈值为 0。'),('03','T15 + W1','固定原子端点，用原尾噪精修 9 步。刚体排斥只覆盖 hop ≥ 3。'),('04','TRIG 稀疏采用','精修成功或非键最短距离严格增加才采用。官方采用 46 条。')]):
  y=2.12+j*1.1;txt(s,.65,y,.7,.6,tag,21,teal,True);txt(s,1.45,y,2.95,.6,title,17,navy,True)
  txt(s,4.51,y,8.1,.6,detail,14);rect(s,.65,y+.82,12,.012,light)
 fig(1,'逐步看完整通过、physical 与 Pass@3。留出历史只有 TREE_RW_TRIG，最后一步同时包含 OPEN、M2 和 W1。')
 s=header('官方总体改善，双未见增益仍不确定','终版相对 OLD18_ORIG。变化以百分点计，按规范父体配对重采样 10,000 次。','父体未见包含双未见。严格双未见相对上一版 OPEN_TRIG 为 4 赢 4 输，Pass@3 从 12/17 到 11/17，不能宣称进一步泛化提升。','双未见与父体未见重叠。Pass@3 分母按复合物计，单条轨迹的三个种子随同一父体一起重采样。')
 body=[]
 for sc,nm in [('strict','双未见'),('unseen','父体未见'),('all','多片段全量'),('seen','父体命中')]:
  z=get('official',sc);prev=get('official',sc,ORIG)
  body.append([nm,z['n'],z['physical'],prev['success']+' → '+z['success'],z['pass3']+' / '+z['complexes'],R.delta('official',sc,FINAL,ORIG,wl=False)])
 rows(s,['子集','轨迹','physical','success','Pass@3','Δ success [95% CI]'],body,[2.07,1.03,1.45,2.05,1.68,3.72],3,line=.71)
 txt(s,.65,6.03,12,.43,'对照 OPEN_TRIG，官方全量净增 18 条。双未见 4 赢 4 输，分子级 Pass@3 减少 1 例。',14,teal,True)
 fig(2,'N 增大后仍有明显困难。分层分母保留断连。橙色为留出历史 TREE_RW_TRIG。')
 fig(3,'左侧每条失败只归一次，右侧同一轨迹可以有多个事件。筛除端口命中表示暴露，无法单独证明因果。')
 fig(4,'实测相对耗时按各自面板的 ORIG 归一化。新 TRIG 从实际触发子集独立运行，历史分摊估计未列入前沿。留出稀疏和密集筛选的 success 逐条一致，physical 相差一条，最大原子偏差 0.781 Å。')
 s=header('六组结构对照可在 PyMOL 中查看','在各案例目录载入 view.pml。红色为原结果，青色为优化结果。距离为跨片段非键最短距离。','前两组对比 OPEN 与 M2 首遍。中间对比同一首遍、相同端点下的零排斥和 W1。末两组比较完整配方与原始组。','目录见 presentation/cases。每组附原始口袋、参考配体、两份 SDF 和视图脚本。示例按转化挑选，不作频率估计。')
 cases=listed(P/'cases/index.csv')
 rows(s,['对照','ID','种子','N','双未见','非键最短距离 Å'],[[q['kind'],q['id'],q['seed'],q['N'],'是' if q['strict']=='1' else '否',f"{float(q['old_min']):.3f}  →  {float(q['new_min']):.3f}"] for q in cases],[2.3,1.5,1.6,1.1,1.7,3.8],line=.62)
 s=header('剩下的难点集中在连接和可表示性','官方还有 58 条失败。26 条断连，9 条已通过物理检查但未通过方向或目标。','即使固定端点精修消除全部局部错误，也无法恢复首遍断连。命中历史 C0 的留出面板约束了泛化解释。下一步需要严格隔离的新面板。','当前测量仅覆盖已知片段组装，无法证明达到单遍极限，也不能推断实验活性。')
 for j,(title,line) in enumerate([('端点冻结后的上界','官方首遍 142 条成功，终版 161 条。仅精修最多触及 193 条已连通轨迹。'),('区域通过与连续漂移','官方首遍与终版均为 190 / 219。共同坐标的最大质心半径均值增加 0.036 Å。'),('模板覆盖仍有代价','可构造合法树的样本集合不变。参考条件联合可表示减少官方 1 例、留出 4 例。'),('v6 的评价设计','分开评价环修饰和片段连接。为从头生成预留独立的父体与骨架双隔离面板。')]):
  y=2.02+j*1.18;txt(s,.65,y,11.95,.36,title,16,teal,True);txt(s,.65,y+.39,11.95,.42,line,15)
 out=P/'SigmaDesign_v5_ZH.pptx';presentation.save(out)
 with ZipFile(out) as z:assert z.testzip() is None
 doc=Presentation(out);assert len(doc.slides)==10
 for slide in doc.slides:
  assert slide.notes_slide.notes_text_frame.text
  for sh in slide.shapes:assert sh.left+sh.width<=doc.slide_width+2 and sh.top+sh.height<=doc.slide_height+2
 print('Deck validated',len(doc.slides))
if __name__=='__main__':main()
