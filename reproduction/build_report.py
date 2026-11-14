"""Build a six-page Chinese PDF report directly from verified experiment artifacts."""
import csv
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape
from fontTools.ttLib import TTFont as FTFont
from fontTools.varLib.instancer import instantiateVariableFont
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak,KeepTogether

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reproduction'/'outputs'
AN=OUT/'analysis'
DEST=ROOT/'reproduction'/'report'
ASSETS=DEST/'assets'
FONT=ASSETS/'NotoSansSC-Regular.ttf'
if not FONT.exists():
    font=FTFont(ASSETS/'NotoSansSC-VF.ttf')
    instantiateVariableFont(font,{'wght':400},inplace=True).save(FONT)
pdfmetrics.registerFont(TTFont('CN',str(FONT)))
pdfmetrics.registerFontFamily('CN',normal='CN',bold='CN',italic='CN',boldItalic='CN')
NAVY=colors.HexColor('#19334B'); BLUE=colors.HexColor('#176B9A'); GRAY=colors.HexColor('#536779')
LIGHT=colors.HexColor('#EEF4F8'); ORANGE=colors.HexColor('#C76A28')
W,H=A4; WIDTH=W-88
styles={
 'title':ParagraphStyle('title',fontName='CN',fontSize=25,leading=36,textColor=NAVY,spaceAfter=14,wordWrap='CJK'),
 'h1':ParagraphStyle('h1',fontName='CN',fontSize=19,leading=28,textColor=NAVY,spaceAfter=12,wordWrap='CJK'),
 'h2':ParagraphStyle('h2',fontName='CN',fontSize=12,leading=19,textColor=BLUE,spaceBefore=11,spaceAfter=5,wordWrap='CJK'),
 'body':ParagraphStyle('body',fontName='CN',fontSize=10,leading=16.3,textColor=NAVY,spaceAfter=7,wordWrap='CJK'),
 'small':ParagraphStyle('small',fontName='CN',fontSize=8.3,leading=12.4,textColor=GRAY,spaceAfter=5,wordWrap='CJK'),
 'cell':ParagraphStyle('cell',fontName='CN',fontSize=8.7,leading=13,textColor=NAVY,wordWrap='CJK'),
 'cellsmall':ParagraphStyle('cellsmall',fontName='CN',fontSize=7.5,leading=11,textColor=NAVY,wordWrap='CJK'),
}
story=[]
def p(text,kind='body'):
    story.append(Paragraph(text,styles[kind]))
def title(text): p(text,'h1')
def section(text): p(text,'h2')
def table(rows,widths=None,small=False):
    style=styles['cellsmall' if small else 'cell']
    data=[[Paragraph(escape(str(x)),style) for x in row] for row in rows]
    t=Table(data,colWidths=widths or [WIDTH/len(rows[0])]*len(rows[0]),repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),LIGHT),('VALIGN',(0,0),(-1,-1),'TOP'),
        ('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),
        ('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),
        ('LINEBELOW',(0,0),(-1,0),.7,colors.HexColor('#B9C8D5')),
        ('LINEBELOW',(0,1),(-1,-1),.3,colors.HexColor('#DDE5EC'))]))
    story.append(t);story.append(Spacer(1,7))
def picture(name):
    from PIL import Image as PI
    path=AN/f'{name}.png'
    with PI.open(path) as im: iw,ih=im.size
    story.append(Image(str(path),width=WIDTH,height=WIDTH*ih/iw));story.append(Spacer(1,7))
def newpage(): story.append(PageBreak())

analysis=json.loads((AN/'analysis.json').read_text()); results=json.loads((OUT/'results.json').read_text())
plan=json.loads((OUT/'executed_plan.json').read_text()); jobs=json.loads((OUT/'slurm_jobs.json').read_text())
summary=analysis['per_arm']; fixed=summary['fixed']; transfer=summary['transfer']
infos={}
for arm in ('fixed','transfer'):
    with (OUT/arm/'runs.csv').open() as f:
        for r in csv.DictReader(f): infos[(arm,int(r['seed']))]=json.loads((Path(r['path'])/'args.json').read_text())
def f4(x): return f'{x:.4f}'
def link(url,label=None): return f'<link href="{escape(url)}" color="#176B9A">{escape(label or url)}</link>'

# 1: executive summary.
p('小规模复现实验报告','title')
p('超参数迁移与概率集成在数据受限语言模型训练中的作用','h2')
p('论文：Improving Data-Constrained Scaling with Hyperparameter Transfer and Ensembling<br/>arXiv:2610.37842 · 实验及报告日期：2026-11-07（北京时间）','small')
section('核心发现')
p('四次训练与评估均已完成。固定参考超参数在重复训练后期出现明显过拟合；按论文公式迁移超参数后，已保存区间内的验证 loss 持续改善。概率平均 ensemble 在两组上均带来额外收益。')
table([['实验规模','执行情况'],['固定训练语料 10M tokens；每轮实际 9.83M','两组方案 × 两个 seed × 16 epochs'],['论文 N=29.93M；实际总参数约 107.20M','每次 320 steps；共 32 个快照的评分'],['H100 80GB × 1；Slurm 作业 20413','22:34:34—22:52:18，耗时 17分44秒']], [WIDTH*.55,WIDTH*.45])
section('主要结果：validation NLL（nats，越低越好）')
table([['评估口径','固定参考组','迁移组'],
 ['最终单模型，两个 seed 的均值',f4(fixed['final_single_mean_nll']),f4(transfer['final_single_mean_nll'])],
 ['calibration 选择单个快照后的 seed 均值',f4(fixed['calib_best_single_mean_nll']),f4(transfer['calib_best_single_mean_nll'])],
 ['两个最终模型的等权概率 ensemble',f4(fixed['final_two_seed_equal_nll']),f4(transfer['final_two_seed_equal_nll'])],
 ['calibration 选择的双 seed 跨快照 ensemble',f4(fixed['snapshot_two_seed_nll']),f4(transfer['snapshot_two_seed_nll'])]], [WIDTH*.60,WIDTH*.20,WIDTH*.20])
p('迁移组最终双模型 ensemble 相对最终单模型平均 NLL 改善 0.1054 nats，对应 PPL 降低约 10%。本次最低 validation NLL 为 4.7389，PPL 约 114.3。')
section('结论适用范围')
p('这是机制层面的缩小验证。10M 数据低于论文拟合范围的最小 25M；固定组为本次自定义、未调优对照。四次训练未重新拟合 scaling laws，也未验证 ensemble 的等算力最优性。')

# 2: methods.
newpage();title('01 / 数据、模型与训练设置')
section('数据与划分')
p('沿用作者 FineWeb sample-10BT 文档顺序与 GPT-2 分词逻辑。计算节点无法联网，先在 head 通过 HTTP range 暂存首 shard 前 100,000 个文档与末 shard 最后 10,000 个文档，再由 CPU Slurm 作业 20412 分词。仅替换远程文档迭代器，原始切分和 calibration 选择逻辑不变。')
table([['集合','文件 token 数','实际用途'],['train','10,000,000','每轮 9,830,400 个目标 token'],['validation','10,000,000','每个快照评估 9,998,336 个目标 token'],['calibration','2,098,374','每个快照评估 2,097,152 个目标 token']], [90,130,WIDTH-220])
p('Unique tokens 指固定语料中的 token 位置数，不是词表大小，也不保证文本内容没有重复。训练每轮重排；尾部因完整 batch / context 对齐被截断。三份 token 文件和源文档片段均保留 SHA256。','small')
section('模型与优化器')
p('官方 depth=6、width=384、6 heads，context=2048，RMSNorm、RoPE、QK normalization、squared ReLU、局部/全局注意力与 value embedding。论文 N 计入 Transformer 和输出投影、排除输入与 value embedding；因此“30M”对应约 107.20M 总参数。矩阵使用 Muon，embedding 与输出投影等使用 AdamW。')
section('四次训练与超参数')
table([['设置','固定参考组（seed 0/1）','迁移组（seed 0/1）'],['参考/目标 rung','U=50M，N=30M，R=4','U=10M，N=30M，R=16'],['eLR = LR multiplier × WD','0.0806','0.4868'],['Weight decay','0.05048','0.5114'],['LR multiplier','1.5967','0.9519']], [WIDTH*.37,WIDTH*.315,WIDTH*.315])
p('两组均训练 16 epochs，global batch=491,520 tokens，micro-batch=10，梯度累积=24；每轮 20 steps，每次 320 steps。预热 32 steps，前半程后转入逐 epoch 的循环 schedule；第 9–16 轮各保存一次逐 token NLL。四次训练累计处理 629,145,600 个训练目标 token。')
p('迁移公式使用官方代码的系数：eLR = 3.953e4 * U^(-1.0141) * N^(0.2735) * R^(0.1199)；WD = 107.5 * U^(-0.8702) * N^(0.3978) * R^(0.6600)。U、N 均为绝对数量。固定组保持参考 rung 的预测值，未做调参搜索。','small')

# 3: curves and per seed.
newpage();title('02 / 训练曲线与过拟合')
picture('learning_curves')
p('图 1：橙色为固定组，蓝色为迁移组。实线为两个 seed 均值，阴影为 seed 取值范围，不是置信区间。训练值为每轮最后一个 optimizer batch 的 loss；validation 为完整已评估 split 的平均 NLL。第 1–8 轮没有保存验证评分。','small')
section('固定组：训练更贴合，验证表现更差')
p('固定组训练 loss 从约 6.81 降至 2.39，但已保存快照的验证均值从第 9 轮 5.3129 上升至第 16 轮 6.5213（增加 1.2083 nats）。这是后期过拟合的直接迹象，不能仅凭训练 loss 更低判断模型更好。')
section('迁移组：已保存区间内继续改善')
p('迁移组训练 loss 最终约 4.21，验证均值从第 9 轮 5.1088 降至第 16 轮 4.8609（改善 0.2479 nats）。两次 seed 的趋势一致。迁移同时增加 WD 并降低实际 LR multiplier，当前设计不能分离两者的独立贡献。')
table([['单次训练','最终 validation NLL','训练及快照评估耗时'],
 *[[f'{"固定" if arm=="fixed" else "迁移"} / seed {seed}',f4(infos[(arm,seed)]['snapshots'][-1]['val_loss']),f'{infos[(arm,seed)]["train_minutes"]:.2f} 分钟'] for arm in ('fixed','transfer') for seed in (0,1)]],[WIDTH*.34,WIDTH*.32,WIDTH*.34])
p('按 calibration 为每个 seed 选择单个已保存快照，固定组选第 9 轮，迁移组选第 16 轮。此时组间差距为 0.4520 nats，小于最终快照的 1.6604 nats。第 9 轮仅为已保存范围内的最佳选择，不能声称它是全程最佳停止点。')

# 4: ensemble.
newpage();title('03 / Ensemble 与快照选择')
picture('ensemble_comparison')
p('图 2：区分最终单模型、最终双模型、单 seed 跨快照与双 seed 跨快照。快照子集与权重仅使用 calibration 决定，validation 用于最终报告。NLL 越低越好。','small')
section('概率平均的收益')
p('对两个最终模型的目标 token 概率取等权平均，再计算 NLL；不平均参数，也不直接平均 NLL。迁移组从单模型平均 4.8609 改善至 4.7555（0.1054 nats，PPL 约降低 10.0%）；固定组从 6.5213 改善至 5.9534。固定组 ensemble 后仍有明显过拟合。')
section('跨快照选择进一步改善')
table([['组别 / seed 数','所选策略','validation NLL','PPL'],
 ['固定 / 1','last8-fitted','5.2943',f'{math.exp(fixed["snapshot_seed0_nll"]):.1f}'],
 ['固定 / 2','last8-fitted','5.1133',f'{fixed["snapshot_two_seed_ppl"]:.1f}'],
 ['迁移 / 1','last7-age-decay2','4.7897',f'{math.exp(transfer["snapshot_seed0_nll"]):.1f}'],
 ['迁移 / 2','last4-fitted','4.7389',f'{transfer["snapshot_two_seed_ppl"]:.1f}']], [WIDTH*.22,WIDTH*.34,WIDTH*.25,WIDTH*.19])
p('last-k 为每个 seed 最近 k 个快照；fitted 表示在 calibration 上拟合非负、和为 1 的权重。last7-age-decay2 使用最近 7 个快照并按年龄指数衰减。单 seed 评分使用 seed 0，不代表两个 seed 均值。','small')
p('本次最佳策略是迁移组的双 seed、最近 4 个快照拟合权重组合，validation NLL=4.738853，PPL≈114.3。相对于固定组相同选择流程的 5.113297，差距 0.3744 nats，PPL 约降低 31.2%。该差值来自本次未调优对照，不能当作论文原始收益的定量复现。')

# 5: integrity, limits, products.
newpage();title('04 / 核验、边界与可复查产物')
section('执行与数值核验')
p('Slurm 20413 在 llm-node02 的 1 张 H100 80GB 上运行，状态 COMPLETED、退出码 0:0。四次训练均达到 320 steps 和 8 个快照评分。扫描 8 个 NLL 文件，对 32 个快照在 validation / calibration 两个 split 上完成 64 项大小、有限值、非负值及均值一致性检查，均通过。')
p('官方评分曾出现 float32 权重下溢 / 除零警告。保留原始 scores.csv 后，以 float64 calibration 复算四种组合，所选策略及 validation NLL 在 6 位小数上一致。审计作业 20414 和分析绘图作业 20415 均只申请 CPU。')
section('环境偏差与结论边界')
p('运行使用集群 PyTorch 2.14.0+cu130，作者要求为 2.10；FA3 加载未通过 publisher trust 校验，按官方代码回退至 SDPA。当前结果只覆盖单一数据规模、单一模型规模和 16 epochs。两个 seed 无法支持可靠显著性检验；图中的范围不是置信区间。')
p('双模型比单模型使用更多训练算力。没有等算力长训练对照、更多模型规模 / epoch sweep 或 scaling-law 拟合，因此不能验证算力最优分配、普遍的超参数规律或论文报告的整体收益。固定组未调优，较大的组间差值需结合其过拟合理解。')
section('产物清单（相对项目根目录）')
table([['产物','路径 / 用途'],['完整执行日志','slurm-20413.out'],['原始结果与执行记录','reproduction/outputs/results.json；slurm_jobs.json'],['每次训练元信息与逐 token 评分','reproduction/outputs/{fixed,transfer}/runs/'],['分析与审计','reproduction/outputs/analysis/analysis.json；score_audit.json'],['曲线与汇总 CSV','analysis/summary.csv；training_curves.csv；snapshot_curves.csv；ensemble_curves.csv'],['数据溯源与环境','outputs/data_manifest.json；source_manifest.json；environment.txt'],['重现脚本','reproduction/run.py；audit_scores.py；analyze.py；build_report.py']], [WIDTH*.31,WIDTH*.69],small=True)
p('未保存模型权重 checkpoint。当前产物支持重新评分、核验和画图，不能用于续训或文本生成。原始作者代码位于 upstream/，固定 commit：43e3588795c96b161909f09e56b87316f1579770。','small')
section('原始资料')
p(link('https://arxiv.org/pdf/2610.37842','论文 PDF：arXiv:2610.37842')+'<br/>'+link('https://github.com/qlabs-eng/data-constrained-scaling','作者代码：qlabs-eng/data-constrained-scaling'),'small')

# 6: full snapshot tables.
newpage();title('附录 / 全部已保存快照的 loss')
p('以下数值来自四次训练的 args.json，按 4 位小数展示。列名中的 0 / 1 为随机 seed；快照始于第 9 轮，间隔 20 optimizer steps。这里列出的都是单个快照的分数，不是 ensemble。','small')
for split,label in [('val','Validation NLL'),('calib','Calibration NLL')]:
    section(label+'（nats）')
    rows=[['Epoch','固定 / 0','固定 / 1','迁移 / 0','迁移 / 1']]
    for i in range(8):
        rows.append([9+i]+[f4(infos[(a,s)]['snapshots'][i][f'{split}_loss']) for a in ('fixed','transfer') for s in (0,1)])
    table(rows,[WIDTH*.16]+[WIDTH*.21]*4)
section('指标口径与复查')
p('NLL 是目标 token 负对数概率的平均，单位 nats；PPL=exp(NLL)。两个 seed 的平均 NLL 对应 PPL 的几何均值。概率 ensemble 的 NLL 为 -mean(log(sum_m w_m * p_m))；权重非负且和为 1。')
p('详细逐 epoch 训练值见 training_curves.csv，完整逐 token 数据见各 run 的 val_nll.f16 / calib_nll.f16。图表已另存 PNG 与 PDF：overview、learning_curves、ensemble_comparison、ensemble_trajectory，均位于 reproduction/outputs/analysis/。','small')

PDF=DEST/'small_scale_reproduction_report_zh.pdf'
def decorate(canvas,doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor('#D6E1EA'));canvas.setLineWidth(.5)
    canvas.line(44,H-37,W-44,H-37)
    canvas.setFont('CN',8);canvas.setFillColor(GRAY)
    canvas.drawString(44,H-28,'2610.37842 / 数据受限训练 · 小规模复现')
    canvas.drawString(44,26,'实验结果报告 · 2026-11-07')
    canvas.drawRightString(W-44,26,f'{doc.page} / 6')
    canvas.restoreState()
doc=SimpleDocTemplate(str(PDF),pagesize=A4,rightMargin=44,leftMargin=44,topMargin=54,bottomMargin=44,
    title='10M tokens / 30M model / 四次训练：论文小规模复现报告',author='Codex',
    subject='Slurm H100 execution, hyperparameter transfer, probability ensembling, results and limitations')
doc.build(story,onFirstPage=decorate,onLaterPages=decorate)
print(PDF)
