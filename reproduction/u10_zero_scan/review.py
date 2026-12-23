"""Equal-size matched replays and offline inspection of snapshot weights."""
from scan import OUT,REF,read,path,atomic_json
from results import table
from collections import defaultdict
import numpy as np
from audit import interval
import csv,math
doc=read(OUT/'results.json')
candidates=doc['rank']
rows={r['trial']:r for r in candidates}
assert set(rows)==set(range(47))
# Each column contains the first scan, a repeat from the original epoch 161 checkpoint,
# then a repeat from trial 1 epoch 160. No weights or predictions are pooled.
groups=[[0,2,33],[3,37,34],[12,38,35],[30,46,45]]
means=[];comparisons={}
def losses(i):
    return np.asarray(read((path(i) if i else REF)/'rows.json'))
for group in groups:
    assert len(set(rows[i]['events'] for i in group))==1
    assert [rows[i]['shared'] for i in group]==[161,161,160]
    summary=dict(events=rows[group[0]]['events'],ids=','.join(map(str,group)))
    for k in ('cal','val','ess','single_val','weighted_single','gain'):
        summary[k]=float(np.mean([rows[j][k] for j in group]))
    vs=[rows[j]['val'] for j in group]
    summary.update(val_min=min(vs),val_max=max(vs),delta_vs_original=summary['val']-rows[0]['val'],delta_vs_reference_mean=summary['val']-(means[0]['val'] if means else summary['val']))
    print('MATCHED',summary['events'],[round(v,7) for v in vs],round(summary['cal'],7),round(summary['val'],7),round(summary['delta_vs_reference_mean'],7))
    means.append(summary)
    if group!=groups[0]:
        for i,j in zip(group,groups[0]):
            d=losses(i)-losses(j)
            comparisons[f'{i}-{j}']=dict(delta=float(d.mean()),ci95=interval(d,32))
table('matched.csv',means)
atomic_json(OUT/'matched.json',dict(groups=means,paired=comparisons))
with (OUT/'epochs.csv').open() as f:
    epochs=defaultdict(list)
    for v in csv.DictReader(f):epochs[int(v['trial'])].append(v)
assert sum(map(len,epochs.values()))==47*226
for i,r in rows.items():
    seq=epochs[i]
    assert len(seq)==226 and [int(t['epoch']) for t in seq]==list(range(1,227))
    assert math.isclose(sum(float(t['weight'])**2 for t in seq),1/r['ess'])
    assert [6+21*(int(t['epoch'])-1)+int(k) for t in seq for k in t['zero_within_epoch'].split('+') if k]==list(map(int,r['steps'].split('+')))
def label(r):
    return ' + '.join(f"{int(e)} 轮第 {int(k)} 步" for e,k in [part.split('.') for part in r['events'].split(' + ')])
def kind(row):
    p=row['purpose']
    if p=='search':return '搜索'
    if p=='original':return '原始'
    if p.startswith('confirm'):return '复核'
    return '复跑'
maxw=max(float(v['weight']) for vs in epochs.values() for v in vs)
def plot(i):
    svg=['<svg viewBox="0 0 452 78" width="100%" role="img" aria-label="快照权重">']
    for n in [97,161,226]:
        svg.append(f'<path d="M{n*2} 1V62" stroke="#cbd6dc"/><text x="{n*2-4}" y="76" text-anchor="end" fill="#687883" font-size="12">{n}</text>')
    for v in epochs[i]:
        n=int(v['epoch']);x=2*n-2
        if v['zero_within_epoch']:
            svg.append(f'<path d="M{x} 0V62" stroke="#df573d" stroke-width="1.6"/>')
        w=float(v['weight'])
        if w<1e-10:continue
        y=60*w/maxw
        col='#126d72' if v['role']=='decay' else '#a1a7b3'
        svg.append(f'<rect x="{x}" y="{62-y:.2f}" width="1.8" height="{y:.2f}" fill="{col}"><title>第 {n} 轮 · {v["role"]} · {w:.3%}</title></rect>')
    return ''.join(svg)+'</svg>'
parts=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>D9 · Muon 单步置零</title><style>
body{max-width:1320px;margin:4% auto;padding:0 20px;color:#183649;font:15px/1.55 system-ui,sans-serif;font-variant-numeric:tabular-nums}h1{font-size:30px;line-height:1.3}h2{margin-top:32px;font-size:21px}p{max-width:1000px;color:#485f70}strong{color:#126d72}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:right;padding:9px 11px;border-bottom:1px solid #e0e8eb;white-space:nowrap}td:first-child,th:first-child{text-align:left}th{background:#12354a;color:white}tr:hover{background:#f1f6fa}tr.sel{background:#e3f5ed}button,select{color:inherit;font:inherit;padding:5px 10px;background:white;border:1px solid #aac0cc;border-radius:6px;cursor:pointer}th button{background:none;border:none;padding:0;color:white}button:hover{text-decoration:underline}td:last-child svg{display:block;min-width:265px}small{color:#617988}label{margin-right:20px;display:inline-block;margin-bottom:12px}a{color:#126d72}
</style><body><small>FineWeb 10M　/　D9　/　seed 0　/　226 轮　/　每条轨迹约 10¹⁸ FLOPs</small>
<h1>Muon 动量置零的时点与集成效果</h1><p>每个标记只对应一次 optimizer.step()。第 1–97 轮 β=0.95，之后 β=0.98。每组只用同一条轨迹的 226 个快照拟合权重。校准和验证 NLL 均越低越好。</p>''']
parts.append('<h2>按校准 NLL 选出的单次与双次方案</h2>')
for r in doc['selected']:
    parts.append(f"<p><strong>{label(r)}</strong>　全局步 {r['steps']}　校准 {r['cal']:.6f}　验证 <b>{r['val']:.6f}</b>　相对原始 {r['delta_orig']:+.6f}</p>")
parts.append('''<h2>同一 seed 的三次对照</h2><p>前两列从原第 161 轮末恢复，第三列从重新训练的第 160 轮末恢复。仅汇总各次 NLL，未混合轨迹。复跑记录只用于核对，未参与位置选择。</p>
<div class="scroll"><table><thead><tr><th>置零位置</th><th>首次验证</th><th>同断点复跑</th><th>另一个前缀</th><th>平均验证</th><th>相对原位置均值</th></tr></thead><tbody>''')
for g,z in zip(groups,means):
    parts.append('<tr><td>'+label(rows[g[0]])+'</td>'+''.join(f"<td>{rows[i]['val']:.6f}</td>" for i in g)+f"<td>{z['val']:.6f}</td><td>{z['delta_vs_reference_mean']:+.6f}</td></tr>")
parts.append('''</tbody></table></div><h2>全部轨迹与快照权重</h2>
<p>绿色行是按校准集选出的位置。ESS=1/Σw² 表示权重分散程度。红线标记置零时点，青色为 decay 快照，灰色为其余快照。所有图使用相同纵轴。点击列名可排序。</p>
<label>置零次数 <select id="cnt"><option value="">全部</option><option>1</option><option>2</option></select></label>
<label>用途 <select id="kind"><option value="">全部</option><option>搜索</option><option>复核</option><option>复跑</option><option>原始</option></select></label>
<div class="scroll"><table id="all"><thead><tr>''')
for n,t in enumerate(['编号','用途','置零位置','校准 NLL','验证 NLL','相对原始','ESS','非零数','校准选单体的验证 NLL','权重随轮次变化']):
    parts.append(f'<th><button type="button" data-i="{n}">{t}</button></th>' if n<9 else f'<th>{t}</th>')
parts.append('</tr></thead><tbody>')
for r in candidates:
    i=r['trial']
    cl='sel' if r in doc['selected'] else ''
    parts.append(f'''<tr class="{cl}" data-c="{r['count']}" data-k="{kind(r)}"><td>{i:02d}</td><td>{kind(r)}</td><td title="全局步 {r['steps']}">{label(r)}</td>
<td>{r['cal']:.6f}</td><td>{r['val']:.6f}</td><td>{r['delta_orig']:+.6f}</td><td>{r['ess']:.2f}</td><td>{r['active']}</td><td>{r['single_val']:.6f}</td><td>{plot(i)}</td></tr>''')
parts.append('''</tbody></table></div><p><a href="scores.csv">汇总 CSV</a>　<a href="epochs.csv">逐轮 CSV</a>　<a href="matched.csv">复核 CSV</a>　<a href="README.md">实验说明</a></p>
<script>
const table=document.querySelector('#all tbody'),rows=[...table.rows],cnt=document.querySelector('#cnt'),kind=document.querySelector('#kind');
function filterRows(){for(const r of rows)r.hidden=Boolean((cnt.value&&r.dataset.c!==cnt.value)||(kind.value&&r.dataset.k!==kind.value))}
cnt.onchange=kind.onchange=filterRows;
let last=-1,sign=1;
for(const b of document.querySelectorAll('button'))b.onclick=()=>{const i=Number(b.dataset.i);sign=i===last?-sign:1;last=i;
rows.sort((a,b)=>{let x=a.cells[i].textContent,y=b.cells[i].textContent;return sign*(i===1||i===2?x.localeCompare(y,'zh',{numeric:true}):Number(x)-Number(y))});table.append(...rows)};
</script></body></html>''')
(OUT/'review.html').write_text(''.join(parts))
