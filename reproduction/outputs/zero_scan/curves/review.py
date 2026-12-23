import csv,json,base64
from pathlib import Path
d=Path(__file__).resolve().parent
names=['keep','once162','once177','once11','twice']
ids=['不置零','(162, 1)','(177, 1)','(162, 11)','(162, 11) + (194, 11)']
colors=['#707d91','#9655bc','#d35b12','#198564','#006eae']
rows=list(csv.DictReader((d/'checkpoint.csv').open()))
a={k:json.loads((d/'verified'/(k+'.json')).read_text()) for k in names}
dif=[v['val']-w['val'] for v,w in zip(a['twice'],a['once11'])]
assert len(rows)==226 and len(dif)==66
html="""<!DOCTYPE html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Muon β 置零 · 验证曲线</title>
<style>body{background:#f5f7fb;color:#192d44;max-width:1060px;margin:32px auto;padding:0 15px;font:16px/1.7 system-ui,sans-serif;font-variant-numeric:tabular-nums}article,section{padding:20px;background:white;margin:18px 0;border-radius:10px}img{width:100%;height:auto}table{border-collapse:collapse;text-align:right;width:100%}td,th{padding:8px;border-bottom:1px solid #dde5ef}td:first-child,th:first-child{text-align:left}h1,h2{line-height:1.3;margin:.4em 0}input{width:96%;accent-color:#006eae}span{white-space:nowrap}section{overflow-x:auto}</style>
<h1>单次与双次 Muon β 置零的验证曲线</h1>
<p>FineWeb 10M · D9 · seed 0 · 约 10¹⁸ 训练 FLOPs · NLL 越低越好。括号内为轮号和轮内更新号，各从 1 开始。每个位置只置零一步。</p>
<article><h2>第二次置零后，单体先恢复，集成随后反超</h2>
绿色和蓝色两组都在第 162 轮第 11 步置零。蓝色组在第 194 轮第 11 步再置零一次。当轮的单体 NLL 升至 4.82523395，第 202 轮重新低于绿色组。按当时已有的快照重新校准，蓝色组从第 213 轮起保持集成优势。最终 NLL 低 0.001955。两组共享第 161 轮断点，第 193 轮蓝色组的集成已低 0.000372，差异还包括训练数值波动。</article>
<section><h2>查看第 <span id="ep">226</span> 轮</h2><input aria-label="轮号" id="slider" type="range" min="161" max="226" value="226" step="1">
<table><thead><tr><th>置零位置</th><th>单体 NLL</th><th>集成 NLL</th><th>最新快照权重</th><th>ESS</th></tr></thead><tbody id="body"></tbody></table>
<p id="diff"></p>每个截点 t 只使用前 t 个快照。在 2,097,152 个校准 token 上联合拟合非负、和为 1 的概率混合权重，再用 9,998,336 个独立验证 token 评分。最新权重是该截点分配给第 t 个快照的值。</section>"""
for title,file in [('集成验证曲线及两组差值','ensemble'),('所有轮末快照与仅 decay 轮的单体表现','checkpoint'),('首次置零相同的两组与无置零对照','matched')]:
    html+='<article><h2>'+title+'</h2><img alt="'+title+'" src="data:image/png;base64,'+base64.b64encode((d/(file+'.png')).read_bytes()).decode()+'"></article>'
values={i:[[ids[j],colors[j],float(rows[i-1][k]),a[k][i-161]['val'],a[k][i-161]['latest'],a[k][i-161]['ess']] for j,k in enumerate(names)] for i in range(161,227)}
html+='<script>const scores='+json.dumps(values,ensure_ascii=False)+""";
const el=id=>document.getElementById(id);
function draw(){const e=el('slider').value;el('ep').textContent=e;const vs=scores[e];
el('body').innerHTML=vs.map(([n,c,s,a,w,k])=>'<tr><td style="color:'+c+'">'+n+'</td><td>'+s.toFixed(6)+'</td><td>'+a.toFixed(6)+'</td><td>'+(w*100).toFixed(2)+'%</td><td>'+k.toFixed(2)+'</td></tr>').join('');
el('diff').textContent='双次置零减去只在 (162, 11) 置零的集成 NLL 差为 '+(vs[4][3]-vs[3][3]).toFixed(6)+'。';}
el('slider').oninput=draw;draw();</script></html>"""
(d/'validation.html').write_text(html)
print('Max difference after 194:',max(dif[33:]),161+dif.index(max(dif[33:])))
print('Max gap:',max(r['gap'] for k in a for r in a[k]))
