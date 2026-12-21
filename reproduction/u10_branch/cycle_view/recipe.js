function recipeViewer(m){
 if(!m)return;
 $('recipe').hidden=$('recLink').hidden=false;
 $('recFiles').hidden=location.protocol==='file:';
 const grid=[...new Map(m.cells.map(r=>[r.depth,r])).values()].sort((a,b)=>a.N-b.N);
 const d=$('recD'),n=$('recN'),u=$('recU'),c=$('recC'),pr=$('recPreset');
 for(const r of grid)d.add(new Option('D'+r.depth+' · '+(r.N/1e6).toFixed(2)+'M',r.depth));
 d.add(new Option('输入其他 N','other'));
 pr.add(new Option('当前输入',''));
 m.cells.forEach((r,i)=>pr.add(new Option(r.U/1e6+'M · '+r.C/1e18+'×10¹⁸ · D'+r.depth+' · '+r.n+' 组',i)));
 function render(){
  const custom=d.value==='other';
  $('recCustom').style.display=custom?'grid':'none';$('recCustom').hidden=!custom;
  const U=Math.round(u.value*1e6),C=Math.round(c.value*1e18);
  const match=grid.find(r=>r.depth==d.value),N=custom?Math.round(n.value*1e6):match.N;
  const arch=grid.find(r=>r.N===N);
  let rf=arch?.row_flops;
  if(!arch){
   let j=grid.findIndex(r=>r.N>N);
   if(j<0)j=grid.length-1;
   const b=grid[Math.max(j,1)],a=grid[Math.max(j-1,0)],w=Math.max(0,Math.min(1,(N-a.N)/(b.N-a.N)));
   rf=Math.round(N*((1-w)*a.row_flops/a.N+w*b.row_flops/b.N))
  }
  const rows=Math.floor(C/rf),e=Math.ceil(U/2048),R=Math.floor(rows/e)+(rows%e)*2048/U;
  const known=m.cells.find(r=>r.U===U&&r.C===C&&r.N===N);
  pr.value=known?String(m.cells.indexOf(known)):'';
  if(!u.validity.valid||!c.validity.valid||(custom&&!n.validity.valid)||!(R>1&&N>0&&U>0)){
   $('recBody').replaceChildren();$('recStatus').textContent='参数待调整';$('recNotes').textContent='请检查 U、C、N，预算需足够训练超过一轮。';return
  }
  const t=Math.min(1,Math.max(0,Math.log2(R/120)));
  const [y,A,l,w]=m.coefficients.map(([a,b])=>a+t*b),lr=Math.exp(l),wd=Math.exp(w);
  const base=107.5*U**(-.8702)*N**.3978*R**.66,elr=39530*U**(-1.0141)*N**.2735*R**.1199;
  const cells=(label,r,hot)=>'<tr'+(hot?' class="feature"':'')+'><td>'+[label,...[r.y,r.A].map(z=>z.toFixed(3)),digits(.08*r.peak_lr),digits(r.peak_wd),digits(r.peak_lr),digits(.3*r.peak_lr),digits(.004*r.peak_lr),r.val?digits(r.val):'—'].join('</td><td>')+'</td></tr>';
  $('recStatus').textContent=(arch?'':'约 ')+'R = '+R.toFixed(2)+' 轮';
  $('recBody').innerHTML=cells('拟合起点',{y,A,lr,wd,peak_lr:elr/base*lr,peak_wd:base*wd},false)+(known?cells((known.n===1?'唯一实测':'校准最优')+' #'+known.job,known,known.n>1):'');
  let note=known?(known.n===1?'仅测过一个配置，无法比较优劣。':'同一 U、C、N 下共比较 '+known.n+' 组。'+(known.varied==='y,A'?'其中 LR、WD 固定。':'')):'该组合没有实测结果。';
  if(!arch)note+=' 自定义 N 的 FLOPs 由相邻模型的单位参数开销估计。';
  if(R<73||R>227||N<grid[0].N||N>grid.at(-1).N||U<1e7||U>2e7||C<5e17||C>2e18)note+=' 超出已比较范围，拟合值仅作起点。';
  else if(R>120)note+=' 长训练的 LR 与 WD 趋势主要由一个组合决定。';
  $('recNotes').textContent=note;
 }
 [u,c,n,d].forEach(el=>el.addEventListener('input',render));
 pr.onchange=()=>{if(pr.value==='')return;const r=m.cells[+pr.value];u.value=r.U/1e6;c.value=r.C/1e18;d.value=r.depth;render()};
 $('recFormula').textContent='t = clip(log₂(R / 120), 0, 1)　·　y ≈ 0.344 + 0.028t　·　A ≈ 0.897 − 0.073t　·　主矩阵 LR ≈ 33.8303 U⁻⁰·¹⁴³⁹ N⁻⁰·¹²⁴³ R⁻⁰·⁵⁴⁰¹ exp(0.215t)　·　WD ≈ 90.3986 U⁻⁰·⁸⁷⁰² N⁰·³⁹⁷⁸ R⁰·⁶⁶ exp(−0.351t)。公式中的 U、N 取实际数量。';
 d.value='9';render();
 if(location.hash==='#recipe')requestAnimationFrame(()=>$('recipe').scrollIntoView());
}
recipeViewer(data.recipe);
