function jointViewer(rows){
 if(!rows?.length)return;
 $('joint').hidden=$('jointLink').hidden=false;
 const names={formula:'D12 公式',wd:'D12 仅调 WD',transfer:'D12 迁移',larger:'D13 公式'};
 let chosen,idx=0;const plot=$('jointPlot');
 function point(i){
  idx=Math.max(0,Math.min(chosen.epochs-1,i));
  const role={p:'warmup 前缀',s:'stable',d:'decay'}[chosen.roles[idx]];
  $('jointHover').textContent='第 '+(idx+1)+' 轮 · '+role+(chosen.weights?' · 权重 '+pct(chosen.weights[idx],4)+' · 累计 '+pct(sum(chosen.weights.slice(0,idx+1))):' · 等待全量拟合');
  const marker=$('jMarker');if(marker){const x=48+(plot.clientWidth-60)*(idx+.5)/chosen.epochs;marker.setAttribute('x1',x);marker.setAttribute('x2',x)}
 }
 function draw(){
  const w=plot.clientWidth;if(w<70)return;
  const dx=(w-60)/chosen.epochs,h=chosen.weights?140:0,top=13+h,peak=chosen.weights?Math.max(...chosen.weights):1;
  let s='<svg width="'+w+'" height="'+(top+51)+'">';
  if(h)for(let i=0;i<3;i++){
   const y=top-i*h/2;
   s+='<path d="M48 '+y+'H'+(w-12)+'" stroke="#dfebeb"/><text x="42" y="'+(y+4)+'" text-anchor="end">'+pct(peak*i/2,1)+'</text>'
  }
  [...chosen.roles].forEach((r,i)=>{
   const x=48+dx*i,color={d:green,s:violet,p:'#82929b'}[r],v=h*(chosen.weights?.[i]||0)/peak;
   s+='<rect x="'+x+'" y="'+(top+8)+'" width="'+dx+'" height="9" fill="'+color+'" opacity="0.76"/>';
   if(v>.01)s+='<rect x="'+x+'" y="'+(top-v)+'" width="'+dx*.89+'" height="'+v+'" fill="'+color+'"/>'
  });
  const count=w<600?4:8;
  for(let j=0;j<=count;j++)s+='<text x="'+(48+(w-60)*j/count)+'" text-anchor="middle" y="'+(top+37)+'">'+Math.max(1,Math.round(chosen.epochs*j/count))+'</text>';
  plot.innerHTML=s+'<line id="jMarker" y1="4" y2="'+(top+20)+'" stroke="#173442" stroke-dasharray="3 2"/></svg>';
  point(idx)
 }
 plot.onpointermove=e=>point(Math.floor((e.clientX-plot.getBoundingClientRect().left-48)*chosen.epochs/(plot.clientWidth-60)));
 plot.onkeydown=e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();point(idx+(e.key==='ArrowLeft'?-1:1))}};
 function choose(r){
  chosen=r;idx=r.first-1;
  for(const tr of $('jointRows').children)tr.classList.toggle('feature',tr.dataset.job===r.job);
  $('jointHead').textContent='#'+r.job+' · '+(names[r.stage]?names[r.stage]+' · ':'')+(r.weights?'快照权重与调度':'逐轮调度');
  $('jointExplain').textContent='D'+r.depth+' · 第 '+r.first+' 轮首次 decay · 脚本 peak_lr '+digits(r.peak_lr)+' · 峰值 WD '+digits(r.peak_wd)+(r.mass!=null?' · decay 总权重 '+pct(r.mass):'')+(r.reuse?' · 复用前 '+r.reuse+' 轮':'');
  draw()
 }
 function show(tag){
  const rr=rows.filter(r=>r.label===tag).sort((a,b)=>(a.cal??Infinity)-(b.cal??Infinity));
  for(const b of $('jointTabs').children)b.setAttribute('aria-pressed',b.dataset.id===tag);
  const ready=rr.filter(r=>r.cal!=null),b=ready[0];
  $('jointCount').textContent='完成 '+ready.length+' / '+rr.length;
  $('jointLead').textContent=b?'校准集选出 #'+b.job+'，验证 NLL '+digits(b.val)+(tag==='u10'?'。相对原线性最优 4.302786 的差值为 '+signed(b.val-4.302786170477946)+'，相对中段 stable 为 '+signed(b.val-4.299480652847661):'')+'。':'尚无完整评分。刷新页面可查看各作业最新进度。';
  const triple=tag==='triple',ref=rr.find(r=>r.stage==='formula');
  if(triple){
    $('jointLead').textContent=(b?'校准集暂选 #'+b.job+'（'+names[b.stage]+'），验证 NLL '+digits(b.val)+(ref?.val?'，相对 D12 公式 '+signed(b.val-ref.val):'')+'。':'刷新可查看各组最新进度。')+' 公式用完整精度计算。迁移组沿用 20M / 2×10¹⁸ 获选配方，按新轮数重算峰值。';
    if(ready.length===rr.length)$('jointLead').textContent=$('jointLead').textContent.replace('暂选','选出');
  }
  $('jointDownloads').hidden=location.protocol==='file:'||(triple?!data.tripleCSV:!data.jointCSV);
  Array.from($('jointDownloads').children).forEach((a,i)=>a.href='/starts/'+(triple?'triple':'joint')+'_'+['scores','snapshots','paired'][i]+'.csv');
  $('jointRows').innerHTML=rr.map(r=>'<tr data-job="'+r.job+'"><td><button style="padding:2px 6px">'+r.job+'</button>'+(triple?' '+names[r.stage]:'')+'</td><td>'+[(r.N/1e6).toFixed(2),digits(.08*r.peak_lr),digits(r.peak_wd),r.A.toFixed(triple?5:2),r.y.toFixed(triple?5:2),r.decays,(r.active??'—')+' / '+r.epochs,r.cal?digits(r.cal):'—',r.val?digits(r.val):'—',r.state].join('</td><td>')+'</td></tr>').join('');
  Array.from($('jointRows').children).forEach((tr,i)=>{tr.onclick=()=>choose(rr[i]);tr.style.cursor='pointer'});
  choose(rr[0])
 }
 for(const b of $('jointTabs').children){b.hidden=!rows.some(r=>r.label===b.dataset.id);b.onclick=()=>show(b.dataset.id)}
 const direct=location.hash==='#triple'&&rows.some(r=>r.label==='triple');
 show(direct?'triple':'u10');new ResizeObserver(draw).observe(plot);
 if(direct||location.hash==='#joint')requestAnimationFrame(()=>$('joint').scrollIntoView());
}
jointViewer(data.joint);
