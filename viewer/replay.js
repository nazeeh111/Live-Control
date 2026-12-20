// All calculations run locally. The three decimal display uses integer units
// so that a reader can subtract the two displayed scores and get the gap.
"use strict";
const labels = {clock:"Clock", history:"History", learner:"Learner"};
const actions = ["Keep","Quarter rate","Double rate","Raise entropy","Reset actor Adam"];
const fmt = v => (v/1000).toFixed(3).replace("-","−");
const signed = v => (v>0?"+":"")+fmt(v);
const scaled = x => Math.round(x*1000);
const number = x => x.toLocaleString("en-US");
const gap = m => scaled(m.live[9])-scaled(m.donor[9]);
const deltaClass = x => x>0?"plus":x<0?"minus":"muted";
const different = m => m.a !== m.b;
function nextChanged(rows,tier,current) {
  for(let i=1;i<rows.length;i++){
    const j=(i+current)%rows.length;
    if(different(rows[j].methods[tier])) return j;
  }
  return -1;
}
function summarize(rows,tier,unit) {
  const root=rows[unit], series=root.methods[tier];
  const points=series.live.map((v,i)=>({i, a:series.a[i], b:series.b[i],
    y:scaled(v), z:scaled(series.donor[i]), changed:series.a[i]!==series.b[i]}));
  const all=rows.map(row=>gap(row.methods[tier]));
  const distinct=rows.filter(row=>different(row.methods[tier])).length;
  const avg=Math.round(1000*rows.reduce((s,row)=>{
    const m=row.methods[tier];return s+m.live[9]-m.donor[9];
  },0)/rows.length);
  return {root, series, points, all, distinct, avg, diff:gap(series),
          changes:points.filter(p=>p.changed).length, next:nextChanged(rows,tier,unit)};
}
function tickSize(n) {
  const step=10**Math.floor(Math.log10(Math.max(1,n)));
  return [1,2,2.5,5,10].map(x=>x*step).find(v=>v>=n);
}
function scale(minimum,maximum,hist) {
  const span=Math.max(1,maximum-minimum);
  const step=hist?Math.ceil(tickSize(Math.max(1,maximum/4))):tickSize(Math.max(1,span/4));
  const low=hist?0:Math.floor(minimum/step)*step;
  const high=(Math.floor(maximum/step)+1)*step;
  return {low,high,step};
}
const axisLabel = v => (v/1000).toFixed(4).replace(/0+$/,"").replace(/\.$/,"").replace("-","−");
function svgFrame(w,h,tag,lo,hi,hist) {
  const {low,high,step}=scale(lo,hi,hist);
  const base=h-27, top=12, left=hist?38:55, right=w-12;
  let markup='<svg role="img" aria-label="'+tag+'" viewBox="0 0 '+w+' '+h+'">';
  const y = z => base-(z-low)/(high-low)*(base-top);
  for(let v=low;v<=high;v+=step){
    markup+='<line class="grid" x1="'+left+'" y1="'+y(v)+'" x2="'+right+'" y2="'+y(v)+'"/>';
    markup+='<text x="'+(left-9)+'" y="'+(y(v)+4)+'" text-anchor="end">'+(hist?v:axisLabel(v))+'</text>';
  }
  return {markup,left,right,base,top,y};
}
function lineSvg(w,h,values,focus) {
  const numbers=values.flatMap(p=>[p.y,p.z]);
  const lo=Math.min(...numbers),hi=Math.max(...numbers);
  const pad=Math.max(8,.05*(hi-lo));
  const a=svgFrame(w,h,"Normalized live and reassigned returns by training block",lo-pad,hi+pad,false);
  const stride=(a.right-a.left)/9;
  const x=i=>a.left+i*stride;
  let s=a.markup;
  function curve(col,cls){
    const path=values.map((p,i)=>x(i)+","+a.y(p[col])).join(" ");
    return '<polyline points="'+path+'" class="'+cls+'"/>';
  }
  const coincide=values.every(p=>p.y===p.z);
  s+=curve("y","trace");
  if(!coincide) s+=curve("z","trace comparison");
  s+='<line x1="'+x(focus)+'" x2="'+x(focus)+'" y1="'+a.top+'" y2="'+a.base+'" stroke="#aab4be"/>';
  for(const col of ["z","y"]){
    s+='<circle cx="'+x(focus)+'" cy="'+a.y(values[focus][col])+'" r="4" fill="'+(col==="y"?"#115a8a":"#515e6d")+'" stroke="white" stroke-width="1.4"/>';
  }
  values.forEach((p,i)=>{
    if(w>=420 || i%2===1) s+='<text x="'+x(i)+'" y="'+(h-5)+'" text-anchor="middle">'+(i+1)+'</text>';
    const left=Math.max(0,x(i)-stride/2);
    s+='<rect class="hit" data-block="'+i+'" x="'+left+'" width="'+Math.min(stride,w-left)+'" y="0" height="'+h+'"><title>Block '+(i+1)+' · '+signed(p.y-p.z)+'</title></rect>';
  });
  return s+'</svg>';
}
function bins(all,selected) {
  const width=tickSize(Math.max(1,Math.max(...all.map(Math.abs))/4));
  const idx=v=>Math.floor(v/width+.5)+4;
  const counts=Array(9).fill(0);
  all.forEach(v=>counts[idx(v)]++);
  return {counts,width,active:idx(selected)};
}
function histogramSvg(w,h,all,selected) {
  const {counts,width,active}=bins(all,selected);
  const a=svgFrame(w,h,"Number of recipients by final gap. Highlight marks the selected recipient's bin.",0,Math.max(...counts),true);
  const stride=(a.right-a.left)/9;
  let s=a.markup;
  for(let i=0;i<9;i++){
    const mid=(i-4)*width;
    const x=a.left+stride*i, y=a.y(counts[i]);
    const title=counts[i]+" runs from "+axisLabel(mid-width/2)+" to "+axisLabel(mid+width/2);
    s+='<rect x="'+(x+1)+'" y="'+y+'" width="'+(stride-2)+'" height="'+(a.base-y)+'" fill="'+(i===active?"#115a8a":"#b7c2cd")+'"><title>'+title+'</title></rect>';
    if(i%(w<405?4:2)===0) s+='<text x="'+(x+stride/2)+'" y="'+(h-5)+'" text-anchor="middle">'+axisLabel(mid)+'</text>';
  }
  return s+'</svg>';
}
function tableRows(points,selected,changedOnly) {
  return points.filter(p=>!changedOnly||p.changed).map(p=>{
    const cls=[p.changed?"changed":"",p.i===selected?"chosen":""].join(" ");
    return '<tr data-block="'+p.i+'" class="'+cls+'"><td><button type="button" aria-label="Inspect block '+(p.i+1)+'" aria-pressed="'+(p.i===selected)+'">'+(p.i+1)+'</button></td><td>'+number(2048*(p.i+1))+'</td><td class="act">'+actions[p.a]+'</td><td class="act">'+actions[p.b]+'</td><td>'+fmt(p.y)+'</td><td>'+fmt(p.z)+'</td><td class="'+deltaClass(p.y-p.z)+'">'+signed(p.y-p.z)+'</td></tr>';
  }).join("")||'<tr><td class="empty" colspan="7">All nine choices match. Clear the filter to inspect the full schedules.</td></tr>';
}
function csvText(rows,tier,i,task,recipe){
  const p=rows[i],m=p.methods[tier];
  const result=["task,recipe,tier,recipient,donor,group,block,steps,action,donor_action,live_score,donor_score,live_minus_donor"];
  for(let j=0;j<10;j++) result.push([task,recipe,tier,i,p.donor,p.group,j+1,(j+1)*2048,
    m.a[j],m.b[j],m.live[j],m.donor[j],m.live[j]-m.donor[j]].join(","));
  return result.join("\r\n")+"\r\n";
}
function start() {
  const $=id=>document.getElementById(id);
  const info=JSON.parse($("payload").textContent), data=info.tasks;
  const select=(id,options,initial)=>{
    $(id).replaceChildren(...options.map(([k,v])=>new Option(v,k)));
    $(id).value=initial;
  };
  const names=Object.keys(data);
  const first=names.includes("cart")?"cart":names[0];
  select("task",names.map(n=>[n,data[n].label]),first);
  select("recipe",[["ppo","PPO"],["a2c","A2C"]],"ppo");
  select("tier",[["learner","Learner"],["history","History"],["clock","Clock"]],"learner");
  const n=data[first].recipes.ppo.length;
  if(!n) throw Error("Empty data");
  select("unit",Array.from({length:n},(_,i)=>[i,String(i)]),0);
  const group=()=>data[$("task").value].recipes[$("recipe").value];
  const val=id=>$(id).value;
  const text=(id,value)=>{$(id).textContent=value};
  const size=el=>[Math.max(220,el.clientWidth),Math.max(140,el.clientHeight)];
  let model,focus=9;
  function repaint(){
    const p=model.points[focus];
    $("path").innerHTML=lineSvg(...size($("path")),model.points,focus);
    $("histogram").innerHTML=histogramSvg(...size($("histogram")),model.all,model.diff);
    text("focus","Block "+(focus+1)+" · "+number((focus+1)*2048)+" steps · Live "+fmt(p.y)+" · Donor "+fmt(p.z)+" · Gap "+signed(p.y-p.z));
    text("spread","Live minus donor in normalized units. The blue bin includes this pair. Mean gap across all seeds in this cell "+signed(model.avg)+".");
  }
  function table(){ $("decisions").innerHTML=tableRows(model.points,focus,$("changed").checked); }
  function inspect(i){
    if(!Number.isInteger(i)||i<0||i>=10) return;
    focus=i;repaint();
    for(const tr of $("decisions").querySelectorAll("tr[data-block]")){
      const selected=Number(tr.dataset.block)===focus;
      tr.classList.toggle("chosen",selected);
      tr.querySelector("button").setAttribute("aria-pressed",String(selected));
    }
  }
  function draw(){
    const task=data[val("task")], i=Number(val("unit")), rows=group();
    model=summarize(rows,val("tier"),i);
    focus=9;
    text("edition",info.kind+" · Offline");
    text("subtitle",task.label+" · "+val("recipe").toUpperCase()+" · "+labels[val("tier")]+" · 20,480 training steps");
    text("difference",signed(model.diff)); $("difference").className=deltaClass(model.diff);
    text("liveFinal",fmt(model.points[9].y)); text("donorFinal",fmt(model.points[9].z));
    text("changes",model.changes+" of 9");
    text("count",n+" recipients");
    const donor=model.root.donor;
    const sameCurve=model.points.every(p=>p.y===p.z);
    const clause=model.changes===0?"All decisions match.":("The first different decision is in block "+(1+model.points.findIndex(p=>p.changed))+".");
    text("message","Recipient "+i+" trained with its own schedule and the schedule from run "+donor+". "+clause+" "+model.distinct+" of "+n+" pairs differ."+(sameCurve?" The curves coincide at display precision.":""));
    text("pair","Recipient "+i+" · Donor "+donor+" · Group "+model.root.group+" · Original replay verified");
    text("scale","Scores use (return − low) / (high − low), with low "+task.lo+" and high "+task.hi+". They can fall outside 0–1. Pair differences use displayed values. CSV exports retain unrounded scores and zero-based action codes.");
    text("ids","Recipient seed "+model.root.seed+" · Donor seed "+model.root.other+" · Data reference "+info.version);
    $("forward").disabled=model.next===-1;
    $("forward").title=model.next===-1?"No other schedules differ for this selection":"Find the next recipient with different actions";
    $("prev").disabled=i===0; $("next").disabled=i===n-1;
    table();repaint();
  }
  function go(i){if(i>=0&&i<n){$("unit").value=String(i);draw()}}
  ["task","recipe","tier","unit"].forEach(id=>$(id).addEventListener("change",draw));
  $("prev").onclick=()=>go(Number(val("unit"))-1);
  $("next").onclick=()=>go(Number(val("unit"))+1);
  $("forward").onclick=()=>go(model.next);
  $("changed").onchange=table;
  for(const el of [$("path"),$("decisions")]) el.addEventListener("click",e=>{
    const cell=e.target.closest("[data-block]");
    if(cell) inspect(Number(cell.dataset.block));
  });
  $("export").onclick=()=>{
    const csv=csvText(group(),val("tier"),Number(val("unit")),val("task"),val("recipe"));
    const a=document.createElement("a");
    a.download=[val("task"),val("recipe"),val("tier"),val("unit")].join("-")+".csv";
    a.href=URL.createObjectURL(new Blob([csv],{type:"text/csv"}));
    a.click();setTimeout(()=>URL.revokeObjectURL(a.href),10000);
  };
  draw();
  new ResizeObserver(repaint).observe($("path"));
}
if(typeof document!=="undefined"){
  try{start()}catch(err){
    document.getElementById("message").textContent="The embedded data could not be read. Use the original release file or the published CSV tables.";
    document.getElementById("content").hidden=true;
    document.querySelectorAll("select,button").forEach(x=>x.disabled=true);
    console.error(err);
  }
}
if(typeof module!=="undefined") module.exports={summarize,tableRows,lineSvg,histogramSvg,bins,csvText,scale,fmt,signed};
