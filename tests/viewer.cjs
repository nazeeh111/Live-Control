const {readFileSync}=require("node:fs");
const assert=require("node:assert/strict");
const u=require("../viewer/replay.js");
const html=readFileSync(process.argv[2]||"output/schedules.html","utf8");
assert.equal(html.includes("__JSON_DATA__"),false);
assert.equal(html.includes("<!--SCRIPT-->"),false);
assert(!/<script[^>]+src=|<link[^>]+href=|@import|fetch\(/i.test(html));
assert(html.includes(readFileSync("viewer/replay.js","utf8")));
const payload=JSON.parse(html.match(/<script id="payload" type="application\/json">(.+?)<\/script>/s)[1]);
const ids=[...html.matchAll(/ id="([\w-]+)"/g)].map(r=>r[1]);
assert.equal(ids.length,new Set(ids).size);
const calls=[...html.matchAll(/\$\("([\w-]+)"\)/g)].map(r=>r[1]);
calls.forEach(id=>assert(ids.includes(id),"unknown control "+id));
const flat=new Map();
if(payload.kind==="Held-out diagnostic"){
  const lines=readFileSync("results/replay-pairs.csv","utf8").trimEnd().split("\n");
  assert.equal(lines.length,4609);
  assert.equal(lines.shift().split(",").length,34);
  for(const line of lines) {
    const vals=line.split(",");
    assert.equal(vals.length,34);
    const key=[vals[0],vals[1],vals[2],vals[7]].join("/");
    assert(!flat.has(key));
    flat.set(key,vals);
  }
}
let pairs=0,decisions=0;
for(const [name,task] of Object.entries(payload.tasks)){
 for(const [recipe,group] of Object.entries(task.recipes)){
  const receivers=new Set(group.map(row=>row.donor));
  assert.equal(receivers.size,group.length);
  for(const tier of ["learner","history","clock"]){
   for(let i=0;i<group.length;i++){
    pairs++;
    const d=u.summarize(group,tier,i);
    if(payload.kind==="Held-out diagnostic") {
     const key=[name,recipe,i,tier].join("/");
     const row=flat.get(key);
     assert(row,key);
     flat.delete(key);
     assert.deepEqual(row.slice(3,10),[d.root.seed,String(d.root.group),String(d.root.donor),d.root.other,tier,d.series.a,d.series.b]);
     assert.equal(+row[10],d.changes);
     assert.deepEqual(row.slice(14,24).map(Number),d.series.live);
     assert.deepEqual(row.slice(24).map(Number),d.series.donor);
     assert.equal(+row[11],d.series.live[9]);
     assert.equal(+row[12],d.series.donor[9]);
     assert.equal(+row[13],+row[11]-row[12]);
    }
    assert(d.root.donor!==i&&group[d.root.donor].group===d.root.group);
    assert.equal(d.series.b,group[d.root.donor].methods[tier].a);
    assert.equal(d.diff,d.points[9].y-d.points[9].z);
    if(tier==="clock") assert.equal(d.diff,0);
    const filtered=d.points.filter(p=>p.changed);
    assert.equal(filtered.length,d.changes);
    decisions+=d.points.length;
    const table=u.tableRows(d.points,9,false);
    assert.equal((table.match(/data-block=/g)||[]).length,10);
    const changes=u.tableRows(d.points,9,true);
    assert.equal((changes.match(/data-block=/g)||[]).length,filtered.length);
    const bin=u.bins(d.all,d.diff);
    assert.equal(bin.counts.reduce((a,b)=>a+b,0),group.length);
    assert(bin.counts[bin.active]>=1);
    if(d.next!==-1) {
     assert(d.next!==i);
     const alt=group[d.next].methods[tier];
     assert.notEqual(alt.a,alt.b);
    } else assert(group.every((row,k)=>k===i||row.methods[tier].a===row.methods[tier].b));
    const csv=u.csvText(group,tier,i,name,recipe).trim().split("\r\n");
    assert.equal(csv.length,11);
    csv.slice(1).forEach((line,j)=>{
     const fields=line.split(",");
     assert.equal(fields.length,13);
     assert.equal(+fields[7],2048*(j+1));
     assert.equal(+fields[12],d.series.live[j]-d.series.donor[j]);
    });
    for(const [w,h] of [[504,208],[694,208],[332,184],[256,184]]){
     const curve=u.lineSvg(w,h,d.points,9);
     const hist=u.histogramSvg(w,h,d.all,d.diff);
     assert(!/NaN|undefined|Infinity/.test(curve+hist));
     assert.equal((curve.match(/data-block=/g)||[]).length,10);
     assert.equal((hist.match(/<rect /g)||[]).length,9);
     for(const m of (curve+hist).matchAll(/\b(x1?|y1?|x2|y2|cx|cy|height|width)="([-\d.]+)"/g)){
       assert(Number(m[2])>=0&&Number(m[2])<=(/y|height/.test(m[1])?h:w),m[0]);
     }
    }
   }
  }
 }
}
assert.equal(flat.size,0);
console.log(pairs,"verified replay pairs,",decisions,"block rows. Filters, schedules, CSV and computed SVG coordinates passed.");
