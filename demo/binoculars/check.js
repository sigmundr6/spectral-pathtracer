// node check.js : compares the browser tracer with numbers printed by optics_assemble
const fs=require('fs');const O=new Function(fs.readFileSync(__dirname+'/geometry.js','utf8')+fs.readFileSync(__dirname+'/optics.js','utf8').replace(/if \(typeof module[^\n]*/,'')+';return Optics')();
for(const d of ['roof','roof40','porro','p40','rev','rev40','ak','ak40']){
 const L={...O.NONE(),yaw:-2,pitch:1},R={...O.NONE(),yaw:3,pitch:-2},Z={yaw:0,pitch:0};
 const a=O.axis(O.barrel(d,-1,L,Z)),b=O.axis(O.barrel(d,1,R,Z)),h=e=>Math.hypot(...e).toFixed(4);
 let t0=performance.now();const tl=O.collimate(d,-1,L),tr=O.collimate(d,1,R);const ms=performance.now()-t0;
 console.log(d,'minus-x',h(a),'plus-x',h(b),'trims',tl,tr,'after',h(O.axis(O.barrel(d,1,R,tr))),ms.toFixed(1)+' ms');
 for(const s of [-1,1]){const e={...O.NONE(),clock:4};console.log('  clock 4 lean',s,O.lean(O.barrel(d,s,e,Z)).toFixed(3),'axis',O.axis(O.barrel(d,s,e,Z)).map(v=>v.toFixed(2)),'gap',O.roofGap(d,e).toFixed(4))}
 t0=performance.now();const B=O.barrel(d,1,O.NONE(),Z),m=O.fieldMap(B);let w=0;
 for(const g of[0,.5,1.7,2.6])for(const q of[0,1,2.5]){const u=Math.tan(g*O.DEG)*Math.cos(q),v=Math.tan(g*O.DEG)*Math.sin(q),l=Math.hypot(u,v,1),z=25*B.scale,r=O.trace(B,[B.obj[0]+.4-u*z,B.obj[1]+.3-v*z,z],[u/l,v/l,-1/l]),p=m(u,v);w=Math.max(w,Math.hypot(p[0]+r.d[0]/r.d[2],p[1]+r.d[1]/r.d[2]))}
 console.log('  map fit error',(w/O.AM).toFixed(2),'arcmin; edge at 3.12 deg ->',m(Math.tan(3.12*O.DEG),0)[0].toFixed(4),(performance.now()-t0).toFixed(1)+' ms');
}
