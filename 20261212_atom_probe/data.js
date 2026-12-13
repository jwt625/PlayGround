// Synthetic event stream. Geometry in nm, flight length in m, time in ns.
export const palette=['#4868ff','#ff4c53','#42defa','#d4d9e3','#a6ed54','#b58cff']
export const names=['Co','Ge','O','Si','Ti','B']
const masses=[59,74,16,28,48,11], charges=[2,2,1,1,2,1]
export function generate(layered=false){
 let seed=409
 function rand(){seed=seed*16807%2147483647;return seed/2147483647}
 const events=[],counts=new Uint32Array(6)
 for(let j=0;j<540;j++){
 const d=j/540, radius=(26+29*d)*Math.min(1,Math.sqrt(.003+d*14))
 const n=Math.round(.23*radius*radius)
 for(let i=0;i<n;i++){
 const r=Math.sqrt(rand()),a=rand()*Math.PI*2,u=r*Math.cos(a),v=r*Math.sin(a)
 const x=u*radius,z=v*radius,y=d*170+7*r*r*Math.min(1,d*14)-88
 const h=y+88+2*(rand()-.5),w=Math.abs(x),fin=Math.abs(w-15)
 let k
 if(layered){
 const s=h-.29*w-.14*z
 k=s>41&&s<132&&s%16<6&&rand()<.55?1:3
 }else if(h<28&&w<23&&Math.abs(z)<22)k=0
 else if(h<32&&w<26&&Math.abs(z)<25)k=rand()<.55?4:0
 else if(h<64&&Math.abs(z)<25&&fin+Math.abs(h-46)*.68<21)k=rand()<.04?5:rand()<.54?1:3
 else if((fin<4.3+.037*(h-55)&&h>42)||h>123+.3*fin)k=3
 else k=rand()<.7?2:3
 const mass=masses[k]/charges[k],L=Math.hypot(.1,.04*r)
 const tof=1e9*L*Math.sqrt(mass*1.66054e-27/(2*10000*1.60218e-19))
 counts[k]++
 events.push(reconstruct(u*40,v*40,tof,radius,d,counts))
 }}
 return events
}

// Invert ideal, straight flight with zero timing offset and a known 10 kV bias.
// The evolving field of view and depth calibration come from the synthetic specimen.
function reconstruct(X,Y,tof,radius,d,counts){
 const u=X/40,v=Y/40,L=Math.hypot(.1,X*.001,Y*.001)
 const mass=Math.round(2*2*10000*1.60218e-19*(tof*1e-9/L)**2/1.66054e-27)/2
 const k=masses.findIndex((m,i)=>m/charges[i]===mass)
 const y=d*170+7*(u*u+v*v)*Math.min(1,d*14)-88
 return {u,v,x:u*radius,z:v*radius,y,mass,k,tof,counts:counts.slice()}
}
