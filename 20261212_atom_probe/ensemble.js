// Stage-scale models. All rotations use local pivots, so the vacuum fittings,
// bellows and cables stay attached when the three assemblies move.
import * as T from 'three'
import {RoundedBoxGeometry} from 'three/addons/geometries/RoundedBoxGeometry.js'
const {sin,cos,PI}=Math, TAU=2*PI
const v=(...p)=>new T.Vector3(...p)
function group(parent,x=0,y=0,z=0){
 const o=new T.Group();o.position.set(x,y,z);parent.add(o);return o
}
function part(p,g,m,x=0,y=0,z=0){
 const o=new T.Mesh(g,m);o.position.set(x,y,z);p.add(o);return o
}
const metal=(color,m=.82,r=.24)=>new T.MeshStandardMaterial({color,metalness:m,roughness:r})
const steel=metal(0xa5acba),dark=metal(0x262b39,.7,.34),chrome=metal(0xeaeaf0,.94,.15)
const brass=metal(0xffb454,.84,.22),ceramic=metal(0xe3e1db,.19,.27),black=metal(0x0a0d16,.2,.44)
const silicon=metal(0x798ea2,.62,.34)
function cylinder(p,r,h,y,m,top=r,n=56){return part(p,new T.CylinderGeometry(top,r,h,n),m,0,y)}
function ring(p,r,y,m,t=1){
 const o=part(p,new T.TorusGeometry(r,t,8,72),m,0,y);o.rotation.x=PI/2;return o
}
function turned(p,profile,m){
 const o=part(p,new T.LatheGeometry(profile.map(a=>new T.Vector2(...a)),96),m)
 return o
}
function screws(parent,radius,height,n=16,scale=1){
 const bolt=new T.InstancedMesh(new T.CylinderGeometry(scale,scale,scale,6),dark,n)
 for(let i=0;i<n;i++){
  const a=TAU*i/n
  bolt.setMatrixAt(i,new T.Matrix4().makeTranslation(radius*sin(a),height,radius*cos(a)))
 }
 parent.add(bolt)
}
function hose(p,coords,r,m){
 const path=new T.CatmullRomCurve3(coords.map(a=>v(...a)))
 part(p,new T.TubeGeometry(path,40,r,10,false),m)
}
function port(p,x,y,z,r,yaw=0){
 const a=group(p,x,y,z);a.rotation.order='YXZ';a.rotation.set(PI/2,yaw,0)
 cylinder(a,r*.78,21,5,steel);cylinder(a,r,7,17,chrome)
 ring(a,r*.69,21,brass,1.4);screws(a,r*.846,21,14,1.8)
 cylinder(a,r*.65,3,21,black)
 return a
}
function foot(parent,w,glow){
 cylinder(parent,w,9,5,dark);cylinder(parent,w*.94,11,15,chrome)
 ring(parent,w*.93,14,glow,1.35);cylinder(parent,w*.94,12,26,steel,w*.78)
 ring(parent,w*.79,32,brass,1.3)
}
// A short chain of vacuum bellows, bending as one joint.
const lift=b=>1-T.MathUtils.smoothstep(b,19,20)+T.MathUtils.smoothstep(b,24,25)
function neck(p,r,h,m,count=8){
 const base=group(p,0,31),joints=[]
 let last=base
 for(let i=0;i<count;i++){
  last=group(last,0,i?h/count:0);joints.push(last)
  cylinder(last,r*.8,h/count+3,h/(2*count),black)
  ring(last,r*.87,h/(2*count),i===3?m:chrome,h/(count*3))
 }
 const mount=group(last,0,h/count)
 return {mount,move({b,lean,kick,rebound},direction){
  for(let i=0;i<count;i++){
   const sway=(.31*direction*lean+.08*cos(PI*b/2))/count
   // Hold the base in place and send a synchronized side-to-side wave up the shaft.
   const shimmy=lean*(.5-i/(count-1))*3.7/count
   joints[i].rotation.z=T.MathUtils.lerp(shimmy,sway,lift(b))
   joints[i].rotation.x=.12*direction*rebound/count
   if(i)joints[i].position.y=h/count*(1-.24*kick+.14*rebound)
  }
 }}
}
function microscope(parent,glow){
 const base=group(parent,-325,0,-78)
 const box=(p,x,y,z,w,h,d,r,m)=>part(p,new RoundedBoxGeometry(w,h,d,3,r),m,x,y,z)
 const band=(p,y,r,h,m)=>cylinder(p,r,h,y,m)
 function tube(p,start,end,r,m){
  const a=v(...start),b=v(...end),mid=a.clone().lerp(b,.5)
  const o=cylinder(p,r,a.distanceTo(b),0,m)
  o.position.copy(mid);o.quaternion.setFromUnitVectors(v(0,1,0),b.sub(a).normalize());return o
 }
 function mount(p,x,y,z,r){
  const f=group(p,x,y,z)
  band(f,0,r,6,steel);ring(f,4,r*.91,chrome,1.35);screws(f,r*.82,3.3,12,1.9)
  return f
 }
 foot(base,89,glow)
 const swivel=neck(base,51,46,glow,7),body=swivel.mount
 // Section through a faceted vacuum chamber. Keep the sample exposed from the front.
 cylinder(body,82,22,7,dark,91,12)
 cylinder(body,91,7,21,steel,91,12)
 cylinder(body,91,4,26,black,91,12)
 const backing=metal(0x182137,.46,.39)
 backing.side=T.DoubleSide
 part(body,new T.CylinderGeometry(85,85,115,16,1,true,Math.PI*.5,PI),backing,0,82)
 for(let j=0;j<7;j++)box(body,0,46+10*j,-73,78,4,5,1,dark)
 for(const side of [-1,1]){
  box(body,side*76,81,-10,19,113,41,5,steel)
  box(body,side*77,81,11,9,104,3,1,dark)
  port(body,side*81,60,-6,24,side*PI*.5)
  for(let j=0;j<4;j++)part(body,new T.SphereGeometry(1.8,8,6),brass,side*77,39+27*j,14)
 }
 for(let j=0;j<5;j++)ring(body,81-j*.35,5+3*j,j===3?glow:chrome,1.1)
 // XY specimen stage, patterned die and copper hold-downs.
 band(body,33,55,11,dark);band(body,40,56,5,chrome)
 const wafer=group(body,0,45,7)
 wafer.rotation.x=.255
 band(wafer,0,54,5,steel);band(wafer,3.7,49,3,metal(0x27294f,.65,.24))
 ring(wafer,50,4,brass,.95)
 const dieMaterial=metal(0x4a7696,.47,.32)
 const dies=[]
 for(let i=-5;i<=5;i++)for(let j=-5;j<=5;j++)if(i*i+j*j<=27)dies.push([8*i,5.45,j*8])
 const tiles=new T.InstancedMesh(new T.BoxGeometry(7.35,.52,7.35),dieMaterial,dies.length)
 dies.forEach((a,i)=>{tiles.setMatrixAt(i,new T.Matrix4().makeTranslation(...a));tiles.setColorAt(i,new T.Color(i%5?0x9196de:0xfcb354))});wafer.add(tiles)
 for(const side of [-1,1])box(wafer,side*43,6,0,11,2,19,1,brass)
 // Electron objective and oblique FIB nose converge on the die.
 const bridge=group(body,0,136,-6)
 cylinder(bridge,90,10,0,steel,84,12);cylinder(bridge,82,8,9,ceramic,73,12)
 band(bridge,15,61,6,dark);ring(bridge,62,15,glow,1)
 for(let i=-3;i<=3;i++){
  const a=i*.34
  part(bridge,new T.SphereGeometry(2,8,6),dark,85*sin(a),0,85*cos(a))
 }
 const pivot=group(body,0,51,8)
 function nose(p){
  cylinder(p,7,17,43,chrome,19)
  band(p,54,19,6,brass);band(p,60,23,7,steel)
  cylinder(p,23,26,76,dark,27)
  for(let j=0;j<4;j++)ring(p,24+j*.65,66+j*5,j===0?glow:chrome,1.1)
 }
 const vertical=group(pivot)
 nose(vertical)
 mount(vertical,0,103,0,45)
 band(vertical,119,34,28,steel)
 band(vertical,133,38,7,black)
 band(vertical,160,33,48,ceramic)
 for(let j=0;j<6;j++)ring(vertical,33,143+j*5,steel,1.05)
 band(vertical,189,35,11,dark);ring(vertical,35,189,glow,1.6)
 cylinder(vertical,31,36,211,steel,26)
 mount(vertical,0,231,0,32)
 band(vertical,245,26,24,ceramic)
 band(vertical,260,29,7,steel)
 band(vertical,270,21,12,dark)
 band(vertical,279,15,7,brass)
 // Deflector housings, feedthroughs, cooling loops and HV hookup.
 port(vertical,18,210,14,12,.55)
 for(let i=0;i<3;i++){
  const x=23+6*i
  hose(vertical,[[10+i*4,275,-8],[x+25,295,-10],[x+39,237,-6],[x+32,162,-9],[x+10,119,-11]],2.5,i===1?brass:black)
 }
 const ion=group(pivot)
 nose(ion);mount(ion,0,89,0,33)
 cylinder(ion,26,27,105,steel,31)
 band(ion,127,34,18,ceramic)
 mount(ion,0,141,0,38)
 band(ion,175,29,62,dark)
 for(let j=0;j<10;j++)ring(ion,30,149+j*5.4,j===5?glow:steel,1.9)
 cylinder(ion,34,24,215,steel,26)
 band(ion,232,30,9,brass);band(ion,249,26,26,ceramic);band(ion,265,28,9,dark)
 ring(ion,28,265,glow,1.1);band(ion,274,18,11,chrome)
 hose(ion,[[20,244,0],[52,216,4],[54,141,-9],[25,102,-11]],3.1,black)
 hose(ion,[[-19,225,4],[-39,204,0],[-42,137,0],[-24,114,0]],2.1,brass)
 // Two externally driven tool slides with independent gimbals and linear motion.
 const probe=group(pivot),gis=group(pivot)
 function feed(p,gas){
  const carriage=group(p)
  mount(carriage,0,98,0,21)
  band(carriage,121,15,41,black)
  for(let j=0;j<7;j++)ring(carriage,15,105+j*5,steel,1.65)
  band(carriage,151,18,21,chrome)
  band(carriage,167,15,10,brass)
  band(carriage,181,12,18,dark)
  ring(carriage,12,181,glow,1.4)
  cylinder(carriage,gas?4:1.2,66,62,chrome,10)
  if(gas){
   cylinder(carriage,4,16,22,steel,4)
   ring(carriage,4,14,brass,.9)
  }else box(carriage,0,29,0,14,3,6,1,brass)
  hose(carriage,[[2,186,0],[4,207,22],[9,166,41],[9,112,26],[0,104,16]],2,black)
  return carriage
 }
 const slide=feed(probe,false),capillary=feed(gis,true)
 // Local beam glow follows the objective axes through the chamber.
 const rays=[]
 for(const [parent,color] of [[vertical,0x9587ff],[ion,0x4bffff]]){
  for(const rad of [.61,2.3,4.5]){
   const m=new T.MeshBasicMaterial({color,transparent:true,opacity:.65/rad,depthWrite:false,blending:T.AdditiveBlending,toneMapped:false})
   cylinder(parent,rad,35,17.5,m,rad*.81)
   rays.push([m,rad])
  }
 }
 const source=new T.PointLight(0x4cdfff,1200,52)
 source.position.y=6;pivot.add(source)
 part(pivot,new T.SphereGeometry(2.2,12,12),glow)
 return timing=>{
  const {b,lean,kick,rebound,hit}=timing
  swivel.move(timing,1)
  body.rotation.y=.25*cos(PI*b*.5)
  ion.rotation.z=.92+.083*lean
  vertical.rotation.z=.04*lean
  probe.rotation.z=-1.14-.185*lean
  probe.rotation.x=.38
  gis.rotation.z=1.33+.107*lean;gis.rotation.x=.58
  slide.position.y=7*lean
  capillary.position.y=9*lean
  wafer.rotation.y=.21*lean
  base.position.y=24*lift(b)*rebound
  base.rotation.y=.07+.1*cos(b*PI/2)
  for(const [m,rad] of rays)m.opacity=(.32+.38*hit)/rad
  source.intensity=700+1350*hit
 }
}
function detector(parent,glow){
 const base=group(parent,345,0,-80)
 foot(base,77,glow)
 const pivot=neck(base,37,109,glow,10),head=pivot.mount
 const disk=group(head,0,71,0)
 disk.rotation.x=PI/2
 // Stacked readout plates, ceramic separator, bolt ring and active area.
 for(const [r,h,y,m] of [[72,29,-33,dark],[87,14,-15,steel],[84,14,-2,ceramic],[89,15,11,chrome],[81,5,19,black]]){
  cylinder(disk,r,h,y,m)
 }
 ring(disk,85,-19,brass,2);ring(disk,84,0,glow,2)
 ring(disk,78,21,brass,1.7);screws(disk,84,19,28,3.1)
 const face=group(disk,0,22)
 const dots=[],colors=[]
 for(let j=-34;j<=34;j++)for(let i=-32;i<=32;i++){
  const x=(i+.5*(j%2))*2.6,z=j*2.25
  if(x*x+z*z>76*76)continue
  dots.push(x,0,z);colors.push(.16,.32,.48)
 }
 const grid=new T.BufferGeometry()
 grid.setAttribute('position',new T.Float32BufferAttribute(dots,3))
 grid.setAttribute('color',new T.Float32BufferAttribute(colors,3))
 const panel=new T.Points(grid,new T.PointsMaterial({size:11,vertexColors:true,toneMapped:false}));face.add(panel)
 const coords=grid.attributes.position
 // Local electrode on an independently swivelling side mount.
 const horn=group(head,-68,24,-16)
 cylinder(horn,15,68,26,dark);ring(horn,16,42,glow,2)
 const cone=group(horn,0,61)
 turned(cone,[[9,40],[11,40],[41,2],[42,0],[40,0],[9,37],[9,40]],chrome)
 ring(cone,10,40,brass,1.7);ring(cone,41,2,steel,3)
 hose(disk,[[63,-24,-7],[109,-44,5],[122,-11,58],[97,-30,104],[43,-24,55]],5,black)
 hose(disk,[[73,-18,-7],[119,-28,1],[132,0,58],[103,-15,110],[54,-21,49]],2.3,brass)
 return timing=>{
  const {b,lean,rebound}=timing
  pivot.move(timing,-1)
  head.rotation.y=-.17+.51*cos(PI*b*.5)
  head.rotation.z=.21*lean
  disk.rotation.y=b*PI/4;disk.rotation.x=PI/2+.21*lean
  horn.rotation.z=1.18+.38*lean;cone.rotation.x=1.3+.29*lean
  base.position.y=27*lift(b)*rebound
  for(let i=0;i<coords.count;i++){
   const x=coords.getX(i),z=coords.getZ(i)
   const d=Math.hypot(x-33*cos(b*PI),z-35*sin(b*PI))
   const wave=24*cos(x*.058+b*PI)+10*sin(x*.17-b*PI)
   const k=.02+1.55*Math.exp(-d*d/132)+.69*Math.exp(-((d-63*(b%1))**2)/14)+1.3*Math.exp(-((z-wave)**2)/17)
   grid.attributes.color.setXYZ(i,k*(glow.color.r+.035),k*(glow.color.g+.05),k*(glow.color.b+.15))
  }
  grid.attributes.color.needsUpdate=true
 }
}
function microtip(parent,glow){
 const base=group(parent,0,0,-143)
 foot(base,64,glow)
 const swivel=neck(base,37,47,glow,6)
 const post=swivel.mount
 cylinder(post,46,56,25,silicon,33)
 cylinder(post,34,4,54,chrome)
 ring(post,43,11,glow,1.6)
 // Two welds around the needle, then the layers exposed during sharpening.
 for(const side of [-1,1])for(let i=-4;i<=4;i++){
  const bead=part(post,new T.SphereGeometry(1,18,12),brass,i*4.8,55,side*14)
  bead.scale.set(4.7,17+2*cos(i*2),9)
 }
 const tip=group(post,0,55)
 turned(tip,[[0,0],[27,0],[25,28],[12,142],[9,164],[0,164]],silicon)
 cylinder(tip,9.2,13,170,dark,8);ring(tip,9,164,chrome,1)
 cylinder(tip,8,13,183,brass,6.6)
 part(tip,new T.SphereGeometry(6.6,28,16),chrome,0,189.5)
 ring(tip,8,176,glow,1.1)
 return timing=>{
  const {b,lean,rebound}=timing
  swivel.move(timing,1)
  post.rotation.y=1.33*cos(b*PI*.5)+2*PI*T.MathUtils.smoothstep(b,22,24)
  tip.rotation.z=.14*lean
  base.position.y=32*lift(b)*rebound
 }
}
export function ensemble(scene,u){
 const instruments=group(scene)
 const strips=[0,1,2].map(()=>new T.MeshBasicMaterial({toneMapped:false}))
 const pose=[microscope(instruments,strips[0]),detector(instruments,strips[1]),microtip(instruments,strips[2])]
 const lights=[]
 for(const [x,y,z,intensity] of [[-.5,1,.45,2.4],[-1,.2,.25,5],[1,.34,.03,5],[.1,.45,-.8,5]]){
  const l=new T.DirectionalLight(0xffffff,intensity)
  l.position.set(x,y,z);scene.add(l);lights.push(l)
 }
 return timing=>{
  const colors=[u.leftLight.value,u.rightLight.value]
  for(let i=0;i<3;i++){
   pose[i](timing)
   strips[i].color.copy(colors[i%2]).lerp(new T.Color(0xffffff),.25+.3*u.hit.value)
   lights[i+1].color.copy(colors[i%2])
   lights[i+1].intensity=5+3*u.hit.value
   lights[i+1].position.y=.23+.46*cos(timing.b*PI/2+i*PI/2)
  }
 }
}
