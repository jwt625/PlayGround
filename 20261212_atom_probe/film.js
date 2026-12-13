import {lens} from "./lens.js"
import * as T from 'three'
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js'
import {prep} from './prep.js'
import {sharp} from './sharp.js'
import {instrument} from './instrument.js'
import {generate,palette,names} from './data.js'
import {gis} from './gis.js'
import {apex} from './apex.js'
const g=document.querySelector('canvas').getContext('2d'),r=new T.WebGLRenderer({antialias:true,alpha:true})
g.scale(1.5,1.5)
const fonts=Promise.all(['Playfair','Flourish','Source'].map(f=>document.fonts.load('500 30px '+f)))
let pixelsPerUnit=0
r.shadowMap.enabled=true;r.shadowMap.type=T.PCFShadowMap
r.toneMapping=T.ACESFilmicToneMapping;r.toneMappingExposure=.93
const env=new T.PMREMGenerator(r).fromScene(new RoomEnvironment(),.04).texture
const optical=lens(r)
function setup(init){
 const s=new T.Scene(),c=new T.PerspectiveCamera(35,16/9,.01,500)
 s.environment=env;s.environmentIntensity=.48
 const update=init(s,c)
 return (x,y,w,h,...args)=>{
 const result=update(...args)
 const W=Math.round(w*1.5),H=Math.round(h*1.5)
 if(r.domElement.width!==W||r.domElement.height!==H)r.setSize(W,H,false)
 pixelsPerUnit=h/(2*c.userData.focus*Math.tan(c.fov*Math.PI/360))
 if(result?.gear){
 // Separate focal planes let the lens pick up the hardware on the pullback.
 r.render(result.ground,c);g.drawImage(r.domElement,x,y,w,h)
 if(result.wide>.05){
  result.gear.scale.y=-result.gear.scale.x
  r.render(result.gear,c)
  result.gear.scale.y=result.gear.scale.x
  g.save();g.filter='blur(5px)';g.globalAlpha=.17*result.wide
  g.drawImage(r.domElement,x,y,w,h);g.restore()
 }
 r.render(result.gear,c)
 g.save()
 const blur=1-result.wide
 if(blur>.001)g.filter='blur('+(blur*14)+'px)'
 g.globalAlpha=1-.51*blur
 g.drawImage(r.domElement,x,y,w,h)
 g.restore()
 // Bloom from the laser banks and metal highlights.
 g.save();g.filter='blur(18px)';g.globalAlpha=.21;g.globalCompositeOperation='screen'
 g.drawImage(g.canvas,x,y,w,h);g.restore()
 }
 if([prep,sharp,gis,apex].includes(init))optical(s,c);else r.render(s,c);g.drawImage(r.domElement,x,y,w,h)
 return result
 }}
const nozzle=setup(gis),surface=setup(apex),lift=setup(prep),mill=setup(sharp),scope=setup(instrument)
const fin=generate(),stack=generate(true)
import {stage} from './stage.js'
import {volume} from './volume.js'
const concert=setup(stage(fin,stack))
const device=setup(volume(fin,false)),layers=setup(volume(stack,true))
const blue='#71b3fa',white='#f2f1ec',muted='#c3c2b7',amber='#ffa33f',rule='#585751'
const clamp=x=>Math.min(1,Math.max(0,x)),ease=x=>clamp(x)**2*(3-2*clamp(x))
function text(str,x,y,size=20,color=white,weight=500,font='Source',align='left'){
 g.fillStyle=color;g.font=weight+' '+size+'px "'+font+'",Arial';g.textAlign=align;g.fillText(str,x,y);return g.measureText(str).width
}
function mono(str,x,y,col=muted,size=17,align){
 g.letterSpacing=/^[A-Z /·]+$/.test(str)?'1.6px':'0px'
 text(str,x,y,size,col,550,'Source',align)
 g.letterSpacing='0px'
}
function line(x,y,X,Y,c=rule,w=1){
 g.beginPath();g.moveTo(x,y);g.lineTo(X,Y);g.strokeStyle=c;g.lineWidth=w;g.stroke()
}
function dot(x,y,r,col,ring=false){
 g.beginPath();g.arc(x,y,r,0,Math.PI*2);if(ring){g.strokeStyle=col;g.lineWidth=1.6;g.stroke()}else{g.fillStyle=col;g.fill()}
}
function glow(x,y,k=1){
 let grad=g.createRadialGradient(x,y,0,x,y,31*k);grad.addColorStop(0,'#ffffff');grad.addColorStop(.15,'#59faff');grad.addColorStop(1,'#16c8ff00');dot(x,y,31*k,grad);dot(x,y,4*k,white)
}
const cues=[
 [-6,'Atom probe','tomography','A nozzle supplies the platinum precursor.'],
 [0,'Platinum','cap','Electron beam   ·   20 nm seed layer'],
 [1.15,'Platinum','cap','Ion beam   ·   100 nm overlayer'],
 [3,'Focused ion','milling','Cut three sides, then undercut the wedge.'],
 [7,'Wedge','lift-out','Weld the probe to the wedge before the final cut.'],
 [10,'Transfer to a','microtip',''],
 [13,'Platinum','weld',''],
 [14.4,'Sectioning','','One wedge supplies several tips.'],
 [18,'Annular','milling',''],
 [22,'Tapering','','Smaller rings bring the contact close to the apex.'],
 [26.5,'Surface','cleanup','5 kV ion beam'],
 [28.5,'Needle','apex','40 nm radius'],
 [30,'Field','evaporation','A voltage pulse releases a surface ion.'],
 [33.75,'Local','electrode','The field directs ions through the opening.'],
 [36,'Time of','flight','A pulse starts the clock. The impact stops it.'],
 [40,'Time of','flight','For a given flight path and voltage, higher m/q means a later arrival.'],
 [44,'Mass-to-charge','ratio','The peak position and isotope pattern identify candidate ions.'],
 [48,'From impact to','position','Surface position ≈ detector position ÷ magnification.'],
 [53,'Reconstructing','depth','Depth accumulates in detection order.'],
 [58,'FinFET','reconstruction',''],
 [61,'Inside the','FinFET',''],
 [65,'Two silicon','fins',''],
 [69,'Si / SiGe','multilayer',''],
 [74,'Buried','interfaces',''],
 [77,'Atom probe','tomography','']
]
function scaleBar(length,label){
 const x=1230,y=662
 line(x-length,y,x,y,white,2.4);for(const X of [x-length,x])line(X,y-5,X,y+5,white,1.6)
 text(label,x-length/2,y-13,20,white,500,'Source','center')
}
function captions(t){
 const [,title,accent,caption]=cues.filter(a=>a[0]<=t).at(-1)
 const grad=g.createLinearGradient(0,0,0,720)
 for(const [f,a] of [[0,.98],[.09,.82],[.205,0],[.815,0],[.93,t>=61?.14:t>=48?.55:.9],[1,.97]])grad.addColorStop(f,'rgba(13,13,13,'+a+')')
 g.fillStyle=grad;g.fillRect(0,0,1280,720)
 line(44,26,1236,26,'#b6b4ab',1.7);line(44,31,1236,31,'#8f8d84')
 const size=t<0?52:44
 const w=text(title,44,89,size,white,500,'Playfair')
 if(accent)text(accent,44+w+size*.26,89,size,amber,500,'Flourish')
 if(caption)text(caption,47,668,24,white,450)
 if(t<0){
 g.save();g.globalAlpha=1-ease((t+2.5)/.5)
 text('“Clear Air”  ·  Kevin MacLeod',1234,63,19,white,500,'Source','right')
 text('incompetech.com   ·   CC BY 4.0   ·   excerpt',1234,88,16,muted,450,'Source','right')
 g.restore()
 }
 if(t<36&&!(t<-2&&t>-3.08)){
 const choices=[.0001,.0002,.0005,.001,.002,.005,.01,.02,.05,.1,.2,.5,1,2,5,10,20,50,100,200,500]
 const um=pixelsPerUnit*(t<30?1:t<33.75?1000:.001)
 const n=choices.filter(n=>n*um<=182).at(-1)||.0001
 scaleBar(n*um,n>=1?n+' µm':+(n*1000).toFixed(1)+' nm')
 }
 if(t>=32.16&&t<33.75)text('Slowed ≈ 10¹³×',1233,82,23,white,500,'Source','right')
 if(t>=33.75&&t<36)text('Slowed ≈ 6 billion×',1233,82,23,white,500,'Source','right')
 if(t>=36&&t<48)text('Slowed ≈ 6 million×',1233,82,23,white,500,'Source','right')
 if(t>=61&&t<69)scaleBar(40*500/(700*Math.tan(16*Math.PI/180)),'40 nm')
}
function legend(x,y){
 for(let i=0;i<6;i++){dot(x+i*74,y-6,6,palette[i]);text(names[i],x+12+i*72,y,19)}
}
function chart(events,n,x,y,w,layered){
 const a=events[n-1].counts
 mono('COUNTS  ·  LOG',x,y,blue,15)
 line(x,y+90,x+w,y+90)
 for(let i=0;i<=40;i+=10)mono(i,x+i*w/40,y+110,muted,14,'center')
 for(const [k,m] of [29.5,37,16,28,24,11].entries()){
 if(!a[k])continue
 const X=x+w*m/40,h=Math.log10(1+a[k])*12,col=layered?(k===1?'#529aff':'#50e39b'):palette[k]
 line(X,y+90,X,y+90-h,col,5)
 text(names[k],X+(k===3?-9:k===0?10:0),y+82-h,15,col,600,'Source','center')
 }
 mono('m/q   (Da/e)',x+w,y,muted,15,'right')
}
function detection(t){
 const live=t>=48,second=t>=69,events=second?stack:fin
 const portion=second?clamp((t-69)/6):clamp((t-48)/11)
 const n=1+Math.round((events.length-1)*portion**1.33)
 const tick=Math.floor(t*30+1e-7)/30
 const sample=Math.min(n,1+Math.round((events.length-1)*clamp((tick-(second?69:48))/(second?6:11))**1.33))
 const e=live?events[sample-1]:fin[t<40?3000:t<44?fin.findIndex((e,i)=>i>11000&&e.k===2):18000]
 const phase=t<36?(t-33.75)*1e9/(6e9*e.tof):live?1:(t-36)%4*1e9/(6e6*e.tof)
 const w=live?680:t<36?1280:854,h=live?386:t<36?720:532,x=live?0:t<36?0:0,y=live?103:t<36?0:100
 const projection=scope(x,y,w,h,t,e,phase,w/h)
 const [src,dst,ion,aperture,plate,center,shank]=projection.slice(0,7).map(([a,b])=>[x+a*w,y+b*h])
 if(t<36){
 const [X,Y]=aperture
 line(X,Y,X-104,Y-24,amber);dot(X,Y,3,amber)
 text('Ø 40 µm',X-119,Y-17,23,white,500,'Source','right')
 return
 }
 if(live){
 for(let i=Math.max(0,n-850);i<n;i++){
 const p=events[i],[U,V]=projection[7](p.u,p.v)
 dot(x+w*U,y+h*V,1.3,'#89bfff94')
 }
 }
 if(live&&n<events.length){
 // Synchronized trails for a selection of recent hits. The main marker samples at 30 Hz.
 for(let j=0;j<9;j++){
 const pulse=t*5+j*.618,flight=pulse%1
 const tp=clamp((t-flight/5-(second?69:48))/(second?6:11))
 const q=events[Math.round((events.length-1)*tp**1.33)]
 const [u,v]=projection[7](q.u,q.v)
 const point=f=>[src[0]+(x+w*u-src[0])*f,src[1]+(y+h*v-src[1])*f]
 g.globalAlpha=.45*Math.sin(Math.PI*flight)
 line(...point(Math.max(0,flight-.11)),...point(flight),'#8ebffb',1)
 dot(...point(flight),1.9,white)
 g.globalAlpha=1
 }
 }
 const halo=g.createLinearGradient(...src,...ion)
 halo.addColorStop(0,'#649bde2b');halo.addColorStop(1,'#ffb355ec')
 line(...src,...ion,halo,live?1.2:2)
 if(!live&&phase>0&&phase<1){
 for(let j=1;j<=24;j++){
 const a=j/24
 dot(ion[0]+(src[0]-ion[0])*a*.13,ion[1]+(src[1]-ion[1])*a*.13,3.6*(1-a),'#ffd8a253')
 }}
 glow(...ion,live?.61:.92)
 if(!live){
 const X=884
 line(846,138,846,593)
 mono('FLIGHT TIME',X,169,blue,17)
 text((Math.min(1,phase)*e.tof).toFixed(1)+' ns',X,225,45)
 mono('10 kV   ·   100 mm axial gap',X,263)
 mono('IMPACT   /   X, Y',X,327,blue)
 text(phase<1?'—':(e.u*40).toFixed(1)+', '+(e.v*40).toFixed(1)+' mm',X,367,29)
 mono('MASS PER CHARGE',X,428,blue)
 text('m/q = 2V (t/L)²',X,470,30)
 mono('L = flight path length',X,503,muted,18)
 if(phase>=1){
 const name=t<40?'⁵⁹Co²⁺':t<44?'¹⁶O⁺':'⁷⁴Ge²⁺'
 text(e.mass+' Da/e   →   '+name,X,569,32,amber,600)
 const u=clamp((phase-1)*3)
 g.globalAlpha=1-u;dot(...dst,9+49*u,amber,true);g.globalAlpha=1
 const [sx,sy]=projection[7](e.u,0)
 line(...dst,x+w*sx,y+h*sy,amber);line(x+w*sx,y+h*sy,...center,amber)
 dot(...center,3,white)
 }
 text('Pulse',src[0],src[1]+78,21,white,500,'Source','center')
 const elapsed=(t-36)%4
 if(elapsed<.7){
 g.globalAlpha=1-ease(elapsed/.7);dot(...src,10+elapsed*57,amber,true);glow(...src,.72);g.globalAlpha=1
 }
 line(src[0],src[1]+53,src[0],src[1]+12,amber)
 text('Position-sensitive detector',center[0],613,21,white,500,'Source','center')
 return
 }
 if(t<53){
 mono('ESTIMATED SURFACE POSITION',55,133,blue,16)
 text('x  '+e.x.toFixed(1)+' nm     y  '+e.z.toFixed(1)+' nm',55,165,22)
 mono('M ≈ '+(40*Math.hypot(e.u,e.v)/Math.hypot(e.x,e.z)).toFixed(2)+' million×',55,193,muted,17)
 }else if(t<61){
 mono('ESTIMATED DEPTH',55,133,blue,16)
 text((88+e.y).toFixed(1)+' nm',55,168,26)
 mono('Corrected for surface curvature',55,193,muted,17)
 }
 const render=second?layers:device
 const [a,b]=render(710,111,492,492,n,.58*Math.sin(t*.7),80,1,.09,sample)
 const px=710+492*a,py=111+492*b
 if(n<events.length){
 line(748,py,1165,py,'#89b9f16b')
 line(...dst,px,py,'#91bcfa9a')
 dot(px,py,11,blue,true)
 glow(px,py,.55)
 }
 mono('DETECTED IONS',741,125,blue,17)
 mono(n.toLocaleString('en-US'),1170,125,white,19,'right')
 line(690,125,690,600)
 chart(events,n,63,493,566,second)
 if(second){text('Si',873,649,23,'#50e39b');text('Ge',1012,649,23,'#529aff')}
 else legend(759,638)
 mono('X  '+(40*e.u).toFixed(1)+'    Y  '+(40*e.v).toFixed(1)+' mm       '+e.tof.toFixed(1)+' ns    →    '+names[e.k],62,449,white,20)
}
function compare(t){
 const both=t>=77,cut=80-70*ease((t-61)/2)
 const angle=both?.63*Math.sin((t-77)*1.05):.96*Math.cos((t-61)*1.17)
 device(50,128,500,500,fin.length,angle,80,1)
 const render=both?layers:device
 render(680,128,500,500,fin.length,both?-.67+.74*ease((t-77)/3):angle*.18,both?80:cut,1,.015)
 line(627,134,627,595)
 mono(both?'FinFET':'FULL VOLUME',300,124,blue,18,'center')
 mono(both?'Si / SiGe STACK':Math.round(cut*2)+' nm section',930,124,blue,18,'center')
 legend(94,660)
 if(both){text('Si',853,652,21,'#50e39b');text('Ge',992,652,21,'#529aff')}
 else {
 
 if(t>=63){
 const label=(name,x,y,X,Y,color)=>{line(x,y,X,Y,color);dot(X,Y,3,color);text(name,x-10,y+6,19,white,500,'Source','right')}
 if(t<65){label('Co',812,191,918,202,palette[0]);label('SiGe',812,281,906,275,palette[1])}
 else {label('Si fins',811,370,894,374,white);line(811,370,966,388,white);dot(966,388,3,white);label('Oxide',811,462,862,417,palette[2])}
 }}
}
function draw(time){
 if(time>=85.2){
 const sec=time-85.2
 g.fillStyle='#010004';g.fillRect(0,0,1280,720)
 const {hit}=concert(0,0,1280,720,sec)
 g.save()
 g.globalCompositeOperation='screen';g.filter='blur(19px)';g.globalAlpha=.29+.16*hit
 g.drawImage(r.domElement,0,0,1280,720)
 g.restore()
 if(sec>14.47){g.fillStyle='rgba(0,0,0,'+ease((sec-14.47)/.30)+')';g.fillRect(0,0,1280,720)}
 return
 }
 const t=time<4?time-6:time<9?(time-4)*.6:time-6
 const bg=g.createRadialGradient(600,280,5,600,320,760);bg.addColorStop(0,t<30?'#242b36':'#1f2228');bg.addColorStop(1,'#0d0d0d');g.fillStyle=bg;g.fillRect(0,0,1280,720)
 if(t<0){
 nozzle(0,0,1280,720,time)
 if(time>3.59){g.globalAlpha=ease((time-3.59)/.41);lift(0,0,1280,720,0);g.globalAlpha=1}
 }
 else if(t<18)lift(0,0,1280,720,t)
 else if(t<30)mill(0,0,1280,720,t-18)
 else if(t<33.75){
 const [x,y]=surface(0,0,1280,720,t)
 if(t>31.64){g.globalAlpha=ease((t-31.64)/.5)
 const rad=80,grad=g.createRadialGradient(x,y,0,x,y,rad);grad.addColorStop(0,'#fff3ad9e');grad.addColorStop(.5,'#ffae442c');grad.addColorStop(1,'#eb7b2500')
 dot(x,y,rad,grad)
 if(t>32.24){
 const anchor=Math.max(880,x+85)
 line(x+26,y-30,anchor,y-112,amber);text('Co²⁺',anchor+12,y-103,31,white,600)
 }
 g.globalAlpha=1}
 }
 else if(t<61||t>=69&&t<77)detection(t)
 else compare(t)
 captions(t)
 const fade=ease(time/.5)
 if(fade<1){g.fillStyle='rgba(13,13,13,'+(1-fade)+')';g.fillRect(0,0,1280,720)}
}
const slider=document.querySelector('input'),button=document.querySelector('button')
const audio=document.querySelector('audio')
let raf
function show(){draw(+slider.value);document.querySelector('span').textContent=(+slider.value).toFixed(1)+' / 100 s'}
function tick(){
 if(audio.paused)return
 slider.value=audio.currentTime;show()
 raf=requestAnimationFrame(tick)
}
button.onclick=async()=>{
 if(!audio.paused){audio.pause();return}
 if(+slider.value>=99.999)slider.value=0
 audio.currentTime=+slider.value
 await audio.play()
}
audio.onplaying=()=>{button.textContent='Pause';cancelAnimationFrame(raf);tick()}
audio.onpause=()=>{button.textContent='Play';cancelAnimationFrame(raf)}
audio.onended=()=>{slider.value=99.999;show()}
slider.oninput=()=>{audio.currentTime=+slider.value;show()}
fonts.then(()=>{window.draw=draw;draw(1);document.querySelector('span').textContent='0.0 / 100 s'})
