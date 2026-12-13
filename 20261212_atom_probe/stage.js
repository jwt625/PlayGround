// 130 bpm, 8 bars. Re-use each detected ion as a lit vertex.
import * as T from 'three'
import {rhythm,smooth} from './rhythm.js'
import {ensemble} from './ensemble.js'
import {palette} from './data.js'
const tau=2*Math.PI, {sin,cos,exp}=Math
const noise=`
float hash(vec2 p){ vec3 q=fract(p.xyx*vec3(.1031,.103,.0973)); q+=dot(q,q.yzx+33.33);return fract((q.x+q.y)*q.z); }
float valueNoise(vec2 p){
 vec2 i=floor(p),f=fract(p); f=f*f*(3.-2.*f);
 return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+1.),f.x),f.y);
}
float fog(vec2 p){
 float m=0.,a=.53;
 for(int j=0;j<5;j++){
 m+=a*valueNoise(p);p=mat2(1.56,-1.28,1.28,1.56)*p+vec2(4.1,5.);a*=.51;
 }return m;
}
uniform float beat,hit,wide,lean,rebound,kick;
uniform vec3 leftLight,rightLight;
`
const vert=`varying vec3 pos;
 void main(){vec4 p=modelMatrix*vec4(position,1.);pos=p.xyz;gl_Position=projectionMatrix*viewMatrix*p;}`
const sky=`
 varying vec3 pos;
 uniform float floorMode;
 vec3 fan(vec2 p,float side,vec3 color,float height,float w){
 vec2 d=(p-vec2(side*w,height))*vec2(-side,sign(80.-height));
 float r=length(d);
 float a=atan(d.x,d.y)-.49-.36*cos(beat*1.5707963)*sign(80.-height)-.11*side*lean;
 float spacing=.093+.034*lean*side+.018*hit;
 float line=(fract(a/spacing+.5)-.5)*spacing*r;
 float env=(1.-smoothstep(3.3,4.,abs(a)/spacing))*(1.-smoothstep(350.,730.,r));
 float glow=1.1/(1.+line*line*.27)+.19/(1.+line*line*.011);
 return color*env*(glow+.08)+color*250./(90.+r*r);
 }
 vec3 bank(vec2 p,vec3 color){
 float light=0.;
 vec2 local=vec2(mod(p.x+12.,24.)-12.,p.y);
 float radius=length(local);
 float intensity=.16+.84*pow(.5+.5*cos(floor((p.x+12.)/24.)*.66-beat*3.14159265),2.);
 light+=intensity*(1.-smoothstep(3.,5.,radius)+65./(26.+radius*radius));
 return color*light;
 }
 void main(){
 vec2 p=pos.xy;float floorMask=1.;
 if(floorMode>0.){
 vec3 dir=pos-cameraPosition;vec3 mirror=pos+dir*((-245.-pos.z)/dir.z);
 p=mirror.xy*vec2(1.,-1.);
 p.y+=26.*(valueNoise(pos.xz*vec2(.03,.46))-.5);
 p.x+=8.*(valueNoise(pos.xz*vec2(.1,1.3))-.5);
 floorMask=.22;
 }
 p/=1.+4.25*wide;
 vec2 uv=p/116.;
 float turbulence=fog(uv*1.6+vec2(.12*beat,-.21*beat));
 float mist=fog(uv*2.+vec2(turbulence*1.6-beat*.06,-beat*.14+turbulence));
 vec3 wash=mix(leftLight,rightLight,smoothstep(-220.,220.,p.x+130.*lean));
 vec3 color=(.035+.38*pow(mist,2.5))*wash*(.65+.45*hit);
 vec2 center=p-vec2(0.,117.);
 float radius=length(center);
 float az=atan(center.x,center.y);
 float arc=abs(radius-125.-5.*hit);
 color+=wash*(.13/(1.+arc*arc*.001)+2.5/(1.+arc*arc*.43))*smoothstep(.01,.22,abs(sin(az*12.+1.5707963*beat)));
 vec3 beams=fan(p,1.,rightLight,17.,235.)+fan(p,-1.,leftLight,17.,235.)
 +fan(p,1.,leftLight,314.,362.)+fan(p,-1.,rightLight,314.,362.);
 color+=beams*(.26+mist*1.27)*(.72+.45*hit);
 color+=bank(p-vec2(0,12.),wash)*(.45+hit);
 color+=bank(p-vec2(0,303.),vec3(.56,.64,1.))*(.21+hit*.55);
 color*=floorMask;
 if(floorMode>0.){
 vec2 p=pos.xz;
 vec2 cell=abs(fract(p/52.-.5)-.5);
 color+=.08*wash*(1.-smoothstep(.0,.016,min(cell.x,cell.y)));
 float circle=abs(length(p-vec2(0.,8.))-215.);
 color+=wash*(1.-smoothstep(.1,2.,circle))*.55;
 for(int j=-1;j<=1;j++){
 float k=float(j);
 vec2 origin=vec2(k*335.,-143.+abs(k)*65.)*3.25;
 float centerR=length(p-origin);
 color+=mix(leftLight,rightLight,.5+.5*k)*(.23+hit*.6)/(1.+pow(abs(centerR-289.)*.32,2.));
 }
 for(int i=-1;i<=1;i+=2){
 float a=length(p-vec2((108.+403.*wide)*float(i),390.*wide));float r=abs(a-71.-2.*hit);
 color+=(i<0?leftLight:rightLight)*(.65+hit)*(.09/(1.+pow(abs(r)*.09,2.))+1.9/(1.+r*r*.8));
 }
 }
 gl_FragColor=vec4(1.-exp(-color*1.13),1.);
 }`
const smoke=`varying vec3 pos;
void main(){
 vec2 p=pos.xy/(1.+2.9*wide);float h=p.y;
 float speed=beat*.32;
 float eddy=fog(p*.023-vec2(speed*.31,speed*.55));
 float n=fog(p*vec2(.025,.031)+vec2(eddy*2.1-speed*.68,-speed+eddy*1.9));
 float jets=exp(-pow(abs(abs(p.x)-194.)/37.,2.));
 float f=1.-smoothstep(5.,47.+jets*76.+(eddy-.5)*60.,h);
 vec3 light=mix(leftLight,rightLight,smoothstep(-180.,180.,p.x));
 float alpha=(1.-.43*wide)*f*smoothstep(.19,.82,n)*(.72+.25*hit)*smoothstep(-62.,14.,h);
 gl_FragColor=vec4((light*.63+vec3(.21))*(.5+n)*(.84+.32*hit),alpha);
}`
const danceVert=`
uniform float side, flip;
attribute float id;
varying vec3 tint;
varying float strength;
void main(){
 vec3 p=position;float h=clamp(p.y/177.,0.,1.);
 float phase=beat*3.14159265;
 // Plant on the kick, travel on the upbeat. Alternate mirror and unison.
 float duet=smoothstep(3.,4.,beat)-smoothstep(6.,7.,beat)+smoothstep(11.,12.,beat)-smoothstep(14.,15.,beat);
 float groove=lean*mix(side,1.,duet);
 float spin=smoothstep(6.,8.,beat)+smoothstep(13.5,15.,beat)+smoothstep(26.,28.,beat);
 float angle=side*(spin*6.2831853+.68*cos(phase*.5))+.96*h*groove;
 mat2 rot=mat2(cos(angle),sin(angle),-sin(angle),cos(angle));
 vec2 radial=rot*p.xz;
 float spring=1.-smoothstep(19.,20.,beat)+smoothstep(23.,24.,beat);
 float jump=rebound*spring;
 float sx=1.+.08*kick-.055*jump;
 p.xz=radial*sx;
 p.y*=1.-.126*kick+.041*jump;
 float rad=(.24*groove+.042*side*cos(phase*.5))*(.38+h*.84);
 p.xy=mat2(cos(rad),sin(rad),-sin(rad),cos(rad))*p.xy;
 p.y+=12.+22.*jump;
 p.x+=side*(108.+403.*wide)+13.*groove;
 p.z+=390.*wide+side*14.*cos(phase*.5)+13.*groove*h;
 // Edge ions spray out on accented downbeats and settle back into the map.
 float burst=mod(beat,8.);
 if(beat>=30.5)burst=beat-30.5;
 float seed=fract(sin(id*71.38)*4745.);
 if(seed<.024&&burst<1.5){
  float wave=sin(2.0943951*burst);
  p+=wave*vec3(1.3*radial.x,47.+30.*cos(id*81.),radial.y)*(.25+seed*31.);
 }
 vec3 normal=normalize(vec3(radial.x,12.+40.*smoothstep(.82,1.,h),radial.y));
 vec3 eye=normalize(cameraPosition-p);
 vec3 r=reflect(-eye,normal);
 float edge=pow(1.-abs(dot(normal,eye)),2.);
 float stripe=pow(max(0.,cos(r.x*6.+r.y*4.-beat*3.14159265)),10.);
 float sweep=pow(max(0.,cos(h*10.-beat*3.14159+radial.x*.034)),22.);
 float spec=pow(max(0.,dot(r,normalize(vec3(sin(phase*.5),.7,cos(phase*.5))))),10.);
 vec3 lamp=mix(leftLight,rightLight,smoothstep(-1.,1.,normal.x+lean));
 float glint=pow(max(0.,sin(id*479.+phase)),42.);
 tint=color*color*(.82+hit*.09+.20*wide)+lamp*(.09+stripe*.43+edge*.61+sweep*.51)+vec3(spec*1.25+glint*.34);
 strength=.65+.35*smoothstep(-22.,23.,radial.y);
 if(flip<0.){
  strength*=.37*(1.-.66*wide)*exp(-p.y/64.);
  p.y=-p.y;p.x+=sin(p.y*.83+beat)*1.9;
 }
 vec4 view=viewMatrix*vec4(p,1.);
 gl_Position=projectionMatrix*view;
 gl_PointSize=clamp((1860.+1400.*wide)/(-view.z),1.,8.)*(.82+glint*.5);
}`
const danceFrag=`varying vec3 tint;varying float strength;
void main(){
 vec2 p=gl_PointCoord-.5;
 float d=dot(p,p);if(d>.25)discard;
 float spec=pow(max(0.,1.-7.*dot(p+vec2(.12,.17),p+vec2(.12,.17))),6.);
 gl_FragColor=vec4(tint*(1.14-d*2.)+spec*.17,strength*(1.-smoothstep(.07,.25,d)));
}`
export function stage(fin,stack){
 return (scene,camera)=>{
 const u={lean:{value:0},rebound:{value:0},kick:{value:0},wide:{value:0},beat:{value:0},hit:{value:0},leftLight:{value:new T.Color()},rightLight:{value:new T.Color()}}
 const gear=new T.Scene(),ground=new T.Scene()
 gear.environment=scene.environment;gear.environmentIntensity=.41
 const pose=ensemble(gear,u)
 gear.scale.setScalar(3.25)
 const plane=(w,h,y,z,frag,floor=0,alpha=false)=>{
 const obj=new T.Mesh(new T.PlaneGeometry(w,h),new T.ShaderMaterial({
 uniforms:{...u,floorMode:{value:floor}},vertexShader:vert,fragmentShader:noise+frag,transparent:alpha,depthWrite:!alpha,depthTest:!alpha}))
 obj.position.set(0,y,z);if(floor)obj.rotation.x=-Math.PI/2
 obj.renderOrder=alpha?5:0;(alpha?scene:ground).add(obj)
 }
 plane(13800,6800,0,-245,sky)
 plane(13800,8000,0,3755,sky,1)
 plane(5000,1550,580,104,smoke,0,true)
 for(const side of [-1,1]){
 const geometry=new T.BufferGeometry(),pos=[],rgb=[],ids=[]
 for(const [i,e] of (side<0?fin:stack).entries()){
 pos.push(e.x,88-e.y,e.z)
 const color=new T.Color(side<0?palette[e.k]:e.k===1?'#539bff':'#50e39b')
 color.convertLinearToSRGB().toArray(rgb,rgb.length);ids.push(i/100)
 }
 for(const [key,data,width] of [['position',pos,3],['color',rgb,3],['id',ids,1]])geometry.setAttribute(key,new T.Float32BufferAttribute(data,width))
 for(const flip of [-1,1]){
 const points=new T.Points(geometry,new T.ShaderMaterial({
 uniforms:{...u,side:{value:side},flip:{value:flip}},vertexShader:noise+danceVert,fragmentShader:danceFrag,vertexColors:true,transparent:true,depthWrite:flip>0,depthTest:flip>0}))
 points.renderOrder=flip>0?2:1;points.frustumCulled=false;scene.add(points)
 }}
 camera.aspect=16/9;camera.near=1;camera.far=11000;camera.fov=35;camera.updateProjectionMatrix()
 return seconds=>{
 const timing=rhythm(seconds)
 const {b,lean,rebound,kick,wide,hit,side}=timing
 u.beat.value=b;u.hit.value=hit;u.wide.value=wide
 u.lean.value=lean;u.rebound.value=rebound;u.kick.value=kick
 const hues=[[.51,.91],[.78,.47],[.04,.84],[.88,.56],[.58,.047]]
 const pair=hues[b>=30.5?4:Math.floor(b/8)]
 for(let j=0;j<2;j++)u[j?'rightLight':'leftLight'].value.setHSL(pair[j]+.045*lean,1,.51)
 pose(timing)
 gear.position.z=-1460*(1-wide)
 // Each four-beat phrase has its own camera move. Begin the exit on the
 // pickup so the large equipment is already sharp on the fifth bar.
 const shot=Math.floor(b/4)
 const q=smooth(b%4,0,4)
 const closeYaw=[-.14+.31*q,.19-.32*q,-.17+.28*q,.19-.29*q][shot]??-.1
 const focus=shot===2?-68:shot===3?68:0
 const orbit=cos(tau*(b-16)/8),sway=cos(tau*b/4)
 const yaw=T.MathUtils.lerp(closeYaw,-.14*orbit+.026*sway,wide)
 const closeRange=[490-42*q,468+41*q,452,452][shot]??428
 const range=T.MathUtils.lerp(closeRange,3670+95*sway,wide)*(1-.042*kick)
 const height=T.MathUtils.lerp(133+34*sway,740-333*orbit,wide)
 const pan=T.MathUtils.lerp(focus,-186+28*sway,wide)
 const aim=T.MathUtils.lerp(100,565,wide)
 const wobble=kick*Math.sin(tau*(b-timing.land)*2)
 camera.position.set(pan+range*sin(yaw),height+range*.011*wobble,range*cos(yaw))
 camera.lookAt(pan,aim+range*.009*lean,-159*wide)
 camera.rotateZ(.029*lean+.018*side*wobble)
 return {gear,ground,wide,hit}
 }
 }}
