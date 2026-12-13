import * as T from 'three'
import {palette} from './data.js'
export function volume(events,layered){
 return (s,c)=>{
 const xyz=[],rgb=[],types=[]
 for(const e of events){
 xyz.push(e.x,-e.y,e.z)
 const color=new T.Color(layered?(e.k===1?'#529aff':'#50e39b'):palette[e.k])
 rgb.push(color.r,color.g,color.b);types.push(e.k)
 }
 const geo=new T.BufferGeometry()
 for(const [name,array,n] of [['position',xyz,3],['color',rgb,3],['species',types,1]])geo.setAttribute(name,new T.Float32BufferAttribute(array,n))
 const mat=new T.ShaderMaterial({vertexColors:true,transparent:true,depthWrite:false,
 uniforms:{cut:{value:80},size:{value:2},layered:{value:layered}},
 vertexShader:`
 attribute float species;uniform float cut,size;uniform bool layered; varying vec4 col;
 void main(){
 vec4 loc=modelViewMatrix*vec4(position,1.);
 gl_Position=projectionMatrix*loc;
 float weight=species==3.?0.24:species==2.?0.33:.85;
 float front=smoothstep(-40.,45.,loc.z+350.);
 float highlight=1.-smoothstep(0.,.12,abs(position.x/55.+.31));
 weight*=.55+.65*front;
 if(layered)weight=species==3.?.105:.91;
 gl_PointSize=size*(species==5.?1.6:1.);
 if(abs(position.z)>cut)gl_Position.x=3.*gl_Position.w;
 col=vec4(color*(.58+front*.79+highlight*.18),weight);
 }`,
 fragmentShader:`varying vec4 col;void main(){
 float d=length(gl_PointCoord-.5);
 if(d>.5)discard;
 float light=.82+.54*max(.0,dot(normalize(vec3(gl_PointCoord-.5,sqrt(.25-d*d))),normalize(vec3(-.5,-.6,.7))));
 gl_FragColor=vec4(col.rgb*light,col.a*(1.-smoothstep(.25,.5,d)));
 #include <colorspace_fragment>
 }`})
 const points=new T.Points(geo,mat);s.add(points)
 c.position.set(0,0,350);c.fov=32;c.lookAt(0,0,0)
 return (count,angle,cut,aspect,tilt=.09,highlight=count)=>{
 c.aspect=aspect;c.updateProjectionMatrix()
 points.rotation.set(tilt,angle,0)
 geo.setDrawRange(0,count)
 mat.uniforms.cut.value=cut;mat.uniforms.size.value=3.05+1.35*(1-T.MathUtils.smoothstep(cut,10,35))
 points.updateMatrixWorld();c.updateMatrixWorld()
 const e=events[Math.max(0,highlight-1)]
 const p=new T.Vector3(e.x,-e.y,e.z).applyMatrix4(points.matrixWorld).project(c)
 return [(1+p.x)/2,(1-p.y)/2]
 }
 }}
