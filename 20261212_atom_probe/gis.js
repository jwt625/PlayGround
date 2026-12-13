import * as T from 'three'
// FIB-SEM chamber detail in µm. A 100 µm bore aimed at the field centre.
export function gis(scene,camera){
 const v=(...p)=>new T.Vector3(...p), nozzle=new T.Group()
 scene.add(nozzle)
 const material=(color,metalness=.8,roughness=.27)=>new T.MeshStandardMaterial({color,metalness,roughness,side:T.DoubleSide})
 function place(geo,mat,parent=scene){
 const obj=new T.Mesh(geo,mat);parent.add(obj);obj.receiveShadow=true;obj.castShadow=true;return obj}
 const steel=material(0xb8bec6),edge=material(0xefdbc1,.91,.2)
 function turned(profile,m){
 return place(new T.LatheGeometry(profile.map(([x,y])=>new T.Vector2(x,y)),128),m,nozzle)}
 turned([[50,0],[50,700],[63,700],[63,8],[62,2],[59,0],[50,0]],steel)
 turned([[50,0],[51.4,-.4],[59,-.4],[60,0]],edge)
 turned([[63,200],[79,210],[79,218],[87,223],[87,550]],steel)
 const lip=material(0x696860,.91,.36)
 for(let j=0;j<14;j++)turned([[63,18+j*13],[63.1,18+j*13.05],[63,18.35+j*13.05]],lip)
 const axis=v(.77,.634,.07).normalize()
 nozzle.quaternion.setFromUnitVectors(v(0,1,0),axis)
 // Wafer routing channels, distributed contact pads and scribe lines.
 const canvas=document.createElement('canvas');canvas.width=canvas.height=2048
 const a=canvas.getContext('2d');a.fillStyle='#484e5d';a.fillRect(0,0,2048,2048)
 for(let i=0;i<16;i++)for(let j=0;j<16;j++){
 a.save();a.translate(128*i,128*j)
 if((i+j)%4===1){a.translate(128,0);a.rotate(Math.PI/2)}
 a.fillStyle='#737a86';a.fillRect(3,3,122,122)
 a.fillStyle='#252a31';a.fillRect(5,5,118,118)
 for(let k=0;k<12;k++){
 a.fillStyle=k%3?'#999dac':'#695744';a.fillRect(8+k*9,9,5,110)
 a.fillStyle='#d4c7b0';for(let h=0;h<10;h++)a.fillRect(9+k*9,12+h*11,3,3)}
 if(i%4===2&&j%2){a.fillStyle='#101118';a.fillRect(15,15,98,98);a.fillStyle='#d7bf96';a.fillRect(18,18,92,92)}
 a.restore()}
 const map=new T.CanvasTexture(canvas);map.wrapS=map.wrapT=T.RepeatWrapping;map.repeat.set(8,8);map.anisotropy=8
 const surface=material(0xadb7c6,.54,.4);surface.map=map;surface.bumpMap=map;surface.bumpScale=.8
 const wafer=place(new T.PlaneGeometry(4000,4000),surface);wafer.rotation.x=-Math.PI/2
 const key=new T.DirectionalLight(0xffedd9,3);key.position.set(210,450,50);key.castShadow=true
 Object.assign(key.shadow.camera,{left:-450,right:450,top:450,bottom:-450,near:1,far:1200})
 key.shadow.mapSize.set(1024,1024);key.shadow.bias=-.00015;scene.add(key)
 const rim=new T.DirectionalLight(0x97cfff,2.6);rim.position.set(-40,30,-60);scene.add(rim)
 const plume=new T.BufferGeometry(),pos=new T.BufferAttribute(new Float32Array(1600*3),3)
 plume.setAttribute('position',pos)
 const gas=new T.Points(plume,new T.PointsMaterial({color:0xfab55e,size:2.35,transparent:true,opacity:.6,blending:T.AdditiveBlending,depthWrite:false}));gas.frustumCulled=false;scene.add(gas)
 const S=(x,l,h)=>T.MathUtils.smoothstep(x,l,h)
 return t=>{
 const u=S(t,0,2.1),p=S(t,2.9,4.1)
 nozzle.position.copy(axis).multiplyScalar(170+130*(1-u))
 gas.material.opacity=.91*S(t,1.2,2.1)
 for(let i=0;i<pos.count;i++){
 const f=(i*.524713+t*.76)%1,r=(21+f*42)*Math.sqrt(i*.733%1),theta=i*2.39996+.38*Math.sin(244*i)
 const point=nozzle.position.clone().multiplyScalar(1-f).add(v(.62*r*Math.sin(theta),-.75*r*Math.sin(theta),r*Math.cos(theta)))
 pos.setXYZ(i,point.x,point.y,point.z)}
 pos.needsUpdate=true
 const target=v(48*(1-p),58*(1-p),0),dist=610*Math.pow(.03,p)
 camera.position.copy(target).addScaledVector(v(-.45+t*.124,.34+p*3,1).normalize(),dist)
 camera.lookAt(target);camera.userData.focus=dist
 camera.fov=38;camera.near=dist*.01;camera.far=dist*20;camera.updateProjectionMatrix()
 }
}
