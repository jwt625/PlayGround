import * as T from 'three'
const v=(...a)=>new T.Vector3(...a)
export function instrument(s,c){
 // Millimetres, including the microtip and local electrode aperture.
 const metal=(color,roughness=.28,metalness=.88)=>new T.MeshStandardMaterial({color,roughness,metalness,side:T.DoubleSide})
 const steel=metal(0x98a3b4),nickel=metal(0xd9e1ee,.21),gold=metal(0xebad5e),black=metal(0x1b212c,.36),ceramic=metal(0xf5ede2,.31,.18)
 function place(g,m,x=0,y=0,z=0){const o=new T.Mesh(g,m);o.position.set(x,y,z);s.add(o);return o}
 function lathe(profile,m){
 const o=place(new T.LatheGeometry(profile.map(([x,r])=>new T.Vector2(r,x)),192),m)
 o.rotation.z=-Math.PI/2;return o}
 function ring(x,r,t,m){const o=place(new T.TorusGeometry(r,t,12,160),m,x);o.rotation.y=Math.PI/2;return o}
 lathe([[-24,7],[-4,7],[-3,5],[-2,5],[-1.8,3],[-1.8,1.2],[-.8,.6],[-.8,.36],[-.22,.07],[-.22,0]],steel)
 for(let i=0;i<6;i++)ring(-4.1-i*.49,7,.12,i===0?gold:nickel)
 lathe([[-.22,.054],[-.075,.025],[-.075,.010],[-.026,.006],[-.002,.001],[-.0019,.00042],[-.00004,.00004],[-.000012,.000028],[0,0]],nickel)
 // 40 µm clear aperture, 40 µm gap.
 lathe([[.04,.020],[.044,.020],[.05,.025],[.23,.221],[.92,1.3]],black)
 lathe([[.92,1.3],[.92,1.33],[.20,.22],[.04,.023],[.04,.020]],steel)
 ring(.0402,.0215,.0012,nickel)
 lathe([[.91,1.3],[.92,1.57],[1.04,1.57],[1.05,1.29],[.91,1.3]],gold)
 for(const [x,r,w,m] of [[100,40,.85,black],[100.85,44,2,nickel],[102.85,42.6,2.6,ceramic],[105.45,43.5,4,steel],[109.45,41,3,black],[112.45,40,1,gold]]){
 lathe([[x,0],[x,r-.35],[x+.24,r],[x+w,r],[x+w,0]],m)}
 ring(99.94,40,.35,gold);ring(100.73,42.8,.72,steel)
 for(let i=0;i<28;i++){
 const a=i*Math.PI/14
 const bolt=place(new T.CylinderGeometry(.95,.95,1,6),black,100.39,41.56*Math.cos(a),41.56*Math.sin(a));bolt.rotation.z=Math.PI/2}
 const pores=[]
 for(let j=-90;j<=90;j++)for(let i=-90;i<=90;i++){
 const y=(i+.5*(j%2))*.54,z=j*.47
 if(y*y+z*z<1575)pores.push(99.97,y,z)}
 s.add(new T.Points(new T.BufferGeometry().setAttribute('position',new T.Float32BufferAttribute(pores,3)),new T.PointsMaterial({color:0x516883,size:.18})))
 for(const [x,y,z,col,p] of [[2,5,3,0xfff5de,2.2],[-2,-4,-4,0x7399e4,4],[5,-4,2,0xffbc71,1.8]]){
 const l=new T.DirectionalLight(col,p);l.position.set(x,y,z);s.add(l)}
 const ink=new T.LineBasicMaterial({transparent:true,color:0x86beff,opacity:.18})
 for(let i=0;i<20;i++)s.add(new T.Line(new T.BufferGeometry().setFromPoints([v(0,0,0),v(100,40*Math.cos(i*.314159),40*Math.sin(i*.314159))]),ink))
 const ion=place(new T.SphereGeometry(.00085,24,12),new T.MeshBasicMaterial({color:0xffe7b9,toneMapped:false}))
 const tail=new T.Line(new T.BufferGeometry().setFromPoints([v(0,0,0),v(1,0,0)]),new T.LineBasicMaterial({color:0xffb64d,transparent:true,opacity:.89}))
 s.add(tail)
 const flash=new T.PointLight(0xff9831,0,.047);s.add(flash)
 const sprite=document.createElement('canvas');sprite.width=sprite.height=128
 const ctx=sprite.getContext('2d'),glow=ctx.createRadialGradient(64,64,1,64,64,64)
 glow.addColorStop(0,'#fffbca');glow.addColorStop(.15,'#ffad42b5');glow.addColorStop(1,'#ff7e0800')
 ctx.fillStyle=glow;ctx.fillRect(0,0,128,128)
 const halo=new T.Sprite(new T.SpriteMaterial({map:new T.CanvasTexture(sprite),transparent:true,depthWrite:false,blending:T.AdditiveBlending}))
 halo.scale.setScalar(.011);s.add(halo)
 return (t,e,f,aspect)=>{
 const micro=t<36
 c.aspect=aspect;c.fov=32
 const d=micro?.173-.036*T.MathUtils.smoothstep(t,33.75,36):aspect>1.7?180:192
 const target=micro?v(.022,0,0):v(57,0,0)
 c.position.copy(target).addScaledVector(v(micro?-.48+.13*(t-33.75):-.67+.045*Math.sin(t*.54),.19,1).normalize(),d)
 c.near=micro?.0006:1;c.far=micro?1.5:500
 c.lookAt(target);c.updateProjectionMatrix();c.updateMatrixWorld();c.userData.focus=d
 const dest=v(100,e.v*40,e.u*40)
 ion.visible=tail.visible=halo.visible=micro
 ion.position.copy(dest).multiplyScalar(f)
 halo.position.copy(ion.position)
 flash.position.copy(ion.position);flash.intensity=micro?.0001:0
 tail.scale.set(ion.position.length(),1,1)
 tail.quaternion.setFromUnitVectors(v(1,0,0),dest.clone().normalize())
 const project=q=>{const p=q.clone().project(c);return [(1+p.x)/2,(1-p.y)/2]}
 const points=[v(0,0,0),dest,dest.clone().multiplyScalar(Math.min(1,f)),v(.04,.021,0),v(100,40,0),v(100,0,0),v(-.012,0,0)].map(project)
 points.push((u,vv)=>project(v(100,40*vv,40*u)))
 return points
 }
}
