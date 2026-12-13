import * as T from 'three'
const v=(...a)=>new T.Vector3(...a)
const S=T.MathUtils.smoothstep
export function apex(s,c){
 // Nanometres. Close-packed Co-like surface patch with a 40 nm curvature.
 const metal=new T.MeshStandardMaterial({color:0xb3bcc7,metalness:.82,roughness:.32})
 const core=new T.Mesh(new T.SphereGeometry(39.38,192,128),metal)
 core.position.x=-40;s.add(core)
 const atoms=new T.InstancedMesh(new T.SphereGeometry(.126,12,10),metal,12000)
 let count=0
 for(let i=-32;i<=32;i++)for(let j=-32;j<=32;j++)for(let h=0;h<2;h++){
 const y=i*.217+h*.072,z=(j+(i%2)*.5+h*.5)*.25
 if(!i&&!j&&!h)continue
 const x=Math.sqrt(1600-y*y-z*z)-40-.204*h
 atoms.setMatrixAt(count,new T.Matrix4().makeTranslation(x,y,z))
 atoms.setColorAt(count++,new T.Color().setScalar(.78+.16*Math.sin(i*374.2+j*211.34)))
 }
 atoms.count=count;s.add(atoms)
 const ion=new T.Mesh(new T.SphereGeometry(.126,40,32),metal.clone());s.add(ion)
 const light=new T.PointLight(0xffaf4c,.1,1.4);s.add(light)
 for(const [x,y,z,col,p] of [[1,4,2,0xffecd7,2.6],[3,-3,1,0x7cafff,3],[1,1,-3,0xfdfbff,3]]){
 const l=new T.DirectionalLight(col,p);l.position.set(x,y,z);s.add(l)}
 const field=new T.Group();s.add(field)
 const ink=new T.LineBasicMaterial({color:0x85bdff,transparent:true,opacity:.18})
 for(let i=-5;i<=5;i++)for(let j=-2;j<=2;j++){
 if(!i&&!j)continue
 const a=v(0,i*.46,j*1.35),b=a.clone().multiplyScalar(1.3);b.x=10
 field.add(new T.Line(new T.BufferGeometry().setFromPoints([a,b]),ink))}
 return t=>{
 const zoom=S(t,30,31.55),charge=S(t,31.63,32.16)
 // q = +2e, 50 V/nm, 59 u, slowdown 10^13.
 const dt=Math.max(0,t-32.16)*1e-13
 ion.position.x=.5*2*1.60218e-19*50e9/(59*1.66054e-27)*dt*dt*1e9
 ion.material.emissive.setHex(0xff8622).multiplyScalar(2.7*charge)
 light.position.set(ion.position.x+.24,0,0);light.intensity=.003+.32*charge
 ink.opacity=.03+.19*charge
 const focus=7.1*Math.pow(.56,zoom)
 const target=v(.22+.5*zoom,0,0)
 c.position.copy(target).addScaledVector(v(.49-.31*zoom,.23-.12*zoom,1).normalize(),focus)
 c.lookAt(target);c.fov=36;c.near=.1;c.far=200;c.updateProjectionMatrix();c.userData.focus=focus;c.updateMatrixWorld()
 const q=ion.position.clone().project(c)
 return [640*(1+q.x),360*(1-q.y)]
 }
}
