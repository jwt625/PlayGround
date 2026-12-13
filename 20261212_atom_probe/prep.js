import {addCarrier} from './carrier.js'
import * as THREE from 'three'
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js'

// Local axes are in micrometres. X follows the strip, Y is the wafer normal.
export function prep(scene,camera){
  const V=(...p)=>new THREE.Vector3(...p)
  const group=parent=>{const g=new THREE.Group();parent.add(g);return g}
  const wafer=group(scene), carrier=group(scene), lift=group(scene), remnant=group(lift), sample=group(lift)
  const light=new THREE.DirectionalLight(0xfff2dd,2.8)
  light.position.set(5,11,-5)
  light.castShadow=true
  Object.assign(light.shadow.camera,{left:-10,right:10,top:10,bottom:-10,near:.1,far:30})
  light.shadow.mapSize.set(1536,1536)
  light.shadow.normalBias=.004
  light.shadow.bias=-.00016
  scene.add(light)
  const fill=new THREE.DirectionalLight(0x82caff,1.4)
  fill.position.set(-7,2,4)
  scene.add(fill)
  scene.add(new THREE.HemisphereLight(0xd4e5ff,0x301815,.32))
  let seed=159
  const rand=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296)
  const grain=new Uint8Array(256*256)
  for(let i=0;i<grain.length;i++)grain[i]=rand()*256
  const tex=new THREE.DataTexture(grain,256,256,THREE.RedFormat)
  tex.magFilter=THREE.LinearFilter; tex.minFilter=THREE.LinearMipmapLinearFilter
  tex.generateMipmaps=true;tex.needsUpdate=true
  const metal=(color,metalness=.48,roughness=.44,bumpScale=.0015)=>new THREE.MeshStandardMaterial({color,metalness,roughness,bumpScale,bumpMap:tex})
  const silicon=metal(0x6e829b), field=metal(0x344356,.62,.39),wall=metal(0x344152,.43,.67)
  const pt=metal(0xebd6ae,.79,.46,.003), cu=metal(0xdd8650,.77,.33)
  const seedPt=metal(0x9e9784,.52,.59,.002)
  const smooth=(v,a,b)=>THREE.MathUtils.smoothstep(v,a,b)
  // Grain follows the sample in object space. Fine vertical streaks mimic curtaining.
  function texture(mat,amount){
    mat.customProgramCacheKey=()=>String(amount)
    mat.onBeforeCompile=shader=>{
      shader.vertexShader='varying vec3 localPos;\n'+shader.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>\nlocalPos=position;')
      shader.fragmentShader='varying vec3 localPos;\n'+shader.fragmentShader.replace('#include <color_fragment>',`
        #include <color_fragment>
        vec3 p=localPos;
        float grain=texture2D(bumpMap,vec2(p.x+.32*p.y,p.z+p.y)*.6).r;
        float lines=texture2D(bumpMap,vec2(p.x+.27*p.z,p.y*.02)*.515).r;
        diffuseColor.rgb*=1.+${amount.toFixed(3)}*((grain-.5)*1.8+(lines-.5));
      `)
    }
  }
  texture(pt,.28);texture(silicon,.16);texture(field,.09);texture(wall,.31)
  const under=metal(0x16212e,.38,.54), gate=metal(0xadbed2,.76,.38),steel=metal(0xacbcd4,.86,.25)
  const mesh=(parent,geo,mat,x=0,y=0,z=0)=>{
    let obj=new THREE.Mesh(geo,mat)
    obj.castShadow=obj.receiveShadow=true
    obj.position.set(x,y,z);parent.add(obj);return obj
  }
  const cube=new THREE.BoxGeometry()
  function box(g,m,x,y,z,w,h,d,r){
    const o=mesh(g,r?new RoundedBoxGeometry(w,h,d,2,r):cube,m,x,y,z)
    if(!r)o.scale.set(w,h,d)
    return o
  }
  const cyl=(g,m,x,y,z,r1,r2,h)=>mesh(g,new THREE.CylinderGeometry(r1,r2,h,64),m,x,y,z)
  // Layered chip and repeated contact array outside the ion-milled trench.
  box(wafer,under,0,-2.4,0,80,2,80)
  for(const s of [-1,1]){
    box(wafer,field,0,.2,s*22.4,80,3.2,40)
    box(wafer,field,s*24.6,.2,0,40,3.2,4.8)
    box(wafer,wall,0,.06,s*2.395,9.2,2.91,.01)
    box(wafer,gate,0,1.62,s*2.393,9.2,.045,.012)
    for(let i=-19;i<=19;i++){
      const z=s*(2.7+Math.abs(i)*.31)
      if(i>=0)box(wafer,wall,0,1.803,z,29,.008,.18)
    }
  }
  const instances=(parent,geo,mat,arr)=>{
    const o=new THREE.InstancedMesh(geo,mat,arr.length)
    const dummy=new THREE.Object3D()
    arr.forEach(([x,y,z,w,h,d],i)=>{
      dummy.position.set(x,y,z);dummy.scale.set(w,h,d)
      dummy.updateMatrix();o.setMatrixAt(i,dummy.matrix)
    })
    o.receiveShadow=true;parent.add(o);return o
  }
  const vias=[],pads=[],grooves=[],traces=[],rails=[]
  for(let i=-42;i<=42;i++)for(let j=-26;j<=26;j++){
    const x=i*.31,z=j*.31+.22
    if(Math.abs(x)<4.78&&Math.abs(z)<2.53) continue
    if(i%9===0 || j%6===0)continue
    if((i+90)%9===1)rails.push([x-.31,1.813,z,.063,.018,.31])
    if((i+90)%9%2 && Math.abs((i+90)%9)<8)traces.push([x+.155,1.814,z,.32,.014,.072])
    if((i+90)%9===8&&(j+60)%6<5)traces.push([x,1.813,z+.155,.066,.014,.32])
    pads.push([x,1.808,z,.232,.009,.207])
    vias.push([x,1.82,z,.135,.025,.135])
  }
  instances(wafer,cube,under,pads)
  instances(wafer,cube,metal(0x55677f,.7,.38),traces)
  instances(wafer,cube,metal(0x977554,.68,.38),rails)
  instances(wafer,new THREE.CylinderGeometry(.47,.5,1,12),gate,vias)
  for(const s of [-1,1])for(let i=0;i<180;i++)grooves.push([i*.051-4.57,.1,s*2.385,.006+rand()*.018,2.5+rand()*.25,.011])
  instances(wafer,cube,under,grooves)
  // Extrude a triangular cross section along the length of the lift-out.
  function prism(parent,mat,x0,x1,yz){
    const sh=new THREE.Shape(yz.map(([y,z])=>new THREE.Vector2(-z,y)))
    const geo=new THREE.ExtrudeGeometry(sh,{depth:x1-x0,bevelEnabled:false})
    geo.rotateY(Math.PI/2)
    return mesh(parent,geo,mat,x0)
  }
  // Four successive alternating raster swaths. The first is a thin EBID seed,
  // followed by three thicker ion-induced deposits.
  const caps=[]
  const passes=[[.18,1.15,.020],[1.15,1.74,.034],[1.74,2.33,.033],[2.33,2.92,.033]]
  function addCap(g,l,r){
    let h=1.8
    passes.forEach(([a,b,d],i)=>{
      const cap=box(g,i?pt:seedPt,0,h+d/2,0,1,d,1.56-i*.015)
      caps.push({cap,l,r,a,b,i})
      h+=d
    })
  }
  function section(g,l,r) {
    const w=r-l,x=(l+r)/2
    prism(g,silicon,l,r,[[0,0],[1.6,-1.6*4/9],[1.6,1.6*4/9]])
    prism(g,gate,l,r,[[1.6,-1.6*4/9],[1.6,1.6*4/9],[1.633,1.633*4/9],[1.633,-1.633*4/9]])
    prism(g,under,l,r,[[1.633,-1.633*4/9],[1.633,1.633*4/9],[1.687,1.687*4/9],[1.687,-1.687*4/9]])
    prism(g,gate,l,r,[[1.687,-1.687*4/9],[1.687,1.687*4/9],[1.75,1.75*4/9],[1.75,-1.75*4/9]])
    prism(g,silicon,l,r,[[1.75,-1.75*4/9],[1.75,1.75*4/9],[1.8,.8],[1.8,-.8]])
    const stripes=[]
    for(let a=2.95-19*.34;a<r-.06;a+=.34)if(a>l+.05)stripes.push([a,1.725,0,.174,.05,1.56])
    instances(g,cube,cu,stripes)
    addCap(g,l,r)
  }
  section(remnant,-3.8,2.04)
  section(sample,2.1,3.8)
  const seam=group(lift)
  section(seam,2.04,2.1)
  // A series of descending terraces follows the raster on the long edges.
  // Retain a small bridge to the parent die until the probe is secure.
  const cutBlocks=instances(wafer,cube,field,Array.from({length:108},()=>[0,.2,0,1,3.2,1.6]))
  cutBlocks.castShadow=true;cutBlocks.frustumCulled=false
  const left=box(wafer,field,-4.2,.2,0,.8,3.2,1.6)
  const right=box(wafer,field,4.2,.2,0,.8,3.2,1.6)
  const underside=[-1,1].map(s=>prism(wafer,wall,-3.8,3.8,[[0,0],[1.8,s*.8],[-1.4,s*.8],[-1.4,0]]))
  const probe=group(remnant)
  probe.position.set(-3.52,1.92,0)
  probe.quaternion.setFromUnitVectors(V(0,1,0),V(-.93,.86,.16).normalize())
  cyl(probe,steel,0,3.5,0,.71,.062,7)
  for(let i=0;i<10;i++)cyl(probe,gate,0,2+i*.35,0,.26+i*.0325,.26+i*.0325,.025)
  cyl(probe,steel,0,9,0,.88,.71,4)
  const sphere=new THREE.SphereGeometry(1,22,16)
  function bead(g,x,y,z,w,h,d){
    const b=mesh(g,sphere,pt,x,y,z);b.scale.set(w,h,d);return b
  }
  const joint=group(remnant)
  joint.position.set(-3.52,1.92,0)
  bead(joint,0,.02,0,.25,.14,.21)
  for(let i=0;i<18;i++)bead(joint,rand()*.31-.16,.07*rand(),rand()*.32-.16,.11,.1+rand()*.068,.1)
  carrier.position.x=2.95
  addCarrier(carrier,silicon,gate)
  cyl(carrier,steel,0,-5,0,1.68,2,2)
  // Build each weld as a continuous scalloped fillet on the flat post.
  const welds=[-1,1].map(side=>{
    const g=new THREE.PlaneGeometry(1,1,136,36)
    const mat=pt.clone();mat.side=THREE.DoubleSide;texture(mat,.24)
    const obj=mesh(carrier,g,mat)
    obj.frustumCulled=false
    const pos=g.attributes.position
    const depth=(x,y)=>(.57*(1-smooth(y,0,.72))*(1+.023*Math.sin(x*29+y*15)+.016*Math.sin(x*83+y*23))*(1-.25*smooth(Math.abs(x),.65,.85)))
    let last=-1
    return progress=>{
      if(progress===last)return
      last=progress
      obj.visible=progress>0
      for(let j=0;j<=36;j++)for(let i=0;i<=136;i++){
        const x=i/80-.85
        const amount=smooth(progress*1.15-(x+.85)/1.7,0,.15)
        const u=j/36, y=u*.55*amount
        const edge=smooth(Math.abs(x),.82,.85)
        let z=depth(x,y)*amount*(1-edge)
        if(z<y*4/9)z=Math.max(0,y*4/9-.008)
        pos.setXYZ(j*137+i,x,y,side*z)
      }
      pos.needsUpdate=true;g.computeVertexNormals()
    }
  })
  // A visible beam traces the active raster. Its glow and ejecta have no physical scale.
  const beam=group(scene)
  const radiant=(color,opacity)=>new THREE.MeshBasicMaterial({color,transparent:true,opacity,depthWrite:false,blending:THREE.AdditiveBlending,toneMapped:false})
  for(const [r,a] of [[.018,.85],[.042,.2],[.12,.045]]){
    const b=cyl(beam,radiant(0x54efff,a),0,6,0,r*1.5,r,12)
    b.castShadow=false
  }
  const rays=[...beam.children]
  const spark=mesh(beam,sphere,radiant(0xffde86,.96))
  spark.scale.setScalar(.046);spark.castShadow=false
  const flash=new THREE.PointLight(0x65eeff,.27,1.3)
  flash.position.y=.18;beam.add(flash)
  const dust=new THREE.InstancedMesh(new THREE.IcosahedronGeometry(1,0),radiant(0xd3e8f5,.49),28)
  beam.add(dust)
  const frag=Array.from({length:28},()=>[rand(),rand()*6.283,rand()*.5+.45])
  // Schematic precursor arrival. Neutral pale flecks settle over a broad region;
  // only the beam footprint reacts. No sparks are shown during deposition.
  const adGeo=new THREE.BufferGeometry()
  const molecules=new THREE.BufferAttribute(new Float32Array(560*3),3)
  adGeo.setAttribute('position',molecules)
  const vapour=new THREE.Points(adGeo,new THREE.PointsMaterial({color:0xf1e2b7,size:.019,transparent:true,opacity:.53,depthWrite:false}))
  vapour.frustumCulled=false;scene.add(vapour)
  const landing=Array.from({length:molecules.count},()=>[rand(),rand(),rand(),rand()])
  function adsorb(t){
    const strip=t<3, wet=strip?smooth(t,0,.24)*(1-smooth(t,2.55,2.93)):
      smooth(t,7.81,7.98)*(1-smooth(t,8.18,8.31))+smooth(t,12.82,13.05)*(1-smooth(t,14.12,14.36))
    vapour.visible=wet>0
    if(!vapour.visible)return
    vapour.material.opacity=.54*wet
    vapour.material.size=strip?.020:.010
    adGeo.setDrawRange(0,strip?560:120)
    const a=strip?0:t<10?-3.48:2.95
    for(let i=0;i<adGeo.drawRange.count;i++){
      const [u,v,f,k]=landing[i]
      const dist=Math.max(0,1-((f+t*(1.1+k*.4))%1)*1.53)
      const h=dist*(strip?1.55:.85)
      const x=a+(u-.5)*(strip?8.6:t<10?.78:2.1)
      const z=(v-.5)*(strip?2.2:.7)+(t>=10?.45:0)
      const y=strip?1.814+.12*clamp((t-.36)/2.6):t<10?1.98:.24
      molecules.setXYZ(i,x+h*1.5,y+h,z-h*.52)
    }
    molecules.needsUpdate=true
  }
  const dummy=new THREE.Object3D()
  const clamp=x=>Math.max(0,Math.min(1,x))
  return t=>{
    const p=(lo,hi)=>clamp((t-lo)/(hi-lo))
    const ease=(lo,hi)=>{const u=p(lo,hi);return u*u*(3-2*u)}
    const scan=(f=2)=>Math.sin(t*f*Math.PI)
    const zig=u=>1-4*Math.abs(u-Math.floor(u)-.5)
    for(const {cap,l,r,a,b,i} of caps){
      const f=p(a,b)
      const leftEdge=i%2?Math.max(l,3.8-7.6*f):l
      const rightEdge=i%2?r:Math.min(r,-3.8+7.6*f)
      cap.visible=rightEdge>leftEdge
      cap.scale.x=Math.max(.0001,rightEdge-leftEdge)
      cap.position.x=(leftEdge+rightEdge)/2
    }
    seam.visible=t<15.4
    seam.scale.y=1-ease(14.42,15.4)*.999
    const lower=(o,f)=>{
      o.scale.y=3.2*(1-f)+.0001
      o.position.y=-1.4+o.scale.y/2
    }
    const trench=t<4.4?0:1
    const cutProgress=[p(3,4.4),p(4.4,5.65)]
    const depthAt=(f,x)=>{
      // Successive passes reverse direction at the edge of the trench.
      const n=Math.floor(f*3),u=f*3-n
      return (n+smooth(u*1.18-(n%2?1-x:x),0,.18))/3
    }
    for(let i=0;i<108;i++){
      const x=((i%54)+.5)/54, side=i<54?-1:1
      dummy.position.set(-4.6+x*9.2,.2,side*1.6)
      dummy.scale.set(9.2/54,3.2,1.6)
      lower(dummy,depthAt(cutProgress[i<54?0:1],x))
      dummy.updateMatrix()
      cutBlocks.setMatrixAt(i,dummy.matrix)
    }
    cutBlocks.instanceMatrix.needsUpdate=true
    lower(left,ease(5.65,6.16))
    right.scale.y=3.2-2.56*ease(6.15,7)
    right.position.y=1.8-right.scale.y/2
    if(t>=8.3){
      right.scale.y=.64*(1-ease(8.3,8.86))+.00001
      right.position.y=1.16+right.scale.y/2
    }
    right.visible=t<8.86
    underside[0].position.y=-3.2*ease(6.16,6.56)
    underside[1].position.y=-3.2*ease(6.56,7)
    wafer.visible=t<10
    carrier.visible=t>=10
    probe.position.copy(V(-3.52,1.92,0)).addScaledVector(V(-3.4,3.1,.55),1-ease(7,7.95))
    joint.scale.setScalar(.0001+ease(7.91,8.3))
    lift.position.set(t<10?-.7*ease(8.86,10):-2*(1-ease(10,12.42)),t<10?2.65*ease(8.86,10):2.65*(1-ease(10.24,12.98)),0)
    welds[0](p(13,13.55))
    welds[1](p(13.55,14.35))
    remnant.position.copy(V(-7,3.5,-.4)).multiplyScalar(ease(15.42,17.27))
    adsorb(t)
    const eb=t<1.15, depositing=t<3||(t>=7.95&&t<8.3)||(t>=13&&t<14.35)
    const hue=eb?0xbd93ff:0x54efff
    for(const ray of rays)ray.material.color.setHex(hue)
    flash.color.setHex(hue)
    flash.intensity=t>=13?.084:.20
    dust.visible=!depositing
    spark.material.color.setHex(depositing?0xd6f6ff:0xffe7a1)
    beam.visible=true
    beam.rotation.x=0
    if(t<.18)beam.visible=false
    else if(t<2.92){
      const i=passes.findIndex(([,b])=>t<b)
      const [a,b]=passes[i],u=p(a,b)
      const x=(i%2?-1:1)*(7.6*u-3.8)
      beam.position.set(x,[1.822,1.856,1.889,1.922][i],.74*zig(u*(i?2:3)))
      beam.rotation.x=eb?-.78:0
    }else if(t<3)beam.visible=false
    else if(t<5.65){
      const f=cutProgress[trench],n=Math.floor(3*f),u=3*f-n
      const x=clamp(u*1.18-.09),pos=n%2?1-x:x
      beam.position.set(9.2*pos-4.6,1.83-depthAt(f,pos)*3.2,(trench?1:-1)*1.6+.61*zig(f*6))
    }else if(t<6.16)beam.position.set(-4.1,1.82-3.2*ease(5.65,6.16),.75*scan(3))
    else if(t<7){
      const rear=t<6.56, side=rear?-1:1, u=rear?p(6.16,6.56):p(6.56,7)
      beam.position.set(3.72*(2*u-1)*side,1.68*(1-u),side*.77*(1-u))
      beam.rotation.x=side*.77
    }else if(t>=7.95&&t<8.3)beam.position.set(-3.4,2.05,.17)
    else if(t>=8.3&&t<8.86)beam.position.set(4.02,1.82-.64*ease(8.3,8.86),.58*scan(3))
    else if(t>=13&&t<14.35){
      const rear=t<13.55, u=rear?p(13,13.55):p(13.55,14.35)
      const side=rear?-1:1
      beam.rotation.x=side*.86
      const h=.22+.11*zig(2.5*u)
      beam.position.set(2.95+(clamp(u*1.15-.117)-.5)*1.7,h,side*.57*(1-smooth(h,0,.72)))
    }else if(t>=14.4&&t<15.4)beam.position.set(2.07,1.94*seam.scale.y,.69*seam.scale.y*scan(4))
    else beam.visible=false
    frag.forEach(([phase,angle,v],i)=>{
      const u=(t*2+phase)%1
      dummy.position.set(Math.sin(angle)*u*v,u*v*1.46-u*u*.44,Math.cos(angle)*u*v)
      dummy.scale.setScalar(.018*(1-u))
      dummy.updateMatrix();dust.setMatrixAt(i,dummy.matrix)
    })
    dust.instanceMatrix.needsUpdate=true
    function frame(a,b,target0,target1,start,stop){
      const u=ease(start,stop)
      camera.position.lerpVectors(V(...a),V(...b),u)
      camera.userData.focus=camera.position.distanceTo(V(...target0).lerp(V(...target1),u))
      camera.lookAt(V(...target0).lerp(V(...target1),u))
    }
    camera.fov=38;camera.near=.035;camera.far=150;camera.updateProjectionMatrix()
    if(t<3)frame([.05,13.1,2.7],[3.35,9.4,6.8],[0,1.8,0],[0,1.8,0],0,3)
    else if(t<7)frame([3.35,9.4,6.8],[-3,7.8,10],[0,1.8,0],[0,1.2,0],3,7)
    else if(t<10)frame([3,6.9,10.6],[5.2,7.1,11],[-.4,1.65,0],[-.6,3.66,0],8.76,10)
    else if(t<13)frame([4.8,8.1,12.2],[4.65,3.3,6.4],[.3,1.8,0],[2.55,.95,0],10,13)
    else if(t<14.5)frame([4.65,3.3,6.4],[4.58,1.99,5.33],[2.55,.95,0],[2.73,.99,0],13,14.5)
    else frame([4.58,1.99,5.33],[8.95,2.1,3.5],[2.73,.99,0],[2.95,.4,0],14.5,18)
  }
}
