import {addCarrier} from './carrier.js'
import * as THREE from 'three';

// Coordinates in µm. Each ring samples the intersection of the actual
// deposited wedge with an axially symmetric milling envelope.
export function sharp(scene,camera) {
  const tau=2*Math.PI, {sin,cos,min,max,sqrt,pow,abs}=Math;
  const mix=THREE.MathUtils.lerp, smooth=(x,a,b)=>THREE.MathUtils.smoothstep(x,a,b);
  function mesh(g,m){
    const o=new THREE.Mesh(g,m); scene.add(o); return o;
  }
  function light(x,y,z,c,p){
    const l=new THREE.DirectionalLight(c,p);
    l.position.set(x,y,z); scene.add(l);return l;
  }
  const key=light(5,11,-5,0xfff2dd,2.8);
  key.castShadow=true;
  Object.assign(key.shadow.camera,{left:-2,right:2,top:2.7,bottom:-2.7,near:.1,far:24});
  key.shadow.mapSize.set(1024,1024);
  key.shadow.normalBias=.001;key.shadow.bias=-.0001;
  light(-7,2,4,0x82caff,1.4);
  const rim=light(1,.5,-4,0x83bfff,0);
  const fill=light(4,2,3,0xffe2bd,0);
  scene.add(new THREE.HemisphereLight(0xd4e5ff,0x301815,.32));
  const silicon=new THREE.MeshStandardMaterial({color:0x6e829b,metalness:.48,roughness:.44});
  const gate=new THREE.MeshStandardMaterial({color:0xadbed2,metalness:.76,roughness:.38});
  addCarrier(scene,silicon,gate)
  const mat=new THREE.MeshStandardMaterial({metalness:.48,roughness:.44});
  mat.onBeforeCompile=s=>{
    s.vertexShader='varying vec3 specimen;\n'+s.vertexShader.replace('#include <begin_vertex>',
      '#include <begin_vertex>\nspecimen=position;');
    s.fragmentShader=`
      varying vec3 specimen;
      float grain(vec3 p) {
        p=fract(p*vec3(.1031,.1030,.0973));
        p+=dot(p,p.yzx+33.33);
        return fract((p.x+p.y)*p.z);
      }
      float millingNoise(vec3 p){
        vec3 f=fract(p); f=f*f*(3.-2.*f);
        vec3 i=floor(p),x=vec3(1,0,0),y=vec3(0,1,0),z=vec3(0,0,1);
        return mix(mix(mix(grain(i),grain(i+x),f.x),mix(grain(i+y),grain(i+y+x),f.x),f.y),
          mix(mix(grain(i+z),grain(i+z+x),f.x),mix(grain(i+z+y),grain(i+z+y+x),f.x),f.y),f.z);
      }
      `+s.fragmentShader.replace('#include <color_fragment>',`
      vec3 p=specimen;
      // Specimen-space, band-limited grain and the long flutes left by
      // the incident beam. Both stay registered as the camera orbits.
      float px=max(length(dFdx(p)),length(dFdy(p)));
      float fine=(millingNoise(p*236.)-.5)*(1.-smoothstep(.002,.008,px));
      float flutes=millingNoise(p*vec3(118.,4.,118.))-.5;
      float crystal=millingNoise(p*vec3(46.,37.,46.))-.5;
      float nano=(millingNoise(p*1040.)-.5)*(1.-smoothstep(.0003,.0018,px));
      float level=p.y+.0011*fine+.002*crystal+.0005*nano;
      float weld=step(.444445*p.y+.0004,abs(p.z))*step(p.y,.72);
      vec3 si=vec3(.156,.223,.328);
      vec3 pt=vec3(.831,.672,.424);
      vec3 base=mix(si,pt,weld);
      float metal=weld;
      if(level>1.60){base=vec3(.42,.51,.64);metal=1.;}
      if(level>1.633){base=vec3(.009,.016,.028);metal=0.;}
      if(level>1.687){base=vec3(.42,.51,.64);metal=1.;}
      float stripe=abs(mod(p.x+.17,.34)-.17);
      if(level>1.70&&stripe<.087)base=vec3(.725,.238,.081);
      if(level>1.75){base=si;metal=0.;}
      if(level>1.80){base=pt*.42;metal=1.;}
      if(level>1.82)base=pt;
      diffuseColor.rgb=base*(1.+fine*.32+flutes*.18+crystal*.09+nano*.245);
      `).replace('#include <roughnessmap_fragment>',`
        #include <roughnessmap_fragment>
        roughnessFactor+=fine*.16+flutes*.08+crystal*.085+nano*.12-.046*metal;`)
        .replace('#include <metalnessmap_fragment>',`
        #include <metalnessmap_fragment>
        metalnessFactor+=.34*metal;`)
        .replace('#include <normal_fragment_maps>',`
        #include <normal_fragment_maps>
        vec3 vx=dFdx(-vViewPosition),vy=dFdy(-vViewPosition);
        vec3 rx=cross(vy,normal),ry=cross(normal,vx);
        float det=dot(vx,rx);
        float relief=fine*.00055+crystal*.0013+flutes*.00115+nano*.00010;
        vec3 gradient=dFdx(relief)*rx+dFdy(relief)*ry;
        normal=normalize(normal-sign(det)*gradient/max(1.e-12,abs(det)));
        `);
  };

  const N=320,H=252,W=72;
  const g=new THREE.BufferGeometry();
  const pos=new THREE.BufferAttribute(new Float32Array(N*(H+1)*3),3);
  pos.setUsage(THREE.DynamicDrawUsage);
  g.setAttribute('position',pos);
  const index=[],axes=[];
  const welded=new Float32Array(N*(W+1));
  // Match the preceding shot, including the scalloped Pt/wedge interface.
  for(let i=0;i<N;i++) {
    const a=tau*i/N, x=cos(a),z=sin(a);
    axes.push([x,z,.85/abs(x),1/abs(z)]);
    for(let j=0;j<H;j++) {
      const k=i+N*j,l=(i+1)%N+N*j;
      index.push(k,k+N,l,l,k+N,l+N);
      if(j>W)continue;
      const y=.72*j/W;
      let lo=0,hi=min(.85/abs(x),1.01);
      for(let n=0;n<17;n++){
        const r=(lo+hi)*.5,xx=x*r;
        const bead=.57*(1-smooth(y,0,.72))*(1+.023*sin(xx*29+y*15)+.016*sin(xx*83+y*23))*(1-.25*smooth(abs(xx),.65,.85))*(1-smooth(abs(xx),.82,.85));
        if(abs(z*r)<=max(y*4/9,bead))lo=r;else hi=r;
      }
      welded[k]=lo;
    }
  }
  g.setIndex(index);
  const body=mesh(g,mat); body.frustumCulled=false;body.castShadow=true;
  // A spherical shoulder joins the conical shank at equal slope. When
  // radius == fillet the flat vanishes, leaving an exact spherical apex.
  function carve(top,radius,slope,fillet){
    const m=sqrt(1+slope*slope), tangent=fillet*(1-slope/m);
    for(let j=0;j<=H;j++) {
      const d=j<=W?top-.72*j/W:(top-.72)*pow((H-j)/(H-W),1.79), y=top-d;
      const r=radius-fillet+(d<tangent?sqrt(max(0,d*(2*fillet-d))):fillet*(m-slope)+slope*d);
      const tool=r+.30*pow(max(0,1-y/.58),2);
      const side=y<=1.8?y*4/9:.78-.0075*(smooth(y,1.80,1.82)+smooth(y,1.834,1.854)+smooth(y,1.867,1.887));
      const edge=d<.022?.022-sqrt(d*(.044-d)):0;
      for(let i=0;i<N;i++) {
        const [x,z,rx,rz]=axes[i],k=j*N+i;
        const prism=j<=W?welded[k]:min(rx*(1-edge/.85),rz*(side-edge));
        const rho=j===H?0:min(prism,tool);
        pos.setXYZ(k,x*rho,y,z*rho);
      }
    }
    pos.needsUpdate=true; g.computeVertexNormals();
    const normal=g.attributes.normal;
    for(let i=0;i<N;i++)normal.setXYZ(H*N+i,0,1,0);
    normal.needsUpdate=true;
    return tangent;
  }

  // The translucent annulus is the scan pattern. Its single active spot
  // follows the receding rim, with a short trail and outward sputter plume.
  const cyan=0x54efff;
  const glow=(color,opacity)=>new THREE.MeshBasicMaterial({
    color,transparent:true,opacity,depthWrite:false,blending:THREE.AdditiveBlending,
    toneMapped:false,side:THREE.DoubleSide
  });
  const halo=mesh(new THREE.RingGeometry(1,1.20,192),glow(cyan,.18));
  halo.rotation.x=-Math.PI/2;
  const rings=[1,1.20].map(f=>mesh(new THREE.TorusGeometry(f,.006,8,192),glow(cyan,.8)));
  const trail=Array.from({length:8},(_,i)=>mesh(new THREE.TorusGeometry(1.07,.02,6,10,.19),glow(0xb7ffff,1)));
  const core=mesh(new THREE.SphereGeometry(1,24,16),glow(0xffe7a1,1));
  const spot=new THREE.PointLight(0x55efff,1,1); scene.add(spot);
  const rays=[.01,.024,.055,.098].map((r,i)=>mesh(new THREE.CylinderGeometry(2*r,r,6,20,1,true),glow(i?cyan:0xf2ffff,[.88,.14,.049,.018][i])));
  const ejecta=new THREE.BufferGeometry(), motes=new THREE.BufferAttribute(new Float32Array(80*3),3);
  ejecta.setAttribute('position',motes);
  const dust=new THREE.Points(ejecta,new THREE.PointsMaterial({color:0xffdea4,size:.008,transparent:true,depthWrite:false,blending:THREE.AdditiveBlending}));
  dust.frustumCulled=false; scene.add(dust);
  return t=>{
    const a=smooth(t,.95,3.85), b=smooth(t,4,6.13), c=smooth(t,6.25,8.42), e=smooth(t,8.6,10.42);
    const top=1.92-.046*b-.044*c-.04*e;
    const radius=1.17-.70*a-.26*b-.122*c-.048*e;
    const slope=.025*a+.083*b+.048*c+.023*e;
    const fillet=.013+.011*a+.076*b-.035*c-.025*e;
    const tangent=carve(top,radius,slope,fillet);
    const on=smooth(t,.65,1)*(1-smooth(t,10.1,10.45));
    const angle=5.8*t, ca=cos(angle),sa=sin(angle);
    const beamR=min(.85/abs(ca),.7575/abs(sa),radius-fillet*(1-1/sqrt(1+slope*slope)));
    const k=.145+.855*beamR;
    const x=beamR*ca, z=beamR*sa, y=top-tangent+.01*k;
    halo.position.set(0,top+.13*k,0); halo.scale.setScalar(radius); halo.material.opacity=.17*on;
    for(const o of rings){
      o.position.copy(halo.position); o.scale.copy(halo.scale);
      o.rotation.x=Math.PI/2; o.material.opacity=.69*on;
    }
    trail.forEach((o,i)=>{
      o.position.copy(halo.position);o.scale.copy(halo.scale);
      o.rotation.set(Math.PI/2,0,angle-.19*(i+1));
      o.material.opacity=.48*on*(1-i/8)**2;
    });
    core.position.set(x,y,z); core.scale.setScalar(.042*k*on);
    spot.position.set(x,y+.065*k,z); spot.intensity=on*.082*k*k; spot.distance=k*.76;
    for(const ray of rays) {
      ray.position.set(x,y+3,z); ray.scale.set(k*on,1,k*on);ray.visible=on>0;
    }
    for(let j=0;j<motes.count;j++){
      const u=(t*3.7+j*.618)%1, ph=j*137.5, theta=angle-u*1.53;
      const dr=beamR+u*k*(.21+.19*cos(ph));
      motes.setXYZ(j,dr*cos(theta)+u*k*.16*cos(ph), y+k*u*(.32+.25*sin(ph*3)),dr*sin(theta)+u*k*.16*sin(ph));
    }
    motes.needsUpdate=true; dust.material.opacity=on*.78;dust.material.size=.014*k;

    // Match the preceding camera exactly. Arc above the annulus, descend
    // to profile, then turn the frame to follow the flight axis.
    const high=smooth(t,0,2.9)-smooth(t,3.1,6.4);
    const push=smooth(t,4.2,9), macro=smooth(t,8.9,11.9), roll=smooth(t,10.5,12);
    rim.intensity=2.1*smooth(t,0,3);fill.intensity=1.6*smooth(t,0,3);
    const az=Math.atan2(6,3.5)-.20*t+.042*max(t-6,0)**2;
    const el=Math.atan2(1.7,Math.hypot(6,3.5))+.68*high-.165*push+.18*roll;
    const distance=mix(mix(Math.hypot(6,1.7,3.5),5.40,smooth(t,0,3)),2.44,push)*pow(.31/2.44,macro);
    const offset=mix(.149,.228,push)*(1-.48*roll);
    const focus=mix(.4,top-offset*distance,smooth(t,0,2.85));
    camera.position.set(distance*cos(el)*sin(az),focus+distance*sin(el),distance*cos(el)*cos(az));
    camera.userData.focus=distance;
    camera.fov=38;camera.near=.009; camera.far=100;camera.updateProjectionMatrix();
    camera.lookAt(0,focus,0);
    camera.rotateZ(roll*Math.PI/2);
  };
}
