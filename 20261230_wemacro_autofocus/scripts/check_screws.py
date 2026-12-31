"""Does every screw on the page turn like a real one? Reads the placed meshes, not the animation code, at fine steps through the whole story.
A turning screw must: turn about its own axis, stay on that axis, advance one thread pitch per turn, go in clockwise seen from the head,
sit in a threaded part that is already there and at rest, and have a free path above its head (a graze under 0.15 mm passes). Exits 1 on a failure.
Usage: uv run python scripts/check_screws.py [page.html] [manual|motor|one|both] [i/n]   (one = motorized with one controller board; every version, all steps when not named)
i/n checks every n-th step starting with the i-th, so 1/3, 2/3 and 3/3 can run at the same time and together cover every step.
A screw has to turn in every step that puts it in or takes it out; one that no step turns is reported by every share."""
import signal
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

signal.alarm(290)
share, shares = map(int, (sys.argv[3:] or ["1/1"])[0].split("/"))
page = Path(sys.argv[1] if sys.argv[1:] and sys.argv[1] else Path(__file__).resolve().parents[1] / "outputs/xy-stage-assembly.html").resolve()
JS = """(k)=>{
 const {Matrix4,Vector3,Raycaster}=__fm.THREE, bad={}, turned={}, say=(id,why,q)=>{(bad[id+': '+why]??=[]).push(+q.toFixed(4))};
 const S=__fm.parts.filter(p=>p.thread), by=Object.fromEntries(__fm.parts.map(p=>[p.id,p])), prev=new Map(), n=1500;
 // pose of a part relative to its seat, in the frame of whatever carries it
 const rel=p=>{const m=p.mesh.matrix.clone(); if(p.link4)m.premultiply(p.link4.clone().invert()); return m.multiply(p.base.clone().invert())};
 for(let i=0;i<=n;i++){const q=i/n*0.9999; __fm.set(k+q);
  for(const p of S){
   if(!p.mesh.visible){prev.delete(p);continue}
   const T=by[p.thread.into], held=!!(T&&T.mesh.visible), W=rel(p), M=held?rel(T).invert().multiply(W):W, o=new Vector3().setFromMatrixPosition(p.base), h=new Vector3(...p.thread.h).transformDirection(p.base), at=o.clone().applyMatrix4(W), nut=o.clone().applyMatrix4(M); let a=prev.get(p); prev.set(p,{M,at:nut,held}); if(a&&a.held!==held)a=null; // motion as seen from the threaded part
   p.top=Math.max(p.topk===k?p.top:0,at.clone().sub(o).dot(h)); p.topk=k; if(!a)continue;
   const R=M.clone().multiply(a.M.clone().invert()), e=R.elements, c=(e[0]+e[5]+e[10]-1)/2, sn=new Vector3(e[6]-e[9],e[8]-e[2],e[1]-e[4]).multiplyScalar(.5), th=Math.atan2(sn.length(),c), d=nut.clone().sub(a.at), up=d.dot(h), side=d.clone().addScaledVector(h,-up).length();
   if(th<1e-4)continue;
   turned[p.id]??={turns:0,down:0}; const s=Math.sign(sn.dot(h)); turned[p.id].turns+=th/2/Math.PI; turned[p.id].down-=up;
   if(Math.abs(sn.dot(h))/sn.length()<.9999)say(p.id,'turns about a wrong axis',q);
   if(side>.01)say(p.id,'slides sideways while turning',q);
   const hi=Math.max(nut.clone().sub(o).dot(h),a.at.clone().sub(o).dot(h));
   if(hi<p.thread.engage-.01&&Math.abs(up-s*th/2/Math.PI*p.thread.pitch)>.02*Math.abs(up)+.002)say(p.id,'advance does not match the thread',q);
   const t=by[p.thread.into]; if(t){
    if(!t.mesh.visible||t.a<.95)say(p.id,'threaded part not there yet',q);
    else {const x=rel(t),off=new Vector3().setFromMatrixPosition(x),lat=new Vector3().setFromMatrixPosition(M.clone().multiply(new Matrix4())), z=at.clone().sub(o).sub(off), v=z.clone().addScaledVector(h,-z.dot(h)); if(v.length()>.05)say(p.id,'not in line with its hole',q); if(z.dot(h)<-.05)say(p.id,'pushed past its seat',q)}}
   if(!p.checked?.[k]){(p.checked??={})[k]=1; // free path for the head
    const u=new Vector3(Math.abs(h.x)<.9?1:0,Math.abs(h.x)<.9?0:1,0).cross(h).normalize(),v=h.clone().cross(u),g=p.mesh.geometry.boundingBox,r=Math.max(g.max.x,g.max.y)-.15,w=h.clone().transformDirection(p.link4??new Matrix4()),reach=Math.max(p.thread.len+6,p.top-at.clone().sub(o).dot(h));
    const head=Math.max(...['x','y','z'].map(c=>0),p.thread.h[2]>0?g.max.z:-g.min.z), O=__fm.parts.filter(x=>x!==p&&x.mesh.visible&&x.a>.95&&x.id!==p.thread.into);
    for(let j=0;j<8;j++){const s0=at.clone().addScaledVector(h,head+.05).addScaledVector(u,r*Math.cos(j*Math.PI/4)).addScaledVector(v,r*Math.sin(j*Math.PI/4)); if(p.link4)s0.applyMatrix4(p.link4);
     const H=new Raycaster(s0,w,0,reach).intersectObjects(O.map(x=>x.mesh)); if(H.length){ // a part that moves as one with the screw is not in its way
      const x=H[0].object.userData.part, f=()=>rel(x).invert().multiply(rel(p)).elements.slice(), n1=f(); __fm.set(k+(i-1)/n*0.9999); const n0=f(); __fm.set(k+q); if(n0.every((v,j)=>Math.abs(v-n1[j])<1e-4))continue;
      say(p.id,'path blocked by '+H[0].object.userData.part.id+' at '+H[0].distance.toFixed(1)+' mm',q)}}}
  }}
 return {bad,turned}}"""

with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True, args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"])
    pg = b.new_page(viewport={"width": 400, "height": 300})
    pg.goto(page.as_uri())
    pg.wait_for_function("window.__ready", timeout=20000)
    total = 0
    for ver in ("manual", "motor", "one") if sys.argv[2:3] in ([], ["both"]) else sys.argv[2:3]:
        pg.evaluate("v=>{__fm.version(v);__fm.parts.forEach(p=>{delete p.checked;delete p.topk})}", ver)
        names, fails, still = pg.evaluate("__fm.names"), 0, []
        # steps that put a screw in or take it out
        due = pg.evaluate("__fm.parts.filter(p=>p.thread&&!p.never&&__fm.present(p)).map(p=>[p.id,p.ev.filter(e=>(e.seat||(e.on&&!e.move&&!p.ev.some(x=>x.seat)))&&e.k<__fm.R).map(e=>e.k)])")
        for k in range(share - 1, pg.evaluate("__fm.R"), shares):
            r = pg.evaluate(JS, k)
            still += [f"{i} in {names[k]}" for i, ks in due if k in ks and i not in r["turned"]]
            fails += len(r["bad"])
            print("FAIL" if r["bad"] else "ok  ", ver, names[k], f"{len(r['turned'])} screws turned", flush=True)
            for why, q in r["bad"].items():
                print("      ", why, f"{q[0]} to {q[-1]}", flush=True)
        still += [f"{i}, in no step" for i, ks in due if not ks]
        print(ver, "never turned:", still or "none", flush=True)
        total += fails + len(still)
    b.close()
sys.exit(1 if total else 0)
