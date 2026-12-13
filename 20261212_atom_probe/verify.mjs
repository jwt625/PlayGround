import {chromium} from 'playwright-core'
import {pathToFileURL} from 'node:url'
import {generate} from './data.js'
import assert from 'node:assert/strict'
for(const layer of [false,true]){
 const a=generate(layer)
 const counts=new Uint32Array(6)
 for(const e of a){
  counts[e.k]++
  assert(e.k>=0&&e.k<6&&Number.isFinite(e.tof)&&e.tof>0)
  assert(e.u**2+e.v**2<1)
  assert.equal(e.counts[e.k],counts[e.k])
  const L=.1*Math.sqrt(1+.16*(e.u**2+e.v**2))
  const mq=2*10000*(1e-9*e.tof/L)**2*1.60218e-19/1.66054e-27
  assert(Math.abs(mq-e.mass)<1e-6)
 }
 assert.equal(a.length,208934)
 console.log(layer?'stack':'device',counts)
}
const b=await chromium.launch({channel:'chrome',args:['--enable-gpu']})
const p=await b.newPage(),errors=[]
p.on('pageerror',e=>errors.push(e.message))
p.on('console',e=>{if(e.type()==='error')errors.push(e.text())})
await p.context().setOffline(true)
await p.goto(pathToFileURL(process.cwd()+'/atom-probe-remix.html').href)
await p.waitForFunction(()=>typeof window.draw==='function',null,{timeout:8000})
console.log(await p.evaluate(()=>[...document.fonts].map(f=>f.family+' '+f.status)))
for(const t of [1.5,4.2,8.9,12,16,23.999,24,30,35.98,36,39.69,39.75,41.99,42,44.55,46,50,54.1,61,67,70,75,82.6,85.2,86.5,90,91.5,91.6,91.8,92.2,93.5,94.4,96.5,97.3,92.25]){
 await p.locator('input').fill(String(t))
 const size=await p.evaluate(()=>document.querySelector('canvas').toDataURL('image/jpeg',.6).length)
 assert(size>40000)
}
await p.locator('button').click()
await p.waitForFunction(()=>document.querySelector("audio").currentTime>93.3,null,{timeout:6000})
assert.equal(await p.evaluate(()=>Math.round(document.querySelector("audio").duration)),100)
console.log(await p.locator('span').innerText())
await b.close()
assert.deepEqual(errors,[])
console.log('Playback checks passed')
import * as T from 'three'
import {addCarrier} from './carrier.js'
const post=new T.Group()
addCarrier(post,new T.MeshBasicMaterial(),new T.MeshBasicMaterial())
post.updateMatrixWorld()
for(let i=0;i<40;i++){
 const x=.93*Math.sin(i*17.6),z=.24*Math.cos(i*33.7)
 const ray=new T.Raycaster(new T.Vector3(x,1,z),new T.Vector3(0,-1,0))
 const hits=ray.intersectObjects(post.children)
 assert.equal(hits.length,1)
 assert(Math.abs(hits[0].point.y)<1e-6)
}
console.log('Carrier top has one face under each test ray')

// Every visible instrument should fit inside the shot after the one-beat reveal.
import {stage} from './stage.js'
const camera=new T.PerspectiveCamera(),update=stage([],[])(new T.Scene(),camera)
const q=new T.Vector3(),matrix=new T.Matrix4()
let checked=0,maxX=0,maxY=0
for(let frame=0;frame<222;frame++){
 const {gear,wide}=update(16*60/130+frame/30)
 if(wide<1)continue
 camera.updateMatrixWorld();gear.updateMatrixWorld()
 gear.traverse(o=>{
  if(!o.geometry||o.isInstancedMesh)return
  matrix.multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse).multiply(o.matrixWorld)
  const vertices=o.geometry.attributes.position
  for(let i=0;i<vertices.count;i++){
   q.fromBufferAttribute(vertices,i).applyMatrix4(matrix)
   maxX=Math.max(maxX,Math.abs(q.x))
   maxY=Math.max(maxY,Math.abs(q.y))
  }
 })
 checked++
}
assert(maxX<1&&maxY<1&&checked>195)
console.log('Equipment framing passed',checked,'wide frames',maxX,maxY)

// The pair and all three instruments plant on the musical accents. The last
// two bass hits are on the offbeats, while the hats continue on the beat.
import {rhythm,beatFrame,bpm,fps} from './rhythm.js'
let maxError=0
for(let i=0;i<32;i++){
 const beat=i+(i>=30?.5:0)
 const f=beatFrame(beat)
 const cue=rhythm(f/fps)
 assert(Math.abs(cue.b-beat)<1e-6)
 assert.equal(cue.rebound,0)
 assert.equal(cue.lean,i%2?-1:1)
 assert(cue.kick>=.69)
 assert.equal(update(f/fps).wide,beat<16?0:1)
 maxError=Math.max(maxError,Math.abs(f/fps-beat*60/bpm))
}
assert(maxError<=.5/fps)
assert.equal(rhythm(beatFrame(30)/fps).kick,0)
assert(rhythm(beatFrame(31)/fps).kick<.01) // Tail of the preceding offbeat.
console.log('All 32 landings aligned, maximum rounding error in ms:',(maxError*1e3).toFixed(2))
