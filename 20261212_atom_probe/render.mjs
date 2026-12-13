import {chromium} from 'playwright-core'
import {createServer} from 'node:http'
import {readFileSync,writeFileSync} from 'node:fs'
import {spawn,execFileSync} from 'node:child_process'
import {once} from 'node:events'
const server=createServer((req,res)=>{
try{const f=req.url==='/'?'index.html':req.url.slice(1)
if(f.includes('..'))throw Error()
res.setHeader('Content-Type',f.endsWith('.m4a')?'audio/mp4':f.endsWith('.woff2')?'font/woff2':f.endsWith('.html')?'text/html':'text/javascript')
res.end(readFileSync(f))}catch{res.writeHead(404).end()}
}).listen(0,'127.0.0.1')
await once(server,'listening')
const browser=await chromium.launch({channel:'chrome',args:['--enable-gpu','--ignore-gpu-blocklist']})
try{
const page=await browser.newPage()
page.on('console',m=>console.log(m.text()))
page.on('pageerror',console.error)
await page.goto('http://127.0.0.1:'+server.address().port)
await page.waitForFunction(()=>window.draw!==undefined,null,{timeout:15000})
const frame=async t=>Buffer.from(await page.evaluate(t=>{draw(t);return document.querySelector('canvas').toDataURL('image/jpeg',.975).split(',')[1]},t),'base64')
if(process.argv.length>2){
for(const t of process.argv.slice(2))writeFileSync('/tmp/a'+t+'.jpg',await frame(+t))
}else{
const fps=Number(process.env.FPS||30)
const path=execFileSync('.venv/bin/python',['-c','import imageio_ffmpeg as f;print(f.get_ffmpeg_exe())']).toString().trim()
const p=spawn(path,['-loglevel','error','-y','-f','image2pipe','-vcodec','mjpeg','-framerate',String(fps),'-i','-','-threads','4','-vf','scale=in_range=pc:out_range=tv:out_color_matrix=bt709','-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709','-pix_fmt','yuv420p','-c:v','libx264','-preset','veryfast','-crf','15','-movflags','+faststart','music/picture.mp4'],{stdio:['pipe','inherit','inherit']})
for(let i=0;i<fps*100;i++){
if(i%fps===0)console.log(i/fps,Date.now())
if(!p.stdin.write(await frame(i/fps)))await once(p.stdin,'drain')
}
p.stdin.end();if((await once(p,'exit'))[0])throw Error('encode')
}
}finally{await browser.close();server.close()}
