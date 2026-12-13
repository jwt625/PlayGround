import {build} from 'esbuild'
import {readFileSync,writeFileSync} from 'node:fs'
const result=await build({entryPoints:['film.js'],bundle:true,write:false,minify:true,legalComments:'inline'})
const html=readFileSync('index.html','utf8').replace(/fonts\/[A-Za-z0-9-]*.woff2/g,f=>'data:font/woff2;base64,'+readFileSync(f).toString('base64')).replace('music/mix.m4a','data:audio/mp4;base64,'+readFileSync('music/mix.m4a').toString('base64')).split('<script')[0]
writeFileSync('atom-probe-remix.html',html+'<script>\n'+result.outputFiles[0].text.replaceAll('</script>', '<\\/script>')+'\n</script>')
import {appendFileSync} from 'node:fs'
for(const path of ['fonts/OFL-PlayfairDisplay.txt','fonts/OFL-SourceSerif4.txt','node_modules/three/LICENSE']){
 appendFileSync('atom-probe-remix.html','\n<script type="text/plain">'+readFileSync(path,'utf8')+'</script>')
}
