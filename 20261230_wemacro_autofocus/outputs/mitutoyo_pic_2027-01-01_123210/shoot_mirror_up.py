"""One picture at each rail position with the mirror already up (live view running), then copy. FOLDER name=um ..."""
import asyncio,json,pathlib,sys,time,urllib.request,urllib.error
sys.path.insert(0,'scripts')
import stack_run as sr, autofocus as af
from rail import PULSES_PER_UM as P,Rail
O=pathlib.Path(sys.argv[1]);J=sorted(((n,float(u)) for n,u in (a.split('=') for a in sys.argv[2:])),key=lambda x:x[1]);U='http://127.0.0.1:47655'
c=sr.StackCamera(U);cam=af.Camera(U)
def shoot():
    try: return json.load(urllib.request.urlopen(urllib.request.Request(U+'/shoot?live=1',method='POST'),timeout=40))
    except urllib.error.HTTPError as e: return json.load(e)
read_all=sr.read_log   # only the JPEGs over Wi-Fi
sr.read_log=lambda o:[r|{'files':[f for f in r['files'] if f['name'].endswith('JPG')]} if r['event']=='picture' else r for r in read_all(o)]
async def main():
    await sr.ready(c)
    async with Rail(600,lambda m:None,go_on=True) as r:
        await r.slow();await r.move_to(round((J[0][1]-sr.TAKE_UP)*P),0)
        try:
            for n,u in J:
                await r.move_to(round(u*P),.5)
                for t in range(6):
                    try: cam.live(60);await asyncio.to_thread(cam.grab,2,4);break
                    except (TimeoutError,OSError): await asyncio.sleep(3)
                await asyncio.sleep(3)
                c.allow(1);x=await asyncio.to_thread(shoot);c.allow(0)
                print(n,u,x['ok'],x.get('message',''),flush=True)
                if not x['ok']: raise SystemExit('stopped')
                sr.record(O,event='picture',um=u,target=n,mirror_up=True,files=x['files'],seconds=x['seconds'])
        finally: cam.live(0)
    for _ in range(5):
        await sr.ready(c)
        if not await asyncio.to_thread(sr.copy_all,c,O,lambda m:None): print('copied');return
asyncio.run(main())
