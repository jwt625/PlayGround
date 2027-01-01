"""raws.py FOLDER: copy every RAW of the folder that is not here yet (resumable, size checked)."""
import asyncio,pathlib,sys
sys.path.insert(0,'scripts')
import stack_run as sr
O=pathlib.Path(sys.argv[1]);c=sr.StackCamera('http://127.0.0.1:47655')
async def main():
    for _ in range(60):
        await sr.ready(c)
        try: left=await asyncio.to_thread(sr.copy_all,c,O,lambda m:print(m,flush=True))
        except (OSError,RuntimeError) as e: print('link:',e,flush=True);left=['?'];await asyncio.sleep(5)
        if not left: print('ALL COPIED');return
    print('NOT COMPLETE')
asyncio.run(main())
