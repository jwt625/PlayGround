"""Stills of the page at exact states.
uv run python scripts/shot.py 0.5,2.6 OUTDIR [WxH] [az,el] [page.html] [review state as JSON] [manual|motor|one]   (step index + progress)"""
import signal
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

signal.alarm(100)  # a hung browser must not outlive this
arg = dict(enumerate(sys.argv))
page = Path(arg.get(5) or Path(__file__).resolve().parents[1] / "outputs/xy-stage-assembly.html").resolve()
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
w, h = map(int, arg.get(3, "1600x900").split("x"))
az, el = map(float, arg.get(4, "0,0").split(","))
with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True, args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"])
    pg = b.new_page(viewport={"width": w, "height": h})
    pg.on("console", lambda m: print("console", m.type, m.text[:300]) if m.type in ("error", "warning") else None)
    pg.on("pageerror", lambda e: print("PAGEERROR", e, flush=True))
    pg.goto(page.as_uri())
    pg.wait_for_function("window.__ready", timeout=20000)
    if arg.get(7):
        pg.evaluate("v=>__fm.version(v)", arg[7])
    print("steps", pg.evaluate("__fm.names"), "never added:", pg.evaluate("__fm.orphans"))
    pg.evaluate(f"Object.assign(__fm.user,{{az:{az},el:{el}}});Object.assign(__fm.review,{arg.get(6) or '{}'},{{touched:true}})")
    for s in sys.argv[1].split(","):
        print(s, pg.evaluate("x=>__fm.set(x)", float(s)))
        if arg.get(6):
            pg.evaluate("__fm.redraw()")
        pg.wait_for_timeout(60)
        pg.screenshot(path=str(out / f"{w}_{float(s):06.3f}.png"))
    b.close()
