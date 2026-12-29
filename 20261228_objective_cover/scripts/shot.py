"""Stills of the page at exact states. uv run python scripts/shot.py 0.5,2.6 OUTDIR [WxH] [az,el] [page name]   (chapter index + progress)"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

page = Path(__file__).resolve().parents[1] / f"outputs/{sys.argv[5] if len(sys.argv) > 5 else 'objective-cover'}.html"
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
w, h = map(int, (sys.argv[3] if len(sys.argv) > 3 else "1600x900").split("x"))
az, el = map(float, (sys.argv[4] if len(sys.argv) > 4 else "0,0").split(","))
with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True, args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"])
    pg = b.new_page(viewport={"width": w, "height": h})
    pg.on("console", lambda m: print("console", m.type, m.text[:300]) if m.type in ("error", "warning") else None)
    pg.on("pageerror", lambda e: print("PAGEERROR", e, flush=True))
    pg.goto(page.as_uri())
    pg.wait_for_function("window.__ready", timeout=8000)
    pg.evaluate(f"Object.assign(__fm.user,{{az:{az},el:{el}}})")
    for s in sys.argv[1].split(","):
        print(s, pg.evaluate("x=>__fm.set(x)", float(s)))
        pg.wait_for_timeout(60)
        pg.screenshot(path=str(out / f"{w}_{float(s):06.3f}.png"))
    b.close()
