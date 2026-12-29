"""Interaction check on the built page, opened from disk: wheel, arrows, rail, orbit, Frame, info popover, Play, frame time, console errors.
Usage: uv run python scripts/check_page.py [page name]"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

page = Path(__file__).resolve().parents[1] / f"outputs/{sys.argv[1] if len(sys.argv) > 1 else 'objective-cover'}.html"
with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True, args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"])
    pg = b.new_page(viewport={"width": 1440, "height": 860})
    errs, net = [], []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.on("console", lambda m: errs.append(m.text) if m.type in ("error", "warning") else None)
    pg.on("request", lambda r: net.append(r.url) if r.url.startswith("http") else None)
    pg.goto(page.as_uri())
    pg.wait_for_function("window.__ready", timeout=8000)
    title = lambda: pg.inner_text("#config")  # noqa: E731
    t0 = title()
    pg.mouse.move(800, 400)
    pg.mouse.wheel(0, 3200)
    pg.wait_for_timeout(900)
    print("wheel moves", title() != t0, "|", title())
    for _ in range(3):
        pg.keyboard.press("ArrowRight")
        pg.wait_for_timeout(500)
    print("arrows ->", title())
    n = pg.locator("#rail button").count()
    seen = []
    for i in range(n):
        pg.locator("#rail button").nth(i).click()
        pg.wait_for_timeout(1100)
        seen.append(title())
    print("rail distinct titles", len(set(seen)), "of", n)
    pg.mouse.move(800, 400)
    pg.mouse.down()
    pg.mouse.move(950, 440)
    pg.mouse.up()
    print("orbit", pg.evaluate("[__fm.user.az,__fm.user.el]"))
    pg.click("#frame")
    print("frame reset", pg.evaluate("[__fm.user.az,__fm.user.el]"))
    pg.click("#info")
    print("info pinned", pg.locator("#pop").is_visible())
    pg.mouse.click(800, 600)
    print("info closed", not pg.locator("#pop").is_visible())
    print("links", pg.evaluate("[...document.querySelectorAll('#line a')].map(a=>a.getAttribute('href'))"))
    pg.evaluate("scrollTo(0,0)")
    pg.click("#play")
    ft = pg.evaluate("""()=>new Promise(r=>{const a=[];let l=performance.now();const f=t=>{a.push(t-l);l=t;a.length<900?requestAnimationFrame(f):(a.sort((x,y)=>x-y),r([a[450],a[890]]))};requestAnimationFrame(f)})""")
    print("play: median / 99% frame ms", [round(x, 1) for x in ft], "now at", title())
    print("errors", errs, "network", net)
    b.close()
