"""Frames of the page's own scroll play as a 1080 square. uv run python scripts/capture_square.py OUTDIR --seconds 30 --fps 60 [--part 0/3] [--at 1.2,6.5] [--css 675]"""
import argparse
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path)
ap.add_argument("--seconds", type=float, default=30)
ap.add_argument("--fps", type=int, default=60)
ap.add_argument("--part", default="0/1")
ap.add_argument("--at", help="times in s, stills only")
ap.add_argument("--range", help="first:last frame, for tests")
ap.add_argument("--wait", type=int, default=1, help="repaint and wait two display frames before each grab; without it Chrome drops the panel text")
ap.add_argument("--css", type=int, default=675, help="viewport side in CSS px; output is always 1080 px")
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
page = Path(__file__).resolve().parents[1] / "outputs/objective-cover.html"
SPAN = [0.8, 1, 1.7, 1.7, 2.1, 1.2, 1.2, 1]  # checked against the page below
n = round(a.seconds * a.fps)
i, m = map(int, a.part.split("/"))
frames = [round(float(t) * a.fps) for t in a.at.split(",")] if a.at else range(n * i // m, n * (i + 1) // m)

if a.range:
    frames = range(*map(int, a.range.split(":")))


def progress(f):  # same constant scroll speed as the Play button
    y = min(1, f / (n - 1)) * sum(SPAN)
    k = 0
    while k < len(SPAN) - 1 and y >= sum(SPAN[: k + 1]):
        k += 1
    return min(k + (y - sum(SPAN[:k])) / SPAN[k], len(SPAN))


with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True, timeout=20000, args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"])
    pg = b.new_page(viewport={"width": a.css, "height": a.css}, device_scale_factor=1080 / a.css)
    pg.on("pageerror", lambda e: print("PAGEERROR", e, flush=True))
    pg.goto(page.as_uri())
    pg.wait_for_function("window.__ready", timeout=8000)
    assert abs(pg.evaluate("document.getElementById('track').offsetHeight/innerHeight-1") / 2.3 - sum(SPAN)) < 0.01, "spans changed"
    pg.add_style_tag(content="#bar,#info{display:none!important} *{transition:none!important} #meter{bottom:4vh!important}")
    t0 = time.time()
    for f in frames:
        pg.evaluate("x=>__fm.set(x)", progress(f))
        pg.evaluate("()=>{const e=document.getElementById('linetext');if(e.textContent.endsWith(' Scroll.'))e.textContent=e.textContent.slice(0,-8)}")
        if a.wait:
            pg.evaluate("()=>{const d=document.querySelector('#meter dl');d.style.transform=d.style.transform?'':'translateZ(0)';return new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))}")
        pg.screenshot(path=str(a.out / f"{f:05d}.jpg"), type="jpeg", quality=95)
    print(f"{len(frames)} frames, {(time.time() - t0) / len(frames):.3f} s each", flush=True)
    b.close()
