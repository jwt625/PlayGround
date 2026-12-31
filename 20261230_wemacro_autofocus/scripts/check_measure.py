"""Popup of "Measure three things" on the built page: opens for all three, labels carry the numbers of the settings, no two labels overlap
at desktop and phone size, it turns by dragging, Esc, a click outside and the button close it, and the page behind stays as it was. Exits 1 on a failure.
Usage: uv run python scripts/check_measure.py [page.html] [folder for pictures]"""
import io
import signal
import sys
from pathlib import Path

import trimesh
import yaml
from PIL import Image, ImageChops
from playwright.sync_api import sync_playwright

signal.alarm(110)  # a hung browser must not outlive this
ROOT = Path(__file__).resolve().parents[1]
page = Path(sys.argv[1] if sys.argv[1:] and sys.argv[1] else ROOT / "outputs/xy-stage-assembly.html").resolve()
shots = Path(sys.argv[2]) if len(sys.argv) > 2 else None
P = {k: {n: x["v"] for n, x in s.items()} for k, s in yaml.safe_load((ROOT / "config/params.yaml").read_text()).items()}
S, B = P["stage"], P["base_plate"]
e, ins = S["size"] / 2, trimesh.load(ROOT / "cad/bought/insert_m3.stl").bounds
WANT = {
    "stage": [S["knob_d"], 2 * S["block_b"], S["block_c"][1] - S["block_c"][0], *(x - e for x in (*S["block_a"], *S["knob_a"]))],
    "plate": [B["thickness"], 2 * B["hole_x"], *(B["front_y"] - y for y in B["hole_y"]), 2 * B["foot_screw"][0], B["front_y"] - B["foot_screw"][1]],
    "insert": [2 * ins[1][0], ins[1][2] - ins[0][2]]}
RECTS = """()=>{const c=document.querySelector('#mbox .pic').getBoundingClientRect(),R=[...document.querySelectorAll('#mbox .lab')].map(x=>[x.textContent,x.getBoundingClientRect()]),o=[];
 R.forEach(([n,a],i)=>{if(a.left<c.left||a.right>c.right||a.top<c.top||a.bottom>c.bottom)o.push(n+' cut');R.slice(i+1).forEach(([m,b])=>{if(a.left<b.right&&b.left<a.right&&a.top<b.bottom&&b.top<a.bottom)o.push(n+' / '+m)})});return o}"""
INK = """()=>{const c=document.querySelector('#mbox canvas'),t=document.createElement('canvas');t.width=60;t.height=40;const g=t.getContext('2d',{willReadFrequently:true});
 document.querySelector('#mbox [data-r]').click();g.drawImage(c,0,0,60,40);const d=g.getImageData(0,0,60,40).data;let n=0;for(let i=3;i<d.length;i+=4)n+=d[i]>40;return n/2400}"""
STATE = "()=>JSON.stringify([scrollY,document.querySelector('#name').textContent,__fm.parts.map(p=>[p.id,p.mesh.visible,p.mesh.material.opacity,p.mesh.material.transparent,[...p.mesh.matrix.elements].map(x=>+x.toFixed(4))])])"
bad = 0


def say(name, ok, note=""):
    global bad
    bad += not ok
    print("ok  " if ok else "FAIL", name, note, flush=True)


with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True, args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"])
    for size, w, h in (("desktop", 1440, 900), ("phone", 390, 844)):
        pg = b.new_page(viewport={"width": w, "height": h}, device_scale_factor=2 if w < 500 else 1)
        errs = []
        pg.on("pageerror", lambda x, errs=errs: errs.append(str(x)))
        pg.on("console", lambda m, errs=errs: errs.append(m.text) if m.type == "error" else None)
        pg.goto(page.as_uri())
        pg.wait_for_function("window.__ready", timeout=20000)
        pg.evaluate("__fm.set(__fm.R+.5)")
        look = pg.screenshot()
        pg.evaluate("__fm.free();scrollTo(0,document.body.scrollHeight)")
        pg.wait_for_timeout(1200)
        before = pg.evaluate(STATE)
        for k, want in WANT.items():
            if w > 500:
                pg.hover(f"[data-m={k}]")
                say(f"{size} {k}: small picture on hover", pg.is_visible("#mpre img"))
            pg.click(f"[data-m={k}]")
            got = [float(x) for x in pg.locator("#mbox .lab b").all_inner_texts()]
            say(f"{size} {k}: labels carry the settings", len(got) == len(want) and all(abs(x - y) < 0.006 for x, y in zip(got, want)), str(got))
            hit = pg.evaluate(RECTS)
            say(f"{size} {k}: no label overlaps or is cut", not hit, str(hit or ""))
            ink = pg.evaluate(INK)
            say(f"{size} {k}: part is drawn", 0.08 < ink < 0.9, f"{ink:.0%} of the picture")
            if shots:
                shots.mkdir(parents=True, exist_ok=True)
                pg.screenshot(path=str(shots / f"{size}_{k}.png"))
            r, was = pg.locator("#mbox canvas").bounding_box(), pg.inner_html("#mbox svg")
            pg.mouse.move(r["x"] + r["width"] / 2, r["y"] + r["height"] / 2)
            pg.mouse.down()
            pg.mouse.move(r["x"] + r["width"] / 2 + 90, r["y"] + r["height"] / 2 - 25, steps=4)
            pg.mouse.up()
            say(f"{size} {k}: turns, labels stay apart", pg.inner_html("#mbox svg") != was and not pg.evaluate(RECTS), str(pg.evaluate(RECTS) or ""))
            if shots:
                pg.screenshot(path=str(shots / f"{size}_{k}_turned.png"))
            pg.mouse.wheel(0, -900)
            pg.keyboard.press("Escape")
            say(f"{size} {k}: Esc closes", not pg.is_visible("#mbox"))
        pg.click("[data-m=stage]")
        seen = []
        for k in ("plate", "insert"):
            pg.click(f"#mbox [data-v={k}]")
            seen.append(pg.locator("#mbox .lab").count())
        pg.keyboard.press("ArrowRight")
        say(f"{size}: switches between the three", seen == [len(WANT[k]) for k in ("plate", "insert")] and pg.get_attribute("#mbox .seg .on", "data-v") == "stage")
        pg.mouse.click(2, 2)
        say(f"{size}: click outside closes", not pg.is_visible("#mbox"))
        pg.click("[data-m=insert]")
        pg.click("#mbox [data-x]")
        say(f"{size}: button closes", not pg.is_visible("#mbox"))
        pg.mouse.move(2, 2)
        pg.wait_for_timeout(600)
        say(f"{size}: page is where it was, parts untouched", pg.evaluate(STATE) == before)
        pg.evaluate("__fm.set(__fm.R+.5)")
        a, c = (Image.open(io.BytesIO(x)).convert("RGB") for x in (look, pg.screenshot()))
        far = max(hi for _, hi in ImageChops.difference(a, c).getextrema())  # smoothed text can differ by 1 of 255 between two shots, also without the popup
        say(f"{size}: page scene draws the same picture", far <= 2, f"largest difference {far} of 255")
        say(f"{size}: no errors", not errs, str(errs or ""))
        pg.close()
    b.close()
sys.exit(1 if bad else 0)
