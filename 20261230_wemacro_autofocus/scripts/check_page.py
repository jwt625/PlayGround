"""Interaction check on the built page, opened from disk: wheel, arrows, rail, orbit, info popover, panel (resize, hide, remembered),
review controls, reduced motion, phone width, frame time, console errors, network. Prints one line per check, exits 1 on a failure.
Usage: uv run python scripts/check_page.py [page.html] [part ...]
Parts: story, review, motor, one, switch, panel, board, phone, frames. Without a name all run one after the other. Different parts can run at the same time, except frames: it measures speed, so run it alone."""
import json
import signal
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
bad = []


def say(name, ok, note=""):
    print("ok  " if ok else "FAIL", name, note, flush=True)
    if not ok:
        bad.append(name)


def title(pg):
    return pg.inner_text("#name")


def ready(pg):
    pg.wait_for_function("window.__ready", timeout=20000)


def click_step(pg, i, wait=900):
    b = pg.locator("#rail button").nth(i)
    r = b.bounding_box()
    pg.mouse.move(r["x"] + r["width"] - 4, r["y"] + r["height"] / 2)  # onto the dot, as a person does; on the table pages the hidden names take no clicks
    b.click()
    pg.wait_for_timeout(wait)


def rail(pg, name):
    """every step can be reached and has its own title"""
    seen, n = [], pg.evaluate("__fm.N")
    for i in range(n):
        click_step(pg, i, 700)
        seen.append(title(pg))
    say(f"{name}: rail reaches every step", len(set(seen)) == n, f"{len(set(seen))} of {n} {seen if len(set(seen)) < n else ''}")


INTERNAL = ("DevLog", ".stl", ".step", ".yaml", ".json", "undefined", "NaN", "_")


def words(pg, name):
    """words that must never reach the screen"""
    t = pg.evaluate("""()=>{let t='';for(let i=0;i<__fm.N;i++){__fm.set(i+.98);t+=document.body.innerText+' '+document.querySelector('#pop').textContent}__fm.free();return t}""")
    found = [w for w in INTERNAL if w in t]
    say(f"{name}: no internal words", not found, str(found))


PLATE = """()=>{const o=[];for(let i=__fm.R+1;i<__fm.N-2;i++){__fm.set(i+.98);const P=__fm.plates.filter(x=>x.a>.9);
  const g=new Set(P.map(x=>x.plate)),bad=P.filter(x=>{x.mesh.geometry.computeBoundingBox();const b=x.mesh.geometry.boundingBox.clone().applyMatrix4(x.mesh.matrix);return b.min.x<-90||b.max.x>90||b.min.y<-90||b.max.y>90}).map(x=>x.name);
  o.push([g.size,P.length,bad,__fm.parts.some(p=>p.mesh.visible)])}__fm.free();return o}"""


def plates(pg, name, beds):
    q = pg.evaluate(PLATE)
    say(f"{name}: one plate per step, then all, pieces inside the bed, rig out of the way", [x[0] for x in q] == [1] * beds + [beds] and sum(x[1] for x in q[:-1]) == q[-1][1] and not any(x[2] or x[3] for x in q), str([x[:2] for x in q]))


def story(pg):
    n = pg.evaluate("__fm.N")
    say("every part is used", not pg.evaluate("__fm.orphans"), str(pg.evaluate("__fm.orphans")))
    t0 = title(pg)
    pg.mouse.move(700, 500)
    for _ in range(4):
        pg.mouse.wheel(0, 900)
        pg.wait_for_timeout(120)
    pg.wait_for_timeout(700)
    say("wheel moves the story", title(pg) != t0, title(pg))
    pg.keyboard.press("ArrowRight")
    pg.wait_for_timeout(900)
    say("arrow key", True, title(pg))
    rail(pg, "manual")
    R = pg.evaluate("__fm.R")
    say("manual stand first, 19 steps, then 8 for the print plates, purchase list, open points", n == 29 and R == 18 and pg.evaluate("__fm.ver") == "manual")
    plates(pg, "manual", 7)
    words(pg, "manual")


def review(pg):
    R = pg.evaluate("__fm.R")
    click_step(pg, R, 1200)
    say("review", pg.evaluate("document.body.classList.contains('review')"))

    # review controls
    pg.mouse.move(700, 450)
    pg.wait_for_timeout(500)
    y = pg.evaluate("scrollY")
    pg.keyboard.down("Control")
    pg.mouse.wheel(0, -200)
    pg.keyboard.up("Control")
    pg.wait_for_timeout(200)
    say("Ctrl and wheel zooms in review", pg.evaluate("__fm.user.zoom") < 1 and pg.evaluate("scrollY") == y)
    pg.mouse.down()
    pg.mouse.move(800, 480)
    pg.mouse.up()
    say("orbit: drag right turns the near side right, drag down looks from higher", pg.evaluate("__fm.user.az") > 5 and pg.evaluate("__fm.user.el") > 1)
    pg.mouse.move(700, 450)
    pg.mouse.down(button="right")
    pg.mouse.move(740, 470)
    pg.mouse.up(button="right")
    say("pan", pg.evaluate("__fm.user.pan.length()") > 1)
    pg.click("#frame")
    say("reset view", pg.evaluate("__fm.user.zoom==1&&__fm.user.az==0&&__fm.user.pan.length()==0"))
    pg.wait_for_timeout(200)
    at = pg.evaluate("__fm.screen(__fm.parts.find(p=>/base_plate/.test(p.id)).box.getCenter(__fm.user.pan.clone()).toArray())")
    pg.mouse.move(*at)
    pg.wait_for_timeout(250)
    say("hover names a part", pg.locator("#tip").is_visible(), pg.inner_text("#tip") if pg.locator("#tip").is_visible() else "")
    for s in ("X", "Y", "Z", "explode"):
        pg.evaluate("s=>{const e=document.querySelector(`[data-s=${s}]`);e.value=e.max;e.dispatchEvent(new Event('input',{bubbles:true}))}", s)
    say("sliders", pg.evaluate("__fm.review.explode") == 1 and pg.evaluate("__fm.review.X") > 5)
    pg.click("[data-k=printed]")
    pg.wait_for_timeout(100)
    say("hide printed parts", not pg.evaluate("__fm.parts.some(p=>p.kind=='printed'&&p.mesh.visible)"))
    pg.click("[data-k=printed]")
    pg.click("[data-c=mpe]")
    pg.wait_for_timeout(200)
    say("switch setup", pg.evaluate("__fm.review.cfg") == "mpe" and pg.locator("[data-s=tilt]").is_enabled())

    pg.click("[data-m='5x']")
    pg.evaluate("for(const [s,v] of [['X',0],['Y',0],['turn',180],['tilt',55],['explode',0]]){const e=document.querySelector(`[data-s=${s}]`);e.value=v;e.dispatchEvent(new Event('input',{bubbles:true}))}")
    pg.wait_for_timeout(200)
    say("touching pose is flagged", pg.locator("#touch").is_visible(), pg.inner_text("#gap"))
    pg.click("#frame")
    pg.wait_for_timeout(200)
    say("home pose is clear", not pg.locator("#touch").is_visible() and "mm" in pg.inner_text("#gap"), pg.inner_text("#gap"))

    # the other module stand
    pg.click("[data-v=motor]")
    pg.wait_for_timeout(300)
    say("switch stand in review", pg.evaluate("__fm.ver") == "motor" and pg.evaluate("document.body.classList.contains('review')"), title(pg))
    say("motorized: every part is used", not pg.evaluate("__fm.orphans"), str(pg.evaluate("__fm.orphans")))
    say("only its own parts", pg.evaluate("(()=>{const on=__fm.parts.filter(p=>p.mesh.visible).map(p=>p.id);return on.includes('ms_table')&&!on.some(i=>/^(turntable|tilt_|stand_base|rim_|detent|lid_screw|pi_)/.test(i))})()"))
    lim = pg.evaluate("[...document.querySelectorAll('[data-s=tilt],[data-s=turn],[data-s=slide]')].map(e=>[e.dataset.s,+e.min,+e.max])")
    say("its slider ranges", {a: (b, c) for a, b, c in lim} == {"turn": (0, 360), "tilt": (0, 55), "slide": (-37, 37)}, str(lim))
    setp = "o=>{for(const s in o){const e=document.querySelector(`[data-s=${s}]`);e.value=o[s];e.dispatchEvent(new Event('input',{bubbles:true}))}}"
    pg.click("[data-m='2x']")
    pg.evaluate(setp, {"turn": 180, "tilt": 55, "slide": 25})
    pg.wait_for_timeout(200)
    say("refused pose is flagged", pg.locator("#touch").is_visible(), pg.inner_text("#touch"))
    pg.evaluate(setp, {"turn": 0, "slide": 37})
    pg.wait_for_timeout(200)
    say("allowed pose is not", not pg.locator("#touch").is_visible(), pg.inner_text("#gap"))
    mine = dict(pg.evaluate("__fm.shopping()"))
    shown = dict(pg.evaluate("[...document.querySelectorAll('#pbody .part[data-key]')].map(e=>[e.querySelector('span').textContent,+e.querySelector('b').textContent])"))
    say("parts list follows", all(shown.get(k) == v for k, v in mine.items()) and "Turntable, 80 teeth" in shown and "Turntable" not in shown)
    boms = [json.loads((ROOT / "cad" / f).read_text()) for f in ("bom.json", "bom_motor_stand.json")]
    motors, sw = [sum(b["qty"] for g in boms for b in g["bought"] if b["name"].startswith(x)) for x in ("NEMA 11", "Microswitch")]
    say("list agrees with the design files", mine.get("NEMA 11 motor 11HS20-0674S") == motors and sum(v for k, v in mine.items() if k.startswith("Microswitch")) == sw, f"{motors} motors, {sw} switches")


def motor(pg):
    pg.click("[data-v=motor]")
    pg.wait_for_timeout(400)
    m = pg.evaluate("__fm.N")
    pg.reload()
    ready(pg)
    pg.wait_for_timeout(600)  # the browser restores the old scroll position a little later
    click_step(pg, 0, 1200)  # the view glides over all the steps in between
    say("choice remembered", pg.evaluate("__fm.ver") == "motor")
    rail(pg, "motorized")
    words(pg, "motorized")
    plates(pg, "motorized", 10)
    click_step(pg, m - 2)
    box = pg.evaluate("(()=>{const s=document.querySelector('#sheet'),a=[...s.querySelectorAll('a')];return [a.length,a.every(x=>x.href.startsWith('https://')&&x.target==='_blank'&&x.rel.includes('noopener')),s.scrollHeight>s.clientHeight,s.querySelector('tfoot').textContent,s.scrollWidth<=s.clientWidth]})()")
    say("purchase list: links, scrolls, total", box[0] > 40 and box[1] and box[2] and "$" in box[3] and box[4], str(box))
    pie = pg.evaluate("['name','shop'].map(b=>['manual','motor'].map(v=>[__fm.slices(v,b).reduce((a,x)=>a+x.usd,0),__fm.order(v).reduce((a,x)=>a+(x[6]?0:x[4]??0),0)]))")
    say("both pies add up to the total", all(abs(x - y) < 0.01 for q in pie for x, y in q) and pg.locator("#sheet figure path").count() > 12, str(pie))
    pg.hover("#sheet figure path >> nth=1")
    say("slice names itself", "%" in pg.inner_text("#tip"), pg.inner_text("#tip"))
    pg.hover("#sheet .n >> nth=0")
    say("notes on hover", pg.locator("#tip").is_visible(), pg.inner_text("#tip")[:60])
    click_step(pg, m - 1)
    rows = pg.locator("#sheet .open tbody tr").count()
    say("open points", "Before you order" in pg.inner_text("#sheet") and 1 <= rows <= 7, f"{title(pg)}, {rows} rows")
    gap = pg.evaluate("(()=>{const s=document.querySelector('#sheet');return s.getBoundingClientRect().bottom-s.lastElementChild.getBoundingClientRect().bottom})()")
    say("box ends with its content", gap < 20, f"{gap:.0f} px below the table")
    click_step(pg, pg.evaluate("__fm.names.indexOf('Plate 3')"))
    say("motorized plate 3 lists what to leave out", "Leave out" in pg.inner_text("#pbody"), title(pg))
    pg.click("[data-v=manual]")
    pg.wait_for_timeout(400)
    say("same plate in the other version", title(pg).startswith("Plate 3"), title(pg))


def one(pg):
    """motorized with one board for all four motors, against the same with four boards"""
    say("no controller choice in the manual version", not pg.locator("[data-b=one]").is_visible())
    pg.click("[data-v=motor]")
    pg.wait_for_timeout(400)
    say("four boards unless chosen", pg.evaluate("[__fm.ver,__fm.N]") == ["motor", 40] and pg.locator("[data-b=one]").is_visible())
    click_step(pg, 8, 1200)
    pg.click("[data-b=one]")
    pg.wait_for_timeout(500)
    say("same step with the other controllers", pg.evaluate("[__fm.ver,__fm.names[8]]") == ["one", "Controllers"] and "One controller" in title(pg), title(pg))
    pg.reload()
    ready(pg)
    pg.wait_for_timeout(600)
    say("controller choice remembered", pg.evaluate("__fm.ver") == "one")
    click_step(pg, 0, 1200)
    say("one board: every part is used", not pg.evaluate("__fm.orphans"), str(pg.evaluate("__fm.orphans")))
    rail(pg, "one board")
    words(pg, "one board")
    plates(pg, "one board", 11)
    names = pg.evaluate("__fm.names")
    for plate, piece in (("Plate 1", "Cover of the switch end"), ("Plate 4", "Controller box"), ("Plate 6", "Second controller box")):
        click_step(pg, names.index(plate))
        t = pg.inner_text("#pbody")
        say(f"one board: {plate} leaves out the old piece", "Leave out" in t and piece in t.split("Leave out")[-1].split("Steps")[0])
    R = pg.evaluate("__fm.R")
    click_step(pg, R, 1200)
    ids = pg.evaluate("__fm.parts.filter(p=>p.mesh.visible).map(p=>p.id)")
    old = json.loads((ROOT / "cad/manifest_one_board.json").read_text())["replaces_ids"]
    say("one board: only its own parts", {"one_box", "one_board", "one_cover", "pi_box", "ms_table"} <= set(ids) and not set(old) & set(ids), str(set(old) & set(ids)))
    mine = dict(pg.evaluate("__fm.shopping()"))
    say("one board: list has one board, no old ones", sum(v for k, v in mine.items() if k.startswith("Controller board for four motors")) == 1 and not any("Tic T500" in k or "Capacitor" in k or "Micro-B" in k for k in mine))
    say("one board: same motors and switches", sum(v for k, v in mine.items() if k.startswith("NEMA")) == 4 and sum(v for k, v in mine.items() if k.startswith("Microswitch")) == 6)
    click_step(pg, len(names) - 2)
    sheet = pg.inner_text("#sheet")
    say("one board: purchase rows", all(x in sheet for x in ("SKR Pico", "Plug kit", "USB-C", "Fuse 3 A")) and "Tic T500" not in sheet)
    pie = pg.evaluate("['name','shop'].map(b=>[__fm.slices('one',b).reduce((a,x)=>a+x.usd,0),__fm.order('one').reduce((a,x)=>a+(x[6]?0:x[4]??0),0)])")
    say("one board: both pies add up to the total", all(abs(x - y) < 0.01 for x, y in pie) and f"{pie[0][1]:.2f}" in pg.inner_text("#sheet tfoot"), str(pie))
    click_step(pg, len(names) - 1)
    say("one board: open points", 1 <= pg.locator("#sheet .open tbody tr").count() <= 7)
    pg.click("[data-b=motor]")
    pg.wait_for_timeout(500)
    say("back to four boards", pg.evaluate("[__fm.ver,__fm.N]") == ["motor", 40], title(pg))
    pg.click("[data-v=manual]")
    pg.wait_for_timeout(400)
    say("manual version has no trace of it", pg.evaluate("[__fm.ver,__fm.N]") == ["manual", 29])


def switch(pg):
    R = pg.evaluate("__fm.R")
    pg.click("[data-v=motor]")
    pg.wait_for_timeout(400)
    click_step(pg, 4, 500)
    s0, y0 = title(pg), pg.evaluate("__fm.names[4]")
    pg.click("[data-v=manual]")
    pg.wait_for_timeout(400)
    say("a shared step stays put", title(pg) == s0, y0)
    say("back to the manual steps", pg.evaluate("__fm.N") == 29)
    click_step(pg, R, 1200)
    pg.mouse.move(700, 450)
    pg.mouse.wheel(0, 900)
    pg.wait_for_timeout(900)
    say("plain wheel goes on from review to the plates", pg.evaluate("!document.body.classList.contains('review')") and "plate" in title(pg).lower(), title(pg))
    click_step(pg, R)


def panel(pg):
    click_step(pg, pg.evaluate("__fm.R"), 1200)
    pg.keyboard.press("ArrowLeft")
    pg.wait_for_timeout(700)
    say("leave review", not pg.evaluate("document.body.classList.contains('review')"))
    pg.hover("#info")
    say("info on hover", pg.locator("#pop").is_visible())
    pg.click("#info")
    pg.mouse.move(700, 700)
    pg.wait_for_timeout(300)
    say("info pinned", pg.locator("#pop").is_visible())
    pg.mouse.click(700, 700)
    say("info closes", not pg.locator("#pop").is_visible())
    w0 = pg.locator("#panel").bounding_box()["width"]
    pg.mouse.move(1440 - w0, 500)
    pg.mouse.down()
    pg.mouse.move(1440 - w0 - 80, 500, steps=4)
    pg.mouse.up()
    w1 = pg.locator("#panel").bounding_box()["width"]
    say("panel resizes", w1 > w0 + 60, f"{w0:.0f} -> {w1:.0f}")
    pg.reload()
    ready(pg)
    say("width remembered", abs(pg.locator("#panel").bounding_box()["width"] - w1) < 2)
    pg.click("#ptoggle")
    pg.reload()
    ready(pg)
    say("hidden remembered", not pg.locator("#panel").is_visible())
    pg.click("#ptoggle")


def board(pg):
    """the controller board: pictures, zoom, marks, notes, closing"""
    pics = ["above", "motor_side", "usb_side", "bare_top", "bare_bottom", "top_copper", "ground", "power", "bottom_copper"]
    say("board: nothing decoded before it opens", pg.evaluate("[document.querySelectorAll('#bbox img').length,document.querySelectorAll('script[id^=board-]').length]") == [0, len(pics)])
    where = "[__fm.ver,scrollY]"
    for v in ("motor", "manual"):
        pg.click(f"[data-v={v}]")
        pg.wait_for_timeout(400)
        say(f"board: button there, {v} stand", pg.locator("#boardview").is_visible())
    y = pg.evaluate(where)
    pg.click("#boardview")
    say("board: opens", pg.locator("#bbox").is_visible() and pg.inner_text("#bbox h1") == "Controller board")
    pg.wait_for_function("__fm.board.imgs.above?.naturalWidth>0")
    say("board: only the shown picture is decoded", pg.locator("#bbox img").count() == 1)
    for v in pics:
        pg.click(f"[data-view={v}]")
        pg.wait_for_function("v=>__fm.board.imgs[v].complete", arg=v)
        ok = pg.evaluate("v=>{const i=__fm.board.imgs[v],a=i.getBoundingClientRect(),b=document.querySelector('#bbox .pic').getBoundingClientRect();return [i.naturalWidth>1500,Math.abs(a.width/a.height/(i.naturalWidth/i.naturalHeight)-1)<.005,a.left>=b.left&&a.right<=b.right&&a.top>=b.top&&a.bottom<=b.bottom,[...document.querySelectorAll('#bbox img')].filter(x=>!x.hidden).length==1]}", v)
        say(f"board: picture {v.replace('_', ' ')}", all(ok), "" if all(ok) else str(ok))
    # zoom about the pointer, pan, kept for all views with the same outline
    pg.click("[data-view=above]")
    b = pg.locator("#bbox .pic").bounding_box()
    x, y1 = b["x"] + b["width"] * 0.3, b["y"] + b["height"] * 0.4
    at = "([X,Y])=>{const f=__fm.board.frame(),b=document.querySelector('#bbox .pic').getBoundingClientRect();return [(X-b.left-f.x)/f.s,(Y-b.top-f.y)/f.s,f.s]}"
    a = pg.evaluate(at, [x, y1])
    pg.mouse.move(x, y1)
    pg.mouse.wheel(0, -400)
    pg.wait_for_timeout(200)
    c = pg.evaluate(at, [x, y1])
    say("board: wheel zooms at the pointer", c[2] > a[2] * 1.2 and abs(a[0] - c[0]) < 0.05 and abs(a[1] - c[1]) < 0.05, f"{a[2]:.1f} -> {c[2]:.1f} px per mm")
    pg.mouse.down()
    pg.mouse.move(x + 60, y1 + 30, steps=4)
    pg.mouse.up()
    d = pg.evaluate(at, [x + 60, y1 + 30])
    say("board: drag moves it", abs(d[0] - c[0]) < 0.05 and abs(d[1] - c[1]) < 0.05 and d[2] == c[2])
    keep = []
    for v in ("bare_top", "top_copper", "bottom_copper", "motor_side", "above"):
        pg.click(f"[data-view={v}]")
        keep.append(pg.evaluate("[__fm.board.cam().z,__fm.board.cam().x,__fm.board.cam().y]"))
    say("board: same place in the next view, side views on their own", keep[0] == keep[1] == keep[2] == keep[4] and keep[3] == [1, 0, 0] and keep[0][0] > 1)
    pg.click("[data-fit]")
    say("board: reset view", pg.evaluate("__fm.board.cam()") == {"z": 1, "x": 0, "y": 0})
    # marks
    names = []
    for m in pg.locator("#bbox .mk").all():
        r = m.bounding_box()
        pg.mouse.move(r["x"] + r["width"] / 2, r["y"] + r["height"] / 2)
        pg.wait_for_timeout(30)
        names.append(pg.inner_text("#bbox .note b") == m.get_attribute("aria-label"))
    say("board: every mark names itself", len(names) == 29 and all(names), f"{sum(names)} of {len(names)}")
    r = pg.locator("[data-area=mcu]").bounding_box()
    pg.mouse.click(r["x"] + r["width"] / 2, r["y"] + r["height"] / 2)
    pg.mouse.move(b["x"] + 5, b["y"] + 5)
    say("board: click keeps the note", "Microcontroller" in pg.inner_text("#bbox .note"))
    pg.mouse.click(b["x"] + 5, b["y"] + 5)
    say("board: click beside it closes the note", not pg.locator("#bbox .note").is_visible() and pg.evaluate("__fm.board.cam().z") == 1)
    pg.hover("#bbox table .n >> nth=0")
    say("board: details on hover", pg.locator("#bbox .note").is_visible(), pg.inner_text("#bbox .note")[:50])
    t = pg.inner_text("#bbox") + pg.evaluate("[...document.querySelectorAll('#bbox [data-n],#bbox [aria-label],#bbox [title]')].map(e=>[e.dataset.n,e.ariaLabel,e.title].join(' ')).join(' ')")
    for m in pg.locator("#bbox .mk").all():
        m.focus()
        pg.evaluate("document.activeElement.click()")
        t += pg.inner_text("#bbox .note")
    say("board: no internal words", not [w for w in INTERNAL if w in t], str([w for w in INTERNAL if w in t]))
    say("board: facts and open points", all(w in t for w in ("85 x 56 mm", "0.45 A stage and tilt, 0.25 A turn", "A2 A1 B1 B2", "10.4 mm", "76 \u00b0C", "0 rule errors", "469 of 469", "Not ordered, not built", "Before ordering", "SKR Pico", "F1 and D4")))
    w0 = pg.locator("#bbox .side").bounding_box()["width"]
    pg.mouse.move(1440 - w0, 500)
    pg.mouse.down()
    pg.mouse.move(1440 - w0 - 60, 500, steps=3)
    pg.mouse.up()
    say("board: panel resizes", abs(pg.locator("#bbox .side").bounding_box()["width"] - w0 - 60) < 3)
    pg.click("[data-panel]")
    say("board: panel hides", not pg.locator("#bbox .side").is_visible())
    pg.click("[data-panel]")
    pg.keyboard.press("ArrowRight")
    pg.keyboard.press("Escape")
    pg.wait_for_timeout(300)
    say("board: Escape closes, the page behind has not moved", not pg.locator("#bbox").is_visible() and pg.evaluate(where) == y)
    pg.evaluate("location.hash='#controller-board'")
    pg.wait_for_timeout(300)
    say("board: opens by link", pg.locator("#bbox").is_visible())
    pg.click("#bbox [data-x]")
    pg.wait_for_timeout(200)
    say("board: closes, link cleared", not pg.locator("#bbox").is_visible() and pg.evaluate("location.hash") == "")


def frames(pg):
    pg.evaluate("scrollTo(0,0)")
    pg.click("#play")
    ft = pg.evaluate("""()=>new Promise(r=>{const a=[];let l=performance.now();const f=t=>{a.push(t-l);l=t;a.length<1200?requestAnimationFrame(f):(a.sort((x,y)=>x-y),r([a[600],a[1188],a[1199]]))};requestAnimationFrame(f)})""")
    say("frame time", ft[0] < 18 and ft[1] < 40, f"median {ft[0]:.1f} ms, 99% {ft[1]:.1f} ms, worst {ft[2]:.0f} ms, reached: {title(pg)}")


def phone(ph):
    say("phone: no sideways scroll", ph.evaluate("document.documentElement.scrollWidth<=innerWidth"))
    say("phone: all buttons in the bar fit", ph.evaluate("[...document.querySelectorAll('#bar button')].every(b=>{const r=b.getBoundingClientRect();return r.left>=0&&r.right<=innerWidth})"))
    ph.tap("#boardview")
    ph.wait_for_function("__fm.board.imgs.above?.naturalWidth>0")
    ph.tap("[data-area=driver_x]")
    say("phone: board opens, tap names a part", "Motor driver, stage X" in ph.inner_text("#bbox .note") and ph.evaluate("document.querySelector('#bbox .sc').scrollWidth<=document.querySelector('#bbox .sc').clientWidth&&document.documentElement.scrollWidth<=innerWidth"))
    ph.tap("#bbox [data-x]")
    ph.tap("#next")
    ph.wait_for_timeout(300)
    say("phone: next step", ph.inner_text("#name") != "")
    ph.tap("#ptoggle")
    say("phone: panel opens", ph.locator("#panel").is_visible())
    ph.tap("[data-v=motor]")
    ph.wait_for_timeout(300)
    say("phone: switch stand", ph.evaluate("__fm.ver") == "motor" and ph.evaluate("document.documentElement.scrollWidth<=innerWidth"), ph.inner_text("#name"))
    ph.tap("[data-b=one]")
    ph.wait_for_timeout(300)
    say("phone: one board", ph.evaluate("__fm.ver") == "one" and ph.evaluate("document.documentElement.scrollWidth<=innerWidth"), ph.inner_text("#name"))


PARTS = {"story": story, "review": review, "motor": motor, "one": one, "switch": switch, "panel": panel, "board": board, "phone": phone, "frames": frames}


def run(part, page):
    signal.alarm(100)
    print(f"-- {part}", flush=True)
    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome", headless=True, args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"])
        small = {"viewport": {"width": 390, "height": 844}, "has_touch": True, "is_mobile": True, "device_scale_factor": 2, "reduced_motion": "reduce"}
        pg = b.new_context(**(small if part == "phone" else {"viewport": {"width": 1440, "height": 860}})).new_page()
        errs, net = [], []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.on("console", lambda m: errs.append(m.text) if m.type in ("error", "warning") else None)
        pg.on("request", lambda r: net.append(r.url) if r.url.startswith(("http", "ws")) else None)
        pg.goto(page.as_uri())
        ready(pg)
        PARTS[part](pg)
        say("no errors", not errs, str(errs[:5]))
        say("no network", not net, str(net[:5]))
        b.close()


if __name__ == "__main__":
    args = sys.argv[1:]
    file = Path(args.pop(0)) if args and args[0] not in PARTS else ROOT / "outputs/xy-stage-assembly.html"
    if set(args) - set(PARTS):
        raise SystemExit(f"parts are: {', '.join(PARTS)}")
    for x in args or PARTS:
        run(x, file.resolve())
    sys.exit(1 if bad else 0)
