"""Does the purchase list cover the design? Compares needed counts with the parts list of each version, as the page shows both. Exits 1 on a gap.
Usage: uv run python scripts/check_purchase.py"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
rows = json.loads((root / "config/purchase.json").read_text())["rows"]
made = {b["name"].split(";")[0].split(":")[0] for f in ("bom", "bom_motor_stand", "bom_one_board") for b in json.loads((root / f"cad/{f}.json").read_text())["printed"]}
bad = 0
with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True, args=["--use-angle=metal"])
    pg = b.new_page()
    pg.goto((root / "outputs/xy-stage-assembly.html").as_uri())
    pg.wait_for_function("window.__ready", timeout=20000)
    for v in ("manual", "motor", "one"):
        count = lambda r, v=v: r.get(v, r["motor"])  # the one-board version only names what differs
        pg.evaluate("v=>__fm.version(v)", v)
        want = {re.sub(r"^(PLA), about .*", r"\1", k): n for k, n in pg.evaluate("__fm.shopping()") if k not in made}  # the weight follows the slicer
        left = Counter(want)
        for r in rows:
            if r.get("bom") and count(r):
                mine = [k for k in r["bom"] if k in want]
                got = sum(want[k] for k in mine)
                for k in mine:
                    left.pop(k)
                if got != count(r):
                    bad += 1
                    print("FAIL", v, r["name"], "list", count(r), "design", got)
        for k, n in left.items():
            bad += 1
            print("FAIL", v, "not on the list:", n, k)
        o = pg.evaluate("v=>__fm.order(v)", v)
        print(v, len(o), "lines,", len(want), "in the design, total", round(sum(x[4] or 0 for x in o if not x[6]), 2), "optional", round(sum(x[4] or 0 for x in o if x[6]), 2), "short packs", [x for x in o if x[2] < 1])
    b.close()
sys.exit(1 if bad else 0)
