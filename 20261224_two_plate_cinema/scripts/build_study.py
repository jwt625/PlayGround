"""Collect study and verification outputs into web/data/study.json for the study page."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"


def load(p):
    return json.loads(p.read_text()) if p.exists() else None


def current(p, version):
    """Only accept results computed from the published plates."""
    d = load(p)
    if d and d.get("version") != version:
        print("STALE, left out:", p.name)
        return None
    return d


f = OUT / "study/capacity.jsonl"
if not f.exists():
    raise SystemExit("outputs/study/capacity.jsonl is missing")
cap = [json.loads(x) for x in f.read_text().splitlines()]
keep = ("pixels", "plates", "seed", "frames", "load", "corr", "corr_specific", "corr_floor", "psnr_db", "efficiency")
data = {
    "capacity": [{k: round(d[k], 4) if isinstance(d[k], float) else d[k] for k in keep} for d in cap],
    "tolerance": {},
    "reels": {},
    "verify": {},
    "drive": [load(OUT / f"study/clock_drive_{d}.json") for d in ("geared", "jump")],
}
for r in ("clock", "horse", "earth", "snow"):
    js = load(ROOT / f"web/data/{r}/reel.json")
    if not js:
        continue
    o = js["optics"]
    data["reels"][r] = {"title": js["title"], "frames": len(js["angles"]), "plates": len(js["angles"][0]),
                        "lasers": len(o["colors_um"]) or 1, "pixels": o["pixels"], "metrics": js["metrics"]}
    data["tolerance"][r] = current(OUT / f"study/tolerance_{r}.json", js.get("version"))
    data["verify"][r] = current(OUT / f"verify/{r}.json", js.get("version"))
(ROOT / "web/data/study.json").write_text(json.dumps(data))
print({k: len(v) for k, v in data.items()})
