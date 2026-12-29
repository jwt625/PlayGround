"""Coarse solve of one design variant, for design iteration. Appends a line to outputs/generations.jsonl.
Usage: uv run python scripts/iterate.py side|axial "note" key=value ...   (keys of the cover / side / axial blocks in params.yaml)"""
import contextlib
import io
import json
import sys

import cad
import fem

name, note, *kv = sys.argv[1:]
chg = {k: json.loads(v) for k, v in (a.split("=") for a in kv)}
for k, v in chg.items():
    (cad.S if name == "side" and k in cad.S else cad.A if name == "axial" and k in cad.A else cad.C)[k] = v
with contextlib.redirect_stdout(io.StringIO()):
    r = fem.run(name, 1.7, 1.1, "new", save=False)
on = r[r[:, 1] == cad.S["slide"]] if name == "side" else r
hold = max(-q[4] + cad.P["material"]["mu"][1] * (q[5] ** 2 - q[4] ** 2) ** 0.5 * (q[4] < -0.05) for q in r)
out = dict(cover=name, note=note, **chg, push_on_N=round(float(on[:, 7].max()), 1), pull_off_N=round(float(hold), 1),
           slide_N=round(float(r[-22 + 1, 7]), 1), spread_mm=round(float(r[:, 9].max()), 2), strain_pct=round(100 * float(r[:, 12].max()), 2),
           layer_stress_MPa=round(float(r[:, 14].max()), 1))
if name == "side":
    fx = on[:, 2]
    out["snap_in_N"] = round(float(-fx.min()), 1)
    c = [i for i in range(len(fx) - 1) if fx[i] < 0 <= fx[i + 1]]
    out["rest_offset_mm"] = round(float(on[c[-1], 0] - fx[c[-1]] * (on[c[-1] + 1, 0] - on[c[-1], 0]) / (fx[c[-1] + 1] - fx[c[-1]])), 2) if c else None
with open(cad.ROOT / "outputs/generations.jsonl", "a") as f:
    f.write(json.dumps(out) + "\n")
print(json.dumps(out))
