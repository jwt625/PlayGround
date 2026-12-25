"""Clean capacity study (letters, scored at 4 samples per pixel) against the parameter-free prediction.

The 48 x 48 window on P pixels equals the 24 x 24 window on P / 2 pixels. Writes clean.json.
"""

import json

import numpy as np
from theory_ball import predict
from theory_lib import OUT
from theory_share import dim

src = OUT.parent / "study/capacity.jsonl"
out, seen = [], {}
for r in map(json.loads, src.read_text().splitlines()):
    p, L, k = r["pixels"], r["plates"], r["frames"]
    if p not in (128, 256):
        continue
    if (p, L, k) not in seen:
        d = dim(p // 2, 24, 4, L)
        seen[p, L, k] = [
            predict(L / 2 / k, p=p // 2, eta=0.05 / d, target=t, n=8 if p == 128 else 4, iters=200)["corr"]
            for t in ("glyphs", "blobs")
        ]
    g, b = seen[p, L, k]
    out.append(dict(pixels=p, plates=L, frames=k, load=r["load"], corr=r["corr"], corr_floor=r["corr_floor"],
                    corr_specific=r["corr_specific"], letters_theory=g, shapes_theory=b))  # fmt: skip
    print({a: round(v, 3) if isinstance(v, float) else v for a, v in out[-1].items()})
lo, hi = [o for o in out if o["load"] <= 0.75], [o for o in out if o["load"] > 0.75]
for name, s in (("load up to 0.75", lo), ("above", hi)):
    if s:
        print(name, len(s), "corr - letters_theory", np.mean([o["corr"] - o["letters_theory"] for o in s]).round(3))
sp = [o["corr_specific"] - o["shapes_theory"] for o in out if o["corr_specific"]]
print("specific - shapes_theory: mean abs", np.abs(sp).mean().round(3), "max", np.abs(sp).max().round(3), len(sp))
(OUT / "clean.json").write_text(json.dumps(out, indent=1))
