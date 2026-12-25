"""How far does one unchanging picture (the mean of the set) get? Correlation and best amplitude loss, no optics."""

import numpy as np
from theory_lib import append, blobs, corr, glyphs

for name, f in (("glyphs", glyphs), ("blobs", blobs)):
    for k in (4, 16, 64, 256):
        t = f(k, 48, 0)
        m = np.repeat(t.mean(0, keepdims=True), k, 0)
        a = np.sqrt(np.maximum(t, 0))
        append(
            "static.jsonl",
            dict(target=name, frames=k, corr=corr(m, t).mean(), loss=((a - a.mean(0)) ** 2).sum() / (a**2).sum()),
        )
