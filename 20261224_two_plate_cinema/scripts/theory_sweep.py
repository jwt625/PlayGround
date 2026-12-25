"""Designs on the small CPU bench. uv run python scripts/theory_sweep.py <part>. Skips finished points."""

import sys
import time

import numpy as np
from theory_lib import Bench, angles, append, blobs, corr, design, glyphs, rows

F = "sweep.jsonl"
W = {64: (24, 18.0), 128: (24, 18.0)}


def run(p=64, plates=2, k=8, over=2, eta=0.05, frozen=0, iters=400, seed=0, smooth=0.4, target="glyphs", scramble=0):
    key = dict(
        p=p,
        plates=plates,
        frames=k,
        over=over,
        eta=eta,
        frozen=frozen,
        iters=iters,
        seed=seed,
        smooth=smooth,
        target=target,
    )
    if scramble:
        key["scramble"] = 1
    if any(r.get("scramble", 0) == scramble and all(r.get(a) == b for a, b in key.items()) for r in rows(F)):
        return
    t0 = time.time()
    win, cy = W[p]
    b = Bench(p, win, cy, over)
    if target == "glyphs":
        t = glyphs(k, win * over, seed)
    elif target == "blobs":
        t = blobs(k, win * over, seed)
    else:  # bright everywhere, independent levels between 0.25 and 1 per unit cell
        t = np.random.default_rng(7 + seed).uniform(0.25, 1, (k, win, win)).astype("float32")
        t = np.kron(t, np.ones((over, over), "float32"))
    beams = None
    if scramble:  # control: every picture gets its own random incident phase, so the K operators are unrelated
        r, ix = np.random.default_rng(99), b.index(0.0)
        beams = [(np.exp(2j * np.pi * r.random(p * p))[ix] * b.ap).astype("complex64") for _ in range(k)]
    free = [q >= frozen for q in range(plates)]
    _, es, loss = design(b, t, angles(k, plates), eta, iters, free=free, seed=seed, smooth=smooth, beams=beams)
    i = np.abs(es) ** 2
    load = k * win**2 / ((plates - frozen) * b.np_)
    append(
        F,
        key
        | dict(
            load=load,
            corr=corr(i, t).mean(),
            loss=loss,
            eta_got=i.sum((1, 2)).mean() / over**2,
            env=b.env,
            seconds=time.time() - t0,
        ),
    )


part = sys.argv[1]
KS = (1, 2, 4, 8, 16, 32, 64)
if part == "two":
    for k in KS:
        run(k=k)
if part == "three":
    for k in (2, 4, 8, 16, 32, 64):
        run(k=k, plates=3)
if part == "frozen":
    for k in KS[:-1]:
        run(k=k, frozen=1)
if part == "nyquist":
    for k in KS[:-1]:
        run(k=k, over=1)
        run(k=k, over=1, target="bright")
if part == "eta":
    for eta in (0.01, 0.02, 0.1, 0.2, 0.4):
        for k in (4, 16):
            run(k=k, eta=eta)
if part == "big":
    for k in (4, 16, 32, 64):
        run(p=128, k=k, iters=250)
if part == "big_dim":
    for k in (16, 64):
        run(p=128, k=k, iters=250, eta=0.0125)
if part == "effort":  # is the optimiser the limit?
    for f in (1, 0):
        for k in (8, 16, 32):
            for it, sm in ((400, 0.05), (2000, 0.4), (2000, 0.05)):
                if k * it <= 32000:
                    run(k=k, frozen=f, iters=it, smooth=sm)
if part == "seeds":
    for s in (1, 2):
        for k in KS[:-1]:
            run(k=k, seed=s)
            run(k=k, seed=s, frozen=1)
            if k > 1:
                run(k=k, seed=s, plates=3)
if part == "deep":
    run(k=128, iters=300)
    run(k=64, frozen=1)
    run(k=128, frozen=1, iters=300)
    run(k=128, plates=3, iters=200)
if part == "four":
    for k in (8, 16, 32, 64):
        run(k=k, plates=4, iters=300)
if part == "scramble":
    for k in (4, 8, 16, 32, 64, 128):
        run(k=k, scramble=1, iters=400 if k < 128 else 300)
if part in ("blobs", "blobs1"):
    for k in (2, 4, 8, 16, 32, 64, 128):
        run(k=k, target="blobs", scramble=int(part[5:] or 0), iters=400 if k < 128 else 300)
if part == "layers":
    for k in (4, 8, 16, 32, 64):
        run(k=k, target="blobs", scramble=1, frozen=1)
        run(k=k, target="blobs", scramble=1, plates=3, iters=400 if k < 64 else 300)
        run(k=k, target="blobs", plates=3, iters=400 if k < 64 else 300)
if part == "light":  # unrelated pictures, light share varied
    for eta in (0.005, 0.0125, 0.2, 0.4):
        for k in (4, 16, 64):
            run(k=k, target="blobs", eta=eta, iters=300)
if part == "nyquist2":
    for k in (4, 8, 16, 32, 64):
        run(k=k, over=1, target="blobs", scramble=1)
if part == "big_blobs":
    for k in (4, 16, 32):
        for eta in (0.05, 0.2):
            run(p=128, k=k, target="blobs", eta=eta, iters=250)
