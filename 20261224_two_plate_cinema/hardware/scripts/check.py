"""Interference check between every pair of parts in several positions. Writes out/interference.json."""

import json
import sys
from pathlib import Path

from drive import MOVES, N_HOUR, N_MINUTE, lifts, parts

OUT = Path(__file__).resolve().parent.parent / "out"
# cam angle, hour plate angle, minute plate angle, description
STATES = [
    (0, 0, 0, "both plates seated"),
    (20, 0, 0, "minute plate rising"),
    (40, 0, 3, "minute plate up and half way through its turn"),
    (0, 0, 6, "minute plate seated one step on"),
    (0, 0, 222, "minute plate seated at minute 37"),
    (60, 0, 357, "hour plate rising, both moving"),
    (80, 15, 357, "both plates up, both half way through the turn"),
    (80, 30, 360, "both plates up at the new hour"),
    (0, 210, 0, "seated at seven o'clock"),
]
# positions that must collide, to show that the check can see a fault
CONTROLS = [(0, 15, 0, "control: hour plate dropped between two grooves"), (0, 0, 3, "control: minute plate dropped between two grooves")]


def volume(a, b):
    c = a.intersect(b)
    if c is None:
        return 0.0
    items = c if isinstance(c, (list, tuple)) else [c]
    return sum(getattr(i, "volume", 0.0) or 0.0 for i in items)


CACHE = {}


def check(state, tol=1e-4):
    """Pairs that moved together since an earlier state are not computed again."""
    ps = parts(*state)
    rel = {}
    boxes = [p.shape.bounding_box() for p in ps]
    hits, tested = [], 0
    for i in range(len(ps)):
        for j in range(i):
            a, b = boxes[i], boxes[j]
            if any(getattr(a.min, k) >= getattr(b.max, k) - 1e-6 or getattr(b.min, k) >= getattr(a.max, k) - 1e-6 for k in "XYZ"):
                continue
            tested += 1
            gi, gj = ps[i].group, ps[j].group
            if (gi, gj) not in rel:
                d = MOVES[gi].inverse() * MOVES[gj]
                rel[gi, gj] = tuple(round(x, 5) for v in (d.position, d.orientation) for x in v)
            key = (ps[i].name, ps[j].name, rel[gi, gj])
            if "spring" in key[0] + key[1]:
                key += (state[0],)
            if key not in CACHE:
                CACHE[key] = volume(ps[i].shape, ps[j].shape)
            v = CACHE[key]
            if v > tol:
                hits.append([ps[i].name, ps[j].name, round(v, 5)])
    return len(ps), tested, hits


def connected(state, touch=0.021):
    """Parts that do not touch, within the clearance given, a chain of parts that ends at the base plate. Should be empty."""
    ps = parts(*state)
    boxes = [p.shape.bounding_box() for p in ps]
    near = lambda a, b: all(getattr(a.min, k) <= getattr(b.max, k) + touch and getattr(b.min, k) <= getattr(a.max, k) + touch for k in "XYZ")
    todo, left = [next(i for i, p in enumerate(ps) if p.name == "Base plate")], set(range(len(ps)))
    left.discard(todo[0])
    while todo:
        i = todo.pop()
        for j in sorted(left):
            if near(boxes[i], boxes[j]) and ps[i].shape.distance_to(ps[j].shape) <= touch:
                left.discard(j)
                todo.append(j)
    return [ps[i].name for i in left]


if __name__ == "__main__":
    assert N_HOUR == 12 and N_MINUTE == 60
    states = STATES + CONTROLS if len(sys.argv) < 2 else [STATES[int(i)] for i in sys.argv[1:]]
    res = []
    for c, h, m, text in states:
        n, tested, hits = check((c, h, m))
        eh, em, ch, cm = lifts(c)
        res.append(dict(state=text, cam_deg=c, hour_deg=h, minute_deg=m, hour_cell_lift_mm=round(ch, 4), minute_cell_lift_mm=round(cm, 4),
                        parts=n, pairs_tested=tested, overlaps_mm3=hits))
        print(json.dumps(res[-1]), flush=True)
    if len(sys.argv) < 2:
        loose = {t: connected(s) for s, t in (((0, 0, 0), "seated"), ((80, 15, 357), "both lifted"))}
        print("unsupported parts", loose, flush=True)
        OUT.mkdir(exist_ok=True)
        (OUT / "interference.json").write_text(json.dumps(dict(threshold_mm3=1e-4, unsupported_parts=loose, states=res), indent=1))
