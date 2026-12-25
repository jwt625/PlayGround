"""Can it be put together? Slides every group along the beam from 40 mm away into place, in assembly order, and checks it against
everything already there. Writes out/assembly.json."""

import json
from pathlib import Path

from build123d import Pos
from check import volume
from drive import parts

OUT = Path(__file__).resolve().parent.parent / "out"
OFFSETS = [0.2, 0.5, 1, 2, 3, 4.5, 6, 8, 10, 13, 16, 20, 25, 32, 40]
UP, DOWN = 1, -1                      # side it comes from: above or below
GLASS_HOUR = ["Hour cell", "Hour seat ball", "Hour magnet", "Hour plate"]
GLASS_MIN = ["Minute cell", "Minute seat ball", "Minute magnet", "Minute plate"]
HOUR_SUB = ["Hour elevator", "Hour lift pin", "Hour bearing inner", "Hour bearing outer", "Hour bearing balls", "Hour carrier", "Hour drive pin", "Hour carrier nut"]
MIN_SUB = ["Minute elevator", "Minute lift pin", "Minute bearing inner", "Minute bearing outer", "Minute bearing balls", "Minute carrier",
           "Minute carrier nut", *GLASS_MIN, "Minute lift screw"]
LID = ["Lid", "Exit window", "Minute motor", "Minute motor shaft", "Minute pinion"]
CAM = ["Bottom plate", "Entry window", "Lift motor", "Lift motor shaft", "Lift motor screw", "Lift pinion", "Thrust washer", "Thrust ball cage", "Thrust balls",
       "Lift cam", "Cam guide ring", "Cam housing"]
BENCH = {
    "hour gear unit": [(["Hour elevator", "Hour lift pin"], UP), (["Hour bearing inner", "Hour bearing outer", "Hour bearing balls"], UP),
                       (["Hour carrier", "Hour drive pin"], UP), (["Hour carrier nut"], DOWN)],
    "minute gear unit": [(["Minute elevator", "Minute lift pin"], UP), (["Minute bearing inner", "Minute bearing outer", "Minute bearing balls"], UP),
                         (["Minute carrier"], DOWN), (["Minute carrier nut"], UP), (GLASS_MIN, DOWN), (["Minute lift screw"], DOWN)],
    "lid unit": [(["Lid"], UP), (["Exit window"], UP), (["Minute motor", "Minute motor shaft"], UP), (["Minute pinion"], DOWN)],
    "cam unit": [(["Bottom plate"], UP), (["Entry window"], DOWN), (["Lift motor", "Lift motor shaft"], DOWN), (["Lift motor screw"], UP), (["Lift pinion"], UP),
                 (["Thrust washer"], UP), (["Thrust ball cage"], UP), (["Thrust balls"], UP), (["Cam housing"], UP), (["Cam guide ring"], UP), (["Lift cam"], UP)],
}
MAIN = [(["Base plate"], UP), (["Hour guide bush", "Minute guide bush"], UP), (["Fixed plate hub", "Fixed plate"], UP), (["Hub screw"], DOWN), (["Hour groove ring"], UP),
        (["Hour ring screw"], DOWN), (["Hour motor", "Hour motor shaft"], DOWN), (["Lower post"], UP), (["Post screw"], DOWN), (HOUR_SUB, UP), (["Hour pinion"], UP),
        (GLASS_HOUR, UP), (["Hour spring"], UP), (["Bridge plate", "Minute groove ring", "Minute ring screw"], UP), (["Upper post"], UP), (MIN_SUB, UP),
        (["Minute spring"], UP), (["Dust cover"], UP), (LID, UP), (["Lid screw"], UP), (CAM, DOWN), (["Leg"], DOWN)]


def base(name):
    return name.rstrip("0123456789").strip()


def run(title, steps, ps):
    placed, res = [], []
    for names, side in steps:
        new = [p for p in ps if base(p.name) in names]
        assert {base(p.name) for p in new} == set(names), names
        worst = {}
        for z in OFFSETS:
            for a in new:
                s = Pos(0, 0, side * z) * a.shape
                ba = s.bounding_box()
                for b, bb in placed:
                    if any(getattr(ba.min, k) >= getattr(bb.max, k) - 1e-6 or getattr(bb.min, k) >= getattr(ba.max, k) - 1e-6 for k in "XYZ"):
                        continue
                    v = volume(s, b.shape)
                    if v > 1e-4:
                        worst[f"{a.name} / {b.name}"] = max(worst.get(f"{a.name} / {b.name}", 0), round(v, 4))
        res.append(dict(step=names, side="above" if side == UP else "below", blocked_by_mm3=worst))
        print(title, names, worst or "clear", flush=True)
        placed += [(p, p.shape.bounding_box()) for p in new]
    return res


if __name__ == "__main__":
    ps = parts()
    listed = {n for names, _ in MAIN for n in names}
    assert listed == {base(p.name) for p in ps}, listed ^ {base(p.name) for p in ps}
    out = {t: run(t, s, ps) for t, s in BENCH.items()}
    out["final assembly"] = run("final assembly", MAIN, ps)
    # wrong on purpose: the hour cell cannot come from below. Shows that the check can see a blocked path
    out["control, must be blocked"] = run("control", [(["Base plate", "Hour groove ring"], UP), (GLASS_HOUR, DOWN)], ps)
    (OUT / "assembly.json").write_text(json.dumps(out, indent=1))
