"""Do the gears on the page run like real ones? Reads the placed meshes, not the animation code.
Every pair must keep its ratio (the stand's from config/motor_stand.yaml, the stage's from the teeth in config/params.yaml), turn the opposite way, never overlap, and really be in mesh:
the small gear turned a little either way with the big one held must run into it.
The knob gears with their clamp screw and nut must also miss every fixed part of their drive over the whole travel, at every angle. Both versions share these parts.
Exits 1 on a failure.
Usage: uv run python scripts/check_gears.py [page.html] [part ...]
Parts: stand (gears of the motorized stand), stage (motor and knob gears), hub_y, hub_x (knob gears against everything fixed). Different parts can run at the same time; without a name all run."""
import signal
import sys
from pathlib import Path

import manifold3d as mf
import numpy as np
import yaml
from playwright.sync_api import sync_playwright

signal.alarm(290)
NAMES = ("stand", "stage", "hub_y", "hub_x")
args = sys.argv[1:]
page = Path(args.pop(0) if args and args[0] not in NAMES else Path(__file__).resolve().parents[1] / "outputs/xy-stage-assembly.html").resolve()
if set(args) - set(NAMES):
    raise SystemExit(f"parts are: {', '.join(NAMES)}")
todo = args or NAMES
CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "config/motor_stand.yaml").read_text())


PAR = yaml.safe_load((Path(__file__).resolve().parents[1] / "config/params.yaml").read_text())
TRIP = PAR["switch"]["trip_at"]["v"]
Z1, Z2 = (PAR["drive"][k]["v"] for k in ("z_pinion", "z_gear"))


def ratio_of(axis):
    c = CFG["control"][axis] if "control" in CFG else CFG[axis]
    return float(c["gear_ratio"]["v"])


# small gear, big gear, part that carries both, teeth of the small one and ratio, slider that drives them, slider values, values held during the sweep
FULL = [i * 0.4 for i in range(901)]
PAIRS = [
    ("motor", "ms_tilt_pinion", "ms_sector", "ms_base", 16, ratio_of("tilt"), "tilt", [i * 0.1 for i in range(551)], {"turn": 45, "slide": 0}),
    ("motor", "ms_turn_pinion", "ms_table", "ms_tilt_plate", 16, ratio_of("turn"), "turn", FULL, {"tilt": 55, "slide": 0}),
    ("motor", "pinion_x", "gear_x", "motor_x", Z1, Z2 / Z1, "X", [i * 0.0025 for i in range(201)], {}),
    ("motor", "pinion_y", "gear_y", "motor_y", Z1, Z2 / Z1, "Y", [i * 0.0025 for i in range(201)], {}),
    ("manual", "pinion_x", "gear_x", "motor_x", Z1, Z2 / Z1, "X", [i * 0.0025 for i in range(201)], {}),
    ("manual", "pinion_y", "gear_y", "motor_y", Z1, Z2 / Z1, "Y", [i * 0.0025 for i in range(201)], {}),
]
MOVE = """([ver,ids,key,vals,hold])=>{__fm.version(ver);Object.assign(__fm.review,{cfg:'mpe',mag:'2x',X:0,Y:0,Z:44,explode:0},hold);
 const P=ids.map(i=>__fm.parts.find(p=>p.id===i));
 return vals.map(v=>{__fm.review[key]=v;__fm.set(__fm.R+0.99);return P.map(p=>p.mesh.matrix.elements.slice())})}"""
MESH = """id=>{const g=__fm.parts.find(p=>p.id===id).mesh.geometry;return [Array.from(g.attributes.position.array),Array.from(g.index.array)]}"""


def solid(raw):
    v, t = np.array(raw[0], np.float32).reshape(-1, 3), np.array(raw[1], np.uint32).reshape(-1, 3)
    u, inv = np.unique(np.round(v, 3), axis=0, return_inverse=True)
    t = inv.reshape(-1)[t]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    m = mf.Manifold(mf.Mesh(u.astype(np.float32), t.astype(np.uint32)))
    if m.is_empty():
        raise SystemExit(f"mesh is not closed: {m.status()}")
    return m


def spin(m):
    """rotation vector of a rotation matrix, radians"""
    c = np.clip((np.trace(m) - 1) / 2, -1, 1)
    w = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]]) / 2
    n = np.linalg.norm(w)
    return w / n * np.arctan2(n, c) if n > 1e-9 else w


bad = 0
with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True, args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"])
    pg = b.new_page(viewport={"width": 300, "height": 300})
    pg.goto(page.as_uri())
    pg.wait_for_function("window.__ready", timeout=20000)
    for ver, small, big, carrier, n1, want, key, vals, hold in PAIRS:
        if ("stand" if small.startswith("ms_") else "stage") not in todo:
            continue
        A, B = solid(pg.evaluate(MESH, small)), solid(pg.evaluate(MESH, big))
        fr = np.array(pg.evaluate(MOVE, [ver, [small, big, carrier], key, vals, hold]))
        fr = fr.reshape(len(vals), 3, 4, 4).transpose(0, 1, 3, 2)
        rel = [[np.linalg.inv(f[2]) @ f[i] for i in (0, 1)] for f in fr]
        turn, why, over = [0.0, 0.0], [], []
        axis = None
        for k in range(1, len(rel)):
            w = [spin(rel[k][i][:3, :3] @ rel[k - 1][i][:3, :3].T) for i in (0, 1)]
            if axis is None:
                axis = w[1] / np.linalg.norm(w[1])
            s = [float(x @ axis) for x in w]
            turn = [turn[i] + s[i] for i in (0, 1)]
            if abs(s[0] + s[1] * want) > 0.002 * abs(s[0]) + 1e-5:
                why.append(k)
        for k in range(len(rel)):
            over.append((A.transform(rel[k][0][:3]) ^ B.transform(rel[k][1][:3])).volume())
        play = []
        for sign in (1, -1):  # hold the big gear, turn the small one until the teeth meet
            for d in np.arange(0.25, 360 / n1, 0.25):
                a = np.radians(d) * sign
                K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
                R = np.eye(4)
                R[:3, :3] = np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
                M = rel[0][0].copy()
                c = M[:3, 3].copy()
                M[:3, 3] = 0
                M = R @ M
                M[:3, 3] = c
                if (A.transform(M[:3]) ^ B.transform(rel[0][1][:3])).volume() > 0.01:
                    play.append(float(d))
                    break
            else:
                play.append(None)
        ratio = turn[0] / turn[1]
        ok = [not why, max(over) < 0.01, all(x and x < 180 / n1 for x in play)]
        bad += ok.count(False)
        print("ok  " if all(ok) else "FAIL", ver, f"{small} on {big}:", f"ratio {ratio:.4f}, wanted {-want:g}{'' if ok[0] else f', wrong in {len(why)} of {len(rel) - 1} moves'};",
              f"largest overlap {max(over):.4f} mm3 in {len(over)} poses;", f"teeth meet after {play} degrees", flush=True)
    for ax in [n[-1] for n in NAMES[2:] if n in todo]:  # the knob turns 720 degrees per mm, so the steps are 9 degrees with an uneven offset: even steps would revisit the same few angles
        hub = [f"gear_{ax}", f"gear_{ax}_nut", f"gear_{ax}_screw"]
        rest = pg.evaluate("a=>__fm.parts.filter(p=>p.group==='drive_'+a&&!/^(gear|pinion)_/.test(p.id)).map(p=>p.id)", ax)
        ids = hub + rest
        M = {i: solid(pg.evaluate(MESH, i)) for i in ids}
        vals = [min(TRIP, -TRIP + 0.0125 * k + 0.0011 * (k % 7)) for k in range(round(2 * TRIP / 0.0125) + 1)]
        fr = np.array(pg.evaluate(MOVE, ["manual", ids, ax.upper(), vals, {"tilt": 0, "turn": 0, "slide": 0}])).reshape(len(vals), len(ids), 4, 4).transpose(0, 1, 3, 2)
        hits = {}
        for v, f in zip(vals, fr, strict=True):
            T = {i: M[i].transform(m[:3]) for i, m in zip(ids, f, strict=True)}
            B = {i: np.array(t.bounding_box()) for i, t in T.items()}
            for g in hub:
                for r in rest:
                    if r in (f"switch_{ax}", f"switch_in_{ax}") and abs(v) > TRIP - 5:
                        continue  # here the gear presses the lever, which is drawn released
                    if (B[g][:3] < B[r][3:]).all() and (B[r][:3] < B[g][3:]).all() and (o := (T[g] ^ T[r]).volume()) > 0.01:
                        hits.setdefault((g, r), []).append((v, o))
        bad += len(hits)
        print("FAIL" if hits else "ok  ", f"both gear_{ax} hub against {len(rest)} parts, {len(vals)} poses:", "clear" if not hits else "")
        for (g, r), h in hits.items():
            print(f"       {g} hits {r}, travel {h[0][0]:.2f} to {h[-1][0]:.2f} mm, up to {max(x[1] for x in h):.1f} mm3", flush=True)
    b.close()
sys.exit(1 if bad else 0)
