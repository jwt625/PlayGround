"""One controller board for all four motors: its box, cover and board, as a second choice in the motorized version. Writes only cad/one_board/, cad/manifest_one_board.json and cad/bom_one_board.json.
The Raspberry Pi tray and cover, their screws and the base plate screw are the ones of the manual version, in the same places.
Usage: uv run python scripts/cad_one_board.py                               parts, manifest, parts list
       uv run python scripts/cad_one_board.py plate <settings project.3mf>  print plate, then print times and weights, also of the other plates without the pieces this choice does not need"""
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

import cad_build as cb
import cad_drive as dr
import numpy as np
import trimesh
import yaml
from build123d import Compound, Part, export_step, export_stl
from cad_common import NS, ROOT, P, R, T, box, cyl, cylx, hexagon, prism, prism_x, prism_y, slot

RAW = yaml.safe_load((ROOT / "config/one_board_box.yaml").read_text())
C = NS({k: NS({n: e["v"] for n, e in sec.items()}) for k, sec in RAW.items()})
OUT = ROOT / "cad/one_board"
BD, PG, FS, BO = C.board, C.plug, C.fuse, C.box
BX, BY, BZ, BW = dr.BX, dr.BY, dr.BZ, dr.BW
RIM, PX, PT = BW + BZ, BO.panel_x, 3.0                       # rim as the first box, so the Pi tray sits where it sits in the manual version
AX, AY = BO.board_at
Z_BOARD = BW + BO.post                                       # underside of the board
Z_TOP = Z_BOARD + BD.t
LID = dr.LID_HOLES[:2]                                       # the third post would stand in the middle of the board
SLOTS = [(9.0, 32.7), (36.2, 61.0)]                          # motor leads, two plugs behind each
SW_SLOT = (-15.0, -3.5)                                      # switch leads
TIES = [(AX + x, 34.6) for x in BD.motor_x] + [(-9.0, 29.0), (30.0, -41.5), (72.0, -41.5)]


def one_box():
    y0, w = BO.y0, BW
    p = box(PX - PT, BX + w, y0 - w, BY + w, 0, RIM) - box(PX, BX, y0, BY, w, RIM + 1)
    p += box(8, 92, AY + BD.size[1] + 1.0, BY + 0.1, w - 0.1, 6.0)              # thick floor behind the ear carries the box; beside the board, not below its pins
    for x, y in LID:
        p += box(x - dr.POST, x + dr.POST, y - dr.POST, BY + 0.1, w - 0.1, RIM)
        p -= cyl(2.1, RIM - 7.2, RIM + 1, x, y)                                # M3 heat-set insert, as in the first box
    for x, y in BD.holes:
        p += cyl(3.0, w - 0.1, Z_BOARD, AX + x, AY + y)
        p -= cyl(1.05, 1.0, Z_BOARD + 1, AX + x, AY + y)                       # M2.5 screw cuts its thread, as under the Pi
    # tray: a ledge under its outer edge, two noses over it
    p += prism_x([(y0 - 0.1, RIM - 4.5), (y0, RIM - 4.5), (y0 + 2.3, RIM - 2.2), (y0 + 2.3, RIM), (y0 - 0.1, RIM)], 8, BX + 0.1)
    lo = RIM + BW + BO.hook_play - (dr.PI_Y0 - 8.4 - y0)                       # 45 degree underside, hook_play above the corner of the tray
    for a, b in BO.hooks:
        p += prism_x([(y0 - w, RIM - 0.1), (y0, RIM - 0.1), (y0, lo), (y0 + 1.6, lo + 1.6), (y0 + 1.6, lo + 2.4), (y0 - 0.6, lo + 3.6), (y0 - w, lo + 1.8)], a, b)
    p += box(SLOTS[0][1], SLOTS[1][0], BY - 3.0, BY + 0.1, 5.9, RIM)            # stiffer tooth between the two slots
    for a, b in SLOTS:
        p -= box(a, b, BY - 0.01, BY + w + 1, Z_TOP, RIM + 1)
    p -= box(*SW_SLOT, BY - 0.01, BY + w + 1, 10.0, RIM + 1)
    u = AY + BD.usb_y                                                          # USB-C plug through the end wall
    p -= box(BX - 1, BX + w + 1, u - 7, u + 7, Z_TOP + 1.6 - 5.0, Z_TOP + 1.6 + 5.0)
    for i in range(9):                                                         # air: in under the drivers and low in two walls, out through the slots in the floor of the Pi tray
        p -= slot(2.4, 8, -1, w + 1, AX + 8.5 + 5.5 * i, AY + 40, "y")
    for i in range(12):
        p -= box(9 + 7 * i, 11.4 + 7 * i, y0 - w - 1, y0 + 0.01, 7.0, 18.0)
    for i in range(4):
        p -= box(BX - 0.01, BX + w + 1, -36 + 6 * i, -33.6 + 6 * i, 7.0, 18.0)
    ex, ey = dr.EAR_X, dr.EAR_Y                                                # ear, as the first box: same free 1/4-20 hole of the base plate
    p += box(ex - 13, ex + 13, BY + 0.5, ey + 12, 0, 6)
    p -= slot(8.0, 6.0, -1, 7, ex, ey, "x")
    p -= prism([(ex - 14, ey + 3), (ex - 14, ey + 13), (ex - 4, ey + 13)], -1, 7)  # stays clear of the foot screw
    for x, y in BO.cover_screws:                                               # operator's end: hand switch, fuse, 24 V lead
        s = 1 if y > 0 else -1
        p += box(PX - 0.1, x + 3.2, *sorted((y - s * 3.2, (BY if s > 0 else y0) + s * 0.1)), w - 0.1, RIM)
        p -= cyl(1.05, RIM - 8, RIM + 1, x, y)
    yz = BO.switch_yz
    p -= cylx(6.25, PX - PT - 1, PX + 1, *yz) - box(PX - PT - 2, PX + 2, yz[0] - 0.7, yz[0] + 0.7, yz[1] - 7, yz[1] - 5.6)   # 12.5 hole with its key
    p -= box(PX - PT - 1, PX + 1, yz[0] - 6.25, yz[0] + 6.25, yz[1], RIM + 1)   # open at the top: the switch drops in
    (d, k, kw), (fy, fz) = FS.hole, BO.fuse_yz
    p -= cylx(d / 2 + 0.15, PX - PT - 1, PX + 1, fy, fz) + box(PX - PT - 1, PX + 1, fy - kw / 2 - 0.1, fy + kw / 2 + 0.1, fz - (k - d / 2) - 0.15, fz)
    p -= cylx(2.8, PX - PT - 1, PX + 1, *BO.lead_yz)
    x, y = PX + 7, BO.lead_yz[0]                                               # tie for the 24 V lead
    p -= box(x - 1, x + 1, y - 5, y - 3, -1, w + 1) + box(x - 1, x + 1, y + 3, y + 5, -1, w + 1)
    for x, y in TIES:                                                          # the plugs have no latch: every lead is tied down
        p -= box(x - 3.5, x - 1.5, y - 1.5, y + 1.5, -1, 7) + box(x + 1.5, x + 3.5, y - 1.5, y + 1.5, -1, 7)
    return p


def one_cover():
    """Closes the operator's end, printed upside down (y reversed). Two screws in front, a wedge under the edge of the Pi tray behind."""
    p = box(PX - PT, -BW - 0.2, -BY - BW, -BO.y0 + BW, 0, 2.0)
    for x, y in BO.cover_screws:
        p -= cyl(1.45, -1, 5, x, -y)
    p += box(PX + 0.3, PX + 2.3, -30.5, 37.5, 1.99, 4.0)                       # lip behind the panel
    e = -BW - 0.2
    return p + prism_y([(e - 5, 1.99), (e, 1.99), (e, 2.2), (e + 1.7, 3.9), (e + 1.7, 4.6), (e - 5, 4.6)], -28, 36)


# ---------------------------------------------------------------- bought parts
def lying(kind):
    """Plugs at the two long edges: place along x, pins, side."""
    return [(x, 4, 1) for x in BD.motor_x] + [(x, 2, -1) for x in BD.switch2_x] + [(x, 3, -1) for x in BD.switch3_x] + ([(BD.turn_own_x, 3, -1)] if kind == "own" else [])


def pcb(kind):
    """Board with the shapes that matter for the box; the small parts inside are placed by eye. Origin at the corner, z = 0 underside."""
    (bl, bw), r, t = BD.size, BD.corner, BD.t
    p = box(r, bl - r, 0, bw, 0, t) + box(0, bl, r, bw - r, 0, t)
    for x in (r, bl - r):
        for y in (r, bw - r):
            p += cyl(r, 0, t, x, y)
    for x, y in BD.holes:
        p -= cyl(1.35, -1, 3, x, y)
    up = lambda x0, x1, y0, y1, h: box(x0, x1, y0, y1, t - 0.01, t + h)
    for x, n, s in lying(kind):
        hw, ya = (2.5 * (n - 1) + PG.width) / 2, bw + BD.over_edge if s > 0 else -BD.over_edge
        p += up(x - hw, x + hw, *sorted((ya, ya - s * PG.mated[0])), PG.height) - box(x - hw + 0.8, x + hw - 0.8, *sorted((ya + s, ya - s * 7.0)), t + 0.8, t + PG.height - 0.8)
    if kind == "skr":
        x, y = BD.turn_skr
        p += up(x - 5, x + 5, y - 2.9, y + 2.9, 7.0) - box(x - 4.2, x + 4.2, y - 2.1, y + 2.1, t + 0.8, t + 8)
        p += up(73.5, 85, BD.power_y - 5.2, BD.power_y + 5.2, BD.above_skr)
    else:
        p += up(75, 85, BD.power_y - 5.2, BD.power_y + 5.2, 11.0) + up(66, 78, 22, 34, BD.above_own)
    for y in (BD.power_y - 2.5, BD.power_y + 2.5):
        p -= box(80, 86, y - 1.6, y + 1.6, t + 1.5, t + 5.5)
        p -= cyl(1.7, t + 7, t + 15, 80, y)
    u = BD.usb_y
    p += up(78, 86, u - 4.5, u + 4.5, 3.2) - box(80, 87, u - 3.9, u + 3.9, t + 0.6, t + 2.6)
    for x in BD.motor_x:
        p += up(x - 2.5, x + 2.5, 35, 40, 1.0)
    p += up(33, 40, 21, 28, 1.0)
    for x, n, s in lying(kind):                                                # solder pins
        for i in range(n):
            q = x + 2.5 * (i - (n - 1) / 2)
            p += box(q - 0.32, q + 0.32, *((bw - 7.5, bw - 6.9) if s > 0 else (6.9, 7.5)), -BD.below, 0.01)
    return p


def plugs(kind):
    """The ten XH plugs in their sockets, without the wires. Frame of the board."""
    p, t, out = Part(), BD.t, PG.mated[1] - PG.mated[0]
    for x, n, s in lying(kind):
        hw, ya = (2.5 * (n - 1) + PG.width) / 2 - 1.0, BD.size[1] + BD.over_edge if s > 0 else -BD.over_edge
        p += box(x - hw, x + hw, *sorted((ya + s * out, ya - s * 6.0)), t + 1.0, t + PG.height - 1.0)
    if kind == "skr":
        x, y = BD.turn_skr
        p += box(x - 4.0, x + 4.0, y - 1.9, y + 1.9, t + 1.0, t + PG.standing)
    return p


def fuse_holder():
    """Multicomp Pro CFH05 with its cap. Origin on the outer face of the panel, z out of the panel, key toward -y."""
    (cd, cl), (d, k, kw) = FS.cap, FS.hole
    p = cyl(cd / 2, 0, 1.6) + cyl(cd / 2 - 0.3, 1.5, cl) - box(-1, 1, -6.5, 6.5, cl - 1.5, cl + 1)
    p += cyl(d / 2, -8.0, 0.01) + box(-kw / 2, kw / 2, -(k - d / 2), 0, -6.8, 0.01) + cyl(5.6, -19.0, -7.9)
    return p + hexagon(16, -6.4, -PT) + box(-1.4, 1.4, -0.4, 0.4, -FS.behind, -18.9) + box(5.0, 6.4, -1.4, 1.4, -16.0, -13.0)


PRINTED = {"one_box": one_box, "one_cover": one_cover}
BOUGHT = {"board_skr": lambda: pcb("skr"), "board_own": lambda: pcb("own"), "plugs_skr": lambda: plugs("skr"), "plugs_own": lambda: plugs("own"), "fuse_holder": fuse_holder}

# ---------------------------------------------------------------- assembly
B = T(-P.base_plate.hole_x, P.base_plate.hole_y[0], 0) @ cb.basis((0, -1, 0), (0, 0, 1), (0, 0, 0)) @ T(-dr.EAR_X, -dr.EAR_Y, 0)
BM = B @ T(AX, AY, Z_BOARD)                                  # frame of the board
ITEMS = []


def add(pid, part, m, look, explode, name, cable=None):
    col, metal, rough = {**cb.METAL, "dark": ("#2b3038", 0.1, 0.6), "cream": ("#e4e0d4", 0.0, 0.6)}[look]
    own = part in PRINTED or part in BOUGHT
    e = {"id": pid, "name": name, "file": f"cad/{'one_board' if own else 'bought'}/{part}.stl", "kind": "printed" if part in PRINTED else "bought", "color": col, "metal": metal, "rough": rough,
         "pos": [round(float(v), 4) for v in m[:3, 3]], "rot": [[round(float(v), 6) for v in r] for r in m[:3, :3]], "group": "one_board", "qty": 1, "follows": None, "setup": "both", "step": 5,
         "explode": [float(v) for v in explode]}
    if cable:
        e["cable_exit"] = [{"pos": [round(float(v), 2) for v in (m @ np.array([*q, 1]))[:3]], "dir": [round(float(v), 3) for v in m[:3, :3] @ np.array(w, float)]} for q, w in cable]
    ITEMS.append(e)


def assembly():
    off, mid = np.array([-60.0, 0, 60]), Z_TOP + 4.0
    # leads: motors turn, stage X, stage Y, tilt; switches; USB-C; 24 V in
    exits = [((AX + x, BY + BW, mid), (0, 1, 0)) for x in BD.motor_x] + [((sum(SW_SLOT) / 2, BY + BW, 16.0), (0, 1, 0)), ((AX + 86, AY + BD.usb_y, Z_TOP + 1.6), (1, 0, 0)), ((PX - PT, *BO.lead_yz), (-1, 0, 0))]
    add("one_box", "one_box", B, "print", off, "Box for one controller board", exits)
    add("one_board", "board_skr", BM, "dark", off + [0, 0, 40], "Controller board for four motors, SKR Pico")
    for i, (x, y) in enumerate(BD.holes, 1):
        add(f"one_board_screw_{i}", "screw_m2.5x6", BM @ T(x, y, BD.t), "steel", off + [0, 0, 60], "M2.5 x 6 screw")
    add("one_plugs", "plugs_skr", BM, "cream", off + [0, 0, 60], "Ten plugs, JST XH")
    add("one_power_switch", "power_switch", B @ T(PX, *BO.switch_yz) @ cb.basis((0, -1, 0), (-1, 0, 0), (0, 0, 0)), "chrome", off + [0, 0, 60], "24 V motor power switch, NKK S1A")
    add("one_fuse", "fuse_holder", B @ T(PX - PT, *BO.fuse_yz) @ cb.basis((0, -1, 0), (-1, 0, 0), (0, 0, 0)), "plastic", off + [0, 45, 0], "Fuse holder with a 3 A fuse")
    add("one_cover", "one_cover", B @ T(0, 0, RIM + 2.0) @ R((1, 0, 0), 180), "print", off + [0, 0, 90], "Cover of the switch end, one board")
    for i, (x, y) in enumerate(BO.cover_screws, 1):
        add(f"one_cover_screw_{i}", "screw_m2.5x6", B @ T(x, y, RIM + 2.0), "steel", off + [0, 0, 110], "M2.5 x 6 screw")


def replaced():
    """Parts of the four Pololu boards that leave: ids in the first and in the motorized parts list. The Pi tray of the first list comes back, held by two screws."""
    man = [i["id"] for i in json.loads((ROOT / "cad/manifest_printed.json").read_text())]
    ms = json.loads((ROOT / "cad/manifest_motor_stand.json").read_text())
    out = [i for i in man if i in ("controller_box", "power_switch", "switch_cover", "lid_screw_3", "lid_insert_3") or i.startswith(("tic_", "cap_", "switch_cover_screw"))]
    return {"replaces_ids": out + [i["id"] for i in ms if i["group"] == "motor_stand_controller"], "back_ids": [i for i in man if i.startswith("pi_") or i in ("lid_screw_1", "lid_screw_2")]}


def bom():
    n = Counter(Path(i["file"]).stem for i in ITEMS)
    out = {"note": "Only what the one-board choice adds. It takes the place of four Pololu boards, their two boxes, capacitors and USB cables.",
           "printed": [{"name": next(i["name"] for i in ITEMS if i["file"].endswith(f"/{k}.stl")), "part": k, "qty": n[k], "file": f"cad/one_board/{k}.stl"} for k in PRINTED],
           "bought": [
               {"name": "Controller board for four motors, BIGTREETECH SKR Pico V1.0", "part": "board_skr", "qty": 1, "usd_each": 39.85, "url": "https://us.biqu.equipment/products/btt-skr-pico-v1-0", "date": "2026-12-30", "price_basis": "search result; the shop page refused our request (DevLog-009)"},
               {"name": "Kit of 2.5 mm plugs, JST XH type, with crimp contacts", "part": "plugs_skr", "qty": 1, "usd_each": 24.95, "url": "https://www.adafruit.com/product/4423", "date": "2026-12-30", "price_basis": "shop page"},
               {"name": "Fuse holder for the panel, 5 x 20 mm, Multicomp Pro CFH05", "part": "fuse_holder", "qty": 1, "usd_each": None, "gbp_each": 2.47, "url": "https://uk.farnell.com/multicomp-pro/cfh05/fuse-holder-enclosed-screw-250v/dp/1437178", "date": "2026-12-30", "price_basis": "search result, British shop; no US price seen"},
               {"name": "Fuse 3 A, 5 x 20 mm, slow", "qty": 1, "usd_each": None, "url": None, "date": None, "price_basis": "N/A"},
               {"name": "USB A to USB-C data cable, 0.3 m", "qty": 1, "usd_each": 3.95, "url": "https://www.adafruit.com/product/4473", "date": "2026-12-30", "price_basis": "shop page"}], "fasteners": []}
    if (OUT / "slicer.json").exists():
        out["print"] = json.loads((OUT / "slicer.json").read_text())
    return out


# ---------------------------------------------------------------- print plate
PLATE = [("one_box", 4, 4, 0), ("one_cover", 4, 124, 1)]
NOT_NEEDED = {"cad/plates/plate_1_adapter.3mf": {"switch_cover"}, "cad/plates/plate_4_box_samples.3mf": {"controller_box"}, "cad/motor_stand/plates/plate_1_motor_base.3mf": {"ms_driver_box"}}


def plate(src):
    """Writes the plate and slices it, and the three other plates without the pieces that this choice leaves out."""
    import cad_motor_stand as cm
    import plate_3mf as pl

    class Here:
        def __init__(self, d):
            self.d = d

        def __truediv__(self, q):
            return ROOT / q.replace("cad/printed", self.d)
    f = OUT / "plate_one_board.3mf"
    pl.ROOT = Here("cad/one_board")
    pl.write(src, f, PLATE)
    m, g = pl.sliced(f)
    out = {"plates": [{"file": str(f.relative_to(ROOT)), "minutes": round(m), "g": round(g, 1)}], "without": []}
    with tempfile.TemporaryDirectory() as d:
        for q, gone in NOT_NEEDED.items():
            stem, motor = Path(q).stem, "motor_stand" in q
            pl.ROOT = Here("cad/motor_stand" if motor else "cad/printed")
            pl.write(src, Path(d) / "rest.3mf", [p for p in (cm if motor else pl).PLATES[stem] if p[0] not in gone])
            m, g = pl.sliced(Path(d) / "rest.3mf")
            out["without"].append({"file": q, "parts": sorted(gone), "minutes": round(m), "g": round(g, 1)})
            print(out["without"][-1], flush=True)
    print(out["plates"])
    (OUT / "slicer.json").write_text(json.dumps(out, indent=1))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for n, f in {**PRINTED, **BOUGHT}.items():
        p = f()
        if not isinstance(p, Part):
            p = Part(p.wrapped) if hasattr(p, "wrapped") else Part(Compound(children=list(p)).wrapped)
        if n in PRINTED:
            assert len(p.solids()) == 1, f"{n}: {len(p.solids())} solids"
            export_step(p, str(OUT / f"{n}.step"))
        g = OUT / f"{n}.stl"
        export_stl(p, str(g), tolerance=0.04 if n in PRINTED else 0.08, angular_tolerance=0.25)
        m = trimesh.load(g, process=False)
        m.merge_vertices(digits_vertex=4)
        m.update_faces(m.nondegenerate_faces())
        if n in PRINTED:                                                       # the plate writer wants the corner at zero in z only
            assert abs(m.bounds[0][2]) < 1e-3
        m.export(g)
        print(f"{n:12s} {m.extents.round(1)} vol {p.volume / 1000:.1f} cm3 watertight {m.is_watertight}")
    assembly()
    (ROOT / "cad/manifest_one_board.json").write_text(json.dumps({"parts": ITEMS, **replaced()}, indent=1))
    (ROOT / "cad/bom_one_board.json").write_text(json.dumps(bom(), indent=1))
    print(len(ITEMS), "entries")


if __name__ == "__main__":
    main()
    if sys.argv[1:2] == ["plate"]:
        plate(Path(sys.argv[2]).expanduser())
        (ROOT / "cad/bom_one_board.json").write_text(json.dumps(bom(), indent=1))
