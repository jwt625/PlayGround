"""Print plates for the A1 mini. Printer, filament and process settings come unchanged from an existing Bambu Studio project,
except walls, infill and support (see SET).
Usage: uv run python scripts/plate_3mf.py <settings project.3mf>          (writes cad/plates)
       uv run python scripts/plate_3mf.py slice <settings project.3mf>    (print times and weights of all plates, test plates and the motorized stand;
                                                                          Bambu Studio command line, opens no window, sends nothing to a printer)"""
import datetime
import json
import math
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import trimesh

ROOT = Path(__file__).resolve().parents[1]
SET = {"wall_loops": "4", "sparse_infill_density": "25%", "enable_support": "0"}  # parts are shaped to print without support
# plate -> (part, x, y of the lower left corner on the 180 mm bed, turn in 90 deg steps)
PLATES = {
    "plate_1_adapter": [("adapter_plate", 5, 5, 0), ("carrier_chip", 114, 126, 0), ("board_jaw", 5, 126, 1), ("board_stop", 24, 126, 0), ("front_stop", 34, 126, 0), ("switch_cover", 44, 126, 0)],
    "plate_2_drive": [("motor_clamp", 4, 6, 0), ("motor_clamp", 4, 87, 0), ("knob_gear", 114, 6, 0), ("knob_gear", 114, 56, 0), ("motor_pinion", 114, 106, 0),
                      ("motor_pinion", 142, 106, 0), ("clamp_jaw", 114, 134, 0), ("clamp_jaw", 134, 134, 0), ("block_spacer", 154, 134, 0), ("block_spacer", 164, 134, 0),
                      ("switch_shim", 163, 8, 0), ("switch_shim", 163, 34, 0)],
    "plate_3_stand": [("stand_base", 4, 4, 0), ("tilt_rocker", 4, 101, 0), ("turntable", 114, 4, 0), ("carrier_osfp", 125, 68, 1), ("rim_clamp", 95, 105, 0), ("rim_clamp", 95, 121, 0), ("front_stop", 164, 68, 0)],
    "plate_4_box_samples": [("controller_box", 4, 4, 0), ("sample_plate", 4, 80, 0), ("carrier_board", 140, 78, 1)],
    "plate_5_pi": [("pi_box", 4, 4, 0), ("pi_cover", 4, 92, 0), ("carrier_qsfp", 120, 4, 1)]}
KEEP = ("Metadata/project_settings.config", "Metadata/filament_sequence.json")


def write(src, out, parts):
    names = list(dict.fromkeys(p[0] for p in parts))
    objs, items, conf, inst, boxes = [], [], [], [], []
    mesh = {}
    for i, n in enumerate(names, 1):
        m = trimesh.load(ROOT / f"cad/printed/{n}.stl")
        assert m.is_watertight and abs(m.bounds[0][2]) < 1e-3, n
        mesh[n] = (i, m)
        v = "".join(f'<vertex x="{a:.5f}" y="{b:.5f}" z="{c:.5f}"/>' for a, b, c in m.vertices)
        t = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in m.faces)
        objs.append(f'<object id="{i}" type="model"><mesh><vertices>{v}</vertices><triangles>{t}</triangles></mesh></object>')
        conf.append(f'<object id="{i}"><metadata key="name" value="{n}"/><metadata key="extruder" value="1"/>'
                    f'<part id="{i}" subtype="normal_part"><metadata key="name" value="{n}"/></part></object>')
    count = {}
    for n, x, y, q in parts:
        i, m = mesh[n]
        c, s = round(math.cos(q * math.pi / 2)), round(math.sin(q * math.pi / 2))
        lo, hi = m.bounds
        xs = [c * a - s * b for a in (lo[0], hi[0]) for b in (lo[1], hi[1])]
        ys = [s * a + c * b for a in (lo[0], hi[0]) for b in (lo[1], hi[1])]
        box = (x, y, x + max(xs) - min(xs), y + max(ys) - min(ys))
        assert box[2] <= 178 and box[3] <= 178, (n, box)
        for m2, b in boxes:
            assert box[0] >= b[2] + 2 or b[0] >= box[2] + 2 or box[1] >= b[3] + 2 or b[1] >= box[3] + 2, (n, box, m2, b)
        boxes.append((n, box))
        items.append(f'<item objectid="{i}" transform="{c} {s} 0 {-s} {c} 0 0 0 1 {x - min(xs):.4f} {y - min(ys):.4f} 0" printable="1"/>')
        inst.append(f'<model_instance><metadata key="object_id" value="{i}"/><metadata key="instance_id" value="{count.get(n, 0)}"/></model_instance>')
        count[n] = count.get(n, 0) + 1
    model = ('<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
             'xmlns:BambuStudio="http://schemas.bambulab.com/package/2021"><metadata name="Application">BambuStudio-02.09.02.65</metadata>'
             f'<metadata name="BambuStudio:3mfVersion">1</metadata><resources>{"".join(objs)}</resources><build>{"".join(items)}</build></model>')
    settings = ('<?xml version="1.0" encoding="UTF-8"?>\n<config>' + "".join(conf) + '<plate><metadata key="plater_id" value="1"/>'
                '<metadata key="plater_name" value=""/><metadata key="locked" value="false"/>' + "".join(inst) + "</plate></config>")
    with zipfile.ZipFile(src) as z, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as o:
        ps = json.loads(z.read(KEEP[0]))
        for k, v in SET.items():
            ps[k] = [v] * len(ps[k]) if isinstance(ps[k], list) else v
        o.writestr(KEEP[0], json.dumps(ps, indent=4))
        o.writestr(KEEP[1], z.read(KEEP[1]))
        o.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                   '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                   '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
        o.writestr("_rels/.rels", '<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
        o.writestr("3D/3dmodel.model", model)
        o.writestr("Metadata/model_settings.config", settings)
    print(out.name, count, {k: ps.get(k) for k in ("layer_height", "wall_loops", "sparse_infill_density", "enable_support", "nozzle_diameter", "filament_settings_id")})


STUDIO = "/Applications/BambuStudio.app/Contents/MacOS/BambuStudio"
MANUAL_ONLY = {"stand_base", "tilt_rocker", "turntable", "rim_clamp"}  # on plate 3, not needed for the motorized stand


def sliced(f):
    """Minutes with the start routine, and grams, as the slicer writes them into its file."""
    with tempfile.TemporaryDirectory() as d:
        log = subprocess.run([STUDIO, "--slice", "0", "--debug", "1", "--outputdir", d, "--export-3mf", "out.gcode.3mf", str(f)], capture_output=True, text=True, timeout=300, check=False)
        g = Path(d) / "plate_1.gcode"
        if not g.exists():
            raise SystemExit(f"{f}: not sliced, {log.stdout[-400:]}")
        head = g.read_text(errors="replace")[:20000]
    t = {u: int(n) for n, u in re.findall(r"(\d+)([dhms])", re.search(r"total estimated time: (.*)", head)[1])}
    return t.get("d", 0) * 1440 + t.get("h", 0) * 60 + t.get("m", 0) + t.get("s", 0) / 60, float(re.search(r"total filament weight \[g\] : ([\d.]+)", head)[1])


def slice_all(src):
    how = {"date": datetime.date.today().isoformat(), "how": "Bambu Studio command line, A1 mini, PLA Basic, 0.2 mm layers, 4 walls, 25 percent infill, no support"}
    row = lambda f, m, g: {"file": str(f), "minutes": round(m), "g": round(g, 1)}
    got = {}
    for f in [*(f"cad/plates/{k}.3mf" for k in PLATES), *sorted(str(x.relative_to(ROOT)) for d in ("test_pieces", "motor_stand/plates") for x in (ROOT / "cad" / d).glob("*.3mf"))]:
        got[f] = sliced(ROOT / f)
        print(f, f"{got[f][0]:.1f} min {got[f][1]:.1f} g", flush=True)
    with tempfile.TemporaryDirectory() as d:
        rest = Path(d) / "rest.3mf"
        write(src, rest, [p for p in PLATES["plate_3_stand"] if p[0] not in MANUAL_ONLY])
        rm, rg = sliced(rest)
    m3, g3 = got["cad/plates/plate_3_stand.3mf"]
    cut = {"parts": "stand_base, tilt_rocker, turntable, two rim_clamp", "minutes": round(m3 - rm), "g": round(g3 - rg, 1)}
    total = lambda k: (round(sum(v[0] for f, v in got.items() if f.startswith(k))), round(sum(v[1] for f, v in got.items() if f.startswith(k)), 1))
    m, g = total("cad/plates/")
    rows = [row(f, *v) for f, v in got.items() if "motor_stand/" not in f]
    (ROOT / "cad/plates/slicer.json").write_text(json.dumps({**how, "plates": rows, "minutes": m, "g": g}, indent=1))
    m, g = total("cad/motor_stand/")
    old = json.loads((ROOT / "cad/motor_stand/slicer.json").read_text())
    rows = [row(f, *v) for f, v in got.items() if "motor_stand/" in f]
    (ROOT / "cad/motor_stand/slicer.json").write_text(json.dumps({**how, "plates": rows, "minutes": m, "g": g, "g_per_cm3": old["g_per_cm3"], "manual_parts_not_needed": cut}, indent=1))
    print("not needed for the motorized stand", cut)


if __name__ == "__main__" and sys.argv[1] == "slice":
    slice_all(Path(sys.argv[2]).expanduser())
elif __name__ == "__main__":
    (ROOT / "cad/plates").mkdir(parents=True, exist_ok=True)
    for k, v in PLATES.items():
        write(Path(sys.argv[1]).expanduser(), ROOT / f"cad/plates/{k}.3mf", v)
