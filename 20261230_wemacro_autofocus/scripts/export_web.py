"""Pack every part the CAD manifests list into web/data/model.js for the scrolling assembly page.
Usage: uv run python scripts/export_web.py [root folder holding cad/ and config/]   (default: this project) [--draft]
--draft only warns when a print plate is older than its part, for a look at the assembly before the plates are written again.
Rerun after any CAD change, then `node web/build.mjs`."""
import base64
import gzip
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import trimesh
import yaml
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

HERE = Path(__file__).resolve().parents[1]
DRAFT = "--draft" in sys.argv
ARGS = [a for a in sys.argv[1:] if a != "--draft"]
ROOT = Path(ARGS[0]).resolve() if ARGS else HERE
CREASE = 28
SCREW = re.compile(r"(screw|_bolt)(_\d+)?$")
PITCH = {2: 0.4, 2.5: 0.45, 3: 0.5, 4: 0.7, 5: 0.8, 6.35: 1.27}  # mm per turn, ISO coarse and 1/4-20
# rig screws that get turned on the page: head side of the axis in the part's own frame, thread engaged at the seat
INTO = {"ms_table_bolt": "ms_table_nut"}  # a hex bolt sits in its pocket like a nut: name the part it is turned into
RIG_THREAD = {"slider_mount_screw": {"h": [0, 0, -1], "pitch": 1.27, "engage": 6, "len": 14, "into": "slider_base_block"},   # 14 mm shank through the 8 mm base plate
              "carriage_clamp_2_screw": {"h": [0, 0, 1], "pitch": 1.27, "engage": 6, "len": 14, "into": "carriage_clamp_2"}}


def crease_split(V, T, deg=CREASE):
    """Split vertices along creases so averaged normals stay sharp there."""
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    m = len(T)
    a = T.ravel()
    b = T[:, [1, 2, 0]].ravel()
    ca = np.arange(3 * m)
    cb = (np.arange(3 * m).reshape(m, 3)[:, [1, 2, 0]]).ravel()
    face = np.repeat(np.arange(m), 3)
    key = np.minimum(a, b).astype(np.int64) * len(V) + np.maximum(a, b)
    o = np.argsort(key, kind="stable")
    same = np.flatnonzero(key[o][1:] == key[o][:-1])
    e, f = o[same], o[same + 1]
    ok = np.einsum("ij,ij->i", n[face[e]], n[face[f]]) > np.cos(np.radians(deg))
    e, f = e[ok], f[ok]
    flip = a[e] != a[f]
    fa, fb = np.where(flip, cb[f], ca[f]), np.where(flip, ca[f], cb[f])
    i, j = np.concatenate([ca[e], cb[e]]), np.concatenate([fa, fb])
    _, lab = connected_components(coo_matrix((np.ones(len(i)), (i, j)), shape=(3 * m, 3 * m)), directed=False)
    _, first, inv = np.unique(lab, return_index=True, return_inverse=True)
    return a[first], inv.reshape(-1, 3)


def pack(path):
    m = trimesh.load(path, force="mesh")
    m.merge_vertices(digits_vertex=4)
    m.update_faces(m.nondegenerate_faces())
    src, T = crease_split(m.vertices.view(np.ndarray), m.faces.view(np.ndarray))
    V = m.vertices.view(np.ndarray)[src]
    # order vertices by first use: index deltas become small and gzip well
    order = np.unique(T.ravel(), return_index=True)
    rank = np.empty(len(V), int)
    rank[order[0][np.argsort(order[1])]] = np.arange(len(order[0]))
    W = np.empty_like(V)
    W[rank] = V
    T = rank[T]
    lo, hi = W.min(0), W.max(0)
    s = max((hi - lo).max(), 1e-6)
    q = np.round((W - lo) / s * 65535).astype("<u2")
    blob = q.T.tobytes() + T.astype("<u4" if len(W) > 65535 else "<u2").tobytes()
    return {"nv": len(W), "nt": len(T), "lo": np.round(lo, 5).tolist(), "s": round(float(s), 6),
            "hi": np.round(hi, 5).tolist()}, blob


def threads(rows, others=()):
    """Axis, pitch and engaged thread length of every fastener that is turned in, from its own mesh frame and what its shank passes through."""
    placed, setup = {}, {}
    rig = json.loads((ROOT / "cad/manifest_rig.json").read_text())
    base = [r for r in (rig if isinstance(rig, list) else rig["parts"]) if r["id"] == "base_plate"]  # its threaded holes take the adapter
    for r in [*base, *others, *rows]:
        m = trimesh.load(ROOT / r["file"], force="mesh").copy()
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = np.array(r["rot"], float).reshape(3, 3), r["pos"]
        placed[r["id"]] = m.apply_transform(T)
        setup[r["id"]] = r.get("setup") or "both"
    for r in rows:
        if not SCREW.search(r["id"]):
            continue
        stem = Path(r["file"]).stem
        size = 6.35 if "quarter" in stem else float(re.search(r"m(\d(?:\.\d)?)x", stem)[1])
        h, at = np.array(r["rot"], float).reshape(3, 3)[:, 2], np.array(r["pos"], float)
        shank = -float(trimesh.load(ROOT / r["file"]).bounds[0][2])
        u = np.cross(h, [1, 0, 0] if abs(h[0]) < 0.9 else [0, 1, 0])
        u /= np.linalg.norm(u)
        v, ts, first = np.cross(h, u), np.arange(0.15, shank, 0.3), None
        ring = [np.cos(a) * u + np.sin(a) * v for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
        o, d = np.repeat([at - h * t for t in ts], 8, 0), np.tile(ring, (len(ts), 1))
        for name, m in placed.items():
            if {setup[name], setup[r["id"]]} >= {"10x", "mpe"}:  # never on the stage at the same time
                continue
            if SCREW.search(name) or INTO.get(r["id"], name) != name or np.any(o.max(0) < m.bounds[0] - 1) or np.any(o.min(0) > m.bounds[1] + 1):
                continue
            loc, ray, _ = m.ray.intersects_location(o, d, multiple_hits=False)
            if not len(ray):
                continue
            rad = np.full(len(o), 99.0)
            rad[ray] = np.linalg.norm(loc - o[ray], axis=1)
            rad = np.median(rad.reshape(-1, 8), 1)
            hit = np.flatnonzero((rad > 0.35 * size) & (rad < size / 2 + 0.05))  # a hole no wider than the thread holds the thread
            if len(hit):
                t = float(ts[hit[0]]) - 0.15
                if first is None or t < first:
                    first, into = t, name
        if first is None:
            raise SystemExit(f"{r['id']}: no threaded hole, nut or insert around its shank")
        r["thread"] = {"h": [0, 0, 1], "pitch": PITCH[size], "engage": round(shank - first, 2), "len": round(shank, 2), "into": into}


# print plates in the order shown: file, version, short and full name. Minutes and grams come from `plate_3mf.py slice`
PLATES = [
    ("cad/test_pieces/test_plate_stage.3mf", "both", "Knob test plate", "Knob test plate: try on the real stage"),
    ("cad/test_pieces/test_plate_manual.3mf", "both", "Test plate", "Test plate: inserts, lock nut, stage gears"),
    ("cad/test_pieces/test_plate_motor.3mf", "motor", "Stand test plate", "Stand test plate: tilt and turn gears"),
    ("cad/plates/plate_1_adapter.3mf", "both", "Plate 1", "Plate 1: adapter plate and small parts"),
    ("cad/plates/plate_2_drive.3mf", "both", "Plate 2", "Plate 2: stage drive"),
    ("cad/plates/plate_3_stand.3mf", "both", "Plate 3", "Plate 3: manual stand and OSFP carrier"),
    ("cad/plates/plate_4_box_samples.3mf", "both", "Plate 4", "Plate 4: controller box and sample plate"),
    ("cad/plates/plate_5_pi.3mf", "both", "Plate 5", "Plate 5: Raspberry Pi box and QSFP carrier"),
    ("cad/motor_stand/plates/plate_1_motor_base.3mf", "motor", "Plate 6", "Plate 6: base of the motorized stand"),
    ("cad/motor_stand/plates/plate_2_motor_top.3mf", "motor", "Plate 7", "Plate 7: tilting plate and turntable"),
    ("cad/one_board/plate_one_board.3mf", "one", "Plate 8", "Plate 8: box for one controller board")]
SHOWN = {"both": ["manual", "motor", "one"], "motor": ["motor", "one"], "one": ["one"]}  # motor = motorized with four Pololu boards, one = motorized with one board
SKIP = {**dict.fromkeys(("stand_base", "tilt_rocker", "turntable", "rim_clamp"), ["motor", "one"]), **dict.fromkeys(("controller_box", "switch_cover", "ms_driver_box"), ["one"])}  # pieces a version leaves out
TEST_NAMES = {"knob_ring": "Clamp ring, goes on the micrometer knob", "block_seat": "Slice of the motor clamp", "block_jaw": "Slice of the clamp jaw", "insert_post": "Lid post, four insert holes", "lock_nut_slot": "Corner of the turntable, lock nut slot", "short_pinion": "Short pinion, stage drive", "short_gear": "Short knob gear",
              "gear_jig_xy": "Plate with pins, stage gears", "tilt_piece": "Tilting plate, sector end", "web_piece": "Tilting plate, side wall", "cheek_piece": "Side wall of the base", "table_piece": "Turntable, piece of the rim",
              "gear_jig_stand": "Plate with pins, stand gears", "tilt_pinion": "Pinion, tilt", "turn_pinion": "Pinion, turn"}


def quick_plate(q):
    """Where the three pieces lie on the bed, read from the print file: name -> matrix entries."""
    with zipfile.ZipFile(q / "wedges_all.3mf") as z:
        model, conf = z.read("3D/3dmodel.model").decode(), z.read("Metadata/model_settings.config").decode()
    ids = dict(re.findall(r'<object id="(\d+)"><metadata key="name" value="([^"]+)"', conf))
    low = {n: float(trimesh.load(q / f"{n}.stl").bounds[0][2]) for n in ids.values()}
    return [{"file": ids[i], "low": round(low[ids[i]], 3), "t": [float(x) for x in t.split()]} for i, t in re.findall(r'<item objectid="(\d+)" transform="([^"]*)"', model)]


def plates(mesh_of):
    """Part positions exactly as they are in the print files. Stops if a file no longer matches the current part."""
    sl = json.loads((ROOT / "cad/motor_stand/slicer.json").read_text())
    cut, man = sl["manual_parts_not_needed"], json.loads((ROOT / "cad/plates/slicer.json").read_text())
    solo = json.loads((ROOT / "cad/one_board/slicer.json").read_text())
    timed = {p["file"]: (p["minutes"], round(p["g"])) for p in [*man["plates"], *sl["plates"], *solo["plates"]]}
    rest = {p["file"]: p for p in solo["without"]}
    names = {b["part"]: b["name"] for f in ("bom", "bom_motor_stand", "bom_one_board") for b in json.loads((ROOT / f"cad/{f}.json").read_text())["printed"]}
    names |= TEST_NAMES
    out = []
    for f, ver, rail, name in PLATES:
        with zipfile.ZipFile(ROOT / f) as z:
            model, conf = z.read("3D/3dmodel.model").decode(), z.read("Metadata/model_settings.config").decode()
        ids = dict(re.findall(r'<object id="(\d+)"><metadata key="name" value="([^"]*)"', conf))
        d = {"cad/plates": "cad/printed", "cad/motor_stand/plates": "cad/motor_stand", "cad/one_board": "cad/one_board", "cad/test_pieces": f"cad/test_pieces/{Path(f).stem.split('_')[-1]}"}[str(Path(f).parent)]
        for i, body in re.findall(r'<object id="(\d+)" type="model">(.*?)</object>', model, re.S):
            v = np.array(re.findall(r'x="([^"]*)" y="([^"]*)" z="([^"]*)"', body), float)
            t = np.array(re.findall(r'v1="(\d+)" v2="(\d+)" v3="(\d+)"', body), int)
            a, b = trimesh.Trimesh(v, t, process=False), trimesh.load(ROOT / d / f"{ids[i]}.stl")
            if not np.allclose(a.bounds, b.bounds, atol=2e-3) or abs(a.volume - b.volume) > 1:
                msg = f"{f}: {ids[i]} is older than the part, write the print plates again"
                if not DRAFT:
                    raise SystemExit(msg)
                print("DRAFT", msg)
        parts = []
        for i, tr in re.findall(r'<item objectid="(\d+)" transform="([^"]*)"', model):
            m = [float(x) for x in tr.split()]
            n = ids[i]
            parts.append({"name": names[n], "mesh": mesh_of(ROOT / d / f"{n}.stl"), "t": [m[0], m[1], m[3], m[4], m[9], m[10]], **({"skip": SKIP[n]} if n in SKIP else {})})
        mins, g = timed[f]
        p = {"ver": SHOWN[ver], "rail": rail, "name": name, "min": mins, "g": g, "test": "test_pieces" in f, "stage": f.endswith("_stage.3mf"), "parts": parts}
        if f == "cad/plates/plate_3_stand.3mf":
            p["alt"] = dict.fromkeys(("motor", "one"), {"min": mins - cut["minutes"], "g": round(g - cut["g"]), "name": "OSFP carrier only", "with": ", with one front stop"})
        if f in rest:
            p["alt"] = {"one": {"min": rest[f]["minutes"], "g": round(rest[f]["g"]), **({"name": "sample plate and board carrier"} if "plate_4" in f else {})}}
            assert set(rest[f]["parts"]) == {ids[i] for i, _ in re.findall(r'<item objectid="(\d+)" transform="([^"]*)"', model) if "one" in SKIP.get(ids[i], ())}, f
        out.append(p)
    m, g = man["minutes"], round(man["g"])
    one = [p.get("alt", {}).get("one", p) for p in out if "one" in p["ver"] and not p["test"]]
    return out, {"manual": {"min": m, "g": g}, "motor": {"min": m + sl["minutes"] - cut["minutes"], "g": round(g + sl["g"] - cut["g"])}, "one": {"min": sum(p["min"] for p in one), "g": sum(p["g"] for p in one)}}


def js(o):  # yaml dates and the like
    return str(o)


def main():
    parts, meshes, blobs, seen, off = [], [], [], {}, 0

    def mesh_of(p):
        nonlocal off
        h = hashlib.md5(p.read_bytes()).hexdigest()
        if h not in seen:
            meta, blob = pack(p)
            seen[h] = len(meshes)
            meta["off"] = off
            off += len(blob)
            meshes.append(meta)
            blobs.append(blob)
        return seen[h]

    motor, one = {}, {}
    if (ROOT / "cad/motions_motor_stand.json").exists():  # the motorized stand is a second version: its own parts, the manual ones it replaces stay listed
        motor = json.loads((ROOT / "cad/motions_motor_stand.json").read_text())
    manual = []
    for man in ("manifest_rig.json", "manifest_printed.json", "manifest_motor_stand.json", "manifest_one_board.json"):
        f = ROOT / "cad" / man
        if not f.exists():
            print("missing", f)
            continue
        d = json.loads(f.read_text())
        rows = d if isinstance(d, list) else d.get("parts", d)
        extra = {} if isinstance(d, list) else {k: v for k, v in d.items() if k != "parts"}
        if extra:
            print(man, "extra keys", list(extra))
        if "printed" in man:
            threads(rows)
            manual = rows
        if "one_board" in man:  # the other choice of controllers for the motorized version
            one = extra
            gone = set(motor["replaces_ids"]) - set(one["back_ids"]) | set(one["replaces_ids"])
            threads(rows, [r for r in manual if r["id"] not in gone])
        if "motor" in man:
            have = {r["id"] for r in manual}
            rows = [r for r in rows if r["id"] not in have]  # carrier and module are the same parts in both versions
            threads(rows, [r for r in manual if r["id"] not in motor.get("replaces_ids", [])])
            for s in motor["sequence"]:  # exploded view: each part backs off along the way it went on
                for r in rows:
                    if r["id"] in s["ids"] and not s["carry"] and r["group"] == "motor_stand":
                        r["explode"] = s["move"]
        for r in rows:
            if r["id"] in RIG_THREAD:
                r["thread"] = RIG_THREAD[r["id"]]
            p = ROOT / r["file"]
            if not p.exists():
                p = ROOT / "cad" / r["file"]
            stem = Path(r["file"]).stem  # the parts list names parts by this
            r = {k: v for k, v in r.items() if k != "file"}
            r["stem"] = stem
            r["mesh"] = mesh_of(p)
            r["src"] = man.split("_")[1].split(".")[0]
            parts.append(r)
    out = {"parts": parts, "meshes": meshes}
    out["plates"], out["plate_totals"] = plates(mesh_of)
    q = ROOT / "cad/wedges"  # the drop-on wedges for the 4-way slider, a view of their own
    if (q / "view.json").exists():
        out["quick"] = v = json.loads((q / "view.json").read_text())
        for r in v["parts"]:
            r["mesh"] = mesh_of(ROOT / r.pop("file"))
        v["gap"], v["slicer"] = json.loads((q / "gaps.json").read_text()), json.loads((q / "slicer.json").read_text())
        v["plate"] = quick_plate(q)
    for name, rel in (("motions", "cad/motions.json"), ("bom", "cad/bom.json"), ("rig", "config/rig.yaml"),
                      ("params", "config/params.yaml")):
        f = ROOT / rel
        out[name] = None
        if f.exists():
            out[name] = json.loads(f.read_text()) if f.suffix == ".json" else yaml.safe_load(f.read_text())
        else:
            print("missing", f)
    for r in parts:  # height of whatever lies under the 10x, so the example chip rests on it
        if r["id"] == "module_qsfpdd_board":
            m = trimesh.load(ROOT / next(x["file"] for x in manual if x["id"] == r["id"]), force="mesh")
            v = m.vertices @ np.array(r["rot"]).T + np.array(r["pos"])
            out["flat_top"] = round(float(v[np.hypot(v[:, 0], v[:, 1]) < 8, 2].max()), 3)
    f = ROOT / "config/purchase.json"  # what to order, with shops and prices, and what is still open
    out["purchase"] = json.loads(f.read_text()) if f.exists() else None
    if motor:
        cfg = yaml.safe_load((ROOT / "config/motor_stand.yaml").read_text())
        out["motor"] = {"motions": {k: v for k, v in motor["motions"].items() if k not in out["motions"]["motions"]}, "leads": motor["leads"], "ties": motor["tie_points"],
                        "carried": [{"ids": s["ids"], "move": s["move"]} for s in motor["sequence"] if s["carry"]],
                        "replaces": motor["replaces_ids"], "forbidden": cfg["forbidden"], "bom": json.loads((ROOT / "cad/bom_motor_stand.json").read_text())}
        out["one"] = {"replaces": one["replaces_ids"], "back": one["back_ids"], "bom": json.loads((ROOT / "cad/bom_one_board.json").read_text())} if one else None
        for k, v in out["motions"]["motions"].items():
            w = motor["motions"].get(k)
            if w and any(v.get(c) != w.get(c) for c in ("type", "axis", "point", "parent", "range")):
                raise SystemExit(f"motion {k} differs between the two stand versions")
    z = gzip.compress(b"".join(blobs), 9)
    out["blob"] = base64.b64encode(z).decode()
    dst = HERE / "web/data/model.js"
    dst.parent.mkdir(exist_ok=True)
    dst.write_text("export default " + json.dumps(out, default=js, separators=(",", ":")))
    big = sorted(((meshes[p["mesh"]]["nt"], p["id"]) for p in parts), reverse=True)[:8]
    print(f"{len(parts)} parts, {len(meshes)} meshes, {sum(m['nt'] for m in meshes)} triangles, "
          f"{dst.stat().st_size / 1e6:.2f} MB; largest {big}")


if __name__ == "__main__":
    main()
