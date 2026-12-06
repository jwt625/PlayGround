"""Export the gdsjam LVS sidecar manifest (schema gdsjam.lvs/1, contract C4) for outputs/layout.gds.

Maps every map-registry component (references/pic_map_data.js) to instance paths (contract C1) in the layout, and adds
the registry hierarchy, categories, connections, the blog schematic (run under node), layout-only paths, NET_LABEL
nets and a golden path list for the gdsjam TypeScript reader.

Mapping cascade per registry id (case-insensitive), first hit wins:
  1. exact     an instance name equals the id                         -> match "exact"
  2. joined    the id equals the named instance path joined with "_"   -> match "exact" (note says joined)
  3. alias     config/lvs_aliases.yaml (explicit ids, block tables)    -> match "alias"
  4. geometry  registry shapes (image px -> um via geom.py) vs occurrence world bboxes, by IoU -> match "geometry"
  5. none
Every match records the bbox IoU against the registry shapes in its note.

Usage (from the project root, gdsfactory venv as in the README):
  ../20251129_gdsfactory/.venv/bin/python scripts/export_lvs_manifest.py           # export + check + report
  ../20251129_gdsfactory/.venv/bin/python scripts/export_lvs_manifest.py --check   # validate existing outputs only
Outputs: outputs/lvs/infinera_pic.lvs.json, outputs/lvs/golden_paths.json, outputs/lvs/report.md.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "harness"))
sys.path.insert(0, str(ROOT / "scripts" / "lvs"))
import geom  # noqa: E402
from gds_tree import Library, Tree, bbox_union, read_gds  # noqa: E402

GDS = ROOT / "outputs" / "layout.gds"
OUT_DIR = ROOT / "outputs" / "lvs"
MANIFEST = OUT_DIR / "infinera_pic.lvs.json"
GOLDEN = OUT_DIR / "golden_paths.json"
REPORT = OUT_DIR / "report.md"
ALIASES = ROOT / "config" / "lvs_aliases.yaml"
SCHEMATIC_JS = ROOT / "references" / "pic_map_schematic.js"
SCHEMATIC_RUNNER = ROOT / "scripts" / "lvs" / "schematic_export.js"
TOP = "infinera_pic"
PUBLISHED_GDS_NAME = "infinera_pic_layout_20261205.gds"  # file name next to the manifest on the Hugging Face dataset

# geometry fallback thresholds (dimensionless IoU of axis-aligned bboxes)
IOU_ACCEPT = 0.25      # best candidate must reach this
IOU_UNION_OK = 0.6     # a multi-shape component is matched as a whole when its union bbox reaches this
IOU_AMBIGUOUS = 0.05   # an unrelated candidate within this of the best makes the match ambiguous
IOU_CLIMB = 0.02       # an unnamed child is replaced by its parent when the parent is this close
IOU_LOW_NOTE = 0.05    # name/alias matches below this are listed in the report for review
MAX_AREF_ELEMENTS = 64  # AREF elements are geometry candidates only for arrays up to this size (not the fill lattice)

CREDIT = ("Micrograph by evilmonkeyz via siliconpr0n.org; reconstruction by gdsfactory; registry from the "
          "outside5sigma.com infinera-pic-map. License note: derived reconstruction, educational use.")


# --------------------------------------------------------------------------------------------------------------------
# occurrence index
@dataclass
class Occ:
    path: str
    level: int
    cell: str
    named: bool          # last segment carries an instance name
    element: bool        # AREF element path ([c,r] suffix)
    bbox: tuple[float, float, float, float] | None
    name: str | None


def parent_path(p: str) -> str:
    return p.rsplit("/", 1)[0] or "/"


def is_ancestor(a: str, b: str) -> bool:
    """a is a strict ancestor of b (path prefix at a segment boundary; '/' is everyone's ancestor)."""
    if a == b:
        return False
    if a == "/":
        return True
    return b.startswith(a + "/") or b.startswith(a + "[")


class Index:
    def __init__(self, lib: Library, tree: Tree):
        self.lib, self.tree = lib, tree
        self.occ: dict[str, Occ] = {}
        for path, level, cell, ref, m, wb in tree.occurrences():
            name = ref.name if ref is not None else None
            self.occ[path] = Occ(path, level, cell, bool(name), False, wb, name)
            if ref is not None and ref.kind == "aref" and ref.cols * ref.rows <= MAX_AREF_ELEMENTS:
                for r in range(ref.rows):
                    for c in range(ref.cols):
                        ep = f"{path}[{c},{r}]"
                        _, _, eb, _ = tree.resolve(ep)
                        self.occ[ep] = Occ(ep, level, cell, bool(name), True, eb, name)
        self.cands = [o for o in self.occ.values() if o.level >= 1 and o.bbox is not None]
        self.B = np.array([o.bbox for o in self.cands], dtype=float)
        self.leaf: dict[str, list[str]] = defaultdict(list)
        self.joined: dict[str, list[str]] = defaultdict(list)
        for o in self.occ.values():
            if o.element or o.level == 0:
                continue
            if o.name:
                self.leaf[o.name.lower()].append(o.path)
            segs = o.path.strip("/").split("/")
            if all("@" not in s for s in segs):
                self.joined["_".join(segs).lower()].append(o.path)

    def iou_all(self, b) -> np.ndarray:
        B = self.B
        ix = np.clip(np.minimum(B[:, 2], b[2]) - np.maximum(B[:, 0], b[0]), 0, None)
        iy = np.clip(np.minimum(B[:, 3], b[3]) - np.maximum(B[:, 1], b[1]), 0, None)
        inter = ix * iy
        ua = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / np.maximum(ua, 1e-9)

    def bbox_of(self, paths: list[str]):
        bb = None
        for p in paths:
            bb = bbox_union(bb, self.tree.resolve(p)[2])
        return bb


def iou(a, b) -> float:
    if a is None or b is None:
        return 0.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


# --------------------------------------------------------------------------------------------------------------------
# registry geometry in DBU
def shape_bbox_px(sh: dict) -> tuple[float, float, float, float]:
    """Same convention as geom.registry_bbox_px, for one shape (polyline half-width included)."""
    if sh["t"] == "r":
        x0, y0, x1, y1 = sh["d"]
        return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)
    a = np.asarray(sh["d"], dtype=float)
    h = sh.get("w", 0) / 2
    return a[:, 0].min() - h, a[:, 1].min() - h, a[:, 0].max() + h, a[:, 1].max() + h


def px_bbox_to_dbu(bb_px, dbu_per_um: float):
    x0, y0, x1, y1 = geom.bbox_px_to_um(bb_px)
    return x0 * dbu_per_um, y0 * dbu_per_um, x1 * dbu_per_um, y1 * dbu_per_um


# --------------------------------------------------------------------------------------------------------------------
# mapping cascade
class Mapper:
    def __init__(self, idx: Index, reg: dict[str, dict], aliases: dict, dbu_per_um: float):
        self.idx, self.reg, self.dbu_per_um = idx, reg, dbu_per_um
        self.ids = {k.lower(): v for k, v in (aliases.get("ids") or {}).items()}
        self.blocks = sorted(aliases.get("blocks") or [], key=lambda b: -len(b["prefix"]))
        self.tables = {name: {str(k).lower(): v for k, v in t.items()} for name, t in (aliases.get("tables") or {}).items()}
        self.used_alias_keys: set[tuple[str, str]] = set()
        self.extend = {k.lower(): list(v) for k, v in (aliases.get("extend") or {}).items()}

    def reg_bbox(self, cid: str):
        return px_bbox_to_dbu(geom.registry_bbox_px(cid), self.dbu_per_um)

    def shape_bboxes(self, cid: str):
        return [px_bbox_to_dbu(shape_bbox_px(s), self.dbu_per_um) for s in self.reg[cid]["shapes"]]

    # -- stage 3
    def alias(self, cid: str):
        low = cid.lower()
        if low in self.ids:
            e = self.ids[low]
            self.used_alias_keys.add(("ids", low))
            return list(e.get("paths") or []), "alias table entry" + (f" ({e['note']})" if e.get("note") else "")
        for b in self.blocks:
            if not low.startswith(b["prefix"].lower()):
                continue
            local = low[len(b["prefix"]):]
            table = self.tables[b["table"]]
            if local in table:
                self.used_alias_keys.add((b["table"], local))
                v = table[local]
                vals = v if isinstance(v, list) else [v]
                paths = [x if x.startswith("/") else f"{b['path']}/{x}" for x in vals]
                return paths, f"alias block {b['prefix']} -> {b['path']}, {local} -> {', '.join(vals)}"
            if table.get("_identity"):
                p = self._find_child_ci(b["path"], local)
                if p:
                    return [p], f"alias block {b['prefix']} -> {b['path']}, same local name"
            return None  # longest prefix decides; no fall-through to shorter prefixes
        return None

    def _find_child_ci(self, base: str, local: str) -> str | None:
        """Path base/<local> where <local> may span several segments; case-insensitive on instance names."""
        cur = base
        for seg in local.split("/"):
            cell = self.idx.lib.cells[self.idx.tree.resolve(cur)[0]]
            hit = [s for s, r in zip(cell.segments, cell.refs, strict=True) if r.name and r.name.lower() == seg.lower()]
            if len(hit) != 1:
                return None
            cur = f"{cur}/{hit[0]}"
        return cur

    # -- stage 4
    def best_for(self, bb):
        """(path, iou, ambiguous_with | None) or None. Deepest best candidate; unnamed children climb to a parent with
        the same IoU; ambiguous when an unrelated candidate is within IOU_AMBIGUOUS of the best."""
        v = self.idx.iou_all(bb)
        if not len(v) or v.max() < IOU_ACCEPT:
            return None
        cands = self.idx.cands
        order = sorted(range(len(v)), key=lambda k: (-round(float(v[k]), 9), -cands[k].level, cands[k].path))
        k0 = order[0]
        best = cands[k0]
        best_iou = float(v[k0])
        rival = None
        for k in order[1:]:
            if float(v[k]) < best_iou - IOU_AMBIGUOUS:
                break
            o = cands[k]
            if not (is_ancestor(o.path, best.path) or is_ancestor(best.path, o.path)):
                rival = (o.path, float(v[k]))
                break
        chosen, chosen_iou = best, best_iou
        while True:
            seg = chosen.path.rsplit("/", 1)[1]
            unnamed = seg.startswith("@") or chosen.element
            if not unnamed:
                break
            pp = chosen.path[: chosen.path.rindex("[")] if chosen.element else parent_path(chosen.path)
            po = self.idx.occ.get(pp)
            if po is None or po.level < 1 or iou(po.bbox, bb) < chosen_iou - IOU_CLIMB:
                break
            chosen, chosen_iou = po, iou(po.bbox, bb)
        return chosen.path, chosen_iou, rival

    def geometry(self, cid: str):
        union = self.reg_bbox(cid)
        shapes = self.shape_bboxes(cid)
        r = self.best_for(union)
        if r and r[2] is None and (len(shapes) == 1 or r[1] >= IOU_UNION_OK):
            return [r[0]], f"geometry: IoU {r[1]:.2f}"
        if len(shapes) > 1:
            paths, ious, miss, amb = [], [], 0, []
            for sb in shapes:
                s = self.best_for(sb)
                if s is None:
                    miss += 1
                elif s[2] is not None:
                    amb.append(f"{s[0]} ~ {s[2][0]}")
                elif s[0] not in paths:
                    paths.append(s[0])
                    ious.append(s[1])
                else:
                    ious.append(s[1])
            if paths and not amb:
                note = f"geometry per shape: IoU {', '.join(f'{x:.2f}' for x in ious)}"
                if miss:
                    note += f"; {miss} of {len(shapes)} shapes unmatched"
                return paths, note
            if amb:
                return None, "geometry ambiguous per shape: " + "; ".join(amb)
        if r and r[2] is not None:
            return None, f"geometry ambiguous: {r[0]} (IoU {r[1]:.2f}) vs {r[2][0]} (IoU {r[2][1]:.2f})"
        return None, "no layout instance overlaps the registry shape (best IoU below %.2f)" % IOU_ACCEPT

    def map(self, cid: str) -> dict:
        low = cid.lower()
        reg_bb = self.reg_bbox(cid)

        def done(match, paths, note):
            if paths and low in self.extend:
                self.used_alias_keys.add(("extend", low))
                ext = [p for p in self.extend[low] if p not in paths]
                for p in ext:
                    self.idx.tree.resolve(p)
                paths = paths + ext
                note = f"{note}; plus {', '.join(ext)} from the alias table (extend)"
            if paths:
                ov = iou(self.idx.bbox_of(paths), reg_bb)
                if match != "geometry":
                    note = f"{note}; IoU {ov:.2f}"
                return {"paths": paths, "match": match, "note": note, "_iou": ov}
            return {"paths": [], "match": "none", "note": note, "_iou": None}

        if low in self.idx.leaf:
            return done("exact", sorted(self.idx.leaf[low]), "instance name")
        if low in self.idx.joined:
            return done("exact", sorted(self.idx.joined[low]), "joined instance path")
        a = self.alias(cid)
        if a is not None:
            paths, note = a
            for p in paths:
                self.idx.tree.resolve(p)  # raises KeyError on a bad alias entry (config error, not a silent miss)
            if not paths:
                return done("none", [], note)
            return done("alias", paths, note)
        paths, note = self.geometry(cid)
        if paths:
            return done("geometry", paths, note)
        return done("none", [], note)


# --------------------------------------------------------------------------------------------------------------------
# schematic
def run_schematic() -> dict:
    out = subprocess.run(["node", str(SCHEMATIC_RUNNER), str(geom.REGISTRY), str(SCHEMATIC_JS)],
                         check=True, capture_output=True, text=True)
    return json.loads(out.stdout)


def schematic_section(sch: dict, reg: dict, hierarchy: list[dict]) -> dict:
    """C4 schematic: items as SVG fragments (no-comp items get no hit/highlight, as in the blog viewer), anchor = the
    generator's anchor or the drawn bbox centre; groups = per-subsystem bbox of the items whose components all belong
    to that subsystem, padded; TX unit groups = union of their subsystem groups."""
    sub_of = {k: c["sub"] for k, c in reg.items()}
    per_sub: dict[str, tuple | None] = defaultdict(lambda: None)
    items = []
    for it in sch["items"]:
        comps = [c for c in it["comps"] if c in reg]
        bb = it["bbox"]
        anchor = it["anchor"] or ([(bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2] if bb else [0, 0])
        items.append({"comps": comps, "anchor": anchor, "draw": it["draw"],
                      "hit": it["hit"] if comps else "", "highlight": it["highlight"] if comps else "",
                      "kind": it["kind"]})  # optional C4 amendment 2026-12-05: device | wire | label | frame
        subs = {sub_of[c] for c in comps}
        if len(subs) == 1 and bb:
            s = subs.pop()
            per_sub[s] = bbox_union(per_sub[s], tuple(bb))
    pad = 6.0
    groups = []
    parent = {h["id"]: h["parent"] for h in hierarchy}
    group_bb: dict[str, tuple] = {}
    for s, bb in per_sub.items():
        group_bb[s] = (bb[0] - pad, bb[1] - pad, bb[2] + pad, bb[3] + pad)
    # parent groups (TX units) = union of their subsystem groups + padding
    for h in hierarchy:
        if h["id"] in TX_UNITS:
            kids = [group_bb[k] for k, p in parent.items() if p == h["id"] and k in group_bb]
            if kids:
                bb = None
                for k in kids:
                    bb = bbox_union(bb, k)
                group_bb[h["id"]] = (bb[0] - pad, bb[1] - pad, bb[2] + pad, bb[3] + pad)
    for h in hierarchy:
        if h["id"] in group_bb:
            groups.append({"id": h["id"], "bbox": [round(v, 3) for v in group_bb[h["id"]]]})
    return {"viewBox": sch["viewBox"], "groups": groups, "items": items}


# --------------------------------------------------------------------------------------------------------------------
# hierarchy (registry + GDS grouping)
TX_UNITS = {  # GDS grouping /tx1, /tx2 (ss_tx_unit) holds laser + TE + TM; the registry lists the three flat
    "tx_unit_1": ("TX unit 1", ["tx1_laser", "tx1_te", "tx1_tm"]),
    "tx_unit_2": ("TX unit 2", ["tx2_laser", "tx2_te", "tx2_tm"]),
}


def add_hierarchy_layout(hierarchy: list[dict], comps: list[dict], table: dict, tree: Tree) -> None:
    """Optional C4 extension: `layout` {paths, match, note} on hierarchy nodes listed in the alias table `hierarchy:`
    section. Note = how many mapped paths of the node's member components (all descendants) lie inside the block."""
    kids: dict[str, list[str]] = defaultdict(list)
    for h in hierarchy:
        if h["parent"] is not None:
            kids[h["parent"]].append(h["id"])
    paths_of = {c["id"]: c["layout"]["paths"] for c in comps}

    def members(nid):
        out = list(paths_of.get(nid, []))
        for k in kids.get(nid, []):
            out += members(k)
        return out

    ids = {h["id"] for h in hierarchy}
    for nid in table:
        if nid not in ids:
            raise KeyError(f"lvs_aliases.yaml hierarchy: unknown node {nid}")
    for h in hierarchy:
        if h["id"] not in table:
            continue
        blocks = list(table[h["id"]])
        for b in blocks:
            tree.resolve(b)
        mp = members(h["id"])
        inside = sum(1 for p in mp if any(b == "/" or p == b or is_ancestor(b, p) for b in blocks))
        h["layout"] = {"paths": blocks, "match": "alias",
                       "note": f"layout block from the alias table; {inside} of {len(mp)} mapped member paths inside"}


def build_hierarchy(raw: dict) -> list[dict]:
    subs = raw["subsystems"]
    clash = set(subs) | {c["id"] for c in raw["components"]}
    root = TOP
    assert root not in clash and not (set(TX_UNITS) & clash)
    h = [{"id": root, "name": "Infinera 1.6 Tb/s DP-64QAM PIC", "kind": "die", "parent": None, "category": None}]
    unit_of = {s: u for u, (_, ss) in TX_UNITS.items() for s in ss}
    for u, (name, _) in TX_UNITS.items():
        h.append({"id": u, "name": name, "kind": "subsystem", "parent": root, "category": None})
    for sid, s in subs.items():
        node = {"id": sid, "name": s["name"], "kind": "subsystem", "parent": unit_of.get(sid, root), "category": None}
        # optional C4 amendment 2026-12-05: color and desc only where the registry has them
        if s.get("color"):
            node["color"] = s["color"]
        if s.get("desc"):
            node["desc"] = s["desc"]
        h.append(node)
    for c in raw["components"]:
        par = c.get("parent")
        h.append({"id": c["id"], "name": c["name"], "kind": "part" if par else "component",
                  "parent": par or c["sub"], "category": c["cat"]})
    return h


# --------------------------------------------------------------------------------------------------------------------
# layout-only paths and nets
_KIND_RULES = [  # (kind, regex on the last named segment), first match wins
    ("label", r"^(label|text|plabel)|_label|^label_facet"),
    ("fill", r"^fill"),
    ("frame", r"frame|trench|window|facet_band|outline|channel|top_bar|mark|ring|margin|^cap_|stripes|feedhead"),
    ("routing", r"metal|lead|field|joint|_via$|^via|route|^ah_|feed|trace|strap|bus|link|strip|jump"),
]


def classify(path: str) -> str:
    seg = path.rsplit("/", 1)[1].lower()
    for kind, rx in _KIND_RULES:
        if re.search(rx, seg):
            return kind
    return "other"


def layout_only(idx: Index, mapped: set[str]) -> list[dict]:
    """Unmapped children of every occurrence that is an ancestor of a mapped path (recursively), starting at the top.
    Mapped occurrences and their subtrees are not listed; containers' own polygons are not addressable by path."""
    anc: set[str] = set()
    for p in mapped:
        q = p.split("[")[0] if p.endswith("]") else p
        while q != "/":
            q = parent_path(q)
            anc.add(q)
    out = []

    def walk(path: str):
        cell = idx.lib.cells[idx.tree.resolve(path)[0]]
        base = "" if path == "/" else path
        for seg, ref in zip(cell.segments, cell.refs, strict=True):
            cp = f"{base}/{seg}"
            if cp in mapped:
                continue
            if cp in anc and ref.kind == "sref":
                walk(cp)
            elif cp in anc:  # AREF holding mapped elements: list unmapped elements
                for r in range(ref.rows):
                    for c in range(ref.cols):
                        ep = f"{cp}[{c},{r}]"
                        if ep not in mapped:
                            out.append({"path": ep, "kind": classify(cp)})
            else:
                out.append({"path": cp, "kind": classify(cp)})

    walk("/")
    return out


def nets(lib: Library, tree: Tree, um_per_dbu: float) -> tuple[list[dict], int]:
    lay, dt_ = geom.layer("NET_LABEL")
    has: dict[str, bool] = {}

    def has_text(name: str) -> bool:
        if name not in has:
            c = lib.cells[name]
            has[name] = any(t.layer == lay and t.texttype == dt_ for t in c.texts) or any(has_text(r.child) for r in c.refs)
        return has[name]

    from gds_tree import IDENTITY, apply, compose
    groups: dict[str, list[dict]] = defaultdict(list)
    n = 0
    stack = [("/", TOP, IDENTITY)]
    while stack:
        path, name, m = stack.pop()
        cell = lib.cells[name]
        for t in cell.texts:
            if t.layer != lay or t.texttype != dt_:
                continue
            x, y = apply(m, *t.xy)
            base = t.string.split("@", 1)[0]
            qual = base if path == "/" else f"{path.strip('/')}/{base}"
            groups[qual].append({"path": path, "xy": [round(x * um_per_dbu, 4), round(y * um_per_dbu, 4)]})
            n += 1
        base = "" if path == "/" else path
        for seg, ref in reversed(list(zip(cell.segments, cell.refs, strict=True))):
            if not has_text(ref.child):
                continue
            if ref.kind == "sref":
                stack.append((f"{base}/{seg}", ref.child, compose(m, ref.affine())))
            else:
                for r in range(ref.rows):
                    for c in range(ref.cols):
                        stack.append((f"{base}/{seg}[{c},{r}]", ref.child, compose(m, ref.element_affine(c, r))))
    out = [{"name": k, "kind": "electrical", "labels": v} for k, v in sorted(groups.items())]
    return out, n


# --------------------------------------------------------------------------------------------------------------------
# golden paths
def golden(idx: Index, tree: Tree, lib: Library) -> list[dict]:
    """60 diverse paths: every level, mirrored and non-orthogonal references, unnamed (@ordinal) segments, AREF wholes,
    AREF elements and a path descending through an AREF element. Curated list first, then deterministic fill-ups."""
    occ = idx.occ
    picks: list[str] = []

    def add(p):
        tree.resolve(p)  # must exist
        if p not in picks:
            picks.append(p)

    def ref_of(p):
        if p == "/" or p.endswith("]"):
            return None
        par = lib.cells[tree.resolve(parent_path(p))[0]]
        return par.refs[par.segments.index(p.rsplit("/", 1)[1])]

    def first_aref(base, largest=False):
        cell = lib.cells[tree.resolve(base)[0]]
        ar = [(r.cols * r.rows, s, r) for s, r in zip(cell.segments, cell.refs, strict=True) if r.kind == "aref"]
        return max(ar, key=lambda t: t[0]) if largest else ar[0]

    for p in ["/",
              "/die_frame", "/tx1", "/tx2", "/rxsig_te1", "/rxsig_te2", "/rxsig_tm2", "/lo1", "/lo2", "/wll", "/fill",
              "/metal_mid_rx", "/route_rx_tm2", "/label_tm1",
              "/tx1/laser", "/tx1/mod_te", "/tx1/mod_tm", "/tx2/mod_tm", "/tx2/feed_tm", "/die_frame/tx1_te_port",
              "/die_frame/rxlo_wll_port", "/fill/fill_dots", "/fill/fill_edge_dots", "/lo1/mpd_pads", "/rxsig_te1/pads",
              "/rxsig_te1/curl3", "/rxsig_te2/curl3", "/wll/sh_left", "/die_frame/misc_test_mesa_array_b",
              "/tx1/mod_te/mmi", "/tx1/mod_tm/amp_I1", "/tx2/mod_tm/tap_q", "/tx1/mod_te/tap_c", "/tx1/mod_tm/tw",
              "/rxsig_te2/bpd_o/taper_wg_2", "/rxsig_tm1/pads/@3", "/rxsig_te1/hyb/main_body", "/lo1/laser/gain",
              "/lo2/laser/dbr_n", "/tx1/laser/dbr_n/@0", "/lo1/mpd_pads/@0", "/die_frame/misc_test_mesa_array_b/mesa4",
              "/tx1/mod_te/tw/@0", "/tx1/mod_tm/tw/@3", "/tx2/mod_tm/tw/@2", "/lo1/mpd_pads/@0/@0",
              "/lo1/mpd_pads/@0/@0[1,0]", "/lo2/mpd_pads/@0/@0[0,0]", "/tx1/mod_te/comb_i/arm_lo",
              "/tx1/mod_tm/comb_q/arm_lo", "/tx1/laser/gain/bus_contact",
              "/tx2/mod_te/soa/electrode/@2", "/lo2/mpd_pads/@0/@0[1,0]/@0"]:
        add(p)
    n, seg, r = first_aref("/tx1/laser/gain/bus_contact")
    add(f"/tx1/laser/gain/bus_contact/{seg}")
    add(f"/tx1/laser/gain/bus_contact/{seg}[{r.cols - 1},{r.rows - 1}]")
    n, seg, r = first_aref("/fill/fill_dots", largest=True)
    add(f"/fill/fill_dots/{seg}")
    add(f"/fill/fill_dots/{seg}[{r.cols - 1},{r.rows - 1}]")
    add("/fill/fill_edge_dots/@0")
    # fill-ups in file order: level-5 occurrences under mirrored parents, then other level-5 occurrences
    for p, o in occ.items():
        if len(picks) >= 60:
            break
        if o.level == 5 and not o.element and "/lo1/" in p and p not in picks:
            add(p)
    for p, o in occ.items():
        if len(picks) >= 60:
            break
        if o.level == 5 and not o.element and p not in picks and not any(q.startswith(parent_path(p)) for q in picks):
            add(p)
    assert len(picks) == 60, len(picks)
    out = []
    for p in picks:
        cell, _m, bb, level = tree.resolve(p)
        out.append({"path": p, "cell": cell, "level": level, "bbox": [round(v, 3) for v in bb] if bb else None})
    return out


# --------------------------------------------------------------------------------------------------------------------
def export() -> dict:
    lib = read_gds(GDS)
    tree = Tree(lib, TOP)
    idx = Index(lib, tree)
    raw = geom._registry_raw()
    reg = geom.load_registry()
    aliases = yaml.safe_load(ALIASES.read_text())
    dbu_per_um = 1.0 / lib.um_per_dbu
    mapper = Mapper(idx, reg, aliases, dbu_per_um)

    comps, ious = [], {}
    for c in raw["components"]:
        lay = mapper.map(c["id"])
        ious[c["id"]] = lay.pop("_iou")
        comps.append({"id": c["id"], "name": c["name"], "short": c.get("short", c["name"]), "category": c["cat"],
                      "subsystem": c["sub"], "parent": c.get("parent"), "conf": c["conf"], "desc": c["desc"],
                      "labels": c.get("labels", []), "layout": lay})
    unused = sorted(f"{t}:{k}" for t, tbl in mapper.tables.items() for k in tbl
                    if not k.startswith("_") and (t, k) not in mapper.used_alias_keys)
    unused += sorted(f"ids:{k}" for k in mapper.ids if ("ids", k) not in mapper.used_alias_keys)
    unused += sorted(f"extend:{k}" for k in mapper.extend if ("extend", k) not in mapper.used_alias_keys)

    hierarchy = build_hierarchy(raw)
    add_hierarchy_layout(hierarchy, comps, aliases.get("hierarchy") or {}, tree)
    sch = schematic_section(run_schematic(), reg, hierarchy)
    mapped = {p for c in comps for p in c["layout"]["paths"]}
    lonly = layout_only(idx, mapped)
    net_list, n_labels = nets(lib, tree, lib.um_per_dbu)

    manifest = {
        "schema": "gdsjam.lvs/1",
        "design": {"name": "Infinera 1.6 Tb/s DP-64QAM PIC (hierarchical gdsfactory reconstruction)",
                   "gdsFile": PUBLISHED_GDS_NAME, "topCell": TOP, "units": "um"},
        "provenance": {
            "source": "Hierarchical gdsfactory reconstruction of the Infinera 1.6 Tb/s DP-64QAM PIC from the siliconpr0n "
                      "die micrograph infinera_1p6tbpspic_evilmonkeyz_mx_am10x.jpg (0.29 um/px estimate); component "
                      "registry, connections and schematic from the outside5sigma.com infinera-pic-map",
            "generator": "scripts/export_lvs_manifest.py (PlayGround 20261205_infinera_pic_layout)",
            "generatedAt": dt.date.today().isoformat(),
            "credit": CREDIT},
        "categories": raw["categories"],
        "hierarchy": hierarchy,
        "components": comps,
        "connections": [{"from": x["from"], "to": x["to"], "note": x.get("note", "")} for x in raw["connections"]],
        "schematic": sch,
        "layoutOnly": lonly,
        "nets": net_list,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    gold = golden(idx, tree, lib)
    GOLDEN.write_text(json.dumps({
        "schema": "gdsjam.golden-paths/1",
        "gdsFile": PUBLISHED_GDS_NAME, "topCell": TOP, "dbuPerUm": dbu_per_um,
        "semantics": {
            "path": "C1: segment = instance name (SREF/AREF PROPATTR 0) if unique among siblings, else @<ordinal> or "
                    "<name>@<ordinal>; ordinal = 0-based index among the SREF/AREF records of the parent structure in "
                    "file record order; AREF element suffix [col,row], 0-based",
            "level": "number of segments; '/' = top cell = level 0",
            "bbox": "world [xmin, ymin, xmax, ymax] in DBU (1 DBU = 1 nm), float, rounded to 0.001; = axis-aligned bbox "
                    "of the 4 corners of the cell's hierarchical bbox under the composed top-to-occurrence transform; "
                    "hierarchical bbox = own BOUNDARY/BOX/PATH vertices (TEXT excluded) united with each reference's "
                    "transformed child-bbox corners (AREF: 4 corner elements); a whole AREF path gives the bbox of all "
                    "its elements"},
        "paths": gold}, indent=1) + "\n")
    return {"manifest": manifest, "unused_aliases": unused, "n_net_labels": n_labels, "golden": gold}


# --------------------------------------------------------------------------------------------------------------------
# validation
C4_KEYS = {
    "": ["schema", "design", "provenance", "categories", "hierarchy", "components", "connections", "schematic",
         "layoutOnly", "nets"],
    "design": ["name", "gdsFile", "topCell", "units"],
    "provenance": ["source", "generator", "generatedAt", "credit"],
    "category": ["name", "color", "desc"],
    "hierarchy": ["id", "name", "kind", "parent", "category"],
    "component": ["id", "name", "short", "category", "subsystem", "parent", "conf", "desc", "labels", "layout"],
    "layout": ["paths", "match", "note"],
    "connection": ["from", "to", "note"],
    "schematic": ["viewBox", "groups", "items"],
    "group": ["id", "bbox"],
    "item": ["comps", "anchor", "draw", "hit", "highlight"],
    "layoutOnly": ["path", "kind"],
    "net": ["name", "kind", "labels"],
    "label": ["path", "xy"],
}


def check(extra: dict | None = None) -> bool:
    errors: list[str] = []
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    size = MANIFEST.stat().st_size
    lib = read_gds(GDS)
    tree = Tree(lib, TOP)

    def keys(obj, kind, where):
        exp = C4_KEYS[kind]
        if not isinstance(obj, dict):
            errors.append(f"{where}: not an object")
            return
        if list(obj.keys()) != exp:
            errors.append(f"{where}: keys {list(obj.keys())} != C4 {exp}")

    keys(m, "", "manifest")
    if m.get("schema") != "gdsjam.lvs/1":
        errors.append("schema != gdsjam.lvs/1")
    keys(m["design"], "design", "design")
    keys(m["provenance"], "provenance", "provenance")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", m["provenance"]["generatedAt"]):
        errors.append("generatedAt not ISO date")
    for k, v in m["categories"].items():
        keys(v, "category", f"categories.{k}")
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", v["color"]):
            errors.append(f"categories.{k}.color")
    hid = [h["id"] for h in m["hierarchy"]]
    for h in m["hierarchy"]:
        opt = [k for k in h if k in ("color", "desc", "layout")]  # optional C4 additions, in this order, after the base keys
        hk = {k: v for k, v in h.items() if k not in opt}
        keys(hk, "hierarchy", f"hierarchy.{h.get('id')}")
        if list(h.keys()) != C4_KEYS["hierarchy"] + opt or opt != [k for k in ("color", "desc", "layout") if k in h]:
            errors.append(f"hierarchy.{h['id']}: optional key order {list(h.keys())}")
        if "color" in h and not re.fullmatch(r"#[0-9a-fA-F]{6}", h["color"]):
            errors.append(f"hierarchy.{h['id']}.color")
        if "desc" in h and not isinstance(h["desc"], str):
            errors.append(f"hierarchy.{h['id']}.desc")
        if "layout" in h:
            keys(h["layout"], "layout", f"hierarchy.{h['id']}.layout")
            if list(h.keys())[-1] != "layout" or h["layout"]["match"] not in ("exact", "alias", "geometry"):
                errors.append(f"hierarchy.{h['id']}.layout")
            for p in h["layout"]["paths"]:
                try:
                    tree.resolve(p)
                except KeyError as e:
                    errors.append(f"hierarchy.{h['id']}: {e}")
        if h["kind"] not in ("die", "subsystem", "component", "part"):
            errors.append(f"hierarchy.{h['id']}.kind {h['kind']}")
        if h["parent"] is not None and h["parent"] not in hid:
            errors.append(f"hierarchy.{h['id']}.parent {h['parent']} missing")
    if len(hid) != len(set(hid)):
        errors.append("duplicate hierarchy ids")
    cid = [c["id"] for c in m["components"]]
    if len(cid) != len(set(cid)):
        errors.append("duplicate component ids")
    cset, cats = set(cid), set(m["categories"])
    counts: Counter = Counter()
    resolved = 0
    for c in m["components"]:
        keys(c, "component", f"components.{c.get('id')}")
        keys(c["layout"], "layout", f"components.{c['id']}.layout")
        if c["category"] not in cats:
            errors.append(f"components.{c['id']}.category")
        if c["parent"] is not None and c["parent"] not in cset:
            errors.append(f"components.{c['id']}.parent")
        if c["conf"] not in ("L", "I"):
            errors.append(f"components.{c['id']}.conf")
        mt = c["layout"]["match"]
        counts[mt] += 1
        if mt not in ("exact", "alias", "geometry", "none"):
            errors.append(f"components.{c['id']}.match {mt}")
        if (mt == "none") != (not c["layout"]["paths"]):
            errors.append(f"components.{c['id']}: match/paths inconsistent")
        if mt == "none" and not c["layout"]["note"]:
            errors.append(f"components.{c['id']}: none without a note")
        for p in c["layout"]["paths"]:
            try:
                tree.resolve(p)
                resolved += 1
            except KeyError as e:
                errors.append(f"components.{c['id']}: {e}")
    for i, x in enumerate(m["connections"]):
        keys(x, "connection", f"connections[{i}]")
        for end in ("from", "to"):
            if x[end] not in cset:
                errors.append(f"connections[{i}].{end} {x[end]} not a component")
    s = m["schematic"]
    keys(s, "schematic", "schematic")
    if not (isinstance(s["viewBox"], list) and len(s["viewBox"]) == 4):
        errors.append("schematic.viewBox")
    for g in s["groups"]:
        keys(g, "group", f"schematic.groups.{g.get('id')}")
        if g["id"] not in hid:
            errors.append(f"schematic.groups.{g['id']} not in hierarchy")
    m_by_id = {c["id"]: c for c in m["components"]}
    vb = s["viewBox"]
    if not (vb[2] > 0 and vb[3] > 0):
        errors.append("schematic.viewBox must be [x, y, w, h] with w, h > 0")
    for g in s["groups"]:
        b = g["bbox"]
        if not (b[0] < b[2] and b[1] < b[3] and vb[0] <= b[0] and b[2] <= vb[0] + vb[2] and vb[1] <= b[1]
                and b[3] <= vb[1] + vb[3]):
            errors.append(f"schematic.groups.{g['id']}: bbox not [x0, y0, x1, y1] inside the viewBox")
    bad_svg = re.compile(r"<script|\son\w+=|href=|url\(", re.I)
    for i, it in enumerate(s["items"]):
        keys({k: v for k, v in it.items() if k != "kind"}, "item", f"schematic.items[{i}]")
        if it.get("kind", "device") not in ("device", "wire", "label", "frame"):
            errors.append(f"schematic.items[{i}].kind")
        if it.get("kind") == "wire" and it["comps"] and not all(m_by_id[c]["category"] == "wg" for c in it["comps"]):
            errors.append(f"schematic.items[{i}]: wire item with non-waveguide components")
        for c in it["comps"]:
            if c not in cset:
                errors.append(f"schematic.items[{i}].comps {c}")
        for f in ("draw", "hit", "highlight"):
            if bad_svg.search(it[f]):
                errors.append(f"schematic.items[{i}].{f}: disallowed SVG content")
    lo_res = 0
    for i, x in enumerate(m["layoutOnly"]):
        keys(x, "layoutOnly", f"layoutOnly[{i}]")
        if x["kind"] not in ("routing", "fill", "label", "frame", "other"):
            errors.append(f"layoutOnly[{i}].kind")
        try:
            tree.resolve(x["path"])
            lo_res += 1
        except KeyError as e:
            errors.append(f"layoutOnly[{i}]: {e}")
    n_lab = 0
    for x in m["nets"]:
        keys(x, "net", f"nets.{x.get('name')}")
        for lab in x["labels"]:
            keys(lab, "label", f"nets.{x['name']}.label")
            n_lab += 1
            try:
                tree.resolve(lab["path"])
            except KeyError as e:
                errors.append(f"nets.{x['name']}: {e}")
    g = json.loads(GOLDEN.read_text())
    for e in g["paths"]:
        cell, _m, bb, level = tree.resolve(e["path"])
        if cell != e["cell"] or level != e["level"] or [round(v, 3) for v in bb] != e["bbox"]:
            errors.append(f"golden {e['path']} mismatch")
    n_golden = len(g["paths"])
    if n_golden != 60:
        errors.append(f"golden path count {n_golden} != 60")
    no_comp_conn = [x for x in m["connections"] if not x["from"] or not x["to"]]
    sch_comps = {c for it in s["items"] for c in it["comps"]}
    dbu_per_um = 1.0 / lib.um_per_dbu
    ious = {}
    for c in m["components"]:
        if c["layout"]["paths"]:
            bb = None
            for p in c["layout"]["paths"]:
                bb = bbox_union(bb, tree.resolve(p)[2])
            ious[c["id"]] = iou(bb, px_bbox_to_dbu(geom.registry_bbox_px(c["id"]), dbu_per_um))

    import test_gds_tree as t1  # C1 formatter/parser unit checks (synthetic GDS in a temp dir)
    unit = []
    for f in (t1.test_escape_roundtrip, t1.test_format_parse, t1.test_synthetic_gds):
        try:
            f()
            unit.append(f"{f.__name__} pass")
        except AssertionError as e:
            errors.append(f"unit check {f.__name__}: {e}")
            unit.append(f"{f.__name__} FAIL")
    write_report(m, size, counts, errors, extra, {"unit": unit,
        "resolved_component_paths": resolved, "layout_only_resolved": lo_res, "net_labels": n_lab, "golden": n_golden,
        "schematic_items": len(s["items"]), "schematic_comps": len(sch_comps), "no_comp_conn": len(no_comp_conn),
        "ious": ious})
    print(f"manifest {MANIFEST.relative_to(ROOT)}: {size} bytes; match {dict(counts)}; errors {len(errors)}")
    for e in errors[:50]:
        print("  ERROR", e)
    return not errors


def write_report(m, size, counts, errors, extra, st):
    comps = m["components"]
    lines = ["# LVS manifest report: infinera_pic", "",
             f"Generated {m['provenance']['generatedAt']} by `scripts/export_lvs_manifest.py`. Schema `{m['schema']}` "
             "(gdsjam DevLog-008-00 contract C4); paths per contract C1.", "",
             "## Validation", "",
             "| Check | Result |", "|---|---|",
             f"| Manifest file size | {size} bytes ({size / 1024:.1f} KiB) |",
             f"| Schema shape (C4 keys, enums, ISO date, colors) | {'pass' if not any('keys' in e or 'kind' in e or 'match' in e for e in errors) else 'FAIL'} |",
             f"| Component paths resolve in the GDS | {st['resolved_component_paths']} resolved |",
             f"| Component ids unique | {'pass' if not any('duplicate component' in e for e in errors) else 'FAIL'} ({len(comps)} ids) |",
             f"| Hierarchy nodes with optional `layout` block (paths resolve) | {sum(1 for h in m['hierarchy'] if 'layout' in h)} |",
             f"| Hierarchy ids unique, parents exist | {'pass' if not any(e.startswith('hierarchy') or 'duplicate hierarchy' in e for e in errors) else 'FAIL'} ({len(m['hierarchy'])} nodes) |",
             f"| Connection endpoints exist | {'pass' if not any(e.startswith('connections') for e in errors) else 'FAIL'} ({len(m['connections'])} connections) |",
             f"| Schematic items (comps exist, no script/on*/href/url) | {st['schematic_items']} items, {st['schematic_comps']} components drawn |",
             f"| Schematic item kinds (optional) | {', '.join(f'{k} {v}' for k, v in sorted(Counter(it.get('kind') for it in m['schematic']['items']).items()))} |",
             f"| Subsystem nodes with registry color / desc (optional) | {sum(1 for h in m['hierarchy'] if 'color' in h)} / {sum(1 for h in m['hierarchy'] if 'desc' in h)} |",
             f"| layoutOnly paths resolve | {st['layout_only_resolved']} of {len(m['layoutOnly'])} |",
             f"| Net labels (NET_LABEL 90/0 text occurrences) | {st['net_labels']} labels in {len(m['nets'])} nets |",
             f"| Golden paths re-resolved (cell, level, bbox) | {st['golden']} |",
             f"| C1 formatter/parser unit checks (`scripts/lvs/test_gds_tree.py`) | {'; '.join(st['unit'])} |",
             f"| Conventions | viewBox [x, y, w, h]; group bboxes [x0, y0, x1, y1] inside the viewBox; root path `/` |",
             f"| Errors | {len(errors)} |", ""]
    if errors:
        lines += ["Errors:", ""] + [f"- {e}" for e in errors] + [""]
    lines += ["## Match statistics", "", "| Match | Components |", "|---|---|"]
    for k in ("exact", "alias", "geometry", "none"):
        lines.append(f"| {k} | {counts.get(k, 0)} |")
    lines += [f"| total | {sum(counts.values())} |", ""]
    by_sub: dict[str, Counter] = defaultdict(Counter)
    for c in comps:
        by_sub[c["subsystem"]][c["layout"]["match"]] += 1
    lines += ["| Subsystem | exact | alias | geometry | none |", "|---|---|---|---|---|"]
    for s, cn in by_sub.items():
        lines.append(f"| {s} | {cn['exact']} | {cn['alias']} | {cn['geometry']} | {cn['none']} |")
    lines.append("")
    by_cat: dict[str, Counter] = defaultdict(Counter)
    for c in comps:
        by_cat[c["category"]][c["layout"]["match"]] += 1
    lines += ["| Category | exact | alias | geometry | none |", "|---|---|---|---|---|"]
    for s, cn in sorted(by_cat.items()):
        lines.append(f"| {s} | {cn['exact']} | {cn['alias']} | {cn['geometry']} | {cn['none']} |")
    lines += ["", "## Unmatched registry components (schematic-only)", "", "| Id | Category | Reason |", "|---|---|---|"]
    for c in comps:
        if c["layout"]["match"] == "none":
            lines.append(f"| {c['id']} | {c['category']} | {c['layout']['note']} |")
    lines += ["", "## Geometry matches", "", "| Id | Paths | Note |", "|---|---|---|"]
    for c in comps:
        if c["layout"]["match"] == "geometry":
            lines.append(f"| {c['id']} | {'<br>'.join(c['layout']['paths'])} | {c['layout']['note']} |")
    ious = st["ious"]
    if True:
        low = [c for c in comps if c["layout"]["match"] in ("exact", "alias") and (ious.get(c["id"]) or 0) < IOU_LOW_NOTE]
        lines += ["", f"## Name/alias matches with bbox IoU below {IOU_LOW_NOTE} (review list)", "",
                  "Registry boxes are approximate (conf I = inferred). Low IoU here means the registry box and the layout "
                  "instance bbox differ in size or position; the mapping itself is by name or alias.", "",
                  "| Id | conf | Paths | IoU |", "|---|---|---|---|"]
        for c in low:
            lines.append(f"| {c['id']} | {c['conf']} | {'<br>'.join(c['layout']['paths'])} | {ious[c['id']]:.3f} |")
    lines += ["", "## Alias table entries not used", ""]
    if extra:
        lines += [f"- {u}" for u in extra["unused_aliases"]] or ["- none"]
    else:
        lines += ["- not computed in --check mode (run the export to list them)"]
    lines += ["", "## Hierarchy layout blocks (optional C4 extension)", "", "| Node | Kind | Paths | Note |", "|---|---|---|---|"]
    for h in m["hierarchy"]:
        if "layout" in h:
            lines.append(f"| {h['id']} | {h['kind']} | {'<br>'.join(h['layout']['paths'])} | {h['layout']['note']} |")
    lo = Counter(x["kind"] for x in m["layoutOnly"])
    lines += ["", "## Layout-only paths", "",
              f"{len(m['layoutOnly'])} paths (unmapped children of every ancestor of a mapped path): "
              + ", ".join(f"{k} {v}" for k, v in sorted(lo.items())) + ".", ""]
    lines += ["## Schematic", "",
              f"{st['schematic_items']} items from `references/pic_map_schematic.js` run under node "
              "(`scripts/lvs/schematic_export.js`); fragments drawn with `currentColor`. "
              f"Groups: {', '.join(g['id'] for g in m['schematic']['groups'])}.", ""]
    REPORT.write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="validate the existing manifest and golden list only")
    a = ap.parse_args()
    extra = None
    if not a.check:
        r = export()
        extra = {k: r[k] for k in ("unused_aliases",)}
        print(f"exported {MANIFEST.relative_to(ROOT)}; NET_LABEL text occurrences {r['n_net_labels']}; "
              f"golden {len(r['golden'])}")
    return 0 if check(extra) else 1


if __name__ == "__main__":
    sys.exit(main())
