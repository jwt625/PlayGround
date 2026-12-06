"""Raw GDSII record reader and instance-path tree (gdsjam contract C1).

Reads the stream record by record in one pass, so SREF/AREF order inside each structure is the file record order by
construction (no library re-sorting). Only what the LVS manifest needs is decoded:
- structures: name, SREF/AREF records (ordinal, child, STRANS/MAG/ANGLE, XY, COLROW, PROPATTR/PROPVALUE),
  own-geometry bbox (BOUNDARY, BOX, PATH vertices; PATH half-width added), TEXT records;
- library units.

Instance path (C1): segments from the top cell; segment = instance name when the record carries one that is unique among
its siblings, else `@<ordinal>` (unnamed) or `<name>@<ordinal>` (duplicated name). `%`, `/`, `[`, `]`, `@` inside names
are percent-encoded (%25 %2F %5B %5D %40); paths are matched in this canonical form. ordinal = 0-based index of the
SREF/AREF record among the SREF/AREF records of its parent, in file record order. AREF element suffix `[col,row]`.

Affine convention: (a, b, c, d, tx, ty) with x' = a*x + c*y + tx, y' = b*x + d*y + ty (SVG matrix order).
GDS order: reflect about x (if STRANS bit 0x8000), then magnify, then rotate CCW by ANGLE, then translate.
Bounding boxes (DBU, float): own polygon/box/path vertices (TEXT excluded); a cell's hierarchical bbox = union of its
own bbox and, per reference, the axis-aligned bbox of the four child-bbox corners under the reference transform
(AREF: the four corner elements of the lattice). The world bbox of an occurrence = axis-aligned bbox of the four
corners of its cell's hierarchical bbox under the composed top-to-occurrence transform.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from pathlib import Path

# record types
HEADER, BGNLIB, LIBNAME, UNITS, ENDLIB = 0x00, 0x01, 0x02, 0x03, 0x04
BGNSTR, STRNAME, ENDSTR = 0x05, 0x06, 0x07
BOUNDARY, PATH, SREF, AREF, TEXT = 0x08, 0x09, 0x0A, 0x0B, 0x0C
LAYER, DATATYPE, WIDTH, XY, ENDEL, SNAME, COLROW = 0x0D, 0x0E, 0x0F, 0x10, 0x11, 0x12, 0x13
TEXTTYPE, STRING, STRANS, MAG, ANGLE = 0x16, 0x19, 0x1A, 0x1B, 0x1C
PROPATTR, PROPVALUE, BOX, BOXTYPE, PATHTYPE = 0x2B, 0x2C, 0x2D, 0x2E, 0x21

Affine = tuple[float, float, float, float, float, float]
BBox = tuple[float, float, float, float]
IDENTITY: Affine = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def _real8(b: bytes) -> float:
    sign = b[0] & 0x80
    exp = (b[0] & 0x7F) - 64
    mant = int.from_bytes(b[1:8], "big")
    v = mant / (1 << 56) * (16.0**exp)
    return -v if sign else v


def _str(b: bytes) -> str:
    return b.rstrip(b"\0").decode("ascii", errors="replace")


def _cos_sin(deg: float) -> tuple[float, float]:
    """Exact values for multiples of 90 deg (no 6e-17 residue)."""
    q = deg % 360.0
    exact = {0.0: (1.0, 0.0), 90.0: (0.0, 1.0), 180.0: (-1.0, 0.0), 270.0: (0.0, -1.0)}
    if q in exact:
        return exact[q]
    r = math.radians(deg)
    return math.cos(r), math.sin(r)


def strans_affine(reflect: bool, mag: float, angle: float, tx: float, ty: float) -> Affine:
    c, s = _cos_sin(angle)
    if reflect:  # (x, y) -> (x, -y), then rotate
        return (mag * c, mag * s, mag * s, -mag * c, tx, ty)
    return (mag * c, mag * s, -mag * s, mag * c, tx, ty)


def compose(p: Affine, q: Affine) -> Affine:
    """p after q (apply q first)."""
    a1, b1, c1, d1, e1, f1 = p
    a2, b2, c2, d2, e2, f2 = q
    return (a1 * a2 + c1 * b2, b1 * a2 + d1 * b2, a1 * c2 + c1 * d2, b1 * c2 + d1 * d2,
            a1 * e2 + c1 * f2 + e1, b1 * e2 + d1 * f2 + f1)


def apply(m: Affine, x: float, y: float) -> tuple[float, float]:
    a, b, c, d, e, f = m
    return a * x + c * y + e, b * x + d * y + f


def bbox_xform(m: Affine, bb: BBox | None) -> BBox | None:
    if bb is None:
        return None
    pts = [apply(m, x, y) for x in (bb[0], bb[2]) for y in (bb[1], bb[3])]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def bbox_union(a: BBox | None, b: BBox | None) -> BBox | None:
    if a is None:
        return b
    if b is None:
        return a
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


@dataclass
class Ref:
    ordinal: int
    kind: str  # "sref" | "aref"
    child: str
    reflect: bool
    mag: float
    angle: float
    xy: list[tuple[int, int]]
    cols: int = 1
    rows: int = 1
    props: dict[int, str] = field(default_factory=dict)
    abs_mag: bool = False
    abs_angle: bool = False

    @property
    def name(self) -> str | None:
        return self.props.get(0)

    def affine(self) -> Affine:
        x, y = self.xy[0]
        return strans_affine(self.reflect, self.mag, self.angle, float(x), float(y))

    def element_affine(self, col: int, row: int) -> Affine:
        """Transform of AREF element (col, row); for SREF only (0, 0) is valid."""
        if self.kind == "sref":
            return self.affine()
        (x0, y0), (x1, y1), (x2, y2) = self.xy[:3]
        cvx, cvy = (x1 - x0) / self.cols, (y1 - y0) / self.cols
        rvx, rvy = (x2 - x0) / self.rows, (y2 - y0) / self.rows
        tx = x0 + col * cvx + row * rvx
        ty = y0 + col * cvy + row * rvy
        return strans_affine(self.reflect, self.mag, self.angle, tx, ty)

    def corner_elements(self) -> list[tuple[int, int]]:
        if self.kind == "sref":
            return [(0, 0)]
        return sorted({(c, r) for c in (0, self.cols - 1) for r in (0, self.rows - 1)})


@dataclass
class Text:
    layer: int
    texttype: int
    string: str
    xy: tuple[int, int]


@dataclass
class Cell:
    name: str
    refs: list[Ref] = field(default_factory=list)
    own_bbox: BBox | None = None
    texts: list[Text] = field(default_factory=list)
    n_boundary: int = 0
    segments: list[str] = field(default_factory=list)  # C1 segment per ref (same index as refs)


@dataclass
class Library:
    cells: dict[str, Cell]
    order: list[str]
    user_unit: float  # user units per DBU
    meters_per_dbu: float

    @property
    def um_per_dbu(self) -> float:
        return self.meters_per_dbu * 1e6


def read_gds(path: str | Path) -> Library:
    data = Path(path).read_bytes()
    cells: dict[str, Cell] = {}
    order: list[str] = []
    cur: Cell | None = None
    el: int | None = None
    el_state: dict = {}
    user_unit = meters = 0.0
    i, n = 0, len(data)
    while i < n:
        length, rt, _dt = struct.unpack(">HBB", data[i:i + 4])
        if length < 4:
            break
        body = data[i + 4:i + length]
        i += length
        if rt == UNITS:
            user_unit, meters = _real8(body[:8]), _real8(body[8:16])
        elif rt == STRNAME:
            cur = Cell(_str(body))
            cells[cur.name] = cur
            order.append(cur.name)
        elif rt == ENDSTR:
            cur = None
        elif rt in (BOUNDARY, PATH, SREF, AREF, TEXT, BOX):
            el = rt
            el_state = {"props": {}, "reflect": False, "mag": 1.0, "angle": 0.0, "width": 0, "absm": False, "absa": False}
        elif el is None:
            continue
        elif rt == SNAME:
            el_state["sname"] = _str(body)
        elif rt == STRANS:
            flags = struct.unpack(">H", body[:2])[0]
            el_state["reflect"] = bool(flags & 0x8000)
            el_state["absm"] = bool(flags & 0x0004)
            el_state["absa"] = bool(flags & 0x0002)
        elif rt == MAG:
            el_state["mag"] = _real8(body)
        elif rt == ANGLE:
            el_state["angle"] = _real8(body)
        elif rt == COLROW:
            el_state["cols"], el_state["rows"] = struct.unpack(">hh", body[:4])
        elif rt == LAYER:
            el_state["layer"] = struct.unpack(">h", body)[0]
        elif rt == TEXTTYPE:
            el_state["texttype"] = struct.unpack(">h", body)[0]
        elif rt == WIDTH:
            el_state["width"] = struct.unpack(">i", body)[0]
        elif rt == STRING:
            el_state["string"] = _str(body)
        elif rt == XY:
            v = struct.unpack(f">{len(body) // 4}i", body)
            el_state["xy"] = list(zip(v[0::2], v[1::2], strict=True))
        elif rt == PROPATTR:
            el_state["attr"] = struct.unpack(">h", body)[0]
        elif rt == PROPVALUE:
            el_state["props"][el_state.get("attr", -1)] = _str(body)
        elif rt == ENDEL:
            assert cur is not None
            if el in (SREF, AREF):
                if el_state["absm"] or el_state["absa"]:
                    raise NotImplementedError(f"absolute MAG/ANGLE in {cur.name}: not used by this layout")
                cur.refs.append(Ref(
                    ordinal=len(cur.refs), kind="sref" if el == SREF else "aref", child=el_state["sname"],
                    reflect=el_state["reflect"], mag=el_state["mag"], angle=el_state["angle"], xy=el_state["xy"],
                    cols=el_state.get("cols", 1), rows=el_state.get("rows", 1), props=el_state["props"]))
            elif el in (BOUNDARY, BOX, PATH):
                xs = [p[0] for p in el_state["xy"]]
                ys = [p[1] for p in el_state["xy"]]
                h = abs(el_state["width"]) / 2 if el == PATH else 0.0
                cur.own_bbox = bbox_union(cur.own_bbox, (min(xs) - h, min(ys) - h, max(xs) + h, max(ys) + h))
                cur.n_boundary += 1
            elif el == TEXT:
                cur.texts.append(Text(el_state.get("layer", -1), el_state.get("texttype", 0),
                                      el_state.get("string", ""), el_state["xy"][0]))
            el = None
    lib = Library(cells, order, user_unit, meters)
    _assign_segments(lib)
    return lib


# C1 escaping (amendment 2026-12-05): only these characters inside an instance name are percent-encoded
_ESC = {"%": "%25", "/": "%2F", "[": "%5B", "]": "%5D", "@": "%40"}
_UNESC = {v: k for k, v in _ESC.items()}


def escape_name(name: str) -> str:
    return "".join(_ESC.get(ch, ch) for ch in name)


def unescape_name(text: str) -> str:
    """Inverse of escape_name; only the five C1 escapes are decoded (uppercase hex, as escape_name writes them)."""
    out, i = [], 0
    while i < len(text):
        tok = text[i:i + 3]
        if tok in _UNESC:
            out.append(_UNESC[tok])
            i += 3
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def format_segment(name: str | None, ordinal: int, unique: bool, element: tuple[int, int] | None = None) -> str:
    """C1 segment: escaped name if named and unique among siblings, else '@<ordinal>' or '<escaped name>@<ordinal>';
    optional AREF element suffix '[col,row]'."""
    if not name:
        seg = f"@{ordinal}"
    elif unique:
        seg = escape_name(name)
    else:
        seg = f"{escape_name(name)}@{ordinal}"
    return seg + (f"[{element[0]},{element[1]}]" if element is not None else "")


def parse_segment(seg: str) -> tuple[str | None, int | None, tuple[int, int] | None]:
    """C1 segment -> (unescaped name | None, ordinal | None, (col, row) | None). Raises ValueError if malformed.
    Unescaped '@', '[' and ']' only occur as separators, since they are escaped inside names."""
    elem = None
    if "[" in seg:
        head, tail = seg.split("[", 1)
        if not tail.endswith("]") or "[" in tail[:-1] or "]" in tail[:-1]:
            raise ValueError(f"bad element suffix in {seg!r}")
        c, r = tail[:-1].split(",")
        elem = (int(c), int(r))
        seg = head
    if "]" in seg:
        raise ValueError(f"stray ']' in {seg!r}")
    ordinal = None
    if "@" in seg:
        head, o = seg.split("@", 1)
        if not o.isdigit():
            raise ValueError(f"bad ordinal in {seg!r}")
        ordinal = int(o)
        seg = head
    name = unescape_name(seg) if seg else None
    if name is None and ordinal is None:
        raise ValueError("empty segment")
    return name, ordinal, elem


def _assign_segments(lib: Library) -> None:
    """Uniqueness is decided on the raw (unescaped) names."""
    for cell in lib.cells.values():
        counts: dict[str, int] = {}
        for r in cell.refs:
            if r.name:
                counts[r.name] = counts.get(r.name, 0) + 1
        cell.segments = [format_segment(r.name, r.ordinal, bool(r.name) and counts[r.name] == 1) for r in cell.refs]


class Tree:
    """Hierarchical bboxes and occurrence enumeration for one top cell."""

    def __init__(self, lib: Library, top: str):
        self.lib = lib
        self.top = top
        self._hb: dict[str, BBox | None] = {}

    def hbbox(self, name: str) -> BBox | None:
        if name in self._hb:
            return self._hb[name]
        cell = self.lib.cells[name]
        bb = cell.own_bbox
        for r in cell.refs:
            cb = self.hbbox(r.child)
            for col, row in r.corner_elements():
                bb = bbox_union(bb, bbox_xform(r.element_affine(col, row), cb))
        self._hb[name] = bb
        return bb

    def occurrences(self, max_level: int | None = None):
        """Yield (path, level, cell_name, ref | None, affine, world_bbox) depth first, file order. AREFs are yielded
        once as a whole (path without element suffix, affine of element [0,0], world bbox of the whole array) and are
        not descended into (their children are reached through element paths only)."""
        stack = [("", 0, self.top, None, IDENTITY)]
        while stack:
            path, level, name, ref, m = stack.pop()
            if ref is not None and ref.kind == "aref":
                wb = None
                for col, row in ref.corner_elements():
                    wb = bbox_union(wb, bbox_xform(m, bbox_xform(ref.element_affine(col, row), self.hbbox(name))))
                yield path, level, name, ref, compose(m, ref.element_affine(0, 0)), wb
                continue
            yield path or "/", level, name, ref, m, bbox_xform(m, self.hbbox(name))
            if max_level is not None and level >= max_level:
                continue
            cell = self.lib.cells[name]
            for r, seg in reversed(list(zip(cell.refs, cell.segments, strict=True))):
                child_m = m if r.kind == "aref" else compose(m, r.affine())
                stack.append((f"{path}/{seg}", level + 1, r.child, r, child_m))

    def resolve(self, path: str) -> tuple[str, Affine, BBox | None, int]:
        """Resolve a C1 path -> (cell name, composed affine, world bbox, level). Raises KeyError if not found."""
        name, m = self.top, IDENTITY
        segs = [s for s in path.split("/") if s] if path not in ("", "/") else []
        for si, seg in enumerate(segs):
            try:
                _n, _o, elem = parse_segment(seg)
            except ValueError as e:
                raise KeyError(f"{path}: {e}") from None
            if elem is not None:
                seg = seg[: seg.index("[")]
            cell = self.lib.cells[name]
            if seg not in cell.segments:  # exact, case-sensitive (C1 strings are compared verbatim)
                raise KeyError(f"{path}: segment {seg!r} not in {name}")
            k = cell.segments.index(seg)
            ref = cell.refs[k]
            if ref.kind == "aref" and elem is None:
                if si != len(segs) - 1:
                    raise KeyError(f"{path}: AREF segment {seg!r} without element suffix is not terminal")
                wb = None
                for col, row in ref.corner_elements():
                    wb = bbox_union(wb, bbox_xform(m, bbox_xform(ref.element_affine(col, row), self.hbbox(ref.child))))
                return ref.child, compose(m, ref.element_affine(0, 0)), wb, len(segs)
            if elem is not None:
                if ref.kind != "aref" or not (0 <= elem[0] < ref.cols and 0 <= elem[1] < ref.rows):
                    raise KeyError(f"{path}: bad element {elem} on {ref.kind}")
                m = compose(m, ref.element_affine(*elem))
            else:
                m = compose(m, ref.affine())
            name = ref.child
        return name, m, bbox_xform(m, self.hbbox(name)), len(segs)
