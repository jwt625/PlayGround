"""Export a KLayout layer properties file (.lyp) for outputs/layout.gds.

Names, groups, patterns and default visibility come from config/lyp.yaml; layer numbers from
config/layers.yaml; fill and frame colors from config/render.yaml (the class that rasterizes the layer).
One entry per layer present in the GDS; config layers absent from the GDS are skipped and reported.

Usage (from the project root):
    PY=../20251129_gdsfactory/.venv/bin/python
    $PY scripts/export_lyp.py                 # write outputs/infinera_pic.lyp
    $PY scripts/export_lyp.py --check         # also load it in KLayout, verify round trip, render a PNG
    $PY scripts/export_lyp.py --check --png .scratch/W11/die_lyp.png
"""

from __future__ import annotations

import argparse
import colorsys
import hashlib
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import klayout.db as kdb
import yaml

ROOT = Path(__file__).resolve().parents[1]
GDS = ROOT / "outputs" / "layout.gds"
PATTERN_RE = re.compile(r"^I(\d+)$")
N_STANDARD_PATTERNS = 47  # I0..I46 in klayout 0.30.5 (DevLog-003)


def _load(name: str) -> dict:
    return yaml.safe_load((ROOT / "config" / name).read_text())


def _hex(rgb) -> str:
    return "#" + "".join(f"{int(c):02x}" for c in rgb)


def _rel_lum(rgb: tuple[int, int, int]) -> float:
    """WCAG 2 relative luminance of an sRGB color (0-255 channels)."""
    def ch(c: float) -> float:
        c /= 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (ch(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: tuple[int, int, int], b: tuple[int, int, int]) -> float:
    la, lb = sorted((_rel_lum(a), _rel_lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def lift(rgb: tuple[int, int, int], bg: tuple[int, int, int], min_contrast: float) -> tuple[int, int, int]:
    """Raise HLS lightness (hue and saturation kept) until the color reaches min_contrast against bg."""
    if contrast(rgb, bg) >= min_contrast:
        return rgb
    h, l0, sat = colorsys.rgb_to_hls(*(c / 255 for c in rgb))
    lo, hi = l0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        cand = tuple(round(c * 255) for c in colorsys.hls_to_rgb(h, mid, sat))
        lo, hi = (lo, mid) if contrast(cand, bg) >= min_contrast else (mid, hi)
    return tuple(round(c * 255) for c in colorsys.hls_to_rgb(h, hi, sat))


def gds_layers(path: Path) -> dict[tuple[int, int], dict]:
    """Layers that hold at least one shape anywhere under the top cell, with shape and text counts."""
    ly = kdb.Layout()
    ly.read(str(path))
    top = ly.top_cell()
    out: dict[tuple[int, int], dict] = {}
    for li in ly.layer_indexes():
        info = ly.get_info(li)
        n_shapes = n_text = 0
        it = top.begin_shapes_rec(li)
        while not it.at_end():
            n_shapes += 1
            n_text += it.shape().is_text()
            it.next()
        if n_shapes:
            out[(info.layer, info.datatype)] = {"shapes": n_shapes, "texts": n_text}
    return out


def build_entries() -> tuple[list[dict], list[str], dict]:
    """Resolve config into groups of layer entries. Returns (groups, absent layer names, present-layer stats)."""
    cfg = _load("lyp.yaml")
    lmap = {k: tuple(v["layer"]) for k, v in _load("layers.yaml")["layers"].items()}
    colors: dict[tuple[int, int], list[int]] = {}
    for cls in _load("render.yaml")["classes"]:
        for ld in cls["layers"]:
            if tuple(ld) in colors:
                raise SystemExit(f"render.yaml: layer {ld} in two classes")
            colors[tuple(ld)] = cls["color"]
    present = gds_layers(GDS)

    groups, absent, seen = [], [], set()
    for grp in cfg["groups"]:
        entries = []
        for key, c in grp["layers"].items():
            if key not in lmap:
                raise SystemExit(f"lyp.yaml: {key} not in layers.yaml")
            ld = lmap[key]
            seen.add(ld)
            if ld not in present:
                absent.append(f"{key} {ld[0]}/{ld[1]}")
                continue
            m = PATTERN_RE.match(c["pattern"])
            if not m or int(m.group(1)) >= N_STANDARD_PATTERNS:
                raise SystemExit(f"lyp.yaml: {key} pattern {c['pattern']} is not a standard I0..I{N_STANDARD_PATTERNS - 1}")
            src = c.get("color") or colors.get(ld)
            if src is None:
                raise SystemExit(f"lyp.yaml: {key} has no render.yaml class and no color")
            src = tuple(src)
            rgb = lift(src, tuple(cfg["background"]), cfg["min_contrast"])
            entries.append({
                "key": key, "ld": ld, "name": c["name"], "pattern": c["pattern"],
                "visible": bool(c["visible"]), "width": int(c.get("width", cfg["default_width"])),
                "color": _hex(rgb), "src_color": _hex(src),
            })
        if entries:
            groups.append({"name": grp["name"], "entries": entries})
    missing = sorted(set(present) - seen)
    if missing:
        raise SystemExit(f"GDS layers missing from lyp.yaml: {missing}")
    return groups, absent, present


def _sub(parent: ET.Element, tag: str, text: str) -> None:
    ET.SubElement(parent, tag).text = text


def _fill_layer(el: ET.Element, e: dict) -> None:
    # Field order as KLayout writes it (LayoutView.save_layer_props).
    _sub(el, "frame-color", e["color"])
    _sub(el, "fill-color", e["color"])
    _sub(el, "dither-pattern", e["pattern"])
    _sub(el, "valid", "true")
    _sub(el, "visible", str(e["visible"]).lower())
    _sub(el, "transparent", "false")
    _sub(el, "width", str(e["width"]))
    _sub(el, "name", e["name"])
    _sub(el, "source", f"{e['ld'][0]}/{e['ld'][1]}@1")


def to_xml(groups: list[dict]) -> bytes:
    root = ET.Element("layer-properties")
    for g in groups:
        gp = ET.SubElement(root, "properties")
        _sub(gp, "expanded", "true")
        _sub(gp, "valid", "true")
        _sub(gp, "visible", "true")
        _sub(gp, "name", g["name"])
        _sub(gp, "source", "*/*@*")  # group node source as KLayout writes it (neutral filter)
        for e in g["entries"]:
            _fill_layer(ET.SubElement(gp, "group-members"), e)
    ET.indent(root, space=" ")
    return b'<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(root, encoding="utf-8") + b"\n"


def check(lyp: Path, groups: list[dict], png: Path | None) -> int:
    """Load GDS + lyp into a KLayout LayoutView; verify parse, source resolution and round trip; render."""
    import klayout.lay as klay

    view = klay.LayoutView()
    view.load_layout(str(GDS), False)
    view.load_layer_props(str(lyp))
    want = {e["ld"]: e for g in groups for e in g["entries"]}
    want_groups = [g["name"] for g in groups]
    got, got_groups, errors = {}, [], []
    it = view.begin_layers()
    while not it.at_end():
        n = it.current()
        if n.has_children():
            got_groups.append(n.name)
        else:
            ld = (n.source_layer, n.source_datatype)
            if n.layer_index() < 0:
                errors.append(f"source {n.source} does not resolve to a layout layer")
            got[ld] = n
        it.next()
    if got_groups != want_groups:
        errors.append(f"groups {got_groups} != {want_groups}")
    if set(got) != set(want):
        errors.append(f"layer set mismatch: extra {sorted(set(got) - set(want))}, missing {sorted(set(want) - set(got))}")
    for ld, e in want.items():
        n = got.get(ld)
        if n is None:
            continue
        rt = {
            "name": (n.name, e["name"]),
            "visible": (n.visible, e["visible"]),
            "valid": (n.valid, True),
            "pattern": (f"I{n.dither_pattern}", e["pattern"]),
            "fill": (f"#{n.fill_color & 0xFFFFFF:06x}", e["color"]),
            "frame": (f"#{n.frame_color & 0xFFFFFF:06x}", e["color"]),
            "width": (n.width, e["width"]),
        }
        for field, (a, b) in rt.items():
            if a != b:
                errors.append(f"{e['key']}: {field} {a!r} != {b!r}")
    n_hidden = sum(not e["visible"] for e in want.values())
    print(f"klayout: {len(got)} layer entries in {len(got_groups)} groups parsed, "
          f"{sum(n.layer_index() >= 0 for n in got.values())} sources resolved, {n_hidden} hidden")
    if png:
        png.parent.mkdir(parents=True, exist_ok=True)
        view.set_config("background-color", _hex(_load("lyp.yaml")["background"]))
        view.set_config("grid-visible", "false")
        view.max_hier()
        view.zoom_fit()
        view.save_image(str(png), 2400, 2400)
        print(f"render: {png.relative_to(ROOT) if png.is_relative_to(ROOT) else png}")
    for err in errors:
        print("ERROR", err)
    return 1 if errors else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="load in KLayout and verify the round trip")
    ap.add_argument("--png", type=Path, help="with --check: render the full die with the properties to this PNG")
    args = ap.parse_args()

    groups, absent, present = build_entries()
    out = ROOT / _load("lyp.yaml")["output"]
    data = to_xml(groups)
    out.write_bytes(data)
    n = sum(len(g["entries"]) for g in groups)
    print(f"wrote {out.relative_to(ROOT)}: {n} layers in {len(groups)} groups, {len(data)} B, "
          f"sha256 {hashlib.sha256(data).hexdigest()}")
    print(f"GDS layers present: {len(present)}; config layers absent from the GDS (skipped): {', '.join(absent) or 'none'}")
    for g in groups:
        for e in g["entries"]:
            st = present[e["ld"]]
            lifted = f"(from {e['src_color']})" if e["src_color"] != e["color"] else " " * 14
            print(f"  {e['ld'][0]:>3}/{e['ld'][1]:<2} {e['pattern']:<4} {'vis ' if e['visible'] else 'HIDE'} "
                  f"{e['color']} {lifted} shapes={st['shapes']:<6} texts={st['texts']:<4} {e['name']}")
    if args.check:
        png = (Path.cwd() / args.png) if args.png and not args.png.is_absolute() else args.png
        return check(out, groups, png)
    return 0


if __name__ == "__main__":
    sys.exit(main())
