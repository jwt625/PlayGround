"""W4-A inter-subsystem optical routes: TX facet routes and RX signal routes. Parameters: config/chip.yaml
`optical_routes` (anchors and control lengths measured from the micrograph trench bands, image px).

Route model (one gdsfactory path per route, extruded with the shared `trench_wg` cross-section):
    start port -> anchor 1 -> ... -> anchor n -> end port. Every anchor is (x, y, heading); consecutive anchors are
    joined by a cubic Bezier whose control points sit `ctrl_px[i] = [a, b]` along the two headings (the gdsfactory
    `bend_s` construction, with measured, unequal control lengths), or by an exact straight when both headings equal the
    chord direction (vertical runs on a port axis). The path is G1 (tangent continuous) by construction.
    Why Bezier and not straight + arc: the micrograph bends have continuously varying curvature; a corner model with
    circular arcs left 40-60 px systematic errors on the long S-sweeps, the Bezier chain fits within ~5-12 px rms.
    Anchor x may be "start" / "end" (the start / end port x); heading is screen degrees (0 E, 90 S, 180 W, 270 N)
    or one of E / S / W / N. The route leaves / enters each port along the port orientation (the facet ports are
    tilted by -6.98 deg since the cleanup pass of 2026-12-05).
Routes are direct children of `infinera_pic` named `route_<key>`, drawn in the chip frame (identity placement); o1
mates the start port, o2 the end port (exact port centres). Cell info: radius / min_bend_radius (smallest radius of
curvature, um), length_um.

API:
    add_routes(c, refs) -> list of route instances (refs = {instance name: instance} from pic.chip)
    route_points_px(key, ports_px, step_px) -> dense centre line of a configured route in image px
                                             (ports_px values (x, y, GDS orientation))
    band_centres(line_px, ...) -> band-centre samples measured on the micrograph along a centre line
    deviation(key, ports_px) -> distance statistics of the measured band centres to the route (verification)
CLI (from scripts/):  python -m pic.routing.optical [--gds ../outputs/layout.gds]   deviation table vs the micrograph
                      python -m pic.routing.optical --figures   regenerate the route figures in outputs/regions
                      (FIGURES: name -> image px bbox, output scale; micrograph | layout panels)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from functools import cache, lru_cache
from pathlib import Path

import gdsfactory as gf
import numpy as np
import yaml

_HARNESS = Path(__file__).resolve().parents[2] / "harness"
if str(_HARNESS) not in sys.path:
    sys.path.insert(0, str(_HARNESS))
from geom import CONFIG, ROOT, len_px_to_um, len_um_to_px, pts_px_to_um, um_to_px  # noqa: E402

from pic.cells.xsections import trench_wg  # noqa: E402

TOL_UM = 0.002
HEADINGS = {"E": 0.0, "S": 90.0, "W": 180.0, "N": 270.0}


@cache
def cfg() -> dict:
    return yaml.safe_load((CONFIG / "chip.yaml").read_text())["optical_routes"]


# --- geometry in image px (x right, y down; heading in screen degrees) ------------------------------------------------
def _unit(h_deg: float) -> np.ndarray:
    return np.array([math.cos(math.radians(h_deg)), math.sin(math.radians(h_deg))])


def port_headings(p0, p1) -> tuple[float, float]:
    """Screen headings (deg, y down) of the route at its start and end port. p = (x, y) or (x, y, orientation): the
    route leaves the start port along its GDS orientation o (screen heading -o) and arrives at the end port against
    it (screen heading -(o + 180)). Without an orientation the port is taken as vertical (old behaviour)."""
    h_vert = 90.0 if p1[1] > p0[1] else 270.0
    h0 = (-float(p0[2])) % 360 if len(p0) > 2 else h_vert
    h1 = (-(float(p1[2]) + 180.0)) % 360 if len(p1) > 2 else h_vert
    return h0, h1


def anchors_px(key: str, p0, p1) -> list[tuple[float, float, float]]:
    """Start port, configured anchors, end port as (x, y, heading) in image px / screen degrees."""
    s = cfg()[key]
    h0, h1 = port_headings(p0, p1)
    out = [(float(p0[0]), float(p0[1]), h0)]
    for x, y, h in s["anchors_px"]:
        xx = p0[0] if x == "start" else p1[0] if x == "end" else float(x)
        out.append((float(xx), float(y), HEADINGS[h] if isinstance(h, str) else float(h)))
    out.append((float(p1[0]), float(p1[1]), h1))
    return out


def pieces_px(key: str, p0, p1, step_px: float = 3.0) -> list[np.ndarray]:
    """One point array per piece (straight: 2 points; Bezier: dense)."""
    A = anchors_px(key, p0, p1)
    ctrl = cfg()[key]["ctrl_px"]
    if len(ctrl) != len(A) - 1:
        raise ValueError(f"{key}: need {len(A) - 1} ctrl pairs, got {len(ctrl)}")
    out = []
    for i in range(len(A) - 1):
        a, b = np.array(A[i][:2]), np.array(A[i + 1][:2])
        chord = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
        if abs((A[i][2] - chord + 180) % 360 - 180) < 1e-9 and abs((A[i + 1][2] - chord + 180) % 360 - 180) < 1e-9:
            out.append(np.array([a, b]))
            continue
        la, lb = ctrl[i]
        P = np.array([a, a + la * _unit(A[i][2]), b - lb * _unit(A[i + 1][2]), b])
        n = max(16, int(np.linalg.norm(b - a) / step_px))
        t = np.linspace(0, 1, n + 1)[:, None]
        out.append((1 - t) ** 3 * P[0] + 3 * (1 - t) ** 2 * t * P[1] + 3 * (1 - t) * t ** 2 * P[2] + t ** 3 * P[3])
    return out


def _join(pieces: list[np.ndarray]) -> np.ndarray:
    return np.vstack([pieces[0]] + [p[1:] for p in pieces[1:]])


def route_points_px(key: str, ports_px: dict, step_px: float = 2.0) -> np.ndarray:
    s = cfg()[key]
    return _join(pieces_px(key, ports_px[tuple(s["from"])], ports_px[tuple(s["to"])], step_px))


def min_radius(points) -> float:
    """Smallest radius of curvature of a dense polyline (same unit); inf for a straight."""
    P = np.asarray(points, float)
    if len(P) < 3:
        return math.inf
    a, b, c = P[:-2], P[1:-1], P[2:]
    ab, bc, ca = np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)
    cross = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
    with np.errstate(divide="ignore"):
        r = ab * bc * ca / np.maximum(2 * cross, 1e-30)
    return float(r.min())


# --- gdsfactory cell --------------------------------------------------------------------------------------------------
@gf.cell
def optical_route(points_um: tuple[tuple[float, float], ...], start_angle: float, end_angle: float,
                  rmin_um: float) -> gf.Component:
    """trench_wg path through absolute chip-frame points (um); o1 at the first point, o2 at the last."""
    p = gf.Path(np.asarray(points_um))
    p.start_angle, p.end_angle = start_angle, end_angle
    xs = trench_wg(radius=round(rmin_um, 3))
    c = gf.path.extrude(p, cross_section=xs)
    c.info["radius"] = round(rmin_um, 3)
    c.info["min_bend_radius"] = round(rmin_um, 3)
    c.info["length_um"] = round(p.length(), 3)
    return c


def _port_px(port) -> tuple[float, float, float]:
    x, y = um_to_px(*port.center)
    return float(x), float(y), float(port.orientation) % 360


def add_routes(c: gf.Component, refs: dict) -> list:
    out = []
    for key, s in cfg().items():
        a, b = refs[s["from"][0]].ports[s["from"][1]], refs[s["to"][0]].ports[s["to"][1]]
        pcs = pieces_px(key, _port_px(a), _port_px(b))
        rmin_px = min(min_radius(pc) for pc in pcs)
        pts = pts_px_to_um(_join(pcs))
        pts[0], pts[-1] = a.center, b.center  # exact port centres
        keep = np.concatenate([[True], np.hypot(*np.diff(pts, axis=0).T) > 1e-4])
        pts = np.round(pts[keep], 4)
        cell = optical_route(tuple(map(tuple, pts.tolist())), float(a.orientation) % 360,
                             float(b.orientation + 180) % 360, len_px_to_um(min(rmin_px, 1e6)))
        r = c.add_ref(cell, name=f"route_{key}")
        for pn, tgt in (("o1", a), ("o2", b)):
            e = r.ports[pn]
            d = math.hypot(e.center[0] - tgt.center[0], e.center[1] - tgt.center[1])
            facing = abs((e.orientation - tgt.orientation) % 360 - 180) < 0.01
            if d > TOL_UM or not facing:
                raise ValueError(f"route_{key}.{pn} misses {tgt.name} by {d:.4f} um (facing ok: {facing})")
        out.append(r)
    return out


# --- verification against the micrograph ------------------------------------------------------------------------------
_TILES = ROOT / "references" / "tiles"
_HALF = 70  # template half width, px (band envelope ~110 px)


@lru_cache(maxsize=12)
def _tile(tx: int, ty: int) -> np.ndarray:
    from PIL import Image

    with Image.open(_TILES / f"{tx}_{ty}.png") as im:
        return np.asarray(im.convert("L"), dtype=np.float32)


def _sample(xs, ys) -> np.ndarray:
    """Bilinear grey value at image px from the tile set (never the full image)."""
    from scipy.ndimage import map_coordinates

    T = json.loads((_TILES / "manifest.json").read_text())["tile"]
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    out = np.zeros(xs.shape, np.float32)
    tx, ty = np.floor(xs / T).astype(int), np.floor(ys / T).astype(int)
    for a, b in set(zip(tx.ravel().tolist(), ty.ravel().tolist(), strict=True)):
        m = (tx == a) & (ty == b)
        out[m] = map_coordinates(_tile(a, b), [ys[m] - b * T, xs[m] - a * T], order=1, mode="nearest")
    return out


def _normals(P: np.ndarray) -> np.ndarray:
    t = np.gradient(P, axis=0)
    t /= np.hypot(*t.T)[:, None]
    return np.column_stack([-t[:, 1], t[:, 0]])


def _resample(P: np.ndarray, step: float) -> np.ndarray:
    sl = np.hypot(*np.diff(P, axis=0).T)
    cum = np.concatenate([[0], np.cumsum(sl)])
    s = np.arange(0, cum[-1] + 1e-9, step)
    return np.column_stack([np.interp(s, cum, P[:, 0]), np.interp(s, cum, P[:, 1])])


def band_centres(line_px, step: float = 20.0, search: float = 40.0, chunk: int = 60) -> np.ndarray:
    """Band centre along a centre line: per sample, normalised cross-correlation of the cross profile with a band
    template averaged from the same stretch of the route (chunk samples), within +-search px. Returns rows
    (x_line, y_line, x_band, y_band, signed offset px, ncc)."""
    P = _resample(np.asarray(line_px, float), step)
    N = _normals(P)
    s = np.arange(-_HALF, _HALF + 1)
    d = np.arange(-search - _HALF, search + _HALF + 1)
    rows = []
    for a in range(0, len(P), chunk):
        idx = range(a, min(len(P), a + chunk))
        tpl = np.mean([_sample(P[k, 0] + N[k, 0] * s, P[k, 1] + N[k, 1] * s) for k in idx], axis=0)
        t = (tpl - tpl.mean()) / max(tpl.std(), 1e-6)
        for k in idx:
            prof = _sample(P[k, 0] + N[k, 0] * d, P[k, 1] + N[k, 1] * d)
            win = np.lib.stride_tricks.sliding_window_view(prof, len(s))
            sd = win.std(axis=1)
            sc = ((win - win.mean(axis=1)[:, None]) * t).mean(axis=1) / np.maximum(sd, 1e-6)
            j = int(np.argmax(sc))
            dj = 0.0
            if 0 < j < len(sc) - 1:
                den = sc[j - 1] - 2 * sc[j] + sc[j + 1]
                dj = 0.5 * (sc[j - 1] - sc[j + 1]) / den if abs(den) > 1e-9 else 0.0
            off = j + dj - search
            q = P[k] + N[k] * off
            rows.append((P[k, 0], P[k, 1], q[0], q[1], off, sc[j]))
    return np.array(rows)


def deviation(key: str, ports_px: dict, thr: float = 0.7) -> dict:
    """Measured band centres along the configured route and their offsets from it (image px). Samples with a weak
    match (ncc < thr: wire shadows) and the configured `ignore_y_px` stretches (adjacent LO band in the same trench)
    are excluded."""
    rows = band_centres(route_points_px(key, ports_px))
    good = rows[:, 5] > thr
    for lo, hi in cfg()[key].get("ignore_y_px", []):
        good &= ~((rows[:, 1] >= lo) & (rows[:, 1] <= hi))
    d = np.abs(rows[good, 4])
    worst = rows[good][int(np.argmax(d))] if len(d) else None
    return {"n": len(rows), "n_good": int(good.sum()),
            "rms_px": float(np.sqrt(np.mean(d ** 2))) if len(d) else math.nan,
            "p95_px": float(np.percentile(d, 95)) if len(d) else math.nan,
            "max_px": float(d.max()) if len(d) else math.nan,
            "worst_at_px": (round(float(worst[0])), round(float(worst[1]))) if worst is not None else None,
            "rows": rows, "good": good}


# Route region figures (outputs/regions/<name>.png): image px bbox (x0, y0, x1, y1) and output px per image px.
FIGURES = {
    "tx1_facet_routes": ((1900, 13050, 5300, 18350), 0.3),
    "tx2_facet_routes": ((5300, 13050, 9800, 18350), 0.3),
    "rx_signal_sweeps": ((9900, 14800, 17500, 18350), 0.25),
    "rx_signal_inputs": ((11800, 6500, 17500, 8800), 0.3),
    "rx_tm2_north_turn": ((16650, 15900, 17550, 17100), 1.0),
    "tx2_te_facet_approach": ((5350, 17100, 6050, 18400), 1.0),
}


def figures(gds: str | Path, out_dir: str | Path = ROOT / "outputs" / "regions") -> list[Path]:
    """Write the FIGURES route region figures (micrograph | gdsfactory layout) from `gds`."""
    from roi_figure import roi_figure

    return [roi_figure(str(gds), bbox, scale, Path(out_dir) / f"{name}.png") for name, (bbox, scale) in FIGURES.items()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ports", default=str(ROOT / "outputs" / "chip_ports.yaml"))
    ap.add_argument("--gds", default=str(ROOT / "outputs" / "layout.gds"))
    ap.add_argument("--figures", action="store_true", help="regenerate the route figures in outputs/regions and exit")
    a = ap.parse_args()
    if a.figures:
        figures(a.gds)
        return
    P = yaml.safe_load(Path(a.ports).read_text())["instances"]
    ports = {(i, n): (*v["px"], v["orientation"]) for i, d in P.items() for n, v in d.items()}
    info = {}
    try:
        import checks

        top = checks.load(a.gds)
        info = {i.name: dict(i.cell.info) for i in top.insts if i.name.startswith("route_")}
    except Exception as e:  # GDS not built yet
        print(f"(no GDS info: {e})")
    print(f"{'route':8s} {'from':22s} {'to':24s} {'len um':>8s} {'Rmin um':>8s} {'Rmin px':>8s} {'n':>4s} "
          f"{'rms':>5s} {'p95':>5s} {'max':>5s}  worst at (px)")
    for key, s in cfg().items():
        r = deviation(key, ports)
        ci = info.get(f"route_{key}", {})
        rmin = ci.get("min_bend_radius", math.nan)
        print(f"{key:8s} {'.'.join(s['from']):22s} {'.'.join(s['to']):24s} {ci.get('length_um', math.nan):8.0f} "
              f"{rmin:8.0f} {len_um_to_px(rmin):8.0f} {r['n_good']:4d} {r['rms_px']:5.1f} {r['p95_px']:5.1f} "
              f"{r['max_px']:5.1f}  {r['worst_at_px']}")


if __name__ == "__main__":
    main()
