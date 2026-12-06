"""W4-E die-level pass: dummy fill over the die, missing isolation-trench rings, missing die-level text.

Parameters: config/fill.yaml (image px, tagged). Lattice basis and dot size: config/cells_die_features.yaml (W2-E);
dot cell: die_features.fill_dot (one cell, referenced by 1D arrays). Text: die_features.label / add_label. Trench
rings: box / centre-line rings built with region booleans (as die_features.iso_trench_ring), clipped by every shape
already drawn so they show only in the open field.

    build_fill_pass(top) -> gf.Component `ss_fill` (chip frame, placed at identity by chip.build_chip)
        fill_trenches    ISO_TRENCH rings missing from the subsystems (config trenches), one sub-cell per ring
        fill_dots        dot arrays: region = DIE minus (every keep-out layer of `top` grown by its clearance,
                         config fill.clearance_px) minus measured voids (boxes and the measured void-map
                         polygons) and the areas enclosed by rings with
                         fill_inside false; lattice phase per patch (fill.phase)
        fill_edge_dots   isolated measured dots at the top field edge (config fill.edge_dots_px), no clearance test
        fill_text        die-level labels missing elsewhere (config text)
    Keep-outs are read from `top` (everything already placed); the trenches and text drawn here are also keep-outs.

CLI (from scripts/):  python -m pic.routing.fill_pass [--gds PATH]   fill pass on an existing layout (timing, counts)
                      python -m pic.routing.fill_pass --figures [NAME ...]   region figures from outputs/layout.gds
                      (micrograph | layout) -> outputs/regions/fill_<name>.png (FIGURES)
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from functools import cache
from pathlib import Path

import gdsfactory as gf
import klayout.db as kdb
import numpy as np
import yaml

_HARNESS = Path(__file__).resolve().parents[2] / "harness"
if str(_HARNESS) not in sys.path:
    sys.path.insert(0, str(_HARNESS))
from geom import CONFIG, IMG_H, IMG_W, len_px_to_um, px_to_um  # noqa: E402

from pic.cells import die_features as dfe  # noqa: E402

DBU = 0.001


@cache
def cfg() -> dict:
    return yaml.safe_load((CONFIG / "fill.yaml").read_text())


def _d(px: float) -> int:
    """Image px length -> dbu."""
    return round(len_px_to_um(px) / DBU)


def _box_px(x0: float, y0: float, x1: float, y1: float) -> kdb.Box:
    (a, b), (c, d) = px_to_um(x0, y0), px_to_um(x1, y1)
    return kdb.DBox(min(a, c), min(b, d), max(a, c), max(b, d)).to_itype(DBU)


def _layer_region(comp: gf.Component, name: str) -> kdb.Region:
    return dfe.keepout_region(comp, [name])


# --- lattice phase patches -----------------------------------------------------------------------------------------
def _patches() -> tuple[np.ndarray, np.ndarray, dict]:
    """(patch id per grid cell [ny, nx], patch origins (a, b) [k, 2], grid info). Measured cells keep their phase,
    unmeasured cells take the nearest measured cell, 4-neighbours within merge_tol_px are merged (union-find)."""
    from scipy.spatial import cKDTree

    ph = cfg()["fill"]["phase"]
    f = dfe.cfg()["fill"]
    U = np.array([f["u_px"], f["v_px"]], float).T  # columns u, v
    C = float(ph["cell_px"])
    X0, Y0 = ph["grid_origin_px"]
    nx, ny = int(np.ceil((IMG_W - X0) / C)), int(np.ceil((IMG_H - Y0) / C))
    rows = np.array(ph["cells"], float)
    meas = {(int(r[0]), int(r[1])): (r[2], r[3]) for r in rows}
    tree = cKDTree(rows[:, :2])
    gy, gx = np.mgrid[0:ny, 0:nx]
    _, idx = tree.query(np.column_stack([gx.ravel(), gy.ravel()]))
    ab = rows[idx, 2:4].reshape(ny, nx, 2)
    for (i, j), v in meas.items():
        if 0 <= i < nx and 0 <= j < ny:
            ab[j, i] = v
    parent = np.arange(nx * ny)

    def find(k: int) -> int:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    tol = float(ph["merge_tol_px"])

    def close(p: np.ndarray, q: np.ndarray) -> bool:
        d = (p - q + 0.5) % 1.0 - 0.5
        return bool(np.hypot(*(U @ d)) <= tol)

    for j in range(ny):  # merge 4-neighbours whose phases are within tol of both roots' own phases (no drift)
        for i in range(nx):
            for dj, di in ((0, 1), (1, 0)):
                jj, ii = j + dj, i + di
                if jj >= ny or ii >= nx:
                    continue
                ra, rb = find(j * nx + i), find(jj * nx + ii)
                if ra != rb and close(ab.reshape(-1, 2)[ra], ab.reshape(-1, 2)[rb]):
                    parent[rb] = ra
    roots = np.array([find(k) for k in range(nx * ny)])
    uniq, pid = np.unique(roots, return_inverse=True)
    origins = ab.reshape(-1, 2)[uniq]  # the root cell's measured phase
    return pid.reshape(ny, nx), origins, {"U": U, "C": C, "X0": X0, "Y0": Y0, "nx": nx, "ny": ny}


def _drop_conflicts(R: np.ndarray, min_d: float) -> np.ndarray:
    """At patch boundaries two lattices meet: drop dots closer than min_d (centre to centre, image px) to a dot of
    another patch (the dot of the higher patch id goes)."""
    from scipy.spatial import cKDTree

    t = cKDTree(R[:, 3:5])
    drop = np.zeros(len(R), bool)
    for a, b in t.query_pairs(min_d, output_type="ndarray"):
        if R[a, 0] != R[b, 0] and not (drop[a] or drop[b]):
            drop[a if R[a, 0] > R[b, 0] else b] = True
    return R[~drop]


# --- fill ----------------------------------------------------------------------------------------------------------
def _groups(top: gf.Component, extra: gf.Component | None = None, more: list | None = None
            ) -> list[tuple[float, kdb.Region]]:
    """[(clearance px, merged region of every layer with that clearance)] from `top` (+ `extra`, e.g. the trench
    rings and text drawn by this pass, + `more` [(clearance px, region dbu)], e.g. frame rings with their own
    clearance)."""
    by_cl: dict[float, kdb.Region] = {}
    for cl, r in more or []:
        by_cl.setdefault(float(cl), kdb.Region()).insert(r)
    overrides = cfg()["fill"].get("clearance_overrides") or []
    for name, cl in cfg()["fill"]["clearance_px"].items():
        r = _layer_region(top, name)
        if extra is not None:
            r += _layer_region(extra, name)
        for ov in overrides:  # the layer's shapes inside the override box take the local clearance
            if name in ov["clearance_px"] and not r.is_empty():
                box = kdb.Region(_box_px(*ov["box_px"]))
                inside = r & box
                if not inside.is_empty():
                    by_cl.setdefault(float(ov["clearance_px"][name]), kdb.Region()).insert(inside)
                r = r - box
        if not r.is_empty():
            by_cl.setdefault(float(cl), kdb.Region()).insert(r)
    return [(cl, r.merged()) for cl, r in sorted(by_cl.items())]


def _points_inside(xy_dbu: np.ndarray, reg: kdb.Region) -> np.ndarray:
    """Mask of points (dbu) inside (or on) `reg`."""
    pts = kdb.Region()
    pts.merged_semantics = False
    for x, y in xy_dbu:
        pts.insert(kdb.Box(int(x) - 1, int(y) - 1, int(x) + 1, int(y) + 1))
    hit = {(p.bbox().center().x, p.bbox().center().y) for p in pts.interacting(reg).each()}
    return np.array([(int(x), int(y)) in hit for x, y in xy_dbu], bool)


def _edge_points(reg: kdb.Region, step_um: float) -> np.ndarray:
    """Edge samples (um) of a region, spacing <= step_um."""
    out = []
    for e in reg.edges().each():
        x0, y0, x1, y1 = e.p1.x * DBU, e.p1.y * DBU, e.p2.x * DBU, e.p2.y * DBU
        n = max(1, int(math.ceil(math.hypot(x1 - x0, y1 - y0) / step_um)))
        t = np.linspace(0.0, 1.0, n + 1)
        out.append(np.column_stack([x0 + t * (x1 - x0), y0 + t * (y1 - y0)]))
    return np.concatenate(out) if out else np.zeros((0, 2))


def allowed_mask(top: gf.Component, xy_um: np.ndarray, extra: gf.Component | None = None,
                 no_fill: list | None = None, more: list | None = None, void_map: bool = True) -> np.ndarray:
    """True where a dot centred at xy_um lies fully inside the base region and at least the clearance away from every
    keep-out layer (distance from the square dot to the drawn edges, sampled every 1 px, >= clearance; centre not inside
    a shape) and outside the measured voids and the no_fill boxes [(box_px, clearance_px)]; `more` adds keep-out
    regions [(clearance_px, region dbu)]. The 1 px edge sampling leaves an error below 0.15 px.
    The square of half dot_px (17 / 2) is the reference dot of every clearance measurement (config/fill.yaml), so dot
    centres follow the measured rule; the drawn ring dot (radius fill_dot_radius_px) reaches up to its radius minus
    8.5 px further. Box voids: no reference dot may overlap the box; polygon voids (measured void map): the centre may
    not lie inside. The base region shrinks by the drawn ring radius (every drawn dot inside DIE). void_map False
    ignores the measured void-map polygons (fill_voids.py uses the remaining sites as its candidates)."""
    from scipy.spatial import cKDTree

    fc = cfg()["fill"]
    half_px = dfe.cfg()["fill"]["dot_px"] / 2
    s = len_px_to_um(1.0)
    ok = np.ones(len(xy_um), bool)
    dbu = np.round(xy_um / DBU).astype(np.int64)
    base = _layer_region(top, fc["region"]).sized(-_d(max(half_px, dfe.fill_dot_radius_px())))
    ok &= _points_inside(dbu, base)
    polys = [v["points"] for v in fc.get("void_map") or []] if void_map else []
    if polys:
        vr = kdb.Region()
        for pts in polys:
            vr.insert(kdb.DPolygon([kdb.DPoint(*px_to_um(x, y)) for x, y in pts]).to_itype(DBU))
        ok &= ~_points_inside(dbu, vr.merged())
    for bx, cl in [(v["box"], 0.0) for v in fc.get("voids", []) if "box" in v] + list(no_fill or []):
        b = _box_px(*bx).enlarged(_d(half_px + cl), _d(half_px + cl))
        ok &= ~((dbu[:, 0] > b.left) & (dbu[:, 0] < b.right) & (dbu[:, 1] > b.bottom) & (dbu[:, 1] < b.top))
    for cl, reg in _groups(top, extra, more):
        idx = np.nonzero(ok)[0]
        if len(idx) == 0:
            break
        E = _edge_points(reg, s)
        tree = cKDTree(E)
        h, c_um = half_px * s, cl * s
        d, _ = tree.query(xy_um[idx], distance_upper_bound=c_um + h * math.sqrt(2) + s)
        bad = d < c_um + h  # the square dot certainly comes closer than the clearance
        unsure = np.nonzero(~bad & (d < c_um + h * math.sqrt(2)))[0]
        for k, nb in zip(unsure, tree.query_ball_point(xy_um[idx[unsure]], c_um + h * math.sqrt(2))):
            q = np.abs(E[nb] - xy_um[idx[k]]) - h  # exact distance from edge samples to the axis-aligned square
            if np.hypot(np.clip(q[:, 0], 0, None), np.clip(q[:, 1], 0, None)).min() < c_um:
                bad[k] = True
        bad |= _points_inside(dbu[idx], reg)
        ok[idx[bad]] = False
    return ok


def fill_sites(top: gf.Component, extra: gf.Component | None = None, no_fill: list | None = None,
               more: list | None = None, void_map: bool = True) -> tuple[np.ndarray, dict]:
    """Allowed fill sites: rows (patch, i, j, x_px, y_px) after the keep-outs, voids and patch-boundary conflicts,
    and the lattice info of _patches (U, origins)."""
    pid, origins, g = _patches()
    U, C, X0, Y0 = g["U"], g["C"], g["X0"], g["Y0"]
    Ui = np.linalg.inv(U)
    # candidate lattice points per grid cell (image px), phase of the cell's patch
    recs = []  # (patch, i, j, x_px, y_px)
    for jy in range(g["ny"]):
        for ix in range(g["nx"]):
            x0, y0 = X0 + ix * C, Y0 + jy * C
            k = pid[jy, ix]
            a, b = origins[k]
            corners = np.array([[x0, y0], [x0 + C, y0], [x0, y0 + C], [x0 + C, y0 + C]])
            lc = (Ui @ corners.T).T - [a, b]
            i0, j0 = np.floor(lc.min(0)).astype(int)
            i1, j1 = np.ceil(lc.max(0)).astype(int)
            ii, jj = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1))
            ii, jj = ii.ravel(), jj.ravel()
            P = np.column_stack([ii + a, jj + b]) @ U.T
            m = (P[:, 0] >= x0) & (P[:, 0] < x0 + C) & (P[:, 1] >= y0) & (P[:, 1] < y0 + C)
            recs.append(np.column_stack([np.full(m.sum(), k), ii[m], jj[m], P[m]]))
    R = np.concatenate(recs).astype(float)
    s = len_px_to_um(1.0)
    xy = np.column_stack([R[:, 3] * s, (IMG_H - R[:, 4]) * s])
    R = R[allowed_mask(top, xy, extra, no_fill, more, void_map)]
    R = _drop_conflicts(R, float(cfg()["fill"]["phase"]["min_pitch_px"]))
    return R, {"U": U, "n_patches": len(origins)}


def fill_dots(top: gf.Component, extra: gf.Component | None = None, no_fill: list | None = None,
              more: list | None = None) -> gf.Component:
    """Cell `fill_dots`: 1D arrays (along u) of die_features.fill_dot over the allowed region."""
    R, g = fill_sites(top, extra, no_fill, more)
    U, s = g["U"], len_px_to_um(1.0)
    u_um = kdb.DVector(U[0, 0] * s, -U[1, 0] * s)
    v_um = kdb.DVector(U[0, 1] * s, -U[1, 1] * s)
    c = gf.Component("fill_dots")
    dcell = dfe.fill_dot()
    order = np.lexsort((R[:, 1], R[:, 2], R[:, 0]))
    R = R[order]
    n, k, n_inst = len(R), 0, 0
    while k < n:
        m = k
        while m + 1 < n and R[m + 1, 0] == R[k, 0] and R[m + 1, 2] == R[k, 2] and R[m + 1, 1] == R[m, 1] + 1:
            m += 1
        x, y = R[k, 3] * s, (IMG_H - R[k, 4]) * s
        if m > k:
            c.create_inst(dcell, kdb.DCplxTrans(1.0, 0.0, False, float(x), float(y)), a=u_um, b=v_um,
                          na=m - k + 1, nb=1)
        else:
            c.create_inst(dcell, kdb.DCplxTrans(1.0, 0.0, False, float(x), float(y)))
        n_inst += 1
        k = m + 1
    c.info["n_dots"] = int(n)
    c.info["n_instances"] = int(n_inst)
    c.info["n_patches"] = int(g["n_patches"])
    return c


def fill_edge_dots() -> gf.Component | None:
    """Cell `fill_edge_dots`: the isolated measured edge dots (config fill.edge_dots_px), one fill_dot reference each,
    not subject to the clearances (they sit in the WINDOW margin clearance on the micrograph)."""
    pts = cfg()["fill"].get("edge_dots_px") or []
    if not pts:
        return None
    c = gf.Component("fill_edge_dots")
    dcell = dfe.fill_dot()
    for x, y in pts:
        xu, yu = px_to_um(x, y)
        c.create_inst(dcell, kdb.DCplxTrans(1.0, 0.0, False, float(xu), float(yu)))
    c.info["n_dots"] = len(pts)
    return c


# --- trenches and text ---------------------------------------------------------------------------------------------
CLIP_LAYERS = ("WG", "FILL_EXCL", "DEEP_ETCH", "IIIV", "PD_ABS", "HEATER", "N", "P", "M1", "M2", "M3", "PADOPEN",
               "ISO_TRENCH", "TEXT", "WINDOW")


def _ring_region(it: dict) -> tuple[kdb.Region, kdb.Region]:
    """(ring, enclosed area) of a config trench entry, dbu, chip frame."""
    w = _d(it["ring_px"])
    if it["kind"] == "box":
        outer = kdb.Region(_box_px(*it["box_px"]))
        return outer - outer.sized(-w), outer
    poly = kdb.Region(kdb.DPolygon([kdb.DPoint(*px_to_um(x, y)) for x, y in it["points_px"]]).to_itype(DBU))
    return poly.sized(w // 2) - poly.sized(-(w - w // 2)), poly


def fill_trenches(top: gf.Component) -> tuple[gf.Component | None, list, list]:
    """Cell `fill_trenches` (ISO_TRENCH rings of config trenches, each clipped by every shape of CLIP_LAYERS already in
    `top`), the no-fill list [(box_px, clearance_px)] of rings with fill_inside false, and the keep-out list
    [(fill_clear_px, unclipped ring dbu)] of rings with their own fill clearance."""
    items = cfg().get("trenches") or []
    if not items:
        return None, [], []
    clip = kdb.Region()
    for nm in CLIP_LAYERS:
        clip += _layer_region(top, nm)
    clip.merge()
    c = gf.Component("fill_trenches")
    no_fill, more = [], []
    cl = float(cfg()["fill"]["clearance_px"]["ISO_TRENCH"])
    for it in items:
        ring, area = _ring_region(it)
        ring = (ring - clip).merged()
        sub = gf.Component(it["name"])
        if not ring.is_empty():
            sub.add_polygon(ring, layer=dfe._L("ISO_TRENCH"))
        c.add_ref(sub, name=it["name"])
        if "fill_clear_px" in it:
            more.append((float(it["fill_clear_px"]), _ring_region(it)[0]))
        if not it.get("fill_inside", True):
            if it["kind"] != "box":
                raise ValueError(f"{it['name']}: fill_inside false is implemented for kind box only")
            no_fill.append((it["box_px"], cl))
    return c, no_fill, more


def fill_text() -> gf.Component | None:
    """Cell `fill_text`: die-level labels from config text (centre px, cap height px, optional glyph metrics)."""
    items = cfg().get("text") or []
    if not items:
        return None
    c = gf.Component("fill_text")
    for it in items:
        kw = {k: it[k] for k in ("width_px", "pitch_px", "stroke_px") if k in it}
        dfe.add_label(c, it["text"], px_to_um(*it["center_px"]), height_px=it["height_px"],
                      rotation=it.get("rotation", 0.0), name=it.get("name"), **kw)
    return c


def _prep(top: gf.Component) -> tuple[list, gf.Component, list, list]:
    """(sub-cells drawn by this pass (trenches, text), their keep-out component, no-fill list, keep-out list)."""
    extra = gf.Component("fill_extra_keepouts")
    trenches, no_fill, more = fill_trenches(top)
    subs = [s for s in (trenches, fill_text()) if s is not None]
    for sub in subs:
        extra.add_ref(sub)
    return subs, extra, no_fill, more


def candidate_sites(top: gf.Component) -> np.ndarray:
    """Fill-site centres (N x 2, image px) the pass would draw on `top` without the measured void-map polygons
    (measured box voids still apply): the candidate sites of fill_voids.py."""
    _, extra, no_fill, more = _prep(top)
    R, _ = fill_sites(top, extra, no_fill, more, void_map=False)
    return R[:, 3:5].copy()


def build_fill_pass(top: gf.Component) -> gf.Component:
    """`ss_fill` in the chip frame: fill_trenches, fill_text (when configured) and fill_dots. `top` holds everything
    else; the rings and text drawn here are keep-outs for the dots as well, and rings with fill_inside false keep the
    dots out of the area they enclose."""
    c = gf.Component("ss_fill")
    subs, extra, no_fill, more = _prep(top)
    for sub in subs:
        c.add_ref(sub, name=sub.name)
    t0 = time.time()
    dots = fill_dots(top, extra, no_fill, more)
    c.add_ref(dots, name="fill_dots")
    edge = fill_edge_dots()
    if edge is not None:
        c.add_ref(edge, name="fill_edge_dots")
    c.info.update({k: dots.info[k] for k in ("n_dots", "n_instances", "n_patches")})
    print(f"fill pass: {dots.info['n_dots']} dots, {dots.info['n_patches']} patches, {time.time() - t0:.1f} s")
    return c


FIGURES = {  # file suffix: (figure header in plain words, bbox px, scale), rendered from outputs/layout.gds
    "between_tx_units": ("Dummy fill between the TX1 and TX2 units", (4900, 8000, 6600, 9500), 0.4),
    "corner_bl_fiducials": ("Dummy fill around the bottom-left fiducial and die id", (1150, 17150, 2550, 18350), 0.4),
    "lo1_lower_frame": ("Dummy fill around the LO1 lower pad frame", (12200, 14950, 14100, 16900), 0.3),
    "phase_boundary": ("Dummy fill where two lattice phases meet, centre pads", (9900, 7300, 11300, 8400), 0.5),
    "rx_lo2_field": ("Dummy fill in the RX field east of LO2", (16400, 7300, 18100, 9000), 0.4),
    "tx1_upper_left": ("Dummy fill, TX1 upper left", (1200, 2300, 3000, 3900), 0.4),
    "tx2_dbr_frame_north": ("Dummy fill at the north end of the TX2 laser frame", (7500, 5450, 8350, 6000), 0.6),
    "tx2_relay_frame": ("Dummy fill around the TX2 relay pad frame", (5700, 14200, 6500, 16200), 0.3),
    "top_edge_dots": ("Isolated fill dots at the top field edge", (5300, 1760, 5900, 2100), 1.0),
    "void_map_rx": ("Measured fill voids, RX upper field", (11200, 7200, 13200, 9000), 0.3),
    "void_map_rx_lower": ("Measured fill voids, RX field x 13800-15100", (13700, 9700, 15200, 11100), 0.3),
    "tx1_channel": ("No fill in the channel between the TX1 output bundles", (3200, 2300, 3700, 5400), 0.3),
    "tx1_mira_pad": ("No fill beside the TX1 MIRA pad", (2550, 6400, 2950, 7800), 0.5),
}


def figures(gds: Path, names=None) -> None:
    from render import micrograph, panels, render

    out = CONFIG.parent / "outputs" / "regions"
    out.mkdir(parents=True, exist_ok=True)
    for name, (header, box, scale) in FIGURES.items():
        if names and name not in names:
            continue
        fig = panels([micrograph(box, scale), render(str(gds), box, scale, grow=False)],
                     ["Micrograph", "gdsfactory layout"], header=header)
        fig.save(out / f"fill_{name}.png")
        print(f"figure -> {out / f'fill_{name}.png'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gds", default=str(CONFIG.parent / "outputs" / "layout.gds"))
    ap.add_argument("--out", default=None, help="write the fill pass alone (chip frame) to this GDS")
    ap.add_argument("--figures", nargs="*", default=None,
                    help="only write the region figures (FIGURES keys; none = all) from --gds, then exit")
    a = ap.parse_args()
    if a.figures is not None:
        figures(Path(a.gds), a.figures)
        return
    t = time.time()
    top = gf.import_gds(a.gds, cellname="infinera_pic")
    print(f"loaded {a.gds} ({time.time() - t:.1f} s)")
    c = build_fill_pass(top)
    print(dict(c.info), f"total {time.time() - t:.1f} s")
    if a.out:
        c.write_gds(a.out)
        print("wrote", a.out)


if __name__ == "__main__":
    from gdsfactory.generic_tech import get_generic_pdk

    get_generic_pdk().activate()
    main()
