"""Measured fill-void map: rewrites the void_map block of config/fill.yaml (fill_pass drops a fill dot whose centre lies
inside a void-map polygon).

Inputs: the micrograph tiles (references/tiles, gitignored; needed as for the render tools), config/fill.yaml
(void_map_params, keep-outs, phase), config/cells_die_features.yaml (lattice basis, dot ring) and a fresh in-memory
build of the chip without the fill pass (pic.chip.build_chip(fill=False)). No layout file is read.

Pipeline (image px, x right, y down):
    1 sites     candidate fill sites = fill_pass.candidate_sites(top): every keep-out and the measured box voids
                applied, the void map off.
    2 dots      micrograph dot centres, tile by tile: normalised cross-correlation (skimage match_template) with
                a dot template; local maxima above dot_ncc_min, kept with >= dot_neighbours lattice neighbours at
                +-u / +-v within dot_lattice_tol_px ("good" dots). Template: mean grey patch of the good dots in
                template_window_px, found there with a synthetic ring (measured dot ring of cells_die_features
                fill.dot_ring, blurred by the measured edge spread), so the template is centred on the ring centre.
    3 blocks    per block_px block of the micrograph: mean RGB and 90th percentile of the grey sum (background level;
                the dark dot rings fall below it).
    4 classify  site hit = a good dot within hit_radius_px; observable = block background >= obs_frac x the local
                clear-field reference (90th percentile over obs_window_blocks blocks, gold excluded) and not gold
                (smoothed R - B > gold_rb_min or background > gold_bg_min). Void site = observable and not hit.
    5 regions   disks of disk_radius_px around void sites on a raster_px raster, closed with a disk of
                merge_radius_px (neighbouring voids merge), holes filled; connected components with >= min_void_sites
                void sites; outer contour simplified at simplify_tol_px; overlapping polygons merged.
    6 write     the polygons replace the block between the BEGIN / END void_map markers of config/fill.yaml.

Cache: stages 1-3 are saved as npy / npz in --cache (default .scratch/fill_voids, gitignored) and reused; --fresh
recomputes the named stages. Stage 1 depends on the layout (rerun it after a keep-out change), stages 2-3 only on the
micrograph.

CLI (from scripts/):  python -m pic.routing.fill_voids [--dry-run] [--fresh sites dots blocks] [--compare JSON]
    --dry-run   print the statistics, do not touch config/fill.yaml
    --compare   a JSON list of polygons (image px) of an earlier map: sites whose fill state changes are counted
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import yaml

_HARNESS = Path(__file__).resolve().parents[2] / "harness"
if str(_HARNESS) not in sys.path:
    sys.path.insert(0, str(_HARNESS))
from geom import CONFIG, IMG_H, IMG_W, ROOT  # noqa: E402

FILL_YAML = CONFIG / "fill.yaml"
BEGIN = "  # BEGIN void_map"
END = "  # END void_map"
DETECT_BOX = (900, 1700, 18300, 19100)  # die + margin, image px (= fill.phase grid origin and the die bbox)


def params() -> dict:
    return yaml.safe_load(FILL_YAML.read_text())["fill"]["void_map_params"]


def _lattice() -> tuple[np.ndarray, np.ndarray, dict]:
    f = yaml.safe_load((CONFIG / "cells_die_features.yaml").read_text())["fill"]
    return np.array(f["u_px"], float), np.array(f["v_px"], float), f["dot_ring"]


# --- stage 1: candidate sites -----------------------------------------------------------------------------------------
def stage_sites() -> np.ndarray:
    from gdsfactory.generic_tech import get_generic_pdk

    get_generic_pdk().activate()
    from pic.chip import build_chip
    from pic.routing.fill_pass import candidate_sites

    top = build_chip(fill=False)
    return candidate_sites(top)


# --- stage 2: micrograph dots -----------------------------------------------------------------------------------------
def ring_template(p: dict) -> np.ndarray:
    """Dark annulus (measured dot ring: inner / outer diameter) on a flat background, Gaussian blur of sigma
    edge_sigma_px; centre = ring centre."""
    from scipy import ndimage as ndi

    _, _, ring = _lattice()
    h = int(p["template_half_px"])
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    r = np.hypot(xx, yy)
    t = np.where((r >= ring["inner_d_px"] / 2) & (r <= ring["outer_d_px"] / 2), -1.0, 0.0)
    return ndi.gaussian_filter(t, float(p["edge_sigma_px"])).astype(np.float32)


def _peaks(box: tuple[int, int, int, int], tpl: np.ndarray, p: dict) -> tuple[np.ndarray, np.ndarray, tuple]:
    """NCC maxima above dot_ncc_min inside box: ((N, 3) x, y, ncc; grey crop incl. margin; crop origin)."""
    from crop import crop
    from scipy import ndimage as ndi
    from skimage.feature import match_template

    x0, y0, x1, y1 = box
    m = tpl.shape[0]
    a0, b0 = max(0, x0 - m), max(0, y0 - m)
    g = np.asarray(crop(a0, b0, min(IMG_W, x1 + m), min(IMG_H, y1 + m)), dtype=np.float32).mean(axis=2)
    sc = match_template(g, tpl, pad_input=True)
    pk = (sc == ndi.maximum_filter(sc, size=int(p["peak_window_px"]), mode="nearest")) & (sc > float(p["dot_ncc_min"]))
    yy, xx = np.nonzero(pk)
    X, Y = xx + a0, yy + b0
    keep = (X >= x0) & (X < x1) & (Y >= y0) & (Y < y1)
    return np.column_stack([X[keep], Y[keep], sc[yy[keep], xx[keep]]]), g, (a0, b0)


def dot_template(p: dict) -> np.ndarray:
    """Mean grey patch (2 template_half_px + 1 square) of the good dots in template_window_px, centred on the dots
    found there with the synthetic ring template."""
    raw, g, (ox, oy) = _peaks(tuple(p["template_window_px"]), ring_template(p), p)
    h = int(p["template_half_px"])
    crops = [g[int(y - oy) - h:int(y - oy) + h + 1, int(x - ox) - h:int(x - ox) + h + 1]
             for x, y, _ in good_dots(raw, dict(p, dot_neighbours=3))]
    crops = [c for c in crops if c.shape == (2 * h + 1, 2 * h + 1)]
    if len(crops) < 50:
        raise RuntimeError(f"template window holds only {len(crops)} clean dots")
    return np.mean(crops, axis=0).astype(np.float32)


def stage_dots(p: dict, step: int = 2048) -> np.ndarray:
    """(N, 3) x, y, ncc of the local NCC maxima above dot_ncc_min (before the lattice test)."""
    tpl = dot_template(p)
    x0, y0, x1, y1 = DETECT_BOX
    out = []
    for ty in range(y0, y1, step):
        for tx in range(x0, x1, step):
            out.append(_peaks((tx, ty, min(x1, tx + step), min(y1, ty + step)), tpl, p)[0])
        print(f"dots: row y {ty} done", flush=True)
    return np.concatenate(out) if out else np.zeros((0, 3))


def good_dots(raw: np.ndarray, p: dict) -> np.ndarray:
    from scipy.spatial import cKDTree

    u, v, _ = _lattice()
    t = cKDTree(raw[:, :2])
    cnt = np.zeros(len(raw), int)
    for d in (u, -u, v, -v):
        dd, _ = t.query(raw[:, :2] + d, distance_upper_bound=float(p["dot_lattice_tol_px"]))
        cnt += np.isfinite(dd)
    return raw[cnt >= int(p["dot_neighbours"])]


# --- stage 3: block statistics ----------------------------------------------------------------------------------------
def stage_blocks(p: dict) -> dict:
    from PIL import Image

    tiles = ROOT / "references" / "tiles"
    man = json.loads((tiles / "manifest.json").read_text())
    W, H, T, B = man["width"], man["height"], man["tile"], int(p["block_px"])
    if T % B:
        raise ValueError(f"tile {T} px is not a multiple of block_px {B}")
    ny, nx = (H + B - 1) // B, (W + B - 1) // B
    mean = np.zeros((ny, nx, 3), np.float32)
    p90 = np.zeros((ny, nx), np.float32)
    for ty in range((H + T - 1) // T):
        for tx in range((W + T - 1) // T):
            with Image.open(tiles / f"{tx}_{ty}.png") as im:
                a = np.asarray(im.convert("RGB"), np.float32)
            h, w = a.shape[:2]
            hp, wp = (h + B - 1) // B * B, (w + B - 1) // B * B
            pad = np.pad(a, ((0, hp - h), (0, wp - w), (0, 0)), mode="edge")
            blk = pad.reshape(hp // B, B, wp // B, B, 3).transpose(0, 2, 1, 3, 4).reshape(hp // B, wp // B, B * B, 3)
            by, bx = ty * T // B, tx * T // B
            mean[by:by + hp // B, bx:bx + wp // B] = blk.mean(2)
            p90[by:by + hp // B, bx:bx + wp // B] = np.percentile(blk.sum(3), 90, axis=2)
        print(f"blocks: tile row {ty} done", flush=True)
    return {"mean": mean, "p90": p90}


# --- stage 4: classification ------------------------------------------------------------------------------------------
def classify(sites: np.ndarray, dots: np.ndarray, blocks: dict, p: dict) -> tuple[np.ndarray, np.ndarray]:
    """(hit, observable) masks per site."""
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree

    B = int(p["block_px"])
    mean, p90 = blocks["mean"], blocks["p90"]
    bg = ndi.median_filter(p90, 3)
    mr = np.stack([ndi.uniform_filter(mean[..., c], 3) for c in range(3)], -1)
    gold_blk = (mr[..., 0] - mr[..., 2] > p["gold_rb_min"]) | (bg > p["gold_bg_min"])
    ref = ndi.percentile_filter(np.where(gold_blk, 0, bg), 90, size=int(p["obs_window_blocks"]))
    i = np.clip((sites[:, 1] // B).astype(int), 0, bg.shape[0] - 1)
    j = np.clip((sites[:, 0] // B).astype(int), 0, bg.shape[1] - 1)
    obs = (bg[i, j] >= float(p["obs_frac"]) * ref[i, j]) & ~gold_blk[i, j]
    d, _ = cKDTree(dots[:, :2]).query(sites, distance_upper_bound=4 * float(p["hit_radius_px"]))
    return d < float(p["hit_radius_px"]), obs


# --- stage 5: regions -------------------------------------------------------------------------------------------------
def regions(sites: np.ndarray, void: np.ndarray, p: dict) -> list[list[list[int]]]:
    """Coarse void polygons (image px) around the void sites (see module docstring)."""
    import klayout.db as kdb
    from scipy import ndimage as ndi
    from skimage.measure import approximate_polygon, find_contours

    C = int(p["raster_px"])
    W, H = IMG_W // C + 4, IMG_H // C + 4

    def disk(r_px: float) -> np.ndarray:
        k = int(np.ceil(r_px / C))
        yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
        return (xx * C) ** 2 + (yy * C) ** 2 <= r_px ** 2

    V = np.zeros((H, W), bool)
    dk = disk(float(p["disk_radius_px"]))
    k = dk.shape[0] // 2
    for x, y in sites[void]:
        i, j = int(round(y / C)), int(round(x / C))
        V[i - k:i + k + 1, j - k:j + k + 1] |= dk
    V = ndi.binary_closing(np.pad(V, 20), structure=disk(float(p["merge_radius_px"])))[20:-20, 20:-20]
    V = ndi.binary_fill_holes(V)
    lab, n = ndi.label(V)
    site_lab = lab[np.round(sites[:, 1] / C).astype(int), np.round(sites[:, 0] / C).astype(int)]
    counts = np.bincount(site_lab[void], minlength=n + 1)
    objs = ndi.find_objects(lab)
    reg = kdb.Region()
    for q in range(1, n + 1):
        if counts[q] < int(p["min_void_sites"]):
            continue
        sl = objs[q - 1]
        m = np.pad((lab[sl] == q).astype(float), 1)
        c = max(find_contours(m, 0.5), key=len)
        a = approximate_polygon(c, float(p["simplify_tol_px"]) / C)
        pts = [kdb.Point(round((x - 1 + sl[1].start) * C), round((y - 1 + sl[0].start) * C)) for y, x in a[:-1]]
        if len(pts) >= 3:
            reg.insert(kdb.Polygon(pts))
    out = []
    for poly in reg.merged().each():  # image px kept as integer coordinates (y down); hull only (holes filled)
        out.append([[pt.x, pt.y] for pt in poly.each_point_hull()])
    out.sort(key=lambda pl: (min(q[1] for q in pl), min(q[0] for q in pl)))
    return out


def inside_any(pts: np.ndarray, polys: list) -> np.ndarray:
    from matplotlib.path import Path as MPath

    m = np.zeros(len(pts), bool)
    for pl in polys:
        m |= MPath(np.asarray(pl, float)).contains_points(pts)
    return m


# --- stage 6: write ---------------------------------------------------------------------------------------------------
def _flow(pl: list, indent: str, tag: str) -> list[str]:
    """One polygon as `- {points: [[x, y], ...]}  # tag`, wrapped at 120 characters."""
    items = [f"[{x}, {y}]" for x, y in pl]
    width = 120 - len(tag) - 4  # room for the tag on the last line
    lines, cur = [], f"{indent}- {{points: ["
    for k, it in enumerate(items):
        piece = it + (", " if k < len(items) - 1 else "]}")
        if len(cur) + len(piece.rstrip()) > width:
            lines.append(cur.rstrip())
            cur = indent + " " * 12
        cur += piece
    lines.append(f"{cur}  # {tag}")
    return lines


def write_block(polys: list, header: list[str]) -> None:
    text = FILL_YAML.read_text().split("\n")
    a = next(i for i, ln in enumerate(text) if ln.startswith(BEGIN))
    b = next(i for i, ln in enumerate(text) if ln.startswith(END))
    tag = f"[measured: fill_voids.py, {dt.date.today().isoformat()}]"
    block = [f"{BEGIN} (written by scripts/pic/routing/fill_voids.py; do not edit by hand)"]
    block += [f"  # {h}" for h in header]
    block.append("  void_map:")
    for pl in polys:
        block += _flow(pl, "    ", tag)
    text[a:b] = block
    FILL_YAML.write_text("\n".join(text))


# --- main ---------------------------------------------------------------------------------------------------------
def _cached(path: Path, fresh: bool, fn, save, load):
    if path.exists() and not fresh:
        return load(path)
    val = fn()
    save(path, val)
    return val


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default=str(ROOT / ".scratch" / "fill_voids"))
    ap.add_argument("--fresh", nargs="*", default=[], choices=["sites", "dots", "blocks"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--compare", default=None, help="JSON list of polygons (image px) of an earlier void map")
    a = ap.parse_args()
    p = params()
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    sites = _cached(cache / "sites.npy", "sites" in a.fresh, stage_sites, np.save, np.load)
    raw = _cached(cache / "dots_raw.npy", "dots" in a.fresh, lambda: stage_dots(p), np.save, np.load)
    blocks = _cached(cache / "blocks.npz", "blocks" in a.fresh, lambda: stage_blocks(p),
                     lambda f, v: np.savez(f, **v), lambda f: dict(np.load(f)))
    dots = good_dots(raw, p)
    hit, obs = classify(sites, dots, blocks, p)
    void = obs & ~hit
    polys = regions(sites, void, p)
    inside = inside_any(sites, polys)
    nv = sum(len(pl) for pl in polys)
    stats = {
        "sites": len(sites), "good_dots": len(dots), "observable": int(obs.sum()), "void_sites": int(void.sum()),
        "polygons": len(polys), "vertices": nv, "void_covered": int((inside & void).sum()),
        "hit_swallowed": int((inside & hit).sum()), "unobservable_inside": int((inside & ~obs).sum()),
        "sites_dropped": int(inside.sum()),
    }
    print(json.dumps(stats))
    if a.compare:
        old = inside_any(sites, json.loads(Path(a.compare).read_text()))
        ch = old != inside
        print(json.dumps({"compare_old_dropped": int(old.sum()), "changed_all": int(ch.sum()),
                          "changed_observable": int((ch & obs).sum()), "observable": int(obs.sum()),
                          "old_void_covered": int((old & void).sum()), "old_hit_swallowed": int((old & hit).sum())}))
    np.savez(cache / "classified.npz", sites=sites, hit=hit, obs=obs, inside=inside)
    if a.dry_run:
        return
    header = [
        "Measured void map: polygons x y image px; fill_pass drops a dot whose centre lies inside. Generated from",
        f"the micrograph by fill_voids.py with fill.void_map_params ({dt.date.today().isoformat()}):",
        f"{stats['sites']} candidate sites, {stats['good_dots']} good dots, {stats['observable']} observable sites,"
        f" {stats['void_sites']} of them void;",
        f"{stats['polygons']} polygons, {stats['vertices']} vertices, covering {stats['void_covered']} void sites"
        f" and {stats['hit_swallowed']} sites with a dot ({stats['unobservable_inside']} unobservable sites inside).",
        "Unobservable areas (wire shadows, bond balls) keep the fill.",
    ]
    write_block(polys, header)
    print(f"wrote {len(polys)} polygons -> {FILL_YAML}")


if __name__ == "__main__":
    main()
