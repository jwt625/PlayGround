"""Image px <-> GDS um transform, layer map and map-registry access.

Frame: image px are full-resolution display-orientation px of the micrograph (x right, y down; same frame as
references/pic_map_data.js and crop.py). GDS um: origin at the image bottom-left corner, x right, y up:
    x_um = x_px * s,   y_um = (IMG_H - y_px) * s,   s = um_per_px (config/scale.yaml).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from functools import cache
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config"
REGISTRY = ROOT / "references" / "pic_map_data.js"


def _scale_cfg() -> dict:
    """config/scale.yaml: the single source of um_per_px, the image size and the die box (no fallback)."""
    p = CONFIG / "scale.yaml"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: um_per_px, image_px and die_px are required")
    d = yaml.safe_load(p.read_text())
    if not isinstance(d, dict):
        raise ValueError(f"{p} is not a mapping")
    return d


_SCALE = _scale_cfg()
IMG_W: int = int(_SCALE["image_px"]["width"])  # 19091 [measured]
IMG_H: int = int(_SCALE["image_px"]["height"])  # 20000 [measured]
DIE_BBOX_PX: tuple[float, float, float, float] = (
    _SCALE["die_px"]["x"][0], _SCALE["die_px"]["y"][0], _SCALE["die_px"]["x"][1], _SCALE["die_px"]["y"][1])


@cache
def um_per_px() -> float:
    """um per image px: top-level `um_per_px` of config/scale.yaml (a number, or a dict with `value`). Raises when
    missing or not positive (no fallback)."""
    v = _SCALE.get("um_per_px")
    if isinstance(v, dict):
        v = v.get("value")
    if not isinstance(v, int | float) or v <= 0:
        raise ValueError(f"config/scale.yaml um_per_px must be a positive number, got {v!r}")
    return float(v)


# --- transforms -------------------------------------------------------------------------------------
def px_to_um(x: float, y: float) -> tuple[float, float]:
    s = um_per_px()
    return x * s, (IMG_H - y) * s


def um_to_px(x: float, y: float) -> tuple[float, float]:
    s = um_per_px()
    return x / s, IMG_H - y / s


def pts_px_to_um(pts: Iterable[Iterable[float]]) -> np.ndarray:
    """(N, 2) image px -> (N, 2) GDS um."""
    a = np.asarray(pts, dtype=float).reshape(-1, 2)
    s = um_per_px()
    return np.column_stack([a[:, 0] * s, (IMG_H - a[:, 1]) * s])


def pts_um_to_px(pts: Iterable[Iterable[float]]) -> np.ndarray:
    a = np.asarray(pts, dtype=float).reshape(-1, 2)
    s = um_per_px()
    return np.column_stack([a[:, 0] / s, IMG_H - a[:, 1] / s])


def len_px_to_um(d: float) -> float:
    return d * um_per_px()


def len_um_to_px(d: float) -> float:
    return d / um_per_px()


def bbox_px_to_um(bbox_px: Iterable[float]) -> tuple[float, float, float, float]:
    """(x0, y0, x1, y1) image px (any corner order) -> (xmin, ymin, xmax, ymax) um."""
    x0, y0, x1, y1 = bbox_px
    (ax, ay), (bx, by) = px_to_um(x0, y0), px_to_um(x1, y1)
    return min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)


def bbox_um_to_px(bbox_um: Iterable[float]) -> tuple[float, float, float, float]:
    """(xmin, ymin, xmax, ymax) um -> (x0, y0, x1, y1) image px with y0 < y1."""
    x0, y0, x1, y1 = bbox_um
    (ax, ay), (bx, by) = um_to_px(x0, y0), um_to_px(x1, y1)
    return min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)


def pad_bbox(bbox_px: Iterable[float], pad: float) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = bbox_px
    return int(np.floor(x0 - pad)), int(np.floor(y0 - pad)), int(np.ceil(x1 + pad)), int(np.ceil(y1 + pad))


# --- layers -----------------------------------------------------------------------------------------
@cache
def layer_map() -> dict[str, tuple[int, int]]:
    d = yaml.safe_load((CONFIG / "layers.yaml").read_text())
    return {k: tuple(v["layer"]) for k, v in d["layers"].items()}


def layer(name: str) -> tuple[int, int]:
    """GDS (layer, datatype) by name from config/layers.yaml, e.g. layer('IIIV') -> (80, 0)."""
    return layer_map()[name]


@cache
def connectivity() -> dict:
    return yaml.safe_load((CONFIG / "layers.yaml").read_text())["connectivity"]


# --- map registry -----------------------------------------------------------------------------------
@cache
def _registry_raw() -> dict:
    s = REGISTRY.read_text()
    return json.loads(s[s.index("=") + 1:].strip().rstrip(";"))


def load_registry() -> dict[str, dict]:
    """Registry components by id. Each: id, name, cat, sub, conf, desc, shapes (t: r = [x0,y0,x1,y1],
    l = polyline [[x,y],...] with width w, p = polygon [[x,y],...]); all in image px."""
    return {c["id"]: c for c in _registry_raw()["components"]}


def registry_connections() -> list[dict]:
    return list(_registry_raw()["connections"])


def registry_bbox_px(cid: str) -> tuple[float, float, float, float]:
    """Union bbox (image px) of all shapes of registry component `cid` (polyline width included)."""
    xs: list[float] = []
    ys: list[float] = []
    for sh in load_registry()[cid]["shapes"]:
        if sh["t"] == "r":
            x0, y0, x1, y1 = sh["d"]
            xs += [x0, x1]
            ys += [y0, y1]
        else:
            a = np.asarray(sh["d"], dtype=float)
            h = sh.get("w", 0) / 2
            xs += [a[:, 0].min() - h, a[:, 0].max() + h]
            ys += [a[:, 1].min() - h, a[:, 1].max() + h]
    return min(xs), min(ys), max(xs), max(ys)


def registry_center_px(cid: str) -> tuple[float, float]:
    x0, y0, x1, y1 = registry_bbox_px(cid)
    return (x0 + x1) / 2, (y0 + y1) / 2
