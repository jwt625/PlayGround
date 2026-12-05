"""Shared helpers: config, layers, and image-pixel to GDS-micron conversion.

All geometry is measured in image pixels of references/target_micrograph.png
(x right, y down). Convert with px()/pts() before handing coordinates to gdsfactory.
GDS origin = image bottom-left corner; GDS y points up.
"""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load((ROOT / "config" / "layout.yaml").read_text())

S = float(CFG["scale"]["um_per_px"])
H_PX = int(CFG["image"]["height_px"])
W_PX = int(CFG["image"]["width_px"])
LAYER = {k: tuple(v) for k, v in CFG["layers"].items()}


def px(x: float, y: float) -> tuple[float, float]:
    """Image pixel (x right, y down) -> GDS um (x right, y up)."""
    return (x * S, (H_PX - y) * S)


def pts(points) -> list[tuple[float, float]]:
    return [px(x, y) for x, y in points]


def L(length_px: float) -> float:
    """Image length in px -> um."""
    return length_px * S


def rect(c, x0: float, y0: float, x1: float, y1: float, layer: str) -> None:
    """Axis-aligned rectangle given two image-pixel corners."""
    c.add_polygon(pts([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]), layer=LAYER[layer])


def poly(c, points_px, layer: str) -> None:
    c.add_polygon(pts(points_px), layer=LAYER[layer])
