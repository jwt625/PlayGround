"""Shared drawing helpers for the chip-frame metal routing modules (metal_tx1, metal_tx2, metal_mid_rx).

All coordinates are image px (x right, y down) converted with harness geom.px_to_um.
  trace(c, points_px, width_px, lay)  polyline trace (mitred corners) as a plain polygon on `lay`: no sub-cell, no
                                      ports (traces end on pads / electrodes, joined by a via where layers differ)
  via(c, xy_px, size_px)              M2 + VIA2 + M3 joint square (tx_iq_modulator.via_joint) centred on xy_px
  rect(c, rect_px, lay)               axis-aligned rectangle [x0, y0, x1, y1] on `lay`
  figures(gds, figures, prefix)       region figures (micrograph | layout) to outputs/regions/<prefix>_<name>.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import gdsfactory as gf
import klayout.db as kdb

_HARNESS = Path(__file__).resolve().parents[2] / "harness"
if str(_HARNESS) not in sys.path:
    sys.path.insert(0, str(_HARNESS))
from geom import ROOT, layer, len_px_to_um, px_to_um  # noqa: E402


def trace(c: gf.Component, points_px, width_px: float, lay: str = "M2") -> None:
    """Polyline trace through the measured vertices, mitred corners, inserted as one polygon on `lay`."""
    dp = kdb.DPath([kdb.DPoint(*px_to_um(*p)) for p in points_px], round(len_px_to_um(width_px), 4))
    c.kdb_cell.shapes(c.kcl.layout.layer(*layer(lay))).insert(dp.polygon())


def via(c: gf.Component, xy_px, size_px: float) -> None:
    """M2 / VIA2 / M3 joint square of side size_px centred on xy_px."""
    from pic.subsystems.tx_iq_modulator import via_joint

    w = round(len_px_to_um(size_px), 4)
    c.add_ref(via_joint(w, w)).dmove(px_to_um(*xy_px))


def rect(c: gf.Component, rect_px, lay: str = "M3") -> None:
    """Rectangle [x0, y0, x1, y1] (image px) on `lay`."""
    x0, y0, x1, y1 = rect_px
    a, b = px_to_um(x0, y1), px_to_um(x1, y0)
    c.kdb_cell.shapes(c.kcl.layout.layer(*layer(lay))).insert(kdb.DBox(a[0], a[1], b[0], b[1]))


def figures(gds, figs: dict, prefix: str) -> None:
    """figs: {file name stem: (bbox px, scale)} -> outputs/regions/<prefix>_<stem>.png (true geometry)."""
    from roi_figure import roi_figure

    for name, (box, s) in figs.items():
        roi_figure(gds, box, s, ROOT / "outputs" / "regions" / f"{prefix}_{name}.png")
