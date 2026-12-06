"""Shared waveguide cross-sections. Owner: W2-A (passives). Parameters: config/cells_passives.yaml `xsection`.

Import as `from pic.cells.xsections import trench_wg` and pass `cross_section=trench_wg()` to cells and routes.

Decision (2026-12-05): the ~50 px dark band and the ~110 px outer fringe around every waveguide are drawn
geometry, not appearance. The band has sharp outer edges, dummy fill stops at it, pads are notched around it,
neighbouring bands merge with a sharp V like an offset union, and at the facet SSC sections the two trench walls
become separately visible. `trench_wg` therefore carries two extra sections:
  - DEEP_ETCH, width trench_width_px (the dark band = trench region around the unresolved ridge core),
  - FILL_EXCL, width keepout_width_px (outer edge = dummy-fill keep-out; not rendered).
Custom device cells draw their cores with `core_wg` and call `add_trench(component)`, which adds the same two
layers as an offset of the WG polygons (so tapered bodies and junctions get a following trench).
"""

from __future__ import annotations

import sys
from functools import cache
from pathlib import Path

import gdsfactory as gf
import klayout.db as kdb
import yaml

_HARNESS = Path(__file__).resolve().parents[2] / "harness"
if str(_HARNESS) not in sys.path:
    sys.path.insert(0, str(_HARNESS))
from geom import CONFIG, layer, len_px_to_um  # noqa: E402


@cache
def cfg() -> dict:
    """config/cells_passives.yaml as a dict (cached)."""
    return yaml.safe_load((CONFIG / "cells_passives.yaml").read_text())


def _x(key: str) -> float:
    return float(cfg()["xsection"][key])


CORE_WIDTH_UM = _x("core_width_um")
RADIUS_UM = round(len_px_to_um(_x("radius_px")), 3)
TRENCH_WIDTH_UM = round(len_px_to_um(_x("trench_width_px")), 3)
KEEPOUT_WIDTH_UM = round(len_px_to_um(_x("keepout_width_px")), 3)


@gf.xsection
def trench_wg(width: float = CORE_WIDTH_UM, radius: float = RADIUS_UM, trench: bool = True) -> gf.CrossSection:
    """Routed waveguide: WG core + DEEP_ETCH trench band + FILL_EXCL keep-out (all centred).

    width: core width [assumed, gdsfactory strip default, below 10x resolution].
    radius: smallest measured route bend R 381 px (~110 um) [measured, config/scale.yaml].
    trench: False gives the bare core (same as core_wg)."""
    sections = ()
    if trench:
        sections = (
            gf.Section(width=TRENCH_WIDTH_UM, layer=layer("DEEP_ETCH"), name="trench", simplify=0.05),
            gf.Section(width=KEEPOUT_WIDTH_UM, layer=layer("FILL_EXCL"), name="keepout", simplify=0.05),
        )
    return gf.cross_section.strip(width=width, radius=radius, radius_min=1.0, sections=sections)


@gf.xsection
def core_wg(width: float = CORE_WIDTH_UM, radius: float = RADIUS_UM) -> gf.CrossSection:
    """Bare WG core (no trench sections), for building device cells that call add_trench() at the end."""
    return gf.cross_section.strip(width=width, radius=radius, radius_min=1.0)


def add_trench(c: gf.Component, trench_width_um: float | None = None, keepout_width_um: float | None = None,
               clip: kdb.DBox | None = None) -> gf.Component:
    """Add DEEP_ETCH and FILL_EXCL to `c` as the WG region (hierarchical, merged) grown so that each band has the
    same total width as the trench_wg sections on a CORE_WIDTH_UM core ((w - core) / 2 per side; growing by w / 2
    made cell bands one core width wider than the route bands, a visible step at every cell boundary).
    Width 0 skips a layer. clip: optional box (um) the added regions are limited to. Returns c."""
    tw = TRENCH_WIDTH_UM if trench_width_um is None else trench_width_um
    kw = KEEPOUT_WIDTH_UM if keepout_width_um is None else keepout_width_um
    dbu = c.kcl.dbu
    wg = kdb.Region(c.begin_shapes_rec(c.kcl.layer(*layer("WG")))).merged()
    for name, w in (("DEEP_ETCH", tw), ("FILL_EXCL", kw)):
        if w <= 0:
            continue
        d = round(max(w - CORE_WIDTH_UM, 0.0) / 2 / dbu)
        r = wg.sized(d, d, 2)
        if clip is not None:
            r &= kdb.Region(clip.to_itype(dbu))
        c.shapes(c.kcl.layer(*layer(name))).insert(r)
    return c
