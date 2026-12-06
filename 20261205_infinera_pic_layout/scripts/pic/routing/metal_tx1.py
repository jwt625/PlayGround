"""W4-B metal routing, TX1 region (image x < 5700 px; owner: W4-B). Parameters: config/metal_tx1.yaml.

`build_metal_tx1()` -> gf.Component `ss_metal_tx1`, drawn in the chip frame and placed at identity by chip.py
(instance `metal_tx1`). Contents:
  TE amp buses    M2: I1 west tab -> left pad 1; I2 / Q2 / Q1 tuner rails extended south to buses at y 4386 / 4458 /
                  4526 -> left pads 2 / 3 / 4 (die_frame e_left_upper_*)
  TM amp buses    M2: I1 west tab and I2 / Q2 / Q1 rails -> nested lanes x 5517 / 5449 / 5381 with 45-degree chamfers
                  -> die_frame tx_pad_column pads 2 / 4 / 6 / 8
  monitor relays  M2: lower-left pads A / B / C (die_frame left_lower_3 / _1 / _2) -> TE IM electrode / TEQM pad /
                  TECPD pad; relay source bottom pads 1..3 -> TM IM electrode / TMQM lead / TMCPD pad
  fields          M3: TE west PIC ground strip, PIC ground field x 5490-5700 (the M2 traces run under them, no slots)
Every trace end on an M3 pad / electrode gets a VIA2 joint (metal_common.via). Each net carries a NET_LABEL;
joins to labels of other cells are declared in config/metal_tx1.yaml `net_joins`.

CLI (run from scripts/):  python -m pic.routing.metal_tx1 [--figures] [--gds PATH]
  builds the chip (build_chip picks this module up), writes PATH (default .scratch/W4-B/chip_metal_tx1.gds) and, with
  --figures, the region figures outputs/regions/metal_TX1_*.png (micrograph | layout, true geometry).
"""

from __future__ import annotations

import argparse
import sys
from functools import cache
from pathlib import Path

import gdsfactory as gf
import yaml

_HARNESS = Path(__file__).resolve().parents[2] / "harness"
if str(_HARNESS) not in sys.path:
    sys.path.insert(0, str(_HARNESS))
from checks import net_label  # noqa: E402
from geom import CONFIG, ROOT, px_to_um  # noqa: E402

from pic.routing.metal_common import figures, rect, trace, via  # noqa: E402

NAME = "ss_metal_tx1"


@cache
def cfg() -> dict:
    return yaml.safe_load((CONFIG / "metal_tx1.yaml").read_text())


@cache
def build_metal_tx1() -> gf.Component:
    q = cfg()
    com = q["common"]
    c = gf.Component(NAME)
    w = com["trace_width_px"]
    # traces
    for name, d in q["nets"].items():
        pts = d["points_px"]
        trace(c, pts, w)
        if "rail_ext" in d:
            x, y0, y1 = d["rail_ext"]
            trace(c, [(x, y0), (x, y1)], com["rail_ext_width_px"])
        for i in d.get("vias", []):
            via(c, pts[i], com["via_px"])
        net_label(c, name, px_to_um(*d["label_px"]))
    # gold fields (M3); the M2 traces run under them (no slots, see config)
    for d in q["fields"].values():
        rect(c, d["rect_px"], "M3")
        if "label" in d:
            net_label(c, d["label"], px_to_um(*d["label_px"]))
    return c


# --- verification ----------------------------------------------------------------------------------------------------
FIGURES = {  # file name stem (plain words): (bbox px, scale)
    "TX1_TE_amplitude_tuner_buses": ((1150, 3800, 2850, 4950), 0.5),
    "TX1_TM_amplitude_tuner_buses": ((4100, 3800, 5850, 4950), 0.5),
    "TX1_TM_buses_to_pad_column": ((5150, 4000, 5900, 6750), 0.3),
    "TX1_left_lower_pads": ((1150, 15300, 1900, 16700), 0.5),
    "TX1_relay_bottom_pads": ((5200, 15000, 6200, 16100), 0.5),
    "TX1_TE_monitor_relays": ((1150, 8000, 2800, 13600), 0.15),
    "TX1_TM_monitor_relays": ((4100, 8000, 5800, 13600), 0.15),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gds", default=str(ROOT / ".scratch" / "W4-B" / "chip_metal_tx1.gds"))
    ap.add_argument("--figures", action="store_true")
    a = ap.parse_args()
    from gdsfactory.generic_tech import get_generic_pdk

    get_generic_pdk().activate()
    from pic.chip import build_chip

    top = build_chip(fill=False)
    print("metal regions placed:", top.info.get("metal"))
    Path(a.gds).parent.mkdir(parents=True, exist_ok=True)
    top.write_gds(a.gds, with_metadata=True)
    print("gds ->", a.gds)
    if a.figures:
        figures(a.gds, FIGURES, "metal")


if __name__ == "__main__":
    main()
