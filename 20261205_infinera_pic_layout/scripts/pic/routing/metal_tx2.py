"""W4-C metal routing, TX2 region (image x 5700-9900 px; owner: W4-C). Parameters: config/metal_tx2.yaml.

`build_metal_tx2()` -> gf.Component `ss_metal_tx2`, drawn in the chip frame and placed at identity by chip.py
(instance `metal_tx2`). Contents (TX2 TE side; the TX2 TM side is W4-D's by coordinator decision):
  pad column     drawn by die_frame (tx_pad_column_1..8); the traces land on its odd pads
  amp buses      M2: I1 west tab <- pad 1; I2 / Q2 / Q1 tuner rails extended south to buses at y ~4392 / 4460 / 4528,
                 west to lanes x 5846 / 5910 / 5978 with 45-degree chamfers, into pads 3 / 5 / 7
  relay traces   M2: TX relay source top pads 1..3 (die_frame) -> IM monitor-PD electrode, TEQM pad, TECPD pad
  field strips   M3: U-bundle field west strip x 5946-5995 (TX2 TE only); PIC ground field x 5700-5870
Every trace end on an M3 pad / electrode gets a VIA2 joint (metal_common.via). Each net carries a NET_LABEL;
joins to labels of other cells are declared in config/metal_tx2.yaml `net_joins`.

CLI (run from scripts/):  python -m pic.routing.metal_tx2 [--figures] [--gds PATH]
  builds the chip (build_chip picks this module up), writes PATH (default .scratch/W4-C/chip_metal_tx2.gds) and, with
  --figures, the region figures outputs/regions/metal_TX2_*.png (micrograph | layout, true geometry).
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

NAME = "ss_metal_tx2"


@cache
def cfg() -> dict:
    """config/metal_tx2.yaml as a dict (cached)."""
    return yaml.safe_load((CONFIG / "metal_tx2.yaml").read_text())


@cache
def build_metal_tx2() -> gf.Component:
    q = cfg()
    c = gf.Component(NAME)
    for name, d in q["traces"].items():
        for seg in d["segments"]:
            trace(c, seg["points_px"], seg["width_px"])
            for i in seg.get("vias", []):
                via(c, seg["points_px"][i], q["via_px"])
        # label on the last (wide) segment, mid-way along its first leg (no M3 above there), unless label_px is given
        seg = d["segments"][-1]
        (x0, y0), (x1, y1) = seg["points_px"][0], seg["points_px"][1]
        net_label(c, name, px_to_um(*d.get("label_px", ((x0 + x1) / 2, (y0 + y1) / 2))))
    for name, d in q["fields"].items():
        x0, y0, x1, y1 = d["rect_px"]
        rect(c, d["rect_px"], "M3")
        if d.get("label", True):
            # bound to M3: M2 relays of other nets run under some fields (tx2_te_picg_w)
            net_label(c, name, px_to_um((x0 + x1) / 2, (y0 + y1) / 2), layer_name="M3")
    return c


# --- verification ----------------------------------------------------------------------------------------------------
FIGURES = {  # file name stem (plain words): (bbox px, scale)
    "TX2_TE_amplitude_tuner_buses": ((5450, 3750, 7550, 4800), 0.5),
    "TX2_TE_buses_to_pad_column": ((5400, 4000, 6200, 6800), 0.35),
    "TX2_relay_top_pads": ((5250, 13900, 6600, 16150), 0.45),
    "TX2_TE_monitor_relays": ((5300, 8000, 7300, 14000), 0.16),
    "TX2_TE_monitor_relay_ends": ((5700, 8800, 7400, 11200), 0.4),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gds", default=str(ROOT / ".scratch" / "W4-C" / "chip_metal_tx2.gds"))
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
