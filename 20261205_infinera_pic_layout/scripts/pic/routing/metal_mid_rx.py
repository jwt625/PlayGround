"""W4-D metal routing for the middle column and the RX side (image x > 9900 px), drawn in the chip frame.

Parameters: config/metal_mid_rx.yaml (measured centre lines in image px, widths, field strip, net joins).

Contents of `ss_metal_mid_rx` (placed by pic.chip.build_chip at identity as instance `metal_mid_rx`):
    amp_bus_tm_I1/I2/Q2/Q1   M2 bus from the TX2 TM amplitude-tuner rails/stubs to the four mid_stack4 pads
                              (rail extensions + traces with mitred corners; M2 / VIA2 / M3 joint on each pad)
    relay_tm_im/qm/cpd       M2 relays from the TX2 TM monitor-PD electrodes / TMCPD pad to jump-array pads 1-3
    field_strip              M3 gold field east of the W3-A TM field (x 9900-10133), over the M2 relays (no slots)
The stand-alone relay pad between RX TM1 and TE2 moved to die_frame (e_relay_center_1, cleanup pass 2026-12-05).
Every trace carries a NET_LABEL named after its config key (checker name metal_mid_rx/<key>); intended joins to
subsystem nets are declared in the config `net_joins:` list. The field strip has no label (it extends tm_picg).

API:
    build_metal_mid_rx() -> gf.Component named `ss_metal_mid_rx`
CLI (run from scripts/):  python -m pic.routing.metal_mid_rx [--figures] [--gds PATH]
  builds the chip, writes PATH (default .scratch/F-TX/chip_metal_mid_rx.gds) and, with --figures, the region figures
  outputs/regions/metal_TX2_TM_*.png (micrograph | layout, true geometry).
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

NAME = "ss_metal_mid_rx"


@cache
def cfg() -> dict:
    return yaml.safe_load((CONFIG / "metal_mid_rx.yaml").read_text())


@cache
def build_metal_mid_rx() -> gf.Component:
    a = cfg()
    c = gf.Component(NAME)
    com = a["common"]
    lay = com["trace_layer"]
    for key, d in a["nets"].items():
        if "rail_ext" in d:
            x, y0, y1 = d["rail_ext"]
            trace(c, [[x, y0], [x, y1]], com["rail_ext_width_px"], lay)
        trace(c, d["points_px"], com["trace_width_px"], lay)
        for xy in d.get("vias_px", []):
            via(c, xy, com["via_pad_px"])
        net_label(c, key, px_to_um(*d["label_px"]))
    f = a["field_strip"]
    (x0, x1), (y0, y1) = f["x_px"], f["y_px"]
    rect(c, (x0, y0, x1, y1), f["layer"])
    c.info["nets"] = ",".join(a["nets"])
    return c


# --- verification ----------------------------------------------------------------------------------------------------
FIGURES = {  # file name stem (plain words): (bbox px, scale)
    "TX2_TM_amplitude_tuner_buses": ((8550, 3950, 10300, 5950), 0.35),
    "TX2_TM_monitor_relays": ((8600, 8000, 10600, 14400), 0.14),
    "TX2_TM_relays_at_jump_pads": ((9200, 12500, 10600, 14700), 0.4),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gds", default=str(ROOT / ".scratch" / "F-TX" / "chip_metal_mid_rx.gds"))
    ap.add_argument("--figures", action="store_true")
    a = ap.parse_args()
    from gdsfactory.generic_tech import get_generic_pdk

    get_generic_pdk().activate()
    from pic.chip import build_chip

    top = build_chip(fill=False)
    Path(a.gds).parent.mkdir(parents=True, exist_ok=True)
    top.write_gds(a.gds, with_metadata=True)
    print("gds ->", a.gds)
    if a.figures:
        figures(a.gds, FIGURES, "metal")


if __name__ == "__main__":
    main()
