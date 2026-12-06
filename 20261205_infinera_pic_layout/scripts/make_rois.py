"""Shareable region-of-interest figures (micrograph | gdsfactory layout), one per subsystem or component group.

usage (from scripts/):  ../../20251129_gdsfactory/.venv/bin/python make_rois.py [--only NAME ...]
Writes outputs/roi/roi_<name>.png. Boxes are image px (x0, y0, x1, y1), display orientation; scale = output px per
image px. Needs the image tiles (harness/make_tiles.py) and outputs/layout.gds.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "harness"))
from geom import ROOT  # noqa: E402
from roi_figure import roi_figure  # noqa: E402

# name: (bbox_px, scale)
ROIS: dict[str, tuple[tuple[int, int, int, int], float]] = {
    "tx_splitters": ((7550, 2800, 8300, 4950), 0.7),  # TX2 TE/TM tapered 2x2 MMI, Y splitters, MMI dummy curl
    "tx_traveling_wave_electrodes": ((5870, 1950, 7920, 3300), 0.7),  # TX2 TE RF pad row, 4 TW lanes, U-bundle
    "tx_amplitude_phase_tuners": ((6020, 3800, 7480, 6150), 0.55),  # TX2 TE amplitude and thermal phase tuners
    "tx_combiners_monitor_pds": ((5920, 6500, 7270, 9000), 0.55),  # TX2 TE Y combiners, taps, IQ combiner, MPDs
    "tx_dbr_laser_gain_phase": ((7250, 10800, 8650, 13100), 0.6),  # TX2 laser gain comb end, phase section, DBR
    "tx_soa_output": ((6300, 12100, 7300, 13700), 0.8),  # TX2 TE SOA output end, SOA pad, output guide
    "rx_hybrid_balanced_pds": ((14850, 2350, 15950, 5200), 0.5),  # RX TE2 pad row, balanced PDs, hybrid, curls
    "lo_split_monitor_pd": ((12300, 14400, 13950, 16750), 0.6),  # LO1 south DBR end, Y split, monitor PD, pads
    "wavelength_locker": ((17200, 8550, 18100, 12800), 0.36),  # WLL InP sections, pads, gold field, combiner
    "test_structures": ((10150, 10000, 11950, 14300), 0.45),  # mesa arrays, coupon waveguide device and pads
    "die_corner_marks": ((950, 17200, 4000, 19060), 0.45),  # BL fiducial, die id, die name, test structures
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--gds", default=str(ROOT / "outputs" / "layout.gds"))
    a = ap.parse_args()
    for name, (box, scale) in ROIS.items():
        if a.only and name not in a.only:
            continue
        roi_figure(a.gds, box, scale, ROOT / "outputs" / "roi" / f"roi_{name}.png")


if __name__ == "__main__":
    main()
