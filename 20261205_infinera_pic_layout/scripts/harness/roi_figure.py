"""Shareable region figure: micrograph | gdsfactory layout, the layout rendered from the GDS directly at the
target zoom (true geometry, no render-only waveguide growth unless --grow), so fine features stay resolved.

usage:
  python scripts/harness/roi_figure.py (--bbox x0 y0 x1 y1 | --id REGISTRY_ID) --out PNG [--pad PX]
         [--scale 1.0] [--gds outputs/layout.gds] [--cell NAME] [--grow]
API: roi_figure(obj, bbox_px, scale, out, cell=None, grow=False) -> Path
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geom import ROOT, pad_bbox, registry_bbox_px  # noqa: E402
from render import micrograph, panels, render  # noqa: E402


def roi_figure(obj, bbox_px, scale: float, out, cell: str | None = None, grow: bool = False) -> Path:
    t = time.time()
    lay = render(obj, bbox_px, scale, cell=cell, grow=grow)
    mic = micrograph(bbox_px, scale)
    fig = panels([mic, lay], ["Micrograph", "gdsfactory layout"])
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.save(out)
    print(f"roi figure -> {out} ({fig.width}x{fig.height}, {time.time() - t:.2f} s)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--bbox", nargs=4, type=float)
    g.add_argument("--id", help="registry component id")
    ap.add_argument("--pad", type=float, default=0.0)
    ap.add_argument("--scale", type=float, default=1.0, help="output px per image px")
    ap.add_argument("--gds", default=str(ROOT / "outputs" / "layout.gds"))
    ap.add_argument("--cell")
    ap.add_argument("--grow", action="store_true", help="micrograph-like waveguide bands (render-only growth)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    box = pad_bbox(a.bbox or registry_bbox_px(a.id), a.pad)
    roi_figure(a.gds, box, a.scale, a.out, cell=a.cell, grow=a.grow)


if __name__ == "__main__":
    main()
