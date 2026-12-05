"""Build outputs/layout.gds from scripts/pic (real gdsfactory cells + routing).

usage: ../20251129_gdsfactory/.venv/bin/python scripts/build_pic.py [--ports]
--ports prints every electrical (heater) port with its position in image px.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import gdsfactory as gf  # noqa: E402
from gdsfactory.generic_tech import get_generic_pdk  # noqa: E402

get_generic_pdk().activate()

from pic.chip import Frame, build_chip, load_cfg  # noqa: E402
from pic.metal import add_metal, check_metal  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ports", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "layout.gds"))
    a = ap.parse_args()
    cfg = load_cfg()
    c = build_chip(cfg)
    via_m3 = gf.kdb.Region([p for p in gf.kdb.Region(c.begin_shapes_rec(gf.get_layer("M3"))).merged().each()])
    metal = add_metal(c, cfg)
    print("\n".join(check_metal(c, metal, via_m3)))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    c.write_gds(out, with_metadata=False)
    print(f"wrote {out}")
    if a.ports:
        f = Frame(float(cfg["scale"]["um_per_px"]), float(cfg["image"]["height_px"]))
        for p in sorted(c.ports, key=lambda p: p.name):
            x, y = f.to_px(p.center)
            print(f"{p.name:16s} {p.port_type:10s} px=({x:7.1f},{y:6.1f}) um=({p.center[0]:8.2f},{p.center[1]:7.2f}) "
                  f"orient={p.orientation:5.0f}")


if __name__ == "__main__":
    main()
