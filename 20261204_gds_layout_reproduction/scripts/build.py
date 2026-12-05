"""Assemble the layout from the part modules and write a GDS.

usage: python scripts/build.py [--only metal,waveguides,spirals] [--out outputs/layout.gds]
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gdsfactory as gf  # noqa: E402
from gdsfactory.generic_tech import get_generic_pdk  # noqa: E402

from layout.common import ROOT  # noqa: E402

PARTS = ["metal", "waveguides", "spirals"]


def assemble(parts: list[str]) -> gf.Component:
    c = gf.Component("micrograph_reproduction")
    for name in parts:
        mod = importlib.import_module(f"layout.{name}")
        sub = gf.Component(f"part_{name}")
        mod.build(sub)
        c.add_ref(sub)
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(PARTS))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "layout.gds"))
    a = ap.parse_args()
    parts = [p for p in a.only.split(",") if p]
    get_generic_pdk().activate()
    c = assemble(parts)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    c.write_gds(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
