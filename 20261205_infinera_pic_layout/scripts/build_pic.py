"""Build outputs/layout.gds (top cell `infinera_pic`) from scripts/pic/chip.py.

usage: ../20251129_gdsfactory/.venv/bin/python scripts/build_pic.py [--ports] [--check] [--compare] [--no-routes]
       [--out PATH]
  chip.py:build_chip() -> gf.Component named `infinera_pic`; any failing module raises (no placeholder top).
  --ports      print every top-level port and every port of the top cell's direct instances, in image px
  --check      run scripts/harness/checks.py on the written GDS; exit with its code (nonzero on any issue)
  --compare    write the full-die figure micrograph | layout | overlay at 1:8 (harness render.die_compare):
               outputs/compare/die_compare_1_8.png for the canonical build, <out stem>_die_compare_1_8.png next to a
               scratch --out (needs references/overview_8x.png)
  --no-routes  place the subsystems only (skip routing.optical)
  --out PATH   write the GDS elsewhere (scratch build): outputs/chip_ports.yaml is then NOT touched
The canonical build (default --out outputs/layout.gds) also writes outputs/chip_ports.yaml (every port of every
placed subsystem instance); that file is rewritten only when its content changes.
The GDS is written with gdsfactory metadata so ports and cell info survive for the checks.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "harness"))

import gdsfactory as gf  # noqa: E402
from gdsfactory.generic_tech import get_generic_pdk  # noqa: E402

get_generic_pdk().activate()

from geom import um_to_px  # noqa: E402

TOP = "infinera_pic"
CANONICAL_GDS = ROOT / "outputs" / "layout.gds"
PORTS_YAML = ROOT / "outputs" / "chip_ports.yaml"
DIE_COMPARE_PNG = ROOT / "outputs" / "compare" / "die_compare_1_8.png"


def build(routes: bool = True) -> gf.Component:
    from pic.chip import build_chip

    c = build_chip(routes=routes)
    if c.name != TOP:
        raise RuntimeError(f"top cell is {c.name!r}, expected {TOP!r}")
    return c


def print_ports(c: gf.Component) -> None:
    def line(owner: str, p) -> str:
        x, y = um_to_px(*p.center)
        return (f"{owner[:28]:28s} {p.name:10s} {p.port_type:10s} px=({x:8.1f},{y:8.1f}) "
                f"um=({p.center[0]:9.2f},{p.center[1]:9.2f}) orient={p.orientation:5.0f}")

    for p in sorted(c.ports, key=lambda p: p.name):
        print(line("<top>", p))
    for inst in c.insts:
        for p in inst.ports:
            print(line(inst.name, p))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ports", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--no-routes", action="store_true")
    ap.add_argument("--out", default=str(CANONICAL_GDS))
    a = ap.parse_args()
    t = time.time()
    c = build(routes=not a.no_routes)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    c.write_gds(out, with_metadata=True)
    print(f"wrote {out} ({time.time() - t:.1f} s)", flush=True)
    if out.resolve() == CANONICAL_GDS.resolve() and not a.no_routes:
        from pic.chip import write_ports_yaml

        n, written = write_ports_yaml(c, PORTS_YAML)
        print(f"{'wrote' if written else 'unchanged'} {PORTS_YAML.relative_to(ROOT)} ({n} ports)", flush=True)
    else:
        print(f"scratch build: {PORTS_YAML.relative_to(ROOT)} not touched", flush=True)
    if a.ports:
        print_ports(c)
    if a.compare:
        from render import die_compare

        canonical = out.resolve() == CANONICAL_GDS.resolve()
        png = DIE_COMPARE_PNG if canonical else out.with_name(f"{out.stem}_die_compare_1_8.png")
        die_compare(out, png)
        die_compare(out, png.with_name(f"{png.stem}_two_panel.png"), overlay=False)
    if a.check:
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "harness" / "checks.py"), str(out)], check=False)
        sys.exit(r.returncode)


if __name__ == "__main__":
    main()
