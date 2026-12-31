"""Place every part of manifest_printed.json for a given pose, using motions.json."""
import json

import numpy as np

from cad_common import ROOT, R, T, about


def load():
    return json.loads((ROOT / "cad/manifest_printed.json").read_text()), json.loads((ROOT / "cad/motions.json").read_text())["motions"]


def chain(name, mo, val):
    m = np.eye(4)
    while name:
        d = mo[name]
        v = val.get(d["driver"], 0) * d["deg_per_mm"] if "driver" in d else val.get(name, 0)
        v += val.get("jog_" + name, 0)
        s = T(*(np.array(d["axis"]) * v)) if d["type"] == "linear" else about(d["point"], d["axis"], v)
        m = s @ m
        name = d["parent"]
    return m


def place(items, mo, val):
    out = {}
    for i in items:
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = i["rot"], i["pos"]
        out[i["id"]] = chain(i["follows"], mo, val) @ m
    return out


__all__ = ["load", "chain", "place", "R", "T"]
