"""Unit checks for the C1 path formatter/parser in gds_tree.py (escaping, duplicates, unnamed, AREF elements).

Run: ../20251129_gdsfactory/.venv/bin/python scripts/lvs/test_gds_tree.py   (also collectable by pytest)
Builds a small synthetic GDS with gdstk in a temporary directory; writes nothing else.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gds_tree import Tree, escape_name, format_segment, parse_segment, read_gds, unescape_name  # noqa: E402


def test_escape_roundtrip():
    for raw, esc in [("a/b", "a%2Fb"), ("x@y", "x%40y"), ("p[1]", "p%5B1%5D"), ("100%", "100%25"),
                     ("%2F", "%252F"), ("plain_name-1.2 ok", "plain_name-1.2 ok")]:
        assert escape_name(raw) == esc, (raw, escape_name(raw))
        assert unescape_name(esc) == raw
    # only the five escapes are decoded; other percent sequences stay literal
    assert unescape_name("a%20b") == "a%20b"


def test_format_parse():
    assert format_segment(None, 3, False) == "@3"
    assert format_segment("mmi", 0, True) == "mmi"
    assert format_segment("dup", 4, False) == "dup@4"
    assert format_segment("a/b@c", 2, False, (1, 0)) == "a%2Fb%40c@2[1,0]"
    assert parse_segment("@3") == (None, 3, None)
    assert parse_segment("mmi") == ("mmi", None, None)
    assert parse_segment("dup@4") == ("dup", 4, None)
    assert parse_segment("a%2Fb%40c@2[1,0]") == ("a/b@c", 2, (1, 0))
    assert parse_segment("p%5B1%5D") == ("p[1]", None, None)
    for bad in ["", "x@", "x@y", "x[1,2", "x]", "x[1,2]z"]:
        try:
            parse_segment(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad!r}")


def test_synthetic_gds():
    import gdstk

    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    leaf = lib.new_cell("leaf")
    leaf.add(gdstk.rectangle((0, 0), (1, 2)))
    top = lib.new_cell("top")
    names = ["a/b", "x@y", "p[1]", "100%", "dup", "dup", None]
    for k, n in enumerate(names):
        r = gdstk.Reference(leaf, (10 * k, 0))
        if n is not None:
            r.set_gds_property(0, n)
        top.add(r)
    top.add(gdstk.Reference(leaf, (0, 100), columns=3, rows=2, spacing=(5, 7)))
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.gds"
        lib.write_gds(str(p))
        g = read_gds(p)
        assert g.cells["top"].segments == ["a%2Fb", "x%40y", "p%5B1%5D", "100%25", "dup@4", "dup@5", "@6", "@7"]
        t = Tree(g, "top")
        paths = [o[0] for o in t.occurrences()]
        assert paths == ["/", "/a%2Fb", "/x%40y", "/p%5B1%5D", "/100%25", "/dup@4", "/dup@5", "/@6", "/@7"], paths
        for k in range(4):
            cell, _m, bb, level = t.resolve(paths[k + 1])
            assert cell == "leaf" and level == 1 and bb == (10000.0 * k, 0.0, 10000.0 * k + 1000, 2000.0)
        assert t.resolve("/@7[2,1]")[2] == (10000.0, 107000.0, 11000.0, 109000.0)
        for bad in ["/a/b", "/dup", "/@7[3,0]", "/x@y"]:
            try:
                t.resolve(bad)
            except KeyError:
                continue
            raise AssertionError(f"resolved {bad!r}")


if __name__ == "__main__":
    for f in (test_escape_roundtrip, test_format_parse, test_synthetic_gds):
        f()
        print("PASS", f.__name__)
