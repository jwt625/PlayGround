"""Planning, resuming, and one complete tile run on simulated camera, stage and rail."""

import asyncio
import io
import json
import pathlib
import re
import sys

import numpy as np
import pytest
from PIL import Image
from simulators import ShootingCamera, SimTic
from test_autofocus import FakeRail
from test_camera_link import start, wait

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "scripts"))
import camera_link as cl
import stage as xy
import tile_run as tr
from focus_metric import blur, sharpness

CFG = xy.load("stage") | {"settle_s": 0, "gear_ratio": 1.5, "thimble_mm_per_turn": 0.5}
OPTICS = xy.load("optics")
SMALL = OPTICS | {"image_px": [120, 80], "pixel_um": 104.0}  # 10 um per pixel, 1.2 x 0.8 mm field
TIMING = xy.load("timing") | {"rail_settle_s": 0}


def plan(area=(5, 5), start=(12, 12), below=15, above=15, step=3, points=None, optics=OPTICS):
    return tr.make_plan(area, start, 0.2, below, above, step, points, optics, TIMING, CFG)


def test_plan_counts_and_limits():
    p = plan()
    assert (p["cols"], p["rows"], len(p["offsets_um"]), p["frames"]) == (3, 5, 11, 165)
    assert len(plan(area=(10, 10))["tiles"]) == 54 and len(plan(area=(1, 1))["tiles"]) == 1
    end = p["tiles"][-1]["stage_mm"]  # last tile's far edge covers the area
    assert 12 - end[1] + p["field_mm"][1] >= 5
    for bad in ({"start": (3, 12)}, {"below": 900}, {"area": (10, 10), "step": 0.5}, {"step": 0}):
        with pytest.raises(ValueError):
            plan(**bad)


def test_focus_follows_a_tilted_plane():
    points = [(x, y, 20 + 4 * x - 3 * y) for x, y in ((12, 12), (7, 12), (12, 7), (7, 7))]
    p = plan(points=points)
    assert p["focus_worst_um"] < 1e-6
    assert all(abs(t["focus_um"] - (20 + 4 * t["stage_mm"][0] - 3 * t["stage_mm"][1])) < 1e-6 for t in p["tiles"])
    for few in (points[:2], [(1, 1, 0), (2, 2, 0), (3, 3, 0)], [(5, 1, 0), (5, 2, 0), (5, 3, 0)]):
        with pytest.raises(ValueError):
            plan(points=few)


def test_dry_run_moves_nothing(monkeypatch, capsys):
    monkeypatch.setattr(xy, "connect", lambda *a: pytest.fail("stage opened"))
    monkeypatch.setattr(tr, "Rail", lambda *a: pytest.fail("rail opened"))
    monkeypatch.setattr(sys, "argv", ["tile_run", "--area", "5", "5", "--start", "12", "12", "--dry-run"])
    asyncio.run(tr.main())
    text = capsys.readouterr().out
    assert "15 tiles" in text and "165 pictures" in text and "min" in text and "assumption" in text


class ListCamera:
    """Stands in for the camera program; `script` holds the results of odd shots by number."""

    def __init__(self, script=()):
        self.script, self.count, self.allowed = dict(script), 0, None

    def check(self):
        pass

    def allow(self, count):
        self.allowed = count

    def shoot(self):
        self.count += 1
        ok = {"ok": True, "file": f"IMG_{self.count:04d}.JPG", "handle": self.count, "size": 200_000}
        return self.script.get(self.count, ok)


    def read(self, handle, size, name, check=False):
        return bytes([handle % 251]) * size


def go(p, folder, camera, rail=None):
    tics = SimTic(), SimTic()

    async def work():
        async with xy.Stage(*tics, CFG, lambda m: None, poll=0.001) as stage:
            await stage.home()
            await tr.run(p, folder, stage, rail or FakeRail(), camera, lambda m: None)

    asyncio.run(work())
    return tics


def test_stops_on_a_failed_picture_and_resumes(tmp_path):
    p = plan(area=(3, 2), below=3, above=3)  # 2 x 2 tiles, 3 pictures each
    (tmp_path / "plan.json").write_text(json.dumps(p))
    camera, rail = (
        ListCamera({2: {"ok": False, "busy": True, "message": "busy"}, 6: {"ok": False, "message": "no new file"}}),
        FakeRail(),
    )
    with pytest.raises(tr.CameraError, match="no new file"):
        go(p, tmp_path, camera, rail)
    assert camera.count == 6 and camera.allowed == 0 and rail.cmd == 0
    records = tr.read_log(tmp_path)
    assert [r["event"] for r in records].count("tile_done") == 1
    assert records[-1]["event"] == "stopped" and records[-1]["rail_at_start"]
    with (tmp_path / "progress.jsonl").open("a") as f:
        f.write('{"event": "tile_d')  # crash while writing
    assert tr.resumable(tmp_path, False) == p
    camera = ListCamera()
    go(p, tmp_path, camera)
    assert camera.count == 9  # three tiles left, the unfinished one from its beginning
    done = [r["tile"] for r in tr.read_log(tmp_path) if r["event"] == "tile_done"]
    assert sorted(done) == sorted(t["tile"] for t in p["tiles"])
    assert [r["event"] for r in tr.read_log(tmp_path)].count("started") == 2
    go(p, tmp_path, camera)
    assert camera.count == 9


def test_lost_rail_position_blocks_resume(tmp_path):
    p = plan(area=(1, 1))
    (tmp_path / "plan.json").write_text(json.dumps(p))

    class Broken(FakeRail):
        async def move_to(self, pulses, settle=0):
            raise OSError("bluetooth lost")

    with pytest.raises(OSError):
        go(p, tmp_path, ListCamera(), Broken())
    with pytest.raises(SystemExit):
        tr.resumable(tmp_path, False)
    assert tr.resumable(tmp_path, True) == p


def test_whole_run_reassembles_the_scene(tmp_path, monkeypatch):
    """Real camera program and web page, simulated camera, stage with backlash, tilted sample."""
    monkeypatch.setattr(cl, "IDLE_S", 0.02)
    rng = np.random.default_rng(3)
    scene = np.kron(rng.random((75, 110)), np.ones((4, 4))) * 200 + 25  # 3.0 x 4.4 mm at 10 um per pixel
    tics, rail = (SimTic(), SimTic(at=50_000)), FakeRail()
    lash_mm, begin, w, h = 300 / 4800, (12, 12), 120, 80

    def true_stage():
        return [(t.table - t.zero) / 4800 + lash_mm for t in tics]

    def focus_at(x, y):
        return 10 + 5 * (12 - x) - 4 * (12 - y)  # um of rail

    def expose(name):
        x, y = true_stage()  # where the simulated hardware really is, not what was asked for
        left, top = round((begin[0] - x) * 100), round((begin[1] - y) * 100)
        n = 1 + round(abs(rail.real + rail.lash - focus_at(x, y)) / 3)
        view = blur(np.pad(scene, 10, mode="edge"), min(n, 9))[10 - n // 2 :, 10 - n // 2 :]
        out = io.BytesIO()
        Image.fromarray(view[top : top + h, left : left + w].astype("uint8")).save(out, "PNG")
        (tmp_path / name).write_bytes(out.getvalue())
        return out.getvalue()

    cam = ShootingCamera(expose=expose)
    state, _ = start(cam, tmp_path)
    state.live_until = 0
    server = cl.serve(state, 0)
    wait(lambda: state.shutter_settings.get("verdict", "").startswith("ready"))
    corners = [(x, y, focus_at(x, y)) for x, y in ((12, 12), (9, 12), (12, 10))]
    p = plan(area=(3.1, 2.0), below=9, above=9, points=corners, optics=SMALL)
    assert (p["cols"], p["rows"]) == (3, 3)

    async def work():
        async with xy.Stage(*tics, CFG, lambda m: None, poll=0.001) as stage:
            await stage.home()
            await tr.run(p, tmp_path, stage, rail, tr.Camera(f"http://127.0.0.1:{server.server_port}"), lambda m: None)

    asyncio.run(work())
    server.shutdown()
    records = tr.read_log(tmp_path)
    tiles = {r["tile"]: r for r in records if r["event"] == "tile_done"}
    assert len(tiles) == 9 and len(cam.pressed) == p["frames"] == 63 and records[-1]["event"] == "finished"

    text = (tmp_path / "TileConfiguration.txt").read_text()
    assert text.startswith("# Define the number of dimensions we are working on\ndim = 2\n\n")
    entry = re.compile(r"^(tile_r\d\d_c\d\d)\.tif; ; \((-?[\d.]+), (-?[\d.]+)\)$", re.M)
    places = {name: (float(x), float(y)) for name, x, y in entry.findall(text)}
    assert places.keys() == tiles.keys()
    canvas = np.full((h + 2 * 64, w + 2 * 96), np.nan)
    for name, (px, py) in places.items():
        row, col = int(name[6:8]), int(name[10:12])
        assert (px, py) == pytest.approx((col * 96, row * 64), abs=0.05)
        images = [np.asarray(Image.open(tmp_path / f), float) for f in tiles[name]["files"]]
        best = int(np.argmax([sharpness(i) for i in images]))
        assert best == 3  # focus is in the middle of every stack, so the plane was followed
        x, y = round(px), round(py)
        old = canvas[y : y + h, x : x + w]
        assert np.nanmax(np.abs(old - images[best]), initial=0) <= 1  # overlaps agree
        canvas[y : y + h, x : x + w] = images[best]
    assert np.abs(canvas - scene[: canvas.shape[0], : canvas.shape[1]]).max() <= 1
