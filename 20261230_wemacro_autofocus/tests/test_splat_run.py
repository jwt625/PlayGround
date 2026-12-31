"""Planning, one complete run on simulated camera, stage, stand and rail, resuming, and the COLMAP export."""

import asyncio
import json
import pathlib
import sys

import numpy as np
import pytest
from simulators import ShootingCamera, SimTic
from test_autofocus import FakeRail
from test_camera_link import start, wait
from test_stand import GEOMETRY, config, free, tics

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "scripts"))
import camera_link as cl
import splat_run as sr
import stage as xy
import stand as st
import tile_run as tr

STAGE = xy.load("stage") | {"settle_s": 0, "gear_ratio": 1.5, "thimble_mm_per_turn": 0.5}
OPTICS, TIMING = xy.load("optics"), xy.load("timing") | {"rail_settle_s": 0}
CAP = st.settings("capture")[0] | {"clear_gap_mm": [[30, 11], [55, 3]]}
SMALL = CAP | {"tilts_deg": [0, 30], "turn_step_deg": 120, "subject_box_mm": [0.6, 0.6, 0.2]}


@pytest.fixture
def drive(tmp_path):
    return config(tmp_path) | {"settle_s": 0}


def plan(drive, mode="height", m=2, slide=0, subject=(0, 0, 0), cap=CAP, geometry=GEOMETRY, blocked=free):
    parts = (cap, geometry | {"rail_up": geometry["rail_up"]}, drive, OPTICS, TIMING, STAGE, blocked)
    return sr.make_plan(mode, m, "osfp", slide, subject, *parts)


def test_depth_of_field():
    # 2x f/2.8, 7.44 um: 2 * 2.8 * 7.44 * 3 / 4 = 31.2; NA 0.119, 0.55 / NA^2 = 38.8
    assert sr.depth_of_field_um(2, 2.8, 7.44) == pytest.approx(31.25 + 38.81, abs=0.1)
    assert sr.offsets_um(0.1, 60) == [-100, -50, 0, 50, 100] and sr.offsets_um(0, 60) == [0]


def test_plan_counts_and_refusals(drive):
    p = plan(drive)
    assert len(p["poses"]) == p["pictures"] == 1 + 4 * 24 and not p["skipped"]
    assert len({q["pose"] for q in p["poses"]}) == 97
    p = plan(drive, blocked=st.forbidden("osfp", 0, 5), m=5)
    assert len(p["poses"]) + len(p["skipped"]) == 97 and p["skipped"]
    assert not any(st.forbidden("osfp", 0, 5)(q["tilt"], q["turn"]) for q in p["poses"])
    # stack: deep enough for a 4 x 4 x 1 box at tilt 55, turn 45: (4 + 4) / sqrt(2) * sin 55 + cos 55
    p = plan(drive, "stack")
    q = next(q for q in p["poses"] if (q["tilt"], q["turn"]) == (55, 45))
    depth = 8 / 2**0.5 * np.sin(np.radians(55)) + np.cos(np.radians(55))
    assert q["offsets_um"][-1] - q["offsets_um"][0] == pytest.approx(1000 * depth, abs=0.1)
    assert max(np.diff(q["offsets_um"])) <= 0.7 * p["depth_of_field_um"] + 0.02
    for bad in (
        {"mode": "auto"}, {"m": 6}, {"subject": (0, 6, 0)}, {"subject": (0, 0, -4)}, {"geometry": GEOMETRY | {"rail_up": None}},
        {"cap": CAP | {"tilts_deg": [60]}}, {"mode": "stack", "cap": CAP | {"max_pictures": 100}},
        {"cap": CAP | {"rail_limit_um": 100}}, {"blocked": lambda *_: "all"},
    ):  # fmt: skip
        with pytest.raises(ValueError):
            plan(drive, **bad)


def test_rail_direction_only_changes_the_sign(drive):
    up = plan(drive, subject=(0.5, 0.5, 0.2), geometry=GEOMETRY | {"rail_up": 1})
    down = plan(drive, subject=(0.5, 0.5, 0.2), geometry=GEOMETRY | {"rail_up": -1})
    assert [p["focus_um"] for p in up["poses"]] == [-p["focus_um"] for p in down["poses"]]
    assert max(abs(p["focus_um"]) for p in up["poses"]) > 300


class FakeCamera:
    """Stands in for the camera program; picture number `fail` fails."""

    def __init__(self, fail=None, codes=(0x68, 0x48, 0x28)):
        self.count, self.fail, self.allowed, self.codes, self.lit = 0, fail, None, codes, []

    def check(self):
        if self.lit and self.lit[-1]:
            raise tr.CameraError("live view on")

    def allow(self, count):
        self.allowed = count

    def live(self, seconds):
        self.lit.append(seconds)

    def settings(self):
        return {k: {"value": v} for k, v in zip(("shutter", "iso", "aperture"), self.codes)}

    exposure = sr.Camera.exposure

    def shoot(self):
        self.count += 1
        if self.count == self.fail:
            return {"ok": False, "message": "no new file"}
        return {"ok": True, "file": f"IMG_{self.count:04d}.JPG"}


def go(p, folder, camera, drive, rail=None, blocked=free, stand_tics=None, home=True):
    rail, stand_tics = rail or FakeRail(), stand_tics or tics()

    async def work():
        async with (
            xy.Stage(SimTic(), SimTic(), STAGE, lambda m: None, poll=0) as stage,
            st.Stand(*stand_tics, drive, lambda m: None, poll=0) as stand,
        ):
            await stage.home()
            if home:
                await stand.home()
            await sr.run(p, folder, stand, stage, rail, camera, blocked, lambda m: None)

    (folder / "plan.json").write_text(json.dumps(p))
    asyncio.run(work())
    return rail


def lines(folder):
    return [json.loads(line) for line in (folder / "poses.jsonl").read_text().splitlines()]


def test_pose_log_and_export_put_the_subject_in_the_middle(tmp_path, drive):
    subject = (0.4, -0.3, 0.1)
    p = plan(drive, "stack", subject=subject, cap=SMALL)
    assert len(p["poses"]) == 4 and p["pictures"] > 8
    rail = go(p, tmp_path, FakeCamera(), drive)
    assert rail.cmd == 0
    log = lines(tmp_path)
    assert len(log) == p["pictures"] and {r["angle_check"] for r in log} == {"ok"}
    r = log[-1]
    assert (
        r["file"] == f"IMG_{len(log):04d}.JPG"
        and r["tilt_deg"]["commanded"] == 30
        and r["turn_deg"]["commanded"] == 240
    )
    assert r["turn_deg"]["reported"] == pytest.approx(240, abs=0.03) and r["slide_mm"] == {"entered": 0}
    assert (
        r["exposure"]["f_number"] == 4
        and r["exposure"]["seconds"] == pytest.approx(1 / 64)
        and r["exposure"]["iso"] == 100
    )
    assert "measured" in r["note"] and "T" in r["time"]
    # stack pictures of one pose differ only by the rail height, along the camera's own axis
    a, b = (np.array(x["camera_to_module"]) for x in log[-2:])
    lift = (log[-1]["rail_um"]["commanded"] - log[-2]["rail_um"]["commanded"]) / 1000
    np.testing.assert_allclose(b[:3, 3] - a[:3, 3], -a[:3, 2] * lift, atol=2e-4)

    out = sr.export(tmp_path)
    camera = [line for line in (out / "cameras.txt").read_text().splitlines() if line[0] != "#"]
    number, model, w, h, fx, fy, cx, cy = camera[0].split()
    assert (number, model, w, h, cx, cy) == ("1", "PINHOLE", "6000", "4000", "3000", "2000") and fx == fy
    text = [line for line in (out / "images.txt").read_text().splitlines() if not line.startswith("#")]
    assert len(text) == 2 * 4 and all(line == "" for line in text[1::2])
    assert (out / "points3D.txt").read_text() == ""
    reference = {x["pose"]: x for x in log if x["stack"]["index"] == x["stack"]["reference"]}
    for i, line in enumerate(text[::2], 1):
        v = line.split()
        assert int(v[0]) == i and v[8] == "1" and v[9].endswith(".tif") and len(v) == 10
        q, t = np.array(v[1:5], float), np.array(v[5:8], float)
        rotation = hamilton(q)
        seen = rotation @ subject + t
        assert float(fx) * seen[:2] / seen[2] == pytest.approx((0, 0), abs=3)  # pixels from the picture center
        # 1 mm at the focus distance covers m / pixel pitch
        assert float(fx) / seen[2] == pytest.approx(2 / 0.00372, rel=1e-3)
        center = np.array(reference[v[9][:-4]]["camera_to_module"])[:3, 3]
        np.testing.assert_allclose(-rotation.T @ t, center, atol=1e-6)  # center = -R^T T, as documented
    names = [
        line.split()[9]
        for line in (sr.export(tmp_path, True) / "images.txt").read_text().splitlines()
        if ".JPG" in line
    ]
    assert names == [x["file"] for x in log]


def hamilton(q):
    """Rotation matrix of a unit quaternion (w, x, y, z), written out."""
    w, x, y, z = q
    assert np.linalg.norm(q) == pytest.approx(1)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])  # fmt: skip


def test_quaternion():
    # 90 degrees about Z: (cos 45, 0, 0, sin 45)
    np.testing.assert_allclose(
        sr.quaternion(np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])), [0.5**0.5, 0, 0, 0.5**0.5], atol=1e-9
    )
    rng = np.random.default_rng(1)
    for _ in range(50):
        r = st.about([0, 0, 0], rng.normal(size=3), rng.uniform(-180, 180))[:3, :3]
        np.testing.assert_allclose(hamilton(sr.quaternion(r)), r, atol=1e-9)


def test_stops_on_a_failed_picture_and_resumes(tmp_path, drive):
    p = plan(drive, "stack", cap=SMALL)
    first = len(p["poses"][0]["offsets_um"])
    camera, rail = FakeCamera(fail=first + 2), FakeRail()
    with pytest.raises(tr.CameraError, match="no new file"):
        go(p, tmp_path, camera, drive, rail)
    assert camera.allowed == 0 and rail.cmd == 0
    records = tr.read_log(tmp_path)
    assert [r["event"] for r in records] == ["started", "pose_done", "stopped"] and records[-1]["rail_at_start"]
    assert all(r["angle_check"] == "not done" for r in lines(tmp_path))
    with (tmp_path / "poses.jsonl").open("a") as f:
        f.write('{"file": "IMG')  # crash while writing
    assert sr.resumable(tmp_path, False) == json.loads(json.dumps(p))
    camera = FakeCamera()
    camera.count = 100
    go(p, tmp_path, camera, drive)
    assert camera.count - 100 == p["pictures"] - first  # the finished pose is skipped, the broken one repeated
    names = (sr.export(tmp_path, True) / "images.txt").read_text()
    assert names.count(".JPG") == p["pictures"] and f"IMG_{first + 1:04d}" not in names


def test_error_in_the_stand_leaves_the_lens_and_blocks_resume(tmp_path, drive):
    p, stand_tics, rail = plan(drive, cap=SMALL), tics(), FakeRail()
    camera = FakeCamera()
    camera.shoot = lambda: (setattr(stand_tics[1], "error", 2), {"ok": True, "file": "IMG_0001.JPG"})[1]
    with pytest.raises(st.StageError):
        go(p, tmp_path, camera, drive, rail, stand_tics=stand_tics)
    assert not tr.read_log(tmp_path)[-1]["rail_at_start"]
    with pytest.raises(SystemExit):
        sr.resumable(tmp_path, False)


def test_lens_goes_up_before_the_stand_moves(tmp_path, drive):
    p, order = plan(drive, subject=(0, 1, 0), cap=SMALL | {"turn_step_deg": 90}), []

    class Rail(FakeRail):
        async def move_to(self, pulses, settle=0):
            order.append(("rail", pulses))
            await super().move_to(pulses, settle)

    pair = tics()
    real = pair[1].set_target_position
    pair[1].set_target_position = lambda step: (order.append(("turn", step)), real(step))[1]
    go(p, tmp_path, FakeCamera(), drive, Rail(), stand_tics=pair)
    heights = [q["focus_um"] for q in p["poses"]]
    turns = [i for i, (what, _) in enumerate(order) if what == "turn"][1:5]  # after homing, before the check
    rising = [heights[i + 1] > heights[i] + 240 for i in range(4)]
    assert any(rising) and not all(rising)
    for i, up in list(zip(turns, rising))[1:]:
        assert (order[i - 1][0] == "rail" and order[i - 1][1] > order[i - 2][1] - 1) == up or not up


def test_autofocus_position_is_in_the_pose(tmp_path, drive, monkeypatch):
    p = plan(drive, "autofocus", cap=SMALL)
    camera = FakeCamera()

    async def focus(cam, rail, log):
        assert cam.lit[-1] > 0  # live view on only while focusing
        await rail.move_to(round(37 * sr.PULSES_PER_UM))
        return 37.0, [], [], None

    monkeypatch.setattr(sr.af, "focus", focus)
    go(p, tmp_path, camera, drive)
    log = lines(tmp_path)
    assert [r["rail_um"]["commanded"] for r in log] == [37.0] * 4 and camera.lit[-1] == 0
    height = np.array(log[0]["camera_to_module"])[2, 3] - st.Geometry(GEOMETRY, 2).view_distance
    assert height == pytest.approx(0.037, abs=1e-6)


def test_wrong_aperture_stops_a_stack(tmp_path, drive):
    with pytest.raises(tr.CameraError, match="f/8"):
        go(plan(drive, "stack", cap=SMALL), tmp_path, FakeCamera(codes=(0x68, 0x48, 0x38)), drive)


def test_through_the_real_camera_program(tmp_path, drive, monkeypatch):
    monkeypatch.setattr(cl, "IDLE_S", 0.02)
    cam = ShootingCamera()
    state, _ = start(cam, tmp_path)
    state.live_until, state.save_dir = 0, tmp_path / "from_camera"
    state.save_dir.mkdir()
    server = cl.serve(state, 0)
    wait(lambda: state.shutter_settings.get("verdict", "").startswith("ready"))
    camera = sr.Camera(f"http://127.0.0.1:{server.server_port}")
    camera.folder = tmp_path
    p = plan(drive, cap=SMALL)
    go(p, tmp_path, camera, drive)
    server.shutdown()
    assert len(cam.pressed) == 4 and state.shutter.left == 0
    assert all((tmp_path / r["file"]).stat().st_size > 1000 for r in lines(tmp_path))


def test_only_a_plan_unless_asked(monkeypatch, capsys, tmp_path):
    for owner, name in ((xy, "connect"), (st, "connect"), (sr, "Rail"), (sr, "Camera")):
        monkeypatch.setattr(owner, name, lambda *a: pytest.fail("device opened"))
    base = ["splat_run", "--magnification", "2", "--carrier", "osfp", "--slide", "0"]
    monkeypatch.setattr(sys, "argv", base)
    asyncio.run(sr.main())
    text = capsys.readouterr().out
    assert all(f"focus {mode}" in text for mode in sr.MODES) and "97 poses" in text and "nothing was moved" in text
    monkeypatch.setattr(sys, "argv", [*base, "--run"])
    with pytest.raises(SystemExit) as stop:
        asyncio.run(sr.main())
    for need in ("rail_up", "stage_on_axis_mm", "--focus", "--centered-at"):
        assert need in str(stop.value)


def test_lost_steps_mark_the_poses_and_stop_the_export(tmp_path, drive, capsys):
    p, pair, camera = plan(drive, cap=SMALL), tics(), FakeCamera()
    shoot = camera.shoot
    camera.shoot = lambda: (pair[1].slip(-32) if camera.count == 1 else None, shoot())[1]
    go(p, tmp_path, camera, drive, stand_tics=pair)
    check = next(r for r in tr.read_log(tmp_path) if r["event"] == "home_check")
    assert not check["ok"] and check["turn"]["off_deg"] == pytest.approx(1.44, abs=0.15) and len(check["poses"]) == 4
    assert [r["angle_check"] for r in lines(tmp_path)] == ["suspect"] * 4
    with pytest.raises(ValueError, match="4 of 4 images are suspect"):
        sr.export(tmp_path)
    assert (sr.export(tmp_path, suspect=True) / "images.txt").read_text().count(".JPG") == 4


def test_end_check_covers_a_resumed_run_only_without_a_homing_in_between(tmp_path, drive):
    for folder, home, want in (("a", False, ["ok"] * 4), ("b", True, ["not done"] * 2 + ["ok"] * 2)):
        folder, pair = tmp_path / folder, tics()
        folder.mkdir()
        p = plan(drive, cap=SMALL)
        with pytest.raises(tr.CameraError):
            go(p, folder, FakeCamera(fail=3), drive, stand_tics=pair)
        go(p, folder, FakeCamera(), drive, stand_tics=pair, home=home)
        assert [r["angle_check"] for r in lines(folder)] == want
        assert any(r["event"] == "reference_lost" for r in tr.read_log(folder)) == home


def test_stop_request_leaves_the_rail_and_the_motors_where_they_are(drive, tmp_path, monkeypatch):
    """Ctrl-C returns the rail (tile_run and splat_run); STOP from the remote control must not move anything."""
    rail, moves = FakeRail(), []
    p = plan(drive, "stack", cap=SMALL)
    move, sent = rail.move_to, []

    async def move_to(pulses, settle=0):
        moves.append(pulses)
        await move(pulses, settle)

    async def send(data):
        sent.append((data, len(moves)))

    rail.move_to, rail._send = move_to, send

    class Stopping(FakeCamera):
        def shoot(self):
            if self.count == 3:
                monkeypatch.setattr(xy, "halted", True)
                raise asyncio.CancelledError
            return super().shoot()

    with pytest.raises(asyncio.CancelledError):
        go(p, tmp_path, Stopping(), drive, rail)
    assert sent == [(tr.message(tr.STOP), len(moves))]  # the last thing the rail hears
    end = tr.read_log(tmp_path)[-1]
    assert end["event"] == "stopped" and end["rail_at_start"] is False and end["rail_um"] is not None


def test_run_waits_while_paused(drive, tmp_path, monkeypatch):
    pause = tmp_path / "pause"
    pause.touch()
    monkeypatch.setenv("RIG_PAUSE", str(pause))
    camera = FakeCamera()

    async def work():
        waiting = asyncio.create_task(xy.pause_point(lambda m: None))
        await asyncio.sleep(0.3)
        assert not waiting.done()
        pause.unlink()
        await asyncio.wait_for(waiting, 1)

    asyncio.run(work())
    go(plan(drive, cap=SMALL), tmp_path, camera, drive)
    assert camera.count == 4
