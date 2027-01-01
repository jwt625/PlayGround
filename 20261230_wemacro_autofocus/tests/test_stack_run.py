"""One focus stack against the simulated camera and rail: pictures, copies, keep-awake, stop and resume."""

import asyncio
import hashlib
import json

import camera_link as cl
import pytest
import shutter as sh
import stack_run as sr
from simulators import added
from test_autofocus import FakeRail
from test_shutter import rig  # noqa: F401


class FarRail(FakeRail):
    @property
    def pos(self):
        return round(self.cmd * 6.4)

    async def move_to(self, pulses, settle=0):
        self.cmd = self.real = pulses / 6.4


def plan(folder, n=4):
    p = {"positions_um": sr.positions(-1500, -1500 + 200 * (n - 1), 200), "settle_s": 0, "limit_um": 3000}
    (folder / "plan.json").write_text(json.dumps(p))
    return p


def both_formats(cam):
    """RAW first, JPEG of the same picture in the next event poll."""
    late = []

    def save():
        n = len(cam.files) // 2 + 1
        for k, (kind, size) in enumerate(((".CR2", 300_000), (".JPG", 90_000))):
            handle, name = 10 * n + k, f"IMG_{n:04d}{kind}"
            cam.files[handle], cam.names[handle] = bytes([n, k]) * (size // 2), name
            (late if k else cam.queue).append(added(handle, name, size))

    events = type(cam).events

    def slow_events():
        out = events(cam)
        if not cam.queue and late and b".CR2" not in out:
            cam.queue.append(late.pop(0))
        return out

    cam.save, cam.events = save, slow_events


def test_positions():
    p = sr.positions(-10700, 4700, 200)
    assert len(p) == 78 and p[0] == -10700 and p[-1] == 4700


def test_stack_copies_raw_and_jpeg_and_keeps_awake(rig, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(cl, "AWAKE_EVERY_S", 0.1)
    r, rail, log = rig(allow=None), FarRail(), []
    both_formats(r.cam)
    camera = sr.StackCamera(f"http://127.0.0.1:{r.server.server_port}")
    assert cl.KEEP_AWAKE not in r.cam.calls  # silent unless asked for
    asyncio.run(sr.take_stack(plan(tmp_path), tmp_path, rail, camera, log.append))
    assert len(r.cam.pressed) == 4 and rail.cmd == -1500 and r.state.shutter.left == 0
    assert r.cam.calls.count(cl.KEEP_AWAKE) > 4
    assert sr.copy_all(camera, tmp_path, log.append) == []
    for handle, name in r.cam.names.items():
        assert (tmp_path / name).read_bytes() == r.cam.files[handle]
        assert sr.pictures.read(tmp_path)[name]["sha256"] == hashlib.sha256(r.cam.files[handle]).hexdigest()
    assert len(r.cam.names) == 8 and r.state.awake_until < sr.time.time() + 1
    asyncio.run(sr.take_stack(plan(tmp_path), tmp_path, rail, camera, log.append))  # nothing left to do
    assert len(r.cam.pressed) == 4


def test_stops_at_first_failure_and_resumes(rig, tmp_path):  # noqa: F811
    r, rail = rig(allow=None), FarRail()
    camera = sr.StackCamera(f"http://127.0.0.1:{r.server.server_port}")
    normal = r.cam.other
    r.cam.other = lambda code, p: (0xA005, None) if code == sh.PRESS and len(r.cam.files) == 2 else normal(code, p)
    with pytest.raises(sr.CameraError):
        asyncio.run(sr.take_stack(plan(tmp_path), tmp_path, rail, camera, lambda m: None))
    assert len(r.cam.files) == 2 and rail.cmd == -1300 and r.state.shutter.left == 0
    r.cam.other = normal
    asyncio.run(sr.take_stack(plan(tmp_path), tmp_path, rail, camera, lambda m: None))
    assert len(r.cam.files) == 4
    assert [x["um"] for x in sr.read_log(tmp_path) if x["event"] == "picture"] == [-900, -1100, -1300, -1500]


def test_starts_at_the_end_nearest_to_the_rail(rig, tmp_path):  # noqa: F811
    r, rail, moves = rig(allow=None), FarRail(), []
    rail.cmd = rail.real = 500
    go = rail.move_to

    async def move_to(pulses, settle=0):
        moves.append(pulses / 6.4)
        await go(pulses, settle)

    rail.move_to = move_to
    camera = sr.StackCamera(f"http://127.0.0.1:{r.server.server_port}")
    asyncio.run(sr.take_stack(plan(tmp_path), tmp_path, rail, camera, lambda m: None))
    assert moves == [-660, -900, -1100, -1300, -1500]


def test_next_run_goes_on_from_where_the_rail_stopped(tmp_path, monkeypatch):
    import rail

    monkeypatch.setattr(rail, "POSITION", tmp_path / "logs" / "p.json")
    sent = []

    class Client:
        def __init__(self, *a, **k): ...
        async def connect(self): ...
        async def disconnect(self): ...

        async def start_notify(self, _, heard):
            self.heard = heard

        async def write_gatt_char(self, _, data, response):
            if data[2] in (rail.FORWARD, rail.BACK):
                sent.append(int.from_bytes(data[7:10], "big") * (1 if data[2] == rail.FORWARD else -1))
                self.heard(None, bytes.fromhex("5aa5f5"))

    async def find(*a, **k):
        return "device"

    monkeypatch.setattr(rail, "BleakClient", Client)
    monkeypatch.setattr(rail.BleakScanner, "find_device_by_filter", find)

    async def run(target, go_on):
        async with rail.Rail(3000, lambda m: None, go_on) as r:
            await r.move_to(target, 0)

    asyncio.run(run(6400, True))
    asyncio.run(run(-640, True))  # a second run, back from there
    assert sent == [6400, -7040] and rail.last_position() == -640
    asyncio.run(run(100, False))  # a run that counts from where it starts
    assert sent[-1] == 100 and rail.last_position() == -540
    rail.save_position(0, moving=True)
    with pytest.raises(RuntimeError):
        rail.last_position()


def test_check_picture_counts_as_part_of_the_stack(rig, tmp_path):  # noqa: F811
    r, rail = rig(allow=None), FarRail()
    camera = sr.StackCamera(f"http://127.0.0.1:{r.server.server_port}")
    asyncio.run(sr.take_stack(plan(tmp_path), tmp_path, rail, camera, lambda m: None, first=-1000))
    assert len(r.cam.files) == 1
    asyncio.run(sr.take_stack(plan(tmp_path), tmp_path, rail, camera, lambda m: None))
    assert len(r.cam.files) == 4
    assert sorted(x["um"] for x in sr.read_log(tmp_path) if x["event"] == "picture") == plan(tmp_path)["positions_um"]
