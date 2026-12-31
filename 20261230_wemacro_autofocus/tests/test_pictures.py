"""Copies on the Pi, fetching and clearing. Simulated camera, real camera program, real server and client, localhost."""

import asyncio
import contextlib
import hashlib
import http.server
import json
import pathlib
import socket
import sys
import threading
import time

import pytest
from simulators import ShootingCamera
from test_camera_link import start, wait
from test_rig_server import AREA, TOKEN, ended, pictures, serving, state, until
from test_tile_run import go, plan

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "scripts"))
import camera_link as cl
import pictures as pc
import rig
import rig_server as rs
import tile_run as tr

RUN = "tile_run_2026-12-30_120000"
quiet = {"show": lambda text: None}


@pytest.fixture
def camera(tmp_path, monkeypatch):
    """The real camera program on a simulated camera, and the run's camera object copying to a run folder."""
    monkeypatch.setattr(cl, "IDLE_S", 0.02)
    sim = ShootingCamera(expose=lambda name: name.encode() * 200_000)  # 2.4 MB, three parts
    (tmp_path / "program").mkdir()
    state, _ = start(sim, tmp_path / "program")
    state.live_until = 0
    server = cl.serve(state, 0)
    assert server.server_address[0] == "127.0.0.1"
    wait(lambda: state.shutter_settings.get("verdict", "").startswith("ready"))
    camera = tr.Camera(f"http://127.0.0.1:{server.server_port}")
    camera.folder, camera.sim, camera.state = tmp_path / "outputs" / RUN, sim, state
    camera.folder.mkdir(parents=True)
    yield camera
    server.shutdown()


def shots(camera, count, log=lambda m: None):
    camera.allow(count)
    return [asyncio.run(tr.take(camera, log)) for _ in range(count)]


def test_copies_are_complete_and_a_failed_one_is_copied_later_without_a_new_picture(camera):
    sim, folder, said = camera.sim, camera.folder, []
    sim.bad_reads = {5}  # second picture, second part
    p = plan(area=(1, 1), below=3, above=3)
    camera.folder = folder
    go(p, folder, camera)
    assert len(sim.pressed) == p["frames"] == 3
    known = pc.read(folder)
    assert [e["state"] for e in known.values()] == ["copied", "missing", "copied"]
    assert not (folder / "IMG_0002.JPG").exists() and not list(folder.glob("*.part"))
    assert [r["file"] for r in tr.read_log(folder) if r["event"] == "picture"] == [f"IMG_000{n}.JPG" for n in (1, 2, 3)]
    assert pc.copy_missing(camera, folder, said.append) == [] and "1 of 1 missing pictures copied" in said
    for n in (1, 2, 3):
        name = f"IMG_{n:04d}.JPG"
        assert (folder / name).read_bytes() == sim.files[n]
        assert pc.read(folder)[name]["sha256"] == hashlib.sha256(sim.files[n]).hexdigest()
    assert len(sim.pressed) == 3 and not {0x100B, 0x100F, 0x1015} & set(sim.calls)  # delete, format, never sent


def test_later_copy_refuses_another_file_under_the_same_handle(camera):
    sim, said = camera.sim, []
    sim.bad_reads = {1}
    shots(camera, 1)
    sim.names[1] = "IMG_9999.JPG"
    assert pc.copy_missing(camera, camera.folder, said.append) == ["IMG_0001.JPG"]
    assert "IMG_9999.JPG in its place" in said[0] and "only on the camera's card" in said[-1]
    del sim.files[1]
    assert pc.copy_missing(camera, camera.folder, said.append) == ["IMG_0001.JPG"]


def test_full_disk_during_a_copy_keeps_the_run_going(camera, monkeypatch):
    replace, said = pc.os.replace, []
    monkeypatch.setattr(pc.os, "replace", lambda *a: (_ for _ in ()).throw(OSError(28, "No space left on device")))
    assert shots(camera, 1, said.append) == ["IMG_0001.JPG"]
    assert "No space left" in said[0] and not list(camera.folder.glob("IMG*"))
    monkeypatch.setattr(pc.os, "replace", replace)
    assert pc.copy_missing(camera, camera.folder, said.append) == []


def test_wrong_format_and_repeated_names_stop(camera):
    camera.kind = "raw"
    with pytest.raises(RuntimeError, match="planned for RAW"):
        shots(camera, 1)
    camera.kind = "jpeg"
    pc.note(camera.folder, "IMG_0002.JPG", "cleared")
    with pytest.raises(RuntimeError, match="numbering again"):
        shots(camera, 1)


def test_refuses_a_run_that_does_not_fit(tmp_path, monkeypatch):
    monkeypatch.setattr(pc, "settings", lambda: {"jpeg_mb": 10, "raw_mb": 30, "margin": 1.5, "reserve_gb": 4})
    monkeypatch.setattr(pc, "free_gb", lambda folder: 19.5)
    pc.check_space(tmp_path, 1000, "jpeg")  # 15 GB and 4 in reserve
    for count, kind in ((1100, "jpeg"), (400, "raw")):
        with pytest.raises(ValueError, match="have to stay free"):
            pc.check_space(tmp_path, count, kind)
    with pytest.raises(SystemExit, match="Refused"):
        tr.prepare_copies(tr.Camera(""), tmp_path, "raw", 400)


def test_run_waits_while_storage_is_low(tmp_path, monkeypatch):
    free, said = [3.0], []
    monkeypatch.setattr(pc, "free_gb", lambda folder: free[0])

    async def work():
        waiting = asyncio.create_task(pc.space_point(tmp_path, said.append, 0.02))
        await asyncio.sleep(0.1)
        assert not waiting.done() and "storage low" in said[0]
        free[0] = 10
        await asyncio.wait_for(waiting, 1)

    asyncio.run(work())
    assert "continuing" in said[1]


@contextlib.contextmanager
def store_server(outputs, tmp_path, mb_s=1.0, wrap=lambda h: h):
    r = rs.Rig(tmp_path / "logs", {}, 1)
    made = wrap(rs.handler(r, TOKEN, rs.Store(outputs, mb_s)))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), made)
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    try:
        yield rig.Client(f"127.0.0.1:{server.server_port}", TOKEN, wait=0.05), r
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def pi(tmp_path):
    """A finished run on the Pi: three pictures, a log and the COLMAP folder."""
    folder = tmp_path / "pi" / RUN
    (folder / "sparse" / "0").mkdir(parents=True)
    (folder / "sparse" / "0" / "images.txt").write_text("x")
    (folder / "progress.jsonl").write_text('{"event": "started"}\n')
    for n in (1, 2, 3):
        data = bytes([n]) * 700_000
        (folder / f"IMG_{n}.JPG").write_bytes(data)
        pc.note(folder, f"IMG_{n}.JPG", "copied", size=len(data), sha256=hashlib.sha256(data).hexdigest())
    return folder


def same(a, b):
    return all((b / p.relative_to(a)).read_bytes() == p.read_bytes() for p in a.rglob("*") if p.is_file())


def test_fetch_goes_on_after_dropouts(pi, tmp_path):
    asked, cuts, mac = [], [3], tmp_path / "mac"

    class Cutting:
        """Socket file that breaks the connection after 300 kB, three times."""

        def __init__(self, handler):
            self.handler, self.out, self.sent = handler, handler.wfile, 0

        def write(self, data):
            self.out.write(data)
            self.sent += len(data)
            if self.sent > 300_000 and cuts[0]:
                cuts[0] -= 1
                self.handler.connection.shutdown(socket.SHUT_RDWR)
                raise BrokenPipeError

        def flush(self):
            self.out.flush()

    def wrap(base):
        class H(base):
            def send_file(self, q):
                asked.append((q["name"], int(q["from"])))
                self.wfile = Cutting(self)
                with contextlib.suppress(BrokenPipeError):
                    super().send_file(q)

        return H

    with store_server(pi.parent, tmp_path, wrap=wrap) as (client, _):
        assert client.fetch(RUN, mac, **quiet)
        assert cuts == [0] and any(start > 0 for _, start in asked)
        assert same(pi, mac / RUN) and not list(mac.rglob("*.part"))
        asked.clear()
        assert client.fetch(RUN, mac, **quiet)
        assert not any("IMG" in name for name, _ in asked)  # pictures once, logs again


def test_fetch_stopped_halfway_goes_on_with_the_next_command(pi, tmp_path):
    mac = tmp_path / "mac"
    (mac / RUN).mkdir(parents=True)
    (mac / RUN / "IMG_1.JPG.part").write_bytes(bytes([1]) * 500_000)
    with store_server(pi.parent, tmp_path) as (client, _):
        sent, stream = [], client.stream
        client.stream = lambda run, name, start, out: sent.append((name, start)) or stream(run, name, start, out)
        assert client.fetch(RUN, mac, **quiet) and ("IMG_1.JPG", 500_000) in sent and same(pi, mac / RUN)
    with pytest.raises(rig.NoContact):  # server gone
        client.fetch(RUN, mac, patience=0.1, **quiet)


def test_corrupted_copies(pi, tmp_path):
    mac, said = tmp_path / "mac", []
    (mac / RUN).mkdir(parents=True)
    (mac / RUN / "IMG_1.JPG.part").write_bytes(b"wrong" * 1000)  # bad start: found by checksum, copied again
    (pi / "IMG_2.JPG").write_bytes(bytes(700_000))  # damaged on the Pi after it arrived
    with store_server(pi.parent, tmp_path) as (client, _):
        assert not client.fetch(RUN, mac, show=said.append)
        assert (mac / RUN / "IMG_1.JPG").read_bytes() == (pi / "IMG_1.JPG").read_bytes()
        assert not (mac / RUN / "IMG_2.JPG").exists() and any("IMG_2.JPG: checksum wrong twice" in s for s in said)
        # clear removes the two good ones and keeps the third
        assert not client.clear(RUN, mac, show=said.append) and "2 copies removed from the Pi, 1 kept" in said[-1]
        assert [p.name for p in pi.glob("IMG*")] == ["IMG_2.JPG"]


def test_clear_only_what_the_mac_has(pi, tmp_path):
    mac = tmp_path / "mac"
    with store_server(pi.parent, tmp_path) as (client, _):
        assert not client.clear(RUN, mac, **quiet) and len(list(pi.glob("IMG*"))) == 3  # nothing fetched yet
        client.fetch(RUN, mac, **quiet)
        (mac / RUN / "IMG_1.JPG").write_bytes(bytes(700_000))  # went bad on the Mac later, same size
        assert not client.clear(RUN, mac, **quiet)
        assert [p.name for p in pi.glob("IMG*")] == ["IMG_1.JPG"]
        wrong = {"IMG_1.JPG": "0" * 64, "progress.jsonl": "0" * 64, "../x": "0" * 64}
        assert client.ask("/clear", {"run": RUN, "files": wrong})["kept"] == list(wrong)
        assert (pi / "progress.jsonl").exists() and (pi / "sparse/0/images.txt").exists()
        (mac / RUN / "IMG_1.JPG").unlink()
        assert client.fetch(RUN, mac, **quiet) and client.clear(RUN, mac, **quiet)
        assert not list(pi.glob("IMG*")) and len(list((mac / RUN).glob("IMG*.JPG"))) == 3
        assert client.fetch(RUN, mac, **quiet)  # cleared and here: complete
        assert client.ask("/runs")["runs"][0]["cleared"] == 3


def test_file_requests_stay_inside_the_run(pi, tmp_path):
    (pi.parent / "secret").write_text("x")
    (pi / "link").symlink_to(pi.parent / "secret")
    with store_server(pi.parent, tmp_path) as (client, _):
        for run, name in (
            (RUN, "../secret"),
            (RUN, "link"),
            (RUN, str(pi.parent / "secret")),
            ("..", "secret"),
            (RUN, ""),
        ):
            with pytest.raises(SystemExit, match="Refused"):
                client.stream(run, name, 0, None)
        stranger = rig.Client(client.base.removeprefix("http://"), "wrong")
        with pytest.raises(SystemExit, match="wrong token"):
            stranger.stream(RUN, "IMG_1.JPG", 0, None)
        for call in (lambda: stranger.ask("/runs"), lambda: stranger.ask("/clear", {"run": RUN, "files": {}})):
            with pytest.raises(SystemExit, match="wrong token"):
                call()


def test_fetch_during_a_run_is_slow_and_leaves_the_run_alone(tmp_path, monkeypatch):
    """Complete run with copies on the simulated rig; the motors would stop by themselves after 1 s without a word."""
    monkeypatch.setenv("RIG_TEST", str(tmp_path))
    big = tmp_path / "outputs" / RUN
    big.mkdir(parents=True)
    data = bytes(50_000_000)
    (big / "IMG_1.JPG").write_bytes(data)
    pc.note(big, "IMG_1.JPG", "copied", size=len(data), sha256=hashlib.sha256(data).hexdigest())
    store = rs.Store(tmp_path / "outputs", 2.0)
    monkeypatch.setattr(rs, "Store", lambda: store)
    with serving(tmp_path) as (_r, client):
        client.start("tile_run", [*AREA, "--download"])
        until(lambda: pictures(tmp_path))
        begin = time.monotonic()
        fetching = threading.Thread(target=lambda: client.fetch(RUN, tmp_path / "mac", **quiet))
        fetching.start()
        part = tmp_path / "mac" / RUN / "IMG_1.JPG.part"
        time.sleep(1.5)
        assert state(client) == "running" and 0 < part.stat().st_size < 2e6 * (time.monotonic() - begin) + 5e5
        assert ended(client) == "done"
        fetching.join(20)  # the rest at full speed
        assert (tmp_path / "mac" / RUN / "IMG_1.JPG").read_bytes() == data
        run = next(r["run"] for r in client.ask("/runs")["runs"] if r["run"] != RUN)
        assert client.fetch(run, tmp_path / "mac", **quiet)
        copied = tmp_path / "mac" / run
        assert len(list(copied.glob("IMG*.JPG"))) == 9 and "tiles" in (copied / "run.log").read_text()
        assert json.loads((copied / "plan.json").read_text())["download"] == "jpeg"


def test_autofocus_stop_halts_the_rail_first(monkeypatch):
    import focus_remote as fr

    events = []

    async def move_to(self, target, settle=0.3):
        events.append("move")
        await asyncio.sleep(5)

    async def send(self, data):
        events.append("stop" if data == tr.message(tr.STOP) else "other")

    monkeypatch.setattr(fr.af.Rail, "move_to", move_to)
    monkeypatch.setattr(fr.af.Rail, "_send", send)

    async def work():
        rail = fr.HaltingRail(900, lambda m: None)
        task = asyncio.create_task(rail.move_to(100))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(work())
    assert events == ["move", "stop"] and issubclass(fr.HaltingRail, fr.af.Rail)
    assert rs.COMMANDS["autofocus"][1].endswith("focus_remote.py") and rs.COMMANDS["recopy"][1].endswith("pictures.py")


def test_commands_as_typed(pi, tmp_path, monkeypatch, capsys):
    mac = tmp_path / "mac"
    monkeypatch.setattr(rig.Client.fetch, "__defaults__", (mac, 5, print))
    monkeypatch.setattr(rig.Client.clear, "__defaults__", (mac, print))
    with store_server(pi.parent, tmp_path) as (client, _):
        monkeypatch.setattr(rig, "settings", lambda: (client.base.removeprefix("http://"), TOKEN))

        def typed(*words):
            monkeypatch.setattr(sys, "argv", ["rig.py", *words])
            rig.main()
            return capsys.readouterr().out

        assert f"{RUN}: 0.00 GB; pictures: 3 copied, 0 missing, 0 cleared" in typed("runs")
        with pytest.raises(SystemExit):
            typed("clear", RUN)
        typed("fetch", f"outputs/{RUN}/")
        assert "3 copies removed from the Pi, 0 kept" in typed("clear", RUN)
        monkeypatch.setattr(rs, "CAMERA", "http://127.0.0.1:1")
        with pytest.raises(SystemExit, match="camera program not running"):
            typed("camera")
        with pytest.raises(SystemExit, match="no run called"):
            typed("fetch", "tile_run_x")
        with pytest.raises(SystemExit, match="Control the rig"):
            typed("clear")
