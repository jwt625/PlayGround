"""Remote control with simulated motors, camera and rail: real server, real client, real processes, localhost only.

Started with a program name (stage, tile_run) this file is that program on simulated devices, as the server runs it."""

import asyncio
import contextlib
import http.server
import json
import os
import pathlib
import signal
import socket
import subprocess
import sys
import threading
import time
import types

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "scripts"))
import rig
import rig_server as rs

TOKEN = "t" * 43
AREA = ["--area", "5", "1", "--start", "12", "12", "--below", "0", "--above", "6"]  # 3 tiles, 3 pictures each


def simulated_program(name, args):
    import stage as xy
    import tile_run as tr
    from simulators import SimTic
    from test_tile_run import ListCamera

    folder = pathlib.Path(os.environ["RIG_TEST"])

    class SlowTic(SimTic):
        """Homed; the position survives the process, and every step and halt is written down with its time."""

        def __init__(self, serial_number):
            self.trace = folder / f"motor_{serial_number}.txt"
            super().__init__(at=position(self.trace) or 9600, stride=1500)
            self.uncertain, self.step_mode = False, 3

        def note(self, what):
            with self.trace.open("a") as f:
                f.write(f"{time.time()} {what}\n")

        def halt_and_hold(self):
            super().halt_and_hold()
            self.note("halt")

        def _drive(self, goal, stride):
            before = self.motor
            super()._drive(goal, stride)
            if self.motor != before:
                self.note(self.motor)

    class SimRail:
        def __init__(self, *_):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

        async def slow(self):
            pass

        async def _send(self, data):
            self.note("stop")

        async def move_to(self, pulses, settle=0):
            self.note(pulses)
            await asyncio.sleep(0.03)

        def note(self, what):
            with (folder / "rail.txt").open("a") as f:
                f.write(f"{time.time()} {what}\n")

    class SlowCamera(ListCamera):
        def __init__(self, url):
            super().__init__()

        def shoot(self):
            time.sleep(float(os.environ.get("RIG_TEST_SHOT", "0.05")))
            return super().shoot()

    load = xy.load
    values = {"serial_x": "x", "serial_y": "y", "settle_s": 0}
    xy.load = lambda section: load(section) | (values if section == "stage" else {})
    xy.LOCK, tr.ROOT, tr.Rail, tr.Camera = folder / "motors.lock", folder, SimRail, SlowCamera
    sys.modules["ticlib"] = types.SimpleNamespace(TicUSB=SlowTic)
    sys.argv = [name, *args]
    xy.run_command({"stage": xy.main, "tile_run": tr.main}[name])


def position(trace):
    steps = [line.split()[1] for line in trace.read_text().splitlines()] if trace.exists() else []
    steps = [s for s in steps if s != "halt"]
    return int(steps[-1]) if steps else None


def last_step(folder):
    """Time of the last motor step."""
    lines = [line.split() for p in folder.glob("motor_*.txt") for line in p.read_text().splitlines()]
    return max(float(at) for at, what in lines if what != "halt")


COMMANDS = {name: [sys.executable, __file__, name] for name in ("stage", "tile_run")}


@contextlib.contextmanager
def serving(folder, grace=5):
    r = rs.Rig(folder, COMMANDS, grace)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), rs.handler(r, TOKEN))
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    try:
        yield r, rig.Client(f"127.0.0.1:{server.server_port}", TOKEN, wait=0.1)
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def rigs(tmp_path, monkeypatch):
    monkeypatch.setenv("RIG_TEST", str(tmp_path))
    with serving(tmp_path) as (r, client):
        yield tmp_path, r, client
        if r.stop("end of test"):
            r.proc.wait(10)


def until(test, seconds=15):
    end = time.monotonic() + seconds
    while not (found := test()):
        assert time.monotonic() < end, "took too long"
        time.sleep(0.02)
    return found


def moving(folder):
    return (folder / "motor_x.txt").exists()


def state(client):
    return client.ask("/status")["job"]["state"]


def ended(client):
    return until(lambda: (s := state(client)) in rig.ENDED and s)


def pictures(folder):
    logs = list((folder / "outputs").glob("*/progress.jsonl"))
    return [e for p in logs for e in map(json.loads, p.read_text().splitlines()) if e["event"] == "picture"]


def test_move_finishes_when_the_client_vanishes_and_a_repeated_start_does_not_move_again(rigs):
    folder, _r, client = rigs
    body = json.dumps({"id": "a" * 32, "name": "stage", "args": ["goto", "3", "3"]}).encode()
    host, port = client.base.removeprefix("http://").split(":")
    with socket.create_connection((host, int(port))) as s:  # sends the command and drops out before the answer
        head = f"POST /start HTTP/1.0\r\nAuthorization: Bearer {TOKEN}\r\nContent-Length: {len(body)}\r\n\r\n"
        s.sendall(head.encode() + body)
    until(lambda: moving(folder))
    again = client.ask("/start", json.loads(body))
    assert again["id"] == "a" * 32 and again["state"] == "running"
    assert ended(client) == "done"
    assert "stage at 3.0000, 3.0000 mm" in client.ask("/log?job=" + "a" * 32)["text"]
    assert client.ask("/start", json.loads(body))["state"] == "done" and len(list(folder.glob("rig_*_stage.log"))) == 1


def test_run_goes_on_through_a_dropout(rigs, monkeypatch):
    folder, _r, client = rigs
    job = client.start("tile_run", AREA)
    until(lambda: pictures(folder))
    real, seen = rig.OPEN, []

    def cut(*a, **k):
        raise OSError("no route")

    monkeypatch.setattr(rig, "OPEN", cut)
    with pytest.raises(rig.NoContact):
        client.ask("/status", tries=2)
    viewer = threading.Thread(target=lambda: seen.append(client.follow(job["id"], seen.append)))
    viewer.start()
    count = len(pictures(folder))
    until(lambda: len(pictures(folder)) > count + 1)
    monkeypatch.setattr(rig, "OPEN", real)
    viewer.join(20)
    assert seen[-1]["state"] == "done" and any("no contact" in str(s) for s in seen) and "contact again" in seen
    assert len(pictures(folder)) == 9 and client.ask("/status")["progress"] == [3, 3]


def test_two_clients_one_controller_and_stop_from_either(rigs):
    folder, _r, client = rigs
    other = rig.Client(client.base.removeprefix("http://"), TOKEN)
    client.start("stage", ["goto", "12", "12"])
    until(lambda: moving(folder))
    with pytest.raises(SystemExit, match="busy with stage"):
        other.start("stage", ["goto", "3", "3"])
    # a program started by hand on the Pi is refused by the lock in stage.connect
    by_hand = subprocess.run(
        [*COMMANDS["stage"], "goto", "3", "3"], check=False, capture_output=True, text=True, timeout=20
    )
    assert by_hand.returncode and "Another program is using the motors" in by_hand.stderr
    sent = time.time()
    assert other.stop() and state(client) == "stopped"
    assert last_step(folder) - sent < 0.5
    assert "halt" in (folder / "motor_x.txt").read_text() and "halt" in (folder / "motor_y.txt").read_text()


def test_starting_at_the_same_moment_gives_one_job(rigs):
    _folder, _r, client = rigs
    answers = []

    def go():
        try:
            answers.append(client.start("stage", ["goto", "4", "4"])["state"])
        except SystemExit as e:
            answers.append(str(e))

    threads = [threading.Thread(target=go) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert answers.count("running") == 1 and sum("busy" in a for a in answers) == 3


def test_stop_during_a_run_halts_everything_and_the_rail_stays(rigs):
    folder, _r, client = rigs
    client.start("tile_run", AREA)
    until(lambda: len(pictures(folder)) >= 4)  # second tile
    assert client.stop() and state(client) == "stopped"
    rail = [line.split()[1] for line in (folder / "rail.txt").read_text().splitlines()]
    assert rail[-1] == "stop" and rail.count("stop") == 1  # and no move back to the start after it
    log = next((folder / "outputs").glob("*/progress.jsonl"))
    end = json.loads(log.read_text().splitlines()[-1])
    assert end["event"] == "stopped" and not end["rail_at_start"]
    count = len(pictures(folder))
    # resuming needs a word that the rail is back, then does only the missing tiles
    run = str(log.parent)
    client.start("tile_run", ["--resume", run])
    assert ended(client) == "failed" and len(pictures(folder)) == count
    client.start("tile_run", ["--resume", run, "--rail-at-start"])
    assert ended(client) == "done" and "1 tiles done before, 2 to do" in client.ask("/log")["text"]


def test_a_program_that_hangs_is_killed(rigs, monkeypatch):
    folder, r, client = rigs
    monkeypatch.setenv("RIG_TEST_SHOT", "30")
    r.grace = 0.5
    client.start("tile_run", AREA)
    until(lambda: (folder / "rail.txt").exists() and "tile_run" in r.job["name"] and r.motor_user())
    time.sleep(0.5)  # inside the first picture
    assert client.stop(8) and r.job["exit_code"] == -signal.SIGKILL


def test_pause_between_tiles(rigs):
    folder, _r, client = rigs
    client.start("stage", ["goto", "3", "3"])
    with pytest.raises(SystemExit, match="only a tile_run"):
        client.ask("/pause", post=True)
    ended(client)
    client.start("tile_run", AREA)
    until(lambda: pictures(folder))
    client.ask("/pause", post=True)
    until(lambda: any(line.endswith(" paused") for line in client.ask("/status")["last_lines"]))
    count = len(pictures(folder))
    assert count % 3 == 0 and client.ask("/status")["pause_requested"]
    time.sleep(1.3)  # longer than the controllers wait before they stop by themselves
    assert len(pictures(folder)) == count and state(client) == "running"
    client.ask("/resume", post=True)
    assert ended(client) == "done" and len(pictures(folder)) == 9


def test_refusals(rigs, tmp_path):
    folder, _r, client = rigs
    address = client.base.removeprefix("http://")
    for token in ("", "wrong", TOKEN[:-1]):
        for path, post in (("/status", False), ("/stop", True), ("/log", False)):
            with pytest.raises(SystemExit, match="wrong token"):
                rig.Client(address, token).ask(path, post=post)
        with pytest.raises(SystemExit, match="wrong token"):
            rig.Client(address, token).start("stage", ["goto", "3", "3"])
    good = {"id": "b" * 32, "name": "stage", "args": []}
    for bad in ({"id": "x"}, {"name": "rail"}, {"name": "../stage"}, {"args": "goto"}, {"args": [3]}, {"args": ["\0"]}):
        with pytest.raises(SystemExit, match="bad request"):
            client.ask("/start", good | bad)
    assert client.ask("/status")["job"] is None and not list(folder.glob("rig_*"))


def test_only_private_addresses():
    class Fake(rs.handler(None, TOKEN)):
        def __init__(self, address):
            self.client_address, self.headers, self.codes = (address, 1), {"Authorization": f"Bearer {TOKEN}"}, []

        def answer(self, code, value):
            self.codes.append(code)

    for address, fine in (("192.0.2.1", True), ("10.0.0.5", True), ("8.8.8.8", False), ("100.64.0.1", False)):
        h = Fake(address)
        assert h.allowed() is fine and h.codes == ([] if fine else [403])


def test_token_file(tmp_path):
    path = tmp_path / "new" / "token"
    with pytest.raises(SystemExit, match="No token"):
        rs.read_token(path)
    rs.new_token(path)
    assert len(rs.read_token(path)) >= 32 and path.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        rs.new_token(path)
    path.chmod(0o644)
    with pytest.raises(SystemExit, match="read by others"):
        rs.read_token(path)
    path.chmod(0o600)
    path.write_text("short")
    with pytest.raises(SystemExit, match="too short"):
        rs.read_token(path)


def test_restart_starts_nothing_and_stop_still_reaches_the_program(tmp_path, monkeypatch):
    """The server dies hard in a run and leaves the program behind (systemd would end it too)."""
    monkeypatch.setenv("RIG_TEST", str(tmp_path))
    with serving(tmp_path) as (first, client):
        client.start("tile_run", AREA)
        until(lambda: pictures(tmp_path))
    with serving(tmp_path) as (second, client):
        s = client.ask("/status")
        assert s["job"]["state"] == "interrupted" and s["motors_in_use"]
        with pytest.raises(SystemExit, match="not started by this server"):
            client.start("stage", ["goto", "3", "3"])
        assert client.stop()
        first.proc.wait(10)
        count = len(pictures(tmp_path))
        assert count < 9 and not second.running()
        assert client.start("stage", ["goto", "3", "3"])["state"] == "running" and ended(client) == "done"


def test_server_program_ends_its_job_when_it_is_stopped(tmp_path, monkeypatch):
    monkeypatch.setenv("RIG_TEST", str(tmp_path))
    monkeypatch.setenv("RIG_HOME", str(tmp_path / "home"))
    rs.new_token(rs.token_path())
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    # the real main(), with the simulated programs, a folder of its own and a free port
    code = (
        f"import sys, pathlib; sys.path[:0] = {sys.path[:3]!r}\n"
        "import rig_server as rs, test_rig_server as t\n"
        f"Rig, load = rs.Rig, rs.yaml.safe_load\n"
        f"rs.Rig = lambda grace: Rig(pathlib.Path({str(tmp_path)!r}), t.COMMANDS, grace)\n"
        f"rs.yaml = type('Y', (), dict(safe_load=lambda text: dict(server=dict(load(text)['server'], port=dict(v={port})))))\n"
        "sys.argv = ['rig_server', '--listen', '127.0.0.1']; rs.main()\n"
    )
    server = subprocess.Popen([sys.executable, "-c", code])
    try:
        client = rig.Client(f"127.0.0.1:{port}", rs.read_token(rs.token_path()), wait=0.2)
        client.ask("/status", tries=40)
        client.start("stage", ["goto", "12", "12"])
        until(lambda: moving(tmp_path))
        server.send_signal(signal.SIGTERM)
        assert server.wait(15) == 0
    finally:
        server.poll() is None and server.kill()
    assert "halt" in (tmp_path / "motor_x.txt").read_text()
    assert rs.Rig(tmp_path, COMMANDS).job["state"] in ("stopped", "interrupted") and not rs.Rig(tmp_path).motor_user()


def test_client_says_when_stop_is_not_confirmed(capsys):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))  # nobody listens
        client = rig.Client(f"127.0.0.1:{s.getsockname()[1]}", TOKEN, wait=0.05)
        stop = client.stop
        client.stop = lambda: stop(0.5)
        with pytest.raises(SystemExit, match="NOT CONFIRMED"):
            rig.send_stop(client)
    assert "switch off the motor supply" in capsys.readouterr().out


def test_commands_as_typed(rigs, monkeypatch, capsys):
    folder, _r, client = rigs
    home = folder / "home"
    home.mkdir()
    (home / "address").write_text(client.base.removeprefix("http://") + "\n")
    (home / "token").write_text(TOKEN + "\n")
    monkeypatch.setenv("RIG_HOME", str(home))

    def typed(*words):
        monkeypatch.setattr(sys, "argv", ["rig.py", *words])
        rig.main()
        return capsys.readouterr().out

    assert "nothing run yet" in typed("status")
    assert "stage at 3.0000, 3.0000 mm" in typed("stage", "goto", "3", "3")
    assert "X: 3.0000 mm, homed True" in typed("stage", "status")
    with pytest.raises(SystemExit, match="stage: failed"):
        typed("stage", "goto", "30", "3")
    assert "outside" in capsys.readouterr().out
    assert "started on the Pi" in typed("tile_run", *AREA)
    assert "tile_r00_c02 done, 3 of 3" in typed("log", "--follow") and "progress: 3 of 3" in typed("status")
    assert typed("stop").endswith("stopped\n")

    # Ctrl-C while a hand move is shown stops it
    follow = rig.Client.follow

    def interrupted(self, ident):
        until(lambda: self.ask("/status")["motors_in_use"])
        raise KeyboardInterrupt

    monkeypatch.setattr(rig.Client, "follow", interrupted)
    with pytest.raises(SystemExit):
        typed("stage", "goto", "12", "12")
    monkeypatch.setattr(rig.Client, "follow", follow)
    assert state(client) == "stopped"
    with pytest.raises(SystemExit, match="Control the rig"):
        typed("jump")


if __name__ == "__main__":
    simulated_program(sys.argv[1], sys.argv[2:])
