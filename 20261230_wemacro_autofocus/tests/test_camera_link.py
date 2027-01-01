"""camera_link against a simulated camera on this computer. Never uses the real one."""

import pathlib
import socket
import struct
import subprocess
import sys
import threading
import time

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "scripts"))
import camera_link as cl

GUID = bytes(range(16))


@pytest.fixture(scope="session")
def jpeg():
    cmd = "ffmpeg -v error -f lavfi -i testsrc=s=960x640 -frames:v 1 -f mjpeg -"
    return subprocess.run(cmd.split(), capture_output=True, check=True).stdout


class FakeCamera:
    def __init__(self, jpeg, mode):
        self.jpeg, self.mode = jpeg, mode
        self.calls, self.sets, self.pongs, self.connections, self.evf = [], {}, 0, 0, 0
        self.srv = socket.create_server(("127.0.0.1", 0))
        self.port = self.srv.getsockname()[1]
        threading.Thread(target=self.serve, daemon=True).start()

    def send(self, s, kind, body):
        raw = struct.pack("<II", 8 + len(body), kind) + body
        if self.mode == "split":
            for i in range(0, len(raw), 1001):
                s.sendall(raw[i : i + 1001])
        else:
            s.sendall(raw)

    def serve(self):
        cmd, _ = self.srv.accept()
        self.connections += 1
        kind, body = cl.Link._recv(cmd)
        assert kind == 1 and body[:16] == GUID and body[-4:] == b"\0\0\1\0"
        if self.mode == "refuse":
            self.send(cmd, 5, struct.pack("<I", 1))
            return
        self.send(cmd, 2, struct.pack("<I", 7) + bytes(16) + "EOS80D\0".encode("utf-16le") + b"\0\0\1\0")
        evt, _ = self.srv.accept()
        self.connections += 1
        assert cl.Link._recv(evt) == (3, struct.pack("<I", 7))
        self.send(evt, 4, b"")
        self.send(evt, 13, b"")
        threading.Thread(target=self.count_pongs, args=(evt,), daemon=True).start()
        threading.Thread(target=self.count_extra, daemon=True).start()
        try:
            while True:
                self.command(cmd)
        except OSError:
            pass

    def count_pongs(self, evt):
        while cl.Link._recv(evt)[0] == 14:
            self.pongs += 1

    def count_extra(self):
        while True:
            self.srv.accept()
            self.connections += 1

    def events(self):
        """More events for the next poll; see simulators.py."""
        return b""

    def other(self, code, params):
        """Response code and data for any other command; see simulators.py."""
        return cl.OK, None

    def command(self, s):
        kind, body = cl.Link._recv(s)
        assert kind == 6
        phase, code, tid = struct.unpack("<IHI", body[:10])
        assert tid == len(self.calls)
        self.calls.append(code)
        rc, data = cl.OK, None
        if self.mode == "reject":
            self.send(s, 7, struct.pack("<HI", 0x2005, tid))
            return
        if self.mode == "silent" and code == 0x9153:
            time.sleep(5)
            raise OSError
        if self.mode == "malformed" and code == 0x9153:
            self.send(s, 7, b"")
            return
        if phase == 2:
            kind, start = cl.Link._recv(s)
            assert kind == 9 and struct.unpack("<IQ", start) == (tid, 12)
            kind, end = cl.Link._recv(s)
            assert kind == 12
            size, prop, value = struct.unpack("<III", end[4:])
            assert size == 12
            self.sets[prop] = value
        elif code == 0x9116:
            data = struct.pack("<IIII", 16, 0xC189, cl.EVF_MODE, 0) + struct.pack("<IIII", 16, 0xC189, cl.EVF_OUTPUT, 1)
            data += self.events() + struct.pack("<II", 8, 0)
        elif code == 0x9153:
            self.evf += 1
            if self.mode == "drop" and self.evf > 3:
                s.shutdown(socket.SHUT_RDWR)
                raise OSError
            if self.mode == "error":
                rc = 0x2002
            elif self.evf <= 3:
                rc = (cl.BUSY, cl.NOT_READY)[self.evf % 2]
            else:
                data = struct.pack("<III", 12, 5, 0) + struct.pack("<II", 8 + len(self.jpeg), 1) + self.jpeg
        else:
            rc, data = self.other(code, struct.unpack(f"<{len(body[10:]) // 4}I", body[10:]))
        if data is not None:
            self.send(s, 9, struct.pack("<IQ", tid, len(data)))
            half = len(data) // 2
            self.send(s, 10, struct.pack("<I", tid) + data[:half])
            self.send(s, 12, struct.pack("<I", tid) + data[half:])
        self.send(s, 7, struct.pack("<HI", rc, tid))


def start(cam, tmp_path):
    state, result = cl.State(tmp_path / "test.log"), {}
    state.save_dir, state.live_until = tmp_path, time.time() + 60

    def go():
        try:
            cl.run_or_hold(cl.Link("127.0.0.1", cam.port, GUID, "test-mac", state.log), state)
        except Exception as e:
            result["error"] = e

    threading.Thread(target=go, daemon=True).start()
    return state, result


def wait(cond, seconds=8):
    end = time.time() + seconds
    while time.time() < end and not cond():
        time.sleep(0.02)
    assert cond()


@pytest.mark.parametrize("mode", ["normal", "split"])
def test_streams_and_holds(jpeg, tmp_path, mode):
    cam = FakeCamera(jpeg, mode)
    state, result = start(cam, tmp_path)
    wait(lambda: state.count > 30)
    assert state.jpeg == jpeg
    assert (tmp_path / "first.jpg").read_bytes() == jpeg
    assert state.status()["frame_size"] == [960, 640]
    assert cam.sets == {cl.EVF_MODE: 1, cl.EVF_OUTPUT: 2}
    assert cam.pongs == 1 and cam.connections == 2 and not result
    assert 0x1003 not in cam.calls  # never closes the session


def test_live_view_error_keeps_connection(jpeg, tmp_path):
    cam = FakeCamera(jpeg, "error")
    state, result = start(cam, tmp_path)
    wait(lambda: cam.evf >= 3)
    assert "0x2002" in state.last_error and cam.connections == 2 and not result
    assert 0x1003 not in cam.calls


@pytest.mark.parametrize("mode, calls", [("reject", 1), ("malformed", None)])
def test_stops_sending_but_stays_connected(jpeg, tmp_path, mode, calls):
    cam = FakeCamera(jpeg, mode)
    state, result = start(cam, tmp_path)
    wait(lambda: state.phase.startswith("holding"))
    sent = len(cam.calls)
    assert calls is None or sent == calls
    time.sleep(1.5)
    assert len(cam.calls) == sent and cam.connections == 2 and not result
    assert "Stopped sending" in (tmp_path / "test.log").read_text()


def test_refusal_is_reported_without_retry(jpeg, tmp_path):
    cam = FakeCamera(jpeg, "refuse")
    _, result = start(cam, tmp_path)
    wait(lambda: "error" in result)
    assert "refused" in str(result["error"])
    time.sleep(1)
    assert cam.connections == 1


def test_drop_is_reported_without_retry(jpeg, tmp_path):
    cam = FakeCamera(jpeg, "drop")
    _, result = start(cam, tmp_path)
    wait(lambda: "error" in result)
    assert isinstance(result["error"], OSError)
    time.sleep(1)
    assert cam.connections == 2


def test_waits_for_camera_to_leave_and_return(tmp_path):
    seen = iter(["ip"] * 5 + [None] * 2 + ["ip"] * 5 + [None] * 40 + ["ip"])

    def find():
        time.sleep(0.01)
        return next(seen)

    state = cl.State(tmp_path / "test.log")
    assert cl.wait_for_reconnect(state, find, gone_s=0.2) == "ip"
    assert next(seen, "used up") == "used up"  # did not accept the short gap


def test_silent_camera_counts_as_lost(jpeg, tmp_path, monkeypatch):
    monkeypatch.setattr(cl, "REPLY_S", 1)
    state = cl.State(tmp_path / "test.log")
    state.live_until = time.time() + 60
    begin = time.time()
    cl.connect_once(state, "127.0.0.1", FakeCamera(jpeg, "silent").port, GUID)
    assert state.phase == "disconnected" and time.time() - begin < 4


def test_returns_after_loss_and_reconnects(jpeg, tmp_path):
    state = cl.State(tmp_path / "test.log")
    state.save_dir, state.live_until = tmp_path, time.time() + 60
    cl.connect_once(state, "127.0.0.1", FakeCamera(jpeg, "drop").port, GUID)
    assert state.phase == "disconnected"
    cam = FakeCamera(jpeg, "normal")
    threading.Thread(target=cl.connect_once, args=(state, "127.0.0.1", cam.port, GUID), daemon=True).start()
    wait(lambda: state.phase == "streaming")
    assert (tmp_path / "first.jpg").read_bytes() == jpeg


def test_tries_again_a_few_times_then_waits_for_the_camera_to_leave(tmp_path, monkeypatch):
    state, seen, runs = cl.State(tmp_path / "test.log"), [], iter([0.3, 0, 0, 0, 0])
    monkeypatch.setattr(cl, "wait_for_reconnect", lambda s, f, gone: seen.append(gone) or "ip")

    def connect(host):
        time.sleep(next(runs))
        state.stop = len(seen) == 5

    cl.supervise(state, None, connect, True, short_s=0.2, retries=2, pause_s=0)
    assert seen == [True, True, True, True, False]


def test_web_pages(jpeg, tmp_path):
    import urllib.request

    state, _ = start(FakeCamera(jpeg, "normal"), tmp_path)
    server = cl.serve(state, 0)
    url = f"http://127.0.0.1:{server.server_port}"
    wait(lambda: state.count > 5)
    assert urllib.request.urlopen(url + "/frame.jpg").read() == jpeg
    assert b'"streaming"' in urllib.request.urlopen(url + "/status").read()
    with urllib.request.urlopen(url + "/stream") as r:
        assert jpeg in r.read(len(jpeg) * 2 + 500)
    server.shutdown()


def test_live_view_is_off_by_default_and_settings_change(jpeg, tmp_path):
    import urllib.request

    cam = FakeCamera(jpeg, "normal")
    state, result = start(cam, tmp_path)
    state.live_until = 0
    server = cl.serve(state, 0)

    def post(path):
        url = f"http://127.0.0.1:{server.server_port}{path}"
        return urllib.request.urlopen(urllib.request.Request(url, method="POST"), timeout=5).read()

    wait(lambda: state.phase == "connected, live view off")
    before = cam.evf
    time.sleep(1.2)
    assert cam.evf == before and cam.sets[cl.EVF_OUTPUT] == 0
    assert b"0x2001" in post("/set?iso=96&shutter=104")
    assert cam.sets[0xD103] == 96 and cam.sets[0xD102] == 104
    post("/live?seconds=2")
    wait(lambda: state.phase == "streaming")
    wait(lambda: state.phase == "connected, live view off")  # by itself, after 2 s
    assert cam.sets[cl.EVF_OUTPUT] == 0 and not result
    state.stop = True
    wait(lambda: "error" in result)
    server.shutdown()
