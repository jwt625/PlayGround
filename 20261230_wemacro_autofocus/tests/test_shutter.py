"""Remote shutter against a simulated camera on this computer. Never uses the real one."""

import json
import pathlib
import sys
import time
import urllib.error
import urllib.request

import pytest

sys.path[:0] = [str(pathlib.Path(__file__).parent.parent / "scripts"), str(pathlib.Path(__file__).parent)]
import camera_link as cl
import shutter as sh
from simulators import CARD, ShootingCamera
from test_camera_link import start, wait


class Rig:
    def __init__(self, tmp_path, allow=5, **camera):
        self.cam = ShootingCamera(**camera)
        self.state, self.result = start(self.cam, tmp_path)
        self.state.live_until = 0
        self.server = cl.serve(self.state, 0)
        wait(lambda: self.state.phase == "connected, live view off" and self.state.shutter_settings)
        if allow is not None:
            self.post(f"/shots?allow={allow}")

    def post(self, path):
        url = f"http://127.0.0.1:{self.server.server_port}{path}"
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(url, method="POST"), timeout=30))
        except urllib.error.HTTPError as e:
            return json.load(e)


@pytest.fixture
def rig(tmp_path, monkeypatch):
    made = []

    monkeypatch.setattr(cl, "IDLE_S", 0.05)

    def make(**kw):
        made.append(Rig(tmp_path, **kw))
        return made[-1]

    yield make
    for r in made:
        r.server.shutdown()


@pytest.mark.parametrize("mode", ["normal", "folder"])
def test_picture_is_taken_once_and_not_downloaded(rig, tmp_path, mode):
    r = rig(shutter=mode)
    result = r.post("/shoot")
    assert result["ok"] and result["file"] == "IMG_0001.JPG" and result["left"] == 4
    assert r.cam.pressed == [(3, 1)] and r.cam.calls.count(sh.RELEASE) == 1
    assert sh.READ_PART not in r.cam.calls and sh.DESTINATION not in r.cam.sets
    assert r.post("/shoot")["file"] == "IMG_0002.JPG"
    assert "IMG_0002.JPG" in (tmp_path / "test.log").read_text()
    assert r.state.status()["pictures_taken"] == 2 and r.state.phase == "connected, live view off"
    assert 0x1003 not in r.cam.calls and r.cam.connections == 2


def test_download_returns_the_same_bytes_and_never_overwrites(rig, tmp_path):
    r = rig()
    result = r.post("/shoot?download=1")
    assert (tmp_path / "IMG_0001.JPG").read_bytes() == r.cam.files[1] and result["download"] == "downloaded"
    (tmp_path / "IMG_0002.JPG").write_bytes(b"mine")
    result = r.post("/shoot?download=1")
    assert result["ok"] and result["saved"] is None and (tmp_path / "IMG_0002.JPG").read_bytes() == b"mine"


def test_nothing_is_taken_without_an_allowance(rig):
    r = rig(allow=None)
    assert "allowance" in r.post("/shoot")["message"]
    r.post("/shots?allow=1")
    assert r.post("/shoot")["ok"] and r.post("/shoot")["refused"]
    assert len(r.cam.pressed) == 1


def test_switches_from_computer_to_card(rig):
    r = rig()
    r.cam.props[sh.DESTINATION] = sh.HOST
    assert r.post("/shoot")["ok"] and r.cam.sets[sh.DESTINATION] == CARD


@pytest.mark.parametrize(
    "props, text",
    [
        ({sh.SHUTTER: 0x0C}, "bulb"),
        ({sh.SHUTTER: 0x10}, "limit"),
        ({sh.MODE: 0x14}, "mode"),
        ({sh.DRIVE: 0x10}, "single"),
        ({sh.SHOTS_FREE: 0}, "card"),
    ],
)
def test_unsafe_settings_are_refused(rig, props, text):
    r = rig()
    r.cam.props.update(props)
    result = r.post("/shoot")
    assert result["refused"] and text in result["message"] and result["left"] == 5 and not r.cam.pressed
    wait(lambda: "would refuse" in r.state.shutter_settings["verdict"])


def test_refused_while_live_view_is_on(rig):
    r = rig()
    r.state.live_until = time.time() + 60
    assert r.post("/shoot")["refused"] and not r.cam.pressed


def test_picture_with_the_mirror_up_needs_running_live_view(rig):
    r = rig()
    assert r.post("/shoot?live=1")["refused"] and not r.cam.pressed
    r.cam.jpeg = b"\xff\xd8 frame"
    r.state.live_until = time.time() + 60
    wait(lambda: r.state.phase == "streaming")
    result = r.post("/shoot?live=1")
    assert result["ok"] and result["left"] == 4 and len(r.cam.pressed) == 1
    count = r.state.count
    wait(lambda: r.state.count > count and r.state.phase == "streaming")
    assert r.post("/shoot")["refused"] and len(r.cam.pressed) == 1


@pytest.mark.parametrize("mode, busy", [("busy", True), ("refuse", False)])
def test_rejected_press_is_released_and_not_repeated(rig, mode, busy):
    r = rig(shutter=mode)
    result = r.post("/shoot")
    assert not result["ok"] and result["busy"] is busy
    assert len(r.cam.pressed) == 1 and r.cam.calls.count(sh.RELEASE) == 1 and not r.result


def test_no_event_is_not_success(rig, monkeypatch):
    monkeypatch.setattr(sh, "EVENT_S", 1)
    r = rig(shutter="no_event")
    result = r.post("/shoot")
    assert not result["ok"] and "no new file" in result["message"] and r.state.shutter.taken == 0
    r.cam.shutter = "normal"
    assert r.post("/shoot")["ok"] and r.cam.connections == 2


def test_failed_release_is_reported(rig):
    result = rig(shutter="stuck").post("/shoot")
    assert not result["ok"] and result["stuck"]


def test_dropped_connection_answers_and_does_not_reconnect(rig):
    r = rig(shutter="drop")
    result = r.post("/shoot")
    assert not result["ok"] and "unknown whether" in result["message"]
    wait(lambda: "error" in r.result)
    assert r.cam.connections == 2 and len(r.cam.pressed) == 1


def test_late_raw_file_does_not_count_for_the_next_picture(rig, monkeypatch):
    monkeypatch.setattr(sh, "EVENT_S", 1)
    r = rig(shutter="late_raw")
    assert r.post("/shoot")["ok"]
    r.cam.shutter, press = "no_event", r.cam.other

    def other(code, params):
        if code == sh.PRESS:
            r.cam.queue.append(r.cam.late)  # arrives after the second press
        return press(code, params)

    r.cam.other = other
    assert not r.post("/shoot")["ok"]


def test_unclaimed_request_expires(tmp_path, monkeypatch):
    monkeypatch.setattr(sh, "START_S", 0.2)
    state = cl.State(tmp_path / "test.log")
    state.phase = "connected, live view off"
    assert "did not take" in state.shutter.request(state)["message"]
    state.jobs.get().run(None, state, False)  # a later connection must not fire it
    assert state.phase == "connected, live view off"
