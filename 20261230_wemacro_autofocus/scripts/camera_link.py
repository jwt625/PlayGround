"""Hold one Wi-Fi connection to a paired Canon EOS camera and serve live view.

Connects once and keeps the connection. If it is lost, connects again only after
the camera has left the network and returned. Live view is off unless asked for with
POST /live?seconds=N, and always switches itself off. If live view fails it logs the
error and stays connected. Takes a picture only on POST /shoot, and only within the
allowance set with POST /shots?allow=N, which starts at 0 (see shutter.py). Stopping
this program drops the connection, and the camera may then need reconnecting from its menu.

Local pages: /stream (video), /frame.jpg (latest frame), /status (JSON), /shutter (JSON),
/file?handle=H&size=S&name=N (one picture read from the card). Only this computer can open them.
Run: uv run --no-project python scripts/camera_link.py CAMERA_IP
"""

import argparse
import collections
import datetime
import http.server
import json
import pathlib
import queue
import re
import signal
import socket
import struct
import threading
import time
import urllib.parse

import shutter

ROOT = pathlib.Path(__file__).resolve().parent.parent
SETTINGS = pathlib.Path.home() / ".gphoto" / "settings"
OK, BUSY, SESSION_OPEN, NOT_READY = 0x2001, 0x2019, 0x201E, 0xA102
EVF_OUTPUT, EVF_MODE = 0xD1B0, 0xD1B1
NAMES = {"iso": 0xD103, "shutter": 0xD102, "aperture": 0xD101, "mode": 0xD105, "battery": 0xD111}
MAX_LIVE_S = 180
REPLY_S = 20  # silence longer than this means the camera is off or stuck
IDLE_S = 1  # between event checks while live view is off
AWAKE_EVERY_S = 15  # keep-awake signal, only while asked for with POST /awake?seconds=N
MAX_AWAKE_S = 3600
KEEP_AWAKE = 0x911D
TO_COMPUTER = 2


class Rejected(Exception):
    """The camera is connected but does not accept remote control."""


class Link:
    """Canon commands over PTP/IP, one at a time."""

    def __init__(self, host, port, guid, name, log):
        self.log, self.tid, self.props, self.options = log, -1, {}, {}
        self.added, self.capturing = collections.deque(maxlen=50), False
        self.cmd = self._open(host, port)
        self.cmd.settimeout(60)
        body = guid + (name + "\0").encode("utf-16le") + struct.pack("<I", 0x00010000)
        self._send(self.cmd, 1, body)
        kind, data = self._recv(self.cmd)
        if kind != 2:
            raise ConnectionError(f"camera refused: reply type {kind}, data {data.hex()}")
        log("Accepted by " + data[20:-4].decode("utf-16le", "replace").rstrip("\0"))
        self.evt = self._open(host, port)
        self.evt.settimeout(20)
        self._send(self.evt, 3, data[:4])
        kind, data = self._recv(self.evt)
        if kind != 4:
            raise ConnectionError(f"event channel refused: reply type {kind}")
        self.evt.settimeout(None)
        threading.Thread(target=self._answer_pings, daemon=True).start()
        self.cmd.settimeout(REPLY_S)

    @staticmethod
    def _open(host, port):
        s = socket.create_connection((host, port), 5)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        # notice a camera that was switched off within about 30 s, also while holding
        idle = getattr(socket, "TCP_KEEPALIVE", None) or getattr(socket, "TCP_KEEPIDLE", 0x10)
        for option, value in ((idle, 15), (socket.TCP_KEEPINTVL, 5), (socket.TCP_KEEPCNT, 3)):
            s.setsockopt(socket.IPPROTO_TCP, option, value)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return s

    @staticmethod
    def _send(s, kind, body):
        s.sendall(struct.pack("<II", 8 + len(body), kind) + body)

    @staticmethod
    def _recv(s):
        def exact(n):
            buf = bytearray()
            while len(buf) < n:
                chunk = s.recv(n - len(buf))
                if not chunk:
                    raise ConnectionError("camera closed the connection")
                buf += chunk
            return bytes(buf)

        length, kind = struct.unpack("<II", exact(8))
        if not 8 <= length <= 64_000_000:
            raise ConnectionError(f"bad packet length {length}")
        return kind, exact(length - 8)

    def _answer_pings(self):
        try:
            while True:
                if self._recv(self.evt)[0] == 13:
                    self._send(self.evt, 14, b"")
        except OSError as e:
            self.log(f"Event channel ended: {e!r}")

    def call(self, code, *params, send=None):
        """Run one command; return (response code, data)."""
        self.tid += 1
        head = struct.pack("<IHI", 2 if send is not None else 1, code, self.tid)
        self._send(self.cmd, 6, head + struct.pack(f"<{len(params)}I", *params))
        if send is not None:
            self._send(self.cmd, 9, struct.pack("<IQ", self.tid, len(send)))
            self._send(self.cmd, 12, struct.pack("<I", self.tid) + send)
        data = bytearray()
        while True:
            kind, body = self._recv(self.cmd)
            if kind in (10, 12):
                data += body[4:]
            elif kind == 13:
                self._send(self.cmd, 14, b"")
            elif kind == 7:
                return struct.unpack("<H", body[:2])[0], bytes(data)

    def set_prop(self, prop, value):
        return self.call(0x9110, send=struct.pack("<III", 12, prop, value))[0]

    def poll_events(self):
        """Fetch pending events and remember property values."""
        rc, data = self.call(0x9116)
        pos = 0
        while pos + 8 <= len(data):
            size, kind = struct.unpack_from("<II", data, pos)
            if size < 8:
                break
            if kind == 0xC189 and size >= 16:
                prop, value = struct.unpack_from("<II", data, pos + 8)
                self.props[prop] = value
            elif kind == 0xC18A and size >= 20:
                prop, form, count = struct.unpack_from("<III", data, pos + 8)
                if form == 3 and 20 + 4 * count <= size:
                    self.options[prop] = list(struct.unpack_from(f"<{count}I", data, pos + 20))
            elif kind in (0xC181, 0xC1A7) and (new := shutter.parse_added(data[pos : pos + size])):
                self.added.append(new)
            elif kind == 0xC18B and size >= 12:
                self.capturing = struct.unpack_from("<I", data, pos + 8)[0] == 1
            pos += size
        return rc

    def frame(self):
        """Return (response code, JPEG or None)."""
        rc, data = self.call(0x9153, 0x00200000, 0, 0)
        pos = 0
        while rc == OK and pos + 8 <= len(data):
            size, kind = struct.unpack_from("<II", data, pos)
            if size < 8 or pos + size > len(data):
                break
            if kind in (1, 9, 11):
                return rc, data[pos + 8 : pos + size]
            pos += size
        return rc, None


class State:
    def __init__(self, log_path):
        self.log_path, self.new = log_path, threading.Condition()
        self.jpeg, self.count, self.phase, self.last_error = None, 0, "starting", None
        self.times = collections.deque(maxlen=100)
        self.save_dir, self.saved_at = None, 0.0
        self.awake_until = 0.0
        self.live_until, self.jobs, self.settings, self.stop = 0.0, queue.Queue(), {}, False
        self.shutter, self.shutter_settings = shutter.Shutter(), {}

    def log(self, msg):
        line = f"{datetime.datetime.now().isoformat(timespec='milliseconds')} {msg}"
        print(line, flush=True)
        with self.log_path.open("a") as f:
            f.write(line + "\n")

    def error(self, msg):
        if msg != self.last_error:
            self.log(msg)
        self.last_error = msg

    def add(self, jpeg):
        with self.new:
            self.jpeg, self.count = jpeg, self.count + 1
            self.times.append(time.time())
            self.new.notify_all()
        if self.save_dir and time.time() - self.saved_at >= 1:
            self.saved_at = time.time()
            if not (self.save_dir / "first.jpg").exists():
                (self.save_dir / "first.jpg").write_bytes(jpeg)
                self.log(f"first frame saved, {len(jpeg)} bytes")
            (self.save_dir / "latest.jpg").write_bytes(jpeg)
            (self.save_dir / "status.json").write_text(json.dumps(self.status(), indent=1))

    def status(self):
        t = list(self.times)
        gaps = sorted(b - a for a, b in zip(t, t[1:]))
        return {
            "phase": self.phase,
            "awake_seconds_left": max(0, round(self.awake_until - time.time())),
            "live_seconds_left": max(0, round(self.live_until - time.time())),
            "frames": self.count,
            "frame_size": jpeg_size(self.jpeg) if self.jpeg else None,
            "frame_kB": round(len(self.jpeg) / 1000, 1) if self.jpeg else None,
            "fps": round(len(gaps) / (t[-1] - t[0]), 1) if gaps and t[-1] > t[0] else None,
            "gap_ms_median": round(gaps[len(gaps) // 2] * 1000) if gaps else None,
            "gap_ms_longest": round(gaps[-1] * 1000) if gaps else None,
            "last_frame_age_s": round(time.time() - t[-1], 2) if t else None,
            "last_error": self.last_error,
            "pictures_taken": self.shutter.taken,
            "pictures_left": self.shutter.left,
        }


def jpeg_size(jpg):
    i = 2
    while i + 9 < len(jpg) and jpg[i] == 0xFF:
        length = struct.unpack(">H", jpg[i + 2 : i + 4])[0]
        if 0xC0 <= jpg[i + 1] <= 0xC3:
            h, w = struct.unpack(">HH", jpg[i + 5 : i + 9])
            return [w, h]
        i += 2 + length
    return None


def serve(state, port):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code, kind, body):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame", str(state.count))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            url = urllib.parse.urlparse(self.path)
            q = {k: int(v[0]) for k, v in urllib.parse.parse_qs(url.query).items()}
            if url.path == "/live":  # seconds=0 turns it off
                state.live_until = time.time() + min(q.get("seconds", 0), MAX_LIVE_S)
                state.jobs.put(None)
                self.reply(200, "text/plain", b"ok")
            elif url.path == "/awake" and set(q) == {"seconds"}:  # 0 lets the camera sleep again
                state.awake_until = time.time() + min(q["seconds"], MAX_AWAKE_S)
                self.reply(200, "text/plain", b"ok")
            elif url.path == "/set" and q and set(q) <= {"iso", "shutter", "aperture"}:
                done = queue.Queue()
                state.jobs.put((q, done))
                try:
                    self.reply(200, "application/json", json.dumps(done.get(timeout=10)).encode())
                except queue.Empty:
                    self.reply(504, "text/plain", b"camera did not answer")
            elif url.path == "/shots" and set(q) == {"allow"}:
                self.reply(200, "application/json", json.dumps({"left": state.shutter.allow(q["allow"])}).encode())
            elif url.path == "/shoot" and set(q) <= {"download", "live"}:  # live=1: mirror already up
                result = state.shutter.request(state, bool(q.get("download")), bool(q.get("live")))
                self.reply(200 if result["ok"] else 409, "application/json", json.dumps(result).encode())
            else:
                self.reply(404, "text/plain", b"unknown")

        def do_GET(self):
            try:
                if self.path == "/status":
                    self.reply(200, "application/json", json.dumps(state.status(), indent=1).encode())
                elif self.path.startswith("/frame.jpg") and state.jpeg:
                    self.reply(200, "image/jpeg", state.jpeg)
                elif self.path == "/settings":
                    self.reply(200, "application/json", json.dumps(state.settings).encode())
                elif self.path.startswith("/file?"):
                    try:
                        q = dict(urllib.parse.parse_qsl(self.path.split("?", 1)[1]))
                        item = shutter.Added(int(q["handle"]), 0, int(q["size"]), q["name"])
                        if not (0 <= item.handle < 1 << 32 and 0 < item.size < 1 << 28):
                            raise ValueError
                    except (KeyError, ValueError):
                        return self.reply(400, "text/plain", b"handle, size and name")
                    result = state.shutter.read(state, item, q.get("check") == "1")
                    if result["ok"]:
                        self.reply(200, "application/octet-stream", result["data"])
                    else:
                        self.reply(409, "application/json", json.dumps({"message": result["message"]}).encode())
                elif self.path == "/shutter":
                    self.reply(200, "application/json", json.dumps(state.shutter_settings).encode())
                elif self.path == "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    while True:
                        with state.new:
                            state.new.wait()
                            jpg = state.jpeg
                        head = f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpg)}\r\n\r\n"
                        self.wfile.write(head.encode() + jpg + b"\r\n")
                else:
                    self.reply(404, "text/plain", b"not available")
            except OSError:
                pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def run(link, state):
    """Open the session, then loop until the network connection itself fails."""
    for label, args in (("open session", (0x1002, 1)), ("remote mode", (0x9114, 1)), ("event mode", (0x9115, 1))):
        rc = link.call(*args)[0]
        state.log(f"{label}: {rc:#06x}")
        if rc not in (OK, SESSION_OPEN):
            raise Rejected(f"{label} rejected with {rc:#06x}")
    link.poll_events()
    state.log(f"{len(link.props)} settings read; live view output was {link.props.get(EVF_OUTPUT)}")
    link.set_prop(EVF_OUTPUT, 0)
    live, kept, awake = False, time.time(), 0.0
    state.phase = "connected, live view off"
    while True:
        job = None
        try:
            job = state.jobs.get(timeout=0 if live else IDLE_S)
        except queue.Empty:
            pass
        if isinstance(job, shutter.Shot):
            job.run(link, state, live)
        elif job:
            state.last_error = None
            result = {}
            for name, value in job[0].items():
                rc = link.set_prop(NAMES[name], value)
                for _ in range(10):
                    if rc != BUSY:
                        break
                    time.sleep(0.1)
                    rc = link.set_prop(NAMES[name], value)
                result[name] = f"{rc:#06x}"
            state.log(f"set {job[0]}: {result}")
            job[1].put(result)
        want = time.time() < state.live_until and not state.stop
        if want != live:
            if want and link.props.get(EVF_MODE) == 0:
                link.set_prop(EVF_MODE, 1)
            rc = link.set_prop(EVF_OUTPUT, TO_COMPUTER if want else 0)
            state.log(f"live view {'on' if want else 'off'}: {rc:#06x}")
            if rc == OK:
                live, kept = want, time.time()
                state.phase = "waiting for live view" if live else "connected, live view off"
                state.times.clear()
            else:
                time.sleep(0.2)
        if state.stop and not live:
            raise ConnectionError("stopped on request, live view is off")
        link.poll_events()
        state.settings = {n: {"value": link.props.get(p), "options": link.options.get(p, [])} for n, p in NAMES.items()}
        state.shutter_settings = shutter.report(link)
        if not live:
            if time.time() < state.awake_until and time.time() - awake > AWAKE_EVERY_S:
                rc = link.call(KEEP_AWAKE)[0]
                awake = time.time()
                if rc != OK:
                    state.error(f"keep-awake signal answered {rc:#06x}")
            continue
        if time.time() - kept > 30:
            link.call(0x911D)  # keep the camera awake while measuring
            kept = time.time()
        rc, jpeg = link.frame()
        if jpeg:
            state.phase, state.last_error = "streaming", None
            state.add(jpeg)
        elif rc in (OK, BUSY, NOT_READY):
            time.sleep(0.05)
        else:
            state.error(f"live view request failed with {rc:#06x}; still connected")
            time.sleep(1)


def run_or_hold(link, state):
    """Run; on a rejection or bad reply, send nothing more but stay connected."""
    try:
        run(link, state)
    except (Rejected, struct.error, IndexError) as e:
        state.phase = "holding, no commands sent"
        state.error(f"Stopped sending commands: {e!r}. Connection still open.")
    link.cmd.settimeout(None)
    while True:  # returns only by raising when the camera closes the connection
        kind, _ = link._recv(link.cmd)
        if kind == 13:
            link._send(link.cmd, 14, b"")


def wait_for_reconnect(state, find, gone_s=5, limit_s=1800, gone=False):
    """Wait until the camera has left the network and come back; return its address."""
    state.phase = "waiting for the camera to appear on the network" if gone else "waiting for the camera to leave the network"
    state.log(state.phase)
    end, unseen_since = time.time() + limit_s, None
    while time.time() < end:
        host, now = find(), time.time()
        if host and gone:
            state.log(f"camera is back at {host}")
            return host
        unseen_since = None if host else (unseen_since or now)
        if not gone and unseen_since and now - unseen_since >= gone_s:
            gone = True
            state.phase = "waiting for the camera to reconnect"
            state.log(state.phase)
    raise SystemExit("Camera did not reconnect in time.")


def connect_once(state, host, port, guid):
    """One attempt; returns when the connection is over."""
    try:
        run_or_hold(Link(host, port, guid, socket.gethostname(), state.log), state)
    except (OSError, struct.error) as e:
        state.phase = "disconnected"
        state.error(f"Connection lost: {e!r}")


def supervise(state, find, connect, present, short_s=10, retries=5, pause_s=5):
    """Connect, and after a loss wait for the camera and connect again.

    A connection that lasted is followed by a new attempt as soon as the camera is seen.
    One that failed at once is tried again after a pause, `retries` times in a row; after
    that it waits until the camera has left and returned.
    """
    failed = 0
    while not state.stop:
        host = wait_for_reconnect(state, find, gone=present)
        begin = time.time()
        connect(host)
        state.live_until = 0
        failed = 0 if time.time() - begin > short_s else failed + 1
        present = failed <= retries
        if failed and present and not state.stop:
            state.phase = f"trying again in {pause_s} s"
            time.sleep(pause_s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("host", nargs="?", help="camera address; leave out to wait for a reconnect")
    ap.add_argument("--present", action="store_true", help="take the camera as soon as it is seen")
    ap.add_argument("--port", type=int, default=15740)
    ap.add_argument("--http", type=int, default=47653)
    args = ap.parse_args()
    (ROOT / "logs").mkdir(exist_ok=True)
    state = State(ROOT / "logs" / f"camera_link_{datetime.datetime.now():%Y-%m-%d_%H%M%S}.log")
    state.save_dir = ROOT / "outputs" / state.log_path.stem
    state.save_dir.mkdir(parents=True)
    saved = re.search(r"^ptp2_ip=guid=([0-9a-f:]{47})$", SETTINGS.read_text(), re.M)
    if not saved:
        raise SystemExit("No saved computer ID; pair first.")
    serve(state, args.http)  # fails here, before touching the camera, if the port is taken
    state.log(f"status page: http://127.0.0.1:{args.http}/status")
    signal.signal(signal.SIGTERM, lambda *_: setattr(state, "stop", True))
    guid = bytes.fromhex(saved[1].replace(":", ""))
    if args.host:
        connect_once(state, args.host, args.port, guid)
        raise SystemExit(1)
    from pair_camera import discovery_sockets, find_camera

    sockets = discovery_sockets()
    supervise(state, lambda: find_camera(*sockets), lambda h: connect_once(state, h, args.port, guid), args.present)


if __name__ == "__main__":
    main()
