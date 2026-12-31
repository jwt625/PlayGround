"""Remote control of the rig, on the Raspberry Pi beside it. Clients: rig.py on the Mac (DevLog-007).

Starts the existing programs (stage, stand, tile_run, splat_run, autofocus) as processes on the Pi, one at a time, so the network
can fail without touching a move or a run. STOP sends SIGTERM, on which those programs halt the motors at once and move
nothing else. It reaches whichever program holds the motors, also one started by hand or before a restart.
STOP here is not an emergency stop: that is the switch in the motor supply.

Pictures copied to the run folders here are temporary: rig.py fetch copies them to the Mac, rig.py clear removes the ones
the Mac has verified. Nothing here can delete from the camera.

Every request needs the token from ~/.config/wemacro-rig/token. Only private network addresses are answered.

Run: python scripts/rig_server.py --new-token   (once)
     python scripts/rig_server.py
"""

import argparse
import datetime
import fcntl
import hashlib
import hmac
import http.server
import ipaddress
import json
import os
import pathlib
import re
import secrets
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request

import pictures
import stage as xy
import yaml

ROOT = xy.CONFIG.parent


class Refused(Exception):
    """The request makes sense but not at this moment."""


FILES = {
    "stage": "stage",
    "stand": "stand",
    "tile_run": "tile_run",
    "splat_run": "splat_run",
    "autofocus": "focus_remote",
    "recopy": "pictures",
}
COMMANDS = {name: [sys.executable, str(ROOT / "scripts" / f"{file}.py")] for name, file in FILES.items()}  # fmt: skip
RUNS = ("tile_run", "splat_run")  # these can be paused
PROGRESS = re.compile(r"(\d+) of (\d+)\s*$", re.MULTILINE)
PAUSED = re.compile(r" paused(:|$)")
PART = 65536
LARGEST = 1 << 20  # request body; the checksums of 4900 pictures need about half
RUN = re.compile(r"(tile_run|splat_run|autofocus)_[\w-]+")
CAMERA = "http://127.0.0.1:47655"


class Pace:
    """Holds all transfers together to a rate."""

    def __init__(self):
        self.lock, self.free_at = threading.Lock(), 0.0

    def wait(self, size, rate):
        with self.lock:
            self.free_at = max(self.free_at, time.monotonic()) + size / rate
            delay = self.free_at - time.monotonic()
        time.sleep(max(0, delay))


class Store:
    """The runs in outputs/, for rig.py fetch and clear."""

    def __init__(self, folder=ROOT / "outputs", mb_s=1.0):
        self.folder, self.mb_s, self.pace = folder, mb_s, Pace()

    def run(self, name):
        if not RUN.fullmatch(name) or not (self.folder / name).is_dir():
            raise Refused(f"no run called {name}")
        return self.folder / name

    def runs(self):
        out = []
        for folder in sorted(self.folder.glob("*_*")) if self.folder.exists() else []:
            if RUN.fullmatch(folder.name) and folder.is_dir():
                states = [e["state"] for e in pictures.read(folder).values()]
                size = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
                out.append(
                    {"run": folder.name, "bytes": size} | {s: states.count(s) for s in ("copied", "missing", "cleared")}
                )
        space = {
            "free_gb": pictures.free_gb(self.folder) if out else None,
            "reserve_gb": pictures.settings()["reserve_gb"],
        }
        return {"runs": out} | space

    def files(self, name):
        """Pictures with the checksum from when they arrived; other files without, they may still grow."""
        folder, files = self.run(name), []
        known = pictures.read(folder)
        for path in sorted(folder.rglob("*")):
            relative = path.relative_to(folder).as_posix()
            if path.is_symlink() or not path.is_file() or path.suffix == ".part":
                continue
            entry = known.get(relative, {})
            if entry.get("state") == "missing":
                continue  # a crash between the rename and the note; the copy is made again
            files.append({"name": relative, "size": path.stat().st_size, "sha256": entry.get("sha256")})
        lists = {s: [n for n, e in known.items() if e["state"] == s] for s in ("missing", "cleared")}
        return {"run": name, "files": files} | lists

    def path(self, name, file):
        folder = self.run(name)
        path = folder / file
        inside = path.resolve().is_relative_to(folder.resolve()) and not path.is_symlink()
        if not inside or not path.is_file() or path.suffix == ".part":
            raise Refused(f"{name} has no file {file}")
        return path

    def clear(self, name, sums):
        """Remove the copies whose checksum the Mac has computed from its own file. Nothing else, never logs."""
        folder, cleared, kept = self.run(name), [], []
        known = pictures.read(folder)
        for file, digest in sums.items():
            entry = known.get(file, {})
            if entry.get("state") not in ("copied", "cleared") or not hmac.compare_digest(
                str(entry["sha256"]), str(digest)
            ):
                kept.append(file)
                continue
            pictures.note(folder, file, "cleared")
            (folder / file).unlink(missing_ok=True)
            cleared.append(file)
        return {"cleared": cleared, "kept": kept}


def token_path():
    return pathlib.Path(os.environ.get("RIG_HOME") or "~/.config/wemacro-rig").expanduser() / "token"


def new_token(path):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as f:
        f.write(secrets.token_urlsafe(32) + "\n")


def read_token(path):
    if not path.exists():
        raise SystemExit("No token yet: run rig_server.py --new-token")
    if path.stat().st_mode & 0o077:
        raise SystemExit("The token file can be read by others: chmod 600 it")
    token = path.read_text().strip()
    if len(token) < 32:
        raise SystemExit("The token is too short: move the file away and run rig_server.py --new-token")
    return token


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


class Rig:
    """The one job on the motors."""

    def __init__(self, logs=ROOT / "logs", commands=COMMANDS, grace=10):
        self.logs, self.commands, self.grace = logs, commands, grace
        self.lock, self.proc, self.jobs, self.job = threading.Lock(), None, {}, None
        self.pause_file, self.state_file, self.motor_lock = (
            logs / "rig_pause",
            logs / "rig_job.json",
            logs / "motors.lock",
        )
        logs.mkdir(exist_ok=True)
        if self.state_file.exists():
            self.job = json.loads(self.state_file.read_text())
            self.jobs[self.job["id"]] = self.job
            if self.job["state"] in ("running", "stopping"):
                self._save(state="interrupted", note="the server ended during this job; nothing is started again")

    def _save(self, job=None, **changes):
        job = job or self.job
        job |= changes
        if job is not self.job:
            return
        part = self.state_file.with_suffix(".part")
        part.write_text(json.dumps(self.job))
        part.replace(self.state_file)

    def motor_user(self):
        """Process id of the program that holds the motors, or None."""
        if not self.motor_lock.exists():
            return None
        with self.motor_lock.open() as f:
            try:
                fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
                return None
            except BlockingIOError:
                return int(f.read() or 0) or None

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def working(self):
        """A job is in progress and not waiting in a pause."""
        return self.running() and not PAUSED.search((self._tail(self.job).splitlines() or [""])[-1])

    def start(self, ident, name, args, client):
        with self.lock:
            if ident in self.jobs:  # the client asks again because the first answer was lost
                return self.jobs[ident]
            if self.running():
                raise Refused(f"busy with {self.job['name']}, started {self.job['started']} from {self.job['client']}")
            if self.motor_user():
                raise Refused("a program not started by this server is using the motors; stop ends it")
            self.pause_file.unlink(missing_ok=True)
            log = self.logs / f"rig_{datetime.datetime.now():%Y-%m-%d_%H%M%S_%f}_{name}.log"
            with log.open("wb") as out:  # a file, not a pipe: the program does not depend on this server
                proc = subprocess.Popen(
                    [*self.commands[name], *args], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out,
                    stderr=subprocess.STDOUT, start_new_session=True,
                    env=os.environ | {"PYTHONUNBUFFERED": "1", "RIG_PAUSE": str(self.pause_file)},
                )  # fmt: skip
            self.proc = proc
            self.job = self.jobs[ident] = {
                "id": ident, "name": name, "args": args, "client": client, "state": "running", "started": now(),
                "ended": None, "exit_code": None, "log": log.name,
            }  # fmt: skip
            self._save()
            threading.Thread(target=self._watch, args=(proc, self.job), daemon=True).start()
            return self.job

    def _watch(self, proc, job):
        code = proc.wait()
        with self.lock:
            stopped = job["state"] == "stopping"
            state = "stopped" if stopped else "done" if code == 0 else "failed"
            self._save(job, state=state, exit_code=code, ended=now())

    def stop(self, client):
        """Halt whatever uses the motors. Returns how many programs were told to stop."""
        with self.lock:
            targets = set()
            if self.running():
                targets.add(self.proc.pid)
                self._save(state="stopping", stopped_by=client)
            if other := self.motor_user():
                targets.add(other)
            for pid in targets:
                self._signal(pid, signal.SIGTERM)
        if targets:
            threading.Thread(target=self._insist, args=(targets,), daemon=True).start()
        return len(targets)

    @staticmethod
    def _signal(pid, number):
        try:
            os.kill(pid, number)
        except ProcessLookupError:
            pass

    def _insist(self, targets):
        """Kill what has not ended in time; the motor controllers then stop by themselves within 1 s."""
        end = time.monotonic() + self.grace
        while time.monotonic() < end:
            if not self.running() and self.motor_user() not in targets:
                return
            time.sleep(0.05)
        with self.lock:
            left = {self.proc.pid} if self.running() else set()
            for pid in targets & (left | {self.motor_user()}):
                self._signal(pid, signal.SIGKILL)

    def pause(self, on):
        with self.lock:
            if not self.running() or self.job["name"] not in RUNS:
                raise Refused("only a tile_run or splat_run in progress can be paused; a hand move can be stopped")
            if on:
                self.pause_file.touch()
            else:
                self.pause_file.unlink(missing_ok=True)

    def status(self):
        with self.lock:
            job, running = dict(self.job) if self.job else None, self.running()
        out = {"time": now(), "job": job, "motors_in_use": bool(self.motor_user()), "pause_requested": False}
        if job:
            text = self._tail(job)
            found = PROGRESS.findall(text)
            out |= {
                "last_lines": text.splitlines()[-3:],
                "progress": [int(n) for n in found[-1]] if found else None,
                "pause_requested": running and self.pause_file.exists(),
            }
        return out

    def _tail(self, job):
        path = self.logs / job["log"]
        if not path.exists():
            return ""
        with path.open("rb") as f:
            f.seek(max(0, path.stat().st_size - 8192))
            return f.read().decode(errors="replace")

    def read(self, ident, start):
        job = self.jobs.get(ident) if ident else self.job
        if not job:
            raise Refused("no such job since the server started")
        state, path = job["state"], self.logs / job["log"]  # state first, so that "done" means the text is complete
        with path.open("rb") as f:
            f.seek(start)
            data = f.read(PART)
        return {"id": job["id"], "text": data.decode(errors="replace"), "next": start + len(data), "state": state,
                "exit_code": job["exit_code"], "more": len(data) == PART}  # fmt: skip


def handler(rig, token, store=None):
    store = store or Store()

    class Handler(http.server.BaseHTTPRequestHandler):
        timeout = 10  # a client that vanished frees its thread

        def allowed(self):
            if not ipaddress.ip_address(self.client_address[0]).is_private:
                self.answer(403, {"error": "home network only"})
            elif not hmac.compare_digest(self.headers.get("Authorization", "").encode(), f"Bearer {token}".encode()):
                self.answer(401, {"error": "wrong token"})
            else:
                return True
            return False

        def answer(self, code, value):
            body = json.dumps(value).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def serve(self, work):
            if not self.allowed():
                return
            try:
                self.answer(200, work())
            except Refused as e:
                self.answer(409, {"error": str(e)})
            except (ValueError, KeyError, TypeError) as e:
                self.answer(400, {"error": f"bad request: {e!r}"})
            except OSError as e:
                self.answer(500, {"error": repr(e)})

        def do_GET(self):
            url = urllib.parse.urlsplit(self.path)
            q = dict(urllib.parse.parse_qsl(url.query))
            pages = {"/runs": store.runs, "/camera": self.camera, "/files": lambda: store.files(q["run"])}
            if url.path == "/status":
                self.serve(rig.status)
            elif url.path == "/log":
                self.serve(lambda: rig.read(q.get("job"), max(0, int(q.get("from", 0)))))
            elif url.path == "/file":
                self.send_file(q)
            else:
                self.serve(pages.get(url.path, self.unknown))

        def camera(self):
            """What the camera program on this computer says; it answers nobody else."""
            try:
                with urllib.request.urlopen(CAMERA + "/status", timeout=3) as r:
                    return json.load(r)
            except OSError as e:
                raise Refused(f"camera program not running here: {e}") from e

        def send_file(self, q):
            """One file from a byte onward. Slowly while a job is in progress, so that it keeps network and storage."""
            if not self.allowed():
                return
            try:
                path, start = store.path(q["run"], q["name"]), max(0, int(q.get("from", 0)))
            except Refused as e:
                return self.answer(409, {"error": str(e)})
            except (KeyError, ValueError) as e:
                return self.answer(400, {"error": f"bad request: {e!r}"})
            with path.open("rb") as f:
                size = os.fstat(f.fileno()).st_size  # a log may grow meanwhile; its new lines come next time
                f.seek(start)
                left = max(0, size - start)
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(left))
                if start == 0 and size <= LARGEST * 16:  # logs have no stored checksum
                    self.send_header("X-Sha256", hashlib.sha256(f.read(size)).hexdigest())
                    f.seek(0)
                self.end_headers()
                while left and (data := f.read(min(PART, left))):
                    if rig.working():
                        store.pace.wait(len(data), store.mb_s * 1e6)
                    self.wfile.write(data)
                    left -= len(data)

        def do_POST(self):
            size = int(self.headers.get("Content-Length") or 0)
            self.body = self.rfile.read(size) if 0 <= size <= LARGEST else b""  # read before any refusal
            client = self.client_address[0]
            work = {
                "/start": lambda: self.start(client),
                "/stop": lambda: {"told_to_stop": rig.stop(client)},
                "/pause": lambda: rig.pause(True) or {},
                "/resume": lambda: rig.pause(False) or {},
                "/clear": self.clear,
            }
            self.serve(work.get(self.path, self.unknown))

        def clear(self):
            r = json.loads(self.body)
            if not isinstance(r["files"], dict):
                raise TypeError("files")
            return store.clear(r["run"], r["files"])

        def unknown(self):
            raise ValueError("unknown request")

        def start(self, client):
            r = json.loads(self.body)  # fails if it was cut off
            ident, name, args = r["id"], r["name"], r["args"]
            if not (isinstance(ident, str) and 16 <= len(ident) <= 64) or name not in rig.commands:
                raise ValueError("id or name")
            if not isinstance(args, list) or not all(isinstance(a, str) and "\0" not in a for a in args):
                raise ValueError("args must be a list of texts")
            return rig.start(ident, name, args, client)

        def log_message(self, text, *args):
            if self.command != "GET" or "401" in args or "403" in args:
                print(now(), self.client_address[0], text % args, flush=True)

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new-token", action="store_true", help="make the token file once")
    ap.add_argument("--listen", default="0.0.0.0", help="127.0.0.1 to allow only connections through SSH")
    args = ap.parse_args()
    if args.new_token:
        try:
            new_token(token_path())
        except FileExistsError:
            raise SystemExit("There is a token already; move the file away to make a new one") from None
        print("token written to", token_path())
        return
    cfg = {k: e["v"] for k, e in yaml.safe_load((xy.CONFIG / "pi.yaml").read_text())["server"].items()}
    rig = Rig(grace=cfg["stop_grace_s"])
    store = Store(mb_s=pictures.settings()["fetch_mb_s"])
    server = http.server.ThreadingHTTPServer((args.listen, cfg["port"]), handler(rig, read_token(token_path()), store))
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown).start())
    print(now(), "listening on port", cfg["port"], flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    if rig.stop("server shutdown"):
        rig.proc and rig.proc.wait(cfg["stop_grace_s"] + 5)


if __name__ == "__main__":
    main()
