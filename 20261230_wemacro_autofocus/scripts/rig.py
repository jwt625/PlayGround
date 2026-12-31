"""Control the rig from the Mac over Wi-Fi; rig_server.py on the Raspberry Pi does the work (DevLog-007).

  rig.py status | stop | pause | resume | log [--follow]
  rig.py stage home | goto X Y | status            same words as scripts/stage.py
  rig.py stand home --lens-clear | goto TILT TURN ...            as scripts/stand.py
  rig.py tile_run ... | splat_run ...              as those scripts; started on the Pi, then this returns
  rig.py autofocus | camera                        focus with the rail | state of the camera program
  rig.py runs                                      runs on the Pi, their size, and the free space
  rig.py fetch RUN                                 copy a run and its logs to outputs/ here; goes on where it stopped
  rig.py recopy RUN                                try again to copy missing pictures from the camera to the Pi
  rig.py clear RUN                                 remove the Pi's picture copies that are verified here; the originals
                                                   stay on the camera's card

stage, stand, autofocus and recopy are followed to their end, and Ctrl-C sends STOP. Runs go on by themselves; Ctrl-C in log --follow only
ends the display. If the network fails, moves and runs go on on the Pi. STOP needs the network: without it, switch off
the motor supply. Needs two files in ~/.config/wemacro-rig: token (as on the Pi) and address (name-or-number:port).

Run: uv run --no-project python scripts/rig.py status
"""

import hashlib
import http.client
import json
import os
import pathlib
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

HAND = ("stage", "stand", "autofocus", "recopy")
RUNS = ("tile_run", "splat_run")
OUTPUTS = pathlib.Path(__file__).resolve().parent.parent / "outputs"
ENDED = ("done", "failed", "stopped", "interrupted")
OPEN = urllib.request.build_opener(
    urllib.request.ProxyHandler({})
).open  # never through a proxy: it would see the token


class NoContact(Exception):
    pass


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Client:
    def __init__(self, address, token, wait=1.0):
        self.base, self.token, self.wait = f"http://{address}", token, wait

    def ask(self, path, data=None, post=False, tries=5, timeout=3):
        """Repeating is safe: stop, pause and resume may arrive twice, and start carries an id."""
        body = json.dumps(data).encode() if data is not None else b"" if post else None
        for attempt in range(tries):
            if attempt:
                time.sleep(self.wait)
            request = urllib.request.Request(self.base + path, body, {"Authorization": f"Bearer {self.token}"})
            try:
                with OPEN(request, timeout=timeout) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                try:
                    reason = json.load(e)["error"]
                except (ValueError, KeyError, OSError):
                    reason = f"error {e.code}"
                raise SystemExit(f"Refused: {reason}") from None
            except (OSError, ValueError) as e:  # not reachable, or the answer was cut off
                last = e
        raise NoContact(str(last))

    def start(self, name, args):
        return self.ask("/start", {"id": uuid.uuid4().hex, "name": name, "args": args})

    def stop(self, seconds=15):
        """Send STOP and wait until the program has ended. False if that is not confirmed."""
        end, sent, warned = time.monotonic() + seconds, False, False
        while time.monotonic() < end:
            try:
                if not sent:
                    self.ask("/stop", post=True, tries=1, timeout=2)
                    sent = True
                s = self.ask("/status", tries=1, timeout=2)
                if not s["motors_in_use"] and (not s["job"] or s["job"]["state"] in ENDED):
                    return True
            except NoContact:
                if not warned:
                    print(
                        "NO CONTACT, trying again. If anything is wrong, switch off the motor supply now.", flush=True
                    )
                warned = True
            time.sleep(0.2)
        return False

    def follow(self, ident, show=print):
        """Show the log until the job ends; returns the last answer. Keeps trying through a dropout."""
        at, lost = 0, False
        while True:
            try:
                part = self.ask("/log?" + urllib.parse.urlencode({"job": ident, "from": at}), tries=1)
            except NoContact:
                if not lost:
                    show("no contact; the Pi goes on by itself. Trying again.")
                lost = True
                time.sleep(self.wait)
                continue
            if lost:
                show("contact again")
            lost, at = False, part["next"]
            if part["text"]:
                show(part["text"].rstrip("\n"))
            if part["state"] in ENDED and not part["more"]:
                return part
            if not part["more"]:
                time.sleep(0.3 * self.wait)

    def stream(self, run, name, start, out):
        """Append a file from byte `start` to the open file `out`; NoContact if it is cut off. Returns the checksum sent along."""
        query = urllib.parse.urlencode({"run": run, "name": name, "from": start})
        request = urllib.request.Request(f"{self.base}/file?{query}", headers={"Authorization": f"Bearer {self.token}"})
        try:
            with OPEN(request, timeout=20) as r:
                left = int(r.headers["Content-Length"])
                while left and (data := r.read(min(left, 1 << 16))):
                    out.write(data)
                    left -= len(data)
                checksum = r.headers.get("X-Sha256")
            if left:
                raise NoContact("transfer cut off")
            return checksum
        except urllib.error.HTTPError as e:
            raise SystemExit(f"Refused: {json.load(e).get('error', e.code)}") from None
        except (OSError, http.client.HTTPException) as e:
            raise NoContact(str(e)) from None

    def fetch_file(self, run, file, target, patience=120, show=print):
        """One file through a .part file that survives dropouts. False if the checksum is wrong twice."""
        part, end = target.with_name(target.name + ".part"), time.monotonic() + patience
        target.parent.mkdir(parents=True, exist_ok=True)
        wrong = lost = 0
        expected = file["sha256"]
        while True:
            have = part.stat().st_size if part.exists() else 0
            if not file["sha256"]:
                have = 0  # a log: always whole
            if have < file["size"] or not file["sha256"]:
                try:
                    with part.open("ab" if have else "wb") as out:
                        sent = self.stream(run, file["name"], have, out)
                    expected = file["sha256"] or sent
                except NoContact as e:
                    if part.exists() and part.stat().st_size > have:
                        end = time.monotonic() + patience  # it moved on
                    if time.monotonic() > end:
                        raise NoContact(f"{e}. Give the same command again; it goes on where it stopped") from None
                    if not lost:
                        show("no contact, trying again")
                    lost = 1
                    time.sleep(self.wait)
                    continue
            if not expected or digest(part) == expected:
                part.replace(target)
                return True
            part.unlink()
            wrong += 1
            if wrong == 2:
                return False

    def fetch(self, run, outputs=OUTPUTS, patience=120, show=print):
        """Copy a run here. Returns True if every picture of the run is here or was fetched before."""
        listing = self.ask("/files?" + urllib.parse.urlencode({"run": run}))
        folder, bad, todo = outputs / run, [], []
        for file in listing["files"]:
            path = pathlib.PurePosixPath(file["name"])
            if path.is_absolute() or ".." in path.parts:
                raise SystemExit(f"Refused: strange file name {path}")
            target = folder / path
            if not file["sha256"] or not target.exists():
                todo.append((file, target))
            elif target.stat().st_size != file["size"]:
                bad.append(f"{path}: a different file is already here")
        folder.mkdir(parents=True, exist_ok=True)
        size = sum(f["size"] for f, _ in todo)
        if size > shutil.disk_usage(folder).free:
            raise SystemExit(f"Not enough space here for {size / 1e9:.1f} GB")
        show(f"{len(todo)} files, {size / 1e9:.2f} GB to copy")
        todo.sort(key=lambda t: t[0]["sha256"] is None)  # logs last, so that they know every picture
        for number, (file, target) in enumerate(todo, 1):
            if not self.fetch_file(run, file, target, patience, show):
                bad.append(
                    f"{file['name']}: checksum wrong twice, the copy on the Pi is damaged; take it from the camera's card"
                )
            elif number % 50 == 0:
                show(f"{number} of {len(todo)}")
        for line in bad:
            show(line)
        for name in listing["missing"]:
            show(f"{name}: not on the Pi, only on the camera's card")
        gone = [n for n in listing["cleared"] if not (folder / n).exists()]
        for name in gone:
            show(f"{name}: cleared from the Pi before and not here; it is on the camera's card")
        return not (bad or listing["missing"] or gone)

    def clear(self, run, outputs=OUTPUTS, show=print):
        """Remove the copies on the Pi whose bytes are here, by checksum of the files here. True if none had to stay."""
        listing = self.ask("/files?" + urllib.parse.urlencode({"run": run}))
        held = [f for f in listing["files"] if f["sha256"]]
        here = {f["name"]: digest(p) for f in held if (p := outputs / run / f["name"]).is_file()}
        fine = {f["name"]: here[f["name"]] for f in held if here.get(f["name"]) == f["sha256"]}
        done = self.ask("/clear", {"run": run, "files": fine}, timeout=60)["cleared"] if fine else []
        kept = [f["name"] for f in held if f["name"] not in done]
        show(f"{len(done)} copies removed from the Pi, {len(kept)} kept because they are not verified here")
        return not kept


def describe(s):
    job = s["job"]
    if not job:
        return "nothing run yet" + ("; motors in use by another program" if s["motors_in_use"] else "")
    lines = [f"{job['name']} {' '.join(job['args'])}: {job['state']}, started {job['started']}, ended {job['ended']}"]
    if s["progress"]:
        lines.append("progress: {} of {}".format(*s["progress"]))
    if s["pause_requested"]:
        lines.append("pause requested; it takes effect before the next tile or pose")
    if job.get("note"):
        lines.append(job["note"])
    if s["motors_in_use"] and job["state"] in ENDED:
        lines.append("motors in use by another program; stop ends it")
    return "\n".join(lines + ["  " + line for line in s["last_lines"]])


def send_stop(client):
    if not client.stop():
        raise SystemExit("STOP NOT CONFIRMED. Switch off the motor supply.")
    print("stopped")


def settings():
    folder = pathlib.Path(os.environ.get("RIG_HOME") or "~/.config/wemacro-rig").expanduser()
    try:
        return [(folder / name).read_text().strip() for name in ("address", "token")]
    except OSError as e:
        raise SystemExit(f"Missing {e.filename}; see the setup guide in DevLog-007") from None


def main():
    words = sys.argv[1:]
    known = ("status", "stop", "pause", "resume", "log", "camera", "runs", "fetch", "clear", *HAND, *RUNS)
    if not words or words[0] not in known:
        raise SystemExit(__doc__)
    client, (name, *args) = Client(*settings()), words
    if (
        (args and name in ("status", "stop", "pause", "resume", "camera", "runs"))
        or (name == "log" and args not in ([], ["--follow"]))
        or (name in ("fetch", "clear", "recopy") and len(args) != 1)
    ):
        raise SystemExit(__doc__)
    try:
        if name == "status":
            print(describe(client.ask("/status")))
        elif name == "stop":
            send_stop(client)
        elif name in ("pause", "resume"):
            client.ask(f"/{name}", post=True)
            print("it pauses before the next tile or pose" if name == "pause" else "going on")
        elif name == "log":
            job = client.ask("/status")["job"]
            if not job:
                raise SystemExit("nothing run yet")
            if args:
                client.follow(job["id"])
            else:
                print("\n".join(client.ask("/status")["last_lines"]))
        elif name == "camera":
            s = client.ask("/camera")
            print(f"camera: {s['phase']}, last error: {s['last_error']}")
        elif name == "runs":
            s = client.ask("/runs", timeout=20)
            for r in s["runs"]:
                counts = ", ".join(f"{r[k]} {k}" for k in ("copied", "missing", "cleared"))
                print(f"{r['run']}: {r['bytes'] / 1e9:.2f} GB; pictures: {counts}")
            print(
                f"free on the Pi: {s['free_gb']:.1f} GB, {s['reserve_gb']} kept in reserve" if s["runs"] else "no runs"
            )
        elif name in ("fetch", "clear"):
            run = args[0].rstrip("/").rsplit("/", 1)[-1]
            if not (client.fetch(run) if name == "fetch" else client.clear(run)):
                raise SystemExit(1)
        elif name in RUNS:
            client.start(name, args)
            print("started on the Pi; see: rig.py log --follow, rig.py stop")
        else:
            if name == "recopy":
                args = ["outputs/" + args[0].rstrip("/").rsplit("/", 1)[-1]]
            try:
                end = client.follow(client.start(name, args)["id"])
            except KeyboardInterrupt:
                send_stop(client)
                raise SystemExit(130) from None
            if end["state"] != "done":
                raise SystemExit(f"{name}: {end['state']}")
    except NoContact as e:
        raise SystemExit(
            f"No contact with the Pi: {e}. If a start was sent it may have arrived: rig.py status"
        ) from None
    except KeyboardInterrupt:
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
