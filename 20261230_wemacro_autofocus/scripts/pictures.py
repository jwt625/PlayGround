"""Temporary copies of the pictures in a run's folder, on the computer that runs tile_run or splat_run.

The camera's own card keeps every picture; nothing here or in camera_link.py can delete from it. pictures.jsonl in the
run folder has one line per change, the last one per file counts:
  missing  taken, no complete copy here (also written before every copy starts, so a crash leaves a trace)
  copied   complete copy here, with its size and SHA-256
  cleared  copy removed here after it was verified on the Mac (rig.py clear)
A failed copy never causes another picture. Copy again: this file with the run folder, while the camera is connected.

Run: python scripts/pictures.py outputs/tile_run_...
"""

import argparse
import datetime
import hashlib
import json
import os
import pathlib
import shutil

import stage as xy
import yaml

LIST = "pictures.jsonl"
SUFFIX = {"jpeg": ".JPG", "raw": ".CR2"}


def settings():
    raw = yaml.safe_load((xy.CONFIG / "pi.yaml").read_text())["storage"]
    return {k: raw[k]["v"] for k in ("jpeg_mb", "raw_mb", "margin", "reserve_gb", "fetch_mb_s")}


def free_gb(folder):
    return shutil.disk_usage(folder).free / 1e9


def describe(count):
    s = settings()
    each = ", ".join(f"{count * s[f'{k}_mb'] / 1000:.1f} GB as {k.upper()}" for k in SUFFIX)
    return f"copies of {count} pictures: about {each}. Copy time is not measured and not in the time above"


def check_space(folder, count, kind):
    """Raise ValueError if the copies of a run may not fit."""
    s, free = settings(), free_gb(folder)
    need = count * s[f"{kind}_mb"] * s["margin"] / 1000
    if free - need < s["reserve_gb"]:
        raise ValueError(
            f"{count} {kind.upper()} pictures need up to {need:.1f} GB here and {s['reserve_gb']} GB have to stay free; "
            f"{free:.1f} GB are free. Fetch and clear earlier runs, or run without --download"
        )


async def space_point(folder, log, wait_s=2):
    """Wait here, motors holding, while less than the reserve is free. rig.py fetch and clear make room."""
    reserve = settings()["reserve_gb"]
    if free_gb(folder) >= reserve:
        return
    log(f"paused: storage low, under {reserve} GB free; fetch and clear make room")
    while free_gb(folder) < reserve:
        await xy.asyncio.sleep(wait_s)
    log("continuing: enough storage again")


def read(folder):
    """The last entry of every file."""
    path, last = folder / LIST, {}
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue  # cut off by a crash
        last[entry["file"]] = last.get(entry["file"], {}) | entry
    return last


def note(folder, name, state, **more):
    entry = {"time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "file": name, "state": state}
    path = folder / LIST
    with path.open("ab+") as f:
        cut = f.tell() and os.pread(f.fileno(), 1, f.tell() - 1) != b"\n"  # a line cut off by a crash
        f.write(b"\n" * bool(cut) + json.dumps(entry | more).encode() + b"\n")
        f.flush()
        os.fsync(f.fileno())


def copy(camera, folder, name, handle, size, log, again=False):
    """Copy one picture from the camera. False, with a note in the list, if that fails."""
    target = folder / pathlib.PurePosixPath(name).name
    part = target.with_name(target.name + ".part")
    if not again:
        note(folder, name, "missing", handle=handle, size=size, reason="copy not finished")
    try:
        data = camera.read(handle, size, name, again)
        if len(data) != size:
            raise OSError(f"{len(data)} of {size} bytes arrived")
        with part.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(part, target)
    except (OSError, RuntimeError) as e:  # camera, network or storage; the picture itself is safe
        part.unlink(missing_ok=True)
        log(f"{name} not copied, it is on the camera's card: {e}")
        try:
            note(folder, name, "missing", reason=str(e))
        except OSError:
            pass  # storage full: the line written before the copy stands
        return False
    note(folder, name, "copied", size=size, sha256=hashlib.sha256(data).hexdigest())
    return True


def after_shot(camera, folder, kind, result, log):
    """Copy the picture just taken."""
    name = result["file"]
    if not name.upper().endswith(SUFFIX[kind]):
        raise RuntimeError(
            f"the camera saves {name}, the run was planned for {kind.upper()}; resume with the right --download"
        )
    if name in read(folder) or (folder / name).exists():
        raise RuntimeError(f"{name} is already in the run folder: the camera started its numbering again")
    copy(camera, folder, name, result["handle"], result["size"], log)


def copy_missing(camera, folder, log):
    """Try the missing ones again. Returns the names still missing."""
    todo = [e for e in read(folder).values() if e["state"] == "missing"]
    left = [e["file"] for e in todo if not copy(camera, folder, e["file"], e["handle"], e["size"], log, again=True)]
    if todo:
        log(f"{len(todo) - len(left)} of {len(todo)} missing pictures copied")
    if left:
        log("only on the camera's card: " + ", ".join(left))
    return left


def main():
    from tile_run import Camera

    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=pathlib.Path)
    ap.add_argument("--url", default="http://127.0.0.1:47655")
    args = ap.parse_args()
    if not (args.folder / LIST).exists():
        raise SystemExit("This run has no list of copied pictures")
    if copy_missing(Camera(args.url), args.folder, print):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
