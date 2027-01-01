"""Take one focus stack with the rail, then copy its pictures (RAW and JPEG) from the camera.

Pictures first, copies after. progress.jsonl has one line per picture; pictures.jsonl one per copied file, with
SHA-256. The camera's card keeps everything. If the camera link drops it waits and goes on from the same position.
Stops at any other error with the rail back at its start; --resume skips pictures already taken, --copy only copies.
Needs camera_link.py running with live view off, camera in M.

Run: uv run --no-project --with bleak --with numpy --with pillow --with pyyaml --with ticlib --with pyusb \
     python scripts/stack_run.py --low -10700 --high 4700 --step 200 --limit 11000 [--dry-run]
"""

import argparse
import asyncio
import datetime
import json
import pathlib
import time
import urllib.request

import pictures
from autofocus import TAKE_UP, TRAVEL_LIMIT
from rail import PULSES_PER_UM, Rail, starts_low
from tile_run import Camera, CameraError, read_log

ROOT = pathlib.Path(__file__).resolve().parent.parent


LINK_LOST = ("connection failed", "camera is not ready:", "did not take the request")
MAX_DROPS = 8


def positions(low, high, step):
    return [round(low + i * step, 1) for i in range(int((high - low) / step + 1e-6) + 1)]


def record(folder, **entry):
    with (folder / "progress.jsonl").open("a") as f:
        f.write(json.dumps({"time": datetime.datetime.now().isoformat(timespec="seconds")} | entry) + "\n")


async def ready(camera, wait_s=90):
    """Wait for the camera link, and keep the camera awake from here on."""
    end = time.monotonic() + wait_s
    while True:
        try:
            await asyncio.to_thread(camera.check)
            return camera._json_text("/awake?seconds=1800")
        except CameraError:
            if time.monotonic() > end:
                raise
            await asyncio.sleep(2)


class StackCamera(Camera):
    def _json_text(self, path):
        with urllib.request.urlopen(urllib.request.Request(self.url + path, method="POST"), timeout=10) as r:
            return r.read()


async def take_stack(plan, folder, rail, camera, log, first=None):
    """All pictures still to take, or with `first` only the one planned nearest to that position."""
    done = {r["um"] for r in read_log(folder) if r["event"] == "picture"}
    todo = [um for um in plan["positions_um"] if um not in done]
    log(f"{len(done)} pictures taken before, {len(todo)} to take")
    if first is not None:
        todo = sorted(todo, key=lambda um: abs(um - first))[:1]
    if not todo:
        return
    at = rail.pos / PULSES_PER_UM
    up = starts_low(todo[0], todo[-1], at)
    todo = todo if up else todo[::-1]
    before = todo[0] + (-TAKE_UP if up else TAKE_UP)
    log(f"rail at {at:+.0f} um; pictures from {todo[0]:+.0f} to {todo[-1]:+.0f} um")
    drops = 0
    await ready(camera)
    try:
        await asyncio.to_thread(camera.allow, len(todo))
        await rail.move_to(round(before * PULSES_PER_UM), 0)
        await ready(camera)
        for n, um in enumerate(todo, 1):
            await rail.move_to(round(um * PULSES_PER_UM), plan["settle_s"])
            if n % 20 == 0:
                await asyncio.to_thread(camera._json_text, "/awake?seconds=1800")
            result = await asyncio.to_thread(camera.shoot)
            while not result["ok"] and drops < MAX_DROPS and any(m in result["message"] for m in LINK_LOST):
                drops += 1  # at worst this position gets a second picture
                record(folder, event="link_lost", um=um, message=result["message"])
                log(f"camera link lost at {um:+.0f} um ({drops} of {MAX_DROPS}); waiting for it")
                await ready(camera)
                await asyncio.to_thread(camera.allow, len(todo) - n + 1)
                result = await asyncio.to_thread(camera.shoot)
            if not result["ok"]:
                record(folder, event="failed", um=um, message=result["message"])
                raise CameraError(result["message"])
            record(folder, event="picture", um=um, files=result["files"], seconds=result["seconds"])
            log(f"{n} of {len(todo)}  {um:+.0f} um  {', '.join(f['name'] for f in result['files'])}")
    finally:
        await asyncio.to_thread(camera.allow, 0)
        # no way back: the position is kept, and the next pass starts from here
        log(f"rail stays at {rail.pos / PULSES_PER_UM:+.0f} um")


def copy_all(camera, folder, log):
    """Copy every file of the stack that is not here yet. Returns the names still missing."""
    files = [f for r in read_log(folder) if r["event"] == "picture" for f in r["files"]]
    have = {n for n, e in pictures.read(folder).items() if e["state"] == "copied" and (folder / n).exists()}
    todo, begin, total = [f for f in files if f["name"] not in have], time.monotonic(), 0
    log(f"{len(have)} files copied before, {len(todo)} to copy, {sum(f['size'] for f in todo) / 1e9:.2f} GB")
    left = []
    for n, f in enumerate(todo, 1):
        camera._json_text("/awake?seconds=600")
        if pictures.copy(camera, folder, f["name"], f["handle"], f["size"], log):
            total += f["size"]
        else:
            left.append(f["name"])
            if len(left) > 2:
                left += [g["name"] for g in todo[n:]]
                break
        if n % 10 == 0 or n == len(todo):
            rate = total / (time.monotonic() - begin)
            rest = sum(g["size"] for g in todo[n:]) / max(rate, 1) / 60
            log(f"{n} of {len(todo)} files, {rate / 1e6:.2f} MB/s, about {rest:.0f} min left")
    camera._json_text("/awake?seconds=0")
    log(f"copy {'complete' if not left else 'not complete, missing: ' + ', '.join(left)}")
    return left


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--low", type=float)
    ap.add_argument("--high", type=float)
    ap.add_argument("--step", type=float, default=200)
    ap.add_argument("--settle", type=float, default=1.0, help="s after each rail step")
    ap.add_argument("--limit", type=float, default=TRAVEL_LIMIT, help="um from the zero of the scene; over 900 only with his go")
    ap.add_argument("--first", type=float, metavar="UM", help="take only the picture nearest here, to check it")
    ap.add_argument("--resume", type=pathlib.Path, metavar="FOLDER")
    ap.add_argument("--copy", type=pathlib.Path, metavar="FOLDER", help="only copy; the rail stays still")
    ap.add_argument("--no-copy", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--url", default="http://127.0.0.1:47655")
    args = ap.parse_args()
    camera = StackCamera(args.url)
    folder = args.resume or args.copy
    if folder:
        plan = json.loads((folder / "plan.json").read_text())
    elif args.low is None or args.high is None or args.high <= args.low:
        raise SystemExit("give --low and --high, or --resume, or --copy")
    else:
        plan = {"positions_um": positions(args.low, args.high, args.step), "settle_s": args.settle}
        plan["limit_um"] = args.limit
    low, high = plan["positions_um"][0], plan["positions_um"][-1]
    if low - TAKE_UP < -plan["limit_um"] or high + TAKE_UP > plan["limit_um"]:
        raise SystemExit(f"stack with take-up is outside the {plan['limit_um']:.0f} um limit")
    count = len(plan["positions_um"])
    print(f"{count} pictures, {low:+.0f} to {high:+.0f} um; {pictures.describe(count)}")
    pictures.check_space(ROOT / "outputs", count, "raw")
    if args.dry_run:
        return
    stamp = f"{datetime.datetime.now():%Y-%m-%d_%H%M%S}"
    if not folder:
        folder = ROOT / "outputs" / f"stack_{stamp}"
        folder.mkdir()
        (folder / "plan.json").write_text(json.dumps(plan, indent=1))

    def log(msg):
        line = f"{datetime.datetime.now().isoformat(timespec='milliseconds')} {msg}"
        print(line, flush=True)
        with (ROOT / "logs" / f"stack_run_{stamp}.log").open("a") as f:
            f.write(line + "\n")

    log(f"folder outputs/{folder.name}")
    if not args.copy:
        async with Rail(plan["limit_um"], lambda m: None if "reply" in m or m.startswith("at ") else log(m), True) as rail:
            await rail.slow()
            await take_stack(plan, folder, rail, camera, log, args.first)
    if not args.no_copy:
        await ready(camera)
        if await asyncio.to_thread(copy_all, camera, folder, log):
            raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
