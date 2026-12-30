"""Set exposure, sweep the rail, and stop at best focus.

Needs camera_link.py running. Live view is on only during the run.
Run: uv run --no-project --with bleak --with numpy --with pillow python scripts/autofocus.py
"""

import argparse
import asyncio
import datetime
import json
import math
import pathlib
import urllib.request

import numpy as np
from PIL import Image

from focus_metric import frames, sharpness
from rail import PULSES_PER_UM, Rail

ROOT = pathlib.Path(__file__).resolve().parent.parent
TAKE_UP = 240  # um below the target before every approach, to take up backlash
TRAVEL_LIMIT = 900  # um either side of the start; the working distance is 34 mm


class Camera:
    def __init__(self, url):
        self.url = url

    def post(self, path):
        with urllib.request.urlopen(urllib.request.Request(self.url + path, method="POST"), timeout=12) as r:
            return r.read()

    def live(self, seconds):
        self.post(f"/live?seconds={seconds}")

    def settings(self):
        return json.load(urllib.request.urlopen(self.url + "/settings", timeout=5))

    def set(self, **values):
        result = json.loads(self.post("/set?" + "&".join(f"{k}={v}" for k, v in values.items())))
        if any(rc != "0x2001" for rc in result.values()):
            raise RuntimeError(f"camera rejected {values}: {result}")

    def grab(self, count, skip=2):
        return frames(self.url, count, skip)


def describe(shutter, iso):
    t = 2 ** (-(shutter - 0x38) / 8)
    return f"{'1/%.0f' % (1 / t) if t < 0.4 else '%.1f' % t} s, ISO {100 * 2 ** ((iso - 0x48) / 8):.0f}"


def pick_exposure(shutters, isos, want):
    """Codes step 8 per stop. Slow the shutter to 1/30, raise ISO to 3200, then go further."""
    fast = [s for s in shutters if 0x60 <= s <= 0xA0] or shutters
    low = [i for i in isos if 0x48 <= i <= 0x70] or isos
    steps = [(s, min(low)) for s in fast] + [(min(fast), i) for i in low]
    steps += [(s, max(low)) for s in shutters if 0x50 <= s < 0x60]
    return min(steps, key=lambda p: (abs(p[1] - p[0] - want), p[1]))


async def expose(cam, log):
    now = cam.settings()
    shutter, iso = now["shutter"]["value"], now["iso"]["value"]
    shutters = [s for s in now["shutter"]["options"] if 0x50 <= s <= 0xA0] or [shutter]
    isos = [i for i in now["iso"]["options"] if 0x48 <= i <= 0x78] or [iso]
    log(f"exposure before: {describe(shutter, iso)}; battery code {now['battery']['value']}, mode {now['mode']['value']}")
    if len(shutters) == 1:
        log("shutter cannot be set in this camera mode (M is best); using ISO only")
    for _ in range(7):
        image = await asyncio.to_thread(cam.grab, 2, 4)
        bright = float(np.percentile(image, 99))
        log(f"{describe(shutter, iso)}: bright areas at {bright:.0f} of 255")
        if 120 <= bright <= 225:
            break
        stops = max(-3, min(4, 2.2 * math.log2(170 / max(bright, 2)))) if bright < 250 else -2
        s, i = pick_exposure(shutters, isos, iso - shutter + 8 * stops)
        if (s, i) == (shutter, iso):
            log("exposure is at its limit")
            break
        change = {k: v for k, v, old in (("shutter", s, shutter), ("iso", i, iso)) if v != old}
        await asyncio.to_thread(lambda c=change: cam.set(**c))
        shutter, iso = s, i
        await asyncio.sleep(0.5)
    return bright


async def sweep(cam, rail, start, stop, step, count, log):
    """Measure sharpness going forward only."""
    await rail.move_to(round((start - TAKE_UP) * PULSES_PER_UM), 0)
    points = []
    for um in np.arange(start, stop + step / 2, step):
        await rail.move_to(round(um * PULSES_PER_UM), 0.15)
        image = await asyncio.to_thread(cam.grab, count)
        points.append((float(um), sharpness(image)))
        log(f"{um:+7.1f} um  sharpness {points[-1][1]:.5f}")
    return points


def peak(points):
    """Best position from a parabola through the top point and its neighbours."""
    x, y = np.array(points).T
    i = int(y.argmax())
    if 0 < i < len(x) - 1:
        a, b, c = np.log(y[i - 1 : i + 2])
        if a - 2 * b + c < 0:
            return float(x[i] + 0.5 * (a - c) / (a - 2 * b + c) * (x[1] - x[0]))
    return float(x[i])


async def focus(cam, rail, log, span=200):
    """Return (position in um, coarse points, fine points, final image)."""
    centre, coarse = 0.0, []
    for _ in range(3):
        coarse += await sweep(cam, rail, centre - span, centre + span, 20, 2, log)
        coarse.sort()
        best = peak(coarse)
        if coarse[0][0] + 20 < best < coarse[-1][0] - 20:
            break
        centre = best + math.copysign(span + 20, best - centre)
        if abs(centre) + span + TAKE_UP > TRAVEL_LIMIT:
            raise RuntimeError("sharpness still rising at the travel limit; focus is outside the range")
        log(f"still getting sharper at the edge; searching around {centre:+.0f} um")
    values = [y for _, y in coarse]
    if max(values) < 1.15 * np.median(values):
        raise RuntimeError("no clear sharpness peak; image may be too dark or without detail")
    log(f"coarse best {best:+.1f} um")
    fine = await sweep(cam, rail, best - 24, best + 24, 3, 4, log)
    best = peak(fine)
    await rail.move_to(round((best - TAKE_UP) * PULSES_PER_UM), 0)
    await rail.move_to(round(best * PULSES_PER_UM), 0.3)
    image = await asyncio.to_thread(cam.grab, 8)
    top = max(y for _, y in fine)
    log(f"best focus {best:+.1f} um; final sharpness {sharpness(image) / top:.0%} of the sweep's best")
    return best, coarse, fine, image


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:47655")
    args = ap.parse_args()
    stamp = f"{datetime.datetime.now():%Y-%m-%d_%H%M%S}"
    out = ROOT / "outputs" / f"autofocus_{stamp}"
    out.mkdir(parents=True)

    def log(msg):
        line = f"{datetime.datetime.now().isoformat(timespec='milliseconds')} {msg}"
        print(line, flush=True)
        with (ROOT / "logs" / f"autofocus_{stamp}.log").open("a") as f:
            f.write(line + "\n")

    def save(name, image):
        Image.fromarray(np.clip(image, 0, 255).astype("uint8")).save(out / name, quality=95)

    cam = Camera(args.url)
    cam.settings()  # fail early if the camera program is not running
    async with Rail(TRAVEL_LIMIT, log) as rail:
        await rail.slow()
        try:
            cam.live(180)
            await expose(cam, log)
            save("before.jpg", await asyncio.to_thread(cam.grab, 4))
            best, coarse, fine, image = await focus(cam, rail, log)
            save("after.jpg", image)
            (out / "sweep.json").write_text(json.dumps({"best_um": best, "coarse": coarse, "fine": fine}, indent=1))
            log(f"saved in outputs/{out.name}")
        finally:
            cam.live(0)
            log("live view off")


if __name__ == "__main__":
    asyncio.run(main())
