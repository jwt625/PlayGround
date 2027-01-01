"""Film the live view while the rail moves through focus in one go, and make a 720p video.

Needs camera_link.py running. Live view is on only during the sweep. Takes no pictures.
Records in either direction, from the end nearest to the rail, and leaves the rail at the other end.
Positions count from the zero of the scene; --zero-here sets it at the start of a new scene.
Run: uv run --no-project --with bleak --with numpy --with pillow python scripts/sweep_video.py --low -650 --high 890
"""

import argparse
import asyncio
import datetime
import io
import json
import pathlib
import subprocess
import threading
import time
import urllib.request

import autofocus as af
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rail import PULSES_PER_UM, Rail, last_position, save_position, starts_low

ROOT = pathlib.Path(__file__).resolve().parent.parent
FONT = "/System/Library/Fonts/Helvetica.ttc"
SIZE = (1080, 720)


class Recorder(threading.Thread):
    """Keeps every new live frame with its arrival time."""

    def __init__(self, url):
        super().__init__(daemon=True)
        self.url, self.frames, self.on = url, [], True

    def run(self):
        last = None
        while self.on:
            try:
                with urllib.request.urlopen(self.url + "/frame.jpg", timeout=3) as r:
                    number, raw = r.headers["X-Frame"], r.read()
            except OSError:
                number = last
            if number == last:
                time.sleep(0.01)
                continue
            last = number
            self.frames.append((time.monotonic(), raw))


def positions(times, start, end, low, high):
    """Rail position at each frame time, for a steady move from start to end."""
    return np.interp(times, [start, end], [low, high])


def encode(frames, um, out, fps, speed):
    """Fixed frame rate; each output frame is the latest live frame at that moment."""
    times = np.array([t for t, _ in frames])
    ticks = np.arange(times[0], times[-1], speed / fps)
    index = np.searchsorted(times, ticks, side="right") - 1
    font = ImageFont.truetype(FONT, 22)
    cmd = ["ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % SIZE, "-r", str(fps)]
    cmd += ["-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    ffmpeg = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    shown, image = None, None
    for i in index:
        if i != shown:
            image = Image.open(io.BytesIO(frames[i][1])).convert("RGB").resize(SIZE, Image.LANCZOS)
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, SIZE[1] - 34, 118, SIZE[1]), fill="black")
            draw.text((10, SIZE[1] - 29), f"{um[i] / 1000:+.2f} mm", fill="white", font=font)
            shown = i
        ffmpeg.stdin.write(image.tobytes())
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise RuntimeError("ffmpeg failed")


async def wait_for_frames(cam, log, tries=8):
    """Live view on, and new frames arriving. The link may have gone quiet during a long move."""
    for left in range(tries, 0, -1):
        try:
            cam.live(180)
            await asyncio.to_thread(cam.grab, 2, 8)
            return
        except (TimeoutError, OSError) as e:
            if left == 1:
                raise
            log(f"no live frames yet ({e}); waiting for the camera link")
            await asyncio.sleep(5)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:47655")
    ap.add_argument("--low", type=float, default=-650)
    ap.add_argument("--high", type=float, default=890)
    ap.add_argument("--limit", type=float, default=af.TRAVEL_LIMIT, help="um from the zero of the scene; over 900 only with his go")
    ap.add_argument("--zero-here", action="store_true", help="new scene: count from where the rail is now")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--speed", type=float, default=1, help="playback speed")
    args = ap.parse_args()
    if args.low - af.TAKE_UP < -args.limit or args.high + af.TAKE_UP > args.limit:
        raise SystemExit(f"sweep with take-up is outside the {args.limit:.0f} um limit")
    if (args.high - args.low) / 200 > 160:
        raise SystemExit("sweep is longer than the live view time limit; split it")
    stamp = f"{datetime.datetime.now():%Y-%m-%d_%H%M%S}"
    out = ROOT / "outputs" / f"sweep_video_{stamp}"
    out.mkdir(parents=True)

    def log(msg):
        line = f"{datetime.datetime.now().isoformat(timespec='milliseconds')} {msg}"
        print(line, flush=True)
        with (ROOT / "logs" / f"sweep_video_{stamp}.log").open("a") as f:
            f.write(line + "\n")

    cam = af.Camera(args.url)
    cam.settings()
    if args.zero_here:
        save_position(0)
    up = starts_low(args.low, args.high, last_position() / PULSES_PER_UM)
    first, last = (args.low, args.high) if up else (args.high, args.low)
    async with Rail(args.limit, log, go_on=True) as rail:
        await rail.slow()
        await rail.move_to(round((first + (-af.TAKE_UP if up else af.TAKE_UP)) * PULSES_PER_UM), 0)
        await rail.move_to(round(first * PULSES_PER_UM))
        recorder = Recorder(args.url)
        try:
            await wait_for_frames(cam, log)
            recorder.start()
            await asyncio.sleep(0.5)
            start = time.monotonic()
            await rail.move_to(round(last * PULSES_PER_UM), 0)
            end = time.monotonic()
            await asyncio.sleep(0.5)
        finally:
            recorder.on = False
            cam.live(0)
            log(f"live view off; rail stays at {rail.pos / PULSES_PER_UM:+.0f} um")
    frames = recorder.frames
    um = positions([t for t, _ in frames], start, end, first, last)
    (out / "frames").mkdir()
    for i, (_, raw) in enumerate(frames if up else frames[::-1]):  # files always from low to high
        (out / "frames" / f"{i:04d}.jpg").write_bytes(raw)
    gap = max(b[0] - a[0] for a, b in zip(frames, frames[1:]))
    log(f"{len(frames)} frames, longest gap {gap:.2f} s, move {end - start:.1f} s")
    (out / "positions_um.json").write_text(json.dumps(np.round(um if up else um[::-1], 1).tolist()))
    encode(frames, um, out / "focus_sweep_720p.mp4", args.fps, args.speed)
    log(f"saved outputs/{out.name}/focus_sweep_720p.mp4")


if __name__ == "__main__":
    asyncio.run(main())
