"""Merge a focus stack: align the frames, then keep the sharpest detail at every scale (Laplacian pyramid).

Works on the JPEGs of a stack_run folder, or with --raw on the RAW files at full size (adds --with rawpy); frames not copied yet are left out and named. Frames are aligned pair by
pair. If pairs two steps apart confirm the results, each frame keeps its own; if not, a smooth curve over the rail
position replaces them.
Everything is mapped onto the frame nearest the sample, which has the smallest field, so all frames cover the result.

Run: uv run --no-project --with opencv-python-headless --with numpy python scripts/stack_merge.py outputs/stack_... [--scale 0.5]
"""  # noqa: E501

import argparse
import concurrent.futures
import json
import pathlib
import time

import cv2
import numpy as np

SMALL = 0.25  # size used for alignment
HOT = 60  # RAW counts of 16383 above the surroundings, in every picture looked at
CONFIRMED = 0.5  # full-size pixels at the edge, to trust the shift measured for a single picture
GROWTH = 0.0048  # relative image size per mm toward the sample, measured in live view


def load_list(folder, kind=".JPG"):
    """(um, path) in rail order, and the names that are not here."""
    got, missing = {}, []
    for line in (folder / "progress.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["event"] == "picture":
            name = next(f["name"] for f in r["files"] if f["name"].upper().endswith(kind))
            got[r["um"]] = folder / name
    frames = sorted(got.items())
    missing = [p.name for _, p in frames if not p.exists()]
    return [(um, p) for um, p in frames if p.exists()], missing


def around(mosaic):
    """Median of the 5 x 5 nearest sensor pixels of the same colour."""
    out = np.empty_like(mosaic)
    for y, x in np.ndindex(2, 2):
        out[y::2, x::2] = cv2.medianBlur(np.ascontiguousarray(mosaic[y::2, x::2]), 5)
    return out


def hot_pixels(mosaics):
    """Sensor pixels above their surroundings in every picture; each would draw a dotted line across the merge."""
    lowest = None
    for m in mosaics:
        over = m.astype("float32") - around(m)
        lowest = over if lowest is None else np.minimum(lowest, over)
    return lowest > HOT


class Raw:
    """RAW files, all developed with the white balance of one; brightness as shot, 16 bit precision."""

    def __init__(self, paths, log=print, headroom=1.0):
        import rawpy

        self.open = rawpy.imread
        with self.open(str(paths[len(paths) // 2])) as raw:
            self.balance = raw.camera_whitebalance
            black = raw.black_level_per_channel[0]
            # a fixed white point; the default lets the converter pick one per picture, and bright gold clips in red
            self.white = None if headroom == 1 else round(black + (raw.white_level - black) * headroom)
        turns = {self.turn(p) for p in paths}  # a camera looking down flips its orientation tag between pictures
        self.flip = turns.pop() if len(turns) == 1 else 0
        if turns:
            log("orientation tags differ between the pictures: all kept as the sensor sees them")
        self.hot = hot_pixels(self.mosaic(p) for p in paths[:: max(1, len(paths) // 9)])
        log(f"{self.hot.sum()} hot sensor pixels repaired")

    def turn(self, path):
        with self.open(str(path)) as raw:
            return raw.sizes.flip

    def mosaic(self, path):
        with self.open(str(path)) as raw:
            return raw.raw_image_visible.copy()

    def read(self, path, half=False):
        with self.open(str(path)) as raw:
            raw.raw_image_visible[self.hot] = around(raw.raw_image_visible)[self.hot]
            rgb = raw.postprocess(user_wb=self.balance, no_auto_bright=True, output_bps=16, half_size=half,
                                  user_flip=self.flip, user_sat=self.white)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).astype("float32") / 257


def matrix(p):
    """Similarity (log scale, angle, x, y) about the centre as a 3 x 3 matrix."""
    s, c, n = np.exp(p[0]), np.cos(p[1]), np.sin(p[1])
    return np.array([[s * c, -s * n, p[2]], [s * n, s * c, p[3]], [0, 0, 1]])


def params(m):
    size = 0.5 * np.log(m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0])
    return np.array([size, np.arctan2(m[1, 0] - m[0, 1], m[0, 0] + m[1, 1]),
                     m[0, 2], m[1, 2]])  # fmt: skip


def pair(a, b, mm):
    """Similarity taking points of a (nearer the sample by mm) to points of b, in pixels from the centre."""
    centre = np.eye(3)
    centre[:2, 2] = (a.shape[1] - 1) / 2, (a.shape[0] - 1) / 2
    start = centre @ matrix([-GROWTH * mm, 0, 0, 0]) @ np.linalg.inv(centre)
    stop = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-6)
    cc, w = cv2.findTransformECC(a, b, start[:2].astype("float32"), cv2.MOTION_AFFINE, stop, None, 5)
    return params(np.linalg.inv(centre) @ np.vstack([w, [0, 0, 1]]) @ centre), cc


def align(um, grays, log):
    """Per frame the similarity from the last frame to it, in units of the image width."""
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        gaps = [(um[i + 1] - um[i]) / 1000 for i in range(len(um) - 1)]
        pairs = list(pool.map(pair, grays[1:], grays[:-1], gaps))
        skips = list(pool.map(pair, grays[2:], grays[:-2], [a + b for a, b in zip(gaps, gaps[1:])]))
    total, chain = np.eye(3), [np.zeros(4)]
    for p, _ in reversed(pairs):
        total = matrix(p) @ total
        chain.append(params(total))
    chain = np.array(chain[::-1])
    z = (np.array(um) - um[-1]) / 1000
    degree = min(4, max(1, len(um) // 6))
    basis = np.stack([z**k for k in range(1, degree + 1)], 1)  # zero at the last frame
    fit = basis @ np.linalg.lstsq(basis, chain, rcond=None)[0]
    half = np.array([grays[0].shape[1] / 2, grays[0].shape[1] / 2, 1, 1]) / SMALL
    off = np.abs(chain - fit) * half
    log(f"alignment: lowest match {min(c for _, c in pairs):.3f}; size change {np.exp(chain[0, 0]) - 1:+.2%}; "
        f"distance of single results from the smooth curve, full-size pixels at the edge: median "
        f"{np.median(off.max(1)):.1f}, worst {off.max():.1f}")  # fmt: skip
    if skips:  # a real shift of one picture shows up in both ways of measuring it, an error does not
        both = [params(matrix(a[0]) @ matrix(b[0])) for a, b in zip(pairs, pairs[1:])]
        error = np.abs(np.array([s for s, _ in skips]) - both) * half
        real = error.max() < CONFIRMED
        log(f"pairs two steps apart differ by up to {error.max():.2f} px: "
            + ("shift of every single picture used" if real else "smooth curve used"))  # fmt: skip
        fit = chain if real else fit
    fit = fit.copy()
    fit[:, 2:] /= grays[0].shape[1]
    return fit


def warp(image, p):
    h, w = image.shape[:2]
    c = np.eye(3)
    c[:2, 2] = (w - 1) / 2, (h - 1) / 2
    m = c @ matrix([p[0], p[1], p[2] * w, p[3] * w]) @ np.linalg.inv(c)
    flags = cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP
    return cv2.warpAffine(image, m[:2], (w, h), flags=flags, borderMode=cv2.BORDER_REPLICATE)


def gains(grays, fit):
    """Factor per frame that evens out the lamp: steps of up to 12 % were seen between two pictures. At most 1."""
    out, last = [1.0], None
    for n in range(len(grays) - 1, -1, -1):  # from the last frame, whose geometry the others are mapped to
        blur = cv2.GaussianBlur(warp(grays[n], fit[n]), (0, 0), grays[n].shape[1] / 75)
        tiles = cv2.resize(blur, (48, 32))[3:-3, 3:-3] + 0.5
        if last is not None:
            out.append(out[-1] * float(np.median(last / tiles)))
        last = tiles
    return np.array(out[::-1]) / max(out)


class Merger:
    """Running best of all frames, so only one frame is in memory at a time."""

    COARSE = 0.1  # own weight of a level against the finer ones, so coarse levels follow the frame with fine detail

    def __init__(self, shape, window=1.5):
        self.window = window  # pixels at each level over which sharpness is compared
        self.levels = max(3, int(np.log2(min(shape[:2]) / 24)))
        self.best, self.energy = [None] * self.levels, [None] * self.levels
        self.base = self.weight = self.index = self.low = self.high = None

    def add(self, image, number):
        down, finer = image.astype("float32"), None
        for k in range(self.levels):
            small = cv2.pyrDown(down)
            detail = down - cv2.pyrUp(small, dstsize=(down.shape[1], down.shape[0]))
            power = cv2.GaussianBlur((detail**2).sum(2), (0, 0), self.window)
            if finer is not None:
                power = self.COARSE * power + cv2.pyrDown(finer)
            finer = power
            if k == 0:  # darkest and brightest value any frame has here
                self.low = small.copy() if self.low is None else np.minimum(self.low, small)
                self.high = small.copy() if self.high is None else np.maximum(self.high, small)
            if self.best[k] is None:
                self.best[k], self.energy[k] = detail, power
                if k == 2:
                    self.index = np.zeros(power.shape, "uint16")
            else:
                better = power > self.energy[k]
                self.best[k][better], self.energy[k][better] = detail[better], power[better]
                if k == 2:
                    self.index[better] = number
            if k == self.levels - 1:
                share = cv2.pyrDown(power)[..., None] ** 2 + 1e-6  # coarsest level: mean, the sharper the heavier
                self.base = small * share if self.base is None else self.base + small * share
                self.weight = share if self.weight is None else self.weight + share
            down = small

    def result(self):
        out = self.base / self.weight
        for detail in reversed(self.best):
            out = cv2.pyrUp(out, dstsize=(detail.shape[1], detail.shape[0])) + detail
        # levels taken from different frames can add up to a dark or bright rim no frame has: pull those back
        small = cv2.pyrDown(out)
        out += cv2.pyrUp(np.clip(small, self.low, self.high) - small, dstsize=(out.shape[1], out.shape[0]))
        return np.clip(out, 0, 255)


def develop(image):
    """Lift the shadows and keep the highlights; 8 bit."""
    x = image / 255
    top = x.max(2, keepdims=True)
    y = x * (np.log1p(1.2 * top) / np.log1p(1.2) / np.maximum(top, 1e-4))
    return np.clip(y * 255 + 0.5, 0, 255).astype("uint8")


def merge(frames, scale, log, raw=None, window=1.5):
    cv2.setNumThreads(6)
    um = [u for u, _ in frames]

    def small(path):
        if raw:
            gray = cv2.resize(raw.read(path, half=True).mean(2), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        else:
            gray = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_4).astype("float32")
        return cv2.GaussianBlur(gray, (0, 0), 1.5)

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        grays = list(pool.map(small, [p for _, p in frames]))
    fit, begin, merger = align(um, grays, log), time.monotonic(), None
    gain = gains(grays, fit)
    log(f"brightness of the frames evened out by factors {gain.min():.2f} to {gain.max():.2f}")

    def prepare(n):
        image = raw.read(frames[n][1]) if raw else cv2.imread(str(frames[n][1]))
        if scale != 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return warp(image, fit[n]) * np.float32(gain[n])

    ahead = 3  # frames prepared in advance; each holds up to 0.3 GB
    with concurrent.futures.ThreadPoolExecutor(ahead) as pool:
        queue = [pool.submit(prepare, n) for n in range(min(ahead, len(frames)))]
        for n in range(len(frames)):
            image = queue.pop(0).result()
            if n + ahead < len(frames):
                queue.append(pool.submit(prepare, n + ahead))
            merger = merger or Merger(image.shape, window)
            merger.add(image, n)
            if n % 10 == 9:
                log(f"{n + 1} of {len(frames)} merged, {(time.monotonic() - begin) / (n + 1):.1f} s each")
    return merger.result(), np.array(um)[merger.index]


def follow(folder, scale):
    """Keep merged/live.jpg up to date until every picture of the stack is here."""
    out, seen = folder / "merged", 0
    out.mkdir(exist_ok=True)
    while True:
        frames, missing = load_list(folder)
        if len(frames) > max(seen, 1):
            begin, seen = time.monotonic(), len(frames)
            image, _ = merge(frames, scale, lambda m: None)
            cv2.imwrite(str(out / "live.part.jpg"), develop(image), [cv2.IMWRITE_JPEG_QUALITY, 93])
            (out / "live.part.jpg").replace(out / "live.jpg")
            took = time.monotonic() - begin
            print(f"{time.strftime('%H:%M:%S')} {seen} frames in live.jpg, {took:.0f} s", flush=True)
        if not missing:
            return
        time.sleep(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=pathlib.Path)
    ap.add_argument("--scale", type=float, default=1)
    ap.add_argument("--raw", action="store_true", help="from the RAW files, at the sensor's full size")
    ap.add_argument("--name", default="", help="added to the file names, to keep an earlier merge")
    ap.add_argument("--window", type=float, default=1.5,
                    help="pixels over which sharpness is compared; 4 keeps faint texture on dark parts")
    ap.add_argument("--headroom", type=float, default=1,
                    help="with --raw: develop darker by this factor, so that white balance does not clip bright gold")
    ap.add_argument("--follow", action="store_true", help="merge again as pictures arrive, into merged/live.jpg")
    args = ap.parse_args()
    if args.follow:
        return follow(args.folder, args.scale)
    frames, missing = load_list(args.folder, ".CR2" if args.raw else ".JPG")
    print(f"{len(frames)} frames here, {len(missing)} not copied yet", flush=True)
    if len(frames) < 2:
        raise SystemExit("nothing to merge yet")
    raw = Raw([p for _, p in frames], headroom=args.headroom) if args.raw else None
    image, depth = merge(frames, args.scale, lambda m: print(m, flush=True), raw, args.window)
    out = args.folder / "merged"
    out.mkdir(exist_ok=True)
    name = ("raw_" if args.raw else "") + f"{len(frames)}_frames" + ("" if args.scale == 1 else f"_{args.scale:g}x")
    name += f"_{args.name}" if args.name else ""
    if args.name and (out / f"stack_{name}.tif").exists():
        raise SystemExit(f"stack_{name}.tif is already there")
    cv2.imwrite(str(out / f"stack_{name}.tif"), (image * 257).astype("uint16"))
    cv2.imwrite(str(out / f"stack_{name}.jpg"), develop(image), [cv2.IMWRITE_JPEG_QUALITY, 95])
    span = (depth - depth.min()) / max(np.ptp(depth), 1) * 255
    cv2.imwrite(str(out / f"position_{name}.png"), cv2.applyColorMap(span.astype("uint8"), cv2.COLORMAP_VIRIDIS))
    print(f"saved {out}/stack_{name}.jpg", flush=True)


if __name__ == "__main__":
    main()
