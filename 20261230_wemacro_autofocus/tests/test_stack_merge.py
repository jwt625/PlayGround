"""Merge of a synthetic tilted stack with growing image size: the result has to match the sharp scene."""

import cv2
import numpy as np
import stack_merge as sm


def test_merge_recovers_the_sharp_scene(tmp_path):
    rng, h, w = np.random.default_rng(3), 800, 1200
    noise = [cv2.resize(rng.random((h // k, w // k, 3)).astype("float32"), (w, h)) for k in (4, 12, 40)]
    scene = np.clip(sum(noise) / 3 * 300 - 25, 0, 255)
    um, frames = np.arange(-3000, 3001, 500.0), []
    x = (np.arange(w) - w / 2) / w * 6000  # focus runs left to right
    for i, z in enumerate(um):
        image, sigma = np.zeros_like(scene), np.abs(x - z) / 250
        layers = [cv2.GaussianBlur(scene, (0, 0), s) if s else scene for s in range(13)]
        for c in range(w):
            image[:, c] = layers[min(12, int(sigma[c]))][:, c]
        size = -0.0048 * (z - um[-1]) / 1000  # frames nearer the sample look larger
        inverse = np.linalg.inv(sm.matrix([-size, 0, 0.002 * i, 0]))
        p = sm.params(inverse)
        image = sm.warp(image, p) + rng.normal(0, 1, scene.shape)
        path = tmp_path / f"{i}.jpg"
        cv2.imwrite(str(path), np.clip(image, 0, 255), [cv2.IMWRITE_JPEG_QUALITY, 96])
        frames.append((float(z), path))
    lines = []
    out, depth = sm.merge(frames, 1, lines.append)
    print(lines)
    inner = np.s_[40:-40, 60:-60]
    # the result sits in the geometry of the last frame
    last = sm.warp(scene, sm.params(np.linalg.inv(sm.matrix([0, 0, 0.002 * (len(um) - 1), 0]))))
    error = np.abs(out - last)[inner].mean()
    single = min(np.abs(cv2.imread(str(p)).astype(float) - last)[inner].mean() for _, p in frames)
    print("error", error, "best single frame", single)
    assert error < 6 and error < single / 2
    middle = depth[depth.shape[0] // 2]
    assert abs(np.median(middle[:30]) + 3000) < 800 and abs(np.median(middle[-30:]) - 3000) < 800


def test_shift_of_a_single_picture_is_followed():
    """The rail wobbles: up to 2.5 px at full size against a smooth curve, seen in a real stack."""
    rng = np.random.default_rng(5)
    scene = cv2.GaussianBlur(rng.random((600, 900)).astype("float32"), (0, 0), 3) * 200
    um = np.arange(0, 2400, 150.0)
    true = np.array([[0.0048 * (um[-1] - z) / 1000, 0, *rng.normal(0, 0.6, 2)] for z in um])
    true[:, 2:] -= true[-1, 2:]
    frames = [sm.warp(scene, sm.params(np.linalg.inv(sm.matrix([*p[:2], *p[2:] / 900])))) for p in true]
    grays = [f + rng.normal(0, 0.2, scene.shape).astype("float32") for f in frames]
    lines = []
    fit = sm.align(list(um), grays, lines.append)
    centre = fit[:, 2:] * 900
    print(lines, np.abs(centre - true[:, 2:]).max())
    assert np.abs(centre - true[:, 2:]).max() < 0.1


def test_lamp_changes_are_evened_out():
    rng = np.random.default_rng(1)
    scene = cv2.GaussianBlur(rng.random((300, 450)).astype("float32"), (0, 0), 5) * 200
    lamp = np.array([1, 1.12, 0.95, 1.05, 1])
    gain = sm.gains([scene * np.float32(v) for v in lamp], np.zeros((5, 4)))
    assert np.ptp(gain * lamp) < 0.02 and gain.max() == 1


def test_no_rim_beyond_the_values_of_the_frames():
    """A tall bright block over a dark board with traces, never sharp in the same frame."""
    board, block = np.full((480, 720, 3), 40, "float32"), np.zeros((480, 720, 3), "float32")
    board[:, ::60] = board[:, 1::60] = board[:, 2::60] = 90
    block[150:330, 250:470] = 1
    frames = []
    for n in range(8):
        a, b = (cv2.GaussianBlur(x, (0, 0), 0.3 + 5 * d) for x, d in ((block, n), (board, 7 - n)))
        frames.append(a * 200 + (1 - a) * b)
    merger = sm.Merger(board.shape)
    for n, f in enumerate(frames):
        merger.add(f, n)
    out, low, high = merger.result(), np.min(frames, 0), np.max(frames, 0)
    beyond = np.maximum(low - out, out - high).max(2)
    print("beyond the frames: worst", beyond.max(), "share over 3", (beyond > 3).mean())
    assert (beyond > 3).mean() < 0.01 and beyond.max() < 15


def test_hot_sensor_pixels_are_told_from_the_scene():
    rng = np.random.default_rng(2)
    mosaics = [rng.normal(1500, 12, (400, 600)) for _ in range(9)]
    for n, m in enumerate(mosaics):
        m[101, 203] += 700
        m[300, 100 + 3 * n] += 2000  # a glint that moves with the picture
    mosaics = [m.astype("uint16") for m in mosaics]
    assert np.argwhere(sm.hot_pixels(mosaics)).tolist() == [[101, 203]]
    assert abs(int(sm.around(mosaics[0])[101, 203]) - 1500) < 20
