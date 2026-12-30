"""Read live frames from camera_link and score sharpness."""

import io
import time
import urllib.error
import urllib.request

import numpy as np
from PIL import Image


def frames(url: str, count: int, skip: int = 2, timeout: float = 8) -> np.ndarray:
    """Average of `count` new live frames, dropping the first `skip`."""
    got, total, last, end = -skip - 1, 0.0, None, time.time() + timeout
    while got < count:
        if time.time() > end:
            raise TimeoutError(f"live frames stopped after {max(got, 0)} of {count}")
        try:
            with urllib.request.urlopen(url + "/frame.jpg", timeout=3) as r:
                number, raw = r.headers["X-Frame"], r.read()
        except urllib.error.HTTPError:
            number = last
        if number == last:
            time.sleep(0.01)
            continue
        last, got = number, got + 1
        if got > 0:
            total = total + np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), float).mean(2)
    return total / count


def blur(a: np.ndarray, n: int) -> np.ndarray:
    """Box blur over n x n pixels."""
    c = np.pad(a, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return (c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]) / n**2


def sharpness(a: np.ndarray) -> float:
    """Fine detail energy relative to brightness squared."""
    fine, coarse = blur(a, 2)[2:-2, 2:-2], blur(a, 5)
    h, w = min(fine.shape[0], coarse.shape[0]), min(fine.shape[1], coarse.shape[1])
    return float(((fine[:h, :w] - coarse[:h, :w]) ** 2).mean() / max(a.mean(), 0.1) ** 2)
