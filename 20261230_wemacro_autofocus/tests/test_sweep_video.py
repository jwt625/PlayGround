"""Video from live frames: frame rate, length and size, without camera or rail."""

import io
import json
import subprocess

import numpy as np
import sweep_video as sv
from PIL import Image


def test_video_keeps_real_time(tmp_path):
    frames = []
    for i in range(32):  # 2 s at 16 frames per second
        raw = io.BytesIO()
        Image.fromarray(np.full((640, 960, 3), 4 * i, "uint8")).save(raw, "JPEG")
        frames.append((10 + i / 16, raw.getvalue()))
    um = sv.positions([t for t, _ in frames], 10.5, 11.5, -100, 300)
    assert um[0] == -100 and um[-1] == 300 and abs(um[16] - 100) < 1
    sv.encode(frames, um, tmp_path / "v.mp4", 30, 1)
    cmd = "ffprobe -v error -show_streams -of json " + str(tmp_path / "v.mp4")
    info = json.loads(subprocess.run(cmd.split(), capture_output=True, check=True).stdout)["streams"][0]
    assert (info["width"], info["height"], info["pix_fmt"]) == (1080, 720, "yuv420p")
    assert abs(float(info["duration"]) - 31 / 16) < 0.1
