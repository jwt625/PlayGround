"""Trim LIGO's open strain files for GW150914 to 16 s at 2048 samples per second for the browser.

Input: H-H1_LOSC_4_V2-1126259446-32.txt.gz and L-L1_... from https://gwosc.org/s/events/GW150914/ (CC BY 4.0), saved
as tmp/ligo/H-H1.txt.gz and tmp/ligo/L-L1.txt.gz. Output: float32, units of 1e-21, first sample at GPS 1126259454.
"""

import gzip
from pathlib import Path

import numpy as np
from scipy.signal import decimate

ROOT = Path(__file__).resolve().parent.parent
for name in ("H-H1", "L-L1"):
    with gzip.open(ROOT / f"tmp/ligo/{name}.txt.gz", "rt") as f:
        x = np.loadtxt(f)
    y = decimate(x * 1e21, 2, ftype="fir", zero_phase=True)[8 * 2048 : 24 * 2048]
    (y - y.mean()).astype("<f4").tofile(ROOT / f"web/x/ligo-2015-data/{name[2:]}.bin")
    print(name, y.shape, y.std())
