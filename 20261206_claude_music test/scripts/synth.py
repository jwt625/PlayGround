"""Small numpy/numba synth engine: oscillators, envelopes, filters, effects, voice rendering.

Everything is stereo float64 at SR. Patches are plain dicts (from YAML).
"""

from __future__ import annotations

import numpy as np
from numba import njit
from scipy.signal import fftconvolve, butter, sosfilt

SR = 48000


# ---------- oscillators ----------
@njit(cache=True)
def _polyblep(t: float, dt: float) -> float:
    if t < dt:
        t /= dt
        return t + t - t * t - 1.0
    if t > 1.0 - dt:
        t = (t - 1.0) / dt
        return t * t + t + t + 1.0
    return 0.0


@njit(cache=True)
def osc_kernel(freq: np.ndarray, wave: int, phase0: float, pw: float) -> np.ndarray:
    """wave: 0 sine, 1 saw, 2 square, 3 triangle. freq per sample (Hz)."""
    n = freq.shape[0]
    out = np.empty(n)
    ph = phase0
    tri = 0.0
    for i in range(n):
        dt = freq[i] / SR
        if wave == 0:
            out[i] = np.sin(2 * np.pi * ph)
        elif wave == 1:
            out[i] = 2.0 * ph - 1.0 - _polyblep(ph, dt)
        else:
            v = 1.0 if ph < pw else -1.0
            v += _polyblep(ph, dt)
            p2 = ph + 1.0 - pw
            p2 -= np.floor(p2)
            v -= _polyblep(p2, dt)
            if wave == 2:
                out[i] = v - (2.0 * pw - 1.0)  # remove the pulse-width DC offset
            else:  # leaky-integrated square -> triangle
                tri = dt * 4.0 * v + (1 - dt * 0.5) * tri
                out[i] = tri
        ph += dt
        ph -= np.floor(ph)
    return out


WAVES = {"sine": 0, "saw": 1, "square": 2, "tri": 3}


def noise(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.standard_normal(n)


# ---------- envelopes ----------
def adsr(n_gate: int, n_total: int, a: float, d: float, s: float, r: float) -> np.ndarray:
    """Linear attack, exponential decay/release. Times in s. Gate length n_gate samples."""
    env = np.zeros(n_total)
    na = max(1, int(a * SR))
    t = np.arange(n_total)
    env_on = np.where(t < na, t / na, s + (1 - s) * np.exp(-(t - na) / max(d * SR / 4.6, 1)))  # d = time to -40 dB toward s
    g = min(n_gate, n_total)
    env[:g] = env_on[:g]
    lvl = env_on[g - 1] if g > 0 else 0.0
    if n_total > g:
        tr = np.arange(n_total - g)
        env[g:] = lvl * np.exp(-tr / max(r * SR / 4.6, 1))  # r = time to -40 dB
    return env


# ---------- filters ----------
@njit(cache=True)
def svf_lp(x: np.ndarray, cutoff: np.ndarray, q: float) -> np.ndarray:
    """TPT state-variable low-pass, per-sample cutoff (Hz). q ~0.5..10."""
    n = x.shape[0]
    y = np.empty(n)
    ic1 = 0.0
    ic2 = 0.0
    k = 1.0 / q
    for i in range(n):
        fc = min(max(cutoff[i], 20.0), SR * 0.45)
        g = np.tan(np.pi * fc / SR)
        a1 = 1.0 / (1.0 + g * (g + k))
        a2 = g * a1
        a3 = g * a2
        v3 = x[i] - ic2
        v1 = a1 * ic1 + a2 * v3
        v2 = ic2 + a2 * ic1 + a3 * v3
        ic1 = 2 * v1 - ic1
        ic2 = 2 * v2 - ic2
        y[i] = v2
    return y


def hp(x: np.ndarray, fc: float, order: int = 2) -> np.ndarray:
    sos = butter(order, fc, "hp", fs=SR, output="sos")
    return sosfilt(sos, x, axis=-1)


def lp(x: np.ndarray, fc: float, order: int = 2) -> np.ndarray:
    sos = butter(order, min(fc, SR * 0.45), "lp", fs=SR, output="sos")
    return sosfilt(sos, x, axis=-1)


# ---------- effects ----------
@njit(cache=True)
def _delay_pingpong(xl: np.ndarray, xr: np.ndarray, d: int, fb: float, damp: float) -> tuple:
    n = xl.shape[0]
    bl = np.zeros(d)
    br = np.zeros(d)
    yl = np.zeros(n)
    yr = np.zeros(n)
    sl = 0.0
    sr_ = 0.0
    idx = 0
    for i in range(n):
        ol = bl[idx]
        orr = br[idx]
        sl = sl + damp * (ol - sl)
        sr_ = sr_ + damp * (orr - sr_)
        yl[i] = sl
        yr[i] = sr_
        bl[idx] = 0.5 * (xl[i] + xr[i]) + fb * sr_  # cross-feed -> ping-pong
        br[idx] = fb * sl
        idx += 1
        if idx >= d:
            idx = 0
    return yl, yr


def delay(x: np.ndarray, time_s: float, feedback: float, damp_hz: float, mix: float) -> np.ndarray:
    d = max(1, int(time_s * SR))
    damp = 1 - np.exp(-2 * np.pi * damp_hz / SR)
    yl, yr = _delay_pingpong(x[0], x[1], d, feedback, damp)
    return x + mix * np.stack([yl, yr])


@njit(cache=True)
def _chorus(x: np.ndarray, base: float, depth: float, rate: float, phase: float) -> np.ndarray:
    n = x.shape[0]
    y = np.empty(n)
    maxd = int(base + depth) + 4
    buf = np.zeros(maxd + 1)
    w = 0
    for i in range(n):
        buf[w] = x[i]
        dl = base + depth * np.sin(2 * np.pi * rate * i / SR + phase)
        rp = w - dl
        while rp < 0:
            rp += maxd + 1
        i0 = int(rp)
        fr = rp - i0
        i1 = i0 + 1
        if i1 > maxd:
            i1 = 0
        y[i] = buf[i0] * (1 - fr) + buf[i1] * fr
        w += 1
        if w > maxd:
            w = 0
    return y


def chorus(x: np.ndarray, depth_ms: float = 3.0, rate_hz: float = 0.4, mix: float = 0.5) -> np.ndarray:
    base = 12e-3 * SR
    dep = depth_ms * 1e-3 * SR
    yl = _chorus(x[0], base, dep, rate_hz, 0.0)
    yr = _chorus(x[1], base, dep, rate_hz, np.pi / 2)
    return (1 - mix * 0.5) * x + mix * np.stack([yl, yr])


_IR_CACHE: dict = {}


def reverb_ir(decay_s: float, predelay_s: float, damp_hz: float, seed: int = 7) -> np.ndarray:
    key = (round(decay_s, 3), round(predelay_s, 4), round(damp_hz), seed)
    if key in _IR_CACHE:
        return _IR_CACHE[key]
    rng = np.random.default_rng(seed)
    n = int((decay_s * 1.2 + predelay_s) * SR)
    t = np.arange(n) / SR
    env = np.exp(-6.9 * np.maximum(t - predelay_s, 0) / decay_s) * (t >= predelay_s)
    # fade-in of diffuse field over 30 ms
    env *= np.clip((t - predelay_s) / 0.03, 0, 1)
    ir = rng.standard_normal((2, n)) * env
    # frequency-dependent decay: progressively low-pass later parts (approx by blending)
    ir_lp = lp(ir, damp_hz, 1)
    w = np.clip(t / decay_s, 0, 1)
    ir = ir * (1 - w) + ir_lp * w
    ir = hp(ir, 120, 1)
    ir /= np.sqrt(np.sum(ir**2) / 2)
    _IR_CACHE[key] = ir
    return ir


def reverb(x: np.ndarray, decay_s: float, predelay_s: float = 0.02, damp_hz: float = 5000) -> np.ndarray:
    ir = reverb_ir(decay_s, predelay_s, damp_hz)
    y = np.stack([fftconvolve(x[0], ir[0])[: x.shape[1]], fftconvolve(x[1], ir[1])[: x.shape[1]]])
    return y


def pan_gains(p: float) -> tuple[float, float]:
    a = (p + 1) * np.pi / 4
    return float(np.cos(a)), float(np.sin(a))


# ---------- voice ----------
def midi_hz(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


def render_note(midi: float, dur_s: float, vel: float, patch: dict, rng: np.random.Generator) -> np.ndarray:
    """One note -> stereo buffer (2, n). Gate = dur_s, buffer includes release."""
    amp = patch.get("amp", {})
    a, d, s, r = amp.get("a", 0.005), amp.get("d", 0.2), amp.get("s", 0.7), amp.get("r", 0.2)
    n_gate = max(1, int(dur_s * SR))
    n = n_gate + int(1.5 * r * SR) + 1  # release buffer reaches -60 dB
    env = adsr(n_gate, n, a, d, s, r)
    nf = min(int(0.005 * SR), n)
    env[-nf:] *= np.linspace(1, 0, nf)

    vib = patch.get("vibrato", {})
    t = np.arange(n) / SR
    vib_cents = vib.get("depth_cents", 0.0) * np.clip((t - vib.get("delay_s", 0.0)) / max(vib.get("fade_s", 0.3), 1e-3), 0, 1)
    vib_cents = vib_cents * np.sin(2 * np.pi * vib.get("rate_hz", 5.0) * t + rng.uniform(0, 2 * np.pi))
    glide = patch.get("pitch_env_cents", 0.0) * np.exp(-t / max(patch.get("pitch_env_s", 0.02), 1e-4))

    out = np.zeros((2, n))
    for o in patch.get("osc", [{"wave": "saw"}]):
        voices = int(o.get("voices", 1))
        det = o.get("detune_cents", 0.0)
        spread = o.get("spread", 0.0)
        lvl = o.get("level", 1.0) / np.sqrt(voices)
        base = midi + 12 * o.get("octave", 0) + o.get("semi", 0)
        for v in range(voices):
            off = 0.0 if voices == 1 else det * (2 * v / (voices - 1) - 1)
            f = midi_hz(base) * 2 ** ((off + vib_cents + glide) / 1200)
            if o.get("wave") == "noise":
                sig = noise(n, rng)
            else:
                sig = osc_kernel(f, WAVES[o.get("wave", "saw")], rng.uniform(0, 1) if o.get("free_phase", True) else 0.0, o.get("pw", 0.5))
            p = 0.0 if voices == 1 else spread * (2 * v / (voices - 1) - 1)
            gl, gr = pan_gains(p)
            out[0] += lvl * gl * sig
            out[1] += lvl * gr * sig

    flt = patch.get("filter")
    if flt:
        fe = flt.get("env", {})
        fenv = adsr(n_gate, n, fe.get("a", 0.001), fe.get("d", 0.2), fe.get("s", 0.0), fe.get("r", 0.2))
        keytrack = flt.get("keytrack", 0.0)
        cut0 = flt.get("cutoff", 2000.0) * 2 ** (keytrack * (midi - 60) / 12) * (0.6 + 0.4 * vel) ** flt.get("vel_amt", 0.0)
        cutoff = cut0 * 2 ** (flt.get("env_oct", 0.0) * fenv)
        q = flt.get("q", 0.707)
        for ch in range(2):
            out[ch] = svf_lp(out[ch], cutoff, q)
            if flt.get("poles", 2) == 4:
                out[ch] = svf_lp(out[ch], cutoff, 0.707)
    drive = patch.get("drive", 0.0)
    if drive > 0:
        out = np.tanh(out * (1 + drive)) / np.tanh(1 + drive)
    return out * env * vel
