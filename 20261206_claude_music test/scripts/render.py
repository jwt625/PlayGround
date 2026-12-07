"""Render song.yaml (+ optional remix overlays + --set overrides) to wav + mp3.

Usage:
  uv run python scripts/render.py                                    # base reconstruction
  uv run python scripts/render.py --remix config/remix/bright.yaml   # overlay(s), deep-merged in order
  uv run python scripts/render.py --set tempo_bpm=120 --set transpose=3 --set tracks.pad.level=0
  uv run python scripts/render.py --name myversion --stems
Outputs: outputs/render/<name>.mp3 and outputs/render/resolved/<name>.yaml (exact config used).
  --wav keeps a 24-bit wav next to the mp3; --no-mp3 writes only the wav (used by the fit/score scripts).
"""

from __future__ import annotations

import argparse
import copy
import subprocess
import zlib
import sys
from pathlib import Path

import librosa
import numpy as np
import pyloudnorm as pyln
import soundfile as sf
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import synth  # noqa: E402
from synth import SR  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def set_path(cfg: dict, path: str, value: str) -> None:
    keys = path.split(".")
    v = yaml.safe_load(value)
    if isinstance(v, str):
        try:
            v = float(v)  # PyYAML 1.1 reads 1e2 as a string
        except ValueError:
            pass
    d = cfg
    for k in keys[:-1]:
        d = d[int(k)] if isinstance(d, list) else d.setdefault(k, {})
    if isinstance(d, list):
        d[int(keys[-1])] = v
    else:
        d[keys[-1]] = v


def note(n: str | int | float) -> float:
    return float(n) if isinstance(n, (int, float)) else float(librosa.note_to_midi(n))


# ---------- pattern generators: score -> list of (start_s, dur_s, midi, vel) ----------
def all_sections(cfg: dict) -> list[str]:
    return sorted({s["section"] for s in cfg["progression"]})


def preroll(cfg: dict) -> float:
    return max(0.0, -cfg.get("start_offset_s", 0.0))


def segments(cfg: dict) -> list[dict]:
    spb = 60.0 / cfg["tempo_bpm"]
    bpb = cfg["beats_per_bar"]
    t = cfg.get("start_offset_s", 0.0) + preroll(cfg)
    out = []
    for seg in cfg["progression"]:
        dur = seg["bars"] * bpb * spb
        out.append({**seg, "t0": t, "dur": dur, "beats": seg["bars"] * bpb})
        t += dur
    return out


def gen_arp(seg: dict, p: dict, spb: float, rng: np.random.Generator) -> list:
    voicing = [note(n) for n in seg.get("arp", seg["chord"])]
    pcs = {int(round(v)) % 12 for v in voicing}
    floor = note(p.get("floor_by_section", {}).get(seg["section"], p.get("floor", "C3")))
    if voicing[0] >= floor:
        low = voicing[0]  # run starts on the voicing's first note
    else:  # lowest chord tone at or above the floor
        low = next(m for m in range(int(floor), int(floor) + 12) if m % 12 in pcs)
    # ascending run of chord tones starting at `low`
    run = []
    m = int(round(low))
    while len(run) < p.get("span", 6):
        if m % 12 in pcs:
            run.append(m)
        m += 1
    step = p.get("step_beats", 0.25) * spb
    nsteps = int(round(seg["beats"] / p.get("step_beats", 0.25)))
    groups = p.get("groups", [len(run)])
    seq = []
    for g in groups:
        seq += [(i, i == 0) for i in range(g)]
    notes = []
    for s in range(nsteps):
        idx, first = seq[(s + p.get("rotate", 0)) % len(seq)]  # rotate: phase of the group cycle in steps
        if p.get("order"):
            idx = p["order"][idx % len(p["order"])]
        if p.get("direction", "up") == "down":
            idx = len(run) - 1 - (idx % len(run))
        m = run[idx % len(run)] + 12 * (idx // len(run))
        vel = 0.75 + (p.get("accent", 0.0) if first else 0.0) + rng.normal(0, p.get("humanize_vel", 0.0))
        for lay in p.get("layers", [{"octave": 0, "level": 1.0}]):
            notes.append((seg["t0"] + s * step, step * p.get("gate", 0.8), m + 12 * lay["octave"], float(np.clip(vel * lay["level"], 0, 1.5))))
    return notes


def gen_hold(seg: dict, p: dict, spb: float, rng: np.random.Generator) -> list:
    src = seg.get(p.get("source", "bass"))
    if src is None:
        return []
    srcs = src if isinstance(src, list) else [src]
    out = []
    for n in srcs:
        for lay in p.get("layers", [{"octave": 0, "level": 1.0}]):
            out.append((seg["t0"], seg["dur"] * p.get("gate", 0.98), note(n) + 12 * lay["octave"], p.get("vel", 0.9) * lay["level"]))
    return out


def gen_chord(seg: dict, p: dict, spb: float, rng: np.random.Generator) -> list:
    return [(seg["t0"], seg["dur"] * p.get("gate", 0.97), note(n) + 12 * p.get("octave", 0), p.get("vel", 0.8)) for n in seg["chord"]]


def gen_pulse(seg: dict, p: dict, spb: float, rng: np.random.Generator) -> list:
    """Repeated notes of a source (bass/top/chord) on a rhythmic step grid. For remixes."""
    src = seg.get(p.get("source", "bass"))
    if src is None:
        return []
    srcs = src if isinstance(src, list) else [src]
    step = p.get("step_beats", 0.5) * spb
    hits = p.get("hits", None)  # optional list of 0/1 over one bar of steps
    nsteps = int(round(seg["beats"] / p.get("step_beats", 0.5)))
    out = []
    for s in range(nsteps):
        if hits and not hits[s % len(hits)]:
            continue
        for n in srcs:
            out.append((seg["t0"] + s * step, step * p.get("gate", 0.5), note(n) + 12 * p.get("octave", 0), p.get("vel", 0.9)))
    return out


GENERATORS = {"arp": gen_arp, "hold": gen_hold, "chord": gen_chord, "pulse": gen_pulse}


# ---------- drums (optional, for remixes) ----------
def drum_hit(kind: str, rng: np.random.Generator, p: dict) -> np.ndarray:
    if kind == "kick":
        n = int(0.45 * SR)
        t = np.arange(n) / SR
        f = p.get("kick_hz", 48) + 120 * np.exp(-t / 0.03)
        x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / p.get("kick_decay", 0.18))
    elif kind == "snare":
        n = int(0.3 * SR)
        t = np.arange(n) / SR
        x = 0.6 * synth.lp(rng.standard_normal(n), 7000) * np.exp(-t / 0.08) + 0.4 * np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.05)
    else:  # hat ("hat_decay" s; ~0.018 closed, ~0.12 open)
        dec = p.get("hat_decay", 0.018)
        n = int(min(1.0, 6 * dec + 0.02) * SR)
        t = np.arange(n) / SR
        x = synth.hp(rng.standard_normal(n), 7000) * np.exp(-t / dec)
    return np.stack([x, x])


def render_drums(cfg: dict, tr: dict, segs: list, total_n: int, rng: np.random.Generator) -> np.ndarray:
    spb = 60.0 / cfg["tempo_bpm"]
    p = tr["pattern"]
    step = p.get("step_beats", 0.25) * spb
    out = np.zeros((2, total_n))
    for seg in segs:
        if seg["section"] not in tr.get("sections", all_sections(cfg)):
            continue
        nsteps = int(round(seg["beats"] / p.get("step_beats", 0.25)))
        for kind in ("kick", "snare", "hat"):
            pat = p.get(kind)
            if not pat:
                continue
            for s in range(nsteps):
                v = float(pat[s % len(pat)])  # 0 = rest, other values = step gain
                if v:
                    x = drum_hit(kind, rng, p) * p.get(f"{kind}_level", 1.0) * v
                    i0 = int((seg["t0"] + s * step) * SR)
                    i1 = min(total_n, i0 + x.shape[1])
                    if i1 > i0:
                        out[:, i0:i1] += x[:, : i1 - i0]
    return out


# ---------- track render ----------
def render_track(cfg: dict, name: str, tr: dict, segs: list, total_n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    spb = 60.0 / cfg["tempo_bpm"]
    if tr["pattern"]["type"] == "drums":
        dry = render_drums(cfg, tr, segs, total_n, rng)
    else:
        gen = GENERATORS[tr["pattern"]["type"]]
        notes = []
        for seg in segs:
            if seg["section"] in tr.get("sections", all_sections(cfg)):
                notes += gen(seg, tr["pattern"], spb, rng)
        dry = np.zeros((2, total_n))
        cache: dict = {}
        for t0, dur, m, vel in notes:
            m += cfg.get("transpose", 0)
            if "patch" not in tr:
                raise SystemExit(f"track '{name}' has no patch")
            vel_filter = tr["patch"].get("filter", {}).get("vel_amt", 0.0) != 0.0
            key = (round(dur, 4), m, round(vel, 2) if vel_filter else None)
            # identical notes (arp repeats) are rendered once and reused
            if key not in cache:
                cache[key] = synth.render_note(m, dur, vel if vel_filter else 1.0, tr["patch"], rng)
            x = cache[key] * (1.0 if vel_filter else vel)
            i0 = int(t0 * SR)
            i1 = min(total_n, i0 + x.shape[1])
            if i1 > i0:
                dry[:, i0:i1] += x[:, : i1 - i0]
    lfo = tr.get("amp_lfo")
    if lfo:  # grid-synced tremolo: 0 dB at peak_phase, -depth_db half a period later
        period = lfo.get("period_beats", 0.25) * spb
        tt = np.arange(total_n) / SR - segs[0]["t0"]
        ph = (tt / period) % 1.0
        if lfo.get("shape", "sine") == "duck":
            g_db = -lfo.get("depth_db", 6.0) * np.exp(-ph / lfo.get("release", 0.25))
        else:
            g_db = -lfo.get("depth_db", 3.0) * 0.5 * (1 - np.cos(2 * np.pi * (ph - lfo.get("peak_phase", 0.5))))
        dry = dry * 10 ** (g_db / 20)
    fx = tr.get("fx", {})
    if "chorus" in fx:
        dry = synth.chorus(dry, **fx["chorus"])
    if "delay" in fx:
        d = dict(fx["delay"])
        tb = d.pop("time_beats", None)
        if tb is not None:
            d["time_s"] = tb * spb
        dry = synth.delay(dry, **d)
    eq = tr.get("eq", {})
    if eq.get("hp_hz"):
        dry = synth.hp(dry, eq["hp_hz"])
    if eq.get("lp_hz"):
        dry = synth.lp(dry, eq["lp_hz"])
    w = tr.get("width", 1.0)
    if w != 1.0:
        mid, side = (dry[0] + dry[1]) / 2, (dry[0] - dry[1]) / 2 * w
        dry = np.stack([mid + side, mid - side])
    gl, gr = synth.pan_gains(tr.get("pan", 0.0))
    dry = dry * np.array([[gl * np.sqrt(2)], [gr * np.sqrt(2)]]) * tr.get("level", 1.0)
    send = dry * fx.get("reverb_send", 0.0)
    return dry, send


def grid_signature(cfg: dict) -> tuple:
    return (float(cfg["tempo_bpm"]), cfg["beats_per_bar"], float(cfg.get("start_offset_s", 0.0)), float(cfg.get("tail_s", 0.0)), sum(s["bars"] for s in cfg["progression"]))


def soft_limit(x: np.ndarray, knee: float, ceiling: float) -> np.ndarray:
    """Identity below knee; tanh-compress |x| above knee so it never exceeds ceiling. Sample peak only."""
    a = np.abs(x)
    over = a > knee
    y = x.copy()
    r = ceiling - knee
    y[over] = np.sign(x[over]) * (knee + r * np.tanh((a[over] - knee) / r))
    return y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--song", default=str(ROOT / "config/song.yaml"))
    ap.add_argument("--remix", action="append", default=[], help="overlay yaml, deep-merged in order")
    ap.add_argument("--set", action="append", default=[], help="dotted.path=value (YAML value)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--stems", action="store_true")
    ap.add_argument("--unlock-grid", action="store_true", help="allow overlays/--set to change tempo, meter, offset, tail or total bars")
    ap.add_argument("--no-mp3", action="store_true", help="write only <name>.wav (no mp3)")
    ap.add_argument("--wav", action="store_true", help="also keep <name>.wav next to the mp3")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.song).read_text())
    base_grid = grid_signature(cfg)
    for r in args.remix:
        cfg = deep_merge(cfg, yaml.safe_load(Path(r).read_text()) or {})
    for s in args.set:
        k, v = s.split("=", 1)
        set_path(cfg, k, v)
    if cfg.get("lock_grid") and not args.unlock_grid and grid_signature(cfg) != base_grid:
        raise SystemExit(f"grid locked: {grid_signature(cfg)} != reference {base_grid} (use --unlock-grid to allow)")
    name = args.name or cfg.get("meta", {}).get("name", "render")
    if args.remix and not args.name:
        name += "__" + "__".join(Path(r).stem for r in args.remix)
    out_dir = ROOT / "outputs/render"
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(cfg.get("seed", 0))
    segs = segments(cfg)
    total_s = segs[-1]["t0"] + segs[-1]["dur"] + cfg.get("tail_s", 0.0)
    total_n = int(total_s * SR)
    pre_n = int(preroll(cfg) * SR)

    mix = np.zeros((2, total_n))
    rev_bus = np.zeros((2, total_n))
    stems = {}
    for name_t, tr in cfg["tracks"].items():
        if tr.get("mute") or tr.get("level", 1.0) == 0:
            continue
        trng = np.random.default_rng([cfg.get("seed", 0), zlib.crc32(name_t.encode())])
        dry, send = render_track(cfg, name_t, tr, segs, total_n, trng)
        mix += dry
        rev_bus += send
        stems[name_t] = dry
        print(f"track {name_t}: rms {20*np.log10(np.sqrt(np.mean(dry**2))+1e-12):.1f} dBFS")
    mix, rev_bus = mix[:, pre_n:], rev_bus[:, pre_n:]
    stems = {k: v[:, pre_n:] for k, v in stems.items()}
    total_s -= pre_n / SR
    mc = cfg["master"]
    mix += synth.reverb(rev_bus, **mc["reverb"])
    mix = synth.hp(mix, mc.get("hp_hz", 25))
    if mc.get("sweep"):  # master low-pass automation: [[bar, hz], ...], log-frequency interpolation
        bar_s = cfg["beats_per_bar"] * 60.0 / cfg["tempo_bpm"]
        pts = np.array(mc["sweep"], dtype=float)
        tt = np.arange(mix.shape[1]) / SR - cfg.get("start_offset_s", 0.0)
        cut = np.exp(np.interp(tt, pts[:, 0] * bar_s, np.log(pts[:, 1])))
        mix = np.stack([synth.svf_lp(mix[ch].copy(), cut, mc.get("sweep_q", 0.9)) for ch in range(2)])
    if mc.get("drive", 0) > 0:
        g = 1 + mc["drive"]
        pk = np.max(np.abs(mix)) + 1e-9
        mix = np.tanh(mix / pk * g) / np.tanh(g) * pk

    meter = pyln.Meter(SR)
    target = mc.get("target_lufs")
    if target is None:
        ref, rsr = librosa.load(str(ROOT / cfg["meta"]["reference"]), sr=SR, mono=False)
        target = meter.integrated_loudness(ref.T)
    for _ in range(4):  # gain to target, soft-limit sample peaks above the knee, re-measure
        mix *= 10 ** ((target - meter.integrated_loudness(mix.T)) / 20)
        if np.max(np.abs(mix)) <= 0.98:
            break
        mix = soft_limit(mix, knee=0.85, ceiling=0.98)
    print(f"loudness {meter.integrated_loudness(mix.T):.2f} LUFS (target {target:.2f}), peak {20*np.log10(np.max(np.abs(mix))):.2f} dBFS, {total_s:.2f} s")

    wav = out_dir / f"{name}.wav"
    sf.write(wav, mix.T, SR, subtype="PCM_24")
    (out_dir / "resolved").mkdir(exist_ok=True)
    (out_dir / "resolved" / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    if args.stems:
        sd = out_dir / f"{name}_stems"
        sd.mkdir(exist_ok=True)
        for k, v in stems.items():
            sf.write(sd / f"{k}.wav", (v / (np.max(np.abs(v)) + 1e-9) * 0.9).T, SR, subtype="PCM_24")
    out = wav
    if not args.no_mp3:
        out = out_dir / f"{name}.mp3"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-c:a", "libmp3lame", "-b:a", "320k", str(out)], check=True)
        if not args.wav:
            wav.unlink()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
