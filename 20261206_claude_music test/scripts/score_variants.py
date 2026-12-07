"""Render candidate overrides and report every comparison metric side by side.

Usage: uv run python scripts/score_variants.py --cand "name=set1;set2" [--cand ...]
Metrics: per-note profile error (fit_tone), chroma corr, onset-envelope corr, mel MAE, side/mid, band deltas.
Appends results to outputs/analysis/score_variants.jsonl.
"""
import argparse, json, subprocess, sys, datetime
from pathlib import Path
import yaml
sys.path.insert(0, str(Path(__file__).parent))
from fit_tone import profile, err  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SCR = ROOT / "outputs/render/_score"
ap = argparse.ArgumentParser(); ap.add_argument("--cand", action="append", default=[]); args = ap.parse_args()
cands = [("current", [])] + [(c.split("=", 1)[0], [x for x in c.split("=", 1)[1].split(";") if x]) for c in args.cand]
cfg0 = yaml.safe_load((ROOT / "config/song.yaml").read_text())
R = profile(str(ROOT / "SonOfFlynn_loop1x.mp3"), cfg0)
print(f"{'variant':26s} prof  chroma onset  melMAE S/M   | intro bands sub/bass/lm/mid/hi | main bands")
for name, sets in cands:
    a = ["uv", "run", "python", str(ROOT / "scripts/render.py"), "--no-mp3", "--name", "_score"]
    for s in sets:
        a += ["--set", s]
    subprocess.run(a, check=True, capture_output=True)
    cfg = yaml.safe_load((SCR.parent / "resolved" / "_score.yaml").read_text())
    X = profile(str(SCR.with_suffix(".wav")), cfg)
    out = ROOT / "outputs/render/_score_cmp"
    subprocess.run(["uv", "run", "python", str(ROOT / "scripts/compare.py"), str(ROOT / "SonOfFlynn_loop1x.mp3"), str(SCR.with_suffix(".wav")), "--out", str(out)], check=True, capture_output=True)
    m = json.loads((out / "metrics.json").read_text())
    b = list(m["band_db_render_minus_ref"].values())
    row = {"t": datetime.datetime.now().isoformat(timespec="seconds"), "variant": name, "sets": sets, "profile_err_db": round(err(R, X, range(len(R))), 2),
           "chroma": m["chroma_corr_mean"], "onset": m["onset_env_corr"], "mel_mae": m["mel_db_mae"], "side_mid": m["side_to_mid_db"]["render"], "bands": m["band_db_render_minus_ref"]}
    with open(ROOT / "outputs/analysis/score_variants.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"{name:26s} {row['profile_err_db']:.2f}  {row['chroma']:.3f}  {row['onset']:.3f}  {row['mel_mae']:.2f}  {row['side_mid']:+.1f} | "
          + "/".join(f"{v:+.0f}" for v in b[0].values()) + " | " + "/".join(f"{v:+.0f}" for v in b[1].values()), flush=True)
for p in (SCR.with_suffix(".wav"), SCR.parent / "resolved" / "_score.yaml"):
    p.unlink(missing_ok=True)
import shutil; shutil.rmtree(ROOT / "outputs/render/_score_cmp", ignore_errors=True)
print("ref side/mid -5.13")
