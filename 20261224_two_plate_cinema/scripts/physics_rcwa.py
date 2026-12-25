# ruff: noqa: E501
"""Rigorous 1D check of the thin-relief approximation: Fourier modal method, glass to air, normal incidence.

Relief: 16 levels of pixels 4 um wide, periodic over 64 um, walls vertical. TE = electric field along the grooves.
TM uses the inverse factorisation rule (Lalanne and Morris 1996, Li 1996). Fields are matched from the exit side
inwards in the stable form of Moharam et al. 1995. Compared with exp(2 pi i level / 16) times the Fresnel factor.
Limits: grooves in one direction only, a single plate, periodic, normal incidence. Then the measured error is
injected into the two-plate model as a fixed random complex error per pixel (both groove directions, both plates).

Usage: physics_rcwa.py rigorous | inject <reel>
"""

import json
import sys

import numpy as np
import scipy.linalg as sl
from physics_lib import OUT, WL, Stack, save, show, silica

n = silica(WL)
STEP = WL / 16 / (n - 1)
PIX = 4.0


def solve(lev, pol, M):
    """Flux-normalised transmitted amplitudes for orders -M..M and total reflected plus transmitted power."""
    lam = len(lev) * PIX
    o = np.arange(-M, M + 1)
    kx = o * WL / lam
    kz2 = np.sqrt(1 - kx**2 + 0j)
    kz1 = np.sqrt(n * n - kx**2 + 0j)
    g2, g1 = -1j * kz2, -1j * kz1  # forward wave = exp(-g k0 z)
    if pol == "TM":
        g1 = g1 / n**2
    F, G, T = np.eye(len(o), dtype=complex), -np.diag(g2), np.eye(len(o), dtype=complex)
    dm = np.arange(0, 2 * M + 1)
    sinc = np.exp(-2j * np.pi * dm[:, None] * (np.arange(len(lev)) + 0.5)[None] / len(lev)) \
        * np.sinc(dm / len(lev))[:, None] / len(lev)
    for m in range(15, 0, -1):
        glass = lev >= m
        c = sinc @ np.where(glass, n * n, 1.0)
        ci = sinc @ np.where(glass, 1 / n**2, 1.0)
        eps = sl.toeplitz(c, c.conj())
        if pol == "TE":
            q2, W = sl.eigh(np.diag(kx**2) - eps)
            Wi, PW = W.conj().T, W
        else:
            P = sl.toeplitz(ci, ci.conj())
            B = kx[:, None] * sl.inv(eps) * kx[None] - np.eye(len(o))
            q2, W = sl.eigh((B + B.conj().T) / 2, P)
            PW = P @ W
            Wi = PW.conj().T
        q = np.where(q2 < 0, -1j * np.sqrt(np.abs(q2)), np.sqrt(np.abs(q2)))
        X = np.exp(-q * 2 * np.pi / WL * STEP)
        Vi_G = (W.conj().T @ G) / q[:, None]
        WF = Wi @ F
        a, b = (WF + Vi_G) / 2, (WF - Vi_G) / 2
        bi = sl.inv(b)
        Q = X[:, None] * (a @ bi) * X[None]
        F, G = W @ (np.eye(len(o)) + Q), (PW * q[None]) @ (Q - np.eye(len(o)))
        T = T @ (bi * X[None])
    rhs = np.zeros(len(o), complex)
    rhs[M] = 2 * g1[M]
    t = sl.solve(g1[:, None] * F - G, rhs)
    ref = F @ t
    ref[M] -= 1
    t = T @ t
    y2 = kz2.real
    y1 = kz1.real / (n**2 if pol == "TM" else 1)
    amp = t * np.sqrt(y2 / y1[M])
    return amp, float((np.abs(amp) ** 2).sum()), float((np.abs(ref) ** 2 * y1 / y1[M]).sum())


def thin(lev, M):
    o = np.arange(-M, M + 1)
    c = (np.exp(2j * np.pi * lev / 16)[None] * np.exp(-2j * np.pi * o[:, None] * (np.arange(len(lev)) + 0.5) / len(lev))
         ).sum(1) * np.sinc(o / len(lev)) / len(lev)
    return c * np.sqrt(1 - ((n - 1) / (n + 1)) ** 2)


def compare(a, b, lam):
    """Error of the thin model b against a after the best common factor and best reference plane."""
    M = (len(a) - 1) // 2
    f = np.arange(-M, M + 1) / lam
    kz = np.sqrt(np.maximum(1 / WL**2 - f**2, 0))
    pix = np.abs(f) < 1 / (2 * PIX)
    best = max((np.abs(np.vdot(b[pix] * np.exp(2j * np.pi * (kz[pix] - 1 / WL) * z), a[pix])), z)
                for z in np.arange(-3, 3.01, 0.05))[1]
    bb = b * np.exp(2j * np.pi * (kz - 1 / WL) * best)
    out = {"best_plane_um": round(float(best), 2)}
    c = np.vdot(bb[pix], a[pix]) / np.vdot(bb[pix], bb[pix])
    out["common_factor_abs"] = round(float(abs(c)), 4)
    out["error_power_within_pixel_band"] = round(float((np.abs(a - c * bb)[pix] ** 2).sum()
                                                       / (np.abs(c * bb)[pix] ** 2).sum()), 5)
    return out


def rigorous():
    res = {"relief_step_um": round(STEP, 5), "full_relief_um": round(15 * STEP, 4), "checks": {}, "blazed": [], "random": []}
    M = 320
    f = (2 * n / (n + 1)) ** 2 / n
    for pol in ("TE", "TM"):
        _, t, r = solve(np.zeros(16), pol, 40)
        res["checks"][f"flat {pol}: transmitted, Fresnel, sum"] = [round(t, 6), round(f, 6), round(t + r, 6)]
    rng = np.random.default_rng(3)
    rnd = rng.integers(0, 16, 16)
    for pol in ("TE", "TM"):
        a, t, r = solve(rnd, pol, 220)
        b, t2, r2 = solve(rnd, pol, M)
        c, t3, r3 = solve(rnd, pol, 460)
        dif = lambda p, q: round(float(np.linalg.norm(p - q) / np.linalg.norm(q)), 5)  # noqa: E731
        res["checks"][f"convergence {pol}: 441 vs 921, 641 vs 921 orders, energy"] = [
            dif(a, c[240:-240]), dif(b, c[140:-140]), round(t3 + r3, 6)]
    show(res["checks"])
    for step in (1, 2, 4, 8):
        lev = (np.arange(16) * step) % 16
        th = thin(lev, M)
        row = {"levels_per_pixel": step, "period_um": 64 / step, "deflection_deg": round(
            float(np.degrees(np.arcsin(WL * step / 64))), 2), "first_order_thin_with_fresnel": round(float(
                abs(th[M + step]) ** 2), 4)}
        for pol in ("TE", "TM"):
            a, t, r = solve(lev, pol, M)
            row[pol] = {"first_order": round(float(abs(a[M + step]) ** 2), 4), "transmitted": round(t, 4),
                        "energy_sum": round(t + r, 5)}
        res["blazed"].append(row)
        show(row)
    for seed in range(4):
        lev = np.random.default_rng(100 + seed).integers(0, 16, 16)
        th = thin(lev, M)
        row = {"seed": 100 + seed}
        for pol in ("TE", "TM"):
            a, t, r = solve(lev, pol, M)
            row[pol] = {"transmitted": round(t, 4), "energy_sum": round(t + r, 5), **compare(a, th, 64.0)}
        res["random"].append(row)
        show(row)
    e = [q[p]["error_power_within_pixel_band"] for q in res["random"] for p in ("TE", "TM")]
    res["error_power_mean_max"] = [round(float(np.mean(e)), 5), round(float(np.max(e)), 5)]
    save("rcwa", res)


def inject(reel):
    rc = json.loads((OUT / "rcwa.json").read_text())
    s = Stack(reel, 3)
    rows = [{"error_power_per_plate": 0.0, **s.case()}]
    show(rows[0])
    for label, e in (("mean, both directions", 2 * rc["error_power_mean_max"][0]),
                     ("max, both directions", 2 * rc["error_power_mean_max"][1])):
        rng = np.random.default_rng(5)
        err = [1 + np.sqrt(e / 2) * (rng.normal(size=s.P**2) + 1j * rng.normal(size=s.P**2)).astype("c8")
               for _ in s.lev]

        def t(q, th, sh, err=err):
            i = s.index(th, sh)
            return s.lut[s.lev[q].ravel()[i]] * err[q][i] * s.ap

        rows.append({"which": label, "error_power_per_plate": round(e, 5), **s.case(t=t)})
        show(rows[-1])
    save(f"rcwa_inject_{reel}", {"reel": reel, "rows": rows})


if __name__ == "__main__":
    rigorous() if sys.argv[1] == "rigorous" else inject(sys.argv[2])
