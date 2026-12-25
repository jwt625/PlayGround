"""Error budget, forces, contact stress, wear counts and timing. Every input is listed; writes out/budget.json."""

import json
from math import cos, pi, radians, sqrt
from pathlib import Path

import numpy as np
from drive import (
    A_RING, BALL_D, FREE, H_UP, MAGNET_D, M_UP, M_UP2, N_CAM, N_HOUR, N_MINUTE, N_PINION, N_RING, R_BALL,
    R_HPIN, R_KEY, R_MPIN, RING_TO_CELL, cam_height, rest,
)

OUT = Path(__file__).resolve().parent.parent / "out"
rng = np.random.default_rng(1)
STEPS = 525600                                      # minutes in a 365 day year


def seat(e_t, e_z, r, arm):
    """Plate pose from groove errors at three balls: tangential e_t and vertical e_z, um. Returns sideways vector at the plate and rotation in mrad."""
    a = np.radians([0, 120, 240])
    t = np.stack([-np.sin(a), np.cos(a)])           # tangent directions
    d = 2 / 3 * e_t @ t.T                           # translation
    rot = e_t.mean(-1) / r                          # um per mm = mrad
    # tilt of the seat plane z = z0 + gx x + gy y, moves a point at height arm sideways by -g * arm
    g = 2 / (3 * r) * e_z @ np.stack([np.cos(a), np.sin(a)]).T
    return d + g * arm, rot


def monte(sigma, arm, n=200000):
    d, rot = seat(rng.normal(0, sigma, (n, 3)), rng.normal(0, sigma, (n, 3)), R_BALL, arm)
    s = np.hypot(*d.T)
    return dict(sideways_rms_um=float(np.sqrt((s**2).mean())), sideways_p95_um=float(np.quantile(s, 0.95)), rotation_rms_mrad=float(rot.std()))


def magnet_pull(gap, d=MAGNET_D, h=1.0, br=1.3, n=90):
    """Pull in newton of an axially magnetised disc on a thick flat steel face, by its mirror image (charge sheets). Ignores the grooves and the finite ring width, so it is an upper value."""
    mu0 = 4e-7 * pi
    rr = (np.arange(n) + 0.5) / n * d / 2
    ph = (np.arange(n) + 0.5) / n * 2 * pi
    x, y = rr[:, None] * np.cos(ph), rr[:, None] * np.sin(ph)
    w = rr[:, None] * np.ones(n) * (d / 2 / n) * (2 * pi / n)
    px, pw = rr, 2 * pi * rr * d / 2 / n

    def pair(z):
        dx = px[:, None, None] - x
        r3 = (dx**2 + y**2 + z**2) ** 1.5
        return float((pw * (w * z / r3).sum((1, 2))).sum()) * 1e-6
    return br**2 / (4 * pi * mu0) * (pair(2 * gap) + pair(2 * gap + 2 * h) - 2 * pair(2 * gap + h))


def hertz(force, radius_mm, e1, n1, e2, n2):
    es = 1 / ((1 - n1**2) / e1 + (1 - n2**2) / e2)
    p0 = (6 * force * es**2 / (pi**3 * (radius_mm * 1e-3) ** 2)) ** (1 / 3)
    a = (3 * force * radius_mm * 1e-3 / (4 * es)) ** (1 / 3)
    return p0, a, a * a / (radius_mm * 1e-3)


def main():
    out = {}
    out["seat_errors"] = {}
    for name, arm in (("hour", 0.05 - 0.04), ("minute", 0.6 - 7.1)):
        out["seat_errors"][name] = {f"{s} um per ball seat": {k: round(v, 3) for k, v in monte(s, arm).items()} for s in (0.1, 0.3, 0.5, 1.0, 2.0)}
    dens = {"fused silica": 2.20, "titanium": 4.43, "silicon nitride": 3.2, "NdFeB magnet": 7.5, "brass": 8.4, "steel": 7.8,
            "bearing steel": 7.8, "hardened steel": 7.8, "aluminium": 2.7}
    mass, inertia = {}, {}
    for _, (g, m, s) in rest()[0].items():
        if m not in dens or g not in ("hour cell", "minute cell", "hour carrier", "minute carrier", "hour elevator", "minute elevator", "cam"):
            continue
        items = [s] if not isinstance(s, (list, tuple)) else s
        for it in items:
            v = it.volume
            mass[g] = mass.get(g, 0) + v * dens[m] * 1e-3
            box = it.bounding_box()
            if g.endswith(("cell", "carrier")):
                mi = it.matrix_of_inertia[2][2]        # about the centre of mass, mm5
                c = it.center()
                inertia[g] = inertia.get(g, 0) + dens[m] * 1e-3 * (mi + v * (c.X**2 + c.Y**2))
    out["mass_g"] = {k: round(v, 2) for k, v in mass.items()}
    out["inertia_g_mm2"] = {k: round(v) for k, v in inertia.items()}

    f1 = magnet_pull(RING_TO_CELL)
    f_up = magnet_pull(RING_TO_CELL + M_UP - FREE)
    out["magnet"] = dict(gap_mm=RING_TO_CELL, pull_each_N=round(f1, 3), pull_each_lifted_N=round(f_up, 3), remanence_T_assumed=1.3)
    pre = 3 * f1
    per_ball = pre / 3
    normal = per_ball / (2 * cos(radians(45)))
    p0, a, depth = hertz(normal, BALL_D / 2, 310e9, 0.27, 200e9, 0.28)
    out["contact"] = dict(preload_total_N=round(pre, 2), normal_force_per_contact_N=round(normal, 3), peak_pressure_GPa=round(p0 / 1e9, 2),
                          contact_radius_um=round(a * 1e6, 1), approach_um=round(depth * 1e6, 3),
                          approach_change_for_10_percent_preload_um=round(depth * 1e6 * (1.1 ** (2 / 3) - 1), 4))
    mu = 0.1
    k_lat = per_ball * 3 * mu
    out["friction_stick"] = dict(friction_coefficient_assumed=mu, note="self centring needs tan 45 deg = 1 greater than friction", friction_force_N=round(k_lat, 2))
    out["wear_counts_per_year"] = dict(minute_plate_seatings=STEPS, per_minute_groove=STEPS * 3 // N_MINUTE, per_minute_ball=STEPS,
                                       hour_plate_seatings=8760, per_hour_groove=8760 * 3 // N_HOUR, cam_strokes=STEPS)
    # lift motor torque
    ang = np.linspace(0, 80, 801)
    ratio = N_CAM / N_PINION
    spring_h, spring_m = 0.4, 0.4
    load_h = 3 * spring_h + (mass["hour elevator"] + mass["hour carrier"] + mass["hour cell"]) * 9.81e-3
    load_m = 3 * spring_m + (mass["minute elevator"] + mass["minute carrier"] + mass["minute cell"]) * 9.81e-3
    slope = lambda t: np.gradient([cam_height(t, x) for x in ang], np.radians(ang))      # mm per rad = mN m per N
    fh, fm = load_h + 3 * f1, load_m + 3 * f1
    tq = (fh * slope("hour") + fm * slope("minute") + 0.12 * (fh * R_HPIN + fm * R_MPIN)
          + 0.01 * (fh + fm + mass["cam"] * 9.81e-3) * 34)
    out["lift_motor"] = dict(load_hour_N=round(fh, 2), load_minute_N=round(fm, 2), pin_friction_assumed=0.12, thrust_ball_friction_assumed=0.01, spring_force_each_N_assumed=spring_h,
                             peak_torque_at_cam_mNm=round(float(tq.max()), 1), peak_torque_at_motor_mNm=round(float(tq.max() / ratio), 2),
                             ratio=ratio, motor_holding_torque_mNm=6.0)
    # turn motors: trapezoid-free smooth move
    ratio = N_RING / N_PINION
    for g, deg, T in (("minute", 6, 0.10), ("hour", 30, 0.25)):
        J = (inertia[f"{g} cell"] + inertia[f"{g} carrier"]) * 1e-9 + 9e-9 * ratio**2
        acc = 2 * pi * np.radians(deg) / T**2
        drag = 0.3e-3
        out[f"turn_{g}"] = dict(degrees=deg, time_s=T, full_steps=round(deg * ratio / 18, 3), peak_torque_at_motor_mNm=round((J * acc + drag) / ratio * 1e3, 3),
                                bearing_drag_mNm_assumed=0.3, motor_holding_torque_mNm=1.6,
                                ring_error_from_step_accuracy_mrad=round(float(np.radians(1.8) / ratio * 1e3), 2),
                                ring_error_from_backlash_mrad=round((0.05 + 0.04 * 0.36) / (N_RING * 0.15) * 1e3, 2))
    out["carrier_play"] = dict(pin_clearance_mm=0.25, runout_allowance_mm=0.02, sideways_from_angle_error_mm=round(
        (out["turn_minute"]["ring_error_from_step_accuracy_mrad"] + out["turn_minute"]["ring_error_from_backlash_mrad"]) * R_KEY * 1e-3, 3))
    lift = 0.15
    out["timing_s"] = dict(lift=lift, minute_turn=0.10, drop=lift, minute_total=round(2 * lift + 0.10, 2), hour_total=round(4 * lift + 0.25, 2))
    # drop speed at touch: cell lands when the elevator is FREE above rest
    fine = np.linspace(5, 35, 30001)
    h = np.array([cam_height("minute", x) for x in fine])
    i = int(np.argmin(abs(h - FREE)))
    v = float(np.gradient(h, fine)[i]) * 40 / lift
    m = mass["minute cell"] * 1e-3
    out["landing"] = dict(speed_mm_s=round(v, 2), energy_nJ=round(0.5 * m * (v * 1e-3) ** 2 * 1e9, 2))
    # heat, dT = 10 K
    dT = 10
    cte = {"titanium": 8.6e-6, "aluminium": 23e-6, "440C steel": 10.2e-6, "steel": 11.5e-6, "fused silica": 0.55e-6}
    z = dict(hour_gap=(cte["440C steel"] * 9.19 - cte["titanium"] * 8.5) * dT * 1e3 + 0,
             minute_gap=(cte["440C steel"] * (2.0 - 9.19) + cte["steel"] * 12.2 + cte["aluminium"] * 2.0 - cte["titanium"] * 6.46) * dT * 1e3)
    out["thermal_10K"] = dict(gap_change_um={k: round(v, 2) for k, v in z.items()},
                              ring_radius_growth_against_cell_um=round((cte["440C steel"] - cte["titanium"]) * R_BALL * dT * 1e3, 2),
                              note="ring and cell share an axis and the balls slide along the grooves, so this growth does not move the plate centre")
    grad = 1.0
    out["thermal_gradient"] = dict(side_to_side_K=grad, bridge_expansion_shift_um=round(cte["aluminium"] * 37.5 * grad / 2 * 1e3, 2),
                                   note="uneven heating of the bridge plate moves the minute seat sideways, first order estimate")
    out["dust"] = dict(smallest_gap_um=50, seat_shift_per_um_of_debris_on_one_flank_um=round(2 / 3 * sqrt(2) / 2 * 1, 2))
    # total for the plates, um rms sideways, terms added as squares; the alignment and heat terms are assumptions
    tol = json.loads((OUT.parent.parent / "outputs/study/tolerance_clock.json").read_text())
    def limit(key, c=0.9):
        x, y = np.array(tol[key]).T
        return round(float(np.interp(-c, -y, x)), 2)
    out["limits_for_correlation_0.9"] = dict(sideways_um_both_plates_opposite_ways=limit("shift_um"), rotation_mrad_both_plates_opposite_ways=limit("rotation_mrad"))
    align, heat = 1.0, out["thermal_gradient"]["bridge_expansion_shift_um"] * 2
    tot = {}
    for name, s in (("ordinary ground grooves, 1 um", 1.0), ("grooves measured and allowed for, 0.3 um left", 0.3)):
        tot[name] = {p: round(sqrt(out["seat_errors"][p][f"{s} um per ball seat"]["sideways_rms_um"] ** 2 + align**2 + (heat if p == "minute" else 0) ** 2), 2)
                     for p in ("hour", "minute")}
    out["total_sideways_um_rms"] = dict(alignment_left_um_assumed=align, bridge_side_to_side_K_assumed=2, **tot)
    (OUT / "budget.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
