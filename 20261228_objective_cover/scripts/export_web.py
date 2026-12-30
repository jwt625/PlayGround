"""Pack CAD meshes and solved poses into web/data/model.js, and check clearance over the whole motion for both noses. `export_web.py ring` does the ring light page, `export_web.py dropin` the drop-in cover page."""
import base64
import json
import sys

import numpy as np
import trimesh
from fem import Profile
from scipy.spatial import cKDTree

from cad import ROOT, C, O, P, S, outer_profile


def b64(a, t):
    return base64.b64encode(np.ascontiguousarray(a, t).tobytes()).decode()


def split(V, T, deg=28):
    """Split vertices along creases so averaged normals stay sharp there. Returns source vertex per new vertex, triangles."""
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    par = np.arange(3 * len(T))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    ed = {}
    for f, t in enumerate(T):
        for k in range(3):
            a, b = t[k], t[(k + 1) % 3]
            ed.setdefault((min(a, b), max(a, b)), []).append((f, k, a < b))
    c = np.cos(np.radians(deg))
    for e in ed.values():
        for i in range(len(e) - 1):
            (f, k, d), (g, m, q) = e[0], e[i + 1]
            if n[f] @ n[g] > c:
                a, b = 3 * f + k, 3 * f + (k + 1) % 3
                x, y = 3 * g + m, 3 * g + (m + 1) % 3
                if d != q:
                    x, y = y, x
                par[find(a)] = find(x)
                par[find(b)] = find(y)
    root = np.array([find(i) for i in range(3 * len(T))])
    u, first, inv = np.unique(root, return_index=True, return_inverse=True)
    return T.reshape(-1)[u], inv.reshape(-1, 3)


def cover(name, half):
    d = np.load(ROOT / f"outputs/fem_{name}.npz")
    X, D, E, rec = d["X"], d["disp"], d["strain"], d["rec"]
    p, t, F = d["p"].T, d["t"].T, d["facets"].T
    tree = cKDTree(X)
    # outward orientation from the owning tet
    own = {}
    for q in t:
        for k in range(4):
            own[tuple(sorted(np.delete(q, k)))] = q[k]
    tri = []
    planes = [np.array([-np.sin(a), np.cos(a), 0]) for a in np.radians([0, half])]
    for f in F:
        if any(np.abs(p[f] @ n).max() < 1e-5 for n in planes):
            continue  # inside face on a symmetry plane
        a, b, c = f
        if np.cross(p[b] - p[a], p[c] - p[a]) @ (p[own[tuple(sorted(f))]] - p[a]) > 0:
            b, c = c, b
        tri.append((a, b, c))
    tri = np.array(tri)
    v = p[tri]
    mids = [(v[:, i] + v[:, (i + 1) % 3]) / 2 for i in range(3)]
    q = [tree.query(a)[1] for a in (*v.transpose(1, 0, 2), *mids)]
    A, B, Cc, ab, bc, ca = q
    T = np.concatenate([np.stack(k, 1) for k in ((A, ab, ca), (ab, B, bc), (ca, bc, Cc), (ab, bc, ca))])
    for _ in range(4):  # smooth the element-wise strain over neighbours, display only
        acc, w = E.copy(), np.ones(len(X))
        for a in range(3):
            for b in range(3):
                if a != b:
                    np.add.at(acc.T, T[:, a], E[:, T[:, b]].T)
                    np.add.at(w, T[:, a], 1)
        E = acc / w
    src, T = split(X, T)
    V, D, E = X[src], D[:, src], E[:, src]
    seam = np.zeros(len(V), int)
    for i, n in enumerate(planes):
        seam[np.abs(V @ n) < 1e-4] = i + 1

    if name == "axial":  # contact points cross the ring's corner one by one; average the forces over about 0.7 mm there
        fine = np.flatnonzero(rec[:, 1] >= 13.5)
        raw = rec.copy()
        for i in fine:
            w = fine[(np.abs(fine - i) <= min(3, i, fine[-1] - i))]
            rec[i, 2:9] = raw[w, 2:9].mean(0)
        print(f"  push on: raw peak {raw[:, 7].max():.1f} N, averaged {rec[:, 7].max():.1f} N")

    if name[:3] in ("ada", "cap"):  # wedge with friction: axial force = radial load x tan(wedge angle +- friction angle)
        raw = rec.copy()
        mu = np.array(P["material"]["mu"])
        rad = (raw[:, 8] - raw[:, 6]) / (mu[2] - mu[0])
        ax = raw[:, 6] - mu[0] * rad
        w = np.arctan2(ax, np.maximum(rad, 1e-9))
        phi = np.arctan(mu)
        lim = np.radians(75)
        on, off = (rad[:, None] * np.tan(np.clip(g * w[:, None] + phi, -lim, lim)) for g in (1, -1))
        s = rec[:, 1]
        for F in (on, off):  # contact points cross corners one by one; average over about 0.7 mm at the ring's front corner
            f0 = F.copy()
            fine = np.flatnonzero(s >= 13.5) if name == "adapter" else np.flatnonzero((s >= 0) & (s < 7))
            for i in fine:
                F[i] = f0[fine[np.abs(fine - i) <= min(3 if name == "adapter" else 2, i - fine[0], fine[-1] - i)]].mean(0)
        rec = np.hstack([rec, off])
        rec[:, 6:9] = on
        k = s > 0.05
        print("  on, friction lo/mid/hi: peak", on[k].max(0).round(1), " off: peak", off[k & (s < 2)].max(0).round(1), " slide", on[np.argmin(np.abs(s - 6))].round(1))
        print(np.round(np.column_stack([s, rad, on[:, 1], off[:, 1], rec[:, 9], 100 * rec[:, 12]])[-20:], 2))

    if name[:3] == "cap":  # strain in the bending legs, without the crushed corners of the latch bumps
        rec[:, 12] = d["strain"][:, d["X"][:, 2] > 47.8].max(1)  # unsmoothed
        print(f"  leg strain: latching {100*rec[rec[:, 1] >= 0, 12].max():.2f} %, squeezed {100*rec[rec[:, 1] == -1, 12].max():.2f} %")

    def modes(M, k):
        u, s, vt = np.linalg.svd(M, full_matrices=False)
        k = min(k, len(s))
        sc = np.abs(vt[:k]).max(1)
        co = u[:, :k] * s[:k] * sc
        return co, np.round(vt[:k] / sc[:, None] * 32767), np.abs(M - co @ (vt[:k] / sc[:, None])).max()

    cu, mu, eu = modes(D.reshape(len(D), -1), 8)
    ce, me, ee = modes(E, 8)
    print(f"{name}: vertices {len(V)} triangles {len(T)} mode error {eu*1000:.1f} um, strain {ee*100:.3f} %")
    return dict(n=len(V), half=half, pos=b64(np.round(V / 80 * 32767), "<i2"), idx=b64(T, "<u4"), seam=b64(seam, "u1"),
                ku=mu.shape[0], mu=b64(mu, "<i2"), cu=np.round(cu, 5).tolist(), ke=me.shape[0], me=b64(me, "<i2"), ce=np.round(ce, 7).tolist(),
                rec=np.round(rec, 5).tolist())


def objective(ver, no):
    m = trimesh.load(ROOT / f"cad/objective_{no}.stl")
    m.merge_vertices(digits_vertex=4)
    src, T = split(m.vertices, m.faces, 20)
    V = m.vertices[src]
    ctr = V[T].mean(1)
    r = np.hypot(ctr[:, 0], ctr[:, 1])
    front = outer_profile(ver)[-1][1]
    rb = O["new"]["bore_d"] / 2 if ver == "new" else O["old"]["nose_face_d"] / 2 - 1
    g = np.zeros(len(T), int)
    g[ctr[:, 2] < -0.01] = 1  # thread
    lens = (ctr[:, 2] > front - 8) & (r < rb - 0.03)
    g[lens] = 2
    g[(ctr[:, 2] > front - 8) & (np.abs(r - rb) <= 0.03)] = 3  # bore wall
    if ver == "old":
        g[(ctr[:, 2] > front - O["old"]["nose_len"] + 0.01) & (r > rb) & (r < O["old"]["nose_d"] / 2 + 0.01)] = 3  # rubber ring
    o = np.argsort(g, kind="stable")
    print(f"objective {no}: triangles {len(T)} groups {np.bincount(g, minlength=4).tolist()}")
    return dict(pos=b64(np.round(V / 80 * 32767), "<i2"), idx=b64(T[o], "<u4"), groups=np.bincount(g, minlength=4).tolist(), front=front)


def clearance():
    out = {}
    for ver in ("new", "old"):
        prof = Profile(ver)
        ledge = O["new"]["length"] - (O["body_d"] - O["new"]["face_d"]) / 2 + (O["body_d"] / 2 - C["seat_r"])
        dz = 0 if ver == "new" else ledge - (O["old"]["length"] - O["old"]["nose_len"])
        for name in ("side", "axial"):
            d = np.load(ROOT / f"outputs/fem_{name}{'' if ver == 'new' else '_old'}.npz")
            X, D, rec = d["X"], d["disp"], d["rec"]
            poses = [(a, b, D[i]) for i, (a, b) in enumerate(rec[:, :2])]
            if name == "side":
                poses += [(x, S["slide"], 0 * D[0]) for x in np.linspace(-60, -21, 40)]
            else:
                poses += [(0, s, 0 * D[0]) for s in np.linspace(18, 60, 43)]
            g = [prof(np.hypot(X[:, 0] + u[:, 0] - a, X[:, 1] + u[:, 1]), X[:, 2] + u[:, 2] + s - dz)[0].min() for a, s, u in poses]
            k = int(np.argmin(g))
            out[f"{name}_{ver}"] = [round(min(g), 4), poses[k][0], poses[k][1]]
            front = outer_profile(ver)[-1][1]
            lens_gap = C["floor_z"] - (front + dz)
            print(f"clearance {name} {ver}: worst {min(g)*1000:.0f} um at dx {poses[k][0]:.1f} s {poses[k][1]:.1f}; nose to cover floor {lens_gap:.2f} mm")
    return out


def ring(dropin=False):
    """Data for the ring light pages: flexing fingers from the solve, the rigid sleeve from CAD."""
    import adapter as ad
    import dropin as di
    from build123d import Cylinder, export_stl

    a = P["adapter"]
    f = ROOT / "outputs/_sleeve.stl"
    export_stl((di.adapter_slots() if dropin else ad.adapter()) - Cylinder(a["outer_d"] / 2 - a["sleeve_wall"], 200), str(f), tolerance=0.01, angular_tolerance=0.06)
    m = trimesh.load(f)
    f.unlink()
    m.merge_vertices(digits_vertex=4)
    src, T = split(m.vertices, m.faces, 20)
    d = np.load(ROOT / "outputs/fem_adapter.npz")
    prof = Profile("new")
    g = [prof(np.hypot(*(d["X"] + u)[:, :2].T), (d["X"] + u)[:, 2] + s)[0].min() for s, u in zip(d["rec"][:, 1], d["disp"])]
    g += [prof(np.hypot(*d["X"][:, :2].T), d["X"][:, 2] + s)[0].min() for s in np.linspace(18, 60, 43)]
    print(f"adapter clearance: worst {min(g)*1000:.0f} um over {len(g)} positions; sleeve watertight {m.is_watertight}, triangles {len(T)}")
    model = dict(params=P, adapter=cover("adapter", 180 / a["fingers"]), objNew=objective("new", "378-803-3"),
                 sleeve=dict(pos=b64(np.round(m.vertices[src] / 80 * 32767), "<i2"), idx=b64(T, "<u4")))
    if dropin:
        x = np.linspace(-60, 0, 61)
        for v in P["dropin_variants"]:
            model[f"cap_{v}"] = cover(f"cap_{v}", 180)
            d = np.load(ROOT / f"outputs/fem_cap_{v}.npz")
            g = [prof(np.hypot(*(d["X"] + u)[:, :2].T), (d["X"] + u)[:, 2] + s)[0].min() for s, u in zip(d["rec"][:, 1], d["disp"]) if s >= 0]
            e = [prof(np.hypot(d["X"][:, 0] + a, d["X"][:, 1]), d["X"][:, 2] + P["dropin"]["drop"])[0].min() for a in x]
            print(f"cover {v} to objective: closest {min(e):.2f} mm sliding in (at x {x[int(np.argmin(e))]:.0f}), {min(g):.2f} mm going up")
    f = ROOT / f"web/data/model_{'dropin' if dropin else 'ring'}.js"
    f.write_text("export default " + json.dumps(model, separators=(",", ":")) + ";\n")
    print(f.name, round(f.stat().st_size / 1e6, 2), "MB")


def main():
    if sys.argv[1:] == ["ring"]:
        return ring()
    if sys.argv[1:] == ["dropin"]:
        return ring(dropin=True)
    clearance()
    model = dict(params=P, side=cover("side", 180), axial=cover("axial", 180 / P["axial"]["fingers"]),
                 objNew=objective("new", "378-803-3"), objOld=objective("old", "378-803-2"))
    f = ROOT / "web/data/model.js"
    f.write_text("export default " + json.dumps(model, separators=(",", ":")) + ";\n")
    print(f, round(f.stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
