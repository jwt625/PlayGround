"""Snap-on solve: 3D linear elasticity (quadratic tets) of each cover against the rigid objective profile.
Contact is an inequality problem on the inner nodes, condensed to the contact points, re-linearised at every pose.
Usage: uv run python scripts/fem.py side|axial|adapter|adapter_slots|cap [--h 1.1] [--ver new]   -> outputs/fem_<name>.npz + printed summary
Grip-ring grooves are left out of the contact profile (lands only)."""
import argparse
import math
import os
import time

import gmsh
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from build123d import Cylinder, Rot, export_step
from skfem import Basis, ElementTetP2, ElementVector, FacetBasis, MeshTet, asm  # noqa: F401
from skfem.models.elasticity import lame_parameters, linear_elasticity

from cad import R_IN, ROOT, C, O, P, S, axial_cover, outer_profile, sector, side_cover

MU = P["material"]["mu"]


def mesh(part, name, h, hl):
    f = ROOT / f"outputs/_fem_{name}_{os.getpid()}.step"
    export_step(part, str(f))
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.occ.importShapes(str(f))
    gmsh.model.occ.synchronize()
    g = gmsh.model.mesh.field
    g.add("MathEval", 1)
    zl = O["ring_z"][0] - 0.5  # fine at the lip, medium in the flexure, coarse in the cup
    g.setString(1, "F", f"{hl} + {h - hl}*min(1, abs(z-{zl})/4) + {h}*0.6*max(0,(z-50)/14)")
    g.setAsBackgroundMesh(1)
    for k in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints", "MeshSizeFromCurvature"):
        gmsh.option.setNumber("Mesh." + k, 0)
    gmsh.option.setNumber("Mesh.Algorithm3D", 10)
    gmsh.model.mesh.generate(3)
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    _, conn = gmsh.model.mesh.getElementsByType(4)
    gmsh.finalize()
    f.unlink()
    idx = np.zeros(int(tags.max()) + 1, int)
    idx[tags.astype(int)] = np.arange(len(tags))
    t = idx[conn.astype(int)].reshape(-1, 4)
    used = np.unique(t)
    re = -np.ones(len(tags), int)
    re[used] = np.arange(len(used))
    return MeshTet(xyz.reshape(-1, 3)[used].T, re[t].T)


class Profile:
    """Signed distance and outward normal in the (r, z) half plane, solid of revolution."""

    def __init__(self, ver, pts=None):
        p = np.array(pts or [(0, 0)] + outer_profile(ver) + [(0, outer_profile(ver)[-1][1])], float)
        self.a, self.b = p[:-1], p[1:]

    def __call__(self, r, z):
        q = np.stack([r, z], 1)[:, None]
        d = self.b - self.a
        L2 = (d**2).sum(1)
        t = np.clip(((q - self.a) * d).sum(2) / L2, 0, 1)
        v = q - (self.a + t[..., None] * d)
        D = np.sqrt((v**2).sum(2))
        k = D.argmin(1)
        i = np.arange(len(r))
        inside = np.zeros(len(r), bool)
        for a, b in zip(self.a, self.b):  # crossing test
            c = (a[1] > z) != (b[1] > z)
            with np.errstate(divide="ignore", invalid="ignore"):
                inside ^= c & (r < (b[0] - a[0]) * (z - a[1]) / (b[1] - a[1]) + a[0])
        sg = np.where(inside, -1.0, 1.0)
        n = v[i, k] * (sg / np.maximum(D[i, k], 1e-12))[:, None]
        nn = np.stack([d[:, 1], -d[:, 0]], 1) / np.sqrt(L2)[:, None]  # segment normal, for points on the surface
        n = np.where((D[i, k] < 1e-6)[:, None], nn[k], n)
        return sg * D[i, k], n


def lcp(A, g, lam):
    """lam >= 0, w = A lam + g >= 0, complementary. Active set with a Gauss-Seidel fallback."""
    m = len(g)
    act = (lam > 0) | (g < 0)
    c = np.trace(A) / m
    seen = set()
    for _ in range(60):
        lam = np.zeros(m)
        k = np.flatnonzero(act)
        if len(k):
            lam[k] = np.linalg.solve(A[np.ix_(k, k)] + 1e-9 * c * np.eye(len(k)), -g[k])
        new = (lam - (A @ lam + g) / c) > 1e-12
        if (new == act).all():
            return lam
        key = new.tobytes()
        if key in seen:
            break
        seen.add(key)
        act = new
    lam = np.maximum(lam, 0)
    for _ in range(1500):
        for i in range(m):
            lam[i] = max(0.0, lam[i] - (A[i] @ lam + g[i]) / A[i, i])
    return lam


def run(name, h, hl, ver, save=True, variant=None):
    t0 = time.time()
    side, cap, slots = name == "side", name == "cap", name == "adapter_slots"
    if side:
        part, half = side_cover() & sector(40, 0, 70, 0, 180, n=60), 180
        E = P["material"]["E_xy"]
    elif cap:
        import dropin as di
        di.use(variant)
        part, half, E = di.half_cover(), 180, P["material"]["E_z"]
    elif slots:  # finger next to a slot, with the whole sleeve behind it held at its outside: does the slot soften the finger root?
        import dropin as di
        half, r_web = 180 / P["adapter"]["fingers"], P["adapter"]["outer_d"] / 2 - 0.05
        part, E = di.adapter_slots() & sector(40, 0, 70, 0, 60, n=8) & sector(40, 0, 70, 60 - half, 60, n=8), P["material"]["E_z"]
        part = Rot(0, 0, half - 60) * part
        name = "adapter"
    elif name == "adapter":
        import adapter as ad
        half = 180 / P["adapter"]["fingers"]
        r_web = P["adapter"]["outer_d"] / 2 - P["adapter"]["sleeve_wall"]
        part = ad.adapter() & sector(40, 0, 70, 0, half, n=2) & Cylinder(r_web, 200)
        E = P["material"]["E_z"]
    else:
        half = 180 / P["axial"]["fingers"]
        part, E = axial_cover() & sector(40, 0, 70, 0, half, n=2), P["material"]["E_z"]
    m = mesh(part, name, h, hl)
    ib = Basis(m, ElementVector(ElementTetP2()), intorder=2)
    K = asm(linear_elasticity(*lame_parameters(E, P["material"]["nu"])), ib).tocsr()
    X = ib.doflocs[:, ::3]  # node positions
    dof = np.arange(ib.N).reshape(-1, 3)
    th = np.degrees(np.arctan2(X[1], X[0]))
    r = np.hypot(X[0], X[1])
    # symmetry planes by penalty, grip by clamping
    big = 1e4 * K.diagonal().mean()
    rows, cols, vals = [], [], []
    for a in (0, half):
        n = np.array([-math.sin(math.radians(a)), math.cos(math.radians(a)), 0])
        on = np.flatnonzero(np.abs(X.T @ n) < 1e-5)
        for i in range(3):
            for j in range(3):
                if n[i] * n[j]:
                    rows.append(dof[on, i]), cols.append(dof[on, j]), vals.append(np.full(len(on), big * n[i] * n[j]))
    K = K + sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), K.shape)
    fix = X[2] > C["floor_z"] - 0.01
    if cap:  # the middle of the floor is the fixed reference
        fix &= r < 17
    if name == "adapter":  # held by the rigid sleeve
        fix = r > r_web - 0.02
    if side:  # thumb on the ribs
        fix |= (th < 18) & (r > R_IN + S["wall"] - 0.05) & (X[2] > 30) & (X[2] < 45)
    free = np.setdiff1d(np.arange(ib.N), dof[fix].ravel())
    lu = spl.splu(K[free][:, free].tocsc(), permc_spec="COLAMD" if ib.N < 2000 else "MMD_AT_PLUS_A", options={"SymmetricMode": True}, diag_pivot_thresh=0.01)
    inner = (r < R_IN + 0.02) & (X[2] < 45) & ~fix
    cand = np.flatnonzero(inner & ((X[2] < O["ring_z"][0] + 2.0) if not side else ((th > 50) & (X[2] < 36))))
    if name == "adapter":  # the front seat touches too
        cand = np.flatnonzero(inner & ((X[2] < O["ring_z"][0] + 2.0) | ((X[2] > 36.5) & (X[2] < 38.5))))
    if side:  # only points the ring or barrel can reach: lips and the arm tips
        cand = cand[(r[cand] < R_IN - 0.02) | (th[cand] > 95)]
    if slots:  # mirror: the slot sits at angle `half`, the finger is centred on it
        cand = np.flatnonzero((r < R_IN + 0.02) & ~fix & ((X[2] < O["ring_z"][0] + 2.0) | ((X[2] > 36.5) & (X[2] < 38.5))))
    if cap:  # outside of the leg tips
        cand = np.flatnonzero((r > P["dropin"]["leg_r"][1] - 0.6) & (X[2] < 47.5))
    print(f"{name}: tets {m.t.shape[1]} nodes {X.shape[1]} contact points {len(cand)} factor {time.time()-t0:.1f}s", flush=True)
    cd = dof[cand].ravel()
    loc = -np.ones(ib.N, int)
    loc[free] = np.arange(len(free))
    U = np.zeros((ib.N, len(cd)), np.float32)
    for s in range(0, len(cd), 96):
        B = np.zeros((len(free), min(96, len(cd) - s)))
        B[loc[cd[s:s + 96]], np.arange(B.shape[1])] = 1
        U[free, s:s + 96] = lu.solve(B)
    Cc = U[cd].astype(float)
    print(f"  compliance {time.time()-t0:.1f}s", flush=True)
    if cap:
        w = di.slot_wall()
        prof = Profile(ver, [(28.5, 48), *w, (28.5, w[-1][1]), (28.5, 48)])
    else:
        prof = Profile(ver)
    dz_seat = 0.0
    if ver == "old":  # its flat shoulder rests on the ledge at a slightly different height
        n = O["new"]
        ledge = n["length"] - (O["body_d"] - n["face_d"]) / 2 + (O["body_d"] / 2 - C["seat_r"])
        dz_seat = ledge - (O["old"]["length"] - O["old"]["nose_len"])
    if side:
        poses = [(x, S["slide"]) for x in np.concatenate([np.linspace(-20.5, -7, 28), np.linspace(-6.5, 0, 14)])]
        poses += [(0.0, s) for s in np.concatenate([np.linspace(6, 1.75, 6), np.linspace(1.5, 0, 16)])]
        weight = 2.0
    elif cap:
        poses = [(0.0, s) for s in np.concatenate([[P["dropin"]["drop"]], np.linspace(6.6, 0, 67)])]
        weight = 2.0
    else:
        poses = [(0.0, s) for s in np.concatenate([np.linspace(17.5, 13.5, 41), np.linspace(13, 1.75, 6), np.linspace(1.5, 0, 16)])]
        if name == "adapter":  # seats 0.1 mm further, on its front cone
            poses += [(0.0, -P["adapter"]["seat_gap"] * k) for k in (0.5, 1.0)]
        weight = 2.0 * P["adapter" if name == "adapter" else "axial"]["fingers"]
    lam = np.zeros(len(cand))
    X0 = X[:, cand].T
    disp, rec = [], []
    for dx, s in poses:
        u = np.zeros((len(cand), 3)) if not disp else (Cc @ F.ravel()).reshape(-1, 3)
        for it in range(12):
            x = X0 + u
            x = x + [0, 0, s - dz_seat]
            rx = np.hypot(x[:, 0] - dx, x[:, 1])
            g, n2 = prof(rx, x[:, 2])
            N = np.stack([n2[:, 0] * (x[:, 0] - dx) / rx, n2[:, 0] * x[:, 1] / rx, n2[:, 1]], 1)
            NC = np.einsum("ia,iajb,jb->ij", N, Cc.reshape(len(cand), 3, len(cand), 3), N, optimize=True)
            lam = lcp(NC, g - (N * u).sum(1), lam)
            F = N * lam[:, None]
            un = (Cc @ F.ravel()).reshape(-1, 3)
            err = np.abs(un - u).max()
            u = u + (un - u) * (1 if it < 6 else 0.5)
            if err < 2e-4:
                break
        f = F.sum(0) * weight  # force of the objective on the whole cover
        # sliding friction opposes the cover's motion (-z when pushing on, -x when clicking on)
        push = []
        for mu in MU:
            if side and s == S["slide"]:
                # direction of relative motion in the tangent plane
                mv = np.array([1.0, 0, 0])  # barrel moves +x relative to the cover
                tt = mv - N * (N @ mv)[:, None]
                tt /= np.maximum(np.linalg.norm(tt, axis=1), 1e-9)[:, None]
                push.append(float(F[:, 0].sum() + mu * (lam * tt[:, 0]).sum()) * weight)
            else:
                push.append(float(F[:, 2].sum() * weight + mu * (lam * np.abs(n2[:, 0])).sum() * weight))

        full = np.asarray(U @ F.ravel().astype(np.float32), float)
        disp.append(full.reshape(-1, 3))
        gmin = prof(np.hypot(X0[:, 0] + un[:, 0] - dx, X0[:, 1] + un[:, 1]), X0[:, 2] + un[:, 2] + s - dz_seat)[0].min()
        rec.append([dx, s, *f, lam.sum() * weight, *push, np.abs(disp[-1]).max(), err, gmin])
    print(f"  {len(poses)} poses {time.time()-t0:.1f}s", flush=True)
    if cap:  # last pose: legs squeezed by the fingertips until the latch bump clears the slot wall by 0.1 mm
        lean = P["dropin"].get("lean", 0)
        pad = np.flatnonzero((r > P["dropin"]["leg_r"][1] - 0.01) & (X[2] > 50.5) & (X[2] < 58))
        out = np.zeros(ib.N)
        for lo, hi, share in ((45, 75, 1.0), (165, 181, 0.5)):  # one whole leg, half of the spine leg
            k = pad[(th[pad] > lo) & (th[pad] < hi)]
            out[dof[k, 0]], out[dof[k, 1]] = -X[0, k] / r[k] * share / len(k), -X[1, k] / r[k] * share / len(k)
        u = np.zeros(ib.N)
        u[free] = lu.solve(out[free])
        crest = np.flatnonzero((r > P["dropin"]["bump_r"] + lean - 0.03) & (X[2] < 46))
        ur = -(u.reshape(-1, 3)[crest] * (X[:2, crest] / r[crest]).T.dot(np.eye(2, 3))).sum(1)
        need = P["dropin"]["bump_r"] + lean - P["dropin"]["slot_r"][1] + 0.1
        sq = need / ur.min()
        print(f"  squeeze {sq:.1f} N on each leg moves the crests {sq * ur.min():.2f} to {sq * ur.max():.2f} mm in")
        disp.append(u.reshape(-1, 3) * sq)
        rec.append([0, -1.0, 0, 0, 0, 0, 0, 0, 0, np.abs(disp[-1]).max(), 0, sq])
        tg = np.flatnonzero((X[2] < 47) & (r > 22))
        rin = [np.hypot(*(X[:2, tg] + d[tg, :2].T)).min() for d in (max(disp[:-1], key=lambda d: np.abs(d).max()), disp[-1])]
        print(f"  tongue inner side at r {rin[0]:.2f} while latching, {rin[1]:.2f} squeezed; slot starts at {P['dropin']['slot_r'][0]}")
        disp.append(0 * disp[-1])  # and relaxed again
        rec.append([0, -2.0] + [0] * 10)
    # strain at the nodes: element averages of the largest principal strain and stresses
    gb = Basis(m, ElementVector(ElementTetP2()), quadrature=(np.array([[.25], [.25], [.25]]), np.array([1 / 6])))
    la, mu_ = lame_parameters(E, P["material"]["nu"])
    vol = np.abs(np.linalg.det((m.p[:, m.t[1:]] - m.p[:, m.t[:1]]).transpose(2, 0, 1))) / 6
    nd = ib.element_dofs[::3] // 3
    e1s, stat = [], []
    for d in disp:
        G = gb.interpolate(d.ravel()).grad[..., 0]
        e = 0.5 * (G + G.transpose(1, 0, 2))
        w = np.linalg.eigvalsh(e.transpose(2, 0, 1))
        sg = 2 * mu_ * e + la * np.trace(e)[None, None] * np.eye(3)[..., None]
        eq = np.abs(w).max(1)
        acc = np.zeros(X.shape[1])
        wt = np.zeros(X.shape[1])
        for c in nd:
            np.add.at(acc, c, eq * vol)
            np.add.at(wt, c, vol)
        e1s.append(acc / wt)
        ss = np.linalg.eigvalsh(sg.transpose(2, 0, 1))[:, 2]
        stat.append([np.sort(eq)[-5:].mean(), np.sort(ss)[-5:].mean(), np.sort(sg[2, 2])[-5:].mean()])
    rec = np.hstack([np.array(rec), np.array(stat)])
    np.set_printoptions(linewidth=170, precision=3, suppress=True)
    print("   dx      s      Fx      Fy(half)  Fz    N_total  push(mu lo/mid/hi)     umax   err   gmin  strain  s1_MPa  szz_MPa")
    print(rec[:: 2 if len(rec) > 30 else 1])
    if save:
        np.savez_compressed(ROOT / f"outputs/fem_{'adapter_slots' if slots else name}{'_' + variant if variant else ''}{'' if ver == 'new' else '_' + ver}.npz", X=X.T, disp=np.array(disp, np.float32),
                            strain=np.array(e1s, np.float32), rec=rec, p=m.p, t=m.t, facets=m.facets[:, m.boundary_facets()], el=ib.element_dofs)
    print(f"  done {time.time()-t0:.1f}s")
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=["side", "axial", "adapter", "adapter_slots", "cap"])
    ap.add_argument("--h", type=float, default=1.3)
    ap.add_argument("--hl", type=float, default=0.7)
    ap.add_argument("--ver", default="new")
    ap.add_argument("--variant", help="cap only: x2 or x4")
    a = ap.parse_args()
    run(a.name, a.h, a.hl, a.ver, variant=a.variant)
