"""Cross-section drawing from CAD cuts. Writes out/section.svg."""

from build123d import Plane, Polyline, make_face
from drive import R_BALL, parts
from export import COLOR, OUT, outline, section, solids

S = 11.0                                             # px per mm
BG, INK, DIM = "#0e1216", "#dfe6ee", "#8a97a6"


def path(loops, f):
    d = ""
    for pts in loops:
        q = [f(*p) for p in pts]
        d += "M" + "L".join(f"{x:.1f},{y:.1f}" for x, y in q) + "Z"
    return d


def view(faces_l, faces_r, f, clip=None):
    o = []
    for faces, sg in ((faces_l, -1), (faces_r, 1)):
        for name, mat, loops in faces:
            if clip and all(not (clip[0] <= sg * r <= clip[1] and clip[2] <= z <= clip[3]) for lp in loops for r, z in lp) and max(abs(r) for lp in loops for r, z in lp) < 5:
                continue
            o.append(f'<path d="{path([[(sg * r, z) for r, z in lp] for lp in loops], f)}" fill="{COLOR[mat]}" fill-rule="evenodd" stroke="{BG}" stroke-width="0.8"><title>{name}, {mat}</title></path>')
    return "\n".join(o)


def main():
    ps = parts()
    l, r = section(180, ps), section(0, ps)
    W, H = 1500, 1010
    f = lambda x, z: (640 + S * x, 455 - S * z)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Helvetica,Arial,sans-serif" font-size="15" fill="{INK}">',
         f'<rect width="{W}" height="{H}" fill="{BG}"/>', view(l, r, f)]
    x0, y0 = f(0, 41)
    x1, y1 = f(0, -45)
    b = 2.048 * S
    o.append(f'<rect x="{x0 - b:.1f}" y="{y0}" width="{2 * b:.1f}" height="{y1 - y0:.1f}" fill="#3ddc84" opacity="0.16"/>')
    o.append(f'<path d="M{x0},{y0}V{y1}" stroke="#3ddc84" stroke-dasharray="14 4 3 4" stroke-width="1"/>')

    def label(x, z, tx, ty, text, anchor="start"):
        px, py = f(x, z)
        o.append(f'<path d="M{px:.1f},{py:.1f}L{tx},{ty}" stroke="{DIM}" stroke-width="1" fill="none"/><circle cx="{px:.1f}" cy="{py:.1f}" r="2.5" fill="{INK}"/>')
        o.append(f'<text x="{tx + (6 if anchor == "start" else -6)}" y="{ty + 5}" text-anchor="{anchor}">{text}</text>')
    R, L = 1190, 118
    label(23, 30, R, 90, "Minute turning motor")
    label(40, 21, R, 200, "Lid")
    label(19.5, 14.5, R, 235, "Minute elevator")
    label(17.9, 16.5, R, 270, "30 x 37 x 4 mm bearing")
    label(18, 10.5, R, 305, "Minute gear, 132 teeth")
    label(12.8, 8.3, R, 340, "Minute cell")
    label(38, 4.5, R, 385, "Bridge plate")
    label(32, 0.5, R, 420, "Lift spring")
    label(18, -0.8, R, 455, "Hour gear, 132 teeth")
    label(12.4, -4, R, 500, "Hour groove ring, 12 grooves")
    label(27, -5.8, R, 535, "Hour elevator")
    label(40, -11.5, R, 580, "Base plate")
    label(32, -12, R, 615, "Lift pin")
    label(32, -16.2, R, 650, "Lift cam")
    label(34, -18.5, R, 685, "Thrust balls")
    label(5.5, -21, R, 740, "Entry window")
    o2 = []
    for x, z, ty, t in ((-43.8, 14, 200, "Cover"), (-35, 9, 270, "Lift pin"), (-12, 6.4, 335, "Groove ring"), (-12, 8.1, 300, "Magnet"), (-7, 0.3, 420, "Hour plate"),
                        (-4, -4, 490, "Hub"), (-35, -13, 580, "Bush"), (-30.5, -16.8, 640, "Cam teeth"), (-26, -17, 675, "Lift pinion"), (-26, -30, 780, "Lift motor")):
        label(x, z, L, ty, t, "end")
    o += o2
    # scale bar and overall size
    x, y = 1190, 940
    o.append(f'<path d="M{x},{y}h{10 * S}M{x},{y - 5}v10M{x + 10 * S},{y - 5}v10" stroke="{INK}" stroke-width="1.5"/><text x="{x + 10 * S + 10}" y="{y + 5}">10 mm</text>')
    xa, ya = f(-44.6, -47)
    xb, _ = f(44.6, -47)
    o.append(f'<path d="M{xa:.0f},{ya}H{xb:.0f}M{xa:.0f},{ya - 6}v12M{xb:.0f},{ya - 6}v12" stroke="{DIM}"/><rect x="{(xa + xb) / 2 - 45:.0f}" y="{ya - 10}" width="90" height="20" fill="{BG}"/><text x="{(xa + xb) / 2:.0f}" y="{ya + 5}" text-anchor="middle">89.2 mm</text>')
    o.append("</svg>")
    (OUT / "section.svg").write_text("\n".join(o))

    # section through posts, legs and hour motor
    l2, r2 = section(210, ps), section(30, ps)
    W, H = 1500, 1080
    f = lambda x, z: (640 + S * x, 455 - S * z)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Helvetica,Arial,sans-serif" font-size="15" fill="{INK}">',
         f'<rect width="{W}" height="{H}" fill="{BG}"/>', view(l2, r2, f)]
    x0, y0 = f(0, 41)
    x1, y1 = f(0, -50)
    o.append(f'<rect x="{x0 - b:.1f}" y="{y0}" width="{2 * b:.1f}" height="{y1 - y0:.1f}" fill="#3ddc84" opacity="0.16"/>')
    label(37.5, 21.5, R, 200, "Lid screw")
    label(37.5, 12, R, 290, "Upper post")
    label(14.9, 8.9, R, 340, "Lift screw, turns and lifts the minute cell")
    label(37.5, 4.7, R, 395, "Post stud through the bridge")
    label(14.9, 1.2, R, 440, "Drive pin of the hour cell")
    label(37.5, -1, R, 475, "Lower post")
    label(23.1, -0.6, R, 515, "Hour pinion, 22 teeth")
    label(37.5, -12.5, R, 590, "Post screw")
    label(23.1, -20, R, 700, "Hour turning motor")
    label(-40.5, -15, L, 640, "Leg stud", "end")
    label(-40.5, -30, L, 790, "Leg", "end")
    o.append(f'<path d="M{x},{y}h{10 * S}M{x},{y - 5}v10M{x + 10 * S},{y - 5}v10" stroke="{INK}" stroke-width="1.5"/><text x="{x + 10 * S + 10}" y="{y + 5}">10 mm</text></svg>')
    (OUT / "section_posts.svg").write_text("\n".join(o))

    # enlarged centre
    S2 = 33.0
    W, H = 1500, 900
    f = lambda x, z: (670 + S2 * x, 490 - S2 * z)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Helvetica,Arial,sans-serif" font-size="15" fill="{INK}">',
         f'<rect width="{W}" height="{H}" fill="{BG}"/><clipPath id="c"><rect x="125" y="60" width="1090" height="780"/></clipPath><g clip-path="url(#c)">', view(l, r, f)]
    x0, _ = f(0, 0)
    b = 2.048 * S2
    o.append(f'<rect x="{x0 - b:.1f}" y="60" width="{2 * b:.1f}" height="780" fill="#3ddc84" opacity="0.14"/></g>')
    R, L = 1235, 105
    label(14.5, 10.5, R, 120, "Minute gear, carries the cell")
    label(11.95, 7.5, R, 200, "Seat ball, 1 mm")
    label(12.6, 6.4, R, 240, "Minute groove ring")
    label(4.6, 5, R, 290, "Minute cell")
    label(11, 4.2, R, 340, "Bridge plate")
    label(3, 0.85, R, 385, "Minute plate, 0.5 mm")
    label(12.6, 1.6, R, 425, "Hour cell")
    label(12.05, 0.5, R, 465, "Seat ball, 1 mm")
    label(7.5, 0.3, R, 505, "Hour plate, 0.5 mm")
    label(4.5, -0.25, R, 545, "Fixed plate, 0.5 mm")
    label(14.5, -1.2, R, 585, "Hour gear, carries the cell")
    label(12.3, -4, R, 640, "Hour groove ring")
    label(8, -7, R, 720, "Hub, adjustable sideways")
    label(-12, 8.05, L, 200, "Magnet", "end")
    label(-12, 1.05, L, 440, "Magnet", "end")
    o.append(f'<text x="{L + 20}" y="40">Gaps between plates: 0.05 mm. Ball seats on a 24 mm circle. Magnets, left, hold each cell down.</text>')
    o.append(f'<path d="M1235,860h{S2 * 2}M1235,855v10M{1235 + S2 * 2},855v10" stroke="{INK}" stroke-width="1.5"/><text x="{1245 + S2 * 2}" y="865">2 mm</text>')
    xa, ya = f(0, 13)
    xb, yb = f(0, -10.5)
    o.append(f'<path d="M{xa},{ya}V{yb}" stroke="#3ddc84" stroke-dasharray="14 4 3 4" stroke-width="1"/><text x="{L + 20}" y="865" fill="{DIM}">The cut runs along a groove, so the rings show their groove floor here.</text>')
    o.append("</svg>")
    (OUT / "section_centre.svg").write_text("\n".join(o))

    # ball in its groove, cut across the grooves at the ball circle
    S3 = 150.0
    W, H = 1100, 560
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Helvetica,Arial,sans-serif" font-size="15" fill="{INK}">',
         f'<rect width="{W}" height="{H}" fill="{BG}"/>']
    for k, (title, x0, zc) in enumerate((("Hour seat, 12 grooves", 280, 0.45), ("Minute seat, 60 grooves", 820, 7.457))):
        o.append(f'<clipPath id="k{k}"><rect x="{x0 - 230}" y="70" width="460" height="400"/></clipPath><g clip-path="url(#k{k})">')
        plane = Plane(origin=(R_BALL, 0, zc), x_dir=(0, 1, 0), z_dir=(1, 0, 0)) * make_face(Polyline((-1.6, -1.6), (1.6, -1.6), (1.6, 1.6), (-1.6, 1.6), close=True))
        for p in ps:
            if p.name not in ("Hour cell", "Minute cell", "Hour groove ring", "Minute groove ring", "Hour seat ball 1", "Minute seat ball 1"):
                continue
            for body in solids(p.shape):
                cut = body.intersect(plane)
                for g in ([] if cut is None else cut if isinstance(cut, (list, tuple)) else [cut]):
                    for face in g.faces():
                        d = path([outline(w, lambda v: (v.Y, v.Z)) for w in [face.outer_wire(), *face.inner_wires()]], lambda y, z: (x0 + S3 * y, 290 - S3 * (z - zc)))
                        o.append(f'<path d="{d}" fill="{COLOR[p.material]}" fill-rule="evenodd" stroke="{BG}" stroke-width="1"/>')
        o.append(f'</g><text x="{x0 - 230}" y="50">{title}</text>')
    o.append(f'<text x="50" y="515" fill="{DIM}">Ball 1 mm, touching both 45 degree flanks. The ball decides where the plate sits, not the bearing.</text>')
    o.append(f'<path d="M880,510h{S3}M880,505v10M{880 + S3},505v10" stroke="{INK}" stroke-width="1.5"/><text x="{888 + S3}" y="515">1 mm</text></svg>')
    (OUT / "seat_detail.svg").write_text("\n".join(o))


if __name__ == "__main__":
    main()
