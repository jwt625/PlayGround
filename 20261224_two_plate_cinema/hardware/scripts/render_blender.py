"""Exploded and assembled renders from out/clock_drive.glb. Run with Blender in the background:
blender -b -t 2 --python scripts/render_blender.py -- exploded|assembled|inside output.png [samples]"""

import json
import sys
from math import radians

import bpy
from mathutils import Vector

mode, out, *rest = sys.argv[sys.argv.index("--") + 1:]
samples = int(rest[0]) if rest else 64
here = __file__.rsplit("/", 2)[0]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=f"{here}/out/clock_drive.glb")
MM = 0.001
# shift along the beam in mm, assembly order from the bottom up
SHIFT = json.load(open(f"{here}/explode.json"))
hide = {"exploded": {"Dust cover"}, "assembled": set(), "inside": {"Dust cover", "Lid", "Lid screw", "Exit window", "Minute motor", "Minute motor shaft", "Minute pinion"}}[mode]
seen = set()
for o in list(bpy.data.objects):
    if o.type != "MESH":
        continue
    name = o.name.split(".")[0].strip()
    seen.add(name)
    if name in hide:
        o.hide_render = True
        continue
    if mode == "exploded":
        m = o.matrix_world.copy()
        m.translation += Vector((0, 0, SHIFT[name] * MM))
        o.matrix_world = m
print("no shift given for", seen - set(SHIFT), "unused", set(SHIFT) - seen)
for m in bpy.data.materials:
    b = m.node_tree.nodes.get("Principled BSDF") if m.node_tree else None
    if b and b.inputs["Metallic"].default_value > 0.1:
        b.inputs["Metallic"].default_value = 0.55
        b.inputs["Roughness"].default_value = 0.45

scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = samples
scene.cycles.use_denoising = True
scene.render.threads_mode = "FIXED"
scene.render.threads = 2
scene.view_settings.view_transform = "Standard"
w = bpy.data.worlds.new("w")
scene.world = w
w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.010, 0.013, 0.017, 1)
w.node_tree.nodes["Background"].inputs[1].default_value = 1.0


def area(loc, target, size, power, col=(1, 1, 1)):
    d = bpy.data.lights.new("a", "AREA")
    d.shape, d.size, d.energy, d.color = "DISK", size, power, col
    o = bpy.data.objects.new("a", d)
    o.location = loc
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(o)


cam = bpy.data.cameras.new("c")
co = bpy.data.objects.new("c", cam)
scene.collection.objects.link(co)
scene.camera = co
cam.type = "ORTHO"
cam.clip_start, cam.clip_end = 0.001, 10
elev, az = radians({"exploded": 24, "assembled": 24, "inside": 38}[mode]), radians(-62)
target = Vector((0, 0, {"exploded": 0.022, "assembled": -0.008, "inside": -0.014}[mode]))
from math import cos, sin
d = Vector((cos(elev) * cos(az), cos(elev) * sin(az), sin(elev)))
co.location = target + d * 1.5
co.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
if mode == "exploded":
    scene.render.resolution_x, scene.render.resolution_y, cam.ortho_scale = 1100, 3700, 0.440
    for z in (-0.16, -0.03, 0.1, 0.22):
        area((0.35, -0.35, z + 0.1), (0, 0, z), 0.12, 1.25)
        area((-0.4, -0.2, z), (0, 0, z), 0.2, 0.7, (0.75, 0.87, 1))
        area((0.05, 0.4, z + 0.12), (0, 0, z), 0.2, 0.9)
else:
    scene.render.resolution_x, scene.render.resolution_y, cam.ortho_scale = 1600, 1300, {"assembled": 0.136, "inside": 0.130}[mode]
    area((0.3, -0.3, 0.35), (0, 0, 0), 0.15, 4.6)
    area((-0.4, -0.15, 0.1), (0, 0, 0), 0.2, 2.0, (0.75, 0.87, 1))
    area((0.05, 0.4, 0.25), (0, 0, 0), 0.2, 2.6)
scene.render.filepath = out
scene.render.image_settings.file_format = "PNG"
bpy.ops.render.render(write_still=True)
