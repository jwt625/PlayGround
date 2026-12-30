"""Parts on one plate, with all printer, filament and process settings taken unchanged from an existing Bambu Studio project.
Usage: uv run python scripts/plate_3mf.py <project.3mf> <out.3mf> [part name, alone in the plate center, `dropin` for the slotted holder and its cover, or `covers` for the two stiffer covers, printed solid]"""
import json
import sys
import zipfile
from pathlib import Path

import trimesh

ROOT = Path(__file__).resolve().parents[1]
src, out = Path(sys.argv[1]).expanduser(), Path(sys.argv[2])
PARTS = [("cover_side_click", 1, 62.0, 90.0), ("cover_slide_on", 2, 118.0, 90.0)]  # name, object id, plate x, y (180 mm bed)
if sys.argv[3:] == ["dropin"]:
    PARTS = [("ringlight_adapter_slots", 1, 58.0, 90.0), ("cover_drop_in", 2, 124.0, 90.0)]
elif sys.argv[3:] == ["covers"]:
    PARTS = [("cover_drop_in_x2", 1, 58.0, 90.0), ("cover_drop_in_x4", 2, 122.0, 90.0)]
elif len(sys.argv) > 3:
    PARTS = [(sys.argv[3], 1, 90.0, 90.0)]
KEEP = ("Metadata/project_settings.config", "Metadata/filament_sequence.json")

objs, items, conf, inst = [], [], [], []
for name, i, x, y in PARTS:
    m = trimesh.load(ROOT / f"cad/{name}.stl")
    m.merge_vertices()
    assert m.is_watertight and abs(m.bounds[0][2]) < 1e-4
    v = "".join(f'<vertex x="{a:.5f}" y="{b:.5f}" z="{c:.5f}"/>' for a, b, c in m.vertices)
    t = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in m.faces)
    objs.append(f'<object id="{i}" type="model"><mesh><vertices>{v}</vertices><triangles>{t}</triangles></mesh></object>')
    items.append(f'<item objectid="{i}" transform="1 0 0 0 1 0 0 0 1 {x} {y} 0" printable="1"/>')
    conf.append(f'<object id="{i}"><metadata key="name" value="{name}"/><metadata key="extruder" value="1"/>'
                f'<part id="{i}" subtype="normal_part"><metadata key="name" value="{name}"/></part></object>')
    inst.append(f'<model_instance><metadata key="object_id" value="{i}"/><metadata key="instance_id" value="0"/></model_instance>')
model = ('<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
         'xmlns:BambuStudio="http://schemas.bambulab.com/package/2021"><metadata name="Application">BambuStudio-02.09.02.65</metadata>'
         f'<metadata name="BambuStudio:3mfVersion">1</metadata><resources>{"".join(objs)}</resources><build>{"".join(items)}</build></model>')
settings = ('<?xml version="1.0" encoding="UTF-8"?>\n<config>' + "".join(conf) + '<plate><metadata key="plater_id" value="1"/>'
            '<metadata key="plater_name" value=""/><metadata key="locked" value="false"/>' + "".join(inst) + "</plate></config>")
with zipfile.ZipFile(src) as z, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as o:
    ps = json.loads(z.read("Metadata/project_settings.config"))
    if sys.argv[3:] == ["covers"]:  # the solve assumes solid plastic
        ps["sparse_infill_density"], ps["sparse_infill_pattern"] = "100%", "zig-zag"
    for n in KEEP:
        o.writestr(n, json.dumps(ps, indent=4) if n == KEEP[0] and sys.argv[3:] == ["covers"] else z.read(n))
    o.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
               '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
               '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
    o.writestr("_rels/.rels", '<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
               '<Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
    o.writestr("3D/3dmodel.model", model)
    o.writestr("Metadata/model_settings.config", settings)
for k in ("printer_settings_id", "print_settings_id", "filament_settings_id", "different_settings_to_system", "nozzle_diameter", "layer_height",
          "wall_loops", "wall_generator", "sparse_infill_density", "enable_support", "brim_type", "curr_bed_type", "printable_area", "nozzle_temperature",
          "outer_wall_speed", "line_width", "seam_position", "xy_contour_compensation", "xy_hole_compensation", "elefant_foot_compensation"):
    print(k, ps.get(k))
