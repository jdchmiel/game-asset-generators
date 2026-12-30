# Render a multi-angle contact sheet of a mesh, headless, with no art or GPU.
#
# Run INSIDE Blender, not with it:
#
#   ~/opt/blender -b --factory-startup --python scripts/render_mesh_preview.py \
#       -- outputs/ninja3d/something.glb outputs/ninja3d/something_preview.png
#
# Why this exists: an image-to-3D model produced either a character or a blob,
# and no numeric gate (triangle count, attribute presence) can tell which. A
# human comparing four shaded views can, in about two seconds. It is also the
# only cheap way to look at what single-view reconstruction did to a face and to
# hands, which is that technique's known weak point and the trigger for the
# billboard fallback decision.
#
# Workbench rather than Cycles on purpose: this is a geometry review, so it wants
# flat studio shading in well under a second, on any machine. Cycles would add
# noise and a minute of waiting to a picture whose entire job is "is the shape
# right".
#
# Views orbit the CAMERA and never the object: imported meshes often carry a
# transform or rest pose where rotating the object changes what a rigger would
# see, and orbiting the camera cannot distort that.

import math
import os
import sys

import bpy
import numpy as np

IMPORTERS = {
    ".glb": ("import_scene", "gltf"),
    ".gltf": ("import_scene", "gltf"),
    ".fbx": ("import_scene", "fbx"),
    ".obj": ("wm", "obj_import"),
    ".stl": ("wm", "stl_import"),
    ".ply": ("wm", "ply_import"),
    ".dae": ("wm", "collada_import"),
}


def parse_args(argv):
    """Blender hands script arguments to the script after a '--' separator."""
    args = argv[argv.index("--") + 1:] if "--" in argv else list(argv[1:])
    if not args:
        raise SystemExit(
            "usage: blender -b --factory-startup --python scripts/render_mesh_preview.py"
            " -- <model.glb> [out.png] [--yaw 0,90,180,270] [--width 640]"
        )
    src = args[0]
    out = None
    yaws = [0.0, 90.0, 180.0, 270.0]
    width = 640
    i = 1
    while i < len(args):
        a = args[i]
        if a == "--yaw" and i + 1 < len(args):
            yaws = [float(x) for x in args[i + 1].split(",")]
            i += 1
        elif a == "--width" and i + 1 < len(args):
            width = int(args[i + 1])
            i += 1
        elif not a.startswith("--") and out is None:
            out = a
        i += 1
    if out is None:
        out = os.path.splitext(src)[0] + "_preview.png"
    return src, out, yaws, width


def import_model(path):
    pair = IMPORTERS.get(os.path.splitext(path)[1].lower())
    if pair is None:
        raise SystemExit(
            f"unsupported input {path!r} (have {', '.join(sorted(IMPORTERS))})")
    category, op = pair
    getattr(bpy.ops, category).__getattribute__(op)(filepath=path)
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise SystemExit(f"{path}: imported no mesh objects")
    return meshes


def join_to_one(meshes):
    """One object so framing and the world matrix stay trivial."""
    bpy.ops.object.select_all(action="DESELECT")
    for obj in meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    # Origin to the bounds centre so the camera orbits the subject rather than the
    # corner of its bounding box -- AI meshes routinely sit offset from origin.
    bpy.ops.object.origin_set(type="ORIGIN_GEOMETRY", center="BOUNDS")
    return obj


def shade_smooth(obj):
    """The shape model emits POSITION only. Unsmoothed that reads as a faceted
    low-poly rock, and every review note ends up being about facets instead of
    about the silhouette."""
    for poly in obj.data.polygons:
        poly.use_smooth = True


def add_lighting():
    key = bpy.data.lights.new("key", "SUN")
    key.energy = 3.0
    key.angle = math.radians(8.0)
    key_obj = bpy.data.objects.new("key", key)
    bpy.context.collection.objects.link(key_obj)
    key_obj.rotation_euler = (math.radians(55.0), math.radians(-12.0), math.radians(25.0))

    fill = bpy.data.lights.new("fill", "SUN")
    fill.energy = 1.1
    fill_obj = bpy.data.objects.new("fill", fill)
    bpy.context.collection.objects.link(fill_obj)
    fill_obj.rotation_euler = (math.radians(-40.0), math.radians(10.0),
                               math.radians(-140.0))

    world = bpy.data.worlds.new("world")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.16, 0.17, 0.20, 1.0)
        bg.inputs[1].default_value = 1.0
    bpy.context.scene.world = world


def world_radius(obj):
    """Largest world-space distance from the origin to a real vertex.

    obj.bound_box is stale until the view layer updates, and even then it is a
    box-corner distance rather than a frame-fitting radius. Trusting it here is
    what crops the head and feet off a standing character.
    """
    bpy.context.view_layer.update()
    centre = obj.matrix_world.translation
    return max((obj.matrix_world @ v.co - centre).length for v in obj.data.vertices)


def aim_camera(obj, yaw_deg):
    """Orbit one camera around the subject, fitted to its tallest axis."""
    centre = obj.matrix_world.translation
    radius = world_radius(obj)

    cam_data = bpy.data.cameras.new("cam")
    cam_data.lens = 55
    cam_data.sensor_width = 36.0
    # Vertical fit: a standing character is far taller than wide, so a horizontal
    # fit crops head or feet at any sensible distance.
    cam_data.sensor_fit = "VERTICAL"
    scene = bpy.context.scene
    ratio = scene.render.resolution_y / scene.render.resolution_x
    # The trap: with a VERTICAL fit Blender maps the sensor onto the vertical
    # axis using sensor_HEIGHT, not sensor_width. Setting only sensor_width leaves
    # sensor_height at its 24 mm default, so the real vertical field of view is
    # atan(12/55)=12 degrees while the fit below assumes atan(18/55)=18 -- and every
    # render comes back cropped at the neck and the knees, which looks like a
    # framing-constant problem rather than an unset property.
    cam_data.sensor_height = cam_data.sensor_width * ratio
    # Half the film height, in mm. lens / half-film is the cotangent of the half
    # field of view, which converts a world radius into a camera distance.
    film_half = cam_data.sensor_height / 2.0
    dist = radius * cam_data.lens / film_half * 1.08  # 8 % margin so nothing clips

    cam = bpy.data.objects.new("cam", cam_data)
    bpy.context.collection.objects.link(cam)

    elev = math.radians(12.0)  # small lift so head-to-feet reads; dead-on hides it
    a = math.radians(yaw_deg)
    cam.location = (
        centre.x + dist * math.cos(elev) * math.sin(a),
        centre.y + dist * math.cos(elev) * math.cos(a),
        centre.z + dist * math.sin(elev),
    )
    cam.rotation_euler = (centre - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam
    return cam


def build_sheet(paths, out):
    """Stack the per-view renders into one PNG using Blender's bundled numpy.

    Blender's Python has no PIL, and a reviewer should not open four files to
    answer one question.
    """
    images = [bpy.data.images.load(p) for p in paths]
    width, height = images[0].size[:]
    if any(im.size[:] != (width, height) for im in images):
        raise SystemExit("view renders differ in size; cannot stack them")

    canvas_h = height * len(images)
    sheet = bpy.data.images.new("sheet", width, canvas_h, alpha=False)
    buf = np.empty(width * canvas_h * 4, dtype=np.float32)
    canvas = buf.reshape(canvas_h, width, 4)
    flat = np.empty(width * height * 4, dtype=np.float32)
    for i, im in enumerate(images):
        # pixels[] starts at the BOTTOM-left row, so view 0 belongs in the top band.
        im.pixels.foreach_get(flat)
        band_top = height * (len(images) - i)
        canvas[band_top - height:band_top] = flat.reshape(height, width, 4)
    sheet.pixels.foreach_set(buf)
    sheet.filepath_raw = out
    sheet.file_format = "PNG"
    sheet.save()

    for im in images:
        path = im.filepath
        bpy.data.images.remove(im)
        if path and os.path.exists(path):
            os.remove(path)


def main():
    src, out, yaws, width = parse_args(sys.argv)
    src = os.path.abspath(src)
    out = os.path.abspath(out)
    if not os.path.exists(src):
        raise SystemExit(f"no such file: {src}")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    obj = join_to_one(import_model(src))
    shade_smooth(obj)
    add_lighting()

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "SINGLE"
    scene.display.shading.single_color = (0.62, 0.60, 0.58)
    scene.display.shading.show_cavity = True
    scene.display.shading.show_shadows = True
    scene.render.resolution_x = width
    scene.render.resolution_y = width
    scene.render.image_settings.file_format = "PNG"

    tmp_dir = os.path.dirname(out) or "."
    base = os.path.splitext(os.path.basename(out))[0]
    parts = []
    for i, yaw in enumerate(yaws):
        aim_camera(obj, yaw)
        path = os.path.join(tmp_dir, f".{base}_view{i:02d}.png")
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        parts.append(path)

    build_sheet(parts, out)
    dims = obj.dimensions
    print(f"PREVIEW: {out}  {len(yaws)} views {yaws}")
    print(f"         bounds {dims.x:.2f} x {dims.y:.2f} x {dims.z:.2f} "
          "(a humanoid should come out near 1.8 units tall)")


if __name__ == "__main__":
    main()
