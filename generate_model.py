#!/usr/bin/env python3
"""Turn one character render into a GLB mesh with ComfyUI's image-to-3D server.

This is the mesh half of the character pipeline:

    generate_asset.py  -> photoreal render  ->  generate_model.py  ->  GLB
                                                      |
                                            rig_character.py -> rigged GLB

Usage:
    python generate_model.py outputs/ninja/…_original.png
    python generate_model.py render.png --seed 7 --steps 40 -o outputs/ninja3d
    python generate_model.py render.png --dry-run      # resolve, don't queue

Unlike generate_asset.py this talks to the **comfyui:3d** server, not the one
on 8188: the Hy3D nodes only exist in that image, and 10 GB of VRAM cannot hold
a diffusion checkpoint and the shape DiT at the same time. The port comes from
the workflow's `_meta.port` so the SSH-tunnel case keeps working -- only the
port is swapped, the host stays whatever COMFYUI_ADDRESS says.

Self-contained on purpose (see CLAUDE.md: no abstractions for one-shot CLIs).
The ComfyUI plumbing here deliberately mirrors generate_asset.py's rather than
importing it, so a change to the sprite path cannot silently break the mesh
path.
"""

import argparse
import json
import logging
import os
import shutil
import struct
import sys
import time
import urllib.parse
import urllib.request
import uuid

import websocket

import cv2
import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
COMFYUI_SERVER_ADDRESS = os.environ.get("COMFYUI_ADDRESS", "192.168.1.151:8188")
WORKFLOWS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "workflows")
OUTPUT_DIR = "./outputs"
DEFAULT_WORKFLOW = "character_3d"

# A GLB that comes back with fewer triangles than this is a failed generation
# (a blob, or the model segmenting the backdrop as the subject), not a bad
# character. Real runs of this graph land in the tens of thousands even after
# decimation, so this only catches the catastrophic cases.
MIN_TRIANGLES = 500

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Workflow handling
# ---------------------------------------------------------------------------
def load_workflow(name):
    """Load workflows/<name>.json and check it is a mesh workflow.

    The top-level `_meta` block is *returned*, not left in the graph: ComfyUI's
    /prompt endpoint walks every top-level key as if it were a node, so leaving
    it there fails the whole queue with `Node 'ID #_meta' has no class_type`.
    Per-node `_meta` (the UI titles) is fine and stays put.
    """
    path = name if os.path.isabs(name) else os.path.join(WORKFLOWS_DIR, f"{name}.json")
    with open(path) as f:
        workflow = json.load(f)
    meta = workflow.pop("_meta", {})
    if meta.get("mode") != "mesh":
        raise ValueError(
            f"{path}: _meta.mode is {meta.get('mode')!r}, expected 'mesh'. "
            "generate_model.py only runs image-to-3D graphs; images go to "
            "generate_asset.py.")
    return path, workflow, meta


def resolve_mesh_address(explicit, meta):
    """Which host:port to talk to for a mesh workflow.

    The workflow's `_meta.port` wins over the port in COMFYUI_ADDRESS, but only
    the port: off the home LAN COMFYUI_ADDRESS is localhost through
    scripts/comfyui_tunnel.sh, and blindly using 192.168.1.151:8189 there would
    be unroutable. Same host, mesh port -- which is exactly how the tunnel
    script would be extended if the 3D server needs tunneling too.
    """
    if explicit:
        return explicit
    addr = COMFYUI_SERVER_ADDRESS
    port = meta.get("port")
    if port:
        host = addr.rsplit(":", 1)[0] if ":" in addr else addr
        return f"{host}:{port}"
    return addr


# ---------------------------------------------------------------------------
# ComfyUI client (mirrors generate_asset.py -- see module docstring)
# ---------------------------------------------------------------------------
def queue_prompt(address, client_id, prompt_workflow):
    url = f"http://{address}/prompt"
    payload = {"prompt": prompt_workflow, "client_id": client_id}
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            result = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        # ComfyUI validates the whole graph before running any of it, so this
        # body is the single most useful diagnostic this script can print.
        body = e.read().decode("utf-8", "replace")
        log.error("queue_prompt: HTTP %s — %s", e.code, body)
        raise
    log.info("Queued prompt_id=%s", result.get("prompt_id"))
    return result


def upload_image(address, image_path, client_id):
    """Upload a file to ComfyUI's input dir; return the name it stored it as.

    The returned name is authoritative, not the basename: ComfyUI renames an
    upload that collides with an existing file (`file [1].png`), and a workflow
    pointing at the original name would then silently load the *older* image
    and produce a mesh of yesterday's character.
    """
    filename = os.path.basename(image_path)
    with open(image_path, "rb") as f:
        data = f.read()

    boundary = f"----FormBoundary{client_id}"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{filename}"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n"
    ).encode("utf-8") + data + f"\r\n--{boundary}--\r\n".encode("utf-8")

    req = urllib.request.Request(
        f"http://{address}/upload/image", data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}",
                 "X-Comfy-Client-ID": client_id},
        method="POST")
    with urllib.request.urlopen(req, timeout=60) as resp:
        result = json.loads(resp.read().decode("utf-8"))
    name = result.get("name", filename)
    if name != filename:
        log.info("Uploaded as %r (ComfyUI renamed it to avoid a collision)", name)
    return {"name": name, "subfolder": result.get("subfolder", ""),
            "type": result.get("type", "input")}


def get_history(address, client_id, prompt_id):
    url = f"http://{address}/history/{urllib.parse.quote(prompt_id)}"
    req = urllib.request.Request(url)
    req.add_header("X-Comfy-Client-ID", client_id)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_for_completion(address, client_id, prompt_id, timeout):
    """Block until the prompt finishes. Returns the history entry.

    Waits for the run to END, not for an image to appear -- a mesh workflow has
    no SaveImage, so generate_asset.py's "first image in history" signal does
    not exist here. `executing` with node=None is ComfyUI's end-of-run message;
    history polling is the fallback when the socket goes quiet.
    """
    ws_url = f"ws://{address}/ws?client_id={client_id}"
    log.info("Connecting to %s", ws_url)
    ws = websocket.WebSocket()
    ws.connect(ws_url)
    ws.settimeout(10.0)
    start = time.monotonic()
    try:
        while True:
            if time.monotonic() - start > timeout:
                raise TimeoutError(f"Timed out after {timeout}s waiting for {prompt_id}")
            try:
                raw = ws.recv()
            except websocket.WebSocketTimeoutException:
                entry = get_history(address, client_id, prompt_id).get(prompt_id)
                if entry and entry.get("status", {}).get("completed", True) is not False:
                    if entry.get("status", {}).get("status_str"):
                        return entry
                continue
            except Exception as e:
                log.debug("WS recv error (%s), falling back to history", e)
                time.sleep(2)
                entry = get_history(address, client_id, prompt_id).get(prompt_id)
                if entry:
                    return entry
                continue

            if not raw:
                continue
            msg = json.loads(raw)
            mtype = msg.get("type")
            data = msg.get("data", {})
            if mtype == "executing" and data.get("prompt_id") == prompt_id:
                if data.get("node") is None:
                    log.info("Run finished in %.1fs", time.monotonic() - start)
                    return get_history(address, client_id, prompt_id).get(prompt_id, {})
            elif mtype == "execution_error":
                raise RuntimeError(
                    f"ComfyUI execution error in node {data.get('node_id')} "
                    f"({data.get('node_type')}): {data.get('exception_message')}\n"
                    f"{str(data.get('traceback', ''))[-1500:]}")
            elif mtype == "progress":
                pct = data.get("value", 0) / max(data.get("max", 1), 1) * 100
                log.info("progress %.0f%%", pct)
    finally:
        ws.close()


def check_status(entry):
    status = entry.get("status", {}) if entry else {}
    if status.get("status_str") not in (None, "success"):
        raise RuntimeError(f"ComfyUI reported status={status.get('status_str')!r}: "
                           f"{status.get('messages')}")


def download_file(address, filename, subfolder, file_type, dest_path):
    params = urllib.parse.urlencode({"filename": filename, "subfolder": subfolder,
                                     "type": file_type})
    url = f"http://{address}/view?{params}"
    with urllib.request.urlopen(url, timeout=300) as resp:
        data = resp.read()
    with open(dest_path, "wb") as f:
        f.write(data)
    log.info("Downloaded %s (%d bytes)", dest_path, len(data))
    return dest_path


def find_exported_file(entry, export_node, prefix):
    """Locate the exported mesh in the run's history.

    Hy3DExportMesh's output is a plain STRING path, and ComfyUI only records
    string outputs in history for some node shapes, so try history first and
    fall back to the deterministic filename the node builds:
    `<prefix>_<counter:05>_.glb`. generate_model.py makes the prefix unique per
    run, which is what makes counter 00001 a safe first guess.
    """
    outputs = (entry or {}).get("outputs", {})
    node_out = outputs.get(str(export_node), {})
    for key in ("glb_path", "gltf_path", "filename", "text", "result"):
        val = node_out.get(key)
        if isinstance(val, str) and val:
            sub, _, name = val.rpartition("/")
            return name, sub, "output"
    if not node_out:
        # Some ComfyUI versions put bare string outputs under "images"-like
        # lists; nothing else in this graph produces output files, so take a
        # single plausible entry if one exists.
        for out in outputs.values():
            for key, val in out.items():
                if isinstance(val, list) and val and isinstance(val[0], dict) \
                        and "filename" in val[0]:
                    f = val[0]
                    return f["filename"], f.get("subfolder", ""), f.get("type", "output")

    # Normal path, not an error: Hy3DExportMesh returns a plain STRING, so it has
    # no image-style history output to read. The prefix is unique per run, so the
    # counter is deterministic and this guess can only match this run's file.
    stem, _, _ = prefix.rpartition("/")
    sub, base = stem, f"{prefix}_00001_.glb"
    log.info(
        "Export node returns a STRING (no history output); using its deterministic "
        "name %s", os.path.join(sub or ".", os.path.basename(base)),
    )
    return os.path.basename(base), sub, "output"


# ---------------------------------------------------------------------------
# GLB inspection (dependency-free, so the gate runs without trimesh)
# ---------------------------------------------------------------------------
def _positions_from_glb(doc, bin_payload):
    """Concatenate every POSITION accessor into one (N, 3) float array.

    Vertex *coordinates*, not just counts, are what make a backdrop plate
    detectable: a plate is a plane, so a large share of the vertices sit at
    nearly the same coordinate along one axis. Counts and bounding boxes cannot
    see it -- a fused plate merely widens the bounding box, and a character
    carrying two katanas widens it the same way.

    *bin_payload* must be the BIN chunk's own bytes, not the file: a chunk is
    [length][type][data], so the data starts 4 bytes after where a search for
    b"BIN\\x00" lands, and reading from there runs 4 bytes past the end of the
    last accessor.

    Only float32 VEC3 accessors are decoded, which is what the exporter emits.
    """
    views = doc.get("bufferViews", [])
    parts = []
    for mesh in doc.get("meshes", []):
        for prim in mesh.get("primitives", []):
            idx = prim.get("attributes", {}).get("POSITION")
            if idx is None:
                continue
            acc = doc["accessors"][idx]
            if acc.get("componentType") != 5126 or acc.get("type") != "VEC3":
                continue
            view = views[acc["bufferView"]]
            start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
            count = acc.get("count", 0) * 3
            parts.append(np.frombuffer(bin_payload, dtype="<f4", count=count,
                                       offset=start).reshape(-1, 3))
    return np.concatenate(parts) if parts else None


def _index_accessor(doc, bin_payload, acc):
    """Decode an index accessor. glTF allows three integer widths."""
    dt = {5121: "<u1", 5123: "<u2", 5125: "<u4"}.get(acc.get("componentType"))
    if dt is None:
        return None
    view = doc["bufferViews"][acc["bufferView"]]
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    return np.frombuffer(bin_payload, dtype=dt, count=acc.get("count", 0),
                         offset=start)


def _shell_stats(doc, bin_payload):
    """How much of the surface is a flat sheet glued to the bounding box.

    This is how a reconstructed backdrop announces itself, and only surface
    *area* sees it. A plate is a plane, so a decimator gives it almost no
    triangles: measured under 3% of the vertices on a mesh whose 4-view preview
    is unmistakably a character welded inside an open box. Two cheaper tests were
    tried on that same mesh and both passed it, which is why they are not here:
    vertex counts per bounding-box end, and axis spans compared against humanoid
    proportions (a plate 0.47 deep behind a 1.97 tall figure is a plausible
    torso depth, and a character carrying two katanas is wide anyway).

    A triangle counts toward an end only when all three of its vertices are
    within 1% of the span of that extreme, so a rounded shoulder grazing the
    boundary contributes nothing. Axes are glTF's: X right, Y up, Z toward the
    camera -- a backdrop plate lands on z.
    """
    tris_v = []  # triangle corner coordinates, one (n, 3, 3) block per primitive
    verts_1 = []  # vertex coordinates, same order, for the cheap vertex counts
    for mesh in doc.get("meshes", []):
        for prim in mesh.get("primitives", []):
            idx = prim.get("attributes", {}).get("POSITION")
            if idx is None:
                continue
            acc = doc["accessors"][idx]
            if acc.get("componentType") != 5126 or acc.get("type") != "VEC3":
                continue
            view = doc["bufferViews"][acc["bufferView"]]
            start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
            verts = np.frombuffer(bin_payload, dtype="<f4",
                                  count=acc.get("count", 0) * 3,
                                  offset=start).reshape(-1, 3)
            verts_1.append(verts)
            ia = prim.get("indices")
            if ia is None:
                tri = np.arange(len(verts) - len(verts) % 3, dtype="<u4")
            else:
                tri = _index_accessor(doc, bin_payload, doc["accessors"][ia])
                if tri is None:
                    continue
            tri = tri[: len(tri) - len(tri) % 3].reshape(-1, 3)
            keep = tri[(tri < len(verts)).all(axis=1)]
            if len(keep):
                tris_v.append(verts[keep])
    if not verts_1 or not tris_v:
        return None
    all_verts = np.concatenate(verts_1)
    all_tris = np.concatenate(tris_v)
    lo_all = all_verts.min(axis=0)
    hi_all = all_verts.max(axis=0)
    eps = np.maximum(hi_all - lo_all, 1e-6) * 0.01

    a, b, c = all_tris[:, 0], all_tris[:, 1], all_tris[:, 2]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) * 0.5
    total = float(area.sum())
    if total <= 0:
        return None
    tmin, tmax = all_tris.min(axis=1), all_tris.max(axis=1)
    area_lo, area_hi, vert_lo, vert_hi, bin_share = [], [], [], [], []
    for axis in range(3):
        area_lo.append(round(float(area[tmin[:, axis] <= lo_all[axis] + eps[axis]].sum())
                             / total, 4))
        area_hi.append(round(float(area[tmax[:, axis] >= hi_all[axis] - eps[axis]].sum())
                             / total, 4))
        vert_lo.append(round(float((all_verts[:, axis] <= lo_all[axis] + eps[axis]).mean()), 4))
        vert_hi.append(round(float((all_verts[:, axis] >= hi_all[axis] - eps[axis]).mean()), 4))
        # Area concentrated in one tenth of the axis. This is the detector that
        # catches a sheet sitting *in front of* the bounding box, where the
        # bbox-face rules above cannot see it: the rearmost vertex is often a
        # sword tip or a hood, leaving the plate an interior slice.
        centres = all_tris[:, :, axis].mean(axis=1)
        hist, _ = np.histogram(centres, bins=10,
                               range=(float(lo_all[axis]), float(hi_all[axis])),
                               weights=area)
        bin_share.append(round(float(hist.max()) / total, 4))
    return {
        "axis": ["x", "y", "z"],
        "area_at_min": area_lo,
        "area_at_max": area_hi,
        "vertices_at_min": vert_lo,
        "vertices_at_max": vert_hi,
        "worst_tenth": bin_share,
        "total_area": round(total, 4),
        "extents": [[round(float(v), 4) for v in lo_all],
                    [round(float(v), 4) for v in hi_all]],
    }


def glb_summary(path):
    """Read the GLB header + JSON chunk and return mesh statistics.

    Parsing the container by hand rather than importing trimesh/pygltflib keeps
    this runnable in the bare project env. What matters here is catching a bad
    generation before it reaches Blender: a mesh with no faces, or no normals,
    or no UVs is not a character.
    """
    with open(path, "rb") as f:
        blob = f.read()
    if len(blob) < 12 or blob[:4] != b"glTF":
        raise ValueError(f"{path}: not a glTF binary file (magic is {blob[:4]!r})")
    version, total = struct.unpack("<II", blob[4:12])
    chunks = []
    off = 12
    doc = None
    bin_chunk = 0
    bin_payload = b""
    while off + 8 <= len(blob):
        clen, ctype = struct.unpack("<II", blob[off:off + 8])
        payload = blob[off + 8: off + 8 + clen]
        # ctype is a uint32 chunk type ('JSON'/'BIN\0' big-endian), not bytes.
        chunks.append((ctype.to_bytes(4, "big").decode("latin-1"), clen))
        if ctype == 0x4E4F534A:  # 'JSON'
            doc = json.loads(payload.decode("utf-8"))
        elif ctype == 0x004E4942:  # 'BIN\x00'
            bin_chunk = clen
            bin_payload = payload
        off += 8 + clen
    if doc is None:
        raise ValueError(f"{path}: glb has no JSON chunk (chunks={chunks})")
    if total != len(blob):
        log.warning("glb header says %d bytes, file is %d — truncated download?",
                    total, len(blob))

    accessors = doc.get("accessors", [])
    meshes = doc.get("meshes", [])
    tris = verts = 0
    attrs = set()
    for m in meshes:
        for prim in m.get("primitives", {}):
            for name, idx in prim.get("attributes", {}).items():
                attrs.add(name.split("_")[0])
                if name == "POSITION":
                    verts += accessors[idx].get("count", 0)
            indices = prim.get("indices")
            if indices is not None:
                tris += accessors[indices].get("count", 0) // 3
            elif "POSITION" in prim.get("attributes", {}):
                tris += accessors[prim["attributes"]["POSITION"]].get("count", 0) // 3

    return {
        "version": version,
        "file_bytes": len(blob),
        "json_bytes": len(json.dumps(doc)),
        "bin_bytes": bin_chunk,
        "meshes": len(meshes),
        "nodes": len(doc.get("nodes", [])),
        "materials": len(doc.get("materials", [])),
        "images": len(doc.get("images", [])),
        "triangles": tris,
        "vertices": verts,
        "vertex_attributes": sorted(attrs),
        "has_skin": bool(doc.get("skins")),
        "has_animation": bool(doc.get("animations")),
        "shell": _shell_stats(doc, bin_payload) if bin_payload else None,
    }


def gate_mesh(stats, source_size=None):
    """Turn the GLB numbers into pass/warn statements a human can act on."""
    problems = []
    if stats["triangles"] < MIN_TRIANGLES:
        problems.append(f"only {stats['triangles']} triangles — this is not a "
                        "character, most likely the model meshed the backdrop")
    if "POSITION" not in stats["vertex_attributes"]:
        problems.append("no POSITION attribute")
    warnings = []
    if "NORMAL" not in stats["vertex_attributes"]:
        warnings.append("no NORMALs: lighting will be faceted until normals are "
                        "baked (Blender: shade smooth + custom split normals)")
    if "TEXCOORD" not in stats["vertex_attributes"]:
        warnings.append("no TEXCOORD_0: nothing to project a texture onto, the "
                        "mesh needs a UV unwrap before texturing")
    if not stats["images"]:
        warnings.append("no embedded texture (expected: texturing is a later step)")
    shell = stats.get("shell")
    if shell:
        # A backdrop sheet is measured in *area*, because it is a plane and a
        # decimator gives a plane almost no triangles: a preview that is
        # unmistakably a character welded inside an open box puts under 3% of the
        # vertices on the sheet, and a fused sheet only widens the bounding box --
        # which a character carrying two katanas does anyway. That is why the old
        # tests (vertex counts, axis spans against humanoid proportions) both
        # passed it.
        #
        # Two rules, separated by a wide margin over the generated characters on
        # disk. Sides = the four x/z faces: a clean body leaves 0.1-4.9% there
        # while a backdrop leaves 22.7-37.9%, so 12% divides them. A single face
        # over 10% is a sheet even on its own. The y faces are held to 15% because
        # the model flattens boot soles and crowns into real discs measuring
        # 6-9%; a genuine floor plate is therefore not distinguishable from feet
        # and is not claimed here.
        sides = sum(shell["area_at_min"][i] + shell["area_at_max"][i] for i in (0, 2))
        faces = [(shell["area_at_min"][i], shell["axis"][i], "low") for i in range(3)]
        faces += [(shell["area_at_max"][i], shell["axis"][i], "high") for i in range(3)]
        sheet = False
        for frac, axis_name, end in faces:
            limit = 0.15 if axis_name == "y" else 0.10
            if frac > limit:
                sheet = True
                warnings.append(
                    f"{100 * frac:.0f}% of the surface is flat against the "
                    f"{axis_name}-axis {end} bounding-box face: a sheet of "
                    f"backdrop, not anatomy")
        if sides > 0.12:
            sheet = True
            warnings.append(
                f"{100 * sides:.0f}% of the surface lies on the four side "
                f"bounding-box faces (clean bodies reach 5%): the character is "
                f"probably enclosed in a reconstructed backdrop box")
        # A sheet hiding inside the bounding box, which the rules above miss: the
        # rearmost vertex is usually a sword tip or the hood, so a plate a few
        # centimetres in front of it is not on any face. Measured worst tenth of
        # the depth axis: 19% and 29% on meshes with no visible sheet, 53-69% on
        # meshes whose preview shows one, so 40% sits in the gap. Only depth is
        # gated: the same statistic on the width axis is 16-25% even on a clean
        # body, because that is simply where a torso and two arms are.
        if shell["worst_tenth"][2] > 0.40:
            sheet = True
            warnings.append(
                f"{100 * shell['worst_tenth'][2]:.0f}% of the surface sits inside "
                f"one tenth of the depth: a backdrop sheet at that depth, not a "
                f"body part")
        if sheet:
            warnings.append("confirm with scripts/render_mesh_preview.py and "
                            "delete the sheet before rigging")
    log.info("Mesh: %d triangles, %d vertices, %d materials, attrs=%s",
             stats["triangles"], stats["vertices"], stats["materials"],
             ",".join(stats["vertex_attributes"]) or "none")
    for w in warnings:
        log.warning("Mesh check: %s", w)
    for p in problems:
        log.error("Mesh check FAILED: %s", p)
    return not problems


# ---------------------------------------------------------------------------
# Input preparation
# ---------------------------------------------------------------------------
def prepare_mesh_input(src_png, dest_dir, margin=0.14, out_name=None):
    """Build the file the shape model actually sees: the subject on a flat square
    canvas with its silhouette in the alpha channel.

    Two separately measured failures are fixed here, both from handing the render
    straight from generate_asset.py to the mesh model:

    1. Clipped head and feet. A good full-body render fills the frame by design --
       the ninja's hood sat 1.4 % from the top edge and its boot soles 1.4 % from
       the bottom. The reconstruction normalises the subject into a unit box, so
       anything at the picture border lands at the edge of the sampled volume and
       gets cut: the first mesh came back with **no head at all** and blunt stubs
       where the feet were, from a render that clearly had both. Reframing at a
       0.14 margin brought head and boots back.
    2. The backdrop came through as geometry. Unmasked, the model reconstructs the
       whole photograph, so the flat grey background arrived as a big slab behind
       the character plus a floor plate -- fused into the body, so no floator
       remover could drop it. The mask is multiplied into the image inside the
       conditioner (shapegen/models/conditioner.py does `image = image * mask`),
       so 1 = subject and 0 = background. ComfyUI's LoadImage exposes an RGBA
       file's alpha channel as its MASK output, so ONE uploaded file can drive
       both the image and the mask.

    margin=None still adds the alpha without reframing, which is worth having on
    its own. Scale is capped at 1.0: downscaling the subject is always safe,
    upscaling invents detail.

    Returns (path, info). When the background cannot be keyed reliably the
    original file comes back with info None -- guessing here would silently eat a
    limb, and the caller warns that a backdrop slab is then likely.
    """
    src = Image.open(src_png)
    img = src.convert("RGB")
    arr = np.asarray(img, dtype=np.int16)
    h, w = arr.shape[:2]

    # An alpha that is already there (generate_asset.py --alpha) beats keying, so
    # use it and skip the colour guess entirely.
    extrema = src.getextrema()
    pre = src.mode in ("RGBA", "LA") and extrema[-1][0] < 255
    strip = max(2, min(h, w) // 50)
    border = np.concatenate([
        arr[:strip].reshape(-1, 3), arr[-strip:].reshape(-1, 3),
        arr[:, :strip].reshape(-1, 3), arr[:, -strip:].reshape(-1, 3)])
    bg = np.median(border, axis=0)

    if pre:
        mask = np.asarray(src.convert("RGBA").split()[-1]) > 127
        threshold, contrast = 0.0, 255.0
        log.info("Mask: using the render's own alpha channel (%.1f%% subject)",
                 100.0 * mask.mean())
    else:
        # Chebyshev distance against the border's median colour, thresholded at a
        # fraction of the image's own measured contrast, floored so a low-contrast
        # render is refused rather than keyed into a shapeless blob.
        diff = np.abs(arr - bg).max(axis=2)
        contrast = float(np.percentile(diff, 99))
        threshold = max(18.0, 0.35 * contrast)
        mask = diff > threshold

    # Fill enclosed background. Keying (and a badly matted alpha) leaves holes
    # wherever the subject happens to match the background colour -- dark armour
    # on a dark backdrop is the usual case, measured here at 8.2% of the frame --
    # and the conditioner multiplies this mask into the image, so a hole is not
    # cosmetic: the model is shown a black cavity inside the torso and
    # reconstructs one.
    #
    # The fill goes from the outside in, which is why it is not a generic hole
    # filler: label the background's connected components and keep only those that
    # never touch the picture border. Those are enclosed, hence subject. A real
    # gap between arm and torso stays 0 because it is open to the border.
    #
    # cv2 rather than PIL: ImageDraw.floodfill on Pillow 13 is a C routine that
    # quietly does nothing on mode "L", which looks exactly like an image with no
    # holes in it.
    bg_u8 = (~mask).astype(np.uint8)
    n_labels, labels = cv2.connectedComponents(bg_u8, connectivity=8)
    border_labels = set(labels[0, :]) | set(labels[-1, :]) \
        | set(labels[:, 0]) | set(labels[:, -1])
    enclosed = [lab for lab in range(1, n_labels) if lab not in border_labels]
    holes = np.isin(labels, enclosed) if enclosed else np.zeros_like(mask)
    hole_fraction = float(holes.mean())
    mask = mask | holes

    if contrast < 40 or mask.mean() < 0.02 or mask.mean() > 0.98:
        log.warning(
            "Mask: cannot key this render (contrast %.0f/255, subject %.1f%%) -- "
            "sending it unchanged. The mesh will probably include the backdrop as "
            "a slab; regenerate with a flat background or --alpha.",
            contrast, 100.0 * mask.mean())
        return src_png, None

    if hole_fraction > 0.1 * mask.mean():
        # Filling recovers the silhouette, but it is repairing a bad key and a
        # repair cannot restore detail the model was never shown: those pixels
        # were multiplied to black either way. So this is loud, and the fix is
        # upstream in the render rather than here.
        log.warning(
            "Mask: %.1f%% of the frame was background *inside* the silhouette -- "
            "the subject contains the backdrop's colour. Filled, but interior "
            "detail there is lost to the model; regenerate the render against a "
            "bright flat background.", 100.0 * hole_fraction)

    ys, xs = np.nonzero(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    cw, ch = x1 - x0, y1 - y0

    subject = img
    alpha = Image.fromarray((mask * 255).astype(np.uint8), mode="L")
    side = max(w, h)
    scale = 1.0
    if margin is not None:
        scale = min(side * (1.0 - 2.0 * margin) / max(cw, ch), 1.0)
        box = (x0, y0, x1, y1)
        size = (max(1, int(round(cw * scale))), max(1, int(round(ch * scale))))
        subject = img.crop(box).resize(size, Image.LANCZOS)
        # NEAREST, not LANCZOS: this is a binary silhouette and every intermediate
        # value would become a partially-weighted background pixel in the
        # conditioner, which is exactly what the mask exists to remove.
        alpha = alpha.crop(box).resize(size, Image.NEAREST)

    canvas = Image.new("RGB", (side, side), tuple(int(c) for c in bg))
    canvas.paste(subject, ((side - subject.width) // 2, (side - subject.height) // 2))
    mask_canvas = Image.new("L", (side, side), 0)
    mask_canvas.paste(alpha, ((side - alpha.width) // 2, (side - alpha.height) // 2))

    # Erode by one pixel. The band between the object and the background is
    # *background coloured* -- the render antialiased it -- so an exact mask
    # leaves a thin skirt of backdrop fused to the surface, and a skirt is exactly
    # what the octree turns into fuzz hanging off the shoulders and sword edges.
    # Over-eroding would eat thin geometry, hence one 3x3 pass, and the amount
    # removed is reported rather than assumed.
    keep = np.asarray(mask_canvas) > 127
    pad = np.pad(keep, 1, mode="constant", constant_values=False)
    eroded = keep & pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:] \
        & pad[:-2, :-2] & pad[:-2, 2:] & pad[2:, :-2] & pad[2:, 2:]
    erode_px = int(keep.sum() - eroded.sum())
    canvas.putalpha(Image.fromarray((eroded * 255).astype(np.uint8), mode="L"))

    out = os.path.join(dest_dir, out_name or (os.path.splitext(
        os.path.basename(src_png))[0] + "_prep.png"))
    canvas.save(out)
    before = (1.0 - max(ch / h, cw / w)) / 2.0
    info = {
        "margin": margin,
        "canvas": [side, side],
        "subject_bbox": [x0, y0, x1 - x0, y1 - y0],
        "scale": round(scale, 4),
        "border_gap_before": round(before, 4),
        "subject_fraction": round(float(mask.mean()), 4),
        "alpha_source": "render" if pre else "keyed",
        "key_threshold": round(threshold, 1),
        "hole_fraction": round(hole_fraction, 4),
        "erode_px": erode_px,
        "bg_colour": [int(c) for c in bg],
    }
    log.info("Prep: subject %.1f%% of pixels, border gap %.1f%% -> %s%.1f%%, "
             "bbox %dx%d on a %dx%d canvas at scale %.2f (%s alpha)",
             100.0 * mask.mean(), 100.0 * before,
             "" if margin is None else "now ", 100.0 * (margin or before),
             cw, ch, side, side, scale, info["alpha_source"])
    return out, info


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def generate_model(image_path, workflow_name=DEFAULT_WORKFLOW, seed=42, steps=None,
                   guidance=None, max_faces=None, output_dir=OUTPUT_DIR,
                   address=None, timeout=1800, dry_run=False, pad=0.14,
                   use_mask=True):
    """Generate a GLB from a single character render. Returns the saved path."""
    wf_path, workflow, meta = load_workflow(workflow_name)
    addr = resolve_mesh_address(address, meta)
    log.info("Mesh server: %s (workflow %s)", addr, os.path.basename(wf_path))
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"no such image: {image_path}")

    image_node = str(meta.get("image_node", "1"))
    seed_node = str(meta.get("seed_node", "3"))
    export_node = str(meta.get("export_node", "5"))

    if seed is not None:
        workflow[seed_node]["inputs"]["seed"] = seed
    if steps is not None:
        workflow[seed_node]["inputs"]["steps"] = steps
    if guidance is not None:
        workflow[seed_node]["inputs"]["guidance_scale"] = guidance
    if max_faces is not None:
        # Decimation lives on the postprocess node, found by role rather than by
        # hard-coded id, so a workflow can insert or reorder nodes freely.
        for node in workflow.values():
            if isinstance(node, dict) and node.get("class_type") == "Hy3DPostprocessMesh":
                node["inputs"]["reduce_faces"] = True
                node["inputs"]["max_facenum"] = max_faces

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    stem = os.path.splitext(os.path.basename(image_path))[0][:48]
    dest_dir = os.path.abspath(output_dir)
    os.makedirs(dest_dir, exist_ok=True)
    # Reframe before anything else: what gets uploaded IS the model's input, so
    # the padded file must exist before the upload and be recorded in the sidecar.
    # Always run: masking the subject matters even when the reframe is disabled
    # (--no-pad), because an unmasked render reconstructs its backdrop as a slab.
    mesh_input, pad_info = prepare_mesh_input(
        image_path, dest_dir, margin=(pad if pad else None),
        out_name=f"{timestamp}_{stem}_prep.png")
    # A unique prefix per run is load-bearing, see find_exported_file(): the
    # node's counter restarts per prefix, so uniqueness is what makes the
    # output name predictable enough to fetch over HTTP.
    prefix = f"3D/{timestamp}_{stem}"
    workflow[export_node]["inputs"]["filename_prefix"] = prefix
    file_format = workflow[export_node]["inputs"].get("file_format", "glb")

    if dry_run:
        print(json.dumps(workflow, indent=2))
        log.info("Dry run: would upload %r to node %s and export %s.glb",
                 stem, image_node, prefix)
        return None

    if not use_mask:
        # An ablation, not a convenience: whether a conditioning mask is actually
        # honoured has to be measurable, and a bad background key is easier to
        # recognise when the unmasked comparison is one flag away.
        dropped = 0
        for node in workflow.values():
            if isinstance(node, dict) and isinstance(node.get("inputs"), dict):
                if isinstance(node["inputs"].get("mask"), list):
                    del node["inputs"]["mask"]
                    dropped += 1
        log.warning("Mask: dropped from %d node(s), the backdrop will probably "
                    "come through as a slab", dropped)

    client_id = str(uuid.uuid4())
    uploaded = upload_image(addr, mesh_input, client_id)
    workflow[image_node]["inputs"]["image"] = (
        f"{uploaded['subfolder']}/{uploaded['name']}" if uploaded["subfolder"]
        else uploaded["name"])

    info = queue_prompt(addr, client_id, workflow)
    entry = wait_for_completion(addr, client_id, info["prompt_id"], timeout)
    check_status(entry)

    filename, subfolder, file_type = find_exported_file(entry, export_node, prefix)
    dest = os.path.join(dest_dir, f"{timestamp}_{stem}.{file_format}")
    remote = f"{subfolder}/{filename}" if subfolder else filename
    try:
        download_file(addr, remote, subfolder, file_type, dest)
    except urllib.error.HTTPError as e:
        raise RuntimeError(
            f"ComfyUI finished but {remote!r} is not downloadable (HTTP {e.code}). "
            f"The run's history outputs were: {json.dumps((entry or {}).get('outputs', {}))[:400]}"
        ) from e

    stats = glb_summary(dest)
    ok = gate_mesh(stats)

    # Sidecar: a mesh is meaningless without the exact render and settings that
    # produced it, and the rig step needs to be able to re-run this deterministically.
    sidecar = {
        "generated_at": timestamp,
        "workflow": os.path.basename(wf_path),
        "server": addr,
        "seed": workflow[seed_node]["inputs"].get("seed"),
        "steps": workflow[seed_node]["inputs"].get("steps"),
        "guidance_scale": workflow[seed_node]["inputs"].get("guidance_scale"),
        "source_image": os.path.abspath(image_path),
        "mesh_input_image": os.path.abspath(mesh_input),
        "input_prep": pad_info,
        "mask": bool(use_mask),
        "uploaded_as": uploaded["name"],
        "remote_path": remote,
        "stats": stats,
        "passed": ok,
    }
    with open(os.path.splitext(dest)[0] + ".json", "w") as f:
        json.dump(sidecar, f, indent=2)
    # Keep the source render next to the mesh: without it the mesh cannot be
    # re-textured or debugged a week later.
    shutil.copy2(image_path, os.path.join(dest_dir, f"{timestamp}_{stem}_source.png"))

    return dest


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("image", help="character render to convert (prefer the *_original.png)")
    ap.add_argument("-w", "--workflow", default=DEFAULT_WORKFLOW, help="mesh workflow name")
    ap.add_argument("--seed", type=int, default=42, help="0 for a random seed")
    ap.add_argument("--steps", type=int, default=None, help="diffusion steps (workflow default 30)")
    ap.add_argument("--guidance", type=float, default=None, help="guidance scale (default 5.5)")
    ap.add_argument("--max-faces", type=int, default=None,
                    help="decimate to this many faces (workflow default 40000)")
    ap.add_argument("-o", "--output-dir", default=OUTPUT_DIR)
    ap.add_argument("--address", default=None,
                    help="host:port override (default: COMFYUI_ADDRESS's host with the workflow's port)")
    ap.add_argument("--timeout", type=int, default=1800, help="seconds to wait for the run")
    ap.add_argument("--pad", type=float, default=0.14,
                    help="margin around the subject on the mesh input, as a fraction of the "
                         "frame (default 0.14). The model clips whatever touches the picture "
                         "border, and a good full-body render touches it by design.")
    ap.add_argument("--no-pad", action="store_true",
                    help="keep the render's own framing. The subject mask is still built and "
                         "sent, because an unmasked render reconstructs its backdrop as a slab")
    ap.add_argument("--no-mask", action="store_true",
                    help="send the render without a silhouette mask, to compare "
                         "against the masked result. The backdrop normally comes "
                         "back as a slab fused to the body, which is why the mask "
                         "is on by default")
    ap.add_argument("--dry-run", action="store_true", help="print the resolved workflow, queue nothing")
    args = ap.parse_args()

    if not os.path.exists(args.image):
        log.error("No such image: %s", args.image)
        return 1

    seed = args.seed if args.seed else int.from_bytes(os.urandom(4), "big")
    try:
        out = generate_model(args.image, workflow_name=args.workflow, seed=seed,
                             steps=args.steps, guidance=args.guidance,
                             max_faces=args.max_faces, output_dir=args.output_dir,
                             address=args.address, timeout=args.timeout,
                             dry_run=args.dry_run, pad=0.0 if args.no_pad else args.pad,
                             use_mask=not args.no_mask)
    except Exception as e:
        log.error("%s", e)
        return 1

    if out is None:
        return 0
    print(f"\nOK: {out}")
    print(f"Sidecar: {os.path.splitext(out)[0]}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
