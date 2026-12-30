#!/usr/bin/env python3
"""Generate a game sprite via ComfyUI and save it to a local output directory.

Usage as a CLI tool (agent invokes this in a shell):
    python generate_asset.py "pixel art medieval sword"
    python generate_asset.py "dirt texture tile" --output-dir ./assets
    python generate_asset.py "enemy goblin" -w pixart_character

Always saves the original generation plus resized versions at standard
pixel-art sizes (16x16, 32x32, 32x64, 64x32, 64x64, 128x128).

Usage as a library:
    from generate_asset import generate_asset
    paths = generate_asset("pixel art medieval sword")
    # paths is a list of saved file paths
"""

import argparse
import io
import json
import logging
import math
import os
import sys
import time
import urllib.request
import uuid
import websocket
from PIL import Image

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
COMFYUI_SERVER_ADDRESS = os.environ.get("COMFYUI_ADDRESS", "192.168.1.151:8188")
WORKFLOWS_DIR = os.path.join(os.path.dirname(__file__), "workflows")
OUTPUT_DIR = "./outputs"
DEFAULT_WORKFLOW = "texture_tile"

# Output palettes. Pixel art wants a small, deliberate palette: median-cut to
# 32 colours is what turns an SD gradient into crisp discrete steps. A 3D
# material albedo wants the opposite -- the same 32 colours collapse a smooth
# stone gradient into flat bands that read as wood grain, which is how the
# cave-crawler wall textures ended up unusable. Material mode therefore gets a
# generous palette by default. Both are overridable with -p, and -p 0 skips
# quantization entirely.
PIXEL_ART_PALETTE = 32
MATERIAL_PALETTE = 256

# Smallest preset worth writing for a 3D material. Below this a tile cannot
# wrap: downscaling turns opposite edge blocks into different content, so the
# seam stops being just another internal jump. Measured on the cave-crawler
# rock set -- 16x16 and 32x32 failed both axes, 64x64 failed x, 128x128 passed
# both, and the failures were identical at 256 and 32 colours, so this is a
# resolution limit and not something a bigger palette can fix.
MATERIAL_MIN_PRESET = 128

# Standard pixel-art tile sizes to always generate
RESOLUTION_PRESETS = [
    (16, 16),   # Tiny sprites / HUD icons
    (32, 32),   # Standard tile
    (32, 64),   # Tall character sprite
    (64, 32),   # Wide tile / ground texture
    (64, 64),   # Detailed sprite
    (128, 128), # Large sprite / UI element
]

# Prompt templates for different workflow types
PROMPT_TEMPLATES = {
    "texture": (
        "(pixel art:1.3), (seamless tileable texture:1.2), "
        "{user_prompt}, "
        "2D side-scroller game level asset, "
        "horizontal repeating pattern, "
        "16-bit platformer style, "
        "crisp macro pixels, clean details, "
        "uniform composition"
    ),
    "character": (
        "(pixel art:1.3), (game character sprite:1.2), "
        "{user_prompt}, "
        "2D side-scroller game character, "
        "16-bit platformer style, "
        "crisp macro pixels, clean details, "
        "front-facing pose, clear silhouette, "
        "transparent background"
    ),
    "animation": (
        "(pixel art:1.3), (game character sprite:1.2), "
        "{user_prompt}, "
        "same character, same outfit, same style, "
        "dynamic pose, 2D side-scroller game character, "
        "16-bit platformer style, crisp macro pixels, clean details, "
        "clear silhouette, transparent background"
    ),
    # For 3D surfaces. The engine supplies lighting, so the albedo must be flat
    # and non-directional: any baked highlight or shadow reads as a wrong-moving
    # light when the camera orbits. Deliberately the opposite of the "texture"
    # template above, which asks for a horizontal-only repeating pattern.
    "texture_3d": (
        "(seamless tileable material texture:1.3), "
        "{user_prompt}, "
        "top-down flat orthographic view, "
        "even diffuse lighting, flat albedo map, "
        "no shadows, no highlights, no specular, no perspective, "
        "no vignette, no baked lighting, uniform across the whole image, "
        "tileable in both axes, game material texture"
    ),
    # For feeding a 3D mesh generator, and for alpha billboards. The opposite of
    # every template above on purpose: no "(pixel art:1.3)" weight, no
    # "16-bit platformer style", no "transparent background" (diffusion cannot
    # emit alpha -- that phrase only ever asked for a flat backdrop, which
    # --alpha then keys out properly).
    #
    # Two clauses below look fussy and are actually the difference between a
    # usable and an unusable mesh input. "ONE single isolated character" is here
    # because SDXL, given a square canvas and the word "ninja", painted two of
    # them side by side plus a pair of loose shields -- and a mesh generator
    # reconstructs all of it as one object, so a duplicate subject is not a
    # cosmetic problem but a ruined mesh. "nothing else in frame" is the same
    # failure in its other form, and --alpha cannot rescue either: it keys by
    # colour distance, so a detached object painted in the hero's own leather
    # stays opaque forever.
    #
    # The camera and framing clauses are load-bearing, not decoration. A mesh
    # generator can only reconstruct what the render shows, so "full body" and
    # "feet visible" are hard requirements: a crop at the shins produces a legless
    # mesh, and the negative prompt's "cropped, out of frame" only pushes, it
    # cannot force. The neutral A-pose matters for the same reason -- an
    # arms-on-hips or mid-swing pose fuses limbs into the torso and the
    # auto-rigger cannot find the arms. And nothing may be blurred: --alpha keys
    # by colour distance from the corner, so a depth-of-field backdrop becomes a
    # halo.
    "photoreal": (
        "{user_prompt}, "
        "ONE single isolated character, only one person in frame, solo, centered, "
        "full body, head to toe, entire figure visible, both feet visible, "
        "standing neutral A-pose, arms slightly away from the body, "
        "photorealistic, realistic human anatomy, detailed face, "
        "natural skin with pores and wrinkles, realistic eyes, "
        "intricate costume detail, worn weathered materials, "
        "even soft lighting from all sides, flat even illumination, "
        "everything in focus, no depth of field, no motion blur, "
        "nothing else in frame, no additional props, no floating objects, "
        "no detached equipment, sharp silhouette"
    ),
}

# --views: camera clauses appended to the prompt, one generation per clause, so
# one character can be rendered from the angles an image-to-3D model wants.
#
# HONEST LIMITATION: plain txt2img does not preserve identity across renders.
# Keeping the seed fixed and changing only the camera clause keeps the *costume
# and palette* roughly similar but drifts the face and proportions, because the
# sampler has no memory of the other views. So a --views set is good enough to
# give a single-view mesh generator a better silhouette, and good enough for
# reference sheets, but it is NOT a true multiview set. For views that really
# agree, render one front view and drive generate_video.py --template turntable
# from it: the video model continues from the base image, so consecutive frames
# stay in character. See docs/character-pipeline.md.
VIEW_CLAUSES = {
    "front": "front view, facing the camera directly",
    "back": "viewed from behind, back facing the camera",
    "left": "side view from the left, full profile facing screen left",
    "right": "side view from the right, full profile facing screen right",
    "three_quarter_left": "three-quarter view, turned slightly to the left",
    "three_quarter_right": "three-quarter view, turned slightly to the right",
}

# What --views auto means: the four quarter-turn angles a mesh generator can
# actually use, in a fixed order so a run is reproducible.
VIEW_AUTO_ORDER = ("front", "left", "back", "right")

# --tiling values accepted by the CLI, mapped to the enum the SeamlessTile and
# MakeCircularVAE nodes actually take (verified against the live server's
# /object_info: enable | x_only | y_only | disable).
TILING_MODES = {
    "none": "disable",
    "x": "x_only",
    "y": "y_only",
    "xy": "enable",
}

# Nodes whose "tiling" input the --tiling flag rewrites. Both nodes of a pair
# must agree or the model wraps on one axis and the VAE on the other.
TILING_NODE_TYPES = ("SeamlessTile", "MakeCircularVAE")

# Nodes that resize the image on its way to the SaveImage node. --size has to
# rewrite these too, not just the latent: the graph's own resize decides what
# lands on disk, so patching only the latent changes the composition but not
# the output size. ImageScaleBy is deliberately absent - it takes a scale
# factor rather than a size, so there is nothing to pin.
RESIZE_NODES = {
    "ImageScale": ("width", "height"),
    "PixelArtDetectorSave": ("resize_w", "resize_h"),
}

# Generation dimensions are rounded up to this multiple: the VAE downsamples by
# 8 and SD1.5 was trained on 64px latent blocks, so an arbitrary size either
# fails or drifts.
SIZE_STEP = 64
MAX_GEN_DIM = 2048

# Suffixes for a derived 3D material set, in the order the game loads them.
# "_rough" rather than "_roughness" to match the convention the consumer
# (cave-crawler's texture loader) expects: wall_albedo / wall_normal / wall_rough.
PBR_MAP_SUFFIXES = ("albedo", "normal", "rough", "height", "ao")

# Bump relief, expressed as a fraction of the tile's own size, used when no
# material preset applies. See derive_pbr_maps(): relief rather than a raw
# gradient multiplier, because a per-pixel slope changes with resolution.
PBR_RELIEF_DEFAULT = 0.05

# Roughness is stretched into this range rather than using 0..1. Measured
# against reference materials whose true roughness spans std ~0.11-0.16: the
# narrower (0.55, 0.95) produced std ~0.07-0.09, a visibly dead surface. This
# width lands the derived std within ~15% of the true one.
PBR_ROUGHNESS_RANGE = (0.40, 0.95)

# Per-material tuning, measured against procedurally generated reference
# materials with known height and roughness fields (scripts/check_pbr_materials.py
# reproduces the numbers). Two things vary by material and cannot be one
# constant:
#   relief  -- how tall the surface relief is, as a fraction of the tile size.
#              Stone is chunky, brushed metal is nearly flat: a 16x spread.
#   rough   -- (detail, cavity, height) weights. Cavity-dominated is right for
#              porous materials, where grime collects in recesses, and wrong
#              for metal, where recesses are not what drives roughness.
# The generic weights deliberately trade correlation on stone/wood for never
# being anti-correlated on an unknown material; pick a preset when you know
# what the surface is.
PBR_MATERIAL_PRESETS = {
    "generic": {"relief": PBR_RELIEF_DEFAULT, "rough": (0.3, 0.3, 0.4)},
    "stone": {"relief": 0.08, "rough": (0.1, 0.9, 0.0)},
    "wood": {"relief": 0.04, "rough": (0.0, 0.8, 0.2)},
    "metal": {"relief": 0.005, "rough": (0.1, 0.2, 0.7)},
}

# Diffusion models have no alpha channel, so a sprite is always rendered on a
# flat background with a baked shadow. --alpha keys that background out, but
# keying only works if the background is actually flat and the shadow is not
# attached to the subject, so --alpha reinforces both in the prompt.
ALPHA_PROMPT_SUFFIX = (
    ", isolated single subject, flat solid uniform pale background, "
    "no drop shadow, no cast shadow, no ground shadow, no reflection, "
    "subject fully separated from the background"
)

# The backdrop a keyed subject needs depends on what the subject is made of, so
# --alpha asks for one of these instead of always the pale one.
#
# Pale is right for pixel art: a bright neutral surround flatters a sprite and a
# 32-colours-after keying has a large gap to work with.
#
# Chroma is right for a photoreal render, and a measured failure is why. Asked
# for a "plain seamless studio backdrop", SDXL painted an actual studio -- an
# arched cyclorama with a vignette and mottled red/teal artefacts at the border.
# Corner-colour keying then removed the pale arch interior and happily left that
# mottled border opaque, because red is nothing like grey. A green screen is not
# a nicety: it is the one backdrop with a strong enough training prior that the
# model paints it genuinely flat, and flatness is the only thing corner-colour
# keying can tolerate.
# Appended to the workflow's negative prompt under --alpha. A baked shadow is
# the main source of halos: it is a gray ramp that touches the silhouette, so a
# matte cannot separate it from the subject. Defined before ALPHA_BG_PROMPTS
# because that table refers to it.
ALPHA_NEGATIVE_SUFFIX = (
    ", drop shadow, cast shadow, ground shadow, contact shadow, reflection, "
    "shadow under subject, gradient background, textured background, vignette"
)

ALPHA_BG_NEGATIVE = (
    ", drop shadow, cast shadow, ground shadow, contact shadow, reflection, "
    "shadow under subject, gradient background, textured background, mottled "
    "background, studio backdrop, cyclorama, arch, doorway, room, wall, floor, "
    "horizon, vignetted corners, lens flare, chromatic aberration, film grain, "
    "colour cast on subject, green rim light, pink rim light"
)

ALPHA_BG_PROMPTS = {
    # Each entry is a (positive suffix, negative suffix) pair -- apply_alpha_prompts
    # unpacks exactly two, so an entry must be a real tuple.
    "pale": (ALPHA_PROMPT_SUFFIX, ALPHA_NEGATIVE_SUFFIX),
    "green": (
        ", flat solid uniform chroma green screen background, pure saturated "
        "green, perfectly even colour with no gradient and no texture, no floor, "
        "no wall, no horizon, no vignette, isolated single subject, subject "
        "fully separated from the background, no drop shadow, no cast shadow, "
        "no ground shadow, no reflection, no green light bouncing onto the "
        "subject",
        ALPHA_BG_NEGATIVE,
    ),
    "magenta": (
        ", flat solid uniform chroma magenta background, pure saturated pink "
        "magenta, perfectly even colour with no gradient and no texture, no "
        "floor, no wall, no horizon, no vignette, isolated single subject, "
        "subject fully separated from the background, no drop shadow, no cast "
        "shadow, no ground shadow, no reflection, no magenta light bouncing "
        "onto the subject",
        ALPHA_BG_NEGATIVE,
    ),
}

# Corner-colour keying measures distance from the sampled background colour. A
# chroma plate needs a wider band than a pale one: the screen is saturated, and
# the pixels near the subject are the ones the screen's own colour has spilled
# onto, so a 30/255 band strands a coloured rim. Resolved only when the caller
# did not name a tolerance.
ALPHA_TOLERANCE_PALETTE = 30
ALPHA_TOLERANCE_CHROMA = 90

# Default width (in pixels) of the edge band --alpha grades to intermediate
# values. The band is what makes a clean matte on a soft diffusion edge: on
# synthetic soft-edged sprites it cuts the leftover-background halo from
# +0.50 (band 0, a hard cut) to -0.03. A hard cut is only better for art with
# genuinely hard edges, which is what --alpha-band 0 is for. See
# scripts/check_alpha.py, which gates both halves of that tradeoff.
ALPHA_EDGE_BAND = 3

# Downscaling alpha by area-average counts how much of each output pixel the
# matte covers; a pixel is opaque when at least this much of it is covered.
# 128 is a straight majority vote.
ALPHA_COVERAGE_THRESHOLD = 128

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Resolution helpers
# ---------------------------------------------------------------------------

def _round64(n):
    """Round to nearest multiple of 64, minimum 64."""
    return max(64, round(n / 64) * 64)


def parse_size(spec, max_gen=MAX_GEN_DIM):
    """Parse a --size spec like "256x256" or "512 X 256" into (gen_w, gen_h).

    Both dimensions are rounded up to SIZE_STEP, because the VAE downsamples by
    8 and SD1.5 was trained on 64px latent blocks: an arbitrary size either
    fails outright or drifts to whatever the server rounds to.

    Raises ValueError with the accepted form if the spec is unusable.
    """
    parts = spec.lower().replace("*", "x").replace(",", " ").split()
    if len(parts) == 1:
        parts = parts[0].split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid size {spec!r}. Use WIDTHxHEIGHT, e.g. 256x256.")
    try:
        w, h = (int(p) for p in parts)
    except ValueError:
        raise ValueError(f"Invalid size {spec!r}. Width and height must be integers.")
    if w < SIZE_STEP or h < SIZE_STEP:
        raise ValueError(f"Size {spec!r}: both dimensions must be at least "
                         f"{SIZE_STEP} (the latent grid is 8x downsampled).")
    if w > max_gen or h > max_gen:
        raise ValueError(f"Size {spec!r}: dimensions are capped at {max_gen}.")

    gen_w = ((w + SIZE_STEP - 1) // SIZE_STEP) * SIZE_STEP
    gen_h = ((h + SIZE_STEP - 1) // SIZE_STEP) * SIZE_STEP
    if (gen_w, gen_h) != (w, h):
        log.info("Size %dx%d rounded up to %dx%d (multiples of %d)",
                 w, h, gen_w, gen_h, SIZE_STEP)
    return (gen_w, gen_h)


def apply_size(workflow, meta, gen_w, gen_h):
    """Point every size-bearing node in the graph at (gen_w, gen_h).

    The latent alone is not enough: a workflow's own ImageScale /
    PixelArtDetectorSave nodes sit between the sampler and the SaveImage node,
    so they decide what actually lands on disk. Patching only the latent would
    change the composition while leaving the output size unchanged.

    Returns (patched_latent, patched_resize_nodes).
    """
    latent_node = meta.get("latent_node")
    if latent_node and latent_node in workflow:
        workflow[latent_node]["inputs"]["width"] = gen_w
        workflow[latent_node]["inputs"]["height"] = gen_h
    else:
        # controlnet_animation takes its size from VAEEncode on the base image
        # and hunyuanvideo_i2v from the source frame, so there is nothing here
        # to resize; the generation follows the input image instead.
        log.warning("Workflow %s has no latent_node - its resolution follows the "
                    "input image, so --size only affects resize nodes",
                    meta.get("name", "?"))

    resized = []
    for node_id, node in workflow.items():
        fields = RESIZE_NODES.get(node.get("class_type"))
        if not fields:
            continue
        w_field, h_field = fields
        if w_field not in node["inputs"] or h_field not in node["inputs"]:
            continue
        node["inputs"][w_field] = gen_w
        node["inputs"][h_field] = gen_h
        resized.append(f"{node_id}:{node['class_type']}")

    return (latent_node if latent_node in workflow else None), resized


def output_stem(timestamp, safe_prompt, variant=0, view=None):
    """Base filename for one variant's outputs.

    A --count batch runs inside a single second, so the timestamp alone is not
    unique and variant 2 would overwrite variant 1. Only a batch gets a suffix:
    a single run keeps the historical filename.
    """
    stem = f"{timestamp}_{safe_prompt}"
    if variant:
        stem += f"_{variant:02d}"
    if view:
        # Named rather than numbered: a mesh generator is handed specific
        # angles, so "..._ninja_back.png" is a usable contract and
        # "..._ninja_0003.png" is not.
        stem += f"_{view}"
    return stem


def calc_generation_size(target_w, target_h, preferred_min=512, max_gen=1024):
    """Calculate SD-friendly generation size for a given target resolution.

    Maintains aspect ratio, scales smallest dimension toward *preferred_min*,
    rounds to multiples of 64 (SD1.5 latent constraint), and caps at *max_gen*.

    Examples:
        32x32  → 512x512
        64x32  → 1024x512
        128x32 → 1024x256
    """
    aspect = target_w / target_h
    if aspect >= 1.0:
        gen_w = min(max_gen, _round64(preferred_min * aspect))
        gen_h = _round64(gen_w / aspect)
    else:
        gen_h = min(max_gen, _round64(preferred_min / aspect))
        gen_w = _round64(gen_h * aspect)
    gen_w = max(64, gen_w)
    gen_h = max(64, gen_h)
    return (gen_w, gen_h)


# ---------------------------------------------------------------------------
# Workflow management
# ---------------------------------------------------------------------------

def list_workflows():
    """Return list of available workflow names (without .json extension)."""
    if not os.path.isdir(WORKFLOWS_DIR):
        return []
    return sorted(f.rsplit(".", 1)[0] for f in os.listdir(WORKFLOWS_DIR)
                  if f.endswith(".json") and not f.startswith("_"))


def workflow_summary(name):
    """One-line description for listings, without validating the workflow.

    Deliberately not load_workflow(): a listing has to render even when a file in
    workflows/ belongs to a different CLI. character_3d.json is an image-to-mesh
    graph with no prompt_node at all, and validating it from here made
    `generate_asset.py --help` raise ValueError before printing anything.
    """
    path = os.path.join(WORKFLOWS_DIR, f"{name}.json")
    try:
        with open(path) as f:
            meta = json.load(f).get("_meta", {})
    except (OSError, ValueError) as e:
        return f"(unreadable: {e})"
    if meta.get("mode") == "mesh":
        return "(image to 3D mesh: run generate_model.py, this CLI cannot use it)"
    return meta.get("description", "")


def load_workflow(name):
    """Load a workflow by name, return (workflow_dict, meta_dict).

    Raises FileNotFoundError if not found, ValueError if metadata is incomplete.
    """
    path = os.path.join(WORKFLOWS_DIR, f"{name}.json")
    if not os.path.isfile(path):
        available = ", ".join(list_workflows()) or "(none)"
        raise FileNotFoundError(
            f"Workflow '{name}' not found. Available: {available}"
        )

    with open(path) as f:
        data = json.load(f)

    meta = data.pop("_meta", {})
    for key in ("name", "prompt_node", "seed_node"):
        if key not in meta:
            if meta.get("mode") == "mesh":
                raise ValueError(
                    f"Workflow '{name}' is an image-to-3D mesh graph (mode=mesh) "
                    f"and has no prompt node by design: it is driven by an input "
                    f"image, so run it with generate_model.py instead."
                )
            raise ValueError(
                f"Workflow '{name}' is missing '{key}' in _meta. "
                f"Is this a valid workflow file?"
            )

    log.info("Loaded workflow '%s': %s", name, meta.get("description", "<no description>"))
    return data, meta


def apply_tiling(workflow, mode):
    """Set the tiling axis on every SeamlessTile / MakeCircularVAE node.

    *mode* is a CLI name from TILING_MODES ("none", "x", "y", "xy"). Returns the
    list of node ids that were changed, so the caller can log or warn.

    Both nodes of the pair have to agree: SeamlessTile wraps the model's
    attention on the chosen axes and MakeCircularVAE wraps the decode on the
    same axes. Mismatched settings leave a visible seam on one axis.
    """
    if mode not in TILING_MODES:
        raise ValueError(
            f"Invalid tiling mode {mode!r}. Choose from: "
            + ", ".join(sorted(TILING_MODES))
        )
    value = TILING_MODES[mode]
    touched = []
    for node_id, node in workflow.items():
        if node.get("class_type") not in TILING_NODE_TYPES:
            continue
        if "tiling" not in node.get("inputs", {}):
            continue
        node["inputs"]["tiling"] = value
        touched.append(node_id)
    if not touched:
        log.warning(
            "--tiling %s had no effect: this workflow has no %s node",
            mode, " / ".join(TILING_NODE_TYPES),
        )
    else:
        log.info("Tiling: %s → %r on node(s) %s", mode, value, ", ".join(touched))
    return touched


def find_negative_prompt_node(workflow):
    """Return the id of the `CLIPTextEncode` that carries the negative prompt.

    Traced through the graph rather than hard-coded so it works for every
    workflow. Two shapes have to be handled: the sampler's `negative` input can
    be wired straight to a `CLIPTextEncode` (the texture and character
    workflows), or to a node that *transforms* conditioning and takes its own
    negative text as a second input — `ControlNetApplyAdvanced` and the
    HunyuanVideo conditioning node both do this. So: prefer a direct
    `CLIPTextEncode`, otherwise follow the conditioning node's own negative
    input. Returns None if neither is found.
    """
    holders = [(node, ref[0])
               for node in workflow.values()
               if isinstance(node.get("inputs", {}).get("negative"), list)
               for ref in [node["inputs"]["negative"]]]

    for node, ref_id in holders:
        if workflow.get(str(ref_id), {}).get("class_type") == "CLIPTextEncode":
            return str(ref_id)

    for node, ref_id in holders:
        upstream = workflow.get(str(ref_id))
        if not upstream:
            continue
        for value in upstream.get("inputs", {}).values():
            if isinstance(value, list) and \
                    workflow.get(str(value[0]), {}).get("class_type") == "CLIPTextEncode":
                return str(value[0])
    return None


def apply_alpha_prompts(workflow, prompt_node, bg="pale"):
    """Rewrite prompts so the background is keyable and the shadow is absent.

    ``bg`` picks which backdrop --alpha is asking for, which has to match what
    the keying step will later assume; see ALPHA_BG_PROMPTS for why a photoreal
    render needs a chroma plate and a pixel-art sprite does not.

    Returns the negative node id that was changed, or None.
    """
    pos_suffix, neg_suffix = ALPHA_BG_PROMPTS[bg]
    node = workflow[prompt_node]
    node["inputs"]["text"] = node["inputs"].get("text", "") + pos_suffix

    neg_id = find_negative_prompt_node(workflow)
    if neg_id:
        neg = workflow[neg_id]
        neg["inputs"]["text"] = neg["inputs"].get("text", "") + neg_suffix
        log.info("Alpha: reinforced %s background / no shadow in prompts "
                 "(nodes %s, %s)", bg, prompt_node, neg_id)
    else:
        log.warning("Alpha: no CLIPTextEncode negative node found; only the "
                    "positive prompt was reinforced")
    return neg_id


# ---------------------------------------------------------------------------
# ComfyUI helpers
# ---------------------------------------------------------------------------

def queue_prompt(client_id, prompt_workflow):
    """POST the workflow to ComfyUI and return the queue response dict."""
    url = f"http://{COMFYUI_SERVER_ADDRESS}/prompt"
    payload = {"prompt": prompt_workflow, "client_id": client_id}
    data = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    try:
        resp = urllib.request.urlopen(req, timeout=30)
        body = resp.read().decode("utf-8")
        result = json.loads(body)
        log.info("Queued prompt_id=%s", result.get("prompt_id"))
        return result
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8")
        log.error("queue_prompt: HTTP %s — %s", e.code, body)
        raise


def get_history(client_id, prompt_id):
    """Fetch /history/{prompt_id} and return the parsed JSON."""
    url = f"http://{COMFYUI_SERVER_ADDRESS}/history/{prompt_id}"
    req = urllib.request.Request(url)
    req.add_header("X-Comfy-Client-ID", client_id)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def extract_image_from_history(history, prompt_id):
    """Return (filename, subfolder, type_) from history, or None."""
    entry = history.get(prompt_id)
    if entry is None:
        return None
    outputs = entry.get("outputs", {})
    for node_id, node_out in outputs.items():
        if "images" in node_out and node_out["images"]:
            img = node_out["images"][0]
            return (
                img.get("filename"),
                img.get("subfolder"),
                img.get("type", "output"),
            )

    status = entry.get("status", {})
    if status.get("status_str") != "success":
        log.error("ComfyUI status=%s messages=%s",
                   status.get("status_str"), status.get("messages"))
    return None


def wait_for_image(ws, client_id, prompt_id, timeout=600):
    """Block until ComfyUI finishes the prompt. Return (filename, subfolder, type_).

    Strategy:
    1. Listen on WebSocket with a recv timeout.
    2. On 'executing' with node=None → done.
    3. On 'status' with queue_remaining=0 → check history.
    4. On recv timeout → poll history as fallback.
    5. Hard timeout after `timeout` seconds.
    """
    log.info("Waiting for prompt_id=%s (timeout %ds)", prompt_id, timeout)

    ws.settimeout(5.0)
    start = time.monotonic()

    while True:
        if time.monotonic() - start > timeout:
            raise TimeoutError(f"Timed out waiting for ComfyUI after {timeout}s")

        try:
            out = ws.recv()
        except websocket.WebSocketTimeoutException:
            # No ws activity — poll history directly
            log.debug("WS timeout, polling history")
            history = get_history(client_id, prompt_id)
            result = extract_image_from_history(history, prompt_id)
            if result:
                return result
            continue
        except Exception:
            log.debug("WS recv error, trying history fallback")
            try:
                history = get_history(client_id, prompt_id)
                result = extract_image_from_history(history, prompt_id)
                if result:
                    return result
            except Exception:
                pass
            continue

        if not isinstance(out, str):
            continue

        message = json.loads(out)
        msg_type = message.get("type", "")

        if msg_type == "status":
            remaining = (message.get("data", {})
                               .get("status", {})
                               .get("exec_info", {})
                               .get("queue_remaining", -1))
            if remaining == 0:
                time.sleep(1)  # let server finalize
                try:
                    history = get_history(client_id, prompt_id)
                    result = extract_image_from_history(history, prompt_id)
                    if result:
                        return result
                except Exception:
                    pass

        elif msg_type == "executing":
            data = message.get("data", {})
            if data.get("node") is None and data.get("prompt_id") == prompt_id:
                log.info("Execution finished for %s", prompt_id)
                time.sleep(0.5)
                history = get_history(client_id, prompt_id)
                return extract_image_from_history(history, prompt_id)

        elif msg_type == "execution_error":
            raise RuntimeError(f"ComfyUI error: {message.get('data')}")


def download_image(filename, subfolder, type_):
    """Download the generated image from ComfyUI and return its bytes."""
    params = {"filename": filename, "type": type_ or "output"}
    if subfolder:
        params["subfolder"] = subfolder
    query = "&".join(f"{k}={urllib.request.quote(v)}" for k, v in params.items())
    url = f"http://{COMFYUI_SERVER_ADDRESS}/view?{query}"
    log.info("Downloading %s", url)
    with urllib.request.urlopen(url, timeout=30) as resp:
        return resp.read()


def crop_to_subject(image_bytes, padding_pct=0.05):
    """Crop image to the bounding box of non-background content.

    Detects background color from the 4 corners, finds pixels that differ
    significantly, crops to that bounding box with a small padding margin.
    An existing alpha channel is used as the mask instead and is preserved, so
    cropping an --alpha image does not flatten it back to RGB.

    Returns cropped image as PNG bytes. If subject fills >80% of frame,
    returns original unchanged.
    """
    img = Image.open(io.BytesIO(image_bytes))
    has_alpha = img.mode == "RGBA"
    if not has_alpha and img.mode not in ("RGB",):
        img = img.convert("RGB")

    import numpy as np
    arr = np.array(img)
    h, w = arr.shape[:2]

    if has_alpha:
        # The keying step already decided what is background; trust it.
        mask = np.asarray(img.split()[3]) > 0
    else:
        # Sample background color from the 4 corners (average of 10px strips)
        strip = max(1, min(h, w) // 20)
        corners = np.vstack([
            arr[:strip, :strip, :].reshape(-1, 3),
            arr[:strip, -strip:, :].reshape(-1, 3),
            arr[-strip:, :strip, :].reshape(-1, 3),
            arr[-strip:, -strip:, :].reshape(-1, 3),
        ])
        bg_color = corners.mean(axis=0)

        # Find pixels that differ from background by more than 30/255
        diff = np.abs(arr.astype(np.int16) - bg_color.astype(np.int16)).max(axis=-1)
        mask = diff > 30

    rows, cols = np.where(mask)
    if len(rows) == 0:
        log.info("Crop: no subject detected, keeping original")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    # Bounding box with padding
    pad_h = max(1, int(h * padding_pct))
    pad_w = max(1, int(w * padding_pct))
    y0 = max(0, rows.min() - pad_h)
    y1 = min(h, rows.max() + pad_h)
    x0 = max(0, cols.min() - pad_w)
    x1 = min(w, cols.max() + pad_w)

    subject_area = (y1 - y0) * (x1 - x0)
    total_area = h * w

    if subject_area > total_area * 0.8:
        log.info("Crop: subject fills >80%% of frame, skipping")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    cropped = img.crop((x0, y0, x1, y1))
    log.info("Crop: %dx%d → %dx%d (%.0f%% of original)",
             w, h, cropped.width, cropped.height, subject_area / total_area * 100)

    buf = io.BytesIO()
    cropped.save(buf, format="PNG")
    return buf.getvalue()


def extract_alpha(image_bytes, tolerance=30, band=ALPHA_EDGE_BAND):
    """Key out the flat background a diffusion model rendered a sprite on.

    Returns RGBA PNG bytes. The background is whatever the four corners agree
    on, and only regions *connected to the image border* are removed, so a
    pale patch inside the subject survives.

    Two things make the matte clean rather than sticker-like:

    1. Alpha is *derived* from how far each edge pixel sits between the
       background colour and the subject colour, not produced by blurring a
       hard cut. Blurring a binary mask invents a coverage value that has
       nothing to do with the pixel, so the background it hides is still there.
    2. The colour is then unpremultiplied against the background. The model
       paints a soft edge, so an edge pixel really is
       ``C = a*subject + (1-a)*bg``; dividing back out recovers the subject.
       Without this the sprite keeps a fringe of the old background, which is
       exactly what shows up when it is drawn over a dark level.

    Args:
        image_bytes: Source PNG/JPEG bytes (RGB).
        tolerance: Max per-channel distance from the background colour still
            treated as fully background. Automatically lowered when the subject
            itself sits close to the background, so a low-contrast sprite is
            either keyed correctly or refused -- never eaten.
        band: How many pixels inside the silhouette are treated as the soft
            edge and given a graded alpha. 0 gives a hard cut.

    Returns:
        PNG bytes with an alpha channel, or None if no background was found
        (the caller keeps the RGB image).
    """
    import cv2
    import numpy as np

    img = Image.open(io.BytesIO(image_bytes))
    if img.mode != "RGB":
        img = img.convert("RGB")
    arr = np.asarray(img, dtype=np.int16)
    h, w = arr.shape[:2]

    # Background colour from the corner strips, same estimator crop_to_subject
    # uses so the two steps agree about what "background" means.
    strip = max(1, min(h, w) // 20)
    bg = np.vstack([
        arr[:strip, :strip].reshape(-1, 3),
        arr[:strip, -strip:].reshape(-1, 3),
        arr[-strip:, :strip].reshape(-1, 3),
        arr[-strip:, -strip:].reshape(-1, 3),
    ]).mean(axis=0)

    diff = np.abs(arr - bg.astype(np.int16)).max(axis=-1)

    def border_background(threshold):
        """Near-background regions that touch the image border."""
        _, labels = cv2.connectedComponents((diff <= threshold).astype(np.uint8), 8)[:2]
        bg_ids = set(labels[0, :]) | set(labels[-1, :]) | set(labels[:, 0]) | set(labels[:, -1])
        bg_ids.discard(0)
        return np.isin(labels, list(bg_ids))

    def subject_level(mask):
        """How far a solid part of the subject sits from the background."""
        k = 2 * band + 1
        core = cv2.erode((~mask).astype(np.uint8), np.ones((k, k), np.uint8)) > 0
        return float(np.percentile(diff[core], 50)) if core.any() else float(diff.max())

    bg_mask = border_background(tolerance)
    if not 0.01 <= bg_mask.mean() <= 0.98:
        log.warning("Alpha: %.0f%% of the image looks like background, not keying",
                    bg_mask.mean() * 100)
        return None

    # A tolerance that is fine for a high-contrast sprite can eat a low-contrast
    # one: if the subject only sits 50/255 away from the background, treating
    # everything within 30 as background keeps almost none of the sprite and
    # leaves the graded band measuring a span that is mostly tolerance. Never
    # let the threshold exceed half the subject's own contrast.
    full = subject_level(bg_mask)
    effective = min(tolerance, 0.5 * full)
    if effective < tolerance:
        log.info("Alpha: subject contrast is only %.0f, lowering the background "
                 "threshold from %d to %.0f", full, tolerance, effective)
        bg_mask = border_background(effective)
        if not 0.01 <= bg_mask.mean() <= 0.98:
            log.warning("Alpha: %.0f%% of the image looks like background, not keying",
                        bg_mask.mean() * 100)
            return None
        full = subject_level(bg_mask)

    # A matte is only ever as good as the plate's flatness, so measure the
    # background's own spread before trusting a threshold. If the border varies
    # by a large fraction of the keying band, no threshold can separate subject
    # from backdrop, because their colour ranges overlap -- the graded band then
    # turns the backdrop's mottling into semi-transparent noise rather than
    # background, which is worse than an opaque rectangle because it looks fine
    # in a viewer and wrong in an engine.
    #
    # SDXL base does exactly this: it paints a mottled grey field however hard
    # the prompt asks for a flat chroma screen, so this is a checkpoint limit,
    # not something prompting or tuning here can fix.
    ring = np.zeros((h, w), dtype=bool)
    ring[:strip, :] = True
    ring[-strip:, :] = True
    ring[:, :strip] = True
    ring[:, -strip:] = True
    spread = float(np.percentile(diff[ring], 95))
    if spread > 0.5 * max(effective, 1.0):
        log.warning(
            "Alpha: background is not flat (border varies by %.0f/255 at p95 "
            "against a %.0f threshold), so the matte will carry the backdrop's "
            "own mottling as semi-transparent noise. Ask for a chroma-capable "
            "checkpoint rather than tuning this threshold.", spread, effective)

    # Graded matte. Pixels within `band` of the keyed region get an alpha
    # proportional to how far their colour has moved away from the background,
    # scaled by how far a solid part of the subject typically sits from it. The
    # scale has to be measured from this image: a pale subject on a pale
    # background only moves a little, and a fixed scale would call those pixels
    # half-transparent.
    alpha = np.where(bg_mask, 0.0, 1.0).astype(np.float32)
    if band > 0:
        ksize = 2 * band + 1
        near_bg = cv2.dilate(bg_mask.astype(np.uint8),
                             np.ones((ksize, ksize), np.uint8)) > 0
        edge = near_bg & ~bg_mask
        span = max(full - effective, 1.0)
        graded = np.clip((diff.astype(np.float32) - effective) / span, 0.0, 1.0)
        alpha[edge] = graded[edge]

    # Round, not truncate: 254.99 would make the whole sprite slightly
    # transparent, which reads as a wash of whatever is behind it. Use the
    # rounded matte for the unpremultiply too, so a=255 pixels keep their
    # observed colour exactly.
    alpha_u8 = np.clip(np.rint(alpha * 255), 0, 255).astype(np.uint8)
    a3 = (alpha_u8.astype(np.float32) / 255.0)[..., None]
    rgb = arr.astype(np.float32)
    # C_true = (C_obs - (1-a)*bg) / a. Where a is tiny the result is undefined,
    # so clamp the divisor and let alpha hide those pixels anyway.
    subject = (rgb - (1.0 - a3) * bg.astype(np.float32)) / np.maximum(a3, 1.0 / 255.0)
    subject = np.clip(subject, 0, 255).astype(np.uint8)

    out = np.dstack([subject, alpha_u8])
    log.info("Alpha: keyed %.0f%% of the frame as background (bg=%s, threshold %.0f, "
             "%d graded edge px)", bg_mask.mean() * 100, np.round(bg).astype(int).tolist(),
             effective, int(((alpha_u8 > 0) & (alpha_u8 < 255)).sum()))

    buf = io.BytesIO()
    Image.fromarray(out, "RGBA").save(buf, format="PNG")
    return buf.getvalue()


def _wrap_filter(src, radius, op):
    """Run a cv2 filter on `src` as if it wrapped on both axes.

    cv2 rejects BORDER_WRAP for filters and morphology, so the image is padded
    by its own edges and the padding is cropped off afterwards. This matters
    because a 3D surface is sampled across the seam: a filter that used the
    default edge behaviour would darken or brighten the border row and the map
    would show a visible line where the tile repeats.

    Args:
        src: float32 array (H, W).
        radius: Padding to add on each side. Must be >= the filter's reach.
        op: Callable applied to the padded array.
    """
    import numpy as np

    if radius <= 0:
        return op(src)
    padded = np.pad(src, radius, mode="wrap")
    return op(padded)[radius:src.shape[0] + radius, radius:src.shape[1] + radius]


def derive_pbr_maps(image_bytes, strength=1.0, roughness_range=PBR_ROUGHNESS_RANGE,
                    tiling=True, material="generic"):
    """Derive a normal / roughness / height / AO map set from one albedo.

    Everything except the albedo is computed locally with numpy and cv2 rather
    than by asking ComfyUI for it. The depth-estimation nodes the server does
    ship (MiDaS, DepthAnything, DSINE) each download a model into the Hugging
    Face cache on first use, which is the layout this deployment deliberately
    avoids, and an estimated depth map is not what a tiled surface material
    needs anyway: it varies smoothly over the whole image, so it cannot repeat
    on the tile borders and it invents large-scale bumps on a deliberately flat
    albedo. Deriving the maps from the albedo's own detail is deterministic,
    costs no VRAM, and can be re-run when the bump strength changes.

    The maps are all on the same pixel grid as the albedo and are themselves
    tileable when the albedo is, because every filter here wraps.

    Convention: tangent-space normals, +X right, +Y up (OpenGL/Godot, so Godot
    wants green-up), +Z out of the surface. Blue-dominant, RGB = N*0.5 + 0.5.

    Args:
        image_bytes: The albedo PNG/JPEG bytes.
        strength: Multiplier on the material's bump relief. 1.0 keeps the
            preset's relief; raise it for a chunkier surface, lower it for a
            subtle one. It is deliberately *not* the bump amplitude itself --
            see the relief note below.
        roughness_range: (min, max) roughness the derived map is stretched to.
            Real materials are never perfectly smooth or perfectly matte, and
            engines look wrong at either extreme.
        tiling: Wrap on both axes. False uses ordinary edge behaviour, which is
            correct for a non-repeating sprite.
        material: Key of PBR_MATERIAL_PRESETS selecting the relief and the
            roughness weights. Unknown or None falls back to "generic".

    Returns:
        Dict mapping suffix -> PNG bytes for "albedo", "height", "normal",
        "rough", "ao". Albedo is passed through unchanged so the set can be
        written from one place with one naming convention.
    """
    import cv2
    import numpy as np

    img = Image.open(io.BytesIO(image_bytes))
    if img.mode != "RGB":
        img = img.convert("RGB")
    rgb = np.asarray(img, dtype=np.float32)
    h, w = rgb.shape[:2]

    preset = PBR_MATERIAL_PRESETS.get(material or "generic")
    if preset is None:
        log.warning("PBR: unknown material %r, using generic preset", material)
        preset = PBR_MATERIAL_PRESETS["generic"]
    relief = preset["relief"] * strength
    w_detail, w_cavity, w_height = preset["rough"]

    def filt(src, radius, op):
        """Filter `src`, wrapping across the edges when the source tiles."""
        return _wrap_filter(src, radius, op) if tiling else op(src)

    # --- height -----------------------------------------------------------
    # Luminance is the only depth signal a flat albedo actually contains. The
    # percentile stretch matters: a material painted in a narrow value range
    # would otherwise produce an almost flat normal map, so the 2nd/98th
    # percentiles define the range instead of the absolute min/max, which a
    # single stray pixel would flatten to nothing.
    lum = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]) / 255.0
    lo, hi = np.percentile(lum, [2.0, 98.0])
    if hi - lo < 1e-3:
        log.warning("PBR: albedo is flat (%.3f..%.3f), derived maps will be neutral",
                    lo, hi)
        height = np.full_like(lum, 0.5)
    else:
        height = np.clip((lum - lo) / (hi - lo), 0.0, 1.0)

    # --- normal -----------------------------------------------------------
    # Central difference via np.roll rather than cv2.Sobel: Sobel refuses
    # BORDER_WRAP, and roll is exactly periodic, so the gradient is continuous
    # across the seam instead of being clamped at the border.
    gx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) / 2.0
    gy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) / 2.0
    if not tiling:
        # np.roll would compare the two opposite edges of a non-repeating
        # image, so replace just those rows and columns with their neighbours.
        gx[:, 0] = gx[:, 1]
        gx[:, -1] = gx[:, -2]
        gy[0, :] = gy[1, :]
        gy[-1, :] = gy[-2, :]

    # N = (-dh/dx, +dh/drow, 1) normalised. Row index grows downward, so the
    # y term keeps a plus sign: a surface that gets lower as it goes up faces
    # up. See the convention note above.
    #
    # gx and gy are differences between neighbouring *pixels*, so on their own
    # they say nothing about how tall the surface is: halving the resolution
    # doubles every gradient and doubles the apparent relief. Scaling by the
    # image size turns the gradient into a slope over the tile, which makes
    # `relief` the height of the tallest bump as a fraction of the tile size --
    # a resolution-independent quantity, so the same material reads the same at
    # 256px and 1024px. Measured against reference materials with known height
    # fields (scripts/check_pbr_materials.py): without this factor the best
    # strength doubles every time the render size doubles.
    slope = relief * min(h, w)
    nx = -gx * slope
    ny = gy * slope
    nz = np.ones_like(nx)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    normal = np.dstack([nx * inv, ny * inv, nz * inv])
    normal_u8 = np.clip(np.rint((normal * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)

    # --- ambient occlusion ------------------------------------------------
    # Occlusion is "how much this point sits below the local maximum", which is
    # what a cavity map measures. A dilation over a wrapped neighbourhood gives
    # the local ceiling; the gap between it and the height is the cavity. The
    # radius scales with the image so the same material reads the same at any
    # resolution. The 0.03 fraction is not arbitrary: sweeping 0.01..0.12
    # against ground-truth cavity gave its optimum at 0.02-0.03 for every
    # reference material, so this is already tuned and correlation is 0.90+.
    ao_radius = max(2, int(round(min(h, w) * 0.03)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ao_radius + 1,) * 2)
    ceiling = filt(height, ao_radius, lambda a: cv2.dilate(a, kernel))
    cavity = np.clip(ceiling - height, 0.0, 1.0)
    span = float(np.percentile(cavity, 99.0)) or 1.0
    ao = np.clip(1.0 - cavity / span, 0.0, 1.0)

    # --- roughness --------------------------------------------------------
    # Three effects, mixed with the material's weights:
    #   detail  fine grain scatters light, so more local detail is rougher;
    #   cavity  recesses collect grime, so deeper cavities are rougher;
    #   height  the material's own tone, which is the only predictor for a
    #           smooth material like metal where neither term above applies.
    # The weights are the whole point of the presets. Cavity is strongly
    # positively correlated with true roughness on porous materials and
    # strongly *negatively* correlated on metal, so no single set of weights
    # works for everything -- see PBR_MATERIAL_PRESETS.
    #
    # det_sigma is left at 0.012 rather than tuned: sweeping 0.002..0.08 moved
    # the correlation by less than 0.001, so this scale is not a sensitive knob.
    det_sigma = max(1.0, min(h, w) * 0.012)
    local_mean = filt(height, int(3 * det_sigma) + 1,
                      lambda a: cv2.GaussianBlur(a, (0, 0), det_sigma))
    detail = np.abs(height - local_mean)
    detail = detail / (float(np.percentile(detail, 99.0)) or 1.0)
    cavity_term = cavity / span
    raw = w_detail * detail + w_cavity * cavity_term + w_height * height
    # Stretch the mix itself to 0..1 before mapping into roughness_range, so a
    # material whose terms happen to cancel still uses the full range instead of
    # collapsing to the middle of it.
    r_lo, r_hi = np.percentile(raw, [2.0, 98.0])
    raw = np.clip((raw - r_lo) / ((r_hi - r_lo) or 1.0), 0.0, 1.0)
    lo_r, hi_r = roughness_range
    roughness = lo_r + (hi_r - lo_r) * raw

    def gray_bytes(arr):
        buf = io.BytesIO()
        Image.fromarray(np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8),
                        "L").save(buf, format="PNG")
        return buf.getvalue()

    log.info("PBR: derived %dx%d maps from the albedo (material %s, relief %.4f, "
             "strength %.2f, ao radius %d, %s edges)",
             w, h, material or "generic", relief, strength, ao_radius,
             "wrapping" if tiling else "reflect")
    return {
        # Passed through untouched: the albedo is the one map the model made,
        # and re-encoding it here would only risk shifting its palette.
        "albedo": image_bytes,
        "height": gray_bytes(height),
        "normal": _rgb_png(normal_u8),
        "rough": gray_bytes(roughness),
        "ao": gray_bytes(ao),
    }


def _rgb_png(arr_u8):
    """Encode an (H, W, 3) uint8 array as PNG bytes."""
    buf = io.BytesIO()
    Image.fromarray(arr_u8, "RGB").save(buf, format="PNG")
    return buf.getvalue()


def resolve_palette(palette_colors, material=False, workflow_default=None):
    """Pick the output palette when the caller did not name one.

    Pixel art keeps the historic 32 colours; a 3D material gets a generous
    palette because median-cut banding is what made the cave-crawler albedos
    unreadable. An explicit value always wins, including 0 for "do not
    quantize at all".

    A workflow can carry its own default via _meta.palette_default, which sits
    between the two: an explicit -p still beats it, because the caller who
    names a number means it, but a photoreal character render has to be able to
    say "this subject is continuous tone" without every caller repeating -p 0.
    """
    if palette_colors is not None:
        return palette_colors
    if workflow_default is not None:
        return workflow_default
    return MATERIAL_PALETTE if material else PIXEL_ART_PALETTE


def derive_material_set(source_bytes, size, palette, strength=1.0,
                        pbr_material="generic", tiling=True):
    """Derive a game-ready map set at `size` from a full-resolution albedo.

    Downscale first, then derive -- the opposite of deriving at full
    resolution and resizing the maps afterwards. A normal map is a derivative
    image: downscaling it averages neighbouring normals, which is not the
    normal map of the downscaled height field, and the averaging differs at
    the wrap border from the interior. Deriving after the resize keeps every
    map consistent with the albedo a game actually samples, and it is what
    took the cave-crawler wall normal from a failing 0.83 edge ratio to a
    passing 0.75.

    Height is derived from the *unquantized* downscale so median-cut banding
    cannot become fake steps in the normal. Normal and rough are linear data
    and are never quantized; only the albedo is.

    Returns {suffix: png_bytes} including the quantized "albedo".
    """
    w, h = size
    out = {"albedo": resize_image(source_bytes, w, h, palette, smooth=True)}
    height_base = resize_image(source_bytes, w, h, 0, smooth=True)
    maps = derive_pbr_maps(height_base, strength=strength,
                           material=pbr_material)
    for suffix in PBR_MAP_SUFFIXES:
        if suffix != "albedo":
            out[suffix] = maps[suffix]
    return out


def _wrap_pad(img, pad):
    """Pad an image with its own opposite edges.

    A filtering resampler reads a few pixels past the border and Pillow clamps
    at the edge instead of wrapping, which biases the outermost output pixels
    and reopens the seam the generator just removed. Feeding it wrapped
    content makes the downscale continuous across the border.
    """
    pad = max(1, min(pad, min(img.size) // 2))
    w, h = img.size
    out = Image.new(img.mode, (w + 2 * pad, h + 2 * pad))
    out.paste(img, (pad, pad))
    out.paste(img.crop((w - pad, 0, w, h)), (0, pad))
    out.paste(img.crop((0, 0, pad, h)), (w + pad, pad))
    out.paste(img.crop((0, h - pad, w, h)), (pad, 0))
    out.paste(img.crop((0, 0, w, pad)), (pad, h + pad))
    out.paste(img.crop((w - pad, h - pad, w, h)), (0, 0))
    out.paste(img.crop((0, h - pad, pad, h)), (w + pad, 0))
    out.paste(img.crop((w - pad, 0, w, pad)), (0, h + pad))
    out.paste(img.crop((0, 0, pad, pad)), (w + pad, h + pad))
    return out


def resize_image(image_bytes, target_width, target_height,
                 palette_colors=PIXEL_ART_PALETTE, smooth=False):
    """Resize and quantize image_bytes for crisp pixel-art output.

    Steps:
    1. Resize to target, NEAREST-neighbor by default (preserves sharp edges).
    2. Color quantization with median-cut to reduce the palette, which forces
       muddy gradients from SD into discrete pixel-art colors.

    Both steps are pixel-art steps, and both are wrong for a 3D material
    albedo, which is what `smooth=True` is for: a photographic surface
    downscaled with NEAREST aliases, and a smooth gradient crushed into a
    handful of colours comes out as flat bands. Material callers pass a large
    palette plus smooth=True; see resolve_palette().

    An alpha channel survives both steps and is reattached after quantization,
    so --alpha presets are real RGBA rather than being flattened onto black.
    Fully transparent pixels are zeroed before quantization because their
    colour is undefined after unpremultiplying, and leaving it in would steal
    palette entries from the sprite itself.

    Alpha is resampled differently from colour. --alpha grades a band of
    pixels around the edge to intermediate values, and that gradient is a
    matte: at full resolution it is what removes the background halo. But
    NEAREST on a downscale samples one arbitrary value out of the band, so a
    512px matte collapses into a ring of semi-transparent pixels at 32px.
    Median-cut only quantises colour, so those pairs survive into the shipped
    preset -- measured 45-61 distinct colour/alpha combinations where the
    budget is 32 -- and pixel art wants a hard silhouette anyway. So a
    downscale decides each output pixel's coverage by majority vote (area
    average, then threshold) and stays binary; a 1:1 or upscale keeps NEAREST
    and with it the graded matte.

    Returns the processed image as PNG bytes.
    """
    img = Image.open(io.BytesIO(image_bytes))
    alpha = None
    if img.mode == "RGBA":
        alpha = img.split()[3]
        img = img.convert("RGB")
    elif img.mode not in ("RGB", "L"):
        img = img.convert("RGB")

    original_size = img.size

    # Step 1: Resize. NEAREST keeps pixel edges; a material albedo is
    # photographic, so it gets a filtering resampler instead -- and a filtering
    # resampler reads past the border, where Pillow clamps instead of wrapping.
    # That biases the outermost pixels and reopens the seam, so the downscale
    # has to be told the image wraps.
    if smooth and (target_width < original_size[0] or target_height < original_size[1]):
        if original_size[0] % target_width == 0 and original_size[1] % target_height == 0:
            # Exact integer factor: a box average over whole cells. Every
            # output pixel averages the same number of source pixels on both
            # sides of the border, so the wrap stays continuous by construction.
            resized = img.reduce((original_size[0] // target_width,
                                  original_size[1] // target_height))
        else:
            # LANCZOS reaches 3 output pixels either side of each sample, so
            # the pad must cover that much *source*: 3 / scale.
            sx = target_width / original_size[0]
            sy = target_height / original_size[1]
            pad = max(1, math.ceil(3.0 / sx), math.ceil(3.0 / sy))
            pad = min(pad, min(original_size) // 2)
            padded = _wrap_pad(img, pad)
            pw, ph = padded.size
            big = padded.resize((round(pw * sx), round(ph * sy)), Image.LANCZOS)
            ox = round(pad * sx)
            oy = round(pad * sy)
            resized = big.crop((ox, oy, ox + target_width, oy + target_height))
    else:
        resample = Image.LANCZOS if smooth else Image.NEAREST
        resized = img.resize((target_width, target_height), resample)
    if alpha is not None:
        if target_width < original_size[0] or target_height < original_size[1]:
            alpha = alpha.resize((target_width, target_height), Image.BOX)
            alpha = alpha.point(lambda v: 255 if v >= ALPHA_COVERAGE_THRESHOLD else 0)
        else:
            alpha = alpha.resize((target_width, target_height), Image.NEAREST)
    log.info("Resized %s → %dx%d (%s)", original_size, target_width, target_height,
             "smooth" if smooth else "nearest")

    # Step 2: Quantize to limited palette (median-cut preserves pixel-art edges)
    if resized.mode == "RGB" and palette_colors and palette_colors > 0:
        if alpha is not None:
            # Hide the undefined colour behind transparency from the palette.
            import numpy as np
            arr = np.asarray(resized).copy()
            arr[np.asarray(alpha) == 0] = 0
            resized = Image.fromarray(arr, "RGB")
        quantized = resized.quantize(colors=palette_colors, method=Image.Quantize.MEDIANCUT)
        resized = quantized.convert("RGB")
        log.info("Quantized palette to %d colors", palette_colors)

    if alpha is not None:
        resized = resized.convert("RGBA")
        resized.putalpha(alpha)

    buf = io.BytesIO()
    resized.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def generate_asset(prompt, output_dir=None, seed=None,
                     palette_colors=None, workflow_name=DEFAULT_WORKFLOW,
                     tiling=None, template_name=None, alpha=None,
                     alpha_tolerance=30, alpha_band=ALPHA_EDGE_BAND,
                     pbr=False, pbr_strength=1.0, pbr_material="generic",
                     size=None, count=1, views=None, extra_presets=None,
                     no_presets=False, alpha_bg=None):
    """Generate one or more sprites via ComfyUI, saving the requested variants.

    Args:
        prompt: The asset description (e.g. "pixel art medieval sword").
        output_dir: Where to save the image. Defaults to OUTPUT_DIR.
        seed: Optional fixed seed for reproducibility. None = randomize. With
            count > 1 this is the *first* seed and each variant increments it,
            so a batch is reproducible from one number.
        palette_colors: Max colors in the quantized palette. None picks the
            per-mode default: PIXEL_ART_PALETTE (32) normally, MATERIAL_PALETTE
            (256) for a 3D material. 0 skips quantization.
        workflow_name: Which workflow to use (e.g. "texture_tile", "pixart_character").
        tiling: Tiling axis override ("none", "x", "y", "xy"). None keeps the
            value baked into the workflow file.
        template_name: Prompt template override (e.g. "texture_3d"). None uses
            the workflow's _meta prompt_template.
        alpha: Key out the background and write RGBA PNGs. Also reinforces a
            flat background and no baked shadow in the prompt, since a matte
            cannot separate a shadow that is painted onto the silhouette.
        alpha_tolerance: Per-channel distance from the corner colour still
            treated as background when alpha is set.
        alpha_band: Width of the edge band graded to intermediate alpha when
            alpha is set. 0 is a hard cut. Defaults to ALPHA_EDGE_BAND.
        pbr: Also derive a 3D material map set (albedo, normal, rough,
            height, ao) from the albedo and write it at the generation size.
        pbr_strength: Multiplier on the material preset's bump relief.
        pbr_material: Which PBR_MATERIAL_PRESETS entry to derive with. The
            preset sets the bump relief and the roughness recipe.
        size: "WIDTHxHEIGHT" generation size. None uses the workflow's
            preferred_min as a square. Rounded up to multiples of 64.
        count: How many variants to generate in one call (default 1).

    Returns:
        List of paths to all saved image files, for every variant.
    """
    if count < 1:
        raise ValueError(f"count must be at least 1, got {count}")
    if pbr and pbr_material not in PBR_MATERIAL_PRESETS:
        raise ValueError(
            f"unknown PBR material {pbr_material!r}, expected one of "
            f"{', '.join(sorted(PBR_MATERIAL_PRESETS))}")
    output_dir = output_dir or OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    # Fail fast on a bad workflow name or size, before paying for a generation.
    load_workflow(workflow_name)
    gen_size = parse_size(size) if size else None

    if views == "auto":
        view_list = list(VIEW_AUTO_ORDER)
    elif views:
        view_list = list(views)
    else:
        view_list = [None]
    unknown = [v for v in view_list if v and v not in VIEW_CLAUSES]
    if unknown:
        raise ValueError(
            f"unknown view(s) {', '.join(map(str, unknown))}. Available: "
            f"{', '.join(sorted(VIEW_CLAUSES))}, or 'auto'")

    preset_sizes = [parse_size(s) for s in (extra_presets or [])]

    paths = []
    for view in view_list:
        for i in range(count):
            # A fixed seed means a reproducible batch: variant i uses seed + i.
            # The seed advances per *variant*, not per view -- every view of one
            # variant deliberately shares a seed, because sharing it is the only
            # thing that keeps the costume and palette recognisably the same
            # person across the camera change. See VIEW_CLAUSES for what that
            # does and does not buy.
            variant_seed = None if seed is None else (seed + i) % (2 ** 32)
            paths.extend(_generate_one(
                prompt, output_dir, variant_seed,
                palette_colors=palette_colors, workflow_name=workflow_name,
                tiling=tiling, template_name=template_name, alpha=alpha,
                alpha_tolerance=alpha_tolerance, alpha_band=alpha_band,
                pbr=pbr, pbr_strength=pbr_strength, pbr_material=pbr_material,
                gen_size=gen_size, variant=(i + 1 if count > 1 else 0),
                view=view, extra_presets=preset_sizes, no_presets=no_presets,
                alpha_bg=alpha_bg,
            ))
    return paths


def _generate_one(prompt, output_dir, seed, *, palette_colors, workflow_name,
                  tiling, template_name, alpha, alpha_tolerance, alpha_band,
                  pbr, pbr_strength, pbr_material, gen_size=None, variant=0,
                  view=None, extra_presets=None, no_presets=False,
                  alpha_bg=None):
    """Run one generation and write its outputs. See generate_asset()."""
    # Load workflow with metadata
    workflow, meta = load_workflow(workflow_name)
    prompt_node = meta["prompt_node"]
    seed_node = meta["seed_node"]
    seed_field = meta.get("seed_field", "seed")
    template_name = template_name or meta.get("prompt_template", "texture")
    preferred_min = meta.get("preferred_min", 512)

    # A 3D material albedo is not pixel art, so it resizes and quantizes
    # differently. Derived maps come from the full-resolution albedo and are
    # unaffected; this only governs the preset sizes written below.
    material = template_name == "texture_3d" or pbr
    palette = resolve_palette(palette_colors, material=material,
                              workflow_default=meta.get("palette_default"))
    # Continuous tone: nothing may be quantised and nothing may be resampled
    # with NEAREST. A material needs that because a photographic surface bands
    # and aliases; a character render needs it for a sharper reason -- median-cut
    # to 32 colours deletes the skin shading that makes a face read as a face,
    # and NEAREST from a 1216px render to a 128px preset samples one pixel in
    # ninety, which shatters an eye.
    continuous = palette == 0 or template_name == "photoreal"
    smooth = material or continuous
    if material or continuous:
        log.info("%s mode: palette %s, smooth resample",
                 "Material" if material else "Continuous-tone",
                 "off" if palette == 0 else palette)

    # Generation size: an explicit --size, otherwise the workflow's preferred
    # minimum as a square (SDXL=1024, SD1.5=512).
    if gen_size:
        gen_w, gen_h = gen_size
    else:
        # The workflow's own baked latent wins when it names a size. A model
        # trained on fixed aspect buckets does not care what one "preferred
        # minimum" implies: SDXL learns specific buckets, so 832x1216 is a real
        # portrait composition and a 1216x1216 square is not -- and the square
        # is what silently produced two ninjas standing side by side. Only fall
        # back to the square preferred_min when the workflow stays silent.
        default_res = meta.get("default_resolution")
        if default_res:
            gen_w, gen_h = default_res
        else:
            gen_w = gen_h = preferred_min
    latent_node, resized_nodes = apply_size(workflow, meta, gen_w, gen_h)
    log.info("Generating at %dx%d%s", gen_w, gen_h,
             f" (resize nodes: {', '.join(resized_nodes)})" if resized_nodes else "")
    if variant:
        log.info("Variant %d", variant)

    # Override tiling axis if the caller asked (3D surfaces need both axes)
    if tiling is not None:
        apply_tiling(workflow, tiling)

    # What the graph will actually do, after any override. A tiled image is
    # full-bleed by construction, so cropping it would move the wrapped edge
    # away from the image border and reintroduce the seam the tiling removed.
    tiled_axes = sorted(
        node["inputs"].get("tiling")
        for node in workflow.values()
        if node.get("class_type") in TILING_NODE_TYPES
        and node["inputs"].get("tiling") not in (None, "disable")
    )
    preserves_seam = bool(tiled_axes)

    # Build prompt from template
    template = PROMPT_TEMPLATES.get(template_name, PROMPT_TEMPLATES["texture"])
    full_prompt = template.format(user_prompt=prompt)
    if view:
        full_prompt = f"{full_prompt}, {VIEW_CLAUSES[view]}"
    workflow[prompt_node]["inputs"]["text"] = full_prompt
    log.info("Positive prompt: %r", full_prompt)

    # None means the caller said nothing either way, so the workflow decides:
    # a character render is unusable without a matte, and a workflow that knows
    # that can say so once instead of every caller repeating --alpha.
    if alpha is None:
        alpha = bool(meta.get("alpha_default", False))
    if alpha and preserves_seam:
        log.warning("Alpha: ignored, because a tiled texture must be opaque — "
                    "transparent pixels would show whatever is behind the surface")
        alpha = False
    if alpha:
        if alpha_bg is None:
            alpha_bg = meta.get("alpha_bg_default", "pale")
        if alpha_bg not in ALPHA_BG_PROMPTS:
            raise ValueError(f"unknown alpha background {alpha_bg!r}, expected "
                             f"one of {', '.join(sorted(ALPHA_BG_PROMPTS))}")
        if alpha_tolerance is None:
            alpha_tolerance = (ALPHA_TOLERANCE_CHROMA
                               if alpha_bg != "pale"
                               else ALPHA_TOLERANCE_PALETTE)
        apply_alpha_prompts(workflow, prompt_node, bg=alpha_bg)

    # Set seed (supports both 'seed' and 'noise_seed' for KSamplerAdvanced)
    sampler = workflow.get(seed_node, {})
    if seed is not None:
        sampler["inputs"][seed_field] = seed
    else:
        sampler["inputs"][seed_field] = int.from_bytes(os.urandom(4), "big")
    log.info("Seed: %s (%s)", sampler["inputs"][seed_field], seed_field)

    client_id = str(uuid.uuid4())

    # Connect WebSocket
    ws_url = f"ws://{COMFYUI_SERVER_ADDRESS}/ws?client_id={client_id}"
    log.info("Connecting to %s", ws_url)
    ws = websocket.WebSocket()
    ws.connect(ws_url)

    try:
        # Queue and wait
        info = queue_prompt(client_id, workflow)
        prompt_id = info["prompt_id"]

        filename, subfolder, type_ = wait_for_image(ws, client_id, prompt_id)
        if not filename:
            raise RuntimeError("No image found in ComfyUI history")

        # Download raw generation
        image_bytes = download_image(filename, subfolder, type_)

        # Save original (raw ComfyUI output). Kept as the model produced it so
        # the keying step can be re-run with a different tolerance without
        # paying for another generation.
        ts = time.strftime("%Y%m%d_%H%M%S")
        safe_prompt = prompt.replace(" ", "_").replace(",", "_")[:50]
        stem = output_stem(ts, safe_prompt, variant, view)
        original_name = f"{stem}_original.png"
        original_path = os.path.join(output_dir, original_name)
        with open(original_path, "wb") as f:
            f.write(image_bytes)
        log.info("Saved original: %s (%d bytes)", original_path, len(image_bytes))

        # Key out the background the model painted the sprite on.
        work_bytes = image_bytes
        if alpha:
            keyed = extract_alpha(image_bytes, tolerance=alpha_tolerance,
                                  band=alpha_band)
            if keyed is None:
                log.warning("Alpha: falling back to opaque output")
            else:
                work_bytes = keyed
                alpha_name = f"{stem}_alpha.png"
                alpha_path = os.path.join(output_dir, alpha_name)
                with open(alpha_path, "wb") as f:
                    f.write(keyed)
                log.info("Saved alpha: %s (%d bytes)", alpha_path, len(keyed))

        # Crop to subject (removes empty background). Skipped for tiled
        # textures: they have no background, and cropping shifts the wrapped
        # edge off the image border, which breaks the seam.
        if preserves_seam:
            cropped_bytes = work_bytes
            log.info("Skipping subject crop: texture is tiled (%s), cropping would break the seam",
                     ", ".join(tiled_axes))
        else:
            cropped_bytes = crop_to_subject(work_bytes)
            cropped_name = f"{stem}_cropped.png"
            cropped_path = os.path.join(output_dir, cropped_name)
            with open(cropped_path, "wb") as f:
                f.write(cropped_bytes)
            log.info("Saved cropped: %s (%d bytes)", cropped_path, len(cropped_bytes))

        # Derive the 3D material set. The maps are written at the generation
        # size only, and always from the opaque albedo: keyed RGBA would be
        # read as height 0 across the transparent border, turning the key edge
        # into a hard ring in the normal map.
        paths_map = []
        if pbr:
            if alpha and not preserves_seam:
                # cropped_bytes was keyed, so crop the opaque image again.
                albedo_bytes = crop_to_subject(image_bytes)
            else:
                albedo_bytes = cropped_bytes
            maps = derive_pbr_maps(albedo_bytes, strength=pbr_strength,
                                   tiling=preserves_seam, material=pbr_material)
            for suffix in PBR_MAP_SUFFIXES:
                map_name = f"{stem}_{suffix}.png"
                map_path = os.path.join(output_dir, map_name)
                with open(map_path, "wb") as f:
                    f.write(maps[suffix])
                log.info("Saved %s map: %s (%d bytes)", suffix, map_path,
                         len(maps[suffix]))
                paths_map.append(map_path)

        # Generate all standard pixel-art sizes from the cropped image (the
        # uncropped original when the texture is tiled). A 3D material skips
        # the presets below MATERIAL_MIN_PRESET: at those sizes opposite edge
        # blocks become different content, so the tile stops wrapping and the
        # file is a trap for whoever consumes the folder.
        paths = [original_path]
        paths.extend(paths_map)
        if alpha and work_bytes is not image_bytes:
            paths.append(alpha_path)
        if not preserves_seam:
            paths.append(cropped_path)
        # The historic 6 presets are square pixel-art cell sizes. A character
        # render is neither: it is portrait, and it is an input to a mesh
        # generator that wants the full-resolution texture. So a workflow can
        # decline them (--meta skip_default_presets) and --no-presets declines
        # them outright, leaving only the --preset-size sizes the caller asked
        # for. Silently squashing a 832x1216 figure into 128x128 helps nobody.
        skip_presets = no_presets or bool(meta.get("skip_default_presets", False))
        preset_sizes = [] if skip_presets else list(RESOLUTION_PRESETS)
        preset_sizes += list(extra_presets or [])
        skipped = []
        written_sizes = []
        for w, h in preset_sizes:
            if material and min(w, h) < MATERIAL_MIN_PRESET:
                skipped.append(f"{w}x{h}")
                continue
            resized = resize_image(cropped_bytes, w, h, palette, smooth=smooth)
            out_name = f"{stem}_{w}x{h}.png"
            out_path = os.path.join(output_dir, out_name)
            with open(out_path, "wb") as f:
                f.write(resized)
            log.info("Saved %sx%s: %s (%d bytes)", w, h, out_path, len(resized))
            paths.append(out_path)
            written_sizes.append((w, h))
        if skip_presets and extra_presets:
            log.info("Skipping the default pixel-art presets; writing only the "
                     "requested sizes: %s",
                     ", ".join(f"{w}x{h}" for w, h in extra_presets))
        if skipped:
            log.info("Skipped presets %s: a 3D material below %dpx does not "
                     "wrap (measured on the cave-crawler rock set). Ship the "
                     "%dpx albedo and let the engine mipmap it.",
                     ", ".join(skipped), MATERIAL_MIN_PRESET, MATERIAL_MIN_PRESET)

        # Game-ready map set: derived *from the downscaled albedo* rather than
        # downscaled after the fact, so every map agrees with the texture the
        # engine samples. See derive_material_set for why the order matters.
        for w, h in written_sizes:
            if not (material and pbr and w == h
                    and min(w, h) >= MATERIAL_MIN_PRESET):
                continue
            ship = derive_material_set(cropped_bytes, (w, h), palette,
                                       strength=pbr_strength,
                                       pbr_material=pbr_material,
                                       tiling=preserves_seam)
            for suffix in PBR_MAP_SUFFIXES:
                if suffix == "albedo":
                    continue  # already written as {stem}_{w}x{h}.png
                map_name = f"{stem}_{w}x{h}_{suffix}.png"
                map_path = os.path.join(output_dir, map_name)
                with open(map_path, "wb") as f:
                    f.write(ship[suffix])
                log.info("Saved %s map at %sx%s: %s (%d bytes)", suffix, w, h,
                         map_path, len(ship[suffix]))
                paths.append(map_path)

        return paths

    finally:
        ws.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    available = list_workflows()
    parser = argparse.ArgumentParser(
        description="Generate a game sprite via ComfyUI.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            f"\nAvailable workflows ({DEFAULT_WORKFLOW} is default):\n"
            + "".join(f"  {w:<20s} {workflow_summary(w)}\n"
                      for w in available)
        )
    )
    parser.add_argument("prompt", help="Asset description, e.g. 'pixel art sword'")
    parser.add_argument("-w", "--workflow", default=None,
                        help=f"Workflow to use (default: {DEFAULT_WORKFLOW}, or "
                             f"texture_3d with --surface). "
                             f"Available: {', '.join(available)}")
    parser.add_argument("-o", "--output-dir", default=OUTPUT_DIR,
                        help="Output directory (default: %(default)s)")
    parser.add_argument("-s", "--seed", type=int, default=None,
                        help="Fixed seed for reproducibility")
    parser.add_argument("-p", "--palette", type=int, default=None, metavar="N",
                        help=f"Max colors in the output palette. Default is "
                             f"{PIXEL_ART_PALETTE} for pixel art and "
                             f"{MATERIAL_PALETTE} for --surface/--pbr materials; "
                             f"0 disables quantization. Lower values (16-48) "
                             f"produce a more retro look, but a 3D material "
                             f"albedo turns to flat bands at those counts.")
    parser.add_argument("--tiling", choices=sorted(TILING_MODES), default=None,
                        metavar="{none,x,y,xy}",
                        help="Which axes the texture must repeat on. 'x' (the "
                             "default baked into texture_tile) is right for a "
                             "side-scroller; use 'xy' for a 3D surface, which is "
                             "sampled in both directions. Overrides the workflow "
                             "file; has no effect on workflows with no tiling node.")
    parser.add_argument("--template", choices=sorted(PROMPT_TEMPLATES), default=None,
                        help="Prompt template to use instead of the workflow's "
                             "default. Available: " + ", ".join(sorted(PROMPT_TEMPLATES)))
    parser.add_argument("--surface", action="store_true",
                        help="Shortcut for a 3D material: the texture_3d workflow, "
                             "--template texture_3d and --tiling xy. The engine "
                             "supplies lighting, so the output is a flat "
                             "non-directional albedo that wraps on both axes. An "
                             "explicit -w/--template/--tiling overrides that part.")
    parser.add_argument("--alpha", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Key out the background and write RGBA PNGs "
                             "(*_alpha.png and the size presets). Also asks the "
                             "model for a flat background with no baked shadow, "
                             "which is what makes a clean matte possible. "
                             "Ignored for tiled textures, which must be opaque. "
                             "On by default for workflows that declare "
                             "alpha_default (photoreal_character); use --no-alpha "
                             "to force it off.")
    parser.add_argument("--alpha-bg", choices=sorted(ALPHA_BG_PROMPTS),
                        default=None, metavar="{pale,green,magenta}",
                        help="Backdrop --alpha asks the model to paint. 'pale' "
                             "(default) suits pixel art. 'green' or 'magenta' "
                             "asks for a chroma screen, which a photoreal render "
                             "needs: asked for a plain studio backdrop, the model "
                             "paints an actual room and corner-colour keying "
                             "leaves its vignette opaque. Workflows can pick a "
                             "default via alpha_bg_default (photoreal_character "
                             "uses green). Also raises the default tolerance, "
                             "because a chroma rim needs the wider band.")
    parser.add_argument("--alpha-tolerance", type=int, default=None, metavar="N",
                        help="How close to the corner colour counts as background "
                             "for --alpha, out of 255. Omit it to use "
                             f"{ALPHA_TOLERANCE_PALETTE} with the default pale "
                             f"backdrop or {ALPHA_TOLERANCE_CHROMA} with a chroma "
                             "screen (--alpha-bg green/magenta): a chroma screen "
                             "is one flat saturated colour, so a wide tolerance "
                             "only removes backdrop, while a pale backdrop fades "
                             "into the subject's own highlights and a wide "
                             "tolerance starts eating it. Raise it if a fringe "
                             "survives, lower it if the subject is eaten. "
                             "No default is printed here on purpose: the default "
                             "is None, meaning 'pick per backdrop', and argparse "
                             "runs help strings through %% formatting, so an int "
                             "placeholder of a None raises TypeError and --help "
                             "prints nothing at all.")
    parser.add_argument("--alpha-band", type=int, default=ALPHA_EDGE_BAND, metavar="N",
                        help="Width in pixels of the edge band --alpha grades to "
                             "semi-transparent values (default: %(default)d). "
                             "Keep the default for model-painted art: a soft edge "
                             "needs the gradient to shed the background. Use 0 for "
                             "a hard cut when the source already has hard edges, "
                             "which keeps the palette pure. Downscaled presets are "
                             "binary either way.")
    parser.add_argument("--pbr", action=argparse.BooleanOptionalAction, default=None,
                        help="Derive a 3D material map set from the albedo and "
                             "write *_albedo/_normal/_rough/_height/_ao.png at "
                             "the generation size, plus a game-ready set at "
                             f"{MATERIAL_MIN_PRESET}x{MATERIAL_MIN_PRESET} "
                             "(normal/rough derived from the downscaled albedo, "
                             "which is what actually tiles). Implied by "
                             "--surface; use --no-pbr to turn it off. Done "
                             "locally (no extra generation, no VRAM), so the "
                             "maps can be re-derived later with a different "
                             "--pbr-strength.")
    parser.add_argument("--pbr-material", choices=sorted(PBR_MATERIAL_PRESETS),
                        default="generic",
                        help="Material preset the PBR maps are derived with "
                             "(default: %(default)s). Each preset sets the bump "
                             "relief and the roughness recipe: stone and wood are "
                             "rough in their recesses, metal is rough where it is "
                             "bright, so one recipe cannot fit both. --pbr-strength "
                             "then scales the preset's relief.")
    parser.add_argument("--pbr-strength", type=float, default=1.0, metavar="N",
                        help="Multiplier on the PBR preset's bump relief "
                             "(default: %(default).1f). Raise for a chunkier "
                             "surface, lower for a subtle one. Relief is the "
                             "height of the tallest bump as a fraction of the "
                             "tile, so this does not change with --size.")
    parser.add_argument("--size", metavar="WxH", default=None,
                        help="Generation size as WxH, e.g. 512x256 (default: the "
                             "workflow's own size). Rounded up to a multiple of "
                             "%d; both dimensions must be between %d and %d. "
                             "Patches the latent image and any resize nodes in the "
                             "graph, so the files on disk match. Animation and "
                             "video workflows take their size from the input "
                             "image, so only their resize nodes move."
                             % (SIZE_STEP, SIZE_STEP, MAX_GEN_DIM))
    parser.add_argument("--count", type=int, default=1, metavar="N",
                        help="Generate N variants of the prompt (default: %(default)d). "
                             "Each variant gets its own seed and its own set of "
                             "output files, so nothing is overwritten. With -s the "
                             "seeds are seed, seed+1, ... so a batch is reproducible.")
    parser.add_argument("--views", metavar="LIST", default=None,
                        help="Render the same subject from several angles, one "
                             "generation per angle: comma-separated names from "
                             f"{{{','.join(sorted(VIEW_CLAUSES))}}}, or 'auto' "
                             f"({', '.join(VIEW_AUTO_ORDER)}). Files get a "
                             "_front/_back/_left/_right suffix. Every view of "
                             "one variant shares a seed, which is what keeps the "
                             "costume similar between them -- but text-to-image "
                             "has no memory between renders, so the face still "
                             "drifts. For views that genuinely agree, render one "
                             "front view and feed it to generate_video.py "
                             "--template turntable. Use with "
                             "-w photoreal_character to feed an image-to-3D model.")
    parser.add_argument("--preset-size", metavar="WxH", action="append",
                        default=None,
                        help="Also write an extra output size, e.g. 512x768. "
                             "Repeatable. The built-in presets are the six "
                             "square pixel-art cell sizes (16x16 to 128x128), "
                             "which squash a portrait render -- for a 3D "
                             "character texture ask for the size you want, or "
                             "use --no-presets to write only these.")
    parser.add_argument("--no-presets", action="store_true",
                        help="Do not write the built-in 16x16..128x128 presets. "
                             "Implied by workflows that declare "
                             "skip_default_presets (photoreal_character).")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Enable debug logging")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    if args.count < 1:
        log.error("--count must be at least 1")
        sys.exit(1)

    if args.alpha_band < 0:
        log.error("--alpha-band must be 0 or more (0 is a hard cut)")
        sys.exit(1)

    template = args.template
    tiling = args.tiling
    pbr = args.pbr
    # --surface is a preset: it fills in anything the user did not name
    # explicitly, and an explicit --template/--tiling/-w/--pbr always wins.
    if args.surface:
        template = template or "texture_3d"
        tiling = tiling or "xy"
        # A 3D surface is the whole point of the preset, so it gets the maps.
        pbr = True if pbr is None else pbr
    pbr = bool(pbr)
    workflow_name = args.workflow or (
        "texture_3d" if args.surface and "texture_3d" in available else DEFAULT_WORKFLOW)

    try:
        paths = generate_asset(args.prompt, args.output_dir, args.seed,
                               palette_colors=args.palette, workflow_name=workflow_name,
                               tiling=tiling, template_name=template,
                               alpha=args.alpha, alpha_tolerance=args.alpha_tolerance,
                               alpha_band=args.alpha_band,
                               pbr=pbr, pbr_strength=args.pbr_strength,
                               pbr_material=args.pbr_material,
                               size=args.size, count=args.count,
                               views=args.views,
                               extra_presets=args.preset_size,
                               no_presets=args.no_presets,
                               alpha_bg=args.alpha_bg)
        print(f"\nOK: Generated {len(paths)} files:")
        for p in paths:
            print(f"  {p}")
    except ValueError as e:
        log.error("%s", e)
        sys.exit(1)
    except Exception as e:
        log.error("Failed: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
