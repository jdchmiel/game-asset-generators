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
}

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

    Returns cropped image as PNG bytes. If subject fills >80% of frame,
    returns original unchanged.
    """
    img = Image.open(io.BytesIO(image_bytes))
    if img.mode == "RGBA":
        img = img.convert("RGB")
    elif img.mode not in ("RGB",):
        img = img.convert("RGB")

    import numpy as np
    arr = np.array(img)
    h, w = arr.shape[:2]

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


def resize_image(image_bytes, target_width, target_height, palette_colors=256):
    """Resize and quantize image_bytes for crisp pixel-art output.

    Steps:
    1. NEAREST-neighbor resize to target (preserves sharp edges).
    2. Color quantization with ordered dithering to reduce the palette,
       which forces muddy gradients from SD into discrete pixel-art colors.

    Returns the processed image as PNG bytes.
    """
    img = Image.open(io.BytesIO(image_bytes))
    if img.mode == "RGBA":
        bg = Image.new("RGB", img.size, (0, 0, 0))
        bg.paste(img, mask=img.split()[3])
        img = bg
    elif img.mode not in ("RGB", "L"):
        img = img.convert("RGB")

    original_size = img.size

    # Step 1: Nearest-neighbor resize
    resized = img.resize((target_width, target_height), Image.NEAREST)
    log.info("Resized %s → %dx%d", original_size, target_width, target_height)

    # Step 2: Quantize to limited palette (ordered dithering preserves detail)
    if resized.mode == "RGB":
        quantized = resized.quantize(colors=palette_colors, method=Image.Quantize.MEDIANCUT)
        resized = quantized.convert("RGB")
        log.info("Quantized palette to %d colors", palette_colors)

    buf = io.BytesIO()
    resized.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def generate_asset(prompt, output_dir=None, seed=None,
                     palette_colors=32, workflow_name=DEFAULT_WORKFLOW,
                     tiling=None, template_name=None):
    """Generate a sprite via ComfyUI, save original + multiple resized versions.

    Args:
        prompt: The asset description (e.g. "pixel art medieval sword").
        output_dir: Where to save the image. Defaults to OUTPUT_DIR.
        seed: Optional fixed seed for reproducibility. None = randomize.
        palette_colors: Max colors in the quantized palette (default 32).
        workflow_name: Which workflow to use (e.g. "texture_tile", "pixart_character").
        tiling: Tiling axis override ("none", "x", "y", "xy"). None keeps the
            value baked into the workflow file.
        template_name: Prompt template override (e.g. "texture_3d"). None uses
            the workflow's _meta prompt_template.

    Returns:
        List of paths to all saved image files.
    """
    output_dir = output_dir or OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    # Load workflow with metadata
    workflow, meta = load_workflow(workflow_name)
    prompt_node = meta["prompt_node"]
    seed_node = meta["seed_node"]
    seed_field = meta.get("seed_field", "seed")
    template_name = template_name or meta.get("prompt_template", "texture")
    preferred_min = meta.get("preferred_min", 512)

    # Set latent dimensions to a square based on preferred_min (SDXL=1024, SD1.5=512)
    latent_node = meta.get("latent_node")
    if latent_node:
        workflow[latent_node]["inputs"]["width"] = preferred_min
        workflow[latent_node]["inputs"]["height"] = preferred_min
        log.info("Generating at %sx%s (preferred_min=%s)", preferred_min, preferred_min, preferred_min)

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
    workflow[prompt_node]["inputs"]["text"] = full_prompt
    log.info("Positive prompt: %r", full_prompt)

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

        # Save original (raw ComfyUI output)
        ts = time.strftime("%Y%m%d_%H%M%S")
        safe_prompt = prompt.replace(" ", "_").replace(",", "_")[:50]
        original_name = f"{ts}_{safe_prompt}_original.png"
        original_path = os.path.join(output_dir, original_name)
        with open(original_path, "wb") as f:
            f.write(image_bytes)
        log.info("Saved original: %s (%d bytes)", original_path, len(image_bytes))

        # Crop to subject (removes empty background). Skipped for tiled
        # textures: they have no background, and cropping shifts the wrapped
        # edge off the image border, which breaks the seam.
        if preserves_seam:
            cropped_bytes = image_bytes
            log.info("Skipping subject crop: texture is tiled (%s), cropping would break the seam",
                     ", ".join(tiled_axes))
        else:
            cropped_bytes = crop_to_subject(image_bytes)
            cropped_name = f"{ts}_{safe_prompt}_cropped.png"
            cropped_path = os.path.join(output_dir, cropped_name)
            with open(cropped_path, "wb") as f:
                f.write(cropped_bytes)
            log.info("Saved cropped: %s (%d bytes)", cropped_path, len(cropped_bytes))

        # Generate all standard pixel-art sizes from the cropped image (the
        # uncropped original when the texture is tiled)
        paths = [original_path]
        if not preserves_seam:
            paths.append(cropped_path)
        for w, h in RESOLUTION_PRESETS:
            resized = resize_image(cropped_bytes, w, h, palette_colors)
            out_name = f"{ts}_{safe_prompt}_{w}x{h}.png"
            out_path = os.path.join(output_dir, out_name)
            with open(out_path, "wb") as f:
                f.write(resized)
            log.info("Saved %sx%s: %s (%d bytes)", w, h, out_path, len(resized))
            paths.append(out_path)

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
            + "".join(f"  {w:<20s} {load_workflow(w)[1].get('description', '')}\n"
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
    parser.add_argument("-p", "--palette", type=int, default=32,
                        metavar="N",
                        help="Max colors in the output palette (default: %(default)d). "
                             "Lower values (16-48) produce a more retro look.")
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
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Enable debug logging")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    template = args.template
    tiling = args.tiling
    # --surface is a preset: it fills in anything the user did not name
    # explicitly, and an explicit --template/--tiling/-w always wins.
    if args.surface:
        template = template or "texture_3d"
        tiling = tiling or "xy"
    workflow_name = args.workflow or (
        "texture_3d" if args.surface and "texture_3d" in available else DEFAULT_WORKFLOW)

    try:
        paths = generate_asset(args.prompt, args.output_dir, args.seed,
                               palette_colors=args.palette, workflow_name=workflow_name,
                               tiling=tiling, template_name=template)
        print(f"\nOK: Generated {len(paths)} files:")
        for p in paths:
            print(f"  {p}")
    except Exception as e:
        log.error("Failed: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
