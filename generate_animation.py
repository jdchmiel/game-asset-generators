#!/usr/bin/env python3
"""Generate animation frames from a base character image using ControlNet OpenPose.

Usage:
    python generate_animation.py "character description" --base-image outputs/hero_original.png --action walk
    python generate_animation.py "character description" --base-image outputs/hero_original.png --actions walk idle attack --facing left

Workflow:
1. Generate base character image via ComfyUI (if not provided via --base-image)
2. For each animation action:
   a. Render pose skeleton for each frame
   b. Send img2img + ControlNet workflow to ComfyUI
   c. Download and post-process each frame
3. Save frames at standard pixel-art sizes
"""

import argparse
import io
import json
import logging
import math
import os
import sys
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
COMFYUI_SERVER_ADDRESS = os.environ.get("COMFYUI_ADDRESS", "192.168.1.151:8188")
WORKFLOWS_DIR = os.path.join(os.path.dirname(__file__), "workflows")
OUTPUT_DIR = "./outputs"
RESOLUTION_PRESETS = [
    (16, 16),
    (32, 32),
    (32, 64),
    (64, 32),
    (64, 64),
    (128, 128),
]

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# ComfyUI Client (shared with generate_asset.py)
# ---------------------------------------------------------------------------

def queue_prompt(client_id, prompt_workflow):
    """POST workflow to ComfyUI and return queue response."""
    url = f"http://{COMFYUI_SERVER_ADDRESS}/prompt"
    payload = {"prompt": prompt_workflow, "client_id": client_id}
    data = json.dumps(payload).encode("utf-8")
    req = __import__("urllib.request").request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    try:
        resp = __import__("urllib.request").request.urlopen(req, timeout=30)
        body = resp.read().decode("utf-8")
        result = json.loads(body)
        log.info("Queued prompt_id=%s", result.get("prompt_id"))
        return result
    except __import__("urllib.request").error.HTTPError as e:
        body = e.read().decode("utf-8")
        log.error("queue_prompt: HTTP %s — %s", e.code, body)
        raise


def wait_for_image(ws, client_id, prompt_id, timeout=600):
    """Block until ComfyUI finishes. Return (filename, subfolder, type_)."""
    import websocket
    import urllib.request

    log.info("Waiting for prompt_id=%s (timeout %ds)", prompt_id, timeout)
    ws.settimeout(5.0)
    start = time.monotonic()

    while True:
        if time.monotonic() - start > timeout:
            raise TimeoutError(f"Timed out waiting for ComfyUI after {timeout}s")

        try:
            out = ws.recv()
        except websocket.WebSocketTimeoutException:
            url = f"http://{COMFYUI_SERVER_ADDRESS}/history/{prompt_id}"
            req = urllib.request.Request(url)
            req.add_header("X-Comfy-Client-ID", client_id)
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    history = json.loads(resp.read().decode("utf-8"))
                result = extract_image_from_history(history, prompt_id)
                if result:
                    return result
            except Exception:
                pass
            continue
        except Exception:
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
                time.sleep(1)
                url = f"http://{COMFYUI_SERVER_ADDRESS}/history/{prompt_id}"
                req = urllib.request.Request(url)
                req.add_header("X-Comfy-Client-ID", client_id)
                try:
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        history = json.loads(resp.read().decode("utf-8"))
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
                url = f"http://{COMFYUI_SERVER_ADDRESS}/history/{prompt_id}"
                req = urllib.request.Request(url)
                req.add_header("X-Comfy-Client-ID", client_id)
                with urllib.request.urlopen(req, timeout=30) as resp:
                    history = json.loads(resp.read().decode("utf-8"))
                return extract_image_from_history(history, prompt_id)

        elif msg_type == "execution_error":
            raise RuntimeError(f"ComfyUI error: {message.get('data')}")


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
    return None


def download_image(filename, subfolder, type_):
    """Download generated image from ComfyUI. Return bytes."""
    import urllib.request
    params = {"filename": filename, "type": type_ or "output"}
    if subfolder:
        params["subfolder"] = subfolder
    query = "&".join(f"{k}={urllib.request.quote(v)}" for k, v in params.items())
    url = f"http://{COMFYUI_SERVER_ADDRESS}/view?{query}"
    log.info("Downloading %s", url)
    with urllib.request.urlopen(url, timeout=30) as resp:
        return resp.read()


# ---------------------------------------------------------------------------
# Image Processing
# ---------------------------------------------------------------------------

def crop_to_subject(image_bytes, padding_pct=0.05):
    """Crop to bounding box of non-background content."""
    img = Image.open(io.BytesIO(image_bytes))
    if img.mode == "RGBA":
        img = img.convert("RGB")
    elif img.mode not in ("RGB",):
        img = img.convert("RGB")

    arr = np.array(img)
    h, w = arr.shape[:2]

    strip = max(1, min(h, w) // 20)
    corners = np.vstack([
        arr[:strip, :strip, :].reshape(-1, 3),
        arr[:strip, -strip:, :].reshape(-1, 3),
        arr[-strip:, :strip, :].reshape(-1, 3),
        arr[-strip:, -strip:, :].reshape(-1, 3),
    ])
    bg_color = corners.mean(axis=0)

    diff = np.abs(arr.astype(np.int16) - bg_color.astype(np.int16)).max(axis=-1)
    mask = diff > 30

    rows, cols = np.where(mask)
    if len(rows) == 0:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    pad_h = max(1, int(h * padding_pct))
    pad_w = max(1, int(w * padding_pct))
    y0 = max(0, rows.min() - pad_h)
    y1 = min(h, rows.max() + pad_h)
    x0 = max(0, cols.min() - pad_w)
    x1 = min(w, cols.max() + pad_w)

    subject_area = (y1 - y0) * (x1 - x0)
    total_area = h * w

    if subject_area > total_area * 0.8:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    cropped = img.crop((x0, y0, x1, y1))
    log.info("Crop: %dx%d -> %dx%d", w, h, cropped.width, cropped.height)

    buf = io.BytesIO()
    cropped.save(buf, format="PNG")
    return buf.getvalue()


def resize_image(image_bytes, target_width, target_height, palette_colors=256):
    """Resize and quantize for pixel-art output."""
    img = Image.open(io.BytesIO(image_bytes))
    if img.mode == "RGBA":
        bg = Image.new("RGB", img.size, (0, 0, 0))
        bg.paste(img, mask=img.split()[3])
        img = bg
    elif img.mode not in ("RGB", "L"):
        img = img.convert("RGB")

    resized = img.resize((target_width, target_height), Image.NEAREST)

    if resized.mode == "RGB":
        quantized = resized.quantize(colors=palette_colors, method=Image.Quantize.MEDIANCUT)
        resized = quantized.convert("RGB")

    buf = io.BytesIO()
    resized.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Animation Generation
# ---------------------------------------------------------------------------

def build_animation_workflow(
    base_image_path: str,
    pose_image_path: str,
    prompt: str,
    seed: int | None = None,
    denoise: float = 0.45,
    control_strength: float = 0.8,
) -> dict:
    """Build a ComfyUI workflow for img2img + ControlNet OpenPose.

    Args:
        base_image_path: Path to the base character image
        pose_image_path: Path to the pose skeleton image
        prompt: Positive prompt text
        seed: Random seed (None = random)
        denoise: img2img denoise level (0.3-0.6 recommended)
        control_strength: ControlNet strength (0.5-1.0)

    Returns:
        Workflow dict ready to send to ComfyUI.
    """
    if seed is None:
        seed = int.from_bytes(os.urandom(4), "big")

    # Read and encode images as base64 for ComfyUI
    import base64
    with open(base_image_path, "rb") as f:
        base_b64 = base64.b64encode(f.read()).decode("utf-8")
    with open(pose_image_path, "rb") as f:
        pose_b64 = base64.b64encode(f.read()).decode("utf-8")

    workflow = {
        # Load checkpoint (SD1.5)
        "1": {
            "inputs": {
                "ckpt_name": "DreamShaper_8.safetensors"
            },
            "class_type": "CheckpointLoaderSimple",
            "_meta": {"title": "Load Checkpoint"}
        },
        # Encode base image to latent. LoadImage's input is named "image" and
        # VAEEncode's is named "pixels" -- older/alternative spellings such as
        # "filename" and "samples" are rejected by the API.
        "2": {
            "inputs": {
                "image": os.path.basename(base_image_path)
            },
            "class_type": "LoadImage",
            "_meta": {"title": "Load Base Image"}
        },
        "3": {
            "inputs": {
                "pixels": [
                    "2",
                    0
                ],
                "vae": [
                    "1",
                    2
                ]
            },
            "class_type": "VAEEncode",
            "_meta": {"title": "VAE Encode"}
        },
        # Load pose skeleton
        "4": {
            "inputs": {
                "image": os.path.basename(pose_image_path)
            },
            "class_type": "LoadImage",
            "_meta": {"title": "Load Pose Skeleton"}
        },
        # Load ControlNet
        "5": {
            "inputs": {
                "control_net_name": "control_v11p_sd15_openpose_fp16.safetensors"
            },
            "class_type": "ControlNetLoader",
            "_meta": {"title": "Load ControlNet"}
        },
        # Positive prompt
        "6": {
            "inputs": {
                "text": prompt,
                "clip": [
                    "1",
                    1
                ]
            },
            "class_type": "CLIPTextEncode",
            "_meta": {"title": "Positive Prompt"}
        },
        # Negative prompt
        "7": {
            "inputs": {
                "text": "blurry, smooth shading, photorealistic, 3D render, low quality, watermark, text, signature, deformed, ugly, extra limbs, bad anatomy, cartoon, anime style, gradient background, dark edges, vignette",
                "clip": [
                    "1",
                    1
                ]
            },
            "class_type": "CLIPTextEncode",
            "_meta": {"title": "Negative Prompt"}
        },
        # Apply ControlNet
        "8": {
            "inputs": {
                "strength": control_strength,
                "start_percent": 0.0,
                "end_percent": 1.0,
                "positive": [
                    "6",
                    0
                ],
                "negative": [
                    "7",
                    0
                ],
                "control_net": [
                    "5",
                    0
                ],
                "image": [
                    "4",
                    0
                ]
            },
            # ControlNetApply only accepts/produces a single conditioning. The
            # positive + negative inputs (and the two-conditioning output the
            # KSampler below reads) require the Advanced variant.
            "class_type": "ControlNetApplyAdvanced",
            "_meta": {"title": "Apply ControlNet"}
        },
        # KSampler (img2img)
        "9": {
            "inputs": {
                "seed": seed,
                "steps": 20,
                "cfg": 7.0,
                "sampler_name": "euler",
                "scheduler": "normal",
                "denoise": denoise,
                "model": [
                    "1",
                    0
                ],
                "positive": [
                    "8",
                    0
                ],
                "negative": [
                    "8",
                    1
                ],
                "latent_image": [
                    "3",
                    0
                ]
            },
            "class_type": "KSampler",
            "_meta": {"title": "KSampler (img2img)"}
        },
        # Decode
        "10": {
            "inputs": {
                "samples": [
                    "9",
                    0
                ],
                "vae": [
                    "1",
                    2
                ]
            },
            "class_type": "VAEDecode",
            "_meta": {"title": "VAE Decode"}
        },
        # Save
        "11": {
            "inputs": {
                "filename_prefix": "animation_frame",
                "images": [
                    "10",
                    0
                ]
            },
            "class_type": "SaveImage",
            "_meta": {"title": "Save Image"}
        },
    }

    return workflow


def upload_image_to_comfyui(image_path: str, client_id: str) -> str:
    """Upload an image to ComfyUI's input directory.

    Returns the filename that ComfyUI will reference.
    """
    import urllib.request
    filename = os.path.basename(image_path)
    with open(image_path, "rb") as f:
        image_data = f.read()

    # Upload via ComfyUI's upload endpoint
    url = f"http://{COMFYUI_SERVER_ADDRESS}/upload/image"
    boundary = f"----FormBoundary{client_id}"

    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{filename}"\r\n'
        f"Content-Type: application/octet-stream\r\n"
        f"\r\n"
    ).encode("utf-8") + image_data + f"\r\n--{boundary}--\r\n".encode("utf-8")

    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "X-Comfy-Client-ID": client_id,
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            log.info("Uploaded %s -> %s", filename, result.get("name", "unknown"))
            return result.get("name", filename)
    except Exception as e:
        log.warning("Upload failed: %s, using filename directly", e)
        return filename


def generate_frame(
    base_image_path: str,
    pose_image_path: str,
    prompt: str,
    seed: int | None = None,
    denoise: float = 0.45,
    control_strength: float = 0.8,
) -> bytes:
    """Generate a single animation frame via ComfyUI.

    Returns the generated image as PNG bytes.
    """
    import websocket

    client_id = str(uuid.uuid4())

    # Upload images to ComfyUI
    base_name = upload_image_to_comfyui(base_image_path, client_id)
    pose_name = upload_image_to_comfyui(pose_image_path, client_id)

    # Build workflow with uploaded filenames
    workflow = build_animation_workflow(
        base_image_path, pose_image_path, prompt, seed, denoise, control_strength
    )
    workflow["2"]["inputs"]["image"] = base_name
    workflow["4"]["inputs"]["image"] = pose_name

    # Connect and queue
    ws_url = f"ws://{COMFYUI_SERVER_ADDRESS}/ws?client_id={client_id}"
    log.info("Connecting to %s", ws_url)
    ws = websocket.WebSocket()
    ws.connect(ws_url)

    try:
        info = queue_prompt(client_id, workflow)
        prompt_id = info["prompt_id"]

        filename, subfolder, type_ = wait_for_image(ws, client_id, prompt_id)
        if not filename:
            raise RuntimeError("No image found in ComfyUI history")

        image_bytes = download_image(filename, subfolder, type_)
        return image_bytes
    finally:
        ws.close()


def generate_animation(
    character_prompt: str,
    base_image_path: str | None,
    actions: list[str],
    output_dir: str = OUTPUT_DIR,
    seed: int | None = None,
    palette_colors: int = 32,
    denoise: float = 0.45,
    control_strength: float = 0.8,
    facing: str = "right",
    generate_base: bool = False,
    export_godot: bool = False,
) -> dict[str, list[str]]:
    """Generate animation frames for a character.

    Args:
        character_prompt: Description of the character
        base_image_path: Path to base character image (or None to generate)
        actions: List of animation actions to generate
        output_dir: Output directory
        seed: Base seed (incremented per frame)
        palette_colors: Colors in quantized palette
        denoise: img2img denoise level
        control_strength: ControlNet strength
        facing: "right" or "left"
        generate_base: If True and no base_image_path, generate one first
        export_godot: If True, write animations.json metadata for Godot

    Returns:
        Dict mapping action name to list of output file paths.
    """
    from pose_library import save_animation, get_animation

    output_dir = Path(output_dir)
    ts = time.strftime("%Y%m%d_%H%M%S")
    safe_name = character_prompt.replace(" ", "_").replace(",", "_")[:30]
    base_output = output_dir / f"{ts}_{safe_name}"
    base_output.mkdir(parents=True, exist_ok=True)

    # Ensure base image exists
    if not base_image_path:
        if generate_base:
            log.info("Generating base character image...")
            from generate_asset import generate_asset
            paths = generate_asset(
                character_prompt,
                output_dir=str(base_output),
                workflow_name="pixart_character",
            )
            base_image_path = paths[0]  # original
        else:
            raise ValueError(
                "No base_image_path provided. Provide one or use --generate-base."
            )

    log.info("Base image: %s", base_image_path)

    # Render pose skeletons
    pose_dir = base_output / "poses"
    pose_dir.mkdir(exist_ok=True)

    all_pose_paths = {}
    for action in actions:
        action_pose_dir = pose_dir / action
        action_pose_dir.mkdir(exist_ok=True)
        anim = get_animation(action)
        pose_paths = save_animation(
            action, str(action_pose_dir),
            width=512, height=512,
            facing=facing,
        )
        all_pose_paths[action] = pose_paths
        log.info("Rendered %d pose skeletons for '%s'", len(pose_paths), action)

    # Generate frames
    results = {}
    for action, pose_paths in all_pose_paths.items():
        action_dir = base_output / action
        action_dir.mkdir(exist_ok=True)
        frame_paths = []

        for frame_idx, pose_path in enumerate(pose_paths):
            frame_seed = seed if seed is not None else None
            if seed is not None:
                frame_seed = seed + frame_idx

            log.info(
                "Generating frame %d/%d for '%s' (seed=%s)",
                frame_idx + 1, len(pose_paths), action, frame_seed,
            )

            # Build prompt
            frame_prompt = (
                f"(pixel art:1.3), (game character sprite:1.2), "
                f"{character_prompt}, "
                f"same character, same outfit, same style, "
                f"dynamic pose, 2D side-scroller game character, "
                f"16-bit platformer style, crisp macro pixels, clean details, "
                f"clear silhouette, transparent background"
            )

            try:
                image_bytes = generate_frame(
                    base_image_path,
                    pose_path,
                    frame_prompt,
                    seed=frame_seed,
                    denoise=denoise,
                    control_strength=control_strength,
                )

                # Save raw frame
                raw_name = f"frame_{frame_idx + 1:03d}_raw.png"
                raw_path = action_dir / raw_name
                with open(raw_path, "wb") as f:
                    f.write(image_bytes)

                # Crop and resize
                cropped = crop_to_subject(image_bytes)
                crop_name = f"frame_{frame_idx + 1:03d}_cropped.png"
                crop_path = action_dir / crop_name
                with open(crop_path, "wb") as f:
                    f.write(cropped)

                # Generate all sizes
                for w, h in RESOLUTION_PRESETS:
                    resized = resize_image(cropped, w, h, palette_colors)
                    size_name = f"frame_{frame_idx + 1:03d}_{w}x{h}.png"
                    size_path = action_dir / f"{w}x{h}" / size_name
                    size_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(size_path, "wb") as f:
                        f.write(resized)

                frame_paths.append(str(raw_path))
                log.info("Saved frame %d/%d for '%s'", frame_idx + 1, len(pose_paths), action)

            except Exception as e:
                log.error("Failed to generate frame %d for '%s': %s", frame_idx + 1, action, e)
                raise

        results[action] = frame_paths

    # Generate sprite sheets
    for action, frame_paths in results.items():
        for w, h in RESOLUTION_PRESETS:
            size_dir = base_output / action / f"{w}x{h}"
            if not size_dir.exists():
                continue

            frames = sorted(size_dir.glob("frame_*_*.png"))
            if not frames:
                continue

            # Create sprite strip (single row)
            images = [Image.open(f) for f in frames]
            total_width = sum(img.width for img in images)
            max_height = max(img.height for img in images)

            sheet = Image.new("RGBA", (total_width, max_height), (0, 0, 0, 0))
            x_offset = 0
            for img in images:
                sheet.paste(img, (x_offset, 0))
                x_offset += img.width

            sheet_path = base_output / action / f"spritesheet_{w}x{h}.png"
            sheet.save(sheet_path, format="PNG")
            log.info("Generated sprite sheet: %s (%d frames, %dx%d)",
                      sheet_path, len(frames), total_width, max_height)

    # Export Godot metadata if requested
    if export_godot:
        from godot_export import export_godot_metadata
        json_path = export_godot_metadata(str(base_output))
        log.info("Godot metadata written: %s", json_path)

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    from pose_library import get_available_animations

    available_actions = get_available_animations()
    parser = argparse.ArgumentParser(
        description="Generate animation frames from a character image.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"\nAvailable actions: {', '.join(available_actions)}",
    )
    parser.add_argument("prompt", help="Character description")
    parser.add_argument("--base-image", default=None,
                        help="Path to base character image")
    parser.add_argument("--generate-base", action="store_true",
                        help="Generate base character image first")
    parser.add_argument("--actions", default="walk,idle,attack,jump,hurt,death",
                        help="Comma-separated list of actions (default: all)")
    parser.add_argument("--facing", default="right", choices=["right", "left"],
                        help="Character facing direction")
    parser.add_argument("-o", "--output-dir", default=OUTPUT_DIR,
                        help="Output directory")
    parser.add_argument("-s", "--seed", type=int, default=None,
                        help="Base seed")
    parser.add_argument("-p", "--palette", type=int, default=32,
                        help="Max colors in output palette")
    parser.add_argument("--denoise", type=float, default=0.45,
                        help="img2img denoise level (0.3-0.6)")
    parser.add_argument("--control-strength", type=float, default=0.8,
                        help="ControlNet strength (0.5-1.0)")
    parser.add_argument("--export-godot", action="store_true",
                        help="Generate animations.json metadata for Godot 4.x")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Enable debug logging")

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    actions = [a.strip() for a in args.actions.split(",")]

    try:
        results = generate_animation(
            args.prompt,
            args.base_image,
            actions,
            output_dir=args.output_dir,
            seed=args.seed,
            palette_colors=args.palette,
            denoise=args.denoise,
            control_strength=args.control_strength,
            facing=args.facing,
            generate_base=args.generate_base,
            export_godot=args.export_godot,
        )
        print(f"\nOK: Generated animation frames:")
        for action, paths in results.items():
            print(f"  {action}: {len(paths)} frames")
            for p in paths:
                print(f"    {p}")
    except Exception as e:
        log.error("Failed: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
