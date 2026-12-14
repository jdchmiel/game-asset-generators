#!/usr/bin/env python3
"""Generate short animation clips via HunyuanVideo image-to-video.

Takes a base character image and a motion prompt, generates a short video clip
(2-4 seconds), then post-processes each frame (crop, resize, quantize) into
game-ready sprite frames.

Usage:
    python generate_video.py "character walking right" --base-image outputs/knight_cropped.png
    python generate_video.py "sword attack swing" --base-image outputs/knight_cropped.png --frames 49 --fps 24
    python generate_video.py "character jumping" --base-image outputs/knight_cropped.png --output-dir ./video_outputs

The workflow uses HunyuanVideo 1.5 I2V 480p (GGUF Q4 quantized) which fits
on 10GB VRAM. See docs/comfyui-setup.md for model installation.
"""

import argparse
import io
import json
import logging
import os
import subprocess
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
DEFAULT_WORKFLOW = "hunyuanvideo_i2v"

# Prompt templates for motion descriptions
MOTION_TEMPLATES = {
    "walk": "character walking forward, smooth motion, steady pace, pixel art style",
    "idle": "character standing still, slight breathing animation, pixel art style",
    "attack": "character swinging weapon, dynamic attack motion, fast movement, pixel art style",
    "jump": "character jumping upward, arc trajectory, pixel art style",
    "custom": None,  # Use user prompt as-is
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Workflow loading
# ---------------------------------------------------------------------------

def load_workflow(name):
    """Load a workflow by name, return (workflow_dict, meta_dict)."""
    path = os.path.join(WORKFLOWS_DIR, f"{name}.json")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Workflow '{name}' not found at {path}")

    with open(path) as f:
        data = json.load(f)

    meta = data.pop("_meta", {})
    for key in ("name", "prompt_node", "seed_node"):
        if key not in meta:
            raise ValueError(f"Workflow '{name}' missing '{key}' in _meta")

    log.info("Loaded workflow '%s': %s", name, meta.get("description", "<no description>"))
    return data, meta


# ---------------------------------------------------------------------------
# ComfyUI helpers
# ---------------------------------------------------------------------------

def queue_prompt(client_id, prompt_workflow):
    """POST the workflow to ComfyUI and return the queue response dict."""
    url = f"http://{COMFYUI_SERVER_ADDRESS}/prompt"
    payload = {"prompt": prompt_workflow, "client_id": client_id}
    data = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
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


def extract_all_images_from_history(history, prompt_id):
    """Extract all image outputs from a completed prompt.

    Returns list of (filename, subfolder, type_) tuples.
    For video generation, SaveImage outputs one file per frame.
    """
    entry = history.get(prompt_id)
    if entry is None:
        return []

    images = []
    outputs = entry.get("outputs", {})
    for node_id, node_out in outputs.items():
        if "images" in node_out and node_out["images"]:
            for img in node_out["images"]:
                images.append((
                    img.get("filename"),
                    img.get("subfolder"),
                    img.get("type", "output"),
                ))

    return images


def wait_for_completion(ws, client_id, prompt_id, timeout=1800):
    """Block until ComfyUI finishes. HunyuanVideo is slow — default 30min timeout.

    Returns list of (filename, subfolder, type_) tuples.
    """
    log.info("Waiting for prompt_id=%s (timeout %ds)", prompt_id, timeout)

    ws.settimeout(10.0)
    start = time.monotonic()

    def finished():
        """Return the frames if the server has recorded them, else None.

        ComfyUI pushes a `status` message the moment the socket opens, and its
        queue is empty until our prompt lands in it -- so `queue_remaining == 0`
        fires immediately, long before the work is done. Every exit path must
        therefore confirm the history actually holds output instead of trusting
        the event, or the caller sees "No frames found".
        """
        try:
            history = get_history(client_id, prompt_id)
        except Exception as exc:  # server may be mid-write; retry next loop
            log.debug("history poll failed: %s", exc)
            return None
        frames = extract_all_images_from_history(history, prompt_id)
        return frames or None

    while True:
        if time.monotonic() - start > timeout:
            raise TimeoutError(f"Timed out waiting for ComfyUI after {timeout}s")

        try:
            out = ws.recv()
        except websocket.WebSocketTimeoutException:
            log.debug("WS timeout, polling history")
            frames = finished()
            if frames:
                return frames
            continue
        except Exception:
            continue

        if not isinstance(out, str):
            continue

        message = json.loads(out)
        msg_type = message.get("type", "")

        if msg_type == "execution_error":
            data = message.get("data", {})
            raise RuntimeError(
                "ComfyUI error in node %s (%s): %s"
                % (data.get("node_id"), data.get("node_type"), data.get("message"))
            )

        if msg_type == "executing":
            data = message.get("data", {})
            if data.get("node") is None and data.get("prompt_id") == prompt_id:
                log.info("Execution finished for %s", prompt_id)
                time.sleep(1)
                frames = finished()
                if frames:
                    return frames

        if msg_type == "status":
            remaining = (message.get("data", {})
                               .get("status", {})
                               .get("exec_info", {})
                               .get("queue_remaining", -1))
            if remaining == 0:
                time.sleep(2)
                frames = finished()
                if frames:
                    return frames


def upload_image_to_comfyui(image_path, client_id):
    """Upload an image to ComfyUI's input directory.

    LoadImage's `image` input is a filename in the server's input dir, not the
    image bytes -- handing it base64 fails validation with "Invalid image file".
    Returns the filename ComfyUI stored it under.
    """
    filename = os.path.basename(image_path)
    with open(image_path, "rb") as f:
        image_data = f.read()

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
    with urllib.request.urlopen(req, timeout=60) as resp:
        result = json.loads(resp.read().decode("utf-8"))
    name = result.get("name", filename)
    log.info("Uploaded %s -> %s", filename, name)
    return name


def download_image(filename, subfolder, type_):
    """Download an image from ComfyUI and return its bytes."""
    params = {"filename": filename, "type": type_ or "output"}
    if subfolder:
        params["subfolder"] = subfolder
    query = "&".join(f"{k}={urllib.request.quote(v)}" for k, v in params.items())
    url = f"http://{COMFYUI_SERVER_ADDRESS}/view?{query}"
    log.info("Downloading %s", url)
    with urllib.request.urlopen(url, timeout=60) as resp:
        return resp.read()


# ---------------------------------------------------------------------------
# Post-processing (shared with generate_asset.py patterns)
# ---------------------------------------------------------------------------

def crop_to_subject(image_bytes, padding_pct=0.05):
    """Crop image to the bounding box of non-background content."""
    img = Image.open(io.BytesIO(image_bytes))
    if img.mode == "RGBA":
        img = img.convert("RGB")
    elif img.mode not in ("RGB",):
        img = img.convert("RGB")

    import numpy as np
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

    cropped = img.crop((x0, y0, x1, y1))
    buf = io.BytesIO()
    cropped.save(buf, format="PNG")
    return buf.getvalue()


def resize_image(image_bytes, target_width, target_height, palette_colors=32):
    """Resize and quantize for crisp pixel-art output."""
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


def assemble_spritesheet(frame_paths, horizontal=True):
    """Assemble frames into a spritesheet.

    Args:
        frame_paths: List of paths to frame PNGs (sorted).
        horizontal: If True, arrange frames horizontally. Otherwise vertically.

    Returns:
        Path to saved spritesheet PNG.
    """
    images = [Image.open(p) for p in frame_paths]
    if not images:
        raise ValueError("No frames to assemble")

    w, h = images[0].size

    if horizontal:
        total_w = w * len(images)
        sheet = Image.new("RGBA", (total_w, h))
        for i, img in enumerate(images):
            sheet.paste(img.resize((w, h), Image.NEAREST), (i * w, 0))
    else:
        total_h = h * len(images)
        sheet = Image.new("RGBA", (w, total_h))
        for i, img in enumerate(images):
            sheet.paste(img.resize((w, h), Image.NEAREST), (0, i * h))

    return sheet


# ---------------------------------------------------------------------------
# Main generation
# ---------------------------------------------------------------------------

def generate_video(base_image_path, motion_prompt, output_dir=None,
                   seed=None, frames=49, fps=24, steps=20, cfg=7.0,
                   workflow_name=DEFAULT_WORKFLOW, motion_template="custom"):
    """Generate a short video clip from a base image + motion prompt.

    Args:
        base_image_path: Path to the base character image.
        motion_prompt: Description of the desired motion.
        output_dir: Where to save frames. Defaults to ./outputs.
        seed: Optional fixed seed.
        frames: Number of frames to generate (default 49 = ~2s at 24fps).
        fps: Frames per second (default 24).
        steps: Sampling steps (default 20).
        cfg: CFG guidance scale (default 7.0).
        workflow_name: Workflow to use.
        motion_template: Pre-defined motion template name, or "custom".

    Returns:
        List of paths to all saved frame files.
    """
    output_dir = output_dir or OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.isfile(base_image_path):
        raise FileNotFoundError(f"Base image not found: {base_image_path}")

    # Load workflow
    workflow, meta = load_workflow(workflow_name)

    # Build motion prompt from template
    if motion_template != "custom" and motion_template in MOTION_TEMPLATES:
        full_prompt = MOTION_TEMPLATES[motion_template]
        if motion_prompt:
            full_prompt = f"{motion_prompt}, {full_prompt}"
    else:
        full_prompt = motion_prompt or "smooth motion, pixel art style"

    log.info("Motion prompt: %r", full_prompt)

    # Inject prompt into workflow
    prompt_node = meta["prompt_node"]
    workflow[prompt_node]["inputs"]["text"] = full_prompt

    # Inject negative prompt
    negative_node = meta.get("negative_prompt_node")
    if negative_node:
        workflow[negative_node]["inputs"]["text"] = (
            "worst quality, low quality, blurry, distorted, deformed, ugly, "
            "extra limbs, bad anatomy, watermark, text, signature, jittery, flickering"
        )

    # Set seed
    seed_node = meta["seed_node"]
    seed_field = meta.get("seed_field", "seed")
    if seed is not None:
        workflow[seed_node]["inputs"][seed_field] = seed
    else:
        workflow[seed_node]["inputs"][seed_field] = int.from_bytes(os.urandom(4), "big")
    log.info("Seed: %s", workflow[seed_node]["inputs"][seed_field])

    # Set sampling parameters
    workflow[seed_node]["inputs"]["steps"] = steps
    workflow[seed_node]["inputs"]["cfg"] = cfg

    # Set frame count
    frame_node = meta.get("frame_node")
    if frame_node:
        workflow[frame_node]["inputs"]["length"] = frames
        log.info("Frames: %d (%.1fs at %dfps)", frames, frames / fps, fps)

    # Connect to ComfyUI
    client_id = str(uuid.uuid4())

    # Set base image — ComfyUI wants a file it already holds, so upload it and
    # reference the returned name.
    image_node = meta.get("image_node")
    if image_node:
        workflow[image_node]["inputs"]["image"] = upload_image_to_comfyui(
            base_image_path, client_id
        )
        log.info("Base image: %s", base_image_path)

    ws_url = f"ws://{COMFYUI_SERVER_ADDRESS}/ws?client_id={client_id}"
    log.info("Connecting to %s", ws_url)
    ws = websocket.WebSocket()
    ws.connect(ws_url)

    try:
        # Queue and wait
        info = queue_prompt(client_id, workflow)
        prompt_id = info["prompt_id"]

        images = wait_for_completion(ws, client_id, prompt_id)
        if not images:
            raise RuntimeError("No frames found in ComfyUI output")

        log.info("ComfyUI produced %d frames", len(images))

        # Create output subdirectory
        ts = time.strftime("%Y%m%d_%H%M%S")
        safe_name = motion_prompt.replace(" ", "_").replace(",", "_")[:40]
        run_dir = os.path.join(output_dir, f"{ts}_{safe_name}")
        os.makedirs(run_dir, exist_ok=True)

        frames_dir = os.path.join(run_dir, "frames")
        os.makedirs(frames_dir, exist_ok=True)

        # Download and save each frame
        frame_paths = []
        for i, (filename, subfolder, type_) in enumerate(images):
            frame_bytes = download_image(filename, subfolder, type_)
            frame_name = f"frame_{i:03d}.png"
            frame_path = os.path.join(frames_dir, frame_name)
            with open(frame_path, "wb") as f:
                f.write(frame_bytes)
            frame_paths.append(frame_path)
            log.info("Saved frame %d/%d: %s", i + 1, len(images), frame_path)

        # Crop each frame to subject
        cropped_dir = os.path.join(run_dir, "frames_cropped")
        os.makedirs(cropped_dir, exist_ok=True)
        cropped_paths = []
        for i, frame_path in enumerate(frame_paths):
            with open(frame_path, "rb") as f:
                frame_bytes = f.read()
            cropped_bytes = crop_to_subject(frame_bytes)
            cropped_name = f"frame_{i:03d}.png"
            cropped_path = os.path.join(cropped_dir, cropped_name)
            with open(cropped_path, "wb") as f:
                f.write(cropped_bytes)
            cropped_paths.append(cropped_path)

        # Assemble spritesheet from cropped frames
        sheet = assemble_spritesheet(cropped_paths, horizontal=True)
        sheet_name = f"spritesheet_{sheet.width}x{sheet.height}.png"
        sheet_path = os.path.join(run_dir, sheet_name)
        sheet.save(sheet_path)
        log.info("Spritesheet: %s (%dx%d, %d frames)", sheet_path, sheet.width, sheet.height, len(cropped_paths))

        # Generate resized spritesheets at common sizes
        sizes = [(16, 16), (32, 32), (32, 64), (64, 64)]
        for w, h in sizes:
            resized_frames = []
            for i, path in enumerate(cropped_paths):
                with open(path, "rb") as f:
                    fb = f.read()
                resized = resize_image(fb, w, h)
                out_name = f"frame_{i:03d}_{w}x{h}.png"
                out_path = os.path.join(run_dir, f"frames_{w}x{h}", out_name)
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                with open(out_path, "wb") as f:
                    f.write(resized)
                resized_frames.append(out_path)

            sheet = assemble_spritesheet(resized_frames, horizontal=True)
            sheet_name = f"spritesheet_{w}x{h}.png"
            sheet_path = os.path.join(run_dir, sheet_name)
            sheet.save(sheet_path)
            log.info("Spritesheet %dx%d: %s", w, h, sheet_path)

        # Write metadata
        metadata = {
            "prompt": full_prompt,
            "base_image": os.path.abspath(base_image_path),
            "seed": workflow[seed_node]["inputs"][seed_field],
            "frames": len(frame_paths),
            "fps": fps,
            "duration_seconds": len(frame_paths) / fps,
            "steps": steps,
            "cfg": cfg,
            "workflow": workflow_name,
            "timestamp": ts,
        }
        meta_path = os.path.join(run_dir, "metadata.json")
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=2)

        all_paths = frame_paths + cropped_paths + [sheet_path, meta_path]
        return all_paths

    finally:
        ws.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate animation clips via HunyuanVideo image-to-video.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "\nMotion templates (use --template instead of custom prompt):\n"
            + "\n".join(f"  {k:<10s} {v}" for k, v in MOTION_TEMPLATES.items() if v)
            + "\n\nExamples:\n"
            "  python generate_video.py 'walking right' --base-image outputs/knight_cropped.png\n"
            "  python generate_video.py '' --base-image outputs/knight_cropped.png --template walk\n"
            "  python generate_video.py 'sword attack' --base-image outputs/knight_cropped.png --frames 25 --fps 12\n"
        )
    )
    parser.add_argument("prompt", nargs="?", default="",
                        help="Motion description (e.g. 'character swinging sword')")
    parser.add_argument("--base-image", required=True,
                        help="Path to base character image")
    parser.add_argument("-o", "--output-dir", default=OUTPUT_DIR,
                        help="Output directory (default: %(default)s)")
    parser.add_argument("-s", "--seed", type=int, default=None,
                        help="Fixed seed for reproducibility")
    parser.add_argument("--frames", type=int, default=49,
                        help="Number of frames (default: %(default)s, ~2s at 24fps)")
    parser.add_argument("--fps", type=int, default=24,
                        help="Frames per second (default: %(default)s)")
    parser.add_argument("--steps", type=int, default=20,
                        help="Sampling steps (default: %(default)s)")
    parser.add_argument("--cfg", type=float, default=7.0,
                        help="CFG guidance scale (default: %(default)s)")
    parser.add_argument("-w", "--workflow", default=DEFAULT_WORKFLOW,
                        help=f"Workflow to use (default: %(default)s)")
    parser.add_argument("--template", choices=list(MOTION_TEMPLATES.keys()), default="custom",
                        help="Pre-defined motion template (default: %(default)s)")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Enable debug logging")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    try:
        paths = generate_video(
            args.base_image, args.prompt, args.output_dir,
            seed=args.seed, frames=args.frames, fps=args.fps,
            steps=args.steps, cfg=args.cfg,
            workflow_name=args.workflow,
            motion_template=args.template,
        )
        print(f"\nOK: Generated {len(paths)} files")
    except Exception as e:
        log.error("Failed: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
