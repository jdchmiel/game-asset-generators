#!/usr/bin/env python3
"""Generate a game sprite via ComfyUI and save it to a local output directory.

Usage as a CLI tool (agent invokes this in a shell):
    python generate_asset.py "pixel art medieval sword"
    python generate_asset.py "dirt texture tile" --output-dir ./assets

Usage as a library:
    from generate_asset import generate_asset
    path = generate_asset("pixel art medieval sword")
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
WORKFLOW_FILE = os.path.join(os.path.dirname(__file__), "workflow_api.json")
OUTPUT_DIR = "./outputs"
PROMPT_NODE_ID = "6"          # CLIPTextEncode (positive) node in the workflow
SEED_NODE_ID = "3"            # KSampler node (to randomize seed)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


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


def resize_image(image_bytes, target_width, target_height):
    """Resize image_bytes to (target_width, target_height) using NEAREST neighbor.

    NEAREST preserves the sharp pixel-art look without blurring.
    Returns the resized image as PNG bytes.
    """
    img = Image.open(io.BytesIO(image_bytes))
    if img.mode == "RGBA":
        # Composite onto white background before resizing
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        img = bg
    elif img.mode not in ("RGB", "L"):
        img = img.convert("RGB")

    original_size = img.size
    resized = img.resize((target_width, target_height), Image.NEAREST)
    log.info("Resized %s → %dx%d", original_size, target_width, target_height)

    buf = io.BytesIO()
    resized.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def generate_asset(prompt, output_dir=None, seed=None, resolution=None):
    """Generate a sprite via ComfyUI and save it to disk.

    Args:
        prompt: The asset description (e.g. "pixel art medieval sword").
        output_dir: Where to save the image. Defaults to OUTPUT_DIR.
        seed: Optional fixed seed for reproducibility. None = randomize.
        resolution: (width, height) tuple to resize the output image.
                     Uses NEAREST-neighbor scaling for crisp pixel art.

    Returns:
        Path to the saved image file.
    """
    output_dir = output_dir or OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    # Load workflow
    log.info("Loading workflow from %s", WORKFLOW_FILE)
    with open(WORKFLOW_FILE) as f:
        workflow = json.load(f)

    # Inject prompt into the positive CLIP node
    full_prompt = f"pixel art, {prompt}, retro game sprite, isolated background"
    workflow[PROMPT_NODE_ID]["inputs"]["text"] = full_prompt
    log.info("Positive prompt: %r", full_prompt)

    # Optionally set a fixed seed, or randomize
    sampler = workflow.get(SEED_NODE_ID, {})
    if seed is not None:
        sampler["inputs"]["seed"] = seed
    else:
        sampler["inputs"]["seed"] = int.from_bytes(os.urandom(4), "big")
    log.info("Seed: %s", sampler["inputs"]["seed"])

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

        # Download
        image_bytes = download_image(filename, subfolder, type_)

        # Optional post-process resize
        if resolution:
            image_bytes = resize_image(image_bytes, *resolution)

        # Save locally
        ts = time.strftime("%Y%m%d_%H%M%S")
        safe_prompt = prompt.replace(" ", "_")[:40]
        out_name = f"{ts}_{safe_prompt}.png"
        out_path = os.path.join(output_dir, out_name)
        with open(out_path, "wb") as f:
            f.write(image_bytes)

        log.info("Saved %s  (%d bytes)", out_path, len(image_bytes))
        return out_path

    finally:
        ws.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate a game sprite via ComfyUI.",
    )
    parser.add_argument("prompt", help="Asset description, e.g. 'pixel art sword'")
    parser.add_argument("-o", "--output-dir", default=OUTPUT_DIR,
                        help="Output directory (default: %(default)s)")
    parser.add_argument("-s", "--seed", type=int, default=None,
                        help="Fixed seed for reproducibility")
    parser.add_argument("-r", "--resolution", type=str, default=None,
                        metavar="WxH",
                        help="Resize output to WxH (e.g. 64x64, 256x128). "
                             "Uses nearest-neighbor scaling for crisp pixels.")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Enable debug logging")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    try:
        # Parse resolution
        resolution = None
        if args.resolution:
            if "x" not in args.resolution:
                print("Error: resolution must be in WxH format (e.g. 64x64)",
                      file=sys.stderr)
                sys.exit(1)
            w, h = args.resolution.split("x")
            resolution = (int(w), int(h))

        path = generate_asset(args.prompt, args.output_dir, args.seed, resolution)
        print(f"OK: {path}")
    except Exception as e:
        log.error("Failed: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
