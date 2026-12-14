#!/usr/bin/env python3
"""Validate the workflows/ JSON files against a live ComfyUI server's node schema.

ComfyUI's API is unforgiving and fails at *generation* time, so a typo in a
class_type or an input name sits dormant until someone runs the workflow. This
script checks every node offline against the server's own view of itself:

  * class_type is actually registered (names are case-sensitive: UnetLoaderGGUF,
    not UNetLoaderGGUF; the comfyui_controlnet_aux key is DWPreprocessor, not
    the Python class name DWPose_Preprocessor)
  * every input name the node sends is one the node accepts
  * enum-valued inputs hold one of the allowed strings
  * INT/FLOAT/BOOLEAN inputs hold a value of the right type inside min/max
  * required inputs are present

Usage:
    ./scripts/validate_workflows.py                       # live server
    ./scripts/validate_workflows.py --address host:port
    ./scripts/validate_workflows.py --object-info dump.json
    ./scripts/validate_workflows.py --workflows-dir workflows

Exit status is 0 when every workflow validates, 1 otherwise.

Inputs the CLI fills in at runtime (an empty LoadImage `image`, a latent size)
are reported as placeholders, not errors.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

# Inputs the CLI scripts overwrite before queueing a workflow. A missing or
# empty value here is expected in the committed file.
RUNTIME_PLACEHOLDERS = {
    ("LoadImage", "image"),
}


def load_object_info(address: str | None, dump: Path | None) -> dict:
    if dump:
        return json.loads(dump.read_text())
    address = address or "192.168.1.151:8188"
    url = f"http://{address}/object_info"
    print(f"Fetching {url}")
    with urllib.request.urlopen(url, timeout=120) as resp:
        return json.load(resp)


def is_link(value) -> bool:
    """A wire reference from another node's output port."""
    return (
        isinstance(value, list)
        and len(value) == 2
        and isinstance(value[0], (int, str))
        and isinstance(value[1], int)
    )


def check_number(node_id, ctype, key, val, spec, kind):
    """Return a problem string if val isn't a `kind` number inside spec's range."""
    opts = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
    lo, hi = opts.get("min"), opts.get("max")
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return f"node {node_id} ({ctype}): {key}={val!r} is not a number"
    if lo is not None and val < lo:
        return f"node {node_id} ({ctype}): {key}={val} below min {lo}"
    if hi is not None and val > hi:
        return f"node {node_id} ({ctype}): {key}={val} above max {hi}"
    return None


def validate_workflow(path: Path, obj: dict) -> tuple[int, int]:
    """Return (problems, placeholders) for one workflow file."""
    wf = json.loads(path.read_text())
    if not isinstance(wf, dict):
        return 0, 0  # not an API-format workflow (e.g. a UI export)
    print(f"\n=== {path.name} ===")
    problems = placeholders = 0
    for node_id, node in wf.items():
        if not isinstance(node, dict) or "class_type" not in node:
            continue  # _meta and other non-node blocks
        ctype = node["class_type"]
        if ctype not in obj:
            print(f"  node {node_id}: UNKNOWN class_type {ctype!r}")
            problems += 1
            continue
        schema = obj[ctype].get("input", {}) or {}
        required = schema.get("required", {}) or {}
        optional = schema.get("optional", {}) or {}
        inputs = node.get("inputs") or {}

        for key, val in inputs.items():
            if key not in required and key not in optional:
                print(f"  node {node_id} ({ctype}): input {key!r} not accepted by node")
                problems += 1
                continue
            if is_link(val):
                continue
            if (ctype, key) in RUNTIME_PLACEHOLDERS and val in ("", "url", None):
                placeholders += 1
                continue
            spec = required.get(key) or optional.get(key)
            if not isinstance(spec, list) or not spec:
                continue
            allowed = spec[0]
            if isinstance(allowed, list) and all(isinstance(a, str) for a in allowed):
                if val not in allowed:
                    print(f"  node {node_id} ({ctype}): {key}={val!r} not in {allowed}")
                    problems += 1
            elif allowed == "INT":
                if err := check_number(node_id, ctype, key, val, spec, "INT"):
                    print(f"  {err}")
                    problems += 1
            elif allowed == "FLOAT":
                if err := check_number(node_id, ctype, key, val, spec, "FLOAT"):
                    print(f"  {err}")
                    problems += 1
            elif allowed == "BOOLEAN" and not isinstance(val, bool):
                print(f"  node {node_id} ({ctype}): {key}={val!r} is not a boolean")
                problems += 1

        # Every input under `required` must be sent, even the ones with a UI
        # `default` -- that default only fills the web UI's widget, and the API
        # still rejects the prompt with `required_input_missing`. Multiline text
        # inputs are the exception: ComfyUI fills those from `multiline_default`.
        for key, spec in required.items():
            if key in inputs:
                continue
            opts = spec[1] if isinstance(spec, list) and len(spec) > 1 else None
            if isinstance(opts, dict) and (opts.get("multiline") or opts.get("multiline_default")):
                continue
            if (ctype, key) in RUNTIME_PLACEHOLDERS:
                placeholders += 1
                continue
            print(f"  node {node_id} ({ctype}): missing required input {key!r}")
            problems += 1

    if problems == 0:
        note = f" (plus {placeholders} runtime placeholder(s))" if placeholders else ""
        print(f"  OK{note}")
    return problems, placeholders


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--address", help="ComfyUI host:port (default $COMFYUI_ADDRESS or 192.168.1.151:8188)")
    ap.add_argument("--object-info", type=Path, help="use a saved /object_info JSON dump instead of the server")
    ap.add_argument("--workflows-dir", type=Path, default=Path(__file__).resolve().parent.parent / "workflows")
    args = ap.parse_args()

    import os

    obj = load_object_info(args.address or os.environ.get("COMFYUI_ADDRESS"), args.object_info)
    print(f"Server exposes {len(obj)} node classes")

    total = 0
    for path in sorted(args.workflows_dir.glob("*.json")):
        total += validate_workflow(path, obj)[0]

    print(f"\nTotal problems: {total}")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
