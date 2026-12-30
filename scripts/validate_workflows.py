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
            # An EMPTY list is not an enum with no legal values, it is a dynamic
            # combo that ComfyUI fills at runtime from a model folder (Hy3DModelLoader's
            # `model`, for one). Validating against the empty snapshot would call
            # every real filename invalid, so only a non-empty list is an enum.
            if isinstance(allowed, list) and allowed and all(isinstance(a, str) for a in allowed):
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


def workflow_address(path: Path, default_addr: str) -> str | None:
    """The server a workflow's nodes must exist on, from its `_meta`.

    Not every workflow runs on one server: the image-to-3D graph needs the
    comfyui:3d image, and its nodes are simply absent from the main server.
    Validating that file against the wrong server would report every Hy3D node
    as an unknown class_type -- a false alarm that trains everyone to ignore
    this script. A workflow that names no server belongs to the default one.

    `_meta.port` is preferred over `_meta.address` because it keeps the *host*
    from COMFYUI_ADDRESS: off the home LAN that host is localhost through
    scripts/comfyui_tunnel.sh, and a baked-in 192.168.1.151 is unroutable there.
    `_meta.address` stays available for a genuinely different machine.
    """
    try:
        meta = json.loads(path.read_text()).get("_meta")
    except (OSError, ValueError):
        return None
    if not isinstance(meta, dict):
        return None
    if meta.get("address"):
        return str(meta["address"])
    if meta.get("port"):
        return f"{default_addr.rsplit(':', 1)[0]}:{meta['port']}"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--address", help="ComfyUI host:port (default $COMFYUI_ADDRESS or 192.168.1.151:8188)")
    ap.add_argument("--object-info", type=Path, help="use a saved /object_info JSON dump instead of the server")
    ap.add_argument("--workflows-dir", type=Path, default=Path(__file__).resolve().parent.parent / "workflows")
    args = ap.parse_args()

    import os

    default_addr = args.address or os.environ.get("COMFYUI_ADDRESS") or "192.168.1.151:8188"
    try:
        obj = load_object_info(default_addr, args.object_info)
    except OSError as e:
        # The default server being down is not fatal: this repo runs two GPU
        # containers that cannot both be up (10 GB VRAM), so validating the mesh
        # workflow routinely means the image server at :8188 is stopped. Report it
        # and keep going -- every workflow that needs this address is counted as a
        # problem below, so the exit code still says "not validated".
        obj = None
        print(f"UNREACHABLE: default server {default_addr} ({e}) -- workflows that "
              f"use it cannot be validated")
    else:
        print(f"Server exposes {len(obj)} node classes")

    cache: dict[str, dict | None] = {default_addr: obj}
    total = 0
    for path in sorted(args.workflows_dir.glob("*.json")):
        addr = workflow_address(path, default_addr)
        if args.object_info and addr and addr != default_addr:
            # A dump describes exactly one server, so a second server's nodes
            # cannot be checked from it. Say so loudly rather than passing.
            print(f"\n=== {path.name} ===\n  SKIPPED: needs server {addr}, "
                  f"--object-info describes only {default_addr}")
            total += 1
            continue
        if addr and addr not in cache:
            try:
                cache[addr] = load_object_info(addr, None)
                print(f"  (that server exposes {len(cache[addr])} node classes)")
            except OSError as e:
                print(f"  UNREACHABLE: {addr} ({e}) -- cannot validate {path.name}")
                cache[addr] = None
        target = cache.get(addr) if addr else obj
        if target is None:
            total += 1
            continue
        total += validate_workflow(path, target)[0]

    print(f"\nTotal problems: {total}")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
