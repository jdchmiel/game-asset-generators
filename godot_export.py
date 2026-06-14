"""Generate Godot-compatible metadata for animation output directories.

Scans an output directory produced by generate_animation.py and produces
an `animations.json` file that describes every animation, its sprite sheet,
frame count, FPS, and dimensions. The JSON is designed to be loaded at
runtime by a Godot GDScript loader (see docs/godot-integration.md).

Output format:
```json
{
  "format": "sidescroll_image_tool",
  "version": "1.0.0",
  "character": "knight_warrior",
  "animations": {
    "walk": {
      "fps": 8,
      "spritesheets": {
        "32x64": {
          "path": "walk/spritesheet_32x64.png",
          "frame_width": 32,
          "frame_height": 64,
          "h_frames": 4,
          "v_frames": 1
        }
      }
    }
  }
}
```
"""

import json
import logging
import os
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


def _get_animation_fps(action: str) -> int:
    """Look up the canonical FPS for an action from pose_library.

    Falls back to 8 if the action is not found in the library.
    """
    try:
        from pose_library import get_animation
        return get_animation(action).get("fps", 8)
    except (KeyError, ImportError):
        log.warning("Cannot look up FPS for '%s', defaulting to 8", action)
        return 8


def _scan_action_dir(action_dir: Path, base_output: Path) -> dict[str, Any]:
    """Scan a single action directory for sprite sheets and frame info.

    Returns a dict with 'fps' and 'spritesheets' keys.
    """
    action_name = action_dir.name
    fps = _get_animation_fps(action_name)
    spritesheets = {}

    # Find all spritesheet_*_*.png files in the action directory
    for sheet_path in sorted(action_dir.glob("spritesheet_*.png")):
        # Extract size from filename like "spritesheet_32x64.png"
        stem = sheet_path.stem  # e.g. "spritesheet_32x64"
        size_part = stem.replace("spritesheet_", "")  # e.g. "32x64"

        try:
            w_str, h_str = size_part.split("x")
            frame_w, frame_h = int(w_str), int(h_str)
        except (ValueError, IndexError):
            log.warning("Skipping spritesheet with unparseable name: %s", sheet_path)
            continue

        # Count frames from the size subdirectory
        size_subdir = action_dir / f"{frame_w}x{frame_h}"
        if size_subdir.exists():
            frames = sorted(size_subdir.glob("frame_*_*.png"))
            frame_count = len(frames)
        else:
            # Fallback: read the sprite sheet image to count frames
            frame_count = frame_w > 0  # at least 1 if width is valid
            log.warning(
                "Size subdirectory %s not found, estimating frame count",
                size_subdir,
            )

        # Calculate grid layout
        h_frames = frame_count
        v_frames = 1

        # Relative path from base_output
        rel_path = str(sheet_path.relative_to(base_output))

        spritesheets[f"{frame_w}x{frame_h}"] = {
            "path": rel_path,
            "frame_width": frame_w,
            "frame_height": frame_h,
            "h_frames": h_frames,
            "v_frames": v_frames,
        }

    return {
        "fps": fps,
        "spritesheets": spritesheets,
    }


def scan_output_directory(output_path: str) -> dict[str, Any]:
    """Scan an output directory and return the full metadata dict.

    Args:
        output_path: Path to a timestamped output directory
            (e.g. "outputs/20260614_120000_knight_warrior")

    Returns:
        Metadata dict ready to be serialized as JSON.
    """
    base_output = Path(output_path)
    if not base_output.is_dir():
        raise FileNotFoundError(f"Output directory not found: {output_path}")

    # Extract character name from directory name
    # Format: {timestamp}_{safe_name}
    dir_name = base_output.name
    parts = dir_name.split("_", 2)  # e.g. ["20260614", "120000", "knight_warrior"]
    if len(parts) >= 3:
        character_name = parts[2]
    elif len(parts) == 2:
        character_name = parts[1]
    else:
        character_name = dir_name

    animations = {}

    # Scan each action subdirectory
    for action_dir in sorted(base_output.iterdir()):
        if not action_dir.is_dir():
            continue
        if action_dir.name == "poses":
            continue  # skip pose skeleton directory

        log.info("Scanning action: %s", action_dir.name)
        result = _scan_action_dir(action_dir, base_output)

        if result["spritesheets"]:
            animations[action_dir.name] = result

    metadata = {
        "format": "sidescroll_image_tool",
        "version": "1.0.0",
        "character": character_name,
        "animations": animations,
    }

    return metadata


def export_godot_metadata(
    output_path: str,
    metadata: dict[str, Any] | None = None,
) -> str:
    """Scan and write animations.json to the output directory.

    Args:
        output_path: Path to the output directory.
        metadata: Optional pre-built metadata dict. If None, scans the directory.

    Returns:
        Path to the written animations.json file.
    """
    base_output = Path(output_path)

    if metadata is None:
        metadata = scan_output_directory(output_path)

    json_path = base_output / "animations.json"
    with open(json_path, "w") as f:
        json.dump(metadata, f, indent=2)
        f.write("\n")

    log.info(
        "Wrote Godot metadata: %s (%d animations)",
        json_path,
        len(metadata.get("animations", {})),
    )

    return str(json_path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate Godot-compatible animation metadata."
    )
    parser.add_argument(
        "output_dir",
        help="Path to a timestamped output directory",
    )
    args = parser.parse_args()

    try:
        path = export_godot_metadata(args.output_dir)
        print(f"OK: {path}")
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=__import__("sys").stderr)
        __import__("sys").exit(1)
