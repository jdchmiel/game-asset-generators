#!/usr/bin/env python3
"""Measure whether a texture actually tiles, on each axis.

A texture tiles on an axis when joining its two opposite edges is no more
noticeable than the texture's own internal detail. Two independent tests run
per axis and an axis must pass both:

  seam vs internal jumps
      The wrap seam (last line against first line) is compared against the
      distribution of line-to-line jumps inside the image. In a real tile the
      seam is just another internal jump, so it disappears in a tiled field.
      This is the objective version of "looks continuous when tiled 4x4".

  edge vs interior baseline
      Mean absolute difference between opposite edges, scored against the mean
      absolute difference between interior lines half an image apart, as a
      ratio.

Both are relative to the image itself because a busy texture differs a lot
everywhere, so a raw edge number means nothing on its own.

Usage:
    ./scripts/check_tiling.py outputs/*_original.png
    ./scripts/check_tiling.py path/to/dir
    ./scripts/check_tiling.py --preview /tmp/previews texture.png

Exit status is 0 if every texture passes on both axes, 1 otherwise, so this can
gate a batch.

Measure the _original output *and* the size you intend to ship. A small preset
is a downsample: at 16x16 a 768px source is averaged over 48px blocks, so
opposite edge blocks simply become different content and a cleanly tiling
source can still fail. That is the downsample, not the seam. The converse also
bites -- a source can pass every axis at full resolution and still fail at the
128px a game loads -- so a full-resolution pass is not permission to ship.

The ratio test is skipped (printed as "flat") on an axis whose interior
baseline is below --min-baseline, because dividing by a near-zero baseline
reports a large ratio for a seam that is not visible. Derived normal maps are
the common case: they hover near (128,128,255) everywhere.
"""

import argparse
import math
import os
import sys

import numpy as np
from PIL import Image


def line_jumps(arr, axis):
    """Wrap seam and internal adjacent-line jumps along one axis.

    axis 1 compares vertical lines (tiling horizontally joins last column to
    first); axis 0 compares horizontal lines.
    """
    if axis == 1:
        seam = np.abs(arr[:, -1] - arr[:, 0]).mean()
        jumps = np.abs(arr[:, 1:] - arr[:, :-1]).mean(axis=(0, 2))
    else:
        seam = np.abs(arr[-1] - arr[0]).mean()
        jumps = np.abs(arr[1:] - arr[:-1]).mean(axis=(1, 2))
    return float(seam), jumps


def baseline_diff(arr, axis, strip):
    """Return (edge, baseline) mean absolute differences for one axis.

    Averaging a strip rather than a single row keeps a 1px artifact from
    dominating, which matters for nearest-neighbour pixel art.
    """
    n = arr.shape[0] if axis == 0 else arr.shape[1]
    strip = max(1, min(strip, n // 4))
    if axis == 0:
        edge = np.abs(arr[:strip] - arr[n - strip:]).mean()
    else:
        edge = np.abs(arr[:, :strip] - arr[:, n - strip:]).mean()

    offset = max(1, n // 2)
    if axis == 0:
        base = np.abs(arr[:n - offset] - arr[offset:]).mean()
    else:
        base = np.abs(arr[:, :n - offset] - arr[:, offset:]).mean()
    return float(edge), float(base)


def measure(path, strip=2, seam_p=90.0, seam_med=1.5, max_ratio=0.75,
            min_baseline=8.0):
    """Measure both axes of one image. Returns a dict, or None if unreadable."""
    try:
        img = Image.open(path)
        if img.mode != "RGB":
            img = img.convert("RGB")
    except Exception as e:
        print(f"{path}: cannot open ({e})")
        return None

    arr = np.asarray(img, dtype=np.float32)
    if arr.shape[0] < 16 or arr.shape[1] < 16:
        print(f"{path}: {arr.shape[1]}x{arr.shape[0]} too small to measure")
        return None

    out = {"path": path, "size": (arr.shape[1], arr.shape[0])}
    for name, axis in (("x", 1), ("y", 0)):
        seam, jumps = line_jumps(arr, axis)
        p50 = float(np.percentile(jumps, 50))
        p90 = float(np.percentile(jumps, seam_p))
        # The seam must be an ordinary internal jump. The median-based floor
        # keeps a very uniform texture (tiny p90) from failing on a seam that
        # is still visually flat.
        limit = max(p90, seam_med * p50)
        edge, base = baseline_diff(arr, axis, strip)
        # The ratio compares the seam against how much the texture varies at all.
        # When it barely varies the divisor approaches zero and the ratio stops
        # meaning anything: a derived normal map sits near (128,128,255) so its
        # baseline is ~6/255, and a 0.02/255 seam -- invisible, and already
        # passed by the seam test -- divides to 0.84. Below the floor the ratio
        # is skipped and the seam test alone decides.
        if base >= min_baseline:
            ratio = edge / base
            ratio_ok = ratio <= max_ratio
        else:
            ratio = float("nan")
            ratio_ok = True
        out[f"{name}_seam"] = seam
        out[f"{name}_limit"] = limit
        out[f"{name}_baseline"] = base
        out[f"{name}_ratio"] = ratio
        out[f"{name}_ok"] = seam <= limit and ratio_ok
    out["ok"] = out["x_ok"] and out["y_ok"]
    return out


def write_preview(path, out_path, reps=4):
    """Tile one texture reps x reps so a seam is visible to the eye.

    A seam that measures well can still read as a grid line at game scale, and
    a seam that measures badly can hide in busy detail. This is the eyeball
    half of the check; the numbers are the objective half.
    """
    img = Image.open(path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    canvas = Image.new("RGB", (w * reps, h * reps))
    for gy in range(reps):
        for gx in range(reps):
            canvas.paste(img, (gx * w, gy * h))
    canvas.save(out_path)
    return out_path


def collect(paths):
    """Expand directories into a sorted list of image files."""
    exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
    out = []
    for p in paths:
        if os.path.isdir(p):
            out.extend(
                os.path.join(p, f)
                for f in sorted(os.listdir(p))
                if f.lower().endswith(exts)
            )
        else:
            out.append(p)
    return out


def main():
    parser = argparse.ArgumentParser(
        description="Measure per-axis tiling quality of textures.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "An axis passes when its wrap seam is no worse than the texture's own\n"
            "internal detail AND its edge/baseline ratio is <= --max-ratio\n"
            "(the ratio is skipped on axes too flat to measure).\n"
            "Measure _original outputs, not the downsampled presets.\n"
        ),
    )
    parser.add_argument("paths", nargs="+", help="Image files or directories")
    parser.add_argument("--strip", type=int, default=2, metavar="N",
                        help="Edge rows/columns to average for the ratio test "
                             "(default: %(default)d)")
    parser.add_argument("--max-ratio", type=float, default=0.75, metavar="R",
                        help="Ratio test passes when edge/baseline <= R "
                             "(default: %(default)s)")
    parser.add_argument("--seam-percentile", type=float, default=90.0, metavar="P",
                        help="Internal-jump percentile the seam must not exceed "
                             "(default: %(default)s)")
    parser.add_argument("--min-baseline", type=float, default=8.0, metavar="N",
                        help="Skip the ratio test on axes whose interior "
                             "baseline is below N/255 (default: %(default)s)")
    parser.add_argument("--preview", metavar="DIR",
                        help="Also write a tiled preview of each image into DIR")
    parser.add_argument("--reps", type=int, default=4, metavar="N",
                        help="Tiling used for --preview (default: %(default)d)")
    parser.add_argument("--quiet", action="store_true",
                        help="Only print the summary line")
    args = parser.parse_args()

    files = collect(args.paths)
    if not files:
        print("No images found.")
        return 1

    if args.preview:
        os.makedirs(args.preview, exist_ok=True)

    width = max(len(f) for f in files)
    results = []
    for f in files:
        r = measure(f, args.strip, args.seam_percentile,
                    max_ratio=args.max_ratio, min_baseline=args.min_baseline)
        if r is None:
            continue
        results.append(r)
        if args.preview:
            base = os.path.splitext(os.path.basename(r["path"]))[0]
            write_preview(r["path"],
                          os.path.join(args.preview,
                                       f"{base}_{args.reps}x{args.reps}.png"),
                          args.reps)
        if not args.quiet:
            def cell(a):
                # "flat" marks an axis too uniform for the ratio to be
                # meaningful, so the seam number alone decided it.
                ratio = r[f"{a}_ratio"]
                text = "flat" if math.isnan(ratio) else f"{ratio:4.2f}"
                return (f"{a}: seam {r[f'{a}_seam']:5.1f}/<= "
                        f"{r[f'{a}_limit']:5.1f} ratio {text} "
                        f"{'OK ' if r[f'{a}_ok'] else 'BAD'}")
            print(f"{r['path']:<{width}}  {cell('x')}  |  {cell('y')}")

    if not results:
        print("No measurable images.")
        return 1

    both = sum(1 for r in results if r["ok"])
    axes = sum(r["x_ok"] for r in results) + sum(r["y_ok"] for r in results)
    print(f"\n{both}/{len(results)} textures tile on both axes "
          f"({axes}/{2 * len(results)} axes)")

    if both < len(results) and not args.quiet:
        print("Failing on one or both axes:")
        for r in results:
            if not r["ok"]:
                bad = [a for a in ("x", "y") if not r[f"{a}_ok"]]
                print(f"  {r['path']}  ({', '.join(bad)})")

    return 0 if both == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
