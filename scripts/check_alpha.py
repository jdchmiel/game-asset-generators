#!/usr/bin/env python3
"""Measure whether --alpha keying is actually clean.

The acceptance criteria for alpha output are "corners transparent" and "no
visible halo", and neither can be judged by looking at the PNG on its own -- a
halo is invisible until the sprite is drawn over something dark. So this
builds composites with a *known* ground truth, keys them, and measures what a
game engine would end up drawing.

    ./scripts/check_alpha.py            # synthetic ground-truth suite
    ./scripts/check_alpha.py outputs/   # also inspect real PNGs in a directory

Synthetic cases are the real gate: they are the only ones where the correct
answer is known. A real generation has no ground truth, so those are reported
as observations (corner alpha, transparent/solid coverage) and never fail.

The second block gates the `--alpha-band` tradeoff -- the graded edge band
against the hard silhouette the shipped presets need. See the comment above
`run_band()`.

Exit status is 0 only if every synthetic case passes.
"""

import argparse
import glob
import inspect
import io
import logging
import os
import sys

import numpy as np
import cv2
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import generate_asset as g  # noqa: E402

# A typical dark level background. The halo complaint this guards against is
# specifically "the sprite carries a fringe of the pale studio background".
DARK = np.array([30, 30, 40], dtype=np.float32)

# Must match extract_alpha()'s default `band`: that many pixels at the edge are
# graded on purpose, so they are excluded from the "core must be opaque" test.
BAND = int(inspect.signature(g.extract_alpha).parameters["band"].default)


def make_case(bg, colors, sigma, seed=0, noise=8, size=128):
    """Render a sprite over a flat background with a known soft edge.

    Returns (png_bytes, true_subject_rgb, true_alpha, bg_rgb).
    """
    import cv2

    rng = np.random.default_rng(seed)
    subj = np.zeros((size, size, 3), dtype=np.uint8)
    q = size // 4
    subj[q:size - q, q:size - q] = colors[0]
    subj[q * 2:q * 3, q * 2:q * 3] = colors[1]
    subj = np.clip(subj.astype(np.int16) + rng.integers(-noise, noise, subj.shape),
                   0, 255).astype(np.uint8)

    true_a = np.zeros((size, size), dtype=np.float32)
    true_a[q:size - q, q:size - q] = 1.0
    if sigma > 0:
        true_a = cv2.GaussianBlur(true_a, (3, 3), sigma)

    bgf = np.array(bg, dtype=np.float32)
    obs = subj.astype(np.float32) * true_a[..., None] + bgf * (1 - true_a[..., None])
    buf = io.BytesIO()
    Image.fromarray(np.clip(obs, 0, 255).astype(np.uint8), "RGB").save(buf, format="PNG")
    return buf.getvalue(), subj, true_a, bgf


def score(png_bytes, subj, true_a, bg):
    """Compare what an engine would draw against the ground truth."""
    arr = np.asarray(Image.open(io.BytesIO(png_bytes)))
    alpha = arr[..., 3:4].astype(np.float32) / 255.0
    rgb = arr[..., :3].astype(np.float32)

    comp = rgb * alpha + DARK * (1 - alpha)
    expected = subj.astype(np.float32) * true_a[..., None] + DARK * (1 - true_a[..., None])

    # Signed projection of the error onto the background direction: positive
    # means the old background is still being painted (a halo), negative means
    # the keyer ate into the sprite.
    direction = bg - DARK
    err = comp - expected
    band = (true_a > 0.05) & (true_a < 0.95)
    if band.any():
        halo = float(np.mean(err[band] @ direction) / (direction @ direction))
    else:
        # Hard-edged case: nothing is semi-transparent, so there is no band to
        # measure. The composite error already covers a wrong cut.
        halo = 0.0

    # Core alpha is sampled well inside the subject. The keyer grades the
    # `band` pixels nearest the edge by design, so erode past that band --
    # otherwise this just measures the edge behaviour a second time.
    core = true_a >= 1.0
    core = cv2.erode(core.astype(np.uint8), np.ones((2 * BAND + 1, 2 * BAND + 1), np.uint8)) > 0

    return {
        "err": float(np.abs(err).mean()),
        "halo": float(halo),
        "corners": [int(arr[..., 3][0, 0]), int(arr[..., 3][0, -1]),
                    int(arr[..., 3][-1, 0]), int(arr[..., 3][-1, -1])],
        "interior_min": int(arr[..., 3][core].min()) if core.any() else -1,
    }


# Composite error is in 0-255 units averaged over the whole image. 8 is well
# below what is visible and well above the ~0.3 a correct key achieves.
MAX_ERR = 8.0
MAX_HALO = 0.05
MIN_INTERIOR_ALPHA = 235

CASES = [
    ("typical sprite", [197, 195, 194], ([40, 120, 200], [220, 60, 40]), 0.6),
    ("soft edge", [197, 195, 194], ([40, 120, 200], [220, 60, 40]), 1.2),
    ("hard edge", [197, 195, 194], ([40, 120, 200], [220, 60, 40]), 0.0),
    ("dark subject", [200, 198, 196], ([18, 20, 22], [30, 28, 26]), 0.6),
    ("warm bg", [226, 214, 198], ([60, 90, 180], [200, 70, 60]), 0.6),
    ("cool bg", [180, 196, 214], ([120, 80, 40], [40, 110, 90]), 0.6),
    # Only ~50/255 away from the background. This is the case a fixed threshold
    # eats: the keyer has to notice the low contrast and back off.
    ("low contrast", [197, 195, 194], ([150, 150, 165], [170, 165, 160]), 0.6),
]


def run_synthetic(quiet=False):
    failures = 0
    print("Synthetic ground truth (what an engine draws over a dark level):")
    print(f"  {'case':16s} {'err':>6s} {'halo':>7s} {'corners':>14s} {'core a':>7s}  verdict")
    for label, bg, colors, sigma in CASES:
        png, subj, true_a, bgf = make_case(bg, colors, sigma)
        keyed = g.extract_alpha(png)
        if keyed is None:
            print(f"  {label:16s} {'':6s} {'':7s} {'':14s} {'':7s}  FAIL (refused to key)")
            failures += 1
            continue
        s = score(keyed, subj, true_a, bgf)
        ok = (s["err"] <= MAX_ERR and abs(s["halo"]) <= MAX_HALO
              and all(c == 0 for c in s["corners"])
              and s["interior_min"] >= MIN_INTERIOR_ALPHA)
        failures += 0 if ok else 1
        if not quiet:
            print(f"  {label:16s} {s['err']:6.2f} {s['halo']:+7.3f} "
                  f"{str(s['corners']):>14s} {s['interior_min']:7d}  "
                  f"{'ok' if ok else 'FAIL'}")
    print(f"  limits: err <= {MAX_ERR}, |halo| <= {MAX_HALO}, corners == 0, "
          f"core alpha >= {MIN_INTERIOR_ALPHA}")
    return failures


# ---------------------------------------------------------------------------
# Band tradeoff and the shipped preset
# ---------------------------------------------------------------------------
#
# `band` trades two things against each other, and the two halves are measured
# separately so a future change to the default cannot quietly break one of
# them:
#
#   * At full resolution a graded band is what sheds the background from a
#     soft, model-painted edge. Cutting hard (band 0) leaves the old
#     background painted on, which is the halo this whole gate exists for.
#   * In the shipped preset the band is pure cost. A downscale has no use for
#     a matte -- pixel art wants a hard silhouette -- and if the graded values
#     survive the resize they multiply the distinct colour/alpha pairs the
#     sprite ships with (measured 45-61 where the budget is 32).
#
# So the default band must beat band 0 on halo, and the preset must come out
# binary and inside the palette budget at *either* band.

PRESET_W, PRESET_H, PRESET_COLORS = 32, 32, 32


def preset_stats(png_bytes):
    """Run a keyed image through the shipped preset path and measure it."""
    out = Image.open(io.BytesIO(g.resize_image(png_bytes, PRESET_W, PRESET_H,
                                               palette_colors=PRESET_COLORS)))
    a = np.asarray(out)
    alpha = a[..., 3]
    # median-cut quantises RGB only, so a graded edge does not add palette
    # entries -- it multiplies the distinct (colour, alpha) pairs the sprite
    # actually ships with, which is what a pixel artist sees and what a
    # sprite sheet has to stay inside. The +1 budget is the one transparent
    # slot, whose colour is shared with a solid pixel.
    rgb = {tuple(c) for c in np.unique(a[..., :3].reshape(-1, 3), axis=0)}
    combos = {tuple(c) for c in a.reshape(-1, 4)}
    return {
        "soft_pct": 100.0 * float(((alpha > 0) & (alpha < 255)).mean()),
        "colors": len(rgb),
        "combos": len(combos),
    }


def run_band(quiet=False):
    """Gate the band default and the preset's alpha/palette behaviour."""
    failures = 0
    rows = []
    for label, bg, colors, sigma in CASES:
        png, subj, true_a, bgf = make_case(bg, colors, sigma)
        graded = g.extract_alpha(png)
        hard = g.extract_alpha(png, band=0)
        if graded is None or hard is None:
            print(f"  {label:16s} FAIL (refused to key)")
            failures += 1
            continue
        rows.append((label, sigma,
                     score(graded, subj, true_a, bgf), score(hard, subj, true_a, bgf),
                     preset_stats(graded), preset_stats(hard)))

    if not quiet:
        print("Band tradeoff (default band vs a hard cut) and the shipped 32x32 preset:")
        print(f"  {'case':16s} {'halo@def':>9s} {'halo@0':>8s} "
              f"{'p.soft%':>8s} {'p.pairs':>8s} {'p.pairs@0':>10s}  verdict")
    for label, sigma, graded, hard, p_def, p_hard in rows:
        problems = []
        # 1. The preset must be a hard silhouette whatever the band.
        if p_def["soft_pct"] > 0 or p_hard["soft_pct"] > 0:
            problems.append("preset has semi-transparent pixels")
        # 2. The preset must fit the palette budget it was asked for.
        if p_def["combos"] > PRESET_COLORS + 1 or p_hard["combos"] > PRESET_COLORS + 1:
            problems.append(f"preset exceeds {PRESET_COLORS}+1 colour/alpha pairs")
        # 3. The default band must actually shed the background.
        if abs(graded["halo"]) > MAX_HALO:
            problems.append("default band halo out of bounds")
        # 4. On a genuinely soft edge the band must beat a hard cut, or the
        #    default is not earning its palette cost.
        soft = sigma > 0
        if soft and abs(hard["halo"]) <= abs(graded["halo"]) + 0.02:
            problems.append("hard cut is as clean as the band")
        # 5. On a hard edge a cut must not be worse than the band.
        if not soft and hard["err"] > graded["err"] + 0.05:
            problems.append("hard cut loses on a hard edge")
        failures += 0 if not problems else 1
        if not quiet:
            print(f"  {label:16s} {graded['halo']:+9.3f} {hard['halo']:+8.3f} "
                  f"{p_def['soft_pct']:8.2f} {p_def['combos']:8d} {p_hard['combos']:10d}  "
                  f"{'ok' if not problems else 'FAIL: ' + '; '.join(problems)}")
    if not quiet:
        print(f"  limits: preset soft == 0%, preset colour/alpha pairs <= {PRESET_COLORS}+1, "
              f"|halo@default| <= {MAX_HALO}, band beats a hard cut on soft edges")
    return failures


def run_observations(paths, quiet=False):
    """Report on real generations. Informational: there is no ground truth."""
    if not paths or quiet:
        return 0
    print("\nReal outputs (no ground truth, so these are observations):")
    for path in paths:
        img = Image.open(path)
        arr = np.asarray(img)
        if img.mode != "RGBA":
            print(f"  {os.path.basename(path):44s} RGB (opaque)")
            continue
        a = arr[..., 3]
        corners = [int(a[0, 0]), int(a[0, -1]), int(a[-1, 0]), int(a[-1, -1])]
        print(f"  {os.path.basename(path):44s} clear={100 * (a == 0).mean():5.1f}% "
              f"solid={100 * (a == 255).mean():5.1f}% "
              f"soft={100 * ((a > 0) & (a < 255)).mean():5.1f}% corners={corners}")
        if any(c != 0 for c in corners):
            print("      note: a corner is not fully transparent")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Measure --alpha keying quality.")
    parser.add_argument("paths", nargs="*",
                        help="Optional PNG files/directories to inspect")
    parser.add_argument("--quiet", action="store_true", help="Only print failures")
    parser.add_argument("--verbose", action="store_true",
                        help="Show generate_asset's own log lines")
    args = parser.parse_args()

    if not args.verbose:
        logging.disable(logging.INFO)

    targets = []
    for p in args.paths:
        if os.path.isdir(p):
            targets.extend(sorted(glob.glob(os.path.join(p, "**/*_alpha.png"), recursive=True)))
        else:
            targets.append(p)

    failures = run_synthetic(quiet=args.quiet)
    failures += run_band(quiet=args.quiet)
    failures += run_observations(targets, quiet=args.quiet)

    if failures:
        print(f"\nFAIL: {failures} case(s) out of bounds")
        return 1
    print("\nOK: alpha keying is within bounds")
    return 0


if __name__ == "__main__":
    sys.exit(main())
