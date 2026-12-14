#!/usr/bin/env python3
"""Acceptance gate for the derived 3D material maps (--pbr, epic 6w7.5).

``derive_pbr_maps()`` turns one albedo into normal / roughness / height / ao.
Nothing about that is checkable by eye -- a flipped green channel looks
perfectly reasonable in a preview and silently lights the surface from the
wrong side -- so this gate measures the properties that matter, using synthetic
images whose true geometry is known:

  1. Sign convention. A bright bump must tilt the normal outward on every
     flank, with +Y up (OpenGL/Godot green-up). This is the check that catches
     a DirectX-style flipped green channel.
  2. Internal consistency. The normal must be the gradient of the height map
     that ships beside it, so the two can never disagree in-engine.
  3. A flat albedo must produce a neutral normal (128,128,255) rather than
     inventing bumps.
  4. Tileability. For a tiled material every derived map must wrap, not just
     the albedo -- a map that seams shows up as a bright line under light.
  5. Roughness stays inside the configured range (engines look wrong at 0/1).
  6. AO is darkest in the crevices, not on the peaks.
  7. Determinism, so a material can be re-derived at a new strength without
     churning bytes in the repo.
  8. The albedo is passed through untouched.

Usage:
  uv run scripts/check_pbr.py            # all checks
  uv run scripts/check_pbr.py --observe  # also measure real generated assets
"""

from __future__ import annotations

import argparse
import glob
import inspect
import io
import logging
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import generate_asset as ga  # noqa: E402
from check_tiling import line_jumps  # noqa: E402

# Measurement limits.
MAX_SEAM_RATIO = 1.5    # wrap seam vs median internal line jump
MIN_SEAM_FLOOR = 1.5    # /255; below this a map is flat enough not to matter
MIN_COSINE = 0.99       # normal vs gradient of the shipped height map
NEUTRAL_TOLERANCE = 2.0  # 8-bit codes a genuinely flat surface may drift by
MIN_AO_HEIGHT_CORR = 0.2
SIZE = 256


def gray_png(arr01):
    buf = io.BytesIO()
    u8 = np.clip(np.rint(np.asarray(arr01) * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(u8, "L").save(buf, format="PNG")
    return buf.getvalue()


def decode(blob):
    """PNG bytes -> float array in 0..1 (L gives 2D, RGB gives HxWx3)."""
    return np.asarray(Image.open(io.BytesIO(blob)), dtype=np.float32) / 255.0


def sine_field(size=SIZE, terms=((2, 1, 1.0), (1, 3, 0.7), (4, 4, 0.4))):
    """Tileable height field: sinusoids with integer frequencies.

    Integer frequencies repeat exactly across both borders, so the expected
    normal is known analytically and the seam test means something.
    """
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    h = np.zeros((size, size), dtype=np.float64)
    for fx, fy, amp in terms:
        h += amp * np.sin(2 * np.pi * fx * x / size + 0.7) \
            * np.cos(2 * np.pi * fy * y / size + 1.3)
    h -= h.min()
    return h / max(h.max(), 1e-9)


def bump_field(size=SIZE, radius_frac=0.05):
    """Bright Gaussian bump on mid-grey: the geometry for the sign test.

    The radius is deliberately small. A normal map encodes one LSB as 2/255
    (0.008) of tilt, and a broad, gentle bump only reaches ~0.006, so its
    flanks would be quantization noise and any magnitude test would be
    meaningless. A tight bump reaches several LSBs and can be measured.
    """
    c = size // 2
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    sigma = max(1.0, size * radius_frac)
    g = np.exp(-(((x - c) ** 2 + (y - c) ** 2) / (2 * sigma ** 2)))
    return 0.05 + 0.9 * g


def seam_ratio(blob):
    """Worst wrap-seam / internal-jump ratio over both axes of one map."""
    arr = np.asarray(Image.open(io.BytesIO(blob)).convert("L"), dtype=np.float32)
    # check_tiling.line_jumps averages over colour channels, so give it one.
    arr = arr[..., None]
    worst, note = 0.0, ""
    for axis, name in ((1, "x"), (0, "y")):
        seam, jumps = line_jumps(arr, axis=axis)
        internal = float(np.median(jumps))
        if internal < MIN_SEAM_FLOOR:
            continue  # too flat for the ratio to say anything
        ratio = seam / max(internal, 1e-6)
        if ratio > worst:
            worst, note = ratio, f"worst on {name} (internal {internal:.1f}/255)"
    return worst, note


def cosine_to_height(normal_blob, height_blob, slope):
    """Mean cosine between the normal's *in-plane* tilt and the height gradient.

    Only the (x, y) pair is compared. The full 3-D cosine would be dominated by
    the z terms -- a normal map is mostly +Z, so it stays above 0.999 even when
    the green channel is upside down, which would make this check decorative.
    Measuring the tilt direction alone is what catches a sign or axis swap.
    `slope` is the derivation's bump slope; it cancels in the cosine, so this
    measures direction only -- check_pbr_materials.py is what pins the
    magnitude. Pixels where the height is locally flat carry no direction worth
    comparing, so they are skipped rather than averaged in as noise.
    """
    n = decode(normal_blob) * 2.0 - 1.0
    nx, ny = n[..., 0], n[..., 1]
    height = decode(height_blob)
    g = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) / 2.0
    r = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) / 2.0
    # derive_pbr_maps documents N = (-dh/dx, +dh/drow, 1) scaled by the slope.
    tx, ty = -g * slope, r * slope
    tmag = np.hypot(tx, ty)
    nmag = np.hypot(nx, ny)
    # Keep the well-sloped pixels: above 40% of the strongest slope in the map.
    # Near-flat pixels are skipped because the shipped height is 8-bit, so their
    # gradient is mostly quantisation and drags the mean down (measured 0.972
    # including them, 0.994 excluding them) without adding any sign sensitivity.
    ok = tmag > 0.4 * tmag.max()
    if not ok.any():
        return float("nan")
    denom = nmag[ok] * tmag[ok]
    good = denom > 1e-9
    return float(np.mean((nx[ok][good] * tx[ok][good]
                          + ny[ok][good] * ty[ok][good]) / denom[good]))


def run_checks(strength=1.0, material="generic"):
    fails = []
    # Mirror derive_pbr_maps(): the bump slope is the preset's relief times the
    # image size, so a check that compares against it must compute it the same
    # way rather than passing the raw knob.
    relief = ga.PBR_MATERIAL_PRESETS[material]["relief"] * strength
    slope = relief * SIZE

    def check(name, ok, detail):
        print(f"  {'PASS' if ok else 'FAIL'}  {name}: {detail}")
        if not ok:
            fails.append(name)

    # --- 1. sign convention ------------------------------------------------
    # The bump's own slope sets how large the tilt is, so the test asks where
    # the strongest tilt is rather than how big it is: on a bump centred in the
    # image, nx must be most negative left of centre and most positive right of
    # it, and ny (green-up) must be most positive above centre. A green channel
    # flipped to the DirectX convention passes every other check and fails here.
    print("[1] sign convention (a bright bump tilts the normal outward)")
    src = gray_png(bump_field())
    maps = ga.derive_pbr_maps(src, strength=strength, tiling=False,
                              material=material)
    n = decode(maps["normal"]) * 2.0 - 1.0
    nx, ny = n[..., 0], n[..., 1]
    c = SIZE // 2
    band = max(3, int(SIZE * 0.05 / 3))
    # Average over the perpendicular axis so a single noisy row can't win, then
    # average a window around the extremum: a whole-column mean is diluted by
    # the hundreds of flat pixels far from the bump.
    col_nx, row_ny = nx.mean(axis=0), ny.mean(axis=1)
    left, right = int(col_nx.argmin()), int(col_nx.argmax())
    above, below = int(row_ny.argmax()), int(row_ny.argmin())
    # Windows are odd-width and centred on the extremum so the two flanks of a
    # symmetric bump are compared against their exact mirror images; an
    # even-width slice is off by a row and would show a false imbalance.
    wl = nx[c - band:c + band + 1, left - band:left + band + 1].mean()
    wr = nx[c - band:c + band + 1, right - band:right + band + 1].mean()
    wa = ny[above - band:above + band + 1, c - band:c + band + 1].mean()
    wb = ny[below - band:below + band + 1, c - band:c + band + 1].mean()
    print(f"       strongest tilt: nx min at col {left}, max at col {right}; "
          f"ny max at row {above}, min at row {below} (centre {c})")
    check("left of centre tilts -X", left < c - SIZE * 0.05 and wl < -0.02,
          f"col {left} window nx={wl:+.4f}")
    check("right of centre tilts +X", right > c + SIZE * 0.05 and wr > 0.02,
          f"col {right} window nx={wr:+.4f}")
    check("above centre tilts +Y (green-up, Godot/OpenGL)",
          above < c - SIZE * 0.05 and wa > 0.02,
          f"row {above} window ny={wa:+.4f}")
    check("below centre tilts -Y", below > c + SIZE * 0.05 and wb < -0.02,
          f"row {below} window ny={wb:+.4f}")
    # The bump is symmetric, so the matching flanks must agree. The tolerance
    # is relative because the map is 8-bit: one LSB is 0.008 of tilt, and the
    # rounding at the two flanks need not cancel exactly.
    for name, a, b in (("X", wl, wr), ("Y", wb, wa)):
        check(f"{name} flanks balance", abs(a + b) <= 0.15 * max(abs(a), abs(b)),
              f"{a:+.4f} vs {b:+.4f} (|sum| {abs(a + b):.4f} <= 15% of "
              f"{max(abs(a), abs(b)):.4f})")

    # --- 2..7 on a tileable field -----------------------------------------
    field = sine_field()
    src = gray_png(field)
    maps = ga.derive_pbr_maps(src, strength=strength, tiling=True,
                              material=material)

    print("[2] normal is the gradient of the shipped height map")
    cos = cosine_to_height(maps["normal"], maps["height"], slope)
    check("normal vs height gradient", cos >= MIN_COSINE,
          f"mean cosine {cos:.4f} (need >= {MIN_COSINE})")

    print("[3] flat albedo -> neutral normal")
    flat = ga.derive_pbr_maps(gray_png(np.full((SIZE, SIZE), 0.5)),
                              strength=strength, tiling=True, material=material)
    nf = decode(flat["normal"]) * 255.0
    dev = float(np.abs(nf - np.array([128.0, 128.0, 255.0])).max())
    check("neutral within tolerance", dev <= NEUTRAL_TOLERANCE,
          f"max deviation {dev:.2f}/255 from (128,128,255)")

    print("[4] every derived map wraps (not just the albedo)")
    for key in ("height", "normal", "rough", "ao"):
        ratio, note = seam_ratio(maps[key])
        check(f"{key} wraps", ratio <= MAX_SEAM_RATIO,
              f"worst seam {ratio:.2f}x internal jumps "
              f"(need <= {MAX_SEAM_RATIO}x) {note}")

    print("[5] roughness inside the configured range")
    lo, hi = inspect.signature(ga.derive_pbr_maps).parameters["roughness_range"].default
    rough = decode(maps["rough"])
    inside = rough.min() >= lo - 1.5 / 255.0 and rough.max() <= hi + 1.5 / 255.0
    check("roughness within range", inside,
          f"measured [{rough.min():.3f}, {rough.max():.3f}], "
          f"configured [{lo}, {hi}]")

    print("[6] AO darkest in the crevices")
    ao, h = decode(maps["ao"]), decode(maps["height"])
    a, b = ao - ao.mean(), h - h.mean()
    corr = float(np.mean(a * b) / (a.std() * b.std() + 1e-9))
    check("AO correlates with height", corr >= MIN_AO_HEIGHT_CORR,
          f"corr(ao, height) = {corr:+.3f} (need >= {MIN_AO_HEIGHT_CORR})")

    print("[7] determinism")
    again = ga.derive_pbr_maps(src, strength=strength, tiling=True,
                               material=material)
    same = all(again[k] == maps[k] for k in ga.PBR_MAP_SUFFIXES)
    check("re-deriving gives identical bytes", same,
          "all maps byte-identical" if same else "maps differ between runs")

    print("[8] albedo passes through untouched")
    check("albedo bytes unchanged", maps["albedo"] == src,
          f"{len(maps['albedo'])} bytes in, {len(src)} bytes out")

    # --- 9. non-tiling sprite path ----------------------------------------
    print("[9] sprite (non-tiling) maps stay valid")
    sprite = ga.derive_pbr_maps(src, strength=strength, tiling=False,
                                material=material)
    ns = decode(sprite["normal"]) * 2.0 - 1.0
    err = float(np.abs(np.linalg.norm(ns, axis=-1) - 1.0).max())
    check("normals are unit length", err < 0.02, f"max |‖N‖-1| = {err:.4f}")
    check("all five maps present", set(sprite) == set(ga.PBR_MAP_SUFFIXES),
          f"keys {tuple(sprite)}")
    check("roughness varies across the surface", float(decode(sprite["rough"]).std()) > 0.005,
          f"std {decode(sprite['rough']).std():.3f}")

    return fails


def run_observations():
    """Report what the derivation does to real generated assets."""
    print("\nObservations on generated albedos (no pass/fail):")
    paths = sorted(glob.glob("outputs/**/*_original.png", recursive=True))
    if not paths:
        print("  (no outputs/**/*_original.png found)")
        return
    mat = "generic"
    for path in paths[:8]:
        blob = Path(path).read_bytes()
        size = Image.open(io.BytesIO(blob)).size
        for tiling in (True, False):
            maps = ga.derive_pbr_maps(blob, tiling=tiling, material=mat)
            ratio, _ = seam_ratio(maps["normal"])
            rough = decode(maps["rough"])
            print(f"  {'wrap' if tiling else 'refl'}  normal seam {ratio:5.2f}x  "
                  f"rough [{rough.min():.2f},{rough.max():.2f}]  "
                  f"{size[0]}x{size[1]}  {path}")


def main():
    ap = argparse.ArgumentParser(description="Check the derived 3D material maps.")
    ap.add_argument("--verbose", action="store_true", help="keep INFO logs")
    ap.add_argument("--observe", action="store_true",
                    help="also report measurements on generated assets")
    args = ap.parse_args()
    if not args.verbose:
        logging.disable(logging.INFO)

    fails = run_checks()
    if args.observe:
        run_observations()

    print()
    if fails:
        print(f"FAIL: {len(fails)} check(s) failed: {', '.join(fails)}")
        return 1
    print("PASS: all PBR map checks met.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
