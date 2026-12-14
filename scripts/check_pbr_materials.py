#!/usr/bin/env python3
"""Acceptance gate for the PBR material presets (--pbr-material, epic 6w7.6).

check_pbr.py proves the derived maps are *self-consistent* -- right sign, right
range, wrapping, deterministic. It cannot say whether a stone wall actually
looks like stone, because everything it measures is internal to the output.

This gate closes that gap by comparing against ground truth. The references are
procedural materials built here from band-limited Fourier noise, so their true
height and roughness fields are known by construction and nothing third-party
is imported. Each material is synthesised the way a diffusion model produces
one -- colour follows relief, recesses are darker -- and then the tool's own
derivation is scored against the fields it should have recovered:

  1. Normal accuracy. Mean angular error against the true normal at the
     preset's relief, expressed as a ratio to the best error *any* relief could
     give this albedo. The ratio is what makes the number meaningful: an albedo
     that hides its geometry has a high floor, and a gate that ignored that
     would be measuring the reference rather than the tool.
  2. Resolution independence. The same preset must hold its ratio-to-best at
     256, 512 and 1024. This is the acceptance test for expressing the knob as
     relief (bump height as a fraction of the tile) instead of a per-pixel
     gradient multiplier: a per-pixel slope doubles every time the render size
     doubles, so no single constant can serve two sizes.
  3. Roughness correlation against the true roughness field, per material.
  4. Roughness spread. A derived map with a much smaller standard deviation
     than the truth reads as a dead, uniformly matte surface.
  5. Controls, so the checks above are known to be able to fail: the wrong
     preset, a flipped green channel, and the old size-dependent slope.

Usage:
  uv run scripts/check_pbr_materials.py            # all checks
  uv run scripts/check_pbr_materials.py --verbose  # keep derivation logs
"""

from __future__ import annotations

import argparse
import io
import logging
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import generate_asset as ga  # noqa: E402

# --- limits -----------------------------------------------------------------
# A derived normal may not be much worse than the best relief obtainable from
# the same albedo. 1.45 leaves room for the height estimate's own error (the
# tool recovers height from luminance, which is lossy) while still failing on a
# relief that is off by ~2x, which costs 1.6-2.5x here.
MAX_NORMAL_RATIO = 1.45
# Ratio-to-best must not drift as the render size changes. Measured spread with
# relief is 1.15-1.29 across 4x; the old per-pixel slope spread 1.9-2.2.
MAX_SIZE_SPREAD = 1.6
# Roughness floors. Stone and wood are porous and their recesses carry both the
# occlusion and the grime, so albedo predicts roughness well. Metal does not:
# its roughness comes from grain that barely changes its colour, so ~0.4 is the
# honest ceiling and the gate is set just below the measured value rather than
# tuned to exactly it.
ROUGHNESS_FLOOR = {"stone": 0.85, "wood": 0.75, "metal": 0.30}
# Derived std must land within this factor of the true std.
MAX_ROUGH_STD_RATIO = 2.0
MIN_ROUGH_STD_RATIO = 0.5

SIZES = (256, 512, 1024)
# The size the presets were calibrated at and the size the tool generates by
# default. Checks 1, 3 and 4 run here; check 2 sweeps all of SIZES.
REF_SIZE = 512


# --- reference materials ----------------------------------------------------

def fnoise(h, w, f_lo, f_hi, seed, power=1.0, aniso=(1.0, 1.0)):
    """Periodic band-limited noise.

    irfft2 imposes Hermitian symmetry, so the result is real *and* repeats
    exactly on both axes -- the same property the tool's maps claim, which is
    why the seam behaviour of a derived map can be compared against the truth.
    """
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(h)[:, None] * h
    fx = np.fft.rfftfreq(w)[None, :] * w
    r = np.sqrt((fy / aniso[0]) ** 2 + (fx / aniso[1]) ** 2)
    band = (r >= f_lo) & (r <= f_hi)
    amp = np.zeros_like(r)
    amp[band] = r[band] ** -power
    spec = amp * np.exp(1j * rng.uniform(0, 2 * np.pi, r.shape))
    spec[0, 0] = 0
    out = np.fft.irfft2(spec, s=(h, w))
    return norm01(out)


def norm01(a):
    return (a - a.min()) / (np.ptp(a) + 1e-12)


def cavity_from(height, radius):
    """Ground-truth occlusion: how far below the local ceiling a point sits."""
    import cv2
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    padded = np.pad(height, radius, mode="wrap")
    ceil = cv2.dilate(padded, k)[radius:-radius, radius:-radius]
    return norm01(np.clip(ceil - height, 0, 1))


def make_stone(size=REF_SIZE, seed=7):
    """Cut stone wall: broad low relief, shallow mortar grooves, speckle."""
    n = (fnoise(size, size, 2, 10, seed, power=1.6) * 0.55
         + fnoise(size, size, 12, 40, seed + 1, power=1.2) * 0.30
         + fnoise(size, size, 45, 120, seed + 2, power=1.0) * 0.15)
    warp = fnoise(size, size, 1, 4, seed + 3) - 0.5
    gy, gx = np.mgrid[0:size, 0:size]
    row = np.abs(((gy / (size / 4.0) + warp[..., 0] * 0.6) % 1.0) - 0.5) * 2
    col = np.abs(((gx / (size / 3.0) + warp[..., 1] * 0.6) % 1.0) - 0.5) * 2
    mortar = 1.0 - np.clip(np.minimum(row, col) / 0.16, 0, 1)
    height = norm01(n * 0.75 + (1 - mortar) * 0.25)
    cav = cavity_from(height, max(2, size // 64))
    base = np.array([128, 124, 118], np.float32)
    tint = fnoise(size, size, 1, 6, seed + 4)[..., None] * 26 - 13
    alb = base * (0.52 + 0.48 * height[..., None]) + tint
    alb *= (1.0 - 0.30 * cav[..., None])
    rough = norm01(0.72 + 0.28 * cav)
    return np.clip(alb, 0, 255).astype(np.uint8), height, rough


def make_wood(size=REF_SIZE, seed=11):
    """Plank: growth rings (low frequency, high amplitude) plus fine grain."""
    warp = fnoise(size, size, 1, 5, seed, power=1.4)
    x = np.mgrid[0:size, 0:size][1] / size
    rings = 0.5 + 0.5 * np.sin(2 * np.pi * (x * 9.0 + warp * 2.2))
    grain = fnoise(size, size, 2, 30, seed + 1, aniso=(1.0, 14.0))
    height = norm01(0.72 * rings + 0.28 * grain)
    cav = cavity_from(height, max(2, size // 100))
    light = np.array([176, 128, 78], np.float32)
    dark = np.array([104, 66, 38], np.float32)
    alb = dark + (light - dark) * (0.25 + 0.75 * height)[..., None]
    alb *= (1.0 - 0.22 * cav[..., None])
    rough = norm01(0.45 + 0.35 * cav + 0.20 * grain)
    return np.clip(alb, 0, 255).astype(np.uint8), height, rough


def make_metal(size=REF_SIZE, seed=17):
    """Brushed plate: almost no relief, fine anisotropic grain."""
    brush = fnoise(size, size, 3, 60, seed, power=0.8, aniso=(1.0, 30.0))
    dents = fnoise(size, size, 2, 6, seed + 1, power=1.8)
    height = norm01(0.25 * dents + 0.75 * brush)
    cav = cavity_from(height, max(2, size // 128))
    base = np.array([150, 152, 158], np.float32)
    alb = base * (0.90 + 0.10 * height[..., None])
    alb *= (1.0 - 0.12 * cav[..., None])
    rough = norm01(0.30 + 0.45 * brush + 0.25 * cav)
    return np.clip(alb, 0, 255).astype(np.uint8), height, rough


MATERIALS = {"stone": make_stone, "wood": make_wood, "metal": make_metal}

# Physical relief of one tile, in tile heights: how tall the tallest bump in a
# tile actually is. This is the number the preset's relief is trying to match,
# and the reason the presets differ by more than an order of magnitude -- a
# mortar groove is a tenth of a tile deep, a brushed finish is a hundredth.
BUMP_SCALE = {"stone": 0.16, "wood": 0.05, "metal": 0.012}


# --- measurement ------------------------------------------------------------

def png(arr_u8):
    buf = io.BytesIO()
    Image.fromarray(arr_u8).save(buf, format="PNG")
    return buf.getvalue()


def decode(blob):
    return np.asarray(Image.open(io.BytesIO(blob)), dtype=np.float32) / 255.0


def true_normal(height, bump):
    """Ground-truth tangent-space normal from a known height field."""
    gx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) / 2.0 * bump
    gy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) / 2.0 * bump
    n = np.dstack([-gx, gy, np.ones_like(gx)])
    return n / np.linalg.norm(n, axis=2, keepdims=True)


def angular_error(normal, truth):
    n = normal / np.linalg.norm(normal, axis=2, keepdims=True)
    return np.degrees(np.arccos(np.clip((n * truth).sum(axis=2), -1.0, 1.0)))


def height_from_albedo(rgb):
    """Reproduce the tool's height estimate, to ask what it could have done."""
    lum = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1]
           + 0.0722 * rgb[..., 2]) / 255.0
    lo, hi = np.percentile(lum, [2.0, 98.0])
    return np.clip((lum - lo) / ((hi - lo) or 1.0), 0.0, 1.0)


def normal_at_relief(height, relief, size):
    gx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) / 2.0
    gy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) / 2.0
    slope = relief * size
    nx, ny = -gx * slope, gy * slope
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + 1.0)
    return np.dstack([nx * inv, ny * inv, inv])


def best_error(height, truth, size):
    """Lowest angular error any relief value can reach for this albedo.

    Sweeping the one free knob gives the floor: the height estimate itself is
    lossy, so an error above zero is expected and only the excess over this
    floor is the derivation's fault.
    """
    errors = [float(angular_error(normal_at_relief(height, r, size), truth).mean())
              for r in np.geomspace(0.002, 0.6, 48)]
    return min(errors)


def correlation(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float(np.mean(a * b) / (a.std() * b.std() + 1e-12))


# --- checks -----------------------------------------------------------------

def run_checks():
    fails = []

    def check(name, ok, detail):
        print(f"  {'PASS' if ok else 'FAIL'}  {name}: {detail}")
        if not ok:
            fails.append(name)

    refs = {}
    for size in SIZES:
        for name, build in MATERIALS.items():
            refs[(name, size)] = build(size=size)

    def derive(name, size, material=None, **kw):
        alb, _, _ = refs[(name, size)]
        return ga.derive_pbr_maps(png(alb), tiling=True,
                                  material=name if material is None else material,
                                  **kw)

    # --- 1 + 2: normal accuracy and resolution independence ----------------
    print("[1] derived normals match the true geometry (ratio to best possible)")
    print("[2] the same preset holds up across render sizes")
    for name in MATERIALS:
        ratios = {}
        for size in SIZES:
            _, height, _ = refs[(name, size)]
            truth = true_normal(height, BUMP_SCALE[name] * size)
            n = decode(derive(name, size)["normal"]) * 2.0 - 1.0
            err = float(angular_error(n, truth).mean())
            floor = best_error(height_from_albedo(refs[(name, size)][0]), truth, size)
            ratios[size] = err / floor
            if size == REF_SIZE:
                check(f"{name} normal within {MAX_NORMAL_RATIO}x of best",
                      ratios[size] <= MAX_NORMAL_RATIO,
                      f"mean {err:.2f} deg vs floor {floor:.2f} deg "
                      f"-> ratio {ratios[size]:.2f}")
        spread = max(ratios.values()) / min(ratios.values())
        detail = "  ".join(f"{s}px {r:.2f}x" for s, r in ratios.items())
        check(f"{name} relief is resolution-independent", spread <= MAX_SIZE_SPREAD,
              f"spread {spread:.2f} over {SIZES} (need <= {MAX_SIZE_SPREAD})  {detail}")

    # --- 3 + 4: roughness ---------------------------------------------------
    print("[3] roughness tracks the true roughness field")
    print("[4] roughness has realistic spread")
    for name in MATERIALS:
        _, _, true_rough = refs[(name, REF_SIZE)]
        rough = decode(derive(name, REF_SIZE)["rough"])
        corr = correlation(rough, true_rough)
        floor = ROUGHNESS_FLOOR[name]
        check(f"{name} roughness correlation", corr >= floor,
              f"corr {corr:+.3f} (need >= {floor})")
        ratio = float(rough.std()) / float(true_rough.std())
        check(f"{name} roughness spread",
              MIN_ROUGH_STD_RATIO <= ratio <= MAX_ROUGH_STD_RATIO,
              f"derived std {rough.std():.3f} vs true {true_rough.std():.3f} "
              f"-> {ratio:.2f}x (need {MIN_ROUGH_STD_RATIO}-{MAX_ROUGH_STD_RATIO}x)")

    # --- 5: controls --------------------------------------------------------
    # Every gate above is only worth having if it can fail. These are the
    # mistakes a future edit could plausibly make, and each must be caught.
    print("[5] controls (each must be measurably worse)")
    for name in MATERIALS:
        _, height, true_rough = refs[(name, REF_SIZE)]
        truth = true_normal(height, BUMP_SCALE[name] * REF_SIZE)
        good = derive(name, REF_SIZE)
        good_n = decode(good["normal"]) * 2.0 - 1.0
        good_err = float(angular_error(good_n, truth).mean())

        others = {}
        for mat in sorted(ga.PBR_MATERIAL_PRESETS):
            if mat == name:
                continue
            n = decode(derive(name, REF_SIZE, material=mat)["normal"]) * 2.0 - 1.0
            others[mat] = float(angular_error(n, truth).mean())
        # The strongest alternative, not the weakest: "generic" is a deliberate
        # compromise and is only mildly worse on stone, so demanding that every
        # preset be much worse would be demanding something untrue. What this
        # control has to prove is that the angular error responds to the relief
        # knob at all -- otherwise check [1] could never fail.
        best_wrong = max(others.values())
        check(f"{name} relief knob moves the measurement",
              best_wrong > 1.25 * good_err,
              "  ".join(f"{m} {e:.1f}deg" for m, e in others.items())
              + f"  (right preset {good_err:.1f}deg)")

        flipped = good_n.copy()
        flipped[..., 1] *= -1.0
        ferr = float(angular_error(flipped, truth).mean())
        check(f"{name} flipped green is worse", ferr > 1.25 * good_err,
              f"{ferr:.1f}deg vs {good_err:.1f}deg")

        # The pre-6w7.6 formula: the knob multiplied the per-pixel gradient
        # directly. Emulated by dividing the relief by the size, which is what
        # a size-locked constant would have had to do at this resolution.
        old = derive(name, REF_SIZE, strength=1.0 / REF_SIZE)
        old_n = decode(old["normal"]) * 2.0 - 1.0
        oerr = float(angular_error(old_n, truth).mean())
        check(f"{name} size-dependent slope is worse", oerr > 1.25 * good_err,
              f"{oerr:.1f}deg vs {good_err:.1f}deg")

        # Roughness weights the other way round: cavity-heavy is right for a
        # porous material and wrong for metal, so a preset swap must show up in
        # the correlation too, not only in the normals. Stone and wood happen to
        # want nearly the same recipe, so the control is that *some* alternative
        # is badly wrong -- which is the whole reason presets exist.
        good_corr = correlation(decode(good["rough"]), true_rough)
        alts = {m: correlation(decode(derive(name, REF_SIZE, material=m)["rough"]),
                               true_rough)
                for m in ga.PBR_MATERIAL_PRESETS if m != name}
        worst_corr = min(alts.values())
        check(f"{name} roughness recipe matters", worst_corr < good_corr - 0.2,
              f"own preset {good_corr:+.3f}, worst alternative "
              f"{worst_corr:+.3f} ({', '.join(f'{m} {c:+.2f}' for m, c in alts.items())})")

    return fails


def run_observations():
    """Report the calibration numbers, which is what the presets encode."""
    print("\nCalibration (no pass/fail):")
    for name, build in MATERIALS.items():
        alb, height, true_rough = build(size=REF_SIZE)
        truth = true_normal(height, BUMP_SCALE[name] * REF_SIZE)
        maps = ga.derive_pbr_maps(png(alb), tiling=True, material=name)
        n = decode(maps["normal"]) * 2.0 - 1.0
        err = angular_error(n, truth)
        rough = decode(maps["rough"])
        preset = ga.PBR_MATERIAL_PRESETS[name]
        print(f"  {name:6s} relief {preset['relief']:.4f}  weights {preset['rough']}  "
              f"mean {err.mean():5.2f}deg  p95 {np.percentile(err, 95):5.1f}deg  "
              f"rough corr {correlation(rough, true_rough):+.3f}  "
              f"std {rough.std():.3f}/{true_rough.std():.3f}")


def main():
    ap = argparse.ArgumentParser(
        description="Score the derived PBR maps against reference materials.")
    ap.add_argument("--verbose", action="store_true", help="keep INFO logs")
    ap.add_argument("--observe", action="store_true",
                    help="also report the calibration numbers")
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
    print("PASS: derived material maps match the reference materials.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
