# generate-3d-material

Generate a PBR material set (albedo + normal + roughness + height + AO) for a
**3D** surface: it must wrap on both axes and carry no baked lighting.

## When to use

- The game is 3D (or 2.5D with lit geometry) and needs wall / floor / ceiling /
  terrain materials.
- A texture must tile in **both** directions. The 2D `texture_tile` workflow
  tiles on **x only** — using it for a 3D surface gives a visible seam along one
  axis.

Do **not** use this for pixel-art sprites or side-scroller backgrounds; use
`generate-texture` / `generate-character` for those.

## Command

```bash
.venv/bin/python generate_asset.py "grey granite rock material, rough weathered stone surface" \
    --surface --pbr --pbr-material stone --tiling xy --size 128x128 --count 16
```

`--surface` selects the `texture_3d` workflow + template and `--tiling xy`.
`--pbr` derives the extra maps; `--pbr-material` picks the roughness/height
presets and is one of `generic`, `metal`, `stone`, `wood` — there is **no**
`rock`. `--size` needs the `WIDTHxHEIGHT` form (a bare `512` is an error).

## The workflow that actually works

1. **Run 16 seeds and expect to reject most.** The SD1.5 material template
   produces manufactured patterns — pavers, parquet, corduroy, voronoi tiles,
   diagonal planks — far more often than natural stone, regardless of wording.
   Seeds control quality; wording controls style, and only some wordings land.
   `"grey granite rock material, rough weathered stone surface"` has worked.
   `"natural grey granite rock face, solid continuous stone mass"` produced only
   stripes and crackle.
2. **Look at a contact sheet, not 16 files.** Tile each candidate 2x2 at the
   shipped size in one image and reject the pattern-y ones in a single view.
3. **Gate at the size the game loads, not the generator's size.** This is the
   trap: a texture can pass 16/16 axes at the 768px source and still fail at
   128px, because downscaling makes opposite edge blocks into different content.
   Downscale first, then check:

   ```bash
   .venv/bin/python scripts/check_tiling.py path/to/*.png
   ```

4. **Derive the maps from the downscaled albedo, not from the full-res one.**
   A normal map is a derivative image: downscaling it averages neighbouring
   normals, which is not the same as the normal map of the downscaled height
   field, and the averaging differs at the wrap border from the interior.
   Deriving after the resize took a failing wall normal from ratio 0.90 to 0.75
   OK. Derive height from the *unquantized* downscale (`palette=0`) so median-cut
   banding doesn't become fake steps.

   ```python
   from generate_asset import resize_image, derive_pbr_maps, MATERIAL_PALETTE
   albedo = resize_image(raw, 128, 128, MATERIAL_PALETTE, smooth=True)
   maps = derive_pbr_maps(resize_image(raw, 128, 128, 0, smooth=True), material='stone')
   ```

5. **Sanity-check coverage.** A texture with holes looks fine in a thumbnail.
   Measure the share of near-black pixels (`max(r,g,b) < 20`); above ~10% means
   the art has voids and should be rejected.

## Post-processing gotchas

- Material mode already uses a 256-colour palette and a smooth resample. The
  pixel-art path (32 colours, nearest-neighbour) destroys a 3D albedo: the
  gradients collapse into flat bands that read as wood grain. Don't force `-p 32`
  on a material.
- Any resample must be seam-preserving. A filtering resampler reads past the
  border where Pillow *clamps* instead of wrapping, which reopens the seam the
  generator removed. `resize_image(..., smooth=True)` handles this (exact
  integer factor → `Image.reduce`, otherwise wrap-pad + LANCZOS + crop).
- Tiled output skips `crop_to_subject()` on purpose — cropping shifts the
  wrapped edge off the border.
- Normal and roughness are linear data: never quantize them, and tag them
  `NoColorSpace` in the engine. Only the albedo is sRGB.
- Derived normals are green-up / OpenGL, which is what three.js and Godot expect.

## Server

Check with `curl -s -m 5 http://192.168.1.151:8188/system_stats`. If it's down,
start it with `./run_comfyui.sh` — **not** `docker start comfyui` alone (that
works now, but `run_comfyui.sh` is the source of truth for the flags). It blocks
until the API answers; `scripts/wait_comfyui.sh --quick` is a one-shot probe for
scripts. Never queue SD1.5 and SDXL workflows simultaneously on the 10GB card.
