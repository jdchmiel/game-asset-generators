# generate-texture

Generate a tileable sidescroll background texture via ComfyUI.

## When to use

- User asks to generate a background texture, ground layer, wall, tile, or environment asset for a 2D sidescroller game
- User provides a texture description prompt

## How to use

Run the generator with the `texture_tile` workflow:

```bash
.venv/bin/python generate_asset.py "{prompt}" -w texture_tile
```

### Optional flags

- `-s {seed}` — fixed seed for reproducibility (e.g., `-s 12345`)
- `-p {N}` — palette colors (default 32, lower = more retro)
- `-o {dir}` — output directory (default `./outputs`)

### Example

```bash
.venv/bin/python generate_asset.py "dark cave ceiling with stalactites and moss patches" -w texture_tile -s 998877
```

## After running

1. The command produces 8 files: original, cropped, and 6 standard sizes (16x16, 32x32, 32x64, 64x32, 64x64, 128x128)
2. Read the generated images (prioritize `64x64` or `32x64` sizes for character review)
3. Show the user the result and ask if they want to:
   - Regenerate with a different seed
   - Refine the prompt
   - Adjust palette colors
