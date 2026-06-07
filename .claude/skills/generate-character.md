# generate-character

Generate a pixel art character or enemy sprite via ComfyUI.

## When to use

- User asks to generate a character, enemy, NPC, player sprite, or boss for a 2D sidescroller game
- User provides a character description prompt

## How to use

Run the generator with the `pixart_character` workflow:

```bash
.venv/bin/python generate_asset.py "{prompt}" -w pixart_character
```

### Optional flags

- `-s {seed}` — fixed seed for reproducibility (e.g., `-s 12345`)
- `-p {N}` — palette colors (default 32, lower = more retro)
- `-o {dir}` — output directory (default `./outputs`)

### Example

```bash
.venv/bin/python generate_asset.py "armored knight warrior with silver sword and shield, standing confidently" -w pixart_character -s 42
```

## After running

1. The command produces 8 files: original, cropped, and 6 standard sizes (16x16, 32x32, 32x64, 64x32, 64x64, 128x128)
2. Read the generated images (prioritize `64x64` or `32x64` sizes for character review)
3. Show the user the result and ask if they want to:
   - Regenerate with a different seed
   - Refine the character prompt
   - Adjust palette colors
   - Generate additional characters (enemies, NPCs, items)

## Tips

- Include pose, clothing, accessories, and color details in the prompt for best results
- "front-facing pose, clear silhouette" helps produce game-ready sprites
- Try multiple seeds if the first result isn't great — random variation is common
