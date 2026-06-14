# generate-animation

Generate animation frames (walk, attack, jump, etc.) for a pixel art character.

## When to use

- User asks to generate animation frames, sprite sheets, or character animations
- User provides a character description and wants walk/attack/idle/etc. frames
- User has a base character image and wants to animate it

## How to use

### With existing base character image

```bash
.venv/bin/python generate_animation.py "brave knight warrior" --base-image outputs/20260613_120000_brave_knight_warrior_original.png --actions walk,idle,attack
```

### Generate base character first, then animate

```bash
.venv/bin/python generate_animation.py "brave knight warrior" --generate-base --actions walk,idle,attack,jump,hurt,death
```

### Optional flags

- `--actions walk,idle,attack` — which animations to generate (default: all)
- `--facing left` — mirror poses for left-facing character
- `-s {seed}` — fixed base seed (incremented per frame)
- `-p {N}` — palette colors (default 32)
- `--denoise 0.45` — img2img denoise (0.3-0.6, lower = more consistent)
- `--control-strength 0.8` — ControlNet influence (0.5-1.0)
- `-o {dir}` — output directory (default `./outputs`)

### Available actions

| Action | Frames | FPS | Description |
|--------|--------|-----|-------------|
| `idle` | 3 | 8 | Subtle breathing/weight shift |
| `walk` | 4 | 8 | Walk cycle, facing right |
| `attack` | 6 | 10 | Sword swing attack |
| `jump` | 4 | 8 | Crouch → leap → peak → land |
| `hurt` | 3 | 10 | Recoil → double over → recover |
| `death` | 4 | 8 | Stagger → fall → sprawl → still |

## After running

1. Output directory structure:
   ```
   outputs/20260613_120000_character_name/
     poses/                  # Rendered skeleton images
       walk/
         walk_001.png ...
       idle/
         idle_001.png ...
     walk/                   # Generated frames
       frame_001_raw.png
       frame_001_cropped.png
       32x64/
         frame_001_32x64.png
         ...
       spritesheet_32x64.png
     idle/
       ...
   ```

2. Review the sprite sheets (prioritize `32x64` or `64x64` sizes)
3. Show the user the results and ask if they want to:
   - Regenerate with different seed
   - Adjust denoise level (lower = more consistent, higher = more variation)
   - Adjust control strength (lower = less pose adherence)
   - Generate additional actions
   - Generate with different facing direction

## Tips

- Use `--denoise 0.35` for maximum character consistency (less variation between frames)
- Use `--denoise 0.55` for more dynamic poses (more variation, less consistent)
- If frames look too similar, increase denoise
- If character looks different between frames, decrease denoise
- Pose skeletons are saved in `poses/` subdirectory for debugging
