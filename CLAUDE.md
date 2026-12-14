# Project Instructions for AI Agents

This file provides instructions and context for AI coding agents working on this project.

<!-- BEGIN BEADS INTEGRATION v:1 profile:minimal hash:ca08a54f -->
## Beads Issue Tracker

This project uses **bd (beads)** for issue tracking. Run `bd prime` to see full workflow context and commands.

### Quick Reference

```bash
bd ready              # Find available work
bd show <id>          # View issue details
bd update <id> --claim  # Claim work
bd close <id>         # Complete work
```

### Rules

- Use `bd` for ALL task tracking — do NOT use TodoWrite, TaskCreate, or markdown TODO lists
- Run `bd prime` for detailed command reference and session close protocol
- Use `bd remember` for persistent knowledge — do NOT use MEMORY.md files

## Session Completion

**When ending a work session**, you MUST complete ALL steps below. Work is NOT complete until `git push` succeeds.

**MANDATORY WORKFLOW:**

1. **File issues for remaining work** - Create issues for anything that needs follow-up
2. **Run quality gates** (if code changed) - Tests, linters, builds
3. **Update issue status** - Close finished work, update in-progress items
4. **PUSH TO REMOTE** - This is MANDATORY:
   ```bash
   git pull --rebase
   bd dolt push
   git push
   git status  # MUST show "up to date with origin"
   ```
5. **Clean up** - Clear stashes, prune remote branches
6. **Verify** - All changes committed AND pushed
7. **Hand off** - Provide context for next session

**CRITICAL RULES:**
- Work is NOT complete until `git push` succeeds
- NEVER stop before pushing - that leaves work stranded locally
- NEVER say "ready to push when you are" - YOU must push
- If push fails, resolve and retry until it succeeds
<!-- END BEADS INTEGRATION -->


## Build & Test

```bash
uv sync                              # Install dependencies
python generate_asset.py "test" -w texture_tile   # Smoke test (needs ComfyUI server)
python generate_asset.py "test" --surface         # 3D material (xy tiling) smoke test
python generate_asset.py "test" -w pixart_character --alpha  # RGBA output smoke test
python generate_animation.py "test" --generate-base --actions idle  # Animation smoke test
./scripts/validate_workflows.py      # Check every workflow against the server's node list
./scripts/check_tiling.py outputs/   # Measure whether textures really wrap on both axes
uv run scripts/check_alpha.py outputs/   # Key a known sprite and measure the residual halo
python generate_asset.py "test" --surface --pbr   # PBR map set smoke test
uv run scripts/check_pbr.py          # Gate the derived PBR maps (needs the project env)
```

No test suite yet. Manual smoke tests against the ComfyUI server are the quality gate.
`check_alpha.py` and `check_pbr.py` import `generate_asset`, so they need the project env
(`uv run` or `.venv/bin/python`); the other two scripts only need numpy/PIL.

## Architecture Overview

**Client-server model:** Python CLI scripts on the dev machine send ComfyUI workflows to a remote GPU server and download the results.

- **`COMFYUI_ADDRESS`** env var (default `192.168.1.151:8188`) controls the server target
- Workflows are JSON files in `workflows/` with a `_meta` block describing injectable nodes (prompt, seed, latent size)
- See [workflows/README.md](workflows/README.md) for workflow file format and `_meta` schema

### Generation pipeline

1. Load workflow JSON, inject prompt/seed into designated nodes
2. Queue via HTTP POST to `/prompt`, listen on WebSocket for completion
3. Download generated image from `/view`
4. Post-process: crop to subject → resize (nearest-neighbor) → quantize (median-cut, 32 colors)
5. Save original + cropped + all resolution presets (16x16 through 128x128)

### Animation pipeline

1. Generate or load a base character image
2. Render pose skeletons from `pose_library.py` definitions
3. For each frame: upload base image + pose to ComfyUI, run img2img with ControlNet OpenPose
4. Post-process each frame (crop, resize, quantize)
5. Assemble sprite sheets (horizontal strips) per action per size
6. Optionally export `animations.json` via `godot_export.py`

### ComfyUI server

- **Address:** `192.168.1.151:8188` (10GB VRAM, 16GB RAM)
- **Flag:** `--force-fp16` (halves VRAM usage)
- **Models:** DreamShaper 8 (SD1.5), SDXL Base + Pixel Art XL LoRA, ControlNet OpenPose fp16
- **VRAM constraint:** Never load SD1.5 and SDXL simultaneously (~5-6GB each, OOM risk)
- **Setup guide:** [docs/comfyui-setup.md](docs/comfyui-setup.md)

### Key files

| File | Purpose |
|------|---------|
| `generate_asset.py` | Texture/character generation CLI |
| `generate_animation.py` | Animation frame generation CLI |
| `pose_library.py` | Pose skeleton definitions and rendering |
| `godot_export.py` | `animations.json` metadata generator |
| `workflows/*.json` | ComfyUI workflow definitions |
| `scripts/validate_workflows.py` | Check workflow node names/inputs against the live server |
| `scripts/check_tiling.py` | Measure per-axis seam quality of generated textures |
| `scripts/check_alpha.py` | Key a synthetic sprite and measure the halo a game engine would draw |
| `scripts/check_pbr.py` | Gate the derived PBR maps: normal sign convention, wrapping, determinism |
| `docs/comfyui-setup.md` | Server installation guide |
| `docs/godot-integration.md` | Godot 4.x import guide |

## Conventions & Patterns

- **No abstractions for one-shot ops** -- each CLI script is self-contained
- **Workflow files** live in `workflows/` with `_meta` blocks (not hardcoded in Python)
- **Output naming:** `{timestamp}_{safe_prompt}_{size}.png` in `outputs/`
- **Animation output:** `outputs/{timestamp}_{character}/{action}/spritesheet_{w}x{h}.png`
- **Pose library** defines actions as arrays of skeleton poses with FPS metadata
- **Tiling is per-axis** -- `SeamlessTile`/`MakeCircularVAE` take `enable` (both axes), `x_only`, `y_only`, `disable`. `--tiling` rewrites every tiling node so the pair agrees. Tiled output skips `crop_to_subject()`, which would shift the wrapped edge off the border
- **Alpha is derived, never blurred** -- `--alpha` grades edge pixels by colour distance from the background and then unpremultiplies against it. Blurring a binary mask invents a coverage value, which leaves the old background as a halo. The background threshold is capped at half the subject's own measured contrast, so a low-contrast sprite is refused rather than eaten. `crop_to_subject()`/`resize_image()` preserve an existing alpha instead of flattening it
- **PBR maps are derived locally, never by a depth node** -- `--pbr` builds normal/height/roughness/AO from the albedo in `derive_pbr_maps()`. ComfyUI's depth estimators (MiDaS, DepthAnything, DSINE) fetch ONNX models into the Hugging Face cache on first use, which this deployment keeps empty, and estimated depth cannot repeat on a tile border. Normals are tangent-space with **+Y up** (OpenGL/Godot green-up): `N = (-dh/dx, +dh/drow, 1)`, encoded `N*0.5+0.5`. Maps are derived from the **opaque** albedo even when `--alpha` is on, or the key edge becomes a hard ring in the normal map. `--surface` implies `--pbr` unless `--no-pbr` is passed
- **All tracking via beads** -- `bd ready`, `bd create`, `bd close`
