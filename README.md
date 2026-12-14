# sidescroll_image_tool

Pixel art asset generator for 2D sidescroller games. Sends workflows to a remote ComfyUI server, then post-processes the output (crop, resize, quantize) into game-ready sprites.

## What it does

- **Textures** -- seamless tileable ground/wall/background layers (SD1.5 + SeamlessTile)
- **Characters** -- pixel art character sprites in multiple sizes (SDXL + Pixel Art XL LoRA)
- **Animations** -- frame-by-frame character animations driven by ControlNet OpenPose
- **Video** -- image-to-video animation via HunyuanVideo 1.5 (GGUF-quantized, fits 10GB VRAM)
- **Godot export** -- `animations.json` metadata for direct import into Godot 4.x projects

## Quick start

```bash
# Install dependencies
uv sync

# Generate a texture
python generate_asset.py "dirt ground with grass tufts" -w texture_tile

# Generate a character
python generate_asset.py "medieval knight warrior" -w pixart_character

# Generate animation frames (walk, idle, attack)
python generate_animation.py "medieval knight" --generate-base --actions walk,idle,attack

# Generate animations with Godot metadata
python generate_animation.py "medieval knight" --generate-base --export-godot

# Generate video from a character image
python generate_video.py "character walking forward" --base-image outputs/knight_original.png
```

## ComfyUI Server Setup

This tool connects to a ComfyUI server over HTTP/WebSocket. The default address is
`192.168.1.151:8188` (the `7700x` machine on the home LAN). Override with `COMFYUI_ADDRESS`.

### Reaching the server from outside the home network

ComfyUI listens on the server only, and `192.168.1.151` is not routable from elsewhere, so
off the LAN you need an SSH tunnel. The same box has two ssh hosts in `~/.ssh/config`:
`7700x` (LAN address) and `7700x-remote` (public address). Tunnel through the latter:

```bash
./scripts/comfyui_tunnel.sh start          # forwards localhost:8188 -> 7700x-remote:8188
export COMFYUI_ADDRESS=localhost:8188      # the tools need no other change
python generate_asset.py "mossy rock" -w texture_tile

./scripts/comfyui_tunnel.sh status         # is it up, and does ComfyUI answer?
./scripts/comfyui_tunnel.sh stop

# or let the script own the tunnel's lifetime for a single command:
./scripts/comfyui_tunnel.sh run -- python scripts/validate_workflows.py
```

The forward binds `127.0.0.1` only, so nothing else on the local network can use it as a
proxy. Override the host or port with `COMFYUI_SSH_HOST`, `COMFYUI_TUNNEL_PORT`, and
`COMFYUI_REMOTE_PORT`.

`start` is a child of the shell that ran it, so if the command that needs the tunnel runs in
a different shell, prefer `run --` -- it opens the tunnel, sets `COMFYUI_ADDRESS`, runs the
command, and closes the tunnel again.

### Setting up a new ComfyUI server

**Docker** (recommended -- this is how the `7700x` server is set up):
```bash
# On the server machine, from a checkout of this repo:
docker build -t comfyui:local -f docker/comfyui/Dockerfile docker/comfyui
./run_comfyui.sh --build
```

The image is a thin pinned layer over ComfyUI; every model lives on the host under
`/AI/models/comfyui` and is bind-mounted in, so rebuilding or replacing the container
never touches the ~27 GB of weights. See
[docs/comfyui-setup.md - Quick Start (Docker)](docs/comfyui-setup.md#quick-start-docker).

**Automated** (bare metal, no Docker):
```bash
# On the server machine:
bash scripts/setup_comfyui_server.sh

# Over SSH:
ssh user@192.168.1.151 'bash -s -- --firewall' < scripts/setup_comfyui_server.sh
```

**Manual step-by-step:** [docs/comfyui-setup.md](docs/comfyui-setup.md)

Quick checklist for a bare Ubuntu machine with an NVIDIA GPU (the bare-metal path --
skip it if you used Docker above):

**1. Clone and install ComfyUI**
```bash
git clone https://github.com/Comfy-Org/ComfyUI.git ~/ComfyUI
cd ~/ComfyUI
python3 -m venv venv && source venv/bin/activate
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

**2. Start the server**
```bash
python main.py --listen 0.0.0.0 --port 8188 --force-fp16
```
The `--force-fp16` flag halves VRAM usage (critical on 10GB cards).

**3. Install custom nodes**
```bash
cd ~/ComfyUI/custom_nodes
git clone https://github.com/Comfy-Org/ComfyUI-Manager.git            # Manager
git clone https://github.com/Fannovel16/comfyui_controlnet_aux.git    # Pose estimation
git clone https://github.com/dimtoneff/ComfyUI-PixelArt-Detector.git  # Pixel art post-processing
git clone -b master https://github.com/spinagon/ComfyUI-seamless-tiling.git  # Seamless tiling
git clone https://github.com/city96/ComfyUI-GGUF.git                  # GGUF loaders (HunyuanVideo)
```
Run `pip install -r requirements.txt` inside `comfyui_controlnet_aux`, `ComfyUI-PixelArt-Detector`,
and `ComfyUI-GGUF`, then restart ComfyUI.

**4. Download models**

| Model | Location | Size |
|-------|----------|------|
| DreamShaper 8 (SD1.5) | `models/checkpoints/DreamShaper_8_pruned.safetensors` | 2 GB |
| ControlNet OpenPose fp16 | `models/controlnet/control_v11p_sd15_openpose_fp16.safetensors` | 1.4 GB |
| SDXL Base 1.0 | `models/checkpoints/SDXL/sd_xl_base_1.0.safetensors` | 6.9 GB |
| SDXL VAE | `models/vae/sdxl_vae_1.0.safetensors` | 330 MB |
| Pixel Art XL LoRA | `models/loras/pixel-art-xl-v1.1.safetensors` | 4 MB |
| HunyuanVideo 1.5 (GGUF Q4 + encoders) | `models/diffusion_models/`, `text_encoders/`, `vae/`, `clip_vision/` | 16 GB |

```bash
# Example (DreamShaper 8). --local-dir writes the file straight into the model
# folder, so nothing lands in the ~/.cache/huggingface/hub snapshot cache.
hf download Lykon/DreamShaper DreamShaper_8_pruned.safetensors \
    --local-dir ~/ComfyUI/models/checkpoints

# texture_tile.json references the pruned name and pixart/animation workflows
# reference the unpruned name, so keep both pointing at the same file:
ln -sf DreamShaper_8_pruned.safetensors ~/ComfyUI/models/checkpoints/DreamShaper_8.safetensors
```

See [docs/comfyui-setup.md](docs/comfyui-setup.md) for the exact download commands for every model.

**5. Open firewall and test**
```bash
# On the server (ComfyUI has no authentication, so scope it to the LAN):
sudo ufw allow from 192.168.1.0/24 to any port 8188 proto tcp

# From your dev machine:
curl http://192.168.1.151:8188

# Off the home LAN, tunnel instead (see "Reaching the server from outside"):
./scripts/comfyui_tunnel.sh start && curl http://localhost:8188
```

**6. Verify from this project**
```bash
export COMFYUI_ADDRESS="192.168.1.151:8188"
python generate_asset.py "test texture" -w texture_tile
```

### VRAM budget

| Workflow | Models loaded | VRAM |
|----------|--------------|------|
| Texture / Animation | SD1.5 + ControlNet | ~5-6 GB |
| Character | SDXL + LoRA + VAE | ~8-9 GB |
| Video | HunyuanVideo 1.5 (GGUF Q4) | ~8-10 GB |

**Never queue SD1.5 and SDXL workflows simultaneously** -- they will OOM on a 10GB card. ComfyUI unloads models between prompts, so sequential calls are fine. Same applies to HunyuanVideo — never queue video and SD workflows at the same time.

### Running as a service (optional)

See [docs/comfyui-setup.md](docs/comfyui-setup.md) for a ready-to-use systemd service file.

If you used Docker, skip the systemd service: the container runs with
`--restart unless-stopped`, so it comes back after a reboot on its own, and
`docker restart comfyui` is all you need otherwise.

## Usage

### Texture generation

```bash
python generate_asset.py "dirt ground with grass tufts" -w texture_tile
python generate_asset.py "stone brick wall with mortar cracks" -w texture_tile -p 16
```

### 3D surface materials

A side-scroller texture only has to repeat horizontally. A texture on a 3D
surface is sampled in both directions and is lit by the engine, so it needs a
flat non-directional albedo that wraps on both axes:

```bash
python generate_asset.py "weathered wooden plank" --surface
python generate_asset.py "rusty metal plate" --surface -s 42

# Verify it actually wraps on both axes
./scripts/check_tiling.py outputs/
```

`--surface` selects the `texture_3d` workflow (768x768, xy tiling) and the
`texture_3d` template (flat orthographic, no baked lighting). Pass `-w`,
`--template`, or `--tiling` to override any one part of it. See
[workflows/README.md](workflows/README.md#tiling-axes) for the axis semantics
and the measured seam numbers.

### Character generation

```bash
python generate_asset.py "goblin thief with green cloak" -w pixart_character
```

### Transparent sprites (`--alpha`)

By default every output is RGB: the model paints the sprite on a flat
near-white background and usually adds a drop shadow, so the game has to key
that out itself — which is how you get a pale halo around a sprite standing on
a dark tile.

```bash
python generate_asset.py "brave platformer hero" -w pixart_character --alpha
python generate_asset.py "goblin thief" -w pixart_character --alpha --alpha-tolerance 45
```

`--alpha` writes `*_alpha.png` (RGBA) plus RGBA size presets, and keeps the
RGB `_original.png` so you can re-key with a different tolerance without
paying for another generation. It also reinforces "flat solid background, no
drop shadow" in the prompt, because a matte cannot separate a shadow that is
painted into the silhouette.

The keyer removes only near-background regions *connected to the image edge*,
so a pale patch inside the sprite survives. Alpha is derived from how far each
edge pixel sits between the background colour and the subject colour, and the
colour is then unpremultiplied against the background — that is what removes
the halo, since the model's soft edge is literally a mix of subject and
background. Raise `--alpha-tolerance` if a fringe survives, lower it if the
sprite gets eaten. The threshold is automatically pulled back if the sprite
itself sits close to the background colour, so a low-contrast sprite is either
keyed correctly or left as RGB — it never comes back half-eaten. `--alpha` is
ignored for tiled textures, which must be opaque.

The `--alpha-band` pixels nearest the silhouette get a graded alpha rather
than a hard cut, and that gradient is what sheds the background: on soft
model-painted edges a hard cut (`--alpha-band 0`) leaves the old background
still painted on, at roughly half its original brightness. Keep the default
for anything the model painted. Use `--alpha-band 0` when the source already
has genuinely hard edges, where the band would only invent intermediate
values. Either way the size presets are a hard silhouette — a downscale has no
use for a matte, and semi-transparent pixels there multiply the number of
distinct colour/alpha pairs the sprite ships with.

A halo is invisible until the sprite is drawn over something dark, so there is
a gate that measures it against a known answer:

```bash
uv run scripts/check_alpha.py outputs/   # needs the project env
```

It composites a synthetic sprite over a known background, keys it, draws the
result over a dark level, and compares that against ground truth. It also
gates the `--alpha-band` tradeoff: the default band must beat a hard cut on
soft edges, and the shipped 32x32 preset must come back a hard silhouette
inside the palette budget at either band.

### PBR map sets (`--pbr`)

A 3D material wants more than an albedo: the engine also samples a normal map,
a roughness map, and usually height and ambient occlusion.

```bash
python generate_asset.py "mossy stone wall" --surface --pbr --pbr-material stone
python generate_asset.py "oak plank floor" --surface --pbr --pbr-material wood
python generate_asset.py "iron portcullis" --surface --pbr --pbr-material metal
python generate_asset.py "mossy stone wall" --surface --pbr --pbr-material stone --pbr-strength 2.0
python generate_asset.py "goblin thief" -w pixart_character --alpha --pbr
```

`--pbr` writes five maps at generation size — `_albedo`, `_normal`, `_rough`,
`_height`, `_ao` — alongside the usual outputs. `--surface` implies `--pbr`;
pass `--no-pbr` if you only want the albedo.

`--pbr-material` picks how bumpy the surface is and what drives its roughness.
It defaults to `generic`, which is tuned to be never *wrong* rather than ever
great; name the material when you know what it is:

| Preset | Relief | Roughness from | Why |
|--------|--------|----------------|-----|
| `generic` | 0.05 | detail + cavity + tone | Safe on an unknown surface |
| `stone` | 0.08 | cavity | Mortar grooves are deep; grime collects in them |
| `wood` | 0.04 | cavity + tone | Growth rings, less relief than stone |
| `metal` | 0.005 | tone | Nearly flat, and its recesses are *not* what makes it rough |

`--pbr-strength` then scales the preset's relief (default `1.0`). Relief is the
height of the tallest bump as a fraction of the tile, so the same preset reads
the same at 256px and 1024px — see the gate below, because that property is
what the number used to get wrong.

The maps are **derived locally from the albedo**, not generated by the GPU.
Depth-estimation nodes are installed on the server (`MiDaS`, `DepthAnythingV2`,
DSINE) but they fetch their models into the Hugging Face cache on first use,
which is the layout this deployment avoids. More importantly, estimated depth
varies smoothly across the whole image, so it cannot repeat on a tile border
and it invents large-scale bumps on a deliberately flat albedo — exactly the
two things `--surface` exists to prevent. Deriving from the albedo is
deterministic, costs no VRAM, and can be re-run at a different strength for
free.

Conventions, chosen to match Godot:

- Tangent-space normals, **+X right, +Y up (green-up / OpenGL), +Z out**. A
  green-down (DirectX) map lights the wrong side of every bump and is the
  single easiest thing to get wrong, so the gate asserts the direction rather
  than trusting it.
- Height is the albedo's luminance stretched to its 2nd/98th percentiles.
- The normal's tilt is `relief × image size × gradient`. The size factor is not
  decoration: the gradient is a difference between neighbouring *pixels*, so
  without it the apparent relief doubles every time the render size doubles and
  no single constant can serve two resolutions.
- Roughness comes from local detail, cavity and tone with the preset's weights,
  mapped into `0.40..0.95` — nothing generated here should look like a mirror.
  The older, narrower `0.55..0.95` compressed the spread to about half of what
  real materials have, which reads as a uniformly matte surface.
- AO is a cavity map: `1 − (dilate(height) − height)`, so crevices darken.
- With `--tiling` on, every filter wraps at the border, so the derived maps
  tile as well as the albedo does. With `--alpha`, the maps are derived from
  the **opaque** albedo — keying first would turn the key edge into a hard
  ring in the normal map.

```bash
uv run scripts/check_pbr.py              # needs the project env
uv run scripts/check_pbr.py --observe    # also report on real outputs/ albedos
uv run scripts/check_pbr_materials.py    # score the presets against references
uv run scripts/check_pbr_materials.py --observe  # print the calibration numbers
./scripts/check_tiling.py outputs/pbr_mat/*_{normal,height,rough,ao}.png
```

The derived height, rough and AO maps hold the albedo's seam ratio almost
exactly (0.19-0.23 where the albedo measured 0.20/0.24), because they are
smoothed versions of it. The **normal** map is the exception: it is a
derivative, and a derivative amplifies a step. Measured across the albedos in
`outputs/`, the normal's ratio is a median 7x the height map's — on a live
`--surface --pbr --pbr-material stone` run the albedo measured 0.20/0.24 and
its normal 0.65/**0.83**, over the gate's 0.75 limit on the y axis.

That is inherent, not a bug to tune out. Every filter in the derivation is
periodic, so nothing here *introduces* a seam, and the ratio is scale-free, so
no constant in the derivation can move it either — only a more periodic albedo
can. `check_pbr.py` [4] therefore asserts the normal's seam against its own
internal jumps (0.00x, because a wrapped derivative is continuous across the
border by construction), and `check_tiling.py` is the tool for the question
"did the model actually give me a tileable albedo", which is the question the
normal map's ratio is really reporting.

The gate builds albedos whose answer it knows (a sine field, a bright bump on a
mid-grey field) and checks the sign convention, that the normal really is the
gradient of the shipped height, that a flat albedo yields a neutral normal,
that all four maps wrap, and that the maps are byte-for-byte reproducible. It
is checked against deliberately broken maps too: flipping the green channel to
the DirectX convention, flipping red, swapping the axes, inverting the height
map, and shifting it by 3px each fail the checks they should.

`--observe` re-derives the maps from every albedo in `outputs/` and reports the
normal's wrap seam under both edge modes, which is where the wrapping filters
earn their keep. On the `--surface --pbr` wall texture above, wrapping held the
derived normal seam at 0.99× the map's own internal jumps while the plain
reflect-edged path pushed it to 1.64×. Where wrapping does not help, the albedo
itself is what fails to wrap — a derived map cannot be more periodic than the
pixels it came from, so run `check_tiling.py` on the albedo first.

#### Scoring the presets against ground truth

`check_pbr.py` can only prove the maps are *self-consistent*. Whether stone
actually looks like stone needs an answer to compare against, so
`check_pbr_materials.py` builds its own reference materials — stone, plank and
brushed plate, all from band-limited Fourier noise, so their true height and
roughness fields are known by construction and nothing third-party is
imported — and scores the derivation against them:

- **Normal accuracy**, as mean angular error against the true normal, divided
  by the best error *any* relief could reach for that albedo. The ratio is the
  point: recovering height from luminance is lossy, so a nonzero floor is
  expected and only the excess is the tool's fault. Measured 1.05 / 1.11 / 1.11
  for stone / wood / metal.
- **Resolution independence**, the acceptance test for the `× image size`
  factor above. The ratio must hold across 256, 512 and 1024; measured spread
  is 1.03–1.19, and pinning the slope to a constant instead blows it up to
  1.7–4.1.
- **Roughness correlation** with the true field, and its spread against the
  true standard deviation.

The honest result is metal: its roughness correlates only **+0.40** with
anything the albedo contains, because a brushed finish's roughness comes from
grain too fine to change the colour much. That is a limit of deriving from one
map, not a constant to tune, so the gate's floor for metal sits at 0.30 and the
preset leans on tone instead of cavity. Stone and wood reach **+0.94 / +0.84**.

Every check carries controls that must fail: the wrong preset, a flipped green
channel, and the old size-dependent slope are each measurably worse, and
swapping metal's weights for a porous material's drops its correlation to
−0.36. `--observe` prints the relief, weights and errors the presets encode.

### Output size and batches (`--size`, `--count`)

```bash
# A wide banner texture instead of the workflow's default square
python generate_asset.py "distant mountain silhouette" --size 768x256

# Four candidates to pick from, then keep the best
python generate_asset.py "goblin thief" -w pixart_character --count 4
python generate_asset.py "goblin thief" -w pixart_character --count 4 -s 100
```

`--size WxH` sets the generation size. Dimensions are rounded **up** to a
multiple of 64 (the VAE downsamples by 8, and SD1.5 was trained on 64px latent
blocks), and each side is capped at 2048. Both the latent image and any resize
nodes in the graph are patched, so the PNG on disk is really the size you
asked for — patching only the latent would change the composition and leave the
output at the node's hard-coded size.

Two workflows (`controlnet_animation`, `hunyuanvideo_i2v`) have no latent node:
their resolution follows the input image or video frame, so `--size` only moves
their resize nodes and a warning says so.

`--count N` generates N variants. Each gets its own seed and its own set of
files (`..._01_original.png`, `..._02_original.png`, …), so nothing is
overwritten. Pass `-s` and the seeds become `seed`, `seed+1`, … which makes the
whole batch reproducible. Variants are separate requests rather than a
`batch_size` bump, because the server returns one image per history entry and a
batch would only download the first.

```bash
uv run scripts/check_size.py   # --size reaches every size-bearing node
```

### Animation generation

```bash
# Generate base character + all animations
python generate_animation.py "knight warrior" --generate-base

# Specific actions only
python generate_animation.py "knight warrior" --base-image outputs/knight_original.png --actions walk,idle,attack

# With Godot export
python generate_animation.py "knight warrior" --generate-base --export-godot
```

### Video generation

```bash
# Generate video from a character image
python generate_video.py "character walking forward, smooth motion" --base-image outputs/knight_original.png

# With motion template
python generate_video.py "character idle, breathing" --base-image outputs/knight_original.png --template idle

# Custom frame count and FPS
python generate_video.py "character jumping" --base-image outputs/knight_original.png --frames 49 --fps 24
```

Video generation uses HunyuanVideo 1.5 I2V (GGUF Q4-quantized). Requires `--with-hunyuanvideo` during server setup. See [scripts/setup_comfyui_server.sh](scripts/setup_comfyui_server.sh) for install flags.

All outputs are saved in timestamped directories under `outputs/`:
```
outputs/20260614_120000_knight_warrior/
  animations.json           # Godot metadata (if --export-godot)
  idle/
    spritesheet_32x64.png
    32x64/
      frame_001_32x64.png
      frame_002_32x64.png
      ...
  walk/
    ...
```

### CLI reference

**generate_asset.py**
```
usage: python generate_asset.py [-h] [-w WORKFLOW] [-o OUTPUT_DIR] [-s SEED] [-p N]
                                [--tiling {none,x,y,xy}] [--template NAME] [--surface]
                                [--alpha] [--alpha-tolerance N] [--alpha-band N]
                                [--pbr | --no-pbr] [--pbr-material MATERIAL]
                                [--pbr-strength N] [--size WxH] [--count N] [-v] prompt

positional arguments:
  prompt                Asset description, e.g. 'pixel art sword'

options:
  -w, --workflow        Workflow: texture_tile, texture_3d, pixart_character
  -o, --output-dir      Output directory (default: ./outputs)
  -s, --seed            Fixed seed for reproducibility
  -p, --palette N       Max colors. Default 32 for pixel art, 256 for
                        --surface/--pbr materials. 0 disables quantization.
  --tiling {none,x,y,xy}
                        Which axes the texture must repeat on. Overrides the
                        workflow file; no-op on workflows with no tiling node.
  --template NAME       Prompt template instead of the workflow's default
  --surface             3D material preset: texture_3d workflow + template + xy tiling
  --alpha               Key out the background and write RGBA PNGs. Ignored for
                        tiled textures, which must stay opaque.
  --alpha-tolerance N   How close to the corner colour counts as background for
                        --alpha (default: 30/255)
  --alpha-band N        Width of the edge band --alpha grades to semi-transparent
                        values (default: 3). Use 0 for a hard cut on art that
                        already has hard edges.
  --pbr, --no-pbr       Derive albedo/normal/rough/height/ao maps from the
                        output. Implied by --surface; use --no-pbr to opt out.
  --pbr-material MATERIAL
                        Preset setting the bump relief and roughness recipe:
                        generic, metal, stone, wood (default: generic).
  --pbr-strength N      Scale the preset's bump relief (default: 1.0). Relief
                        is bump height as a fraction of the tile, so this does
                        not change with --size.
  --size WxH            Generation size, e.g. 512x256. Rounded up to a multiple
                        of 64; 64-2048 per side. Default: the workflow's own size.
  --count N             Generate N variants, each with its own seed and files
                        (default: 1)
  -v, --verbose         Debug logging
```

**generate_animation.py**
```
usage: python generate_animation.py [-h] [--base-image PATH] [--generate-base]
        [--actions ACTIONS] [--facing right|left] [-o OUTPUT_DIR]
        [-s SEED] [-p PALETTE] [--denoise D] [--control-strength S]
        [--export-godot] [-v] prompt

options:
  --base-image          Path to base character image
  --generate-base       Generate base character first (requires pixart_character workflow)
  --actions             Comma-separated actions (default: walk,idle,attack,jump,hurt,death)
  --facing              "right" or "left" (default: right)
  --export-godot        Write animations.json for Godot 4.x
  --denoise             img2img denoise 0.3-0.6 (default: 0.45)
  --control-strength    ControlNet strength 0.5-1.0 (default: 0.8)
```

**godot_export.py**
```
usage: python godot_export.py output_dir

Generates animations.json for a timestamped output directory.
```

**generate_video.py**
```
usage: python generate_video.py [-h] [--base-image PATH] [--template TPL]
        [--frames N] [--fps N] [--steps N] [--cfg CFG]
        [-o OUTPUT_DIR] [-s SEED] [-w WORKFLOW] [-v] prompt

options:
  --base-image          Path to base character/image frame
  --template            Motion template: walk, idle, attack, jump, custom
  --frames              Number of frames (default: 49)
  --fps                 Frames per second (default: 24)
  --steps               Sampler steps (default: 20)
  --cfg                 Guidance scale (default: 7.0)
  -w, --workflow        Workflow name (default: hunyuanvideo_i2v)
```

## Architecture

```
┌─────────────────────┐     HTTP/WebSocket     ┌──────────────────────┐
│  This project       │  ───────────────────►  │  ComfyUI server      │
│                     │                        │                      │
│  generate_asset.py  │                        │  SD1.5 / SDXL        │
│  generate_animation │                        │  ControlNet          │
│  pose_library.py    │                        │  Custom nodes        │
│  godot_export.py    │                        │                      │
└─────────────────────┘                        └──────────────────────┘
         │                                        │
         │  Download PNG                          │  Generate PNG
         ▼                                        │
   Post-processing                               (GPU)
   - crop to subject
   - nearest-neighbor resize
   - median-cut quantization
         │
         ▼
   outputs/{timestamp}_{name}/
     └── {action}/
           spritesheet_32x64.png
           32x64/frame_001_32x64.png
           ...
```

**Workflow files** (`workflows/`) define the ComfyUI node graphs. Each has a `_meta` block that tells the CLI which nodes to inject prompts/seeds into. See [workflows/README.md](workflows/README.md) for format details.

**Post-processing pipeline:**
1. **Alpha** (with `--alpha`) -- border-connected background key with unpremultiplied colour
2. **Crop** -- detects subject bounding box from corner-sampled background color
3. **PBR** (with `--pbr`) -- derives normal/height/rough/ao from the opaque albedo
4. **Resize** -- nearest-neighbor downscale to target pixel-art sizes (a smooth,
   wrap-aware downscale for a 3D material, see below)
5. **Quantize** -- median-cut color reduction (32 colors for pixel art, 256 for
   a 3D material) to force discrete palettes

The PBR step runs at generation size, before the resize presets, and always
reads the opaque albedo so a key edge cannot become a ring in the normal map.
For a 3D material it also writes a **game-ready set** at the shipped size
(`*_128x128_normal.png` and friends), derived from the *downscaled* albedo --
see the next section for why that order matters.

### Pixel-art post-processing is wrong for 3D materials

Steps 4 and 5 exist to make pixel art: a nearest-neighbour downscale keeps
block edges crisp, and median-cut to 32 colours turns a muddy SD gradient into
discrete retro steps. Applied to a 3D material albedo -- which is a
photographic surface, not a sprite -- both of them destroy it. 32 colours
collapse a smooth stone gradient into flat bands that read as wood grain, and
nearest-neighbour aliases on the downscale. This is what made the first cave
wall textures unusable: the generations were fine, the post-processing was not.

So a material (`--surface`, or any `--pbr` run using the `texture_3d` template)
gets `MATERIAL_PALETTE` (256) and a smooth downscale instead. The smooth path
has to be told the image wraps: a filtering resampler reads past the border,
where Pillow clamps rather than repeating, and that bias alone reopens the seam
the generator just removed. An exact integer factor uses `Image.reduce()`, a box
average over whole cells, which is continuous across the border by construction;
anything else pads with the image's own wrapped edges before filtering.

Measured on a 512px sandstone albedo, the 128px preset's wrap jump went from
36.5 (nearest, 32 colours) to 21.4, and the 16px preset from 33.2 to 12.2. The
128px preset now passes `check_tiling.py` on both axes, which it previously
failed. Override the palette with `-p` if you want a deliberately chunky
material, and use `-p 0` to skip quantization entirely.

### A 3D material below 128px cannot tile, so it is not written

The smooth downscale fixes the *seam* sub-gate at every size, but not the
*edge-vs-interior ratio* sub-gate, and no palette fixes that. Re-measured on the
shipped cave-crawler rock set at each preset, with the palette as the only
variable:

| Preset | 256 colours | 32 colours |
|--------|-------------|------------|
| 16x16  | fails x, y  | fails x, y |
| 32x32  | fails x, y  | fails x, y |
| 64x64  | fails x     | fails x    |
| 128x128| passes      | passes     |

Identical verdicts at 256 and 32 colours, so this is a resolution limit, not a
quantization one: at 16px a 768px source is averaged over 48px blocks, so an
edge block and its opposite are simply different content and the seam stops
being just another internal jump. Material mode therefore skips the presets
below `MATERIAL_MIN_PRESET` (128) and says so in the log, rather than leaving
files in the folder that a consumer would have to know not to use. Ship the
128px albedo and let the engine mipmap it. Pixel-art runs are unchanged and
still get all six presets.

## Project structure

```
generate_asset.py        - Texture/character generation
generate_animation.py    - Animation frame generation via ControlNet
generate_video.py        - Video generation via HunyuanVideo I2V
pose_library.py          - OpenPose skeleton definitions and rendering
godot_export.py          - animations.json metadata generator
scripts/
  setup_comfyui_server.sh   - Automated ComfyUI server installation
  verify_comfyui_server.sh  - Server health check / model verification
  validate_workflows.py     - Check workflows/ against the live server's node schemas
  check_tiling.py           - Measure whether a texture really wraps on each axis
  check_alpha.py            - Gate the --alpha keyer against a known-answer sprite
  check_pbr.py              - Gate the derived PBR maps (sign convention, wrapping)
  check_pbr_materials.py    - Score the PBR presets against reference materials
  check_size.py             - Gate --size/--count against every workflow graph
  wait_comfyui.sh           - Block until the server's HTTP API answers
run_comfyui.sh           - Start ComfyUI on the server (docker run, no compose)
docker/comfyui/          - Dockerfile for the ComfyUI image (no official image exists)
workflows/               - ComfyUI workflow JSON files
  texture_tile.json      - SD1.5 + SeamlessTile workflow
  pixart_character.json  - SDXL + Pixel Art XL LoRA workflow
  controlnet_animation.json - SD1.5 + ControlNet OpenPose workflow
  hunyuanvideo_i2v.json  - HunyuanVideo 1.5 image-to-video (GGUF Q4)
docs/
  comfyui-setup.md       - ComfyUI server installation guide
  godot-integration.md   - Godot 4.x import guide with GDScript loaders
.claude/skills/          - Agent playbooks: generate-texture (2D),
                           generate-3d-material (PBR), generate-character,
                           generate-animation
```

## Notes for AI agents

`.claude/skills/` holds the per-task playbooks and is the canonical copy — keep
it in the repo so the guidance travels with the code. The user-level skill
`~/.copilot/skills/game-asset-search/SKILL.md` decides *whether* to generate
locally or pull a free web asset; it lives outside this repo, so treat these
files as the source of truth for *how*. When you change a workflow, a flag, or a
measured limitation here, update the skill too, or it will send the next session
down a dead end.

The two limitations worth knowing before starting a 3D game are documented in
[.claude/skills/generate-3d-material.md](.claude/skills/generate-3d-material.md):
`texture_tile` tiles on **x only** (use `--surface`, which is `texture_3d` +
`--tiling xy`), and the tiling gate must be run at the resolution the game
actually loads, not at the generator's 768px output.

## Godot integration

See [docs/godot-integration.md](docs/godot-integration.md) for:
- `AnimationLoader` GDScript class (reads `animations.json`)
- `CharacterSprite` node (drop-in Sprite2D with animation control)
- Project settings for crisp pixel art rendering

## Dependencies

Python 3.12+ with:
- `pillow` -- image processing
- `numpy` -- array operations
- `opencv-python-headless` -- pose estimation
- `websocket-client` -- ComfyUI WebSocket communication
- `fastapi`, `uvicorn` -- (optional, for future API server)

Install with `uv sync` or `pip install -r requirements.txt`.

## Environment

| Variable | Default | Description |
|----------|---------|-------------|
| `COMFYUI_ADDRESS` | `192.168.1.151:8188` | ComfyUI server host:port (`localhost:8188` when tunnelling) |
| `COMFYUI_SSH_HOST` | `7700x-remote` | ssh host used by `scripts/comfyui_tunnel.sh` |
