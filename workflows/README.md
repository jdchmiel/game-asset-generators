# Workflows

Each `.json` file in this directory is a ComfyUI workflow that `generate_asset.py` can invoke.

## Structure

Each workflow file is a standard ComfyUI API-format workflow with a top-level `_meta` block:

```json
{
  "_meta": {
    "name": "my_workflow",
    "description": "What this workflow is good at",
    "prompt_node": "NODE_ID",       // CLIPTextEncode node for positive prompt
    "seed_node": "NODE_ID",          // KSampler node (to set seed)
    "seed_field": "seed",            // Field name for seed: "seed" (KSampler) or "noise_seed" (KSamplerAdvanced)
    "latent_node": "NODE_ID",        // EmptyLatentImage node (to set width/height)
    "prompt_template": "texture",    // Which prompt template to use ("texture" or "character")
    "preferred_min": 512,            // Min generation size (512 for SD1.5, 1024 for SDXL)
    "default_resolution": null       // Optional default generation size
  },
  "1": { "inputs": {...}, "class_type": "...", "_meta": {...} },
  ...
}
```

### `_meta` fields

| Field | Required | Default | Description |
|-------|----------|---------|-------------|
| `name` | yes | - | Workflow identifier (must match filename) |
| `description` | yes | - | Human-readable description |
| `prompt_node` | yes | - | Node ID of the positive `CLIPTextEncode` |
| `seed_node` | yes | - | Node ID of the sampler (`KSampler` or `KSamplerAdvanced`) |
| `seed_field` | no | `"seed"` | Use `"noise_seed"` for `KSamplerAdvanced` |
| `latent_node` | no | - | Node ID of `EmptyLatentImage` (for resolution overrides) |
| `prompt_template` | no | `"texture"` | Which prompt template to use (`"texture"`, `"texture_3d"`, `"character"`, `"animation"`) |
| `preferred_min` | no | `512` | Min gen size: `512` for SD1.5, `1024` for SDXL |

Any `SeamlessTile` / `MakeCircularVAE` node in a workflow is rewritten by
`generate_asset.py --tiling`, so tiling nodes do not need to be declared in
`_meta`. Their baked-in `tiling` value is the default when the flag is omitted.

`generate_asset.py --size` likewise finds size-bearing nodes by `class_type`
(`RESIZE_NODES` in `generate_asset.py`) rather than by `_meta`, and patches them
alongside `latent_node`. If a new workflow resizes through a node class that is
not listed there, add it to `RESIZE_NODES` -- otherwise `--size` changes the
composition while the file on disk stays at the node's baked-in size.
`uv run scripts/check_size.py` fails when a size-bearing node is left behind.

### Animation workflow `_meta` fields

Workflows used by `generate_animation.py` have additional `_meta` fields:

| Field | Required | Default | Description |
|-------|----------|---------|-------------|
| `mode` | yes | - | `"animation"` — marks as animation workflow |
| `denoise` | no | `0.45` | img2img denoise level |
| `controlnet_strength` | no | `0.8` | ControlNet OpenPose strength |
| `controlnet_node` | yes | - | Node ID of `ControlNetApply` |
| `controlnet_model_node` | yes | - | Node ID of `ControlNetLoader` |
| `image_encode_node` | yes | - | Node ID of base image `LoadImage` |
| `vae_node` | yes | - | Node ID of `VAELoader` |

### Mesh workflow `_meta` fields

Workflows run by `generate_model.py` (image → 3D mesh) carry a different set, and
refuse to run anywhere else: the script rejects a workflow whose `mode` is not
`"mesh"`, because a mesh graph has no prompt node to fill.

| Field | Required | Default | Description |
|-------|----------|---------|-------------|
| `mode` | yes | - | `"mesh"` — marks as image-to-3D workflow |
| `port` | no | - | Host port of the ComfyUI image that has these nodes. `generate_model.py` and `validate_workflows.py` keep the *host* from `COMFYUI_ADDRESS` and swap only the port, so the SSH tunnel keeps working. Same idea as `address`, which overrides both for a different machine. |
| `image_node` | yes | - | Node ID of the `LoadImage` the source render is uploaded into |
| `model_node` | yes | - | Node ID of the mesh-model loader |
| `seed_node` | yes | - | Node ID whose `seed`/`steps`/`guidance_scale` the CLI patches |
| `export_node` | yes | - | Node ID of the file-writing node; its `filename_prefix` is rewritten to a unique per-run value so the output name is predictable |
| `output_format` | no | `glb` | File extension the export node writes |

**The mask is the alpha channel of the uploaded render.** ComfyUI's `LoadImage`
exposes the uploaded file's alpha as its *second* output, so wiring
`["<image_node>", 1]` into a mesh node's `mask` input needs no extra node and no
second upload. Polarity comes from the node's own code
(`hy3dgen/shapegen/models/conditioner.py` does `image = image * mask`), so
**1 = subject, 0 = background**.

What the mask is good for, and what it is not: it stops the model conditioning on
the backdrop's *appearance*. It does **not** stop the model reconstructing the
backdrop as geometry. An A/B at the same seed found a backdrop artifact with the
mask on *and* with `--no-mask`, just a different shape: measuring the share of
surface area inside one tenth of the depth axis, the masked mesh reached 29% and
laid 23% of its surface across the four side faces (a box), while the unmasked
mesh reached 59% in one depth slice and 0.2% on the side faces (a single sheet).
Expect one or the other and plan to delete it: `generate_model.py`'s mesh gate
measures both (`shell` in the sidecar: `worst_tenth`, `area_at_min`,
`area_at_max`) because a bounding box cannot -- a sheet often sits *inside* the
box, behind a sword tip that claims the extreme vertex.

`generate_model.py` still always builds that alpha (by keying the flat background,
or by reusing the render's own `--alpha` matte) -- see `prepare_mesh_input()`.

Two things the API forces on mesh graphs, both learned from the live server
rather than from docs:

- The top-level `_meta` block must be popped before POSTing to `/prompt`.
  ComfyUI treats every top-level key as a node and fails the whole queue with
  `Node 'ID #_meta' has no class_type`.
- `Hy3DGenerateMesh` outputs `HY3DLATENT`, not a mesh. The octree latent must go
  through `Hy3DVAEDecode` (fed the loader's *second* output) before anything
  that accepts `TRIMESH`.

## Adding a new workflow

1. In ComfyUI web UI, set up your workflow with the desired model and nodes
2. Click **Manage** → **Export API Format** (or use the developer export)
3. Paste the JSON into a new file, e.g. `workflows/my_workflow.json`
4. Add the `_meta` block at the top level
5. Fill in the correct node IDs by matching the exported JSON:
   - `prompt_node` = the `"CLIPTextEncode"` node for your positive prompt
   - `seed_node` = the `"KSampler"` or `"KSamplerAdvanced"` node
   - `seed_field` = `"seed"` for KSampler, `"noise_seed"` for KSamplerAdvanced
   - `latent_node` = the latent size node (`"EmptyLatentImage"` or `"EmptySD3LatentImage"`)
6. Set `preferred_min` to `1024` for SDXL-based workflows, `512` for SD1.5 (or omit for 512)
7. Add a `prompt_template` entry in `generate_asset.py` if you need a new template
8. Done — it will appear in `--help` and be available with `-w my_workflow`

## Current workflows

| Workflow | Model | Use case |
|----------|-------|----------|
| `texture_tile` | DreamShaper 8 (SD1.5) | Seamless x-tiling ground/background textures |
| `texture_3d` | DreamShaper 8 (SD1.5) | Flat-albedo materials that tile on both axes, for 3D surfaces |
| `pixart_character` | SDXL + pixel-art LoRA | Pixel art characters and enemies |
| `controlnet_animation` | DreamShaper 8 (SD1.5) + ControlNet OpenPose | img2img animation frames with pose control |
| `hunyuanvideo_i2v` | HunyuanVideo 1.5 (GGUF Q4) | Image-to-video animation via diffusion |
| `photoreal_character` | SDXL base | Non-pixel-art character renders: billboards and image-to-3D input |
| `character_3d` | Hunyuan3D-2 shape DiT (needs `comfyui:3d`) | One character render in, GLB mesh out |

## Tiling axes

`SeamlessTile` (wraps the model's attention) and `MakeCircularVAE` (wraps the
VAE decode) each take a `tiling` enum: `enable`, `x_only`, `y_only`, `disable`.
`enable` means **both** axes; there is no separate `xy` value.

`generate_asset.py --tiling {none,x,y,xy}` rewrites every tiling node in the
loaded graph, so both nodes always agree. Mismatched settings leave a visible
seam on one axis.

| CLI | Node value | Use for |
|-----|-----------|---------|
| `none` | `disable` | One-off props, no repeat |
| `x` | `x_only` | Side-scroller level strips (the `texture_tile` default) |
| `y` | `y_only` | Vertical scrolls (waterfalls, scrolling elevators) |
| `xy` | `enable` | 3D surfaces, sampled in both directions |

`--surface` is a preset for 3D materials: it selects the `texture_3d` workflow,
the `texture_3d` template, `--tiling xy`, and `--pbr`. An explicit `-w`,
`--template`, `--tiling`, or `--no-pbr` overrides the corresponding part of the
preset.

Because a tiled texture is full-bleed by construction, `generate_asset()` skips
`crop_to_subject()` when any tiling node is enabled — cropping would move the
wrapped edge away from the image border and reintroduce the seam.

### Measuring it

```bash
./scripts/check_tiling.py outputs/tiling_test/
```

An axis must pass two independent tests, both relative to the image itself —
a busy texture differs a lot everywhere, so a raw edge number means nothing:

1. **Seam vs internal jumps.** The wrap seam (last line against first line)
   must be no worse than the `p90` of the image's own adjacent-line jumps, with
   a `1.5 x p50` floor so a very uniform texture does not fail on a seam that
   is still visually flat. This is the objective form of "looks continuous in a
   tiled field": in a real tile the seam is just another internal jump. The
   test is skipped (reported as `flat`) when that floor is below
   `--min-baseline` (default 8/255), because on a near-flat image the ratio
   divides by almost nothing and reports a large number for an invisible seam.
   Derived normal maps are the usual case: they hover near `(128,128,255)`.
2. **Edge vs interior baseline.** `edge/baseline <= 0.75`, where baseline is
   the mean difference between interior lines half an image apart.

Measured on `mossy stone brick wall` at seed 42 (`seam/limit`, ratio):

| `--tiling` | x | y |
|-----------|---|---|
| `xy` (`texture_3d`) | 8.0/12.5, 0.22 OK | 9.6/12.2, 0.23 OK |
| `x` (`texture_tile` default) | 6.6/13.9, 0.25 OK | 46.0/30.2, 0.80 BAD |
| `none` | 49.8/8.9, 1.07 BAD | 45.4/10.0, 0.81 BAD |

The middle row is the signature of correct per-axis control: the x axis wraps
and the y axis does not. The bottom row is the intentional negative control.

Measure the `_original` output *and* the size you intend to ship. The two
gates catch different things. A small preset is a downsample, and at 16x16 a
768px source is averaged over 48px blocks, so the edge block and its opposite
are simply different content — the 16x16 preset fails the x axis even when the
source tiles perfectly. That is the downsample, not the seam. But the reverse
also happens: a source can pass 16/16 axes at 768px and still fail at the 128px
a game actually loads, which is how a "verified" cave wall texture shipped with
a visible seam. Gate the shipped size, and if it fails, downscale first and
derive the PBR maps from the downscaled albedo rather than the other way round.
Material mode skips presets below 128px for this reason.

`--preview DIR` writes a 4x4 tiled copy of each image for eyeballing. The
numbers and the eye disagree sometimes: a seam can measure badly and still hide
in busy detail, or measure well and read as a grid line on a smooth surface.

## Alpha output

No workflow produces an alpha channel — diffusion checkpoints output RGB — so
`generate_asset.py --alpha` does the keying after the download. Nothing has to
be declared in `_meta` for it to work.

It does touch the graph. `apply_alpha_prompts()` appends a suffix to the
positive prompt (flat solid uniform background, no drop/cast/ground shadow, no
reflection) and to the negative prompt (drop shadow, cast shadow, gradient
background, vignette, …). A matte cannot separate a shadow the model painted
*into* the silhouette, so asking for none is what makes the key clean.

The negative node is found by tracing the graph, not by a hard-coded id:
`find_negative_prompt_node()` returns the `CLIPTextEncode` feeding any node's
`negative` input. That reaches all five workflows, including
`controlnet_animation` and `hunyuanvideo_i2v`, where the sampler's `negative`
comes from a `ControlNetApplyAdvanced` / video conditioning node — the text
encoder upstream of it is still the right thing to reinforce. If no
`CLIPTextEncode` is reachable, only the positive prompt is changed and a
warning is logged.

`--alpha` is force-disabled when a tiling node is enabled: a tiled texture is
full-bleed, and transparent pixels in a wall surface would show whatever is
behind it.

## PBR map sets

Like alpha, PBR maps need nothing in `_meta` — `generate_asset.py --pbr` derives
normal, height, roughness and AO from the downloaded albedo, so every workflow
can produce a map set. `--surface` turns them on by default.

Two things about a graph still change the maps you get:

- **Tiling nodes decide whether the maps wrap.** `derive_pbr_maps()` uses
  periodic derivatives when a tiling node is enabled and edge-replicated ones
  otherwise, matching `apply_tiling()`. A workflow with no tiling node produces
  maps with a visible seam, which is correct for a decal and wrong for terrain.
- **The albedo is the only input.** There is no depth or normal *node* in any
  workflow, deliberately: the server's `MiDaS`/`DepthAnything`/`DSINE`
  preprocessors fetch ONNX models into the Hugging Face cache on first use, and
  this deployment keeps that cache empty. See the "PBR map sets" section of
  [../README.md](../README.md) for the conventions and the reasoning.

## Animation workflows

The `controlnet_animation` workflow is used by `generate_animation.py` to generate animation frames.

### How it works
1. A base character image is loaded (from `generate_asset.py` output)
2. A pose skeleton image is rendered by `pose_library.py`
3. The workflow runs img2img with ControlNet OpenPose to generate each frame
4. Output frames are post-processed (crop, resize, quantize) and assembled into sprite sheets

### Required models on ComfyUI server
- `DreamShaper_8.safetensors` (SD1.5 checkpoint)
- `control_v11p_sd15_openpose_fp16.safetensors` (ControlNet OpenPose)
- `comfyui_controlnet_aux` custom node (for DWPreprocessor)

### _meta extensions for animation
In addition to the standard `_meta` fields, animation workflows support:
| Field | Required | Default | Description |
|-------|----------|---------|-------------|
| `mode` | no | `"image"` | Set to `"animation"` for animation workflows |
| `denoise` | no | `0.45` | img2img denoise level |
| `controlnet_strength` | no | `0.8` | ControlNet influence strength |
| `controlnet_node` | no | - | Node ID of ControlNetApply |
| `controlnet_model_node` | no | - | Node ID of ControlNetLoader |

### Video workflow `_meta` fields

Workflows used by `generate_video.py` have additional `_meta` fields:

| Field | Required | Default | Description |
|-------|----------|---------|-------------|
| `mode` | yes | - | `"video"` — marks as video workflow |
| `image_node` | yes | - | Node ID of `LoadImage` for base frame |
| `frame_node` | yes | - | Node ID that exposes the frame count (`HunyuanVideo15ImageToVideo` in `hunyuanvideo_i2v`) |
| `default_frames` | no | `49` | Default number of frames |
| `default_fps` | no | `24` | Default frames per second |
| `default_steps` | no | `20` | Default sampler steps |
| `default_cfg` | no | `7.0` | Default guidance scale |

## Video workflows

The `hunyuanvideo_i2v` workflow is used by `generate_video.py` to generate short video clips from a base image + motion prompt.

### How it works
1. A base image is loaded (from `generate_asset.py` output or a photo)
2. A motion prompt describes the desired movement
3. The workflow runs image-to-video with HunyuanVideo 1.5 (GGUF Q4-quantized)
4. Output frames are post-processed (crop, resize, quantize) and assembled into sprite sheets

### Required models on ComfyUI server
- `hunyuanvideo1.5_480p_i2v_cfg_distilled-Q4_K_M.gguf` (GGUF model, 5.1 GB, in `models/diffusion_models/`)
- `qwen_2.5_vl_7b_fp8_scaled.safetensors` + `byt5_small_glyphxl_fp16.safetensors` (text encoders, in `models/text_encoders/`)
- `hunyuanvideo15_vae_fp16.safetensors` (VAE, in `models/vae/`)
- `sigclip_vision_patch14_384.safetensors` (CLIP vision, in `models/clip_vision/`)
- `ComfyUI-GGUF` custom node (for `UnetLoaderGGUF`)

### VRAM note
The Q4 GGUF model fits in 10GB VRAM (~8-10GB with CPU offloading). Never queue HunyuanVideo alongside SD1.5 or SDXL workflows.
