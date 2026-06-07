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
| `prompt_template` | no | `"texture"` | Which prompt template to use |
| `preferred_min` | no | `512` | Min gen size: `512` for SD1.5, `1024` for SDXL |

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
| `pixart_character` | SDXL + pixel-art LoRA | Pixel art characters and enemies |
