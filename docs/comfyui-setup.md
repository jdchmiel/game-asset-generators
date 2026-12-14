# ComfyUI Server Setup Guide

This guide covers installing and configuring a ComfyUI server for the sidescroll_image_tool project.
The server runs on a remote machine and is accessed via HTTP/WebSocket by the project's Python scripts.

**Target server specs:** 10GB VRAM (NVIDIA), 16GB RAM, 50GB+ disk space.

## Quick Start (Automated)

```bash
# Run on the server machine:
bash scripts/setup_comfyui_server.sh

# With HunyuanVideo models (+~10GB):
bash scripts/setup_comfyui_server.sh --with-hunyuanvideo

# Pipe over SSH:
curl -sL <url-to-script> | ssh user@192.168.1.151 'bash -s -- --firewall'

# Dry run (preview without executing):
bash scripts/setup_comfyui_server.sh --dry-run

# Verify after setup:
bash scripts/verify_comfyui_server.sh --address 192.168.1.151:8188
bash scripts/verify_comfyui_server.sh --address 192.168.1.151:8188 --hunyuanvideo
```

See [scripts/setup_comfyui_server.sh](../scripts/setup_comfyui_server.sh) for all flags.

---

## Quick Start (Docker)

Recommended. One image, one `docker run`, nothing installed on the host beyond Docker + the
NVIDIA container toolkit. Same shape as `triton-models/run_triton.sh` in the
triton-throughput-tester project: a container for the software, a bind-mounted data directory
for the models.

```bash
# On the server, from a checkout of this repo
docker build -t comfyui:local -f docker/comfyui/Dockerfile docker/comfyui

mkdir -p /AI/models/comfyui/{models,input,output,user}
./run_comfyui.sh            # detached; http://192.168.1.151:8188
```

`run_comfyui.sh` flags and environment overrides:

| Flag / var | Effect |
|------------|--------|
| `--build` | Build the image first, then run |
| `--fg` | Run in the foreground with a TTY (Ctrl-C to stop) |
| `--status` | Print whether the container is up, its exit code if it died, and whether the HTTP API answers |
| `IMAGE=` | Image tag (default `comfyui:local`) |
| `DATA=` | Host data directory (default `/AI/models/comfyui`) |
| `PORT=` | Host port (default `8188`) |

Starting the container blocks until `GET /system_stats` answers. `docker run -d`
returns in about a second but ComfyUI needs ~25s before the API responds (longer
once it loads a checkpoint), so anything that queues a job right after a start
has to wait rather than sleep a fixed number of seconds.
`scripts/wait_comfyui.sh` does that waiting on its own, and exits 1 on timeout so
a batch script can fail loudly instead of hanging:

```bash
./scripts/wait_comfyui.sh                    # poll COMFYUI_ADDRESS until ready
./scripts/wait_comfyui.sh --quick            # one probe, exit code only
./scripts/wait_comfyui.sh --timeout 300      # give up after 5 minutes
```

**Why a bind mount instead of a Docker volume:** every model lives in
`/AI/models/comfyui/models/` as ordinary files you can list, `rsync`, and reuse from other
projects. Deleting the container deletes nothing. The four mounts are:

| Host | Container | Mode | Contents |
|------|-----------|------|----------|
| `/AI/models/comfyui/models` | `/models` | read-only | All model weights |
| `/AI/models/comfyui/input` | `/input` | read-write | Images uploaded to ComfyUI |
| `/AI/models/comfyui/output` | `/output` | read-write | Generated images and videos |
| `/AI/models/comfyui/user` | `/user` | read-write | ComfyUI UI state, saved workflows, Manager DB |

`/models` is mounted read-only on purpose: ComfyUI never needs to write there, and it means a
runtime auto-download can never silently shadow or duplicate a file in the curated host layout.
If a workflow asks for a model that isn't present, it fails loudly and you add the file
yourself (see [Downloading without the HuggingFace cache](#downloading-without-the-huggingface-cache)).

The container is persistent (`--restart unless-stopped`, no `--rm`). ComfyUI can die
mid-generation on a 10GB card -- with `--rm` the container vanishes along with the log that
explains why. A stopped container is reported by `./run_comfyui.sh --status`, and
`./run_comfyui.sh` removes a stale stopped one before starting a new container.

The image pins ComfyUI at a release tag (`ARG COMFYUI_REF=v0.43.0`) and installs the custom
nodes listed in [section 2](#2-install-custom-nodes) at build time, so a rebuild is the
upgrade path. Models are *not* baked into the image.

The container sets `HF_HUB_CACHE=/tmp/hf_cache` and `HF_HOME=/tmp/hf` so that anything ComfyUI
or the Manager downloads at runtime lands in the container's scratch space rather than
`/AI/models/comfyui/.cache/`. See
[Downloading without the HuggingFace cache](#downloading-without-the-huggingface-cache).

---

## Manual Setup

Use this if you'd rather not use Docker. The rest of this document describes the manual path;
everything from [section 2](#2-install-custom-nodes) onward applies to both, except that the
paths are `~/ComfyUI/models/...` here instead of `/AI/models/comfyui/models/...`.

```bash
# SSH into the remote server
ssh user@192.168.1.151

# Clone ComfyUI
cd ~
git clone https://github.com/Comfy-Org/ComfyUI.git
cd ComfyUI
git checkout v0.43.0        # optional: pin to the version the Docker image uses

# Create and activate a Python virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies — torch first, from the CUDA index, or pip replaces it with CPU wheels
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

### Start ComfyUI (accessible on the network)

```bash
python main.py --listen 0.0.0.0 --port 8188 --force-fp16
```

The `--force-fp16` flag halves VRAM usage for model weights, which is important on a 10GB card.
Verify it works by opening `http://192.168.1.151:8188` in a browser.

---

## 2. Install Custom Nodes

> **Note on the URLs below.** Several of these repos were previously listed here under
> author-owned names that now 404 (`kijai/ComfyUI-ControlNet-Aux`,
> `ali1234/comfyui_pixelartdetector`, `minus-ze/comfyui_seamlesstile`). The URLs below are
> the canonical, currently-live repos and the ones `scripts/setup_comfyui_server.sh` clones.

### 2a. ComfyUI Manager (recommended)

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Comfy-Org/ComfyUI-Manager.git
# Restart ComfyUI after cloning
```

`ltdrdata/ComfyUI-Manager` still redirects here, but use the canonical URL.

### 2b. comfyui_controlnet_aux (pose estimation)

Required by the `controlnet_animation` workflow. Provides `DWPreprocessor` (and
`AnimalPose_Preprocessor`) for extracting pose skeletons from images.

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Fannovel16/comfyui_controlnet_aux.git
cd comfyui_controlnet_aux
pip install -r requirements.txt
```

This pack pulls heavy dependencies (`onnxruntime`, OpenCV). If you install it into the same
virtualenv as ComfyUI, install it with a pip constraints file pinning your existing torch
build so it cannot replace your CUDA wheels with CPU wheels -- see
[docker/comfyui/Dockerfile](../docker/comfyui/Dockerfile) for a worked example.

### 2c. ComfyUI-PixelArt-Detector (pixel art post-processing)

Required by the `pixart_character` workflow. Provides `PixelArtDetectorToImage`, `PixelArtDetectorSave`, `PixelArtPaletteGenerator`, and `PixelArtDetectorConverter` nodes.

```bash
cd ComfyUI/custom_nodes
git clone -b main https://github.com/dimtoneff/ComfyUI-PixelArt-Detector.git
# Restart ComfyUI after cloning
```

This pack auto-installs a prebuilt `pyclustering` wheel the first time it is imported. That
wheel is x86_64-only and built for CPython 3.10-3.12, so it needs a matching interpreter
(Ubuntu 24.04's Python 3.12 is fine; ARM boards are not supported).

### 2d. SeamlessTile (tileable textures)

Required by the `texture_tile` and `texture_3d` workflows. Provides `SeamlessTile`, `MakeCircularVAE`,
`CircularVAEDecode`, and `OffsetImage` nodes.

```bash
cd ComfyUI/custom_nodes
git clone -b master https://github.com/spinagon/ComfyUI-seamless-tiling.git
# Restart ComfyUI after cloning
```

Note the default branch is `master`, not `main`.

### 2e. ComfyUI-GGUF (quantized HunyuanVideo)

Required by the `hunyuanvideo_i2v` workflow. Provides `UnetLoaderGGUF`, which reads the
quantized `.gguf` diffusion model.

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/city96/ComfyUI-GGUF.git
# Restart ComfyUI after cloning
```

GGUF files are listed from the same folders as native safetensors (`models/diffusion_models/`
for UNets, `models/text_encoders/` for CLIP), so no extra directory is needed.

After installing all custom nodes, restart ComfyUI.

---

## 3. Install Models

All model files go under `ComfyUI/models/`. The workflow files reference them by filename only, so they must be placed in the correct subdirectory.

> **Folder names matter.** ComfyUI only recognises a fixed set of model directories. The one
> people get wrong is `models/diffusion_models/` -- `models/diffusion/` is **not** a
> recognised folder and files placed there are invisible to the loaders. `models/clip/` is
> accepted as an alias of `models/text_encoders/`, and `models/unet/` as an alias of
> `models/diffusion_models/`.

### Downloading without the HuggingFace cache

Use the modern `hf` entrypoint (installed with `pip install -U huggingface-hub`; the older
`huggingface-cli` name still works). `--local-dir` writes the file **directly** into the
target folder:

```bash
hf download <repo-id> <filename> --local-dir <target-dir>
```

That gives you a plain file at `<target-dir>/<filename>` -- no `snapshots/`, no `refs/`, no
symlink farm. If you ever run `hf` *without* `--local-dir` it falls back to
`~/.cache/huggingface/hub/<repo>/snapshots/<sha>/`, which is the layout we want to avoid
here. To keep stray metadata out of the model tree entirely, point the cache somewhere
temporary:

```bash
export HF_HUB_CACHE=/tmp/hf_cache HF_HOME=/tmp/hf
```

(`run_comfyui.sh` already sets both inside the container.)

### 3a. DreamShaper 8 (SD1.5 checkpoint) -- ~2GB

Used by: `texture_tile`, `texture_3d`, `controlnet_animation`

The repo only ships `DreamShaper_8_pruned.safetensors` (there is no `DreamShaper_8.safetensors`
file in `Lykon/DreamShaper`). The texture workflow references the pruned name and the
animation workflow references the short name, so download the pruned file and symlink the
short name to it.

```bash
cd ComfyUI/models/checkpoints

hf download Lykon/DreamShaper DreamShaper_8_pruned.safetensors --local-dir .

# Or use wget (slower, no resume):
# wget https://huggingface.co/Lykon/DreamShaper/resolve/main/DreamShaper_8_pruned.safetensors

# Provide the name the animation workflow asks for
ln -sf DreamShaper_8_pruned.safetensors DreamShaper_8.safetensors
```

### 3b. ControlNet OpenPose (fp16) -- ~1.8GB

Used by: `controlnet_animation`

`lllyasviel/ControlNet-v1-1` only ships `.pth`/`.yaml` files, which ComfyUI's
`ControlNetLoader` cannot use. Use the fp16 safetensors repack:

```bash
cd ComfyUI/models/controlnet

hf download comfyanonymous/ControlNet-v1-1_fp16_safetensors control_v11p_sd15_openpose_fp16.safetensors --local-dir .
```

### 3c. SDXL Base 1.0 -- ~6.9GB

Used by: `pixart_character`

The workflow expects the file at `SDXL/sd_xl_base_1.0.safetensors` (subdirectory `SDXL/`).

```bash
cd ComfyUI/models/checkpoints
mkdir -p SDXL

hf download stabilityai/stable-diffusion-xl-base-1.0 sd_xl_base_1.0.safetensors --local-dir ./SDXL
```

### 3d. SDXL VAE -- ~330MB

Used by: `pixart_character`

The workflow asks for `sdxl_vae_1.0.safetensors`. There is no `stabilityai/sd-xl-vae-fp16-fix`
repo; the real one is `madebyollin/sdxl-vae-fp16-fix`, and its file has a different name, so
rename after download.

```bash
cd ComfyUI/models/vae

hf download madebyollin/sdxl-vae-fp16-fix diffusion_pytorch_model.safetensors --local-dir .
mv -f diffusion_pytorch_model.safetensors sdxl_vae_1.0.safetensors
```

### 3e. Pixel Art XL LoRA -- ~4MB (LoRA, not 4GB)

Used by: `pixart_character` (strength_model=1, strength_clip=1)

The workflow asks for `pixel-art-xl-v1.1.safetensors`. The canonical upstream repo is
`nerijs/pixel-art-xl`, which ships the LoRA as `pixel-art-xl.safetensors`; the `-v1.1` name in
the workflow was a local rename. Download the canonical file and rename it to match the
workflow so the JSON keeps working untouched.

```bash
cd ComfyUI/models/loras

hf download nerijs/pixel-art-xl pixel-art-xl.safetensors --local-dir .
mv -f pixel-art-xl.safetensors pixel-art-xl-v1.1.safetensors
```

### 3f. HunyuanVideo 1.5 I2V (optional) -- ~10GB total

Used by: `hunyuanvideo_i2v` (image-to-video animation)

Install the ComfyUI-GGUF custom node first ([2e](#2e-comfyui-gguf-quantized-hunyuanvideo)),
then download the HV 1.5 asset set from the `Comfy-Org/Hunyuan-Video-1.5` repack. These are
the file names the workflow references -- HV 1.0 assets (`clip_l.safetensors`,
`llava_llama3_fp8_scaled.safetensors`, `llava_llama3_vision.safetensors`,
`hunyuan_video_vae_bf16.safetensors`) will **not** work with it.

```bash
# Text encoders (Qwen2.5-VL + ByT5) -> models/text_encoders/
cd ComfyUI/models/text_encoders
hf download Comfy-Org/Hunyuan-Video-1.5 split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors --local-dir .
hf download Comfy-Org/Hunyuan-Video-1.5 split_files/text_encoders/byt5_small_glyphxl_fp16.safetensors --local-dir .

# CLIP vision (SigLIP) -> models/clip_vision/
cd ComfyUI/models/clip_vision
hf download Comfy-Org/Hunyuan-Video-1.5 split_files/clip_vision/sigclip_vision_patch14_384.safetensors --local-dir .

# VAE -> models/vae/
cd ComfyUI/models/vae
hf download Comfy-Org/Hunyuan-Video-1.5 split_files/vae/hunyuanvideo15_vae_fp16.safetensors --local-dir .

# Diffusion model -> models/diffusion_models/
# Q4_K_M GGUF (~5.1GB) keeps the 480p I2V cfg-distilled model inside 10GB of VRAM.
cd ComfyUI/models/diffusion_models
hf download jayn7/HunyuanVideo-1.5_I2V_480p-GGUF 480p_distilled/hunyuanvideo1.5_480p_i2v_cfg_distilled-Q4_K_M.gguf --local-dir .
```

`hf download` preserves the `split_files/...` sub-path inside `--local-dir`, so flatten it:

```bash
cd ComfyUI/models
for d in text_encoders clip_vision vae; do
  [ -d "$d/split_files" ] && mv -f "$d"/split_files/* "$d"/ && rmdir "$d"/split_files
done
```

If you would rather skip GGUF entirely, `Comfy-Org/Hunyuan-Video-1.5` also ships an fp8_scaled
safetensors of the same model
(`split_files/diffusion_models/hunyuanvideo1.5_480p_i2v_cfg_distilled_fp8_scaled.safetensors`,
~9.3GB). It is too large to sit comfortably in 10GB alongside the text encoders, which is why
the GGUF build is the default here.

### Summary of model directory layout

```
ComfyUI/models/
  checkpoints/
    DreamShaper_8_pruned.safetensors   (2.0 GB)
    DreamShaper_8.safetensors          -> symlink to above
    SDXL/
      sd_xl_base_1.0.safetensors       (6.9 GB)
  controlnet/
    control_v11p_sd15_openpose_fp16.safetensors  (1.8 GB)
  loras/
    pixel-art-xl-v1.1.safetensors      (4.0 MB)
  vae/
    sdxl_vae_1.0.safetensors           (0.3 GB)
    hunyuanvideo15_vae_fp16.safetensors (0.2 GB) [HunyuanVideo]
  text_encoders/
    qwen_2.5_vl_7b_fp8_scaled.safetensors (8.4 GB) [HunyuanVideo]
    byt5_small_glyphxl_fp16.safetensors   (1.2 GB) [HunyuanVideo]
  clip_vision/
    sigclip_vision_patch14_384.safetensors (1.2 GB) [HunyuanVideo]
  diffusion_models/
    hunyuanvideo1.5_480p_i2v_cfg_distilled-Q4_K_M.gguf  (5.1 GB) [HunyuanVideo]
```

**Total disk space for base models: ~11 GB** (plus custom node dependencies).
**Total with HunyuanVideo: ~27 GB** (plus ~2GB for custom node Python deps).

---

## 4. VRAM Budget

| Component | VRAM Usage |
|---|---|
| DreamShaper 8 (SD1.5, fp16) | ~2 GB |
| ControlNet OpenPose (fp16) | ~1 GB |
| SDXL Base 1.0 (fp16) | ~4 GB |
| SDXL VAE | ~0.5 GB |
| Pixel Art XL LoRA (SDXL) | ~2 GB |
| HunyuanVideo 1.5 (GGUF Q4) | ~8-10 GB |
| Generation overhead (latents, buffers) | ~2 GB |

**SD1.5 + ControlNet workflow (texture, animation):** ~5-6 GB total -- safe on 10GB.

**SDXL + LoRA workflow (character):** ~8-9 GB total -- tight but workable with `--force-fp16`.

**HunyuanVideo workflow (video):** ~8-10 GB total -- Q4 GGUF fits on 10GB with CPU offloading.

**NEVER load SD1.5 and SDXL simultaneously.** They will OOM. ComfyUI unloads models between prompt executions, so this only happens if you queue both workflows at the same time. Always let one workflow complete before queuing the next. The same applies to HunyuanVideo — never queue video and SD workflows simultaneously.

---

## 5. Network Configuration

The Python scripts in this project connect to ComfyUI via HTTP and WebSocket. Configure the connection with the `COMFYUI_ADDRESS` environment variable.

### On the server (firewall)

Ensure port 8188 is accessible from your development machine:

ComfyUI has **no authentication** -- anyone who can reach the port can run
arbitrary workflows on your GPU. Restrict the rule to your LAN instead of
opening the port to every network.

```bash
# If using ufw (LAN-only)
sudo ufw allow from 192.168.1.0/24 to any port 8188 proto tcp

# If using firewalld (LAN-only)
sudo firewall-cmd --permanent --add-rich-rule='rule family=ipv4 source address=192.168.1.0/24 port port=8188 protocol=tcp accept'
sudo firewall-cmd --reload
```

### On the client (this project)

```bash
# Set in your shell profile or .env file
export COMFYUI_ADDRESS="192.168.1.151:8188"
```

The scripts default to `192.168.1.151:8188` if `COMFYUI_ADDRESS` is not set.

### Off the home network (SSH tunnel)

`192.168.1.151` is a LAN address, so from anywhere else the server is unreachable and
`curl` just times out. The firewall rule above is deliberately LAN-only -- ComfyUI has no
authentication, so the port should never be exposed publicly. Tunnel over SSH instead.

The 7700x box has two entries in `~/.ssh/config`: `7700x` (LAN) and `7700x-remote`
(public address, same machine, same port and key). Tunnel through the public one:

```bash
./scripts/comfyui_tunnel.sh start     # localhost:8188 -> 7700x-remote:8188
export COMFYUI_ADDRESS="localhost:8188"
./scripts/wait_comfyui.sh --quick     # confirm the API answers through the tunnel
```

`comfyui_tunnel.sh` keeps a backgrounded `ssh -N -f` alive and records its pid under
`$XDG_RUNTIME_DIR`, so `status` and `stop` are idempotent. The forward binds `127.0.0.1`,
never `0.0.0.0`, so it cannot be used as a proxy by other machines. To scope the tunnel to
one command (useful in CI, where you do not want a lingering ssh):

```bash
./scripts/comfyui_tunnel.sh run -- python scripts/validate_workflows.py
```

`start` is a child of the shell that ran it, so anything that tears down that
shell's process tree (a CI step, an agent session, a closed terminal) takes the
tunnel with it. If the generation command runs in a different shell than the one
that opened the tunnel, use `run --` so the command owns it.

WebSocket clients are unaffected: the scripts open the WebSocket on the same
`COMFYUI_ADDRESS`, and a loopback forward carries it like any other traffic.

### ComfyUI startup flags

The image's `ENTRYPOINT` holds the fixed arguments and its `CMD` the tunable ones, so you can
append a flag without repeating the command line:

```bash
python main.py \
  --listen 0.0.0.0 \
  --port 8188 \
  --enable-manager \
  --force-fp16 \
  --models-directory /models \
  --input-directory /input \
  --output-directory /output \
  --user-directory /user \
  --disable-dynamic-vram
```

Via the launcher, extra arguments go in `EXTRA_ARGS`:

```bash
EXTRA_ARGS="--enable-dynamic-vram" ./run_comfyui.sh
```

- `--listen 0.0.0.0` -- accept connections from any IP (not just localhost). ComfyUI has no
  authentication; keep this on a trusted LAN only.
- `--force-fp16` -- halve VRAM usage for model weights
- `--models-directory` / `--input-directory` / `--output-directory` / `--user-directory` --
  keep every writable and model-bearing path under the host bind mounts, so nothing (including
  the Hugging Face cache) is written inside the image
- `--disable-dynamic-vram` -- **required on this box.** Disables `comfy-aimdo`, the DynamicVRAM
  weight offloader. Its `HostBuffer.__del__` hits `free(): double free detected in tcache 2`
  and aborts the whole process whenever a large model is released, which happens on any
  generation that loads a second model. ComfyUI logs a warning about the flag; that is
  expected. Remove it once `comfy-aimdo` is fixed upstream (beads
  `sidescroll_image_tool-isq`).

### Triton needs a C compiler

`nvidia/cuda:*-runtime-*` ships no compiler, but torch 2.14 routes some ordinary ops through
Triton, which JIT-compiles a small C extension the first time a kernel is used. Without it,
HunyuanVideo text encoding dies with:

```
RuntimeError: Failed to find C compiler. Please specify via CC environment variable ...
```

The image installs `gcc`, `libc6-dev` and `python3-dev` for this. All three are needed --
`gcc` alone fails one step later on a missing `Python.h`.

---

## 6. Verification

### 6a. Check ComfyUI is running

```bash
curl http://192.168.1.151:8188
# Should return the ComfyUI web interface HTML
```

### 6b. Check models are detected

```bash
# List checkpoints
curl http://192.168.1.151:8188/object_info/CheckpointLoaderSimple | python3 -m json.tool | grep ckpt_name

# List ControlNets
curl http://192.168.1.151:8188/object_info/ControlNetLoader | python3 -m json.tool | grep control_net_name

# List LoRAs
curl http://192.168.1.151:8188/object_info/LoraLoader | python3 -m json.tool | grep lora_name

# List VAEs
curl http://192.168.1.151:8188/object_info/VAELoader | python3 -m json.tool | grep vae_name
```

### 6c. Check custom nodes loaded

```bash
for node in DWPreprocessor SeamlessTile PixelArtDetectorConverter \
            UnetLoaderGGUF HunyuanVideo15ImageToVideo ControlNetApply; do
  printf '%-32s ' "$node"
  curl -sf -o /dev/null -w '%{http_code}\n' \
       "http://192.168.1.151:8188/object_info/$node" || echo "MISSING"
done
```

Every line should print `200`. A `000`/`MISSING` means that custom node pack failed to
import -- check the ComfyUI startup log for the import error.

`DWPreprocessor` is the class `comfyui_controlnet_aux` registers -- note the Python class
is named `DWPose_Preprocessor`, but ComfyUI keys nodes by the `NODE_CLASS_MAPPINGS` key,
so `DWPose_Preprocessor` is *not* a valid `class_type`. `HunyuanVideo15ImageToVideo` is a built-in node that only exists in recent
ComfyUI releases -- if it is missing, your ComfyUI checkout/image is older than the
`COMFYUI_REF` pin in [docker/comfyui/Dockerfile](../docker/comfyui/Dockerfile)
(`docker build --build-arg COMFYUI_REF=<newer-tag>` or `git fetch && git checkout <tag>`
for a manual install).

### 6d. Smoke test with project scripts

From the project directory on your development machine:

```bash
# Test texture generation (SD1.5 + SeamlessTile)
python generate_asset.py "dirt ground texture" -w texture_tile

# Test 3D material generation (tiles on both axes, flat albedo)
python generate_asset.py "weathered wooden plank" --surface
./scripts/check_tiling.py outputs/    # both axes should report OK

# Test character generation (SDXL + LoRA)
python generate_asset.py "medieval knight warrior" -w pixart_character

# Test animation frame (SD1.5 + ControlNet) -- requires a base image first
python generate_animation.py "medieval knight" --generate-base --actions idle --output-dir ./test-output

# Test video generation (HunyuanVideo 1.5) -- requires the models from section 3f
# --frames 17 keeps a smoke test to about a minute; the default 49 is a real clip
python generate_video.py "character walking forward" --base-image outputs/test_character.png --frames 17 --steps 6
```

Each command should complete without errors and produce PNG files in the output directory.
Run all four, not one: they exercise different node packs and different completion paths, and
each has historically been broken on its own.

### 6e. Validate the workflow graphs against the live server

`/object_info` knows every node class the server exposes and every input each one accepts,
which is enough to check the graphs in `workflows/` without generating anything:

```bash
./scripts/validate_workflows.py                       # uses $COMFYUI_ADDRESS
./scripts/validate_workflows.py --address host:port
./scripts/validate_workflows.py --object-info dump.json   # offline
```

It reports unknown `class_type`s, inputs a node does not accept, values outside an enum,
out-of-range or wrongly-typed numbers, and required inputs that are missing. This catches the
class of bug that a rebuild cannot: a node renamed upstream, a workflow whose node inputs were
shifted when a pack changed its signature, a stale enum value.

It cannot catch runtime contracts -- whether an image must be uploaded rather than inlined, or
whether a native build dependency is missing -- so it complements 6d rather than replacing it.

---

## 7. Running ComfyUI as a Service (optional)

**Skip this section if you used the [Docker quick start](#quick-start-docker).** The
container runs with `--restart unless-stopped`, so it comes back on its own after a reboot
or a Docker daemon restart; `docker restart comfyui` (or re-running `./run_comfyui.sh`) is
all the service management you need. A systemd unit that launches the host venv would
compete with the container for port 8188.

Create a systemd service to keep ComfyUI running across reboots:

```bash
sudo tee /etc/systemd/system/comfyui.service > /dev/null << 'EOF'
[Unit]
Description=ComfyUI Stable Diffusion Server
After=network.target

[Service]
Type=simple
User=user
WorkingDirectory=/home/user/ComfyUI
ExecStart=/home/user/ComfyUI/venv/bin/python main.py --listen 0.0.0.0 --port 8188 --force-fp16 --disable-metadata
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable comfyui
sudo systemctl start comfyui
sudo systemctl status comfyui
```

Replace `user` with the actual username on the remote server.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `CUDA out of memory` | Add `--force-fp16` to startup, never queue SD1.5 and SDXL workflows simultaneously |
| Custom node not found | Restart ComfyUI after cloning the node directory |
| Model not listed | Check the filename matches exactly what the workflow expects, including case and extension |
| Connection refused | Verify `--listen 0.0.0.0` is set and port 8188 is open in the firewall |
| `DWPreprocessor` fails | Ensure `comfyui_controlnet_aux` is installed and its `requirements.txt` installed cleanly. On a manual install, check that this did not replace the CUDA build of torch with a CPU wheel (`pip show torch` should report a `+cu12x` version) |
| SDXL generation extremely slow | Use `--force-fp16`, consider reducing resolution to 768x768 in the workflow |
| HunyuanVideo model not found | The GGUF must be in `models/diffusion_models/` (the `unet` alias also works) and `ComfyUI-GGUF` must be installed and ComfyUI restarted. `HunyuanVideo15ImageToVideo` missing at all means the ComfyUI checkout is older than the `COMFYUI_REF` pin -- see [6c. Check custom nodes loaded](#6c-check-custom-nodes-loaded) |
| HunyuanVideo OOM | Use the Q4_K_M quantization of the 480p distilled model. Reduce `length` on the `HunyuanVideo15ImageToVideo` node (49 -> 25 -> 13). Generate at 848x480, not 720p/1080p. Never queue with SD workflows |
| ComfyUI aborts mid-generation with `free(): double free detected in tcache 2` or `Fatal Python error: Segmentation fault`, stack in `comfy_aimdo/host_buffer.py` | The DynamicVRAM offloader is enabled. Start with `--disable-dynamic-vram` (the image's default `CMD` already sets it) |
| `RuntimeError: Failed to find C compiler` during HunyuanVideo text encoding | Triton is JIT-compiling a kernel and the image has no compiler. Rebuild with the `gcc` / `libc6-dev` / `python3-dev` layer, or install them in a running container |
| Client logs `No frames found in ComfyUI output` seconds after queueing, while the server finishes fine | The client trusted the `status` message sent at connect time (`queue_remaining: 0`) as completion. `generate_video.py` now polls history until output actually appears |
| `Invalid image file: UklGRlRhAABXRUJQ...` from `LoadImage` | Something put base64 in `LoadImage.image`. It wants a *filename* in `/input`; upload with `POST /upload/image` first |
