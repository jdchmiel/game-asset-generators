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

## Manual Setup

```bash
# SSH into the remote server
ssh user@192.168.1.151

# Clone ComfyUI
cd ~
git clone https://github.com/comfyanonymous/ComfyUI.git
cd ComfyUI

# Create and activate a Python virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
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

### 2a. ComfyUI Manager (recommended)

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/ltdrdata/ComfyUI-Manager.git
# Restart ComfyUI after cloning
```

### 2b. comfyui_controlnet_aux (pose estimation)

Required by the `controlnet_animation` workflow. Provides `DWPreprocessor` for extracting pose skeletons from images.

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/kijai/ComfyUI-ControlNet-Aux.git
cd ComfyUI-ControlNet-Aux
pip install -r requirements.txt
```

### 2c. ComfyUI_PixelArtDetector (pixel art post-processing)

Required by the `pixart_character` workflow. Provides `PixelArtDetectorToImage`, `PixelArtDetectorSave`, `PixelArtPaletteGenerator`, and `PixelArtDetectorConverter` nodes.

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/ali1234/comfyui_pixelartdetector.git
# Restart ComfyUI after cloning
```

### 2d. SeamlessTile (tileable textures)

Required by the `texture_tile` workflow. Provides `SeamlessTile` and `MakeCircularVAE` nodes.

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/minus-ze/comfyui_seamlesstile.git
# Restart ComfyUI after cloning
```

After installing all custom nodes, restart ComfyUI.

---

## 3. Install Models

All model files go under `ComfyUI/models/`. The workflow files reference them by filename only, so they must be placed in the correct subdirectory.

### 3a. DreamShaper 8 (SD1.5 checkpoint) -- ~2GB

Used by: `texture_tile`, `controlnet_animation`

The texture workflow references `DreamShaper_8_pruned.safetensors` and the animation workflow references `DreamShaper_8.safetensors`. Download one file and create a symlink so both names work.

```bash
cd ComfyUI/models/checkpoints

# Download the full version (HuggingFace CLI recommended for large files)
pip install huggingface-hub
huggingface-hub download --repo-id Lykon/DreamShaper --filename DreamShaper_8.safetensors --local-dir .

# Or use wget (slower, no resume):
# wget https://huggingface.co/Lykon/DreamShaper/resolve/main/DreamShaper_8.safetensors

# Create symlink for the pruned name reference
ln -s DreamShaper_8.safetensors DreamShaper_8_pruned.safetensors
```

### 3b. ControlNet OpenPose (fp16) -- ~1.8GB

Used by: `controlnet_animation`

```bash
cd ComfyUI/models/controlnet

huggingface-hub download --repo-id lllyasviel/ControlNet-v1-1 --filename control_v11p_sd15_openpose_fp16.safetensors --local-dir .
```

### 3c. SDXL Base 1.0 -- ~6.9GB

Used by: `pixart_character`

The workflow expects the file at `SDXL/sd_xl_base_1.0.safetensors` (subdirectory `SDXL/`).

```bash
cd ComfyUI/models/checkpoints
mkdir -p SDXL

huggingface-hub download --repo-id stabilityai/stable-diffusion-xl-base-1.0 --filename sd_xl_base_1.0.safetensors --local-dir ./SDXL
```

### 3d. SDXL VAE -- ~1.8GB

Used by: `pixart_character`

```bash
cd ComfyUI/models/vae

huggingface-hub download --repo-id stabilityai/sd-xl-vae-fp16-fix --filename sdxl_vae_1.0.safetensors --local-dir .
```

### 3e. Pixel Art XL LoRA -- ~4GB

Used by: `pixart_character` (strength_model=1, strength_clip=1)

```bash
cd ComfyUI/models/loras

huggingface-hub download --repo-id linamei/mitrick-arl-pixel-art-xl --filename pixel-art-xl-v1.1.safetensors --local-dir .
```

### 3f. HunyuanVideo 1.5 I2V (optional) -- ~10GB total

Used by: `hunyuanvideo_i2v` (image-to-video animation)

First, install the ComfyUI-GGUF custom node:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/city96/ComfyUI-GGUF.git
# Restart ComfyUI after cloning
```

Then download the models:

```bash
# Text encoders
cd ComfyUI/models/clip
mkdir -p .
huggingface-hub download --repo-id Comfy-Org/HunyuanVideo_repackaged --filename clip_l.safetensors --local-dir .
huggingface-hub download --repo-id Comfy-Org/HunyuanVideo_repackaged --filename llava_llama3_fp8_scaled.safetensors --local-dir .

# VAE
cd ComfyUI/models/vae
huggingface-hub download --repo-id Kijai/HunyuanVideo_comfy --filename hunyuan_video_vae_bf16.safetensors --local-dir .

# CLIP vision
cd ComfyUI/models/clip_vision
mkdir -p .
huggingface-hub download --repo-id Comfy-Org/HunyuanVideo_repackaged --filename llava_llama3_vision.safetensors --local-dir .

# GGUF model (Q4_K_M distilled, ~4.7GB)
cd ComfyUI/models/diffusion
mkdir -p .
huggingface-hub download --repo-id jayn7/HunyuanVideo-1.5_I2V_480p-GGUF --filename hunyuanvideo1.5_480p_i2v_cfg_distilled-Q4_K_M.gguf --local-dir .
```

### Summary of model directory layout

```
ComfyUI/models/
  checkpoints/
    DreamShaper_8.safetensors          (2.0 GB)
    DreamShaper_8_pruned.safetensors   -> symlink to above
    SDXL/
      sd_xl_base_1.0.safetensors       (6.9 GB)
  controlnet/
    control_v11p_sd15_openpose_fp16.safetensors  (1.8 GB)
  loras/
    pixel-art-xl-v1.1.safetensors      (4.0 GB)
  vae/
    sdxl_vae_1.0.safetensors           (1.8 GB)
  clip/
    clip_l.safetensors                 (0.2 GB) [HunyuanVideo]
    llava_llama3_fp8_scaled.safetensors (2.3 GB) [HunyuanVideo]
  clip_vision/
    llava_llama3_vision.safetensors    (1.5 GB) [HunyuanVideo]
  diffusion/
    hunyuanvideo1.5_480p_i2v_cfg_distilled-Q4_K_M.gguf  (4.7 GB) [HunyuanVideo]
```

**Total disk space for base models: ~16.5 GB** (plus custom node dependencies).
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

```bash
# If using ufw
sudo ufw allow 8188/tcp

# If using firewalld
sudo firewall-cmd --permanent --add-port=8188/tcp
sudo firewall-cmd --reload
```

### On the client (this project)

```bash
# Set in your shell profile or .env file
export COMFYUI_ADDRESS="192.168.1.151:8188"
```

The scripts default to `192.168.1.151:8188` if `COMFYUI_ADDRESS` is not set.

### ComfyUI startup flags

```bash
python main.py \
  --listen 0.0.0.0 \
  --port 8188 \
  --force-fp16 \
  --disable-metadata
```

- `--listen 0.0.0.0` -- accept connections from any IP (not just localhost)
- `--force-fp16` -- halve VRAM usage for model weights
- `--disable-metadata` -- slightly faster model loading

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
curl http://192.168.1.151:8188/object_info/DWPreprocessor
# Should return node info (not a 404 or error)

curl http://192.168.1.151:8188/object_info/SeamlessTile
# Should return node info
```

### 6d. Smoke test with project scripts

From the project directory on your development machine:

```bash
# Test texture generation (SD1.5 + SeamlessTile)
python generate_asset.py "dirt ground texture" -w texture_tile

# Test character generation (SDXL + LoRA)
python generate_asset.py "medieval knight warrior" -w pixart_character

# Test animation frame (SD1.5 + ControlNet) -- requires a base image first
python generate_animation.py "medieval knight" --generate-base --actions idle --output-dir ./test-output

# Test video generation (HunyuanVideo) -- requires --with-hunyuanvideo models
python generate_video.py "character walking forward" --base-image outputs/test_character.png
```

Each command should complete without errors and produce PNG files in the output directory.

---

## 7. Running ComfyUI as a Service (optional)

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
| DWPreprocessor fails | Ensure `comfyui_controlnet_aux` is installed and `pip install -r requirements.txt` completed without errors |
| SDXL generation extremely slow | Use `--force-fp16`, consider reducing resolution to 768x768 in the workflow |
| HunyuanVideo model not found | Ensure `ComfyUI-GGUF` custom node is installed and ComfyUI restarted |
| HunyuanVideo OOM | Use Q4_K_M model (not Q6_K). Reduce frames to 25. Never queue with SD workflows |
