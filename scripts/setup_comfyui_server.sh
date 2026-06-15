#!/usr/bin/env bash
# setup_comfyui_server.sh — Automated ComfyUI server setup for sidescroll_image_tool
#
# Usage:
#   # Run locally on the server machine:
#   bash setup_comfyui_server.sh
#
#   # Pipe over SSH:
#   curl -sL https://... | ssh user@192.168.1.151 'bash -s -- --firewall'
#
#   # Dry run (preview without executing):
#   bash setup_comfyui_server.sh --dry-run
#
# Flags:
#   --firewall        Open port 8188 via ufw (prompts for sudo)
#   --skip-models     Skip model downloads (fast re-run)
#   --skip-service    Skip systemd service creation
#   --dry-run         Preview actions without executing
#   --comfyui-dir X   Custom install directory (default: ~/ComfyUI)
#   --cuda-version X  CUDA toolkit version (default: cu121)
#   --with-hunyuanvideo  Also install HunyuanVideo 1.5 I2V models (+~20GB)

set -euo pipefail

# --- Color output ---
RED=$'\033[0;31m'
GREEN=$'\033[0;32m'
YELLOW=$'\033[1;33m'
CYAN=$'\033[0;36m'
NC=$'\033[0m'

info()  { echo -e "${GREEN}[INFO]${NC}  $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
err()   { echo -e "${RED}[ERR]${NC}   $*"; }
step()  { echo -e "\n${CYAN}=== $* ===${NC}"; }

# --- Config ---
COMFYUI_DIR="${HOME}/ComfyUI"
VENV_DIR="${COMFYUI_DIR}/venv"
CUDA_VERSION="cu121"
INSTALL_FIREWALL=false
SKIP_MODELS=false
SKIP_SERVICE=false
DRY_RUN=false
WITH_HUNYUANVIDEO=false

# --- Parse args ---
while [[ $# -gt 0 ]]; do
    case "$1" in
        --firewall)     INSTALL_FIREWALL=true; shift ;;
        --skip-models)  SKIP_MODELS=true; shift ;;
        --skip-service) SKIP_SERVICE=true; shift ;;
        --dry-run)      DRY_RUN=true; shift ;;
        --comfyui-dir)  COMFYUI_DIR="$2"; shift 2 ;;
        --cuda-version) CUDA_VERSION="$2"; shift 2 ;;
        --with-hunyuanvideo) WITH_HUNYUANVIDEO=true; shift ;;
        --help|-h)
            sed -n '1,30p' "$0" | grep '^#' | sed 's/^# \?//' | tail -n +2
            exit 0
            ;;
        *)
            err "Unknown option: $1"
            echo "Use --help for usage"
            exit 1
            ;;
    esac
done

run() {
    if [[ "$DRY_RUN" == true ]]; then
        warn "[DRY-RUN] Would run: $*"
    else
        "$@"
    fi
}

run_shell() {
    local cmd="$*"
    if [[ "$DRY_RUN" == true ]]; then
        warn "[DRY-RUN] Would run: $cmd"
    else
        eval "$cmd"
    fi
}

# --- Pre-flight checks ---
step "Pre-flight checks"

if ! command -v python3 &>/dev/null; then
    err "python3 not found. Install Python 3.10+ first."
    exit 1
fi

if ! command -v git &>/dev/null; then
    err "git not found. Install git first."
    exit 1
fi

if [[ "$DRY_RUN" == true ]]; then
    warn "DRY RUN MODE — no changes will be made"
fi

info "ComfyUI directory: ${COMFYUI_DIR}"
info "CUDA version: ${CUDA_VERSION}"
info "Target user: $(whoami)"

# --- 1. Clone ComfyUI ---
step "1/7 — Clone ComfyUI"

if [[ -d "$COMFYUI_DIR" ]]; then
    info "ComfyUI directory already exists. Pulling latest changes..."
    run git -C "$COMFYUI_DIR" pull || true
else
    info "Cloning ComfyUI..."
    run git clone https://github.com/comfyanonymous/ComfyUI.git "$COMFYUI_DIR"
fi

# --- 2. Python venv ---
step "2/7 — Python virtual environment"

if [[ -d "$VENV_DIR" ]]; then
    info "Virtual environment already exists at ${VENV_DIR}"
else
    info "Creating virtual environment..."
    run python3 -m venv "$VENV_DIR"
fi

# Shell function to run commands inside the venv
venv_run() {
    if [[ "$DRY_RUN" == true ]]; then
        warn "[DRY-RUN] Would run (in venv): $*"
    else
        source "${VENV_DIR}/bin/activate"
        "$@"
    fi
}

# --- 3. Install dependencies ---
step "3/7 — Install Python dependencies"

info "Installing PyTorch with CUDA ${CUDA_VERSION}..."
venv_run pip install --upgrade pip
venv_run pip install "torch torchvision torchaudio" --index-url "https://download.pytorch.org/whl/${CUDA_VERSION}"

info "Installing ComfyUI requirements..."
venv_run pip install -r "${COMFYUI_DIR}/requirements.txt"

info "Installing huggingface-hub CLI..."
venv_run pip install huggingface-hub

# --- 4. Custom nodes ---
step "4/7 — Install custom nodes"

declare -A CUSTOM_NODES=(
    ["ComfyUI-Manager"]="https://github.com/ltdrdata/ComfyUI-Manager.git"
    ["ComfyUI-ControlNet-Aux"]="https://github.com/kijai/ComfyUI-ControlNet-Aux.git"
    ["comfyui_pixelartdetector"]="https://github.com/ali1234/comfyui_pixelartdetector.git"
    ["comfyui_seamlesstile"]="https://github.com/minus-ze/comfyui_seamlesstile.git"
)

for name in "${!CUSTOM_NODES[@]}"; do
    url="${CUSTOM_NODES[$name]}"
    path="${COMFYUI_DIR}/custom_nodes/${name}"
    if [[ -d "$path" ]]; then
        info "Updating ${name}..."
        run git -C "$path" pull || true
    else
        info "Cloning ${name}..."
        run git clone "$url" "$path"
    fi
done

info "Installing ControlNet-Aux requirements..."
aux_dir="${COMFYUI_DIR}/custom_nodes/ComfyUI-ControlNet-Aux"
if [[ -f "${aux_dir}/requirements.txt" ]]; then
    venv_run pip install -r "${aux_dir}/requirements.txt"
else
    warn "ControlNet-Aux requirements.txt not found, skipping"
fi

# ComfyUI-GGUF (needed for HunyuanVideo)
if [[ "$WITH_HUNYUANVIDEO" == true ]]; then
    gguf_dir="${COMFYUI_DIR}/custom_nodes/ComfyUI-GGUF"
    if [[ -d "$gguf_dir" ]]; then
        info "Updating ComfyUI-GGUF..."
        run git -C "$gguf_dir" pull || true
    else
        info "Cloning ComfyUI-GGUF..."
        run git clone "https://github.com/city96/ComfyUI-GGUF.git" "$gguf_dir"
    fi
fi

# --- 5. Download models ---
step "5/7 — Download models"

if [[ "$SKIP_MODELS" == true ]]; then
    warn "Skipping model downloads (--skip-models)"
else
    hf_download() {
        local repo="$1"
        local filename="$2"
        local local_dir="$3"
        local dest_file="${local_dir}/${filename}"

        if [[ -f "$dest_file" ]]; then
            info "Already exists: ${filename}"
        else
            info "Downloading ${filename} from ${repo}..."
            mkdir -p "$local_dir"
            venv_run huggingface-hub download --repo-id "$repo" --filename "$filename" --local-dir "$local_dir"
        fi
    }

    # Create model directories
    mkdir -p "${COMFYUI_DIR}/models/checkpoints/SDXL"
    mkdir -p "${COMFYUI_DIR}/models/controlnet"
    mkdir -p "${COMFYUI_DIR}/models/loras"
    mkdir -p "${COMFYUI_DIR}/models/vae"

    # DreamShaper 8 (SD1.5 checkpoint)
    hf_download "Lykon/DreamShaper" \
        "DreamShaper_8.safetensors" \
        "${COMFYUI_DIR}/models/checkpoints"

    # Symlink for pruned name reference
    pruned_link="${COMFYUI_DIR}/models/checkpoints/DreamShaper_8_pruned.safetensors"
    if [[ ! -e "$pruned_link" ]]; then
        info "Creating symlink: DreamShaper_8_pruned.safetensors -> DreamShaper_8.safetensors"
        run ln -s "DreamShaper_8.safetensors" "$pruned_link"
    else
        info "Symlink already exists: DreamShaper_8_pruned.safetensors"
    fi

    # ControlNet OpenPose fp16
    hf_download "lllyasviel/ControlNet-v1-1" \
        "control_v11p_sd15_openpose_fp16.safetensors" \
        "${COMFYUI_DIR}/models/controlnet"

    # SDXL Base 1.0
    hf_download "stabilityai/stable-diffusion-xl-base-1.0" \
        "sd_xl_base_1.0.safetensors" \
        "${COMFYUI_DIR}/models/checkpoints/SDXL"

    # SDXL VAE
    hf_download "stabilityai/sd-xl-vae-fp16-fix" \
        "sdxl_vae_1.0.safetensors" \
        "${COMFYUI_DIR}/models/vae"

    # Pixel Art XL LoRA
    hf_download "linamei/mitrick-arl-pixel-art-xl" \
        "pixel-art-xl-v1.1.safetensors" \
        "${COMFYUI_DIR}/models/loras"

    # HunyuanVideo 1.5 I2V models (optional)
    if [[ "$WITH_HUNYUANVIDEO" == true ]]; then
        info "--- HunyuanVideo 1.5 I2V models ---"

        mkdir -p "${COMFYUI_DIR}/models/diffusion"
        mkdir -p "${COMFYUI_DIR}/models/clip"
        mkdir -p "${COMFYUI_DIR}/models/clip_vision"

        # Text encoders
        hf_download "Comfy-Org/HunyuanVideo_repackaged" \
            "clip_l.safetensors" \
            "${COMFYUI_DIR}/models/clip"

        hf_download "Comfy-Org/HunyuanVideo_repackaged" \
            "llava_llama3_fp8_scaled.safetensors" \
            "${COMFYUI_DIR}/models/clip"

        # VAE
        hf_download "Kijai/HunyuanVideo_comfy" \
            "hunyuan_video_vae_bf16.safetensors" \
            "${COMFYUI_DIR}/models/vae"

        # CLIP vision
        hf_download "Comfy-Org/HunyuanVideo_repackaged" \
            "llava_llama3_vision.safetensors" \
            "${COMFYUI_DIR}/models/clip_vision"

        # GGUF model (Q4_K_M distilled, ~4.7GB)
        hf_download "jayn7/HunyuanVideo-1.5_I2V_480p-GGUF" \
            "hunyuanvideo1.5_480p_i2v_cfg_distilled-Q4_K_M.gguf" \
            "${COMFYUI_DIR}/models/diffusion"
    fi
fi

# --- 6. Firewall ---
step "6/7 — Firewall configuration"

if [[ "$INSTALL_FIREWALL" == true ]]; then
    if command -v ufw &>/dev/null; then
        info "Opening port 8188 via ufw..."
        run sudo ufw allow 8188/tcp
    elif command -v firewall-cmd &>/dev/null; then
        info "Opening port 8188 via firewalld..."
        run sudo firewall-cmd --permanent --add-port=8188/tcp
        run sudo firewall-cmd --reload
    else
        warn "No firewall manager found (ufw/firewalld). Manual configuration needed."
    fi
else
    info "Skipping firewall setup. Use --firewall to open port 8188 automatically."
    info "Or run manually: sudo ufw allow 8188/tcp"
fi

# --- 7. Systemd service ---
step "7/7 — Systemd service"

if [[ "$SKIP_SERVICE" == true ]]; then
    warn "Skipping systemd service creation (--skip-service)"
else
    SERVICE_FILE="/etc/systemd/system/comfyui.service"
    CURRENT_USER="$(whoami)"

    if [[ -f "$SERVICE_FILE" ]]; then
        info "Systemd service file already exists at ${SERVICE_FILE}"
        info "To update, run: sudo rm ${SERVICE_FILE} and re-run this script"
    else
        info "Creating systemd service file..."
        SERVICE_CONTENT="[Unit]
Description=ComfyUI Stable Diffusion Server
After=network.target

[Service]
Type=simple
User=${CURRENT_USER}
WorkingDirectory=${COMFYUI_DIR}
ExecStart=${VENV_DIR}/bin/python main.py --listen 0.0.0.0 --port 8188 --force-fp16 --disable-metadata
Restart=on-failure
RestartSec=10
Environment=HOME=${HOME}

[Install]
WantedBy=multi-user.target"

        if [[ "$DRY_RUN" == true ]]; then
            warn "[DRY-RUN] Would create ${SERVICE_FILE} with:"
            echo "$SERVICE_CONTENT"
        else
            echo "$SERVICE_CONTENT" | sudo tee "$SERVICE_FILE" > /dev/null
            sudo systemctl daemon-reload
            info "Service created. Enable and start with:"
            echo "  sudo systemctl enable comfyui"
            echo "  sudo systemctl start comfyui"
        fi
    fi
fi

# --- Summary ---
step "Setup complete!"

cat <<SUMMARY
${GREEN}=========================================${NC}
${GREEN}  ComfyUI Server Setup Summary${NC}
${GREEN}=========================================${NC}

Install directory:  ${COMFYUI_DIR}
Virtual environment: ${VENV_DIR}
CUDA version:       ${CUDA_VERSION}

${YELLOW}Model layout:${NC}
  ${COMFYUI_DIR}/models/checkpoints/DreamShaper_8.safetensors
  ${COMFYUI_DIR}/models/checkpoints/DreamShaper_8_pruned.safetensors (symlink)
  ${COMFYUI_DIR}/models/checkpoints/SDXL/sd_xl_base_1.0.safetensors
  ${COMFYUI_DIR}/models/controlnet/control_v11p_sd15_openpose_fp16.safetensors
  ${COMFYUI_DIR}/models/loras/pixel-art-xl-v1.1.safetensors
  ${COMFYUI_DIR}/models/vae/sdxl_vae_1.0.safetensors
SUMMARY

if [[ "$WITH_HUNYUANVIDEO" == true ]]; then
    cat <<HV_SUMMARY

${YELLOW}HunyuanVideo models:${NC}
  ${COMFYUI_DIR}/models/clip/clip_l.safetensors
  ${COMFYUI_DIR}/models/clip/llava_llama3_fp8_scaled.safetensors
  ${COMFYUI_DIR}/models/vae/hunyuan_video_vae_bf16.safetensors
  ${COMFYUI_DIR}/models/clip_vision/llava_llama3_vision.safetensors
  ${COMFYUI_DIR}/models/diffusion/hunyuanvideo1.5_480p_i2v_cfg_distilled-Q4_K_M.gguf
HV_SUMMARY
fi

cat <<SUMMARY

${YELLOW}Next steps:${NC}

  1. Start ComfyUI manually:
     source ${VENV_DIR}/bin/activate
     cd ${COMFYUI_DIR}
     python main.py --listen 0.0.0.0 --port 8188 --force-fp16

  2. Or start as a service:
     sudo systemctl enable comfyui
     sudo systemctl start comfyui

  3. Verify the server is running:
     curl http://localhost:8188

  4. From your dev machine, test generation:
     export COMFYUI_ADDRESS="<server-ip>:8188"
     python generate_asset.py "test texture" -w texture_tile

${YELLOW}VRAM warning:${NC}
  Never queue SD1.5 and SDXL workflows simultaneously.
SUMMARY

if [[ "$WITH_HUNYUANVIDEO" == true ]]; then
    echo "  Never queue HunyuanVideo and SD workflows simultaneously (Q4 GGUF uses ~8-10GB VRAM)."
fi

echo ""
echo "${GREEN}=========================================${NC}"
