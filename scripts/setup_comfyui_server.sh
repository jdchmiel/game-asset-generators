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
#   --cuda-version X  CUDA toolkit version (default: cu126)
#   --lan-subnet X    LAN allowed to reach port 8188 (default: 192.168.1.0/24)
#   --with-hunyuanvideo  Also install HunyuanVideo 1.5 I2V models (+~20GB)
#
# Prefer Docker? This script is the bare-metal path. See ../run_comfyui.sh
# and ../docker/comfyui/Dockerfile for the containerised setup used on 7700x.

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
CUDA_VERSION="cu126"
INSTALL_FIREWALL=false
SKIP_MODELS=false
SKIP_SERVICE=false
DRY_RUN=false
WITH_HUNYUANVIDEO=false
LAN_SUBNET="192.168.1.0/24"

# --- Parse args ---
while [[ $# -gt 0 ]]; do
    case "$1" in
        --firewall)     INSTALL_FIREWALL=true; shift ;;
        --skip-models)  SKIP_MODELS=true; shift ;;
        --skip-service) SKIP_SERVICE=true; shift ;;
        --dry-run)      DRY_RUN=true; shift ;;
        --comfyui-dir)  COMFYUI_DIR="$2"; shift 2 ;;
        --cuda-version) CUDA_VERSION="$2"; shift 2 ;;
        --lan-subnet)   LAN_SUBNET="$2"; shift 2 ;;
        --with-hunyuanvideo) WITH_HUNYUANVIDEO=true; shift ;;
        --help|-h)
            sed -n '1,25p' "$0" | grep '^#' | sed 's/^# \?//' | tail -n +2
            exit 0
            ;;
        *)
            err "Unknown option: $1"
            echo "Use --help for usage"
            exit 1
            ;;
    esac
done

# Derived after arg parsing so --comfyui-dir is honoured everywhere (incl. systemd ExecStart).
VENV_DIR="${COMFYUI_DIR}/venv"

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
    run git clone https://github.com/Comfy-Org/ComfyUI.git "$COMFYUI_DIR"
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

# Pin the already-installed torch stack so custom-node requirements can't
# silently replace the CUDA build with a CPU/other-CUDA build.
CONSTRAINTS="${COMFYUI_DIR}/torch-constraints.txt"
if [[ "$DRY_RUN" == true ]]; then
    warn "[DRY-RUN] Would write torch constraints to ${CONSTRAINTS}"
else
    "${VENV_DIR}/bin/python" -m pip freeze | grep -Ei '^(torch|torchvision|torchaudio|triton)==' > "$CONSTRAINTS" || true
    info "Pinned torch stack: $(tr '\n' ' ' < "$CONSTRAINTS")"
fi
pip_install_pinned() {
    if [[ -s "$CONSTRAINTS" ]]; then
        venv_run pip install -c "$CONSTRAINTS" "$@"
    else
        venv_run pip install "$@"
    fi
}

# --- 4. Custom nodes ---
step "4/7 — Install custom nodes"

# "install-dir|repo-url|branch" (branch may be empty for the default branch)
CUSTOM_NODES=(
    "ComfyUI-Manager|https://github.com/Comfy-Org/ComfyUI-Manager.git|main"
    "comfyui_controlnet_aux|https://github.com/Fannovel16/comfyui_controlnet_aux.git|main"
    "ComfyUI-PixelArt-Detector|https://github.com/dimtoneff/ComfyUI-PixelArt-Detector.git|main"
    "ComfyUI-seamless-tiling|https://github.com/spinagon/ComfyUI-seamless-tiling.git|master"
)

for entry in "${CUSTOM_NODES[@]}"; do
    IFS='|' read -r name url branch <<< "$entry"
    path="${COMFYUI_DIR}/custom_nodes/${name}"
    if [[ -d "$path" ]]; then
        info "Updating ${name}..."
        run git -C "$path" pull || true
    else
        info "Cloning ${name}..."
        if [[ -n "$branch" ]]; then
            run git clone --branch "$branch" "$url" "$path"
        else
            run git clone "$url" "$path"
        fi
    fi
done

info "Installing ComfyUI-Manager requirements..."
manager_dir="${COMFYUI_DIR}/custom_nodes/ComfyUI-Manager"
if [[ -f "${manager_dir}/requirements.txt" ]]; then
    pip_install_pinned -r "${manager_dir}/requirements.txt"
else
    warn "ComfyUI-Manager requirements.txt not found, skipping"
fi

info "Installing ControlNet-Aux requirements..."
aux_dir="${COMFYUI_DIR}/custom_nodes/comfyui_controlnet_aux"
if [[ -f "${aux_dir}/requirements.txt" ]]; then
    pip_install_pinned -r "${aux_dir}/requirements.txt"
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
    if [[ -f "${gguf_dir}/requirements.txt" ]]; then
        info "Installing ComfyUI-GGUF requirements..."
        pip_install_pinned -r "${gguf_dir}/requirements.txt"
    fi
fi

# --- 5. Download models ---
step "5/7 — Download models"

if [[ "$SKIP_MODELS" == true ]]; then
    warn "Skipping model downloads (--skip-models)"
else
    # Downloads land as plain files in the target folder. --local-dir bypasses
    # the ~/.cache/huggingface/hub snapshot layout, which keeps every weight
    # visible and editable under COMFYUI_DIR/models.
    hf_download() {
        local repo="$1"
        local filename="$2"
        local local_dir="$3"
        local dest_file="${local_dir}/${filename}"

        if [[ -f "$dest_file" ]]; then
            info "Already exists: ${filename}"
        else
            info "Downloading ${filename} from ${repo}..."
            mkdir -p "$(dirname "$dest_file")"
            if [[ "$DRY_RUN" == true ]]; then
                echo "   [DRY RUN] hf download $repo $filename --local-dir $local_dir"
            elif command -v hf >/dev/null 2>&1; then
                hf download "$repo" "$filename" --local-dir "$local_dir"
            elif command -v huggingface-cli >/dev/null 2>&1; then
                huggingface-cli download "$repo" "$filename" --local-dir "$local_dir"
            else
                venv_run hf download "$repo" "$filename" --local-dir "$local_dir"
            fi
        fi
    }

    # Create model directories
    mkdir -p "${COMFYUI_DIR}/models/checkpoints/SDXL"
    mkdir -p "${COMFYUI_DIR}/models/controlnet"
    mkdir -p "${COMFYUI_DIR}/models/loras"
    mkdir -p "${COMFYUI_DIR}/models/vae"
    mkdir -p "${COMFYUI_DIR}/models/diffusion_models"
    mkdir -p "${COMFYUI_DIR}/models/text_encoders"
    mkdir -p "${COMFYUI_DIR}/models/clip_vision"

    # DreamShaper 8 (SD1.5 checkpoint). The repo only ships the pruned file;
    # the alias keeps workflows that name the unpruned file working.
    hf_download "Lykon/DreamShaper" \
        "DreamShaper_8_pruned.safetensors" \
        "${COMFYUI_DIR}/models/checkpoints"

    # Alias for workflows that reference the unpruned name
    alias_link="${COMFYUI_DIR}/models/checkpoints/DreamShaper_8.safetensors"
    if [[ ! -e "$alias_link" ]]; then
        info "Creating alias: DreamShaper_8.safetensors -> DreamShaper_8_pruned.safetensors"
        run ln -sf "DreamShaper_8_pruned.safetensors" "$alias_link"
    else
        info "Alias already exists: DreamShaper_8.safetensors"
    fi

    # ControlNet OpenPose fp16 (fp16 repackaged repo; the upstream repo has no safetensors)
    hf_download "comfyanonymous/ControlNet-v1-1_fp16_safetensors" \
        "control_v11p_sd15_openpose_fp16.safetensors" \
        "${COMFYUI_DIR}/models/controlnet"

    # SDXL Base 1.0
    hf_download "stabilityai/stable-diffusion-xl-base-1.0" \
        "sd_xl_base_1.0.safetensors" \
        "${COMFYUI_DIR}/models/checkpoints/SDXL"

    # SDXL VAE (fp16-safe), renamed to the filename the workflows expect
    hf_download "madebyollin/sdxl-vae-fp16-fix" \
        "diffusion_pytorch_model.safetensors" \
        "${COMFYUI_DIR}/models/vae"
    if [[ -f "${COMFYUI_DIR}/models/vae/diffusion_pytorch_model.safetensors" ]] &&
       [[ ! -f "${COMFYUI_DIR}/models/vae/sdxl_vae_1.0.safetensors" ]]; then
        run mv -f "${COMFYUI_DIR}/models/vae/diffusion_pytorch_model.safetensors" \
                  "${COMFYUI_DIR}/models/vae/sdxl_vae_1.0.safetensors"
    fi

    # Pixel Art XL LoRA, renamed to the filename the workflows expect
    hf_download "nerijs/pixel-art-xl" \
        "pixel-art-xl.safetensors" \
        "${COMFYUI_DIR}/models/loras"
    if [[ -f "${COMFYUI_DIR}/models/loras/pixel-art-xl.safetensors" ]] &&
       [[ ! -f "${COMFYUI_DIR}/models/loras/pixel-art-xl-v1.1.safetensors" ]]; then
        run mv -f "${COMFYUI_DIR}/models/loras/pixel-art-xl.safetensors" \
                  "${COMFYUI_DIR}/models/loras/pixel-art-xl-v1.1.safetensors"
    fi

    # HunyuanVideo 1.5 I2V models (optional)
    if [[ "$WITH_HUNYUANVIDEO" == true ]]; then
        info "--- HunyuanVideo 1.5 I2V models ---"

        # Text encoders (Qwen2.5-VL + ByT5)
        hf_download "Comfy-Org/Hunyuan-Video-1.5" \
            "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors" \
            "${COMFYUI_DIR}/models"

        hf_download "Comfy-Org/Hunyuan-Video-1.5" \
            "split_files/text_encoders/byt5_small_glyphxl_fp16.safetensors" \
            "${COMFYUI_DIR}/models"

        # CLIP vision (required by CLIPVisionEncode in the I2V workflow)
        hf_download "Comfy-Org/Hunyuan-Video-1.5" \
            "split_files/clip_vision/sigclip_vision_patch14_384.safetensors" \
            "${COMFYUI_DIR}/models"

        # Video VAE
        hf_download "Comfy-Org/Hunyuan-Video-1.5" \
            "split_files/vae/hunyuanvideo15_vae_fp16.safetensors" \
            "${COMFYUI_DIR}/models"

        # GGUF diffusion model (Q4_K_M distilled, ~5.1GB) — fits a 10GB card.
        # The fp8_scaled alternative (~9.3GB) does not.
        hf_download "jayn7/HunyuanVideo-1.5_I2V_480p-GGUF" \
            "480p_distilled/hunyuanvideo1.5_480p_i2v_cfg_distilled-Q4_K_M.gguf" \
            "${COMFYUI_DIR}/models/diffusion_models"

        # hf download preserves the repo's subpath; flatten it so ComfyUI's
        # (non-recursive) folder scan sees the files.
        for sub in text_encoders clip_vision vae diffusion_models; do
            for nested in split_files 480p_distilled; do
                if [[ -d "${COMFYUI_DIR}/models/${sub}/${nested}" ]]; then
                    info "Flattening ${sub}/${nested}"
                    run mv -f "${COMFYUI_DIR}/models/${sub}/${nested}"/* "${COMFYUI_DIR}/models/${sub}/"
                    run rmdir "${COMFYUI_DIR}/models/${sub}/${nested}"
                fi
            done
        done
    fi
fi

# --- 6. Firewall ---
step "6/7 — Firewall configuration"

if [[ "$INSTALL_FIREWALL" == true ]]; then
    warn "ComfyUI has NO authentication. Restrict port 8188 to the LAN - never open it to the Internet."
    if command -v ufw &>/dev/null; then
        info "Allowing port 8188 from ${LAN_SUBNET} via ufw..."
        run sudo ufw allow from "$LAN_SUBNET" to any port 8188 proto tcp
    elif command -v firewall-cmd &>/dev/null; then
        info "Allowing port 8188 from ${LAN_SUBNET} via firewalld..."
        run sudo firewall-cmd --permanent --add-rich-rule="rule family=ipv4 source address=${LAN_SUBNET} port port=8188 protocol=tcp accept"
        run sudo firewall-cmd --reload
    else
        warn "No firewall manager found (ufw/firewalld). Manual configuration needed."
    fi
else
    info "Skipping firewall setup. Use --firewall to open port 8188 to the LAN automatically."
    info "Or run manually: sudo ufw allow from ${LAN_SUBNET} to any port 8188 proto tcp"
fi

# --- 7. Systemd service ---
step "7/7 — Systemd service"

info "Running ComfyUI in Docker instead? Use run_comfyui.sh at the repo root and pass --skip-service to this script."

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
ExecStart=${VENV_DIR}/bin/python main.py --listen 0.0.0.0 --port 8188 --enable-manager --force-fp16 --disable-metadata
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
  ${COMFYUI_DIR}/models/checkpoints/DreamShaper_8_pruned.safetensors
  ${COMFYUI_DIR}/models/checkpoints/DreamShaper_8.safetensors (symlink)
  ${COMFYUI_DIR}/models/checkpoints/SDXL/sd_xl_base_1.0.safetensors
  ${COMFYUI_DIR}/models/controlnet/control_v11p_sd15_openpose_fp16.safetensors
  ${COMFYUI_DIR}/models/loras/pixel-art-xl-v1.1.safetensors
  ${COMFYUI_DIR}/models/vae/sdxl_vae_1.0.safetensors
SUMMARY

if [[ "$WITH_HUNYUANVIDEO" == true ]]; then
    cat <<HV_SUMMARY

${YELLOW}HunyuanVideo 1.5 models:${NC}
  ${COMFYUI_DIR}/models/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors
  ${COMFYUI_DIR}/models/text_encoders/byt5_small_glyphxl_fp16.safetensors
  ${COMFYUI_DIR}/models/clip_vision/sigclip_vision_patch14_384.safetensors
  ${COMFYUI_DIR}/models/vae/hunyuanvideo15_vae_fp16.safetensors
  ${COMFYUI_DIR}/models/diffusion_models/hunyuanvideo1.5_480p_i2v_cfg_distilled-Q4_K_M.gguf
HV_SUMMARY
fi

cat <<SUMMARY

${YELLOW}Next steps:${NC}

  1. Start ComfyUI manually:
     source ${VENV_DIR}/bin/activate
     cd ${COMFYUI_DIR}
     python main.py --listen 0.0.0.0 --port 8188 --enable-manager --force-fp16

  2. Or start as a service:
     sudo systemctl enable comfyui
     sudo systemctl start comfyui

  3. Verify the server is running:
     curl http://localhost:8188

  4. From your dev machine, test generation:
     export COMFYUI_ADDRESS="<server-ip>:8188"
     python generate_asset.py "test texture" -w texture_tile

  Note: if this server runs ComfyUI in Docker instead, skip the service steps and
  use run_comfyui.sh at the repo root (models are bind-mounted, not installed here).

${YELLOW}VRAM warning:${NC}
  Never queue SD1.5 and SDXL workflows simultaneously.
SUMMARY

if [[ "$WITH_HUNYUANVIDEO" == true ]]; then
    echo "  Never queue HunyuanVideo and SD workflows simultaneously."
    echo "  On a 10 GB card the Q4_K_M GGUF (~5 GB) plus the Qwen2.5-VL text encoder (~8 GB"
    echo "  on disk) is tight - keep --force-fp16 and close other workflows first."
fi

echo ""
echo "${GREEN}=========================================${NC}"
