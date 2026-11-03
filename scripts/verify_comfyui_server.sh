#!/usr/bin/env bash
# verify_comfyui_server.sh — Verify ComfyUI server setup
#
# Usage:
#   # Check local server:
#   bash verify_comfyui_server.sh
#
#   # Check remote server:
#   bash verify_comfyui_server.sh --address 192.168.1.151:8188
#
#   # Quick check (just connectivity):
#   bash verify_comfyui_server.sh --quick
#
#   # Also check the HunyuanVideo 1.5 nodes and models:
#   bash verify_comfyui_server.sh --hunyuanvideo
#
# Works unchanged against a Docker deployment (run_comfyui.sh) or the bare-metal
# install from setup_comfyui_server.sh -- it only talks to the HTTP API.

set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

COMFYUI_ADDRESS="${COMFYUI_ADDRESS:-192.168.1.151:8188}"
QUICK=false
CHECK_HUNYUANVIDEO=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --address)        COMFYUI_ADDRESS="$2"; shift 2 ;;
        --quick)          QUICK=true; shift ;;
        --hunyuanvideo)   CHECK_HUNYUANVIDEO=true; shift ;;
        --help|-h)        echo "Usage: $0 [--address HOST:PORT] [--quick] [--hunyuanvideo]"; exit 0 ;;
        *) shift ;;
    esac
done

BASE="http://${COMFYUI_ADDRESS}"
PASS=0
FAIL=0
TOTAL=0

check() {
    local desc="$1"
    local cmd="$2"
    TOTAL=$((TOTAL + 1))
    echo -n "[$TOTAL] ${desc}... "
    if eval "$cmd" &>/dev/null; then
        echo -e "${GREEN}OK${NC}"
        PASS=$((PASS + 1))
    else
        echo -e "${RED}FAIL${NC}"
        FAIL=$((FAIL + 1))
    fi
}

echo "Verifying ComfyUI server at ${BASE}"
echo "----------------------------------------"

# 1. Basic connectivity
check "Server reachable" "curl -sf '${BASE}'"

if [[ "$QUICK" == true ]]; then
    echo -e "\nQuick mode: ${PASS}/${TOTAL} passed"
    exit "$FAIL"
fi

# 2. API endpoints
check "/object_info responds" "curl -sf '${BASE}/object_info/CheckpointLoaderSimple'"

# 3. Checkpoints (DreamShaper_8_pruned.safetensors is the real file;
#    DreamShaper_8.safetensors is the alias some workflows still reference)
check "DreamShaper 8 checkpoint" "curl -sf '${BASE}/object_info/CheckpointLoaderSimple' | grep -q 'DreamShaper_8_pruned.safetensors'"
check "DreamShaper 8 alias" "curl -sf '${BASE}/object_info/CheckpointLoaderSimple' | grep -q 'DreamShaper_8.safetensors'"

# 4. ControlNet
check "ControlNet OpenPose model" "curl -sf '${BASE}/object_info/ControlNetLoader' | grep -q 'control_v11p_sd15_openpose'"

# 5. LoRA
check "Pixel Art XL LoRA" "curl -sf '${BASE}/object_info/LoraLoader' | grep -q 'pixel-art-xl'"

# 6. VAE
check "SDXL VAE" "curl -sf '${BASE}/object_info/VAELoader' | grep -q 'sdxl_vae_1.0'"

# 7. Custom nodes
check "DWPose_Preprocessor (ControlNet-Aux)" "curl -sf '${BASE}/object_info/DWPose_Preprocessor'"
check "SeamlessTile node" "curl -sf '${BASE}/object_info/SeamlessTile'"
check "PixelArtDetectorConverter node" "curl -sf '${BASE}/object_info/PixelArtDetectorConverter'"

# 8. HunyuanVideo 1.5 (optional)
if [[ "$CHECK_HUNYUANVIDEO" == true ]]; then
    echo ""
    echo "HunyuanVideo 1.5 checks:"
    echo "----------------------------------------"
    check "UNetLoaderGGUF (ComfyUI-GGUF)" "curl -sf '${BASE}/object_info/UNetLoaderGGUF'"
    check "DualCLIPLoader node" "curl -sf '${BASE}/object_info/DualCLIPLoader'"
    check "CLIPVisionLoader node" "curl -sf '${BASE}/object_info/CLIPVisionLoader'"
    check "HunyuanVideo15ImageToVideo node" "curl -sf '${BASE}/object_info/HunyuanVideo15ImageToVideo'"
    check "HunyuanVideo 1.5 GGUF model" "curl -sf '${BASE}/object_info/UNetLoaderGGUF' | grep -q 'hunyuanvideo1.5'"
    check "HunyuanVideo 1.5 VAE" "curl -sf '${BASE}/object_info/VAELoader' | grep -q 'hunyuanvideo15_vae_fp16'"
    check "Qwen2.5-VL text encoder" "curl -sf '${BASE}/object_info/DualCLIPLoader' | grep -q 'qwen_2.5_vl_7b_fp8_scaled'"
    check "ByT5 small glyphXL encoder" "curl -sf '${BASE}/object_info/DualCLIPLoader' | grep -q 'byt5_small_glyphxl_fp16'"
    check "SigCLIP vision model" "curl -sf '${BASE}/object_info/CLIPVisionLoader' | grep -q 'sigclip_vision_patch14_384'"
fi

echo -e "\n----------------------------------------"
echo -e "Result: ${GREEN}${PASS} passed${NC}, ${RED}${FAIL} failed${NC} out of ${TOTAL} checks"

if [[ $FAIL -gt 0 ]]; then
    echo -e "\n${YELLOW}Some checks failed.${NC} Common fixes:"
    echo "  - Model not listed?  Check filename matches exactly (case-sensitive)"
    echo "  - Custom node not found? Restart ComfyUI after cloning"
    echo "  - Connection refused?  Verify --listen 0.0.0.0 and firewall"
    exit 1
fi

echo -e "\n${GREEN}All checks passed! Server is ready.${NC}"
