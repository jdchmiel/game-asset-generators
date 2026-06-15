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

# 3. Checkpoints
check "DreamShaper 8 checkpoint" "curl -sf '${BASE}/object_info/CheckpointLoaderSimple' | python3 -c 'import sys,json; d=json.load(sys.stdin); assert any(\"DreamShaper_8\" in n for n in d.get(\"CheckpointLoaderSimple\",{}).get(\"input\",{}).get(\"ckpt_name\",[]).split(\",\") if \",\" in d.get(\"CheckpointLoaderSimple\",{}).get(\"input\",{}).get(\"ckpt_name\",[])) or \"DreamShaper_8.safetensors\" in str(d))' 2>/dev/null || curl -sf '${BASE}/object_info/CheckpointLoaderSimple' | grep -q 'DreamShaper_8'"

# 4. ControlNet
check "ControlNet OpenPose model" "curl -sf '${BASE}/object_info/ControlNetLoader' | grep -q 'control_v11p_sd15_openpose'"

# 5. LoRA
check "Pixel Art XL LoRA" "curl -sf '${BASE}/object_info/LoraLoader' | grep -q 'pixel-art-xl'"

# 6. VAE
check "SDXL VAE" "curl -sf '${BASE}/object_info/VAELoader' | grep -q 'sdxl_vae_1.0'"

# 7. Custom nodes
check "DWPreprocessor (ControlNet-Aux)" "curl -sf '${BASE}/object_info/DWPreprocessor'"
check "SeamlessTile node" "curl -sf '${BASE}/object_info/SeamlessTile'"

# 8. HunyuanVideo (optional)
if [[ "$CHECK_HUNYUANVIDEO" == true ]]; then
    echo ""
    echo "HunyuanVideo checks:"
    echo "----------------------------------------"
    check "UNetLoaderGGUF (ComfyUI-GGUF)" "curl -sf '${BASE}/object_info/UNetLoaderGGUF'"
    check "DualCLIPLoader node" "curl -sf '${BASE}/object_info/DualCLIPLoader'"
    check "CLIPVisionLoader node" "curl -sf '${BASE}/object_info/CLIPVisionLoader'"
    check "EmptyHunyuanLatentVideo node" "curl -sf '${BASE}/object_info/EmptyHunyuanLatentVideo'"
    check "HunyuanVideo GGUF model" "curl -sf '${BASE}/object_info/UNetLoaderGGUF' | grep -q 'hunyuanvideo1.5'"
    check "HunyuanVideo VAE" "curl -sf '${BASE}/object_info/VAELoader' | grep -q 'hunyuan_video_vae'"
    check "CLIP L encoder" "curl -sf '${BASE}/object_info/DualCLIPLoader' | grep -q 'clip_l'"
    check "CLIP Vision model" "curl -sf '${BASE}/object_info/CLIPVisionLoader' | grep -q 'llava_llama3_vision'"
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
