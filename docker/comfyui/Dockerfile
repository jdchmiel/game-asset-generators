# ComfyUI for the 7700x (RTX 3080, 10 GB).
#
# ComfyUI publishes no official Docker image (see
# https://docs.comfy.org/development/deploy/self-hosting), so this is a thin
# one: pinned upstream checkout + the custom nodes this project's workflows
# need. Nothing else. Same idea as triton-throughput-tester's run_triton.sh --
# the image is disposable code, all real data lives on the host.
#
# The image holds NO models. Everything under /models, /input, /output and
# /user is a bind mount from /AI/models/comfyui on the host. You can delete
# and rebuild this image at any time without touching a single checkpoint.
#
# Build (on the 7700x, from the repo root):
#   docker build -t comfyui:local -f docker/comfyui/Dockerfile docker/comfyui
#
# Run: ./run_comfyui.sh

FROM nvidia/cuda:12.6.3-runtime-ubuntu24.04

# Pin the upstream checkout so rebuilds are reproducible. Bump deliberately.
ARG COMFYUI_REF=v0.43.0

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-venv \
        python3-pip \
        git \
        curl \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    VIRTUAL_ENV=/opt/venv \
    PIP_NO_CACHE_DIR=1

WORKDIR /ComfyUI

# torch comes first, from the CUDA index. ComfyUI's requirements.txt lists
# torch unpinned, so installing it first stops pip from "fixing" it with a
# CPU-only wheel. The cu126 wheels are the ones that match this base image.
RUN pip install torch torchvision torchaudio \
        --index-url https://download.pytorch.org/whl/cu126

# Freeze the CUDA torch build so later requirement installs (custom nodes
# pull onnxruntime/opencv and can drag torch along) can never replace it.
RUN pip freeze | grep -E '^(torch|torchvision|torchaudio)==' > /torch-constraints.txt \
    && cat /torch-constraints.txt

RUN git clone --depth 1 --branch ${COMFYUI_REF} \
        https://github.com/Comfy-Org/ComfyUI.git . \
    && pip install -r requirements.txt

# Custom nodes required by workflows/*.json. These URLs are the live ones --
# the ones historically listed in docs/comfyui-setup.md are 404s.
#   ComfyUI-Manager        node management (needs --enable-manager)
#   comfyui_controlnet_aux DWPose_Preprocessor for controlnet_animation.json
#   ComfyUI-PixelArt-Detector  PixelArtDetector* nodes for pixart_character.json
#   ComfyUI-seamless-tiling    SeamlessTile for texture_tile.json
#   ComfyUI-GGUF           UNetLoaderGGUF for hunyuanvideo_i2v.json
RUN cd custom_nodes \
    && git clone --depth 1 https://github.com/Comfy-Org/ComfyUI-Manager.git \
    && git clone --depth 1 -b main https://github.com/Fannovel16/comfyui_controlnet_aux.git \
    && git clone --depth 1 -b main https://github.com/dimtoneff/ComfyUI-PixelArt-Detector.git \
    && git clone --depth 1 -b master https://github.com/spinagon/ComfyUI-seamless-tiling.git \
    && git clone --depth 1 https://github.com/city96/ComfyUI-GGUF.git

# Node-pack deps, installed under the torch constraint above.
RUN cd custom_nodes \
    && for d in ComfyUI-Manager comfyui_controlnet_aux ComfyUI-GGUF; do \
         if [ -f "$d/requirements.txt" ]; then \
           pip install -c /torch-constraints.txt -r "$d/requirements.txt"; \
         fi; \
       done

# Triton JIT-compiles a small C extension the first time a kernel is used, and
# aborts the run with "Failed to find C compiler" if there is none. The
# nvidia/cuda -runtime- base ships no compiler, and torch 2.14 routes some
# plain ops (e.g. the bmm inside the Qwen-VL RoPE table) through Triton, so
# HunyuanVideo text encoding died there. A separate layer (rather than joining
# the apt line above) keeps every expensive layer below cached on rebuild.
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
        libc6-dev \
        python3-dev \
    && rm -rf /var/lib/apt/lists/*

# Bind-mounted by run_comfyui.sh from /AI/models/comfyui on the host.
RUN mkdir -p /models /input /output /user

EXPOSE 8188

# --models-directory keeps every model folder under the single bind mount,
# so nothing (including the Hugging Face cache) is written inside the image.
# --force-fp16 is what the 10 GB card was tuned for; modern ComfyUI also
# dynamic-manages VRAM, but fp16 weights still halve the checkpoint footprint.
# ComfyUI has NO authentication: only expose this on a trusted LAN.
#
# ENTRYPOINT holds the fixed arguments and CMD the tunable ones, so
# `docker run comfyui:local --some-flag` overrides just the tail without
# repeating the whole command line.
ENTRYPOINT ["python", "main.py", \
     "--listen", "0.0.0.0", \
     "--port", "8188", \
     "--enable-manager", \
     "--force-fp16", \
     "--models-directory", "/models", \
     "--input-directory", "/input", \
     "--output-directory", "/output", \
     "--user-directory", "/user"]

# --disable-dynamic-vram turns off comfy-aimdo, the DynamicVRAM weight
# offloader. On this box it aborts the process ("free(): double free detected
# in tcache 2" in host_buffer.HostBuffer.__del__) whenever a large model is
# released -- which is every generation that loads a second model. See beads
# sidescroll_image_tool-isq. Drop this argument once aimdo is fixed upstream.
CMD ["--disable-dynamic-vram"]
