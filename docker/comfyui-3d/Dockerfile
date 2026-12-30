# Image-to-3D ComfyUI for the 7700x (RTX 3080, 10 GB).
#
# A THIN layer on top of comfyui:local rather than a copy of its Dockerfile.
# Two reasons, both about risk:
#
#   1. The 3D node pack drags in diffusers/transformers/xatlas/pymeshlab, and
#      those are exactly the packages that can quietly change a working image.
#      Building ON TOP means the pixel-art/animation server keeps running from
#      comfyui:local untouched, and a broken 3D build cannot take it with it.
#   2. Docker layer cache is content-keyed, so any layer shared with the base
#      is already present -- rebuilding this image costs only the node clone.
#
# It also runs as a SEPARATE container on a separate host port, because 10 GB
# of VRAM cannot hold a diffusion checkpoint and a 3D DiT at the same time.
# Stop the other container first:
#
#   docker stop comfyui
#   IMAGE=comfyui:3d NAME=comfyui-3d PORT=8189 ./run_comfyui.sh --build
#
# Build context is the same disposable copy the base image uses:
#   rsync -a docker/comfyui-3d/ 7700x:~/sidescroll-docker-build/docker/comfyui-3d/
#
# The image still holds NO models. Models are bind-mounted read-only, exactly
# as in comfyui:local.

# libglvnd's OpenGL dispatcher, fetched in a throwaway stage because this image
# has no apt (the base removes it). PyMeshLab -- which every Hy3D post-processing
# step round-trips the mesh through -- loads its file-format readers as Qt plugins
# from site-packages/pymeshlab/lib/plugins, and *every* plugin needs libOpenGL.so.0:
#
#   Cannot load library .../libio_x3d.so: (libOpenGL.so.0: cannot open shared
#   object file: No such file or directory)
#
# The failure is quiet. `import pymeshlab` succeeds and MeshSet works in memory,
# but every load_new_mesh(...) call raises "Unknown format for load: ply" -- for
# ply, stl, obj and off alike, which reads like a corrupt mesh or a bad wheel and
# sends you looking in entirely the wrong place. It is a missing system library, and
# `ldd` over the plugin directory shows libOpenGL.so.0 as the only gap: the
# -runtime- CUDA base carries libGL/libGLX/libEGL plus the NVIDIA vendor libs but
# not the glvnd OpenGL shim. Ubuntu 22.04 matches the base image so the copied
# library has the same glibc as everything around it.
FROM ubuntu:22.04 AS glvnd
RUN apt-get update \
    && apt-get install -y --no-install-recommends libopengl0 \
    && rm -rf /var/lib/apt/lists/*

FROM comfyui:local

# Globs so both the symlink and its target come across.
COPY --from=glvnd /usr/lib/x86_64-linux-gnu/libOpenGL.so.0* /usr/lib/x86_64-linux-gnu/

# Hunyuan3D-2 shape + texture wrapper. Chosen over Stability Fast 3D because
# SF3D's weights sit behind a Hugging Face licence gate that needs a token,
# which no script can type, and over TRELLIS because TRELLIS wants more than
# 10 GB unless it is run in its slow low-VRAM path.
#
# Model file: Kijai/Hunyuan3D-2_safetensors -> /models/diffusion_models/
# (matches where the node looks, and it is the one place this deployment
# curates by hand). The remaining pieces are diffusers folders the node
# auto-downloads, so the HF cache MUST be a persistent mount or every
# container restart re-fetches gigabytes -- see HF_HOME in run_comfyui.sh.
RUN cd custom_nodes \
    && git clone --depth 1 https://github.com/kijai/ComfyUI-Hunyuan3DWrapper.git

# Node deps under the same torch freeze the base image uses, so pip can never
# swap the cu126 torch for a CPU build while resolving diffusers.
#
# The three pins after the requirements install are load-bearing -- each one was
# paid for with a failed run -- and they come *after* -r so they override whatever
# the wrapper's unpinned requirements.txt resolves to today.
#
# transformers<5: the 2.0 shape checkpoint stores its DINOv2 conditioner with
# transformers-4.x parameter names,
#   conditioner.main_image_encoder.model.encoder.layer.0.attention.attention.query
# and transformers 5.0 renamed those projections to q_proj/k_proj/v_proj/o_proj.
# Measured in this container by building a tiny Dinov2Model and dumping
# named_parameters(): 5.27.1 yields encoder.layer.0.attention.q_proj, while every
# 4.x release through 4.57.6 still declares self.query. from_single_file assigns
# each parameter the module *declares* and looks it up in the checkpoint, so on 5.x
# every run dies identically:
#   KeyError: conditioner.main_image_encoder...attention.q_proj.weight
# That reads like a corrupt or wrong-version checkpoint. The file is fine; the
# library moved.
#
# diffusers==0.31.0 and huggingface_hub<1.0 are really ONE constraint, not two.
# diffusers 0.44 imports resolve_revision from huggingface_hub
# (diffusers/utils/hub_utils.py), and that name exists only in huggingface_hub 1.x
# -- it is absent from 0.36.2 and every earlier release, checked against the
# 0.25.2/0.30.2/0.34.4/0.36.2/1.0.0/1.32.0 tags. transformers<5 needs hub<1.0. So
# "transformers<5 plus a recent diffusers" cannot import at all: ComfyUI skips the
# whole node pack with
#   ImportError: cannot import name 'resolve_revision' from 'huggingface_hub'
# and queue_prompt then answers missing_node_type for Hy3DModelLoader, which looks
# exactly like the node was never installed. diffusers 0.31.0 predates that import,
# so 0.31.0 + hub<1 + transformers<5 is a set that both imports and loads.
#
# diffusers is NOT where DINOv2 comes from -- the wrapper's conditioner does
# "from transformers import Dinov2Model" -- so chasing the naming bug through
# diffusers releases is a dead end: 0.31.0 has no dinov2 module at all and works
# fine.
#
# pip prints "kernels 0.19.1 requires huggingface-hub>=1.32.0, but you have
# huggingface-hub 0.36.2" during this layer. That conflict is real but harmless
# here: kernels only matters when a model is fetched as an HF kernel package,
# which this graph never does.
RUN pip install -c /torch-constraints.txt -r custom_nodes/ComfyUI-Hunyuan3DWrapper/requirements.txt && \
    pip install -c /torch-constraints.txt \
      "transformers>=4.44,<5" "diffusers==0.31.0" "huggingface_hub<1.0"

# Deliberately NOT installed here: the custom_rasterizer CUDA extension that
# Hunyuan's *texture* pass wants. The node ships wheels for Windows only, so
# on Linux it must be compiled, which needs nvcc -- and this base is the
# nvidia/cuda -runtime- image, which has no toolkit. Texturing therefore
# happens outside ComfyUI (Blender projects the source render onto the mesh)
# rather than here. The 7700x host *does* have /usr/bin/nvcc, so if Hunyuan's
# own paint pass is ever wanted, the move is to rebuild the base on
# nvidia/cuda:12.6.3-devel and compile hy3dgen/texgen/custom_rasterizer here.
