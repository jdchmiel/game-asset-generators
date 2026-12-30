# Hardware analysis

Measured 2026-12-30 on the three hosts this pipeline actually runs on. Every number
below was produced in that session; the exact command is in the
[Evidence appendix](#evidence-appendix). Tags: `[m]` measured here,
`[vendor]` vendor-published spec, `[cfg]` read from a config file, `[calc]` arithmetic
over measured inputs, `[nm]` not measured. Nothing here is a benchmark I did not run.

## TL;DR verdict

- **The 3080 is not the bottleneck for mesh generation; the mesh tail is.** During
  Hunyuan3D diffusion the card sat at **98–100 % SM, 1963–1995 MHz, drawing 226 W mean
  / 379 W peak** (60–100 % of the 380 W limit `[m]`), then went **fully idle (0 %,
  12–15 W, 210 MHz) for 12–25 s** while the host ran pymeshlab decimation at
  **~1 % of 16 threads** `[m]`. That idle tail is **a third or more of the 35.5 s median
  per-mesh wall time** (n=9 timed runs, 31.2–42.3 s) `[m]`.
- **VRAM, not compute, is what concurrency costs.** Running a mesh job and an SDXL
  job at once peaked at **9428 MiB of 10240 MiB** and forced ComfyUI to log
  `loaded partially; ... 1308.95 MB offloaded` — SDXL sampling dropped
  **3.31 → 1.62 it/s** and the job went **11.04 s → 22.94 s** server-side
  (wall **13.3 s → 25.2 s**, 1.9×) `[m]`. Both jobs finished; nothing OOM'd.
- **System RAM is already overcommitted, not VRAM.** Peak RSS (VmHWM) per container
  was **9.42 GiB + 9.06 GiB = 18.5 GiB** resident on a **14.77 GiB** host `[m]`, with
  **6.4 GiB currently in swap** and `MemAvailable` bottoming at **1.5 GiB** during the
  overlapping run `[m]`. Neither container has a memory limit (`Memory=0`) `[m]`.
- **The mesh compute itself is cheap: median 35.5 s per mesh** (n=9 serial runs,
  31.2–42.3 s, mean 35.5 s), server-side **21.8–31.4 s** `[m]`. An SD1.5 512² texture is **2.68 s**
  `[m]`. No mesh run I did failed for hardware reasons; 20 days of journal contain
  **zero kernel OOM-kill events** `[m]`.
- **The 9700x caps at 8 concurrent sequences because `radiance.yaml` says
  `max-num-seqs: 8`** `[cfg]` — not cores (16 threads at 3 %), not card VRAM
  (31.8 GiB/card), and its 8 KV queues were never saturated in 26 h of log
  (0 queue-full/preempt lines, every request logged `n=1`) `[m]`.

## Measured inventory

| | **7700x** (generation server) | **9700x** (LLM server) | **grace** (spare box) |
|---|---|---|---|
| Role | ComfyUI image + mesh | radiance `q38fn` + open-webui | idle; one open-webui container |
| CPU | 16 threads `[m]` | Ryzen 7 9700X, 8C/16T `[m]` | Ryzen 7 8745H, 8C/16T, boost 4966 MHz `[m]` |
| ISA | — | AVX-512 present | `avx512f … avx512_bf16 avx512_vnni` `[m]` |
| RAM | **14.77 GiB**, 6,401 MiB in swap `[m]` | **121.1 GiB**, 7.8 GiB free `[m]` | **89.9 GiB**, 87 GiB free / 2.5 GiB used `[m]` |
| GPU | RTX 3080 **10240 MiB**, driver 620.73.04, torch 2.14.1+cu126, 68 SMs, L2 5 MiB `[m]` | 2× Radeon AI PRO R9700 (Navi 48, `gfx1200` per `rocminfo`, `lspci` both `rev c0`), **34,208,743,424 B each, 34.01 GB used each**, + iGPU 2.1 GiB `[m]` | Radeon 780M iGPU (`gfx1103`, RDNA3): **12 CUs @ 2600 MHz** `[m]`, 2 GiB aperture, GTT 85,899,345,920 B `[m]` |
| PCIe | **gen4 ×16 (16.0 GT/s), and max = gen4 ×16 → not degraded** `[m]` | `/dev/kfd` + `/dev/dri` passed to the container `[m]` | amdgpu loaded, `/dev/dri/renderD128` `[m]` |
| Power/thermals | power limit **380 W** (default 380, max 400) `[m]`, highest draw seen **379 W** (370 W in the concurrent test), peak temp **68 °C** — no thermal throttling observed `[m]` | container at 3.46 % CPU `[m]` | 2.5 GiB RAM used, no GPU job `[m]` |
| Workload resident | 2 ComfyUI 0.43.0 containers, both `--force-fp16 --disable-dynamic-vram` `[m]`; idle VRAM held **4908 MiB** with an empty queue `[m]` | radiance RSS **108.4 GiB** `[m]`, model file **121,969,901,568 B** `[m]` | open-webui pointing at `host.docker.internal:8000`, and **nothing listens on 8000** `[m]` → dead config |
| Disk | root **88 GiB free** of 457; weights ≈ 30.8 GiB on disk; NVMe direct **2.9 GB/s write / 3.3 GB/s read** `[m]` | model on NVMe, read at **3.6 GB/s** during load `[m]` | — |
| Network | **1 Gb/s** (`ethtool enp12s0`) `[m]` | — | — |
| Local dev box (4th machine) | Ryzen 5 PRO 7540U, 6C/12T, 12.67 GiB RAM, 12 cores `[m]`; **no AVX-512** (dev-box flag list) | | |

## Bottleneck per stage

| Stage (measured wall) | What limits it today | Evidence |
|---|---|---|
| SD1.5 texture 512² (`texture_tile`) — **2.68 s** `[m]` | GPU compute. Nothing else is in the way; client CPU 2 %. | E1 |
| SDXL 832×1216 (`photoreal_character`) — **13.3 s warm**, 35.3 s on a cold/pressured pack `[m]` | GPU compute when free; **GPU memory otherwise**. Same job under a concurrent mesh job: 22.94 s server-side with `1308.95 MB offloaded`, 32 steps at 1.62 it/s instead of 3.31 `[m]`. | E2, E3 |
| Both jobs at once — SDXL 25.2 s / mesh 43.6 s `[m]` | **VRAM capacity**, not compute: peak **9428/10240 MiB**, and ComfyUI's two processes cannot share pools, so it offloads to host RAM instead of failing. Whole-host CPU stayed at **0.8 %** while the card did the extra shuffling. | E3 |
| Hunyuan3D **diffusion+decode** (≈12–13 s of the run) | **GPU compute, at the power cap when the card is to itself**: 98–100 % SM, 226 W mean / **379 W peak** against a 380 W limit, torch `max_memory=4.315 GB`, `max_reserved=4.344 GB` `[m]`. Not VRAM-bound (card peak 8432 MiB alone), not CPU-bound. Under a concurrent image job the same stage draws 351 W mean / 370 W peak at 100 % `[m]` — the card is saturated either way. | E4, E5 |
| Hunyuan3D **decimation/cleanup tail** (12–25 s of the 35.5 s median `[m]`) | **Single-threaded CPU work with the GPU idle** — `Reduced faces … 19962 vertices and 40000 faces`, host CPU ~1 % of 16 threads, card at 0 % / 210 MHz / 12–15 W `[m]`. Amdahl-limited, so a bigger GPU buys nothing here. | E4, E6 |
| Local `--surface --pbr` post-processing — **6.66 s**, 31 % CPU, 116 MiB RSS `[m]` | Not a bottleneck; the PBR derivation itself is ~0.25 s of it (timestamps of the five derived maps) `[m]`. | E7 |
| Local `check_tiling.py` — **0.14 s** at 707 % CPU `[m]` | Nothing. It already uses 7 cores. | E7 |
| Local Blender headless 4-view preview of a 40k-tri GLB — **1.12 s**, 175 % CPU, 625 MiB RSS `[m]` | Not multi-threaded enough to matter; 1.12 s. | E7 |
| LLM serving (`q38fn`) | 1046 requests over 3 h: decode **74.8 / 204.1 / 294.4 tok/s** (min/median/max), ttft 0.22–0.57 s `[m]`. Concurrency is capped by config, not silicon. | E8 |
| Model loading (both packs) | **System-RAM/swap churn**, not disk: 65.89 GiB in 19.8 s (3.6 GB/s `[m]`) on the healthy box; on 7700x the containers' peak RSS alone (**18.5 GiB**) exceeds RAM (14.77 GiB), only ~1.3 GiB survives as page cache, and swap is 6.4 GiB deep against a 2.9 GB/s NVMe `[m]`. | E9 |

## The grace question

**Can grace run the current GPU workloads? No, and the arithmetic is not close.**

- 780M peak FP32 = 12 CUs × 128 lanes × 2 FMA × 2.6 GHz = **0.80 TFLOPS `[calc]`**
  (CUs and 2600 MHz are `[m]` from `rocminfo`; 128 lanes/ALU `[vendor]`).
- 3080 peak FP32 = 68 SMs × 128 × 2 × 2.115 GHz = **36.8 TFLOPS `[calc]`** against
  NVIDIA's published **29.76 TFLOPS at 1710 MHz `[vendor]`**. Ratio ≈ **39× `[calc]`**.
  Applied to the measured 11.04 SDXL steps-32 run that is ~7 min per image `[calc]`,
  and ~19 min per mesh on the measured 12–13 s diffusion `[calc]`.
- The 3080's memory bandwidth is **760 GB/s `[vendor]`** (NVIDIA's figure; the measured
  9251-9501 MHz memory clock `[m]` is consistent with it, but the 320-bit bus width is a
  spec, not a measurement). grace's ceiling is DDR5/LPDDR5 dual-channel `[vendor]` and
  never revealed by `lshw` without root `[nm]` — grace's own
  single-threaded memcpy measured **41.9 GB/s** `[m]`, an upper-ish bound on what a
  stream would see. On the numbers above that is roughly **18× less copy bandwidth `[calc]`**,
  but note the asymmetry in confidence: the grace figure is a measurement and the
  760 GB/s is a datasheet figure, so read the ratio as an upper bound on grace's honesty
  rather than a clean comparison.
- `PyTorch` is **not installed** on grace, ROCm userspace is (`rocminfo`, `hipcc`,
  MIOpen) `[m]`. **Any grace GPU throughput claim would be `[nm]`, so I make none.**
- grace does have **GPU memory capacity** the 3080 lacks: the amdgpu GTT aperture is
  **85.9 GB** against the mesh pipeline's measured 4.34 GiB torch reservation `[m]`.
  Whether PyTorch-on-ROCm could exploit that in a container is unmeasured.

**Is grace better for the CPU work? Marginally, and the work is too small to matter.**

| same script `[m]` | dev box (6C/12T) | 7700x (16T) | grace (8C/16T) |
|---|---|---|---|
| 256 MiB memcpy | 32.0 GB/s | 38.3 GB/s | **41.9 GB/s** |
| scalar float loop, 20 M iters | 1.37 s | 0.99 s | **0.85 s** |

grace is +31 % bandwidth and +38 % single-thread over the dev box (the dev box has no
AVX-512; grace's `avx512_bf16`/`avx512_vnni` are present `[m]` but Blender headless and
numpy post-processing do not use them). Moving a 1.12 s Blender render or a 6.66 s PBR
pass to a machine reached over a **1 Gb/s** link (125 MB/s `[m]`) costs more in
transfers than it saves. **Do not move the CPU stages.**

**Where grace genuinely helps: RAM capacity, and that is the honest DDR5 trade-off.**
grace has **87 GiB free** where 9700x has **7.8 GiB free** (radiance holds 108.4 GiB)
and 7700x has 14.77 GiB total with 6.4 GiB already swapped `[m]`. If you want a CPU/iGPU
LLM fallback tier, capacity is not the problem on grace — bandwidth is: a model reading
weights from memory at grace's measured **41.9 GB/s** copy rate is bandwidth-bound: at
~0.5 B of weight traffic per token per GiB of resident weights that is single-digit
tok/s for a 30–70 B model `[calc]`, against **204 tok/s median** measured on 9700x `[m]`. grace is a *resilience* box, not a *throughput* box.
CPU-only LLM throughput on grace is `[nm]` (would have required installing a runtime).

## Recommendations, ranked

| # | Change | Measured cost it removes | Expected effect | Why it would **not** fix things |
|---|---|---|---|---|
| 1 | **Stop letting the GPU idle during decimation**: move face reduction off the critical path (own worker, or run it after the response returns) | 12–25 s of 0 %-utilisation tail per mesh `[m]` | 35.5 s → ~25 s per mesh (**~1.4×**) with zero hardware spend; also removes the "mesh jobs block the GPU twice" effect | It is not RAM, VRAM, or clock speed. A 4090/5090 would leave this tail exactly as long as it is now, because the card is already at 0 % during it |
| 2 | **Give 7700x the headroom it is out of: 32 GiB RAM** (no container limit exists today, `Memory=0` `[m]`) | 18.5 GiB peak RSS vs 14.77 GiB RAM, 6.4 GiB swap, `MemAvailable` → 1.5 GiB, cold pack load 35.3 s `[m]` | Removes the page-cache eviction that makes each pack swap pay NVMe (2.9 GB/s `[m]`); removes the swap depth that turned concurrent runs into a 1.9× slowdown | It will **not** raise throughput of a single job: during a busy phase the host used **0.8 %** CPU and the card was at 100 %. More RAM cannot make the card faster, and it cannot fit two peak jobs in **10240 MiB** |
| 3 | **A second GPU (or one bigger card) so the two packs stop negotiating** | The 2.0× penalty measured in E3: SDXL 11.04 s → 22.94 s when a mesh held VRAM `[m]` | Real image+mesh concurrency; the `never queue mesh and SDXL in one graph` rule becomes a preference instead of a necessity | It is the **only** row that fixes VRAM, and it is also the only one that fixes nothing that is currently costing a failed run: no run I measured OOM'd; there is no GPU-waiting queue (`queue_running: []` between jobs `[m]`); and the mesh tail from row 1 would still be there |
| 4 | **Raise `max-num-seqs` on 9700x above 8, if you ever exceed one session** | Nothing today: 0 queue-full/preempt events in 26 h and every request logged `n=1` `[m]` | Would let 2+ agents share the server; the KV pool is already sized at `8 × 262144` with only **24 %** backed (`4.38 GiB` VRAM KV/card, `3.13 GiB` paged = 500,348 tokens) `[m]` | **Do not do this first.** The binding resource is RAM for the host KV tier (32 GiB) and the pinned n-gram table (47.68 GiB) on a box with **7.8 GiB free** — and radiance could not even `mlock` its 8.62 GiB host pool because `RLIMIT_MEMLOCK` is **8 MiB** (`run.sh` passes no `-ulimit memlock`) `[m]`. Fix the ulimit before the slot count |
| 5 | **Move LLM hosting to grace** | Nothing measured | — | Two separate blockers. Compute: grace exposes one 12-CU iGPU at ~**0.8 TFLOPS FP32 `[calc]`**, and it has no PyTorch at all `[m]`, while radiance 2.9.0 is serving today from two `gfx1200` RDNA4 cards (Radeon AI PRO R9700) with **31.8 GiB claimable each** `[m]`, against grace's single RDNA3 `gfx1103` iGPU. Even if grace's 80 GiB GTT `[m]` could hold the weights, the cards are what make 204 tok/s possible, and grace has no equivalent. Capacity elsewhere: the 122 GB model would have to travel over the **1 Gb/s** link (125 MB/s `[m]`), ~16 min per pass. Strictly worse on every axis except free RAM |
| 6 | **Move CPU/Blender work to grace or 9700x** | Nothing: Blender 1.12 s, tiling gate 0.14 s, PBR pass 6.66 s `[m]` | +31 % memcpy / +38 % single-thread if it mattered `[m]` | It does not matter. 100 % of measured local post-processing is under 7 s, and the transfer path is 1 Gb/s. The dev box is not the constraint |
| 7 | **Hosted GPU bursts for SDXL/mesh** | Would only help throughput you are not currently short of (queue empty `[m]`) | — | Per-mesh cost falls on 36 s of work; the *cost* today is discarded takes, i.e. model quality (see next section), which a rented card reproduces exactly. Also: egress/tunnel is 1 Gb/s `[m]`, and hourly pricing is `[nm]` |
| 8 | **Do nothing** | — | Mesh pipeline works: 6+ meshes in ~25 min of probing, 0 hardware failures `[m]` | The 6.4 GiB swap and 1.5 GiB `MemAvailable` under overlap are a real cliff that the next experiment will find by accident, and both ComfyUI processes keep **4.9 GiB of VRAM pinned while idle** `[m]`, which is the reason row 3 is tempting |

## What was NOT hardware's fault

From `git log --oneline -20` `[m]` and the open beads issues `[m]`, today's time went to:

- **Model defects, not machines.** `sidescroll_image_tool-mix`: single-view Hunyuan3D-2.0
  encloses the character in a diorama box (back plate + side walls + floor welded to the
  shoulders/hips), reproducing **at the same seed, masked and unmasked alike** — so the
  mask input is not the cause and no amount of VRAM changes it. Its detection had to be
  invented from geometry (`worst_tenth[z]` 19 % clean vs 53–69 % sheeted; side-face area
  0–5 % clean vs 23–38 % enclosing) because bounding boxes look healthy
  (masked run measured 1.50 × 0.47 × 1.97) `[m]`.
- **Gate work, deliberately paid for:** `check_character.py` gate (`oh2`, `3at`),
  `check_animation.py` (`kcr`), and the shipped `check_pbr.py` / `check_tiling.py` /
  `check_size.py` gates `[m]`.
- **Known model/method limits, filed not fixed:** colour keying cannot matte photoreal
  renders (`azp`), TRELLIS.2 not installed (`cmf`), pipeline documentation (`ryy`).
- **Real commits today were software, and the hardware was not in any of them:**
  `52fc118` image-to-mesh pipeline on a second container, `2a118f5` templates/palettes/
  multi-view/alpha tolerance, `39b1a8b` follow-up triage `[m]`.
- **The serialisation rule is config, and it is currently cheap.** `6j7` says "never
  queue mesh model and SDXL in one graph" `[cfg]`. My deliberate violation (E3) did not
  crash: it cost SDXL 2.0×. Two containers already coexist with **4908 MiB idle VRAM**
  and **zero queueing** `[m]`, so today's rule costs ~0 s — it just caps what you could
  do without row 3.
- **The historic exit-code-137 event is still unexplained, and it was not the OOM
  killer.** 20 days of journal contain no `oom-killer` / `memory cgroup out of memory`
  lines, and both containers report `exit=0 oom=false restarts=0` `[m]`. 137 with
  `OOMKilled=false` means SIGKILL from something else (`docker stop`/`kill`, or a daemon
  restart) — `dmesg` needs root, so the cause remains `[nm]`.

## What I could not measure

- `dmesg`/kernel ring and `dmidecode` on 7700x and grace: `sudo -n` is refused. So
  hardware-level OOM history, DIMM speed/lane count, and the true origin of exit 137 are
  `[nm]`.
- **Any GPU throughput on grace.** No PyTorch, and `pip install` was out of scope `[nm]`.
- GPU **FP16 tensor** peak on the 3080: not measured (no tensor benchmark run). The
  39× ratio uses FP32 only, so it understates the 3080 `[nm]`.
- radiance **saturating 8 slots** — never happened during observation, so "hardware
  would have coped with 16" is inference from its own sizing lines, not a measurement `[nm]`.
- Hosted-GPU pricing, and any cross-cloud transfer cost `[nm]`.
- Absolute end-to-end wall of a `--count` batch or a multi-action animation run
  (not part of this session's jobs) `[nm]`.
- Whether the 4.9 GiB idle VRAM pin is ComfyUI's cache policy or `--disable-dynamic-vram`
  specifically: I read the flag `[m]` but did not A/B it (would have needed a container
  restart, which is out of scope) `[nm]`.

## Evidence appendix

All commands were run from the dev box. `7700x` = `ssh -o BatchMode=yes -p 9623 7700x`;
`9700x`/`grace` are plain hosts. Sampler helpers:
`scripts/probe_gpu_sampler.sh` (run on 7700x) and `scripts/probe_gpu_job_local.sh`.

**E1 — SD1.5 texture job, client-side.**
```
$ COMFYUI_ADDRESS=192.168.1.151:8188 .venv/bin/python generate_asset.py \
    "cave stone wall, mossy mortar, seamless" -w texture_tile --seed 7 -o outputs/hwprobe_img
wall=2.68 s (CPU 2 %), 7 files written
```

**E2 — SDXL warm vs cold.**
```
$ COMFYUI_ADDRESS=192.168.1.151:8188 .venv/bin/python generate_asset.py \
    "medieval ninja assassin, ... plain green screen background" -w photoreal_character -o outputs/hwprobe_sdxl
  seed=201 wall=37.1s      # first SDXL hit of the session; log shows a partial load then 35.29 s
  seed=202 wall=13.3s
  seed=203 wall=13.0s
  seed=210 wall=13.3s      # run immediately *after* a mesh job: no cross-container penalty when free
```

**E3 — mesh + SDXL overlapping on one card (deliberate violation of the one-graph rule).**
```
# sampler: ssh 7700x 'bash /tmp/probe_gpu_sampler.sh 150 0.5 8189'   (own session)
# job A : generate_model.py <prep png> --seed 777   -> MESH wall=43.6s
# job B : generate_asset.py ... -w photoreal_character --seed 301  -> SDXL wall=25.2s
samples=168 window=98.7s
vram  peak=9428 MiB (of 10240)   watts peak=369.87 mean over busy samples=351
host-cpu peak during busy samples=0.8 % of 16 threads
min host MemAvailable=1541 MiB   swap used peak=6401 MiB
cgroup peak: comfyui 8.96 GiB + comfyui-3d 3.95 GiB = 12.91 GiB of 14.77 GiB RAM
# docker logs --since 6m comfyui
[INFO] loaded completely; 5709.92 MB usable, 4897.05 MB loaded, full load: True
100%|██████████| 32/32 [00:09<00:00,  3.31it/s]
[INFO] Prompt executed in 11.04 seconds          <- warm, card to itself
[INFO] got prompt
[INFO] loaded partially; 3597.48 MB usable, 3588.09 MB loaded, 1308.95 MB offloaded, ...
100%|██████████| 32/32 [00:19<00:00,  1.62it/s]
[INFO] Prompt executed in 22.94 seconds          <- concurrent with the mesh job
```

**E4 — mesh job sampled at 0.5 s (`probe_gpu_sampler.sh`).**
```
diffusion phase: GPU 98-100 % / 8432 MiB / 226-351 W / sm 1963-1995 MHz / 67-68 °C
                 whole-host CPU 0-1 %, loadavg 0.7-0.8
idle tail:       GPU 0 % / 12-15 W / sm 210 MHz, host CPU ~1 %, for 12-25 s per run
```

**E5 — mesh stage detail + per-run walls.**
```
$ docker logs --since 25m comfyui-3d
Diffusion Sampling:: 100%|██| 30/30 [00:12<00:00, 2.46it/s]
[INFO] Allocated memory: memory=2.115 GB
[INFO] Max allocated memory: max_memory=4.315 GB
[INFO] Max reserved memory: max_reserved=4.344 GB
FlashVDM Volume Decoding: 100%| 64/64 [00:00<00:00, 253.14it/s]
[INFO] Decoded mesh with 599120 vertices and 1198316 faces
[INFO] Reduced faces, resulting in 19962 vertices and 40000 faces
[INFO] Prompt executed in 21.82 seconds            (also seen 24.80 / 29.70 / 31.40 s)

serial client-side walls, same prep input (9 runs):
  31.23 32.37 35.05 36.95          # one loop, seeds 401-404
  35.11 35.62 35.95 32.80 42.30    # separate runs earlier in the session
  -> median 35.48 s, mean 35.47 s, range 31.23-42.30 s
  (one further run measured 43.6 s, but that one overlapped an SDXL job: E3)
```

**E6 — idle GPU with no work (both packs resident).**
```
$ nvidia-smi --query-gpu=memory.used,utilization.gpu,power.draw --format=csv,noheader
4908 MiB, 0 %, 17.06 W
$ docker exec comfyui curl -s localhost:8188/queue
{"queue_running": [], "queue_pending": []}
$ nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
1020387, 2472 MiB          # comfyui   (8188)
1022037, 2414 MiB          # comfyui-3d (8189)
```

**E7 — local CPU stages.**
```
$ /usr/bin/time -v .venv/bin/python generate_asset.py "cave stone wall, ..." --surface --pbr --size 512x512 -o outputs/hwprobe_pbr
  Percent of CPU this job got: 31 %     Elapsed: 0:06.66     Max RSS: 118788 kB
  (PBR derivation itself ≈ 0.25 s: mtime gap across the five derived maps, 512 px + 128 px)
$ /usr/bin/time -v .venv/bin/python scripts/check_tiling.py outputs/hwprobe_pbr/*_original.png
  Percent of CPU: 707 %     Elapsed: 0:00.14
$ /usr/bin/time -v ~/opt/blender -b --factory-startup --python scripts/render_mesh_preview.py -- <40k-tri glb> out.png
  User 1.31 s  System 0.65 s  Percent of CPU 175 %  Elapsed 0:01.12  Max RSS 639916 kB
```

**E8 — 9700x LLM identity and limits.**
```
$ ssh 9700x 'cat /AI/models/rad/qwen3.8-next-flash-fp8-iq4r-moe/radiance.yaml'
models:
  q38fn:
    model: /models/qwen3.8-next-flash-fp8-iq4r-moe.rad
    tp: 2
    max-num-seqs: 8                     # <- the "8 slots"
    max-model-len: 262144
    placement: expert_tiered
    host-pool-mib: 16384
    kv-cache-dtype: i8
    prefix-cache-mib: 32768
    checkpoint-slots: 64
    max-num-batched-tokens: 2048
$ ssh 9700x 'docker inspect charming_dijkstra --format "{{json .HostConfig.Ulimits}}"'
[]                                     # so RLIMIT_MEMLOCK stays at 8 MiB:
$ docker logs charming_dijkstra | grep mlock
W[0] device: the pinned range 0x708cbea00000 (8.62 GiB) could not be locked against
swap (mlock2: Cannot allocate memory), RLIMIT_MEMLOCK is 8.00 MiB
$ docker logs charming_dijkstra | grep -E "fleet|kv cache|kv_attn|kv tiers|n-gram|load:"
fleet: 1 model(s) on card(s) 0,1,2; queue-reserve 8 hardware queue(s) (328.00 MiB of a card, offload leaves 4)
kv cache 4.38 GiB 17% of elastic -- 24% backing of the worst case (8 sequences all at
  262144 tokens): 1.9 full-length sessions
kv_attn full 13 layers block 4 tok page 26.20 KiB 125087 blocks = 3.13 GiB (500348 tokens)
kv tiers: a finished conversation's KV is copied to host memory at once (32.00 GiB, 569624 entries, 2278496 tokens)
placement: n-gram table copied into pinned memory the cards read, 47.68 GiB in 16.4 s
load: one pass over the container, 65.89 GiB read in 19.8 s (3.6 GB/s) for 2 rank(s)
$ docker logs --since 3h charming_dijkstra | grep -oE "[0-9.]+ tok/s" | sort -n
n=1046 min=74.8 median=204.1 max=294.4       (ttft seen 0.22-0.57 s)
$ docker logs --since 26h charming_dijkstra | grep -icE "queue full|no slot|all slots|rejected|preempt|evict"
0
$ docker logs --since 3h charming_dijkstra | grep -oE " n=[0-9]+ " | sort | uniq -c | head -2
    1046 n=1                              # every request used exactly one slot
$ rocm-smi --showmeminfo vram
GPU[0] VRAM Total 34208743424 B / Used 34014629888 B      (same for GPU[1])
$ docker stats charming_dijkstra          # 108.4 GiB / 121.2 GiB, 3.46 % CPU
$ ls -l .../qwen3.8-next-flash-fp8-iq4r-moe.rad     # 121,969,901,568 B = 114 GiB
```

**E9 — 7700x containment, memory, and the 137 hunt.**
```
$ docker inspect comfyui comfyui-3d --format '{{.Name}} exit={{.State.ExitCode}} oom={{.State.OOMKilled}} restarts={{.RestartCount}} memlimit={{.HostConfig.Memory}} shm={{.HostConfig.ShmSize}} restart={{.HostConfig.RestartPolicy.Name}}'
/comfyui     exit=0 oom=false restarts=0 memlimit=0 shm=67108864 restart=unless-stopped
/comfyui-3d  exit=0 oom=false restarts=0 memlimit=0 shm=67108864 restart=unless-stopped
$ grep -E "^(VmHWM|VmSwap)" /proc/1020387/status /proc/1022037/status   # 40 min after the jobs
VmHWM 9,058,972 kB / VmSwap 2,323,096 kB     (1020387)
VmHWM 9,420,804 kB / VmSwap 3,815,112 kB     (1022037)
$ sudo journalctl --since "20 days ago" | grep -iE "oom-killer|killed process|memory cgroup out of memory"
(no OOM-kill lines; only systemd-oomd.socket activation)
$ free -b | head -3
Mem:  total 15,858,515,968  used 10,654,240,768  available 5,204,275,200
Swap: total 8,589,930,496  used 6,654,943,232
$ grep -E "^(Dirty|Cached):" /proc/meminfo     -> Cached 1,343,000 kB, Dirty 3,124 kB
$ dd if=/dev/zero of=~/probe_dd.bin bs=1M count=6000 oflag=direct  -> 2.9 GB/s
$ dd if=~/probe_dd.bin of=/dev/null bs=1M iflag=direct             -> 3.3 GB/s
$ df -h /                                      -> 88 GiB free of 457 (80 % used)
$ du -sh /AI/models/comfyui/models/*           -> checkpoints 8.5G, text_encoders 9.2G,
                                                  diffusion_models 9.4G, vae 2.7G, +2.3G
$ ethtool enp12s0 | grep Speed                 -> Speed: 1000Mb/s
$ cat /sys/bus/pci/devices/0000:01:00.0/{current,max}_link_{speed,width}
16.0 GT/s PCIe / 16   and   16.0 GT/s PCIe / 16              # gen4 x16, not degraded
$ nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.gen.max --format=csv  -> 4, 4
$ nvidia-smi -q | grep -A4 "Max Clocks"        -> SM 2115 MHz
$ nvidia-smi -q | grep -iE "Power Limit"       -> Current/Default 380.00 W, Max 400 W
$ docker exec comfyui python -c "import torch;print(torch.cuda.get_device_properties(0))"
total_memory=9896MB, multi_processor_count=68, L2_cache_size=5MB, major=8 minor=6,
torch 2.14.1+cu126
$ nproc; free -b            # 7700x -> 16 threads, 15,858,515,968 B RAM    [m]
```

**E10 — grace.**
```
$ lscpu | grep -E "Model name|CPU\(s\)|Core|Thread"
AMD Ryzen 7 8745H w/ Radeon 780M Graphics / CPU(s) 16 / 8 cores / 2 threads per core
$ free -b | head -2   -> total 96,482,983,936  used 2,753,449,984  available 93,729,533,952
$ rocminfo | grep -E "Marketing Name|Compute Unit|Max Clock Freq"
  AMD Radeon 780M Graphics / Compute Unit 12 / Max Clock Freq. (MHz) 2600
  (CPU agent: Compute Unit 16, Max Clock Freq. 4966)
$ cat /sys/class/drm/card1/device/mem_info_vram_total  -> 2147483648   (2 GiB aperture)
$ cat /sys/class/drm/card1/device/mem_info_gtt_total   -> 85899345920  (80 GiB GTT)
$ ls /opt/rocm/bin | grep -E "hipcc|clinfo|MIOpen"     -> present; python3 has no numpy
$ python3 -c "import torch"                            -> ModuleNotFoundError: torch
$ lshw -short -C memory -> "96GiB System memory" (no speed/lanes; dmidecode needs root [nm])
$ python3 /tmp/pybench.py     # same file run on all three machines
  grace : memcpy_256MiB GB/s=41.9   float_loop_20M s=0.85
  7700x : memcpy_256MiB GB/s=38.3   float_loop_20M s=0.99
  devbox: memcpy_256MiB GB/s=32.0   float_loop_20M s=1.37
```

**E11 — vendor specs used only for the comparison arithmetic.**
- RTX 3080: 8,704 CUDA cores, 68 SMs, 320-bit 19 Gbps GDDR6X (760 GB/s), 29.76 FP32
  TFLOPS at 1710 MHz boost, 119 TFLOPS FP16 tensor `[vendor]`. SM count and total memory
  here matched the measured CUDA query exactly, which is why the spec row is trusted.
- Radeon 780M: RDNA3, 12 CUs, up to 2.7 GHz `[vendor]`; I used the **measured**
  2.6 GHz ceiling for the `[calc]` ratio.
- Ryzen 7 8745H: 8C/16T Zen 4, dual-channel DDR5-5600 / LPDDR5X-7500 `[vendor]`.
  Lane count and installed speed on grace: `[nm]`.
