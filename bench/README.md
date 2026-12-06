# Jolteon Benchmark Suite

Reproducible scripts and committed JSON snapshots for every number reported in the root [`README.md`](../README.md).

## Scripts

| Script | What It Measures | Output |
|---|---|---|
| [`bench_vulkan_cpu.py`](bench_vulkan_cpu.py) | Linux CPU and hardware Vulkan wall time, renderer time, and image differences on the same studio and timber gallery scenes | [Cold and warm startup trials](results/colab_t4_vulkan_startup.json) · [Readback profile](results/colab_t4_vulkan_readback.json) · [Original T4 timings](results/colab_t4_vulkan_cpu.json) · [32-sample renders](results/colab_t4_32spp.webp) |
| [`bench_vs_blender_threejs.py`](bench_vs_blender_threejs.py) | Live 3-way head-to-head: **Jolteon** (CPU + Metal 3) vs **Blender 5.3.0** (`EEVEE-Next` + `Cycles CPU`) vs **Three.js `v0.187`** (Headless Chrome WebGL2 / ANGLE Metal, full process-tree RSS) across `Studio`, `ToyCar`, and `Sponza` | [`results/vs_blender_threejs.json`](results/vs_blender_threejs.json) |
| [`bench_gpu_vs_cpu.py`](bench_gpu_vs_cpu.py) | Apple Metal 3 HW-BVH + `MetalSR` + `MetalRR` vs Tier 1 CPU across `Studio`, `WaterBottle`, `ToyCar`, and `Sponza` (`512²`, `1080p`, `4K`, real-time FPS & PT wall time) | [`results/gpu_vs_cpu.json`](results/gpu_vs_cpu.json) |
| [`bench_metalrr_v7.py`](bench_metalrr_v7.py) | Held-out photometric & perceptual evaluation of `MetalRR` (`7,080 B` 5-bank diffuse + specular KPCN) vs raw path tracing across 18 unseen `2 / 4 / 8 spp` shards against unbiased `8 × 32 = 256 spp` GT | [`results/metalrr_v7_eval.json`](results/metalrr_v7_eval.json) |
| [`bench_vs_blender.py`](bench_vs_blender.py) | Head-to-head cold-start, wall time, peak RSS, and headless stability against local `Blender 5.3.0` (`EEVEE-Next` & `Cycles CPU`) | stdout + `out/` |
| [`bench_rt_fast_vs_eevee.py`](bench_rt_fast_vs_eevee.py) | Real-Time 3-CSM + GTAO + TAA + CAS vs Fast EEVEE-Lite vs Blender EEVEE | stdout + `out/` |
| [`bench_cc0_suite.py`](bench_cc0_suite.py) | Multi-asset CC0 look-dev matrix (`ToyCar`, `WaterBottle`, `SheenChair`, `AntiqueCamera`, `Lantern`, `BMW27`) | stdout + `out/` |
| [`bench_sponza.py`](bench_sponza.py) | Crytek Sponza (`262K` tris, `69` PBR maps) interior & exterior stress suite | stdout + `out/` |
| [`verify_gate.py`](verify_gate.py) | Full regression gate covering determinism, `--strict` oracles, and radiometric invariants | stdout |

## Quick Reproduce

```bash
# 1. Build Tier 2 Metal 3 binary (macOS Apple Silicon, 0 external Rust crates)
cargo build --release --features gpu --bin jolteon

# 2. Download CC0 Khronos / Sponza assets (one-time)
python3 bench/download_cc0.py
python3 bench/download_sponza.py

# 3. Run live 3-way benchmark vs Blender 5.3.0 and Three.js (Headless Chrome)
python3 bench/bench_vs_blender_threejs.py

# 4. Run live Apple Silicon Metal 3 vs CPU throughput benchmark
python3 bench/bench_gpu_vs_cpu.py

# 5. Run MetalRR held-out photometric benchmark (requires baked AOV shards)
python3 autoresearch/generate_dataset.py --preset full --low-spps 2,4,8 --gt-spp 256 --gt-chunk-spp 32 --out out/autoresearch_data
python3 bench/bench_metalrr_v7.py

# 6. Run pure-Rust radiometry & oracle truth harness (all 7 workspace crates)
cargo test --workspace --release
```

## Reproduce the Linux Vulkan comparison

`jolteon eval-worker` keeps a device open across independent PNG requests. Each request reads the script and its assets, creates a fresh scene, renders it, runs the audit, and writes the PNG before replying. On the Colab T4, warm realtime requests took 135 ms on Vulkan and 255 ms on CPU for the studio, and 250 ms on Vulkan and 403 ms on CPU for the gallery. The first Vulkan request included device creation and took 572 ms and 699 ms respectively with an existing driver shader cache.

In ordinary Vulkan `eval`, the scene loads while the device opens, and PNG output overlaps device teardown. A same-host comparison alternating the previous and updated binaries reduced standalone studio latency from 680 to 579 ms and gallery latency from 721 to 650 ms (five measured runs per version). In the full benchmark rerun, standalone realtime medians were 569 ms on Vulkan versus 263 ms on CPU for the studio, and 606 ms versus 442 ms for the gallery. With a new empty driver shader cache for each trial, standalone Vulkan took 1.55 s for the studio and 1.96 s for the gallery.

Start a worker per backend when benchmarking independent frames. The warm-up includes process launch through the first completed PNG. Subsequent timings include the request and response over pipes. Omitting `--worker` measures process launch through exit for every frame.

```bash
cargo build --locked --release --features gpu --bin jolteon
python3 bench/bench_vulkan_cpu.py --worker --output out/worker-8spp.json
python3 bench/bench_vulkan_cpu.py --worker --path-only --path-spp 32 --output out/worker-32spp.json
```

For a caller driving the worker directly, wait for the NUL-terminated `READY` response on stdout. Send the UTF-8 script path and output PNG path on stdin, each followed by NUL. Read one NUL-terminated reply per request. Its first line is `OK` or `ERR`, followed by the render summary or error. Closing stdin releases the device. This example renders both scenes through one device using their own render settings.

```bash
printf '%s\0' examples/studio_showcase_pt.jolt studio.png \
    examples/scenes/timber_louvers_gallery.jolt gallery.png |
    target/release/jolteon eval-worker --backend vulkan --no-strict | tr '\0' '\n'
```

### Earlier readback measurements

On a Google Colab Tesla T4 with two logical Xeon CPUs, a single 512×512 realtime studio frame took 556 ms end to end on Vulkan and 260 ms on CPU. The gallery took 687 ms on Vulkan and 385 ms on CPU. With the scene loaded for a 24-frame gallery turntable, Vulkan delivered a frame every 5.84 ms and the CPU every 93.75 ms. These are medians of three trials after one warm-up per backend.

The before-and-after profile on the same T4 timed the unpacking of the 16 MiB pixel buffer after synchronous shader dispatch. Reading individual pixel fields from uncached, host-mapped VRAM cost 3,340 ms in the studio and 3,250 ms in the gallery. Preferring host-cached, coherent memory for readback reduced that stage to 4.5 ms and 5.8 ms respectively. Vulkan also compiles each compute pipeline on first use. With an empty driver shader cache for each trial, median studio realtime wall time fell from 10.27 s to 1.47 s. All six GPU tests passed under Vulkan validation. The before-and-after PNG hashes matched for all six still cases and the final gallery turntable frame.

The two path tracers produced different images at the same sample setting. At 32 samples, the studio and gallery mean absolute RGB differences were 0.026 and 0.049 on a 0–1 scale. Jolteon's noise threshold flagged the CPU studio render and both gallery renders. The timings compare the two backends at a fixed sample setting.

The still-image harness needs a Vulkan-capable GPU and Python with Pillow. It runs each backend once to warm up, alternates backend order for three measured trials, and records the device name, timings, PNG hashes, and RGB differences. Each trial starts a new CLI process. Both scene paths are listed in the harness.

```bash
cargo build --locked --release --features gpu --bin jolteon
python3 bench/bench_vulkan_cpu.py --output out/vulkan-cpu-8spp.json
python3 bench/bench_vulkan_cpu.py --path-only --path-spp 32 --output out/vulkan-cpu-32spp.json
```

The turntable uses the gallery GLB and keeps the scene loaded for 24 frames. Run the following command once per backend for a warm-up, then three more times per backend to measure it.

```bash
for backend in cpu vulkan; do
    target/release/jolteon render examples/scenes/timber_louvers_gallery.glb \
        --mode realtime --res 512x512 --rt-scale 1 --taa 1 \
        --turntable-bench 24 --backend "$backend"
done
```
