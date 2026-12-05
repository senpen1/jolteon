# Jolteon

**A ~1 MB pure-Rust, zero-dependency headless Real-Time + EEVEE-Lite + Cycles-Lite 3D renderer built for AI agents — CLI, WASM, MCP server, and opt-in Apple Metal 3 HW-BVH + 7 KB `MetalRR`.**

<p align="center">
  <img src="assets/01_hero.png" alt="Jolteon — 1 MB Pure-Rust Headless 3D Renderer for AI Agents" width="100%" />
</p>

Jolteon replaces heavyweight headless Blender stacks (`953 MB`) and headless Chromium + Three.js pipelines (`~1.5 GB`) for AI agents with a single pure-Rust binary—combining a 6-line declarative pipe language (`Jolteon-Pipe`), three physically based engines (`realtime`, `fast`, `pt`), OpenPBR v1.1.2 shading, a `7,080 B` neural ray reconstructor (`MetalRR`), and a 9-invariant `--strict` mathematical render oracle. Built to run solo or compose cleanly with [`forma`](https://github.com/wrong-nebula/forma) and `hullyeah`.

| Metric (`Apple M1`, `macOS arm64`) | **Blender 5.3.0** | **Three.js `v0.187` (Chrome)** | **Jolteon (CPU / Metal 3)** | Delta |
|---|---:|---:|---:|---:|
| **Install / Runtime Footprint** | 953 MB | ~1.5 GB (Chrome + Node) | **0.9–1.1 MB** (`479 KB` WASM) | **~835×–1,300× smaller** |
| **External Rust Crate Deps** | C++ / Python / Embree | Node + Chromium + WebGL | **0** (`std` only, 0 WASM imports) | Pure Rust |
| **Cold-Start Still `1024²` (Studio)** | 5,308 ms (`401 MB` RSS) | 3,315 ms (`769 MB` RSS) | **348 ms** CPU (`119 MB` RSS) | **15.3× / 9.5× faster** |
| **Path Trace `512²` (Studio 32 spp)** | 5,116 ms (`574 MB` RSS) | *No built-in path tracer* | **725 ms** Metal 3 (`52 MB` RSS) | **7.1× faster · 11× less RAM** |
| **Path Trace `512²` (ToyCar 32 spp)** | 2,887 ms (`752 MB` RSS) | *No built-in path tracer* | **407 ms** Metal 3 (`178 MB` RSS) | **7.1× faster · 4.2× less RAM** |
| **Sponza `262K` Cold-Start (`512²`)** | 13,617 ms PT (`896 MB`) | 2,004 ms RT (`1,255 MB`) | **820 ms RT · 1,642 ms PT 8spp** | **2.4×–8.3× faster · 2.9× less RAM** |
| **Headless Zero-GPU Support** | CPU Cycles only (EEVEE needs GPU) | Software SwiftShader (~20× slower) | **All 3 engines (`realtime`, `fast`, `pt`)** | 100% deterministic |
| **Render Verification Oracle** | None (blind pixels) | None (blind pixels) | **9-invariant `--strict` (`~95 tok`)** | Built-in |

---

## Rigid assembly goal planner

Use Jolteon directly for lighting and rendering an existing scene. For a rendered mechanism, the planner resolves the dependencies of a `preview` goal: geometry from [Forma](https://github.com/wrong-nebula/forma), maps and hulls from [Hullyeah](https://github.com/wrong-nebula/hullyeah), and a rigid clip from [BoneDry](https://github.com/wrong-nebula/bonedry). A camera-only revision reuses the animated GLB and renders the requested frames from the rest checkpoint. The optional [RootCause integration](https://github.com/wrong-nebula/forma/blob/main/examples/rigid-stack/README.md#rootcause-environments) adds scenery to a `scene_preview`.

The planner runs the stages needed for each goal and returns file paths with checks for baked maps, attached hulls and sampled poses when an animated asset is present. [Goal planner setup and example](https://github.com/wrong-nebula/forma/blob/main/examples/rigid-stack/README.md)

## Quickstart

```bash
git clone https://github.com/wrong-nebula/jolteon.git
cd jolteon

# Tier 1: pure-Rust zero-GPU binary (macOS / Linux / Windows)
cargo build --release --bin jolteon --bin jolteon-mcp

# Tier 2: opt-in Apple Metal 3 HW-BVH + MetalSR + MetalRR (still 0 external crates)
cargo build --release --features gpu --bin jolteon
```

<p align="center">
  <img src="assets/02_pipe_and_oracle.png" alt="6 Lines of Jolteon-Pipe to Verified Metal 3 Render" width="100%" />
</p>

### Solo & Composed Usage (`forma` · `hullyeah` · `.blend` · `.hdr`)

```bash
# Real-Time 1080p / 4K turntable with MetalSR (552 B) neural upscaling
jolteon render Sponza.glb --mode realtime --res 1920x1080 --rt-scale 0.5 --backend gpu --turntable-bench 16

# Pipe a Forma CAD .glb directly via stdin into a 4-view contact sheet
cat part.glb | jolteon render - --format glb --mode fast --sheet 4view --out sheet.png

# Radiance .hdr (RGBE) IBL lighting + OpenEXR 2.0 Cryptomatte export
jolteon render asset.glb --env studio.hdr --env-rot 45 --mode pt --spp 32 --out beauty.png --exr beauty.exr

# Native .blend SDNA (or Layer 2 content-hashed --eval-blender for modifiers/GeoNodes)
jolteon render asset.blend --mode pt --spp 16 --out asset.png
```

---

## Live Render Gallery

Every image below is rendered live by `./target/release/jolteon` on Apple M1 Metal 3 with OpenPBR v1.1.2 materials, analytical EaryChow AgX tone mapping, and `MetalRR` ray reconstruction (`strict=PASS`):

<p align="center">
  <img src="assets/03_gallery.png" alt="Six Live Metal 3 Renders — Sponza, Studio, ToyCar, AntiqueCamera, SheenChair, Iron Lantern" width="100%" />
</p>

---

## Features

- **Three Engines in One Binary (`realtime`, `fast`, `pt`):**
  - `realtime`: 3-Cascade CSM (`λ=0.75`, Vogel PCF, 15% cross-fade), unified BVH4 / SIMD V-Buffer, half-res GTAO + multi-bounce AO + Specular AO, Halton(2,3) TAA with YCoCg clamp, dynamic `--rt-scale`, FXAA 3.11 + AMD FidelityFX CAS.
  - `fast` (EEVEE-Lite): 64×64 tiled V-Buffer, Reverse-Z PCSS + Bend contact shadows, LTC area lights, MS-GGX + L2 SH/5-mip IBL, half-res SSILVB, and screen-space reflections.
  - `pt` (Cycles-Lite): 16×16 Morton megakernel, ZSobol + Owen scrambling, Local RIS + MIS, Cycles dual-buffer adaptive sampling, shadow catcher, thin-lens DoF, and `MetalRR` ray reconstruction.
- **Physically Verified OpenPBR v1.1.2 & Tone Mapping:** Energy-conserving EON diffuse + Turquin multi-scattering GGX (`0.9839..1.0001` white-furnace), metallic, clearcoat, transmission, microfiber fuzz, anisotropy, alpha-cutout, EaryChow AgX, Khronos PBR Neutral, ACESFitted, and Dual Kawase bloom.
- **9-Invariant `--strict` Mathematical Render Oracle:** Checks framing, camera clearance, wall clipping, hero occlusion (naming the exact occluder), exposure (`Y_p50`, black %, blown %), NaN/Inf freedom, and convergence — returning `~95` tokens of compact telemetry so AI agents never fly blind.
- **Universal Asset Interop & Constant-RAM Codecs:** Pure-Rust loaders for `.glb`/`.gltf` (`forma` Z-up & `hullyeah` conventions), `.obj`, `.stl`, `.usda`, Radiance `.hdr` (RGBE), and `.blend` (Layer 1 native SDNA + Layer 2 cached `--eval-blender`), plus `<10 MB` RSS 4K streaming PNG and OpenEXR 2.0 + Cryptomatte v1.2.0.

---

## `MetalRR` Ray Reconstruction (`7,080 B`)

Opting into `--features gpu` activates Apple Metal 3 hardware ray tracing (`MTLPrimitiveAccelerationStructure`), embedded `MetalSR` (`552 B` super-resolution), and embedded **`MetalRR` (`7,080 B` = `5 × 1,416 B` `fp16` KPCN banks)** — still **0 external Rust crates**.

Each pass (`diffuse step=1/2/4` + `specular step=1/2`) runs a dedicated `16→24→12` `half4` MLP predicting 9 spatial kernel logits plus adaptive luminance bandwidth, chroma bandwidth, and geometry edge-stop power. Weights are hot-swappable via `--rr-weights file.bin` and trained end-to-end against unbiased `256 spp` ground truth with bit-exact PyTorch-to-Metal parity (`sRGB L1 = 0.000006`) via [`autoresearch/`](autoresearch/).

<p align="center">
  <img src="assets/04_metalrr.png" alt="MetalRR Ray Reconstruction — Raw Path Trace vs MetalRR Denoised" width="100%" />
</p>

---

## For AI Agents

Jolteon is designed for low-token, closed-loop agent workflows via **MCP**, **CLI**, **WASM**, or **GBNF constrained decoding**:

```json
{
  "mcpServers": {
    "jolteon": {
      "command": "/path/to/jolteon-mcp"
    }
  }
}
```

- **Agent Skill included:** Drop [`SKILL.md`](SKILL.md) into your agent's skills directory for zero-shot `Jolteon-Pipe`, MCP, CLI, and `--strict` oracle workflows.
- **4-tool MCP schema (`509` tokens total):** `eval`, `inspect`, `tx` (O(1) copy-on-write snapshot/rollback), and `export`.
- **Constrained decoding & inspection:** `jolteon spec --gbnf` · `jolteon inspect asset.glb --probe 0.5,0.5`
- **Zero-import WebAssembly (`479 KB`):**
  ```bash
  RUSTFLAGS="-C target-feature=+simd128" cargo build --profile wasm-release --target wasm32-unknown-unknown -p jolteon-wasm
  ```

---

## Benchmarks

Every number below is measured live on **Apple M1 (`macOS arm64`)** and backed by reproducible harnesses and committed JSON results in [`bench/`](bench/README.md).

### 1. Head-to-Head: Jolteon vs Blender 5.3 vs Three.js `v0.187.0`

Reproducible harness: [`bench/bench_vs_blender_threejs.py`](bench/bench_vs_blender_threejs.py) → [`bench/results/vs_blender_threejs.json`](bench/results/vs_blender_threejs.json).

<p align="center">
  <img src="assets/05_bench_3way.png" alt="Jolteon vs Blender 5.3 vs Three.js Head-to-Head Benchmark on Apple M1" width="100%" />
</p>

| Task (`Apple M1`) | **Blender 5.3.0** | **Three.js `v0.187` (Chrome)** | **Jolteon CPU** | **Jolteon Metal 3** |
|---|---:|---:|---:|---:|
| **Studio `1024²` Cold-Start Still** | 5,308 ms (`401 MB`) | 3,315 ms (`769 MB`) | **348 ms** (`119 MB`) | — |
| **Studio `512²` PT 32 spp** | 5,116 ms (`574 MB`) | *N/A (raster only)* | **2,561 ms** (`35 MB`) | **725 ms** (`52 MB`, `PASS`) |
| **ToyCar `109K` PT 32 spp (`512²`)** | 2,887 ms (`752 MB`) | *N/A (raster only)* | 420 ms | **407 ms** (`178 MB`, `PASS`) |
| **ToyCar `109K` RT `512²` (24f cold)** | — | 2,127 ms (`878 MB`) | 52.5 FPS | **305 ms** (`160 MB`, **310.9 FPS**) |
| **ToyCar `109K` RT `1080p` (16f cold)** | — | 1,382 ms (`880 MB`) | — | **415 ms** (`201 MB`, **82.7 FPS SR**) |
| **Sponza `262K` RT `512²` (24f cold)** | — | 2,004 ms (`1,255 MB`) | 34.0 FPS | **820 ms** (`435 MB`, **276.2 FPS**) |
| **Sponza `262K` RT `1080p` (16f cold)** | — | 1,545 ms (`1,205 MB`) | — | **948 ms** (`432 MB`, **76.2 FPS SR**) |
| **Sponza `262K` PT `512²` (8 / 32 spp)** | 13,617 ms (`896 MB`, 32 spp) | *N/A (raster only)* | 5,370 ms (32 spp) | **1,642 ms / 4,264 ms** (`422 MB`, `PASS`) |

*Three.js wall time measures full headless CLI invocation (Node + Chrome launch + GLTFLoader + WebGL2 ANGLE Metal render); RSS sums the complete Node + Chrome browser/GPU/renderer process tree. Blender `Cycles` timings use CPU with OIDN denoiser; `EEVEE-Next` uses macOS Metal windowserver.*

### 2. `MetalRR` (`7,080 B`) Photometric Quality — 18 Held-Out Validation Shards

Reproducible harness: [`bench/bench_metalrr_v7.py`](bench/bench_metalrr_v7.py) → [`bench/results/metalrr_v7_eval.json`](bench/results/metalrr_v7_eval.json) (evaluated against unbiased `8 × 32 = 256 spp` ground truth).

<p align="center">
  <img src="assets/06_bench_metalrr.png" alt="Raw Path Trace vs MetalRR Held-Out Validation Gains Across 18 Shards" width="100%" />
</p>

| Subset (`512×512`) | Raw `VAL_SCORE` ↓ | **`MetalRR` `VAL_SCORE` ↓** | Error Drop | Raw → **`MetalRR` PSNR** ↑ | Raw → **`MetalRR` SSIM** ↑ |
|---|---:|---:|---:|---:|---:|
| **2 spp** (6 unseen scenes) | `0.13764` | **`0.04900`** | **`-64.4%`** | `26.51` → **`33.00 dB`** (`+6.49`) | `0.6959` → **`0.9122`** (`+0.2163`) |
| **4 spp** (6 unseen scenes) | `0.11504` | **`0.03982`** | **`-65.4%`** | `29.22` → **`34.90 dB`** (`+5.68`) | `0.7334` → **`0.9266`** (`+0.1932`) |
| **8 spp** (6 unseen scenes) | `0.09323` | **`0.03458`** | **`-62.9%`** | `31.85` → **`36.32 dB`** (`+4.47`) | `0.7774` → **`0.9352`** (`+0.1578`) |
| **Aggregate (18 shards)** | **`0.11530`** | **`0.04113`** | **`-64.3%`** | **`29.19` → `34.74 dB` (`+5.55`)** | **`0.7356` → `0.9247` (`+0.1891`)** |

`MetalRR` at **2 spp** (`33.00 dB / 0.9122 SSIM`) beats raw **8 spp** path tracing (`31.85 dB / 0.7774 SSIM`) by `+1.15 dB` — **>4× fewer rays for higher perceptual quality**, while flipping `Sponza 512 8spp` from `strict=FAIL` to `strict=PASS` (`1.13 s`).

---

## Workspace Architecture

```text
crates/
├── jolteon-ir/    # Zero-dep #[repr(C)] Scene IR (Z-up meters): OpenPBR v1.1.2 (192 B), Camera, Light, Texture2D
├── jolteon-bvh/   # 16-bin SAH BVH2 + Karras-Aila pre-splits -> 128 B BVH4 + WiVe + Woop Tri4SoA (NEON/SSE2/wasm128)
├── jolteon-cpu/   # Tier 1 Core (0 deps, 0 GPU): realtime + fast + pt, Post-FX, <10 MB 4K PNG, EXR, loaders, oracle
├── jolteon-gpu/   # Tier 2 Opt-In Apple Metal 3 HW-BVH + MetalSR (552 B) + MetalRR (7,080 B) + SHaRC (0 deps)
├── jolteon-dsl/   # Declarative Jolteon-Pipe DSL, GBNF grammar, O(1) CoW tx Session
├── jolteon-cli/   # `jolteon` CLI + 509-token 4-tool `jolteon-mcp` + `--eval-blender` bridge
└── jolteon-wasm/  # Zero-import wasm32-unknown-unknown (+simd128) C-ABI bundle (479 KB)

autoresearch/      # Watchdog-safe 8×32 spp dataset baker, bit-exact PyTorch mirrors, Colab CLI GPU hillclimbers
bench/             # Reproducible Blender 5.3, Three.js, Metal 3, and MetalRR benchmarks + JSON results
scripts/           # OpenMono README visual generator (scripts/generate_readme_assets.py)
```

---

## Build, Test & Reproduce

```bash
# Full workspace test suite (all 7 crates, radiometry truth harness: white furnace, Helmholtz, Chi², Veach MIS — 25/25)
cargo test --workspace --release

# Reproduce live benchmarks (see bench/README.md for full details)
python3 bench/bench_vs_blender_threejs.py
python3 bench/bench_gpu_vs_cpu.py
python3 bench/bench_metalrr_v7.py

# Regenerate all 6 README visuals (uses OpenMono from openmono.com)
python3 scripts/generate_readme_assets.py
```

---

## License

Jolteon is licensed under the [MIT License](LICENSE).

*Visual typography in [`assets/`](assets/) is set in [OpenMono](https://openmono.com/) (SIL OFL 1.1).*
