---
name: jolteon
description: Render, light, shade, inspect, and mathematically verify 3D scenes and assets in milliseconds using Jolteon (~1.1 MB pure-Rust / 479 KB WASM headless 3D renderer with zero external Rust dependencies, 3 engines: realtime, fast, pt, OpenPBR v1.1.2, AgX, 9-invariant --strict oracle, and opt-in Apple Metal 3 + 7 KB MetalRR). Use whenever a task involves rendering .glb/.gltf/.obj/.stl/.usda/.blend assets, lookdev lighting, path tracing, 4-view/6-view contact sheets, Radiance .hdr IBL, OpenEXR Cryptomatte export, or agent-verified 3D visuals.
---

# Jolteon — Headless 3D Rendering Skill

Jolteon is a ~1.1 MB pure-Rust, zero-dependency headless 3D renderer built for AI agents (`CLI`, `MCP`, and `479 KB` zero-import `WASM`). It evaluates a compact declarative pipe language (`Jolteon-Pipe`) across three physically based engines (`realtime`, `fast`, `pt`) and verifies every frame with a built-in 9-invariant `--strict` mathematical render oracle (~95 tokens).

## Cross-engine goal planner

Define a Jolteon product for a native scene or reference upstream assets in its script. Request the image through `achieve`; only dependencies of requested goals run. [Goal planner guide](https://github.com/wrong-nebula/forma/blob/main/examples/goal-planner/README.md)

## 1. Choose Your Interface

### Option A — MCP Server (preferred for iterative lookdev & staging)
Build and connect `jolteon-mcp` (4 tools, `509` tokens total):
```bash
cargo build --release --bin jolteon-mcp
# Optional Apple Metal 3 GPU acceleration (still 0 external Rust crates):
cargo build --release --features gpu --bin jolteon-mcp
```
```json
{
  "mcpServers": {
    "jolteon": {
      "command": "/path/to/jolteon-mcp"
    }
  }
}
```
Exposed tools:
- `eval` — Evaluate `Jolteon-Pipe` code (`strict: true` default) and return ~95 tokens of framing, clearance, exposure, convergence, and pass/fail telemetry.
- `inspect` — Probe asset bounds, triangle counts, material slots, or exact pixel UV hits (`--probe u,v`) without mutating state.
- `tx` — Instant O(1) copy-on-write snapshot control: `checkpoint`, `rollback`, `undo`, `reset`.
- `export` — Render and save `.png` beauty passes, contact sheets (`4view`, `turn6`), or linear multi-AOV + Cryptomatte `.exr`.

An MCP eval commits its preload and script together. If setup fails, retry the corrected call in the same session. Choose either `load_path` or an inline `import` for each source file in that call.

Use `eval` with `script_path="lights.jolt"` to read a lighting rig directly from the working directory. Optional inline `code` runs first, so import and frame the asset there. The complete setup is one undo step.

For animated stills, import the model and set the lights at rest. Save that scene once with `tx({"action":"checkpoint","tag":"rest"})`. On **every** still, call `eval` with `"from_checkpoint":"rest"` and `"strict":true`. In its `code`, frame the camera first, then apply the sampled pose and render. Export the PNG after a successful eval. This sequence also applies to frame 0, repeated frames, and a camera-only change. Object rotations and translations accumulate across ordinary eval calls.

### Option B — CLI (single-shot renders & Unix pipes)
```bash
cargo build --release --bin jolteon                     # Tier 1: pure-Rust CPU (macOS/Linux/Windows)
cargo build --release --features gpu --bin jolteon      # Metal on macOS, Vulkan ray queries on Windows/Linux

jolteon spec                                            # Print compact Jolteon-Pipe reference
jolteon spec --gbnf                                     # Print GBNF grammar for constrained decoding

# Render an existing 3D asset (.glb, .obj, .stl, .usda, .blend, or stdin `-`)
jolteon render asset.glb --mode pt --spp 16 --backend auto --out render.png
cat part.glb | jolteon render - --format glb --mode fast --sheet 4view --out sheet.png

# Evaluate a declarative Jolteon-Pipe script
jolteon eval scene.jolt --backend auto --out beauty.png --exr beauty.exr
```

---

## 2. Standard 5-Step Agent Rendering Workflow

1. **Pick the right engine for the task:**
   - `realtime` — Fast 3-cascade CSM + GTAO + TAA/FXAA previews (`>275 FPS` at `512²` on Apple M1 Metal; `--rt-scale 0.5` activates `552 B` `MetalSR` for 1080p/4K).
   - `fast` — EEVEE-Lite tiled V-Buffer with PCSS shadows, LTC area lights, SSILVB GI, and screen-space reflections (ideal for `~350 ms` cold-start `1024²` stills on CPU).
   - `pt` — Cycles-Lite path tracer with OpenPBR v1.1.2, RIS + MIS, AgX tone mapping, and embedded `7 KB` `MetalRR` neural ray reconstruction on `--backend gpu` (clean low-sample renders at `4–16 spp`).
2. **Coordinate convention:** Z-up, meters. Use `place(z=0)` or `ground(z=0)` to rest objects cleanly on the floor, and `camera(...) | frame(hero, fill=0.72, az=32, el=22)` instead of hand-guessing camera coordinates.
3. **Checkpoint before risky lighting or camera edits (MCP):** Call `tx(action="checkpoint", tag="base")` so you can revert in O(1).
4. **Always run with `--strict` / `strict=true` first:** Read the ~95-token oracle report (`clear`, `clip`, `hero_vis`, `Y_p50`, `black`, `blown`, `conv`, `nan`). Never treat a blind image as finished until `strict=PASS`.
5. **Diagnose and fix any `strict=FAIL` flag directly:**
   - `clip>0` or `clear` too small → pull camera back, widen `fov`, or use `frame(hero, fill=0.70)`.
   - `hero_vis<100%` → check the named occluder in the oracle output and adjust azimuth `az` / elevation `el`.
   - `black` too high or `Y_p50` too low → raise `env(..., ev=...)`, add a key/rim `area_light`, or set `auto_ev=true`.
   - `blown` too high → reduce light `ev`/`power` or switch `tone="agx"`.
   - Low `conv` (noisy path trace) → enable `--backend gpu` (activates `7 KB` `MetalRR` automatically with `denoise="atrous"`) or increase `spp`.

---

## 3. Jolteon-Pipe v0.1 Reference

Coordinates are **Z-up, meters**. Chain object modifiers with `|`; sum lights/environments with `+`.

### Sources & Geometry
- `import("path.glb|obj|stl|usda|blend", as="hero")`
- `box(sx, sy, sz, z0=)` | `sphere(r, z0=)` | `cyl(r, h, z0=)` | `torus(R, r, z0=)` | `plane(size)`
- `studio_cyclorama(size=20, color=(0.14,0.15,0.17), rough=0.85)`

### Object Modifiers (`|`)
- `mat("preset_or_name", base=(r,g,b), metallic=, rough=, aniso=, ior=, trans=, dispersion=, shader="...", coat=, coat_rough=, fuzz=, irid=, emission=)`
- `place(x=, y=, z=)` | `ground(z=0)` | `move(x, y, z)` | `rot(rx, ry, rz)` (degrees) | `scale(s)`
- `shadow_catcher(true|false)` | `hero(true|false)`

### Lighting & Environment (`+`)
- `env("studio_soft"|"studio_3point"|"product_dark_rim"|"arch_overcast"|"clear_day_sky"|"golden_hour_sky"|"sky"|"/path/to/env.hdr", ev=0, rot=0, sun_el=42, sun_az=35)`
- `area_light("key", size=(2.5,1.5), ev=4.2, power=, temp=5600, color=(r,g,b), pos=(x,y,z)) | aim(target, az=38, el=42, dist=5)`
- `sun_light("sun", az=35, el=42, power=5.0, temp=5800, angle=0.53)`
- `point_light("fill", pos=(x,y,z), power=100, temp=6500, radius=0.1)`
- `clear_lights()`

### Camera & Render
- `camera(fov=45, lens=, fstop=0, focus=, shift=(sx,sy), pos=(x,y,z), target=(x,y,z)) | frame(hero, fill=0.72, az=32, el=22)`
- `render(engine="realtime"|"fast"|"pt", res=(512,512), spp=16, taa=1, csm=3, fxaa=true, rt_scale=1.0, sharpen=0.35, tone="agx"|"agx_punchy"|"pbr_neutral"|"aces"|"standard", denoise="atrous"|"fast"|"off", ev=0, auto_ev=false, bloom=0.03, ssr=true, ssilvb=true, transparent=false, include_hulls=false, lod=0, seed=42, strict=true)`

---

## 4. Verified Recipes

### 6-Line Studio Showcase (`strict=PASS`)
```jolt
stage = studio_cyclorama(size=22, color=(0.14, 0.15, 0.18), rough=0.82)
steel = torus(0.55, 0.18, z0=0.02) | move(-0.75, 0, 0) | rot(28, 0, 15) | place(z=0) | mat("steel", base=(0.72, 0.76, 0.82), metallic=0.96, rough=0.20)
orb   = sphere(0.45, z0=0) | move(0.35, -0.15, 0) | mat("paint", base=(0.62, 0.06, 0.08), metallic=0.35, rough=0.26, coat=1.0, coat_rough=0.03)
glass = cyl(0.28, 0.85, z0=0) | move(1.15, 0.25, 0) | mat("glass", trans=1.0, ior=1.52, rough=0.02)
rig   = env("studio_3point", ev=0.0, rot=25) + area_light("key", size=(2.6, 1.6), ev=4.0, temp=5500) | aim(orb, az=38, el=42, dist=5.0)
cam   = camera(fov=40) | frame(fill=0.70, az=22, el=20)
render(engine="pt", res=(1024, 1024), spp=16, tone="agx", denoise="atrous", strict=true)
```

### Product Hero `.glb` + 4-View Sheet + OpenEXR
```bash
# 4-view studio verification contact sheet from stdin or file
jolteon render product.glb --mode fast --env studio_3point --sheet 4view --out product_4view.png

# Radiance .hdr IBL + path trace + linear OpenEXR Cryptomatte export
jolteon render product.glb --mode pt --spp 32 --env studio.hdr --env-rot 45 --tone agx --out beauty.png --exr beauty.exr

# Evaluate Blender materials, modifiers and the active camera (uses installed Blender)
jolteon render scene.blend --mode pt --spp 16 --out scene.png
```
