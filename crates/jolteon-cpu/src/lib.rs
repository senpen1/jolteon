//! `jolteon-cpu` — Zero-dependency Tier 1 CPU/WASM Headless Renderer:
//! - Fast / EEVEE-Lite Mode (`fast_eevee`)
//! - Cycles-Lite Path Tracing Mode (`path_cycles`)
//! - Unified OpenPBR v1.1.2 BSDF (`bsdf`)
//! - Blender 5.0 Multiple Scattering Sky + Studio HDRIs + IBL Baker (`env`)
//! - Welford À-Trous Denoiser + Analytical AgX / PBR Neutral / ACESFitted + Dual Kawase Bloom (`postfx`)
//! - Pure-Rust PNG encoder/decoder + OpenEXR 2.0 writer + Contact Sheets (`encode`)
//! - `.glb` (Forma/Hullyeah interop), `.obj`, `.stl`, `.usda`, native `.blend` SDNA (`loaders`, `blend`)
//! - 9-Invariant `--strict` Render Oracle & ~95-Token `inspect()` (`oracle`)

pub mod blend;
#[cfg(not(target_arch = "wasm32"))]
pub mod blender_bridge;
pub mod bsdf;
pub mod encode;
pub mod env;
pub mod fast_eevee;
pub mod fixtures;
pub mod jpeg;
pub mod loaders;
pub mod look;
pub mod oracle;
pub mod path_cycles;
pub mod postfx;
pub mod realtime;
pub mod sampler;

use jolteon_bvh::SceneBvh;
use jolteon_ir::{RenderConfig, RenderEngineKind, Scene};

/// Complete render output containing linear AOV buffers, tonemapped RGBA8 pixels, and `--strict` audit.
#[derive(Clone, Debug)]
pub struct RenderOutput {
    pub buffers: postfx::RenderBuffers,
    pub rgba8: Vec<u8>,
    pub audit: oracle::RenderAudit,
    pub summary: String,
}

/// Top-level render entry point (shared by CLI, MCP, DSL, and WASM).
pub fn render_scene(scene: &Scene, cfg: &RenderConfig) -> RenderOutput {
    let mut history = realtime::TemporalHistory::new();
    render_scene_with_history(scene, cfg, &mut history)
}

/// Render entry point preserving `TemporalHistory` across sequential real-time frames (TAA).
pub fn render_scene_with_history(
    scene: &Scene,
    cfg: &RenderConfig,
    history: &mut realtime::TemporalHistory,
) -> RenderOutput {
    let bvh = SceneBvh::build(scene, cfg.include_collision_hulls, cfg.lod_level);
    let baked_env = env::BakedEnv::build(&scene.env);
    render_scene_with_cache(scene, &bvh, &baked_env, cfg, history)
}

/// Render entry point reusing a pre-built `SceneBvh` and `BakedEnv` (0 ms BVH/IBL rebuild across iterative turns).
pub fn render_scene_with_cache(
    scene: &Scene,
    bvh: &SceneBvh,
    baked_env: &env::BakedEnv,
    cfg: &RenderConfig,
    history: &mut realtime::TemporalHistory,
) -> RenderOutput {
    #[cfg(not(target_arch = "wasm32"))]
    let t0 = std::time::Instant::now();

    let mut buffers = match cfg.engine {
        RenderEngineKind::Fast => fast_eevee::render_fast_eevee(scene, bvh, baked_env, cfg),
        RenderEngineKind::Realtime => {
            let scale = cfg.rt_render_scale.clamp(0.5, 1.0);
            let rw = ((((cfg.width as f32 * scale + 0.5) as u32) + 1) & !1).max(32);
            let rh = ((((cfg.height as f32 * scale + 0.5) as u32) + 1) & !1).max(32);
            let mut rt_cfg = *cfg;
            rt_cfg.width = rw;
            rt_cfg.height = rh;
            let frames = cfg.taa_frames.max(1);
            let use_taa = frames > 1 || history.is_valid_for(rw, rh);
            let mut buf = history
                .scratch_buf
                .take()
                .unwrap_or_else(|| postfx::RenderBuffers::new_realtime(rw, rh, scene.lights.len()));
            for _ in 0..frames {
                realtime::render_realtime_frame_into(
                    &mut buf, scene, bvh, baked_env, &rt_cfg, history, use_taa,
                );
            }
            buf
        }
        RenderEngineKind::Path => path_cycles::render_path_cycles(scene, bvh, baked_env, cfg),
    };

    if cfg.engine == RenderEngineKind::Path {
        postfx::denoise_atrous(&mut buffers, cfg.denoise);
    }
    if cfg.bloom_strength > 1e-4 && cfg.engine != RenderEngineKind::Realtime {
        postfx::apply_dual_kawase_bloom(&mut buffers.beauty, cfg.width as usize, cfg.height as usize, cfg.bloom_strength);
    }

    let mut rgba8 = postfx::resolve_to_rgba8(
        &buffers,
        cfg.tonemap,
        cfg.exposure_ev,
        cfg.auto_exposure,
        cfg.transparent_bg,
    );

    if cfg.engine == RenderEngineKind::Realtime {
        if cfg.fxaa_enabled && cfg.taa_frames <= 1 {
            realtime::apply_fxaa_rgba8(&mut rgba8, buffers.width, buffers.height);
        }
        if buffers.width != cfg.width || buffers.height != cfg.height {
            rgba8 = realtime::upscale_rgba8(&rgba8, buffers.width, buffers.height, cfg.width, cfg.height);
        }
        if cfg.rt_sharpen > 1e-3 {
            realtime::apply_cas_rgba8(&mut rgba8, cfg.width, cfg.height, cfg.rt_sharpen);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    #[cfg(target_arch = "wasm32")]
    let elapsed_ms = 0.0;

    // Audit uses buffers dimensions (avoid cloning rgba8 when scale=1.0!)
    let mut audit_cfg = *cfg;
    let audit = if buffers.width != cfg.width || buffers.height != cfg.height {
        audit_cfg.width = buffers.width;
        audit_cfg.height = buffers.height;
        let scaled_rgba = postfx::resolve_to_rgba8(&buffers, cfg.tonemap, cfg.exposure_ev, cfg.auto_exposure, cfg.transparent_bg);
        oracle::audit_render(scene, bvh, &buffers, &scaled_rgba, &audit_cfg, elapsed_ms)
    } else {
        oracle::audit_render(scene, bvh, &buffers, &rgba8, &audit_cfg, elapsed_ms)
    };
    let summary = audit.format_summary(scene, cfg);

    RenderOutput { buffers, rgba8, audit, summary }
}

/// Fast interactive/turntable Real-Time step reusing an already-built `SceneBvh` and `BakedEnv` (0 ms rebuild).
pub fn render_realtime_step(
    scene: &Scene,
    bvh: &SceneBvh,
    baked_env: &env::BakedEnv,
    cfg: &RenderConfig,
    history: &mut realtime::TemporalHistory,
) -> Vec<u8> {
    let scale = cfg.rt_render_scale.clamp(0.5, 1.0);
    let rw = ((((cfg.width as f32 * scale + 0.5) as u32) + 1) & !1).max(32);
    let rh = ((((cfg.height as f32 * scale + 0.5) as u32) + 1) & !1).max(32);
    let mut rt_cfg = *cfg;
    rt_cfg.width = rw;
    rt_cfg.height = rh;
    let use_taa = cfg.taa_frames > 1 || history.frame_index > 0 || history.is_valid_for(rw, rh);
    let mut buf = history
        .scratch_buf
        .take()
        .unwrap_or_else(|| postfx::RenderBuffers::new_realtime(rw, rh, scene.lights.len()));
    realtime::render_realtime_frame_into(&mut buf, scene, bvh, baked_env, &rt_cfg, history, use_taa);
    let mut rgba8 = postfx::resolve_to_rgba8(
        &buf,
        cfg.tonemap,
        cfg.exposure_ev,
        cfg.auto_exposure,
        cfg.transparent_bg,
    );
    history.scratch_buf = Some(buf);
    if cfg.fxaa_enabled && !use_taa {
        realtime::apply_fxaa_rgba8(&mut rgba8, rw, rh);
    }
    if rw != cfg.width || rh != cfg.height {
        rgba8 = realtime::upscale_rgba8(&rgba8, rw, rh, cfg.width, cfg.height);
    }
    if cfg.rt_sharpen > 1e-3 {
        realtime::apply_cas_rgba8(&mut rgba8, cfg.width, cfg.height, cfg.rt_sharpen);
    }
    rgba8
}

/// Render a 1-call `turn6` (6-angle turntable) or `4view` studio contact sheet PNG reusing the built BVH & IBL!
pub fn render_contact_sheet(scene: &Scene, cfg: &RenderConfig, kind: &str) -> Result<Vec<u8>, String> {
    let bvh = SceneBvh::build(scene, cfg.include_collision_hulls, cfg.lod_level);
    let baked_env = env::BakedEnv::build(&scene.env);
    render_contact_sheet_with(scene, cfg, kind, |s, tile_cfg| {
        let mut hist = realtime::TemporalHistory::new();
        let mut buf = match tile_cfg.engine {
            RenderEngineKind::Fast => fast_eevee::render_fast_eevee(s, &bvh, &baked_env, tile_cfg),
            RenderEngineKind::Realtime => {
                realtime::render_realtime_frame(s, &bvh, &baked_env, tile_cfg, &mut hist, false)
            }
            RenderEngineKind::Path => path_cycles::render_path_cycles(s, &bvh, &baked_env, tile_cfg),
        };
        if tile_cfg.engine == RenderEngineKind::Path {
            postfx::denoise_atrous(&mut buf, tile_cfg.denoise);
        }
        let mut rgba = postfx::resolve_to_rgba8(&buf, tile_cfg.tonemap, tile_cfg.exposure_ev, tile_cfg.auto_exposure, tile_cfg.transparent_bg);
        if tile_cfg.engine == RenderEngineKind::Realtime && tile_cfg.fxaa_enabled {
            realtime::apply_fxaa_rgba8(&mut rgba, tile_cfg.width, tile_cfg.height);
        }
        Ok(rgba)
    })
}

/// Compose the same camera views using a caller-supplied renderer.
pub fn render_contact_sheet_with(
    scene: &Scene,
    cfg: &RenderConfig,
    kind: &str,
    mut render: impl FnMut(&Scene, &RenderConfig) -> Result<Vec<u8>, String>,
) -> Result<Vec<u8>, String> {
    let bounds = scene.hero_bounds(cfg.include_collision_hulls, cfg.lod_level);
    let tile_w = (cfg.width / 2).clamp(128, 512);
    let tile_h = (cfg.height / 2).clamp(128, 512);
    let aspect = tile_w as f32 / tile_h as f32;

    let (cols, rows, angles): (u32, u32, Vec<(f32, f32)>) = match kind {
        "turn6" => (3, 2, vec![(0.0, 20.0), (60.0, 20.0), (120.0, 20.0), (180.0, 20.0), (240.0, 20.0), (300.0, 20.0)]),
        "4view" | _ => (2, 2, vec![(35.0, 24.0), (0.0, 8.0), (90.0, 8.0), (0.0, 82.0)]),
    };

    let mut tile_cfg = *cfg;
    tile_cfg.width = tile_w;
    tile_cfg.height = tile_h;
    tile_cfg.spp = tile_cfg.spp.min(16);

    let mut tiles = Vec::with_capacity(angles.len());
    for (az, el) in angles {
        let mut s = scene.clone();
        s.camera.frame_aabb(bounds, 0.72, az, el, aspect);
        let pixels = render(&s, &tile_cfg)?;
        if pixels.len() != (tile_w * tile_h * 4) as usize {
            return Err("contact sheet renderer returned an unexpected image size".into());
        }
        tiles.push(pixels);
    }

    Ok(encode::compose_contact_sheet(&tiles, tile_w, tile_h, cols, rows))
}

/// Constant-memory (`<32 MB` peak RSS at 4K `3840×2160`!) tiled streaming renderer + streaming PNG encoder.
/// Renders 64-row horizontal bands in parallel across CPU cores, tonemaps + dithers per band,
/// streams Paeth+fixed-Huffman `IDAT` chunks directly to `writer`, and evaluates all 9 `--strict`
/// invariants via `StreamingAuditAccum` without allocating full-frame AOV or RGBA8 buffers.
pub fn render_scene_streaming_png<W: std::io::Write>(
    scene: &Scene,
    bvh: &SceneBvh,
    baked_env: &env::BakedEnv,
    cfg: &RenderConfig,
    writer: W,
) -> Result<(oracle::RenderAudit, String), String> {
    use crate::bsdf::{intersect_closest_alpha, SurfacePoint};
    use crate::postfx::fast_linear_to_srgb;
    use crate::sampler::{interleaved_gradient_noise, parallel_for_chunks};
    use jolteon_ir::{CameraProjection, Ray, Vec3, INV_PI, LOBE_ALPHA_MASK, PI};

    #[cfg(not(target_arch = "wasm32"))]
    let t0 = std::time::Instant::now();

    let w = cfg.width as usize;
    let h = cfg.height as usize;
    let wf = w as f32;
    let hf = h as f32;
    let aspect = wf / hf.max(1.0);
    let (cam_r, cam_u, cam_f) = scene.camera.basis();
    let half_h = (scene.camera.fov_y_deg * 0.5 * PI / 180.0).tan();
    let half_w = half_h * aspect;
    let has_alpha_mask = scene
        .materials
        .iter()
        .any(|m| (m.pbr.flags & LOBE_ALPHA_MASK) != 0);

    // Optional coarse 64x64 probe for auto-exposure without allocating a full framebuffer
    let exp_scale = if cfg.auto_exposure {
        let mut probe_lums = Vec::with_capacity(64 * 64);
        for py in 0..64usize {
            let ndc_y = 1.0 - 2.0 * ((py as f32 + 0.5) / 64.0) + 2.0 * scene.camera.shift_y;
            for px in 0..64usize {
                let ndc_x = 2.0 * ((px as f32 + 0.5) / 64.0) - 1.0 + 2.0 * scene.camera.shift_x;
                let dir = (cam_f + cam_r * (ndc_x * half_w) + cam_u * (ndc_y * half_h)).normalize();
                let ray = Ray::new(scene.camera.pos, dir, scene.camera.z_near, scene.camera.z_far);
                let col = if let Some(hit) = intersect_closest_alpha(scene, bvh, &ray, has_alpha_mask) {
                    let tri = &bvh.tris[hit.tri_idx as usize];
                    let pos = ray.at(hit.t);
                    let (n, uv, tan) = tri.interp_shading(scene, hit.u, hit.v);
                    let gn = tri.geom_normal();
                    let sp = SurfacePoint::resolve(&scene.materials[tri.mat_idx as usize], &scene.textures, pos, gn, n, tan, uv, ray.dir.dot(gn) <= 0.0);
                    baked_env.eval_irradiance_sh(sp.shading_n) * sp.base_color * INV_PI + sp.emission
                } else {
                    baked_env.eval_dir(ray.dir)
                };
                probe_lums.push(col);
            }
        }
        postfx::compute_auto_exposure_scale(&probe_lums) * 2.0f32.powf(cfg.exposure_ev)
    } else {
        2.0f32.powf(cfg.exposure_ev)
    };

    let mut png = encode::StreamPngEncoder::new(writer, cfg.width, cfg.height)
        .map_err(|e| format!("stream png init: {e}"))?;
    let mut audit_acc = oracle::StreamingAuditAccum::new(cfg.width, cfg.height, scene.lights.len());

    const BAND_H: usize = 64;
    let band_cap = w * BAND_H;
    let mut band_beauty = vec![Vec3::ZERO; band_cap];
    let mut band_alpha = vec![1.0f32; band_cap];
    let mut band_obj_id = vec![0u32; band_cap];
    let mut band_rgba = vec![0u8; band_cap * 4];
    let mut total_conv = 0u64;

    let mut y0 = 0usize;
    while y0 < h {
        let y1 = (y0 + BAND_H).min(h);
        let bh = y1 - y0;
        let npx = bh * w;

        if cfg.engine == RenderEngineKind::Path {
            path_cycles::render_path_cycles_band(
                scene,
                bvh,
                baked_env,
                cfg,
                y0,
                y1,
                &mut band_beauty[..npx],
                &mut band_alpha[..npx],
                &mut band_obj_id[..npx],
                &mut audit_acc.light_energy,
                &mut audit_acc.env_energy,
                &mut audit_acc.shadow_hits,
                &mut audit_acc.shadow_tests,
                &mut total_conv,
            );
            // Tonemap band rows in parallel
            let b_ptr = band_beauty.as_ptr() as usize;
            let a_ptr = band_alpha.as_ptr() as usize;
            let o_ptr = band_obj_id.as_ptr() as usize;
            let r_ptr = band_rgba.as_mut_ptr() as usize;
            parallel_for_chunks(bh, |dy| {
                let py = y0 + dy;
                let off = dy * w;
                let b_row = unsafe { std::slice::from_raw_parts((b_ptr as *const Vec3).add(off), w) };
                let a_row = unsafe { std::slice::from_raw_parts((a_ptr as *const f32).add(off), w) };
                let o_row = unsafe { std::slice::from_raw_parts((o_ptr as *const u32).add(off), w) };
                let r_row = unsafe { std::slice::from_raw_parts_mut((r_ptr as *mut u8).add(off * 4), w * 4) };
                for px in 0..w {
                    let raw = b_row[px];
                    let lin = if raw.is_finite() { raw * exp_scale } else { Vec3::ZERO };
                    let mapped = postfx::apply_tonemap(lin, cfg.tonemap);
                    let d1 = interleaved_gradient_noise(px as u32, py as u32);
                    let d2 = interleaved_gradient_noise(px as u32 + 17, py as u32 + 31);
                    let dither = (d1 - d2) * (0.5 / 255.0);
                    let r = (fast_linear_to_srgb(mapped.x) + dither).clamp(0.0, 1.0);
                    let g = (fast_linear_to_srgb(mapped.y) + dither).clamp(0.0, 1.0);
                    let b = (fast_linear_to_srgb(mapped.z) + dither).clamp(0.0, 1.0);
                    let a = if cfg.transparent_bg && o_row[px] == 0 { 0.0 } else { a_row[px].clamp(0.0, 1.0) };
                    let o = px * 4;
                    r_row[o] = (r * 255.0 + 0.5) as u8;
                    r_row[o + 1] = (g * 255.0 + 0.5) as u8;
                    r_row[o + 2] = (b * 255.0 + 0.5) as u8;
                    r_row[o + 3] = (a * 255.0 + 0.5) as u8;
                }
            });
        } else {
            // Fast / Realtime unified BVH4 ray-shaded streaming band (zero shadow map, zero V-buffer!)
            use std::sync::Mutex;
            let b_ptr = band_beauty.as_mut_ptr() as usize;
            let a_ptr = band_alpha.as_mut_ptr() as usize;
            let o_ptr = band_obj_id.as_mut_ptr() as usize;
            let r_ptr = band_rgba.as_mut_ptr() as usize;
            let stats = Mutex::new(Vec::<(Vec<f64>, f64, u64, u64)>::new());

            parallel_for_chunks(bh, |dy| {
                let py = y0 + dy;
                let off = dy * w;
                let b_row = unsafe { std::slice::from_raw_parts_mut((b_ptr as *mut Vec3).add(off), w) };
                let a_row = unsafe { std::slice::from_raw_parts_mut((a_ptr as *mut f32).add(off), w) };
                let o_row = unsafe { std::slice::from_raw_parts_mut((o_ptr as *mut u32).add(off), w) };
                let r_row = unsafe { std::slice::from_raw_parts_mut((r_ptr as *mut u8).add(off * 4), w * 4) };
                let ndc_y = 1.0 - 2.0 * ((py as f32 + 0.5) / hf) + 2.0 * scene.camera.shift_y;

                let mut row_l = vec![0.0f64; scene.lights.len()];
                let mut row_env = 0.0f64;
                let mut sh_hits = 0u64;
                let mut sh_tests = 0u64;

                for px in 0..w {
                    let ndc_x = 2.0 * ((px as f32 + 0.5) / wf) - 1.0 + 2.0 * scene.camera.shift_x;
                    let ray = match scene.camera.projection {
                        CameraProjection::Perspective => {
                            let dir = (cam_f + cam_r * (ndc_x * half_w) + cam_u * (ndc_y * half_h)).normalize();
                            Ray::new(scene.camera.pos, dir, scene.camera.z_near, scene.camera.z_far)
                        }
                        CameraProjection::Orthographic { ortho_scale } => {
                            let hw = ortho_scale * 0.5;
                            let hh = hw / aspect.max(0.01);
                            let origin = scene.camera.pos + cam_r * (ndc_x * hw) + cam_u * (ndc_y * hh);
                            Ray::new(origin, cam_f, scene.camera.z_near, scene.camera.z_far)
                        }
                    };

                    let (col, alpha, oid) = if let Some(hit) = intersect_closest_alpha(scene, bvh, &ray, has_alpha_mask) {
                        let (c, oid, _, _, _) = realtime::shade_bvh_hit_fast(
                            scene, bvh, baked_env, &ray, hit, 0, 0.5, 0,
                            &mut row_l, &mut row_env, &mut sh_hits, &mut sh_tests,
                        );
                        (c, 1.0, oid)
                    } else {
                        let bg = baked_env.eval_dir(ray.dir);
                        row_env += bg.luminance() as f64;
                        (bg, if cfg.transparent_bg { 0.0 } else { 1.0 }, 0)
                    };

                    b_row[px] = col;
                    a_row[px] = alpha;
                    o_row[px] = oid;

                    let lin = if col.is_finite() { col * exp_scale } else { Vec3::ZERO };
                    let mapped = postfx::apply_tonemap(lin, cfg.tonemap);
                    let d1 = interleaved_gradient_noise(px as u32, py as u32);
                    let d2 = interleaved_gradient_noise(px as u32 + 17, py as u32 + 31);
                    let dither = (d1 - d2) * (0.5 / 255.0);
                    let r = (fast_linear_to_srgb(mapped.x) + dither).clamp(0.0, 1.0);
                    let g = (fast_linear_to_srgb(mapped.y) + dither).clamp(0.0, 1.0);
                    let b = (fast_linear_to_srgb(mapped.z) + dither).clamp(0.0, 1.0);
                    let o = px * 4;
                    r_row[o] = (r * 255.0 + 0.5) as u8;
                    r_row[o + 1] = (g * 255.0 + 0.5) as u8;
                    r_row[o + 2] = (b * 255.0 + 0.5) as u8;
                    r_row[o + 3] = (alpha * 255.0 + 0.5) as u8;
                }
                stats.lock().unwrap().push((row_l, row_env, sh_hits, sh_tests));
            });

            for (rl, re, sh, st) in stats.into_inner().unwrap() {
                for (a, b) in audit_acc.light_energy.iter_mut().zip(rl) { *a += b; }
                audit_acc.env_energy += re;
                audit_acc.shadow_hits += sh;
                audit_acc.shadow_tests += st;
            }
        }

        // Stream band scanlines directly to PNG writer and constant-memory audit accumulator
        for dy in 0..bh {
            let off = dy * w;
            let row_rgba = &band_rgba[off * 4..(off + w) * 4];
            png.write_row(row_rgba).map_err(|e| format!("stream png row: {e}"))?;
            audit_acc.push_row(
                y0 + dy,
                &band_beauty[off..off + w],
                row_rgba,
                &band_obj_id[off..off + w],
            );
        }

        y0 = y1;
    }

    png.finish().map_err(|e| format!("stream png finish: {e}"))?;

    if cfg.engine == RenderEngineKind::Path {
        audit_acc.converged_pct = 100.0 * total_conv as f32 / (w * h).max(1) as f32;
    }

    #[cfg(not(target_arch = "wasm32"))]
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    #[cfg(target_arch = "wasm32")]
    let elapsed_ms = 0.0;

    let audit = audit_acc.finalize(scene, bvh, cfg, elapsed_ms);
    let summary = audit.format_summary(scene, cfg);
    Ok((audit, summary))
}
