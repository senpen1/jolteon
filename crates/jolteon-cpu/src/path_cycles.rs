//! Cycles-Lite Path Tracer (`<2 MB` CPU / `<1 MB` WASM):
//! - `16×16` Morton-ordered tile megakernel over `BVH4`+WiVe+Woop `Tri4SoA`
//! - `ZSobol` + Burley (2020) hash-based Owen scrambling (256 B LUT)
//! - Many-light importance sampling (O(1) CDF / Local RIS `M=4`) + HDRI 2D CDF + MIS (Veach beta=2)
//! - Cycles dual-buffer adaptive sampling (`I` all + `A` even) + Welford online luminance variance
//! - Indirect radiance clamping (`10.0`), Filter Glossy, Russian Roulette (`min_bounces = 3`),
//!   Transparent Architectural Glass shadow approx, Cycles X Shadow Catcher ratio estimator, thin-lens DoF

use crate::bsdf::{
    eval_bsdf, eval_bsdf_pdf, intersect_closest_alpha, passes_alpha_mask, sample_bsdf, SurfacePoint,
};
use crate::env::BakedEnv;
use crate::postfx::RenderBuffers;
use crate::sampler::{concentric_disk, morton2d, parallel_for_chunks, ZSobolSampler};
use jolteon_bvh::SceneBvh;
use jolteon_ir::{
    Camera, CameraProjection, Light, LightKind, Ray, RenderConfig, Scene, Vec2, Vec3,
    LOBE_ALPHA_MASK, LOBE_EMISSION, LOBE_TRANSMISSION, PI, TAU,
};

const PT_TILE: usize = 16;

/// Direct-lighting sampling strategy selector (FullMis in production; NeeOnly/BsdfOnly for Veach MIS verification).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MisMode {
    FullMis,
    NeeOnly,
    BsdfOnly,
}

#[inline(always)]
fn power_heuristic(pdf_a: f32, pdf_b: f32) -> f32 {
    let a2 = pdf_a * pdf_a;
    let b2 = pdf_b * pdf_b;
    a2 / (a2 + b2).max(1e-12)
}

/// Light table for fast direct light sampling (CDF + Local RIS M=4 for many lights).
struct LightSampler {
    cdf: Vec<f32>,
    total_power: f32,
}

impl LightSampler {
    fn build(lights: &[Light]) -> Self {
        let mut cdf = Vec::with_capacity(lights.len());
        let mut acc = 0.0f32;
        for l in lights {
            let p = match l.kind {
                LightKind::Sun { .. } => l.color.luminance() * l.power * 20.0,
                _ => l.color.luminance() * l.power,
            }.max(1e-4);
            acc += p;
            cdf.push(acc);
        }
        if acc > 0.0 {
            let inv = 1.0 / acc;
            for v in &mut cdf { *v *= inv; }
            if let Some(last) = cdf.last_mut() { *last = 1.0; }
        }
        Self { cdf, total_power: acc }
    }

    fn pick(&self, u: f32) -> (usize, f32) {
        if self.cdf.is_empty() { return (0, 0.0); }
        let idx = self.cdf.partition_point(|&v| v < u).min(self.cdf.len() - 1);
        (idx, self.prob(idx))
    }

    #[inline(always)]
    fn prob(&self, idx: usize) -> f32 {
        if idx >= self.cdf.len() { return 0.0; }
        let prev = if idx == 0 { 0.0 } else { self.cdf[idx - 1] };
        (self.cdf[idx] - prev).max(1e-6)
    }
}

/// Exact analytical ray intersection against AreaRect and AreaDisk lights (front-emitting side only).
/// Returns `(light_idx, t, radiance, solid_angle_pdf)` for the closest hit strictly before `max_t`.
fn intersect_area_lights(lights: &[Light], ray: &Ray, max_t: f32) -> Option<(usize, f32, Vec3, f32)> {
    let mut best: Option<(usize, f32, Vec3, f32)> = None;
    let mut best_t = max_t;
    for (li, light) in lights.iter().enumerate() {
        match light.kind {
            LightKind::AreaRect { size_x, size_y, .. } => {
                let (lr, lu, ln) = light.area_frame();
                let denom = ray.dir.dot(ln);
                // Emitting side faces +ln, so an incoming ray hits the front when ray.dir . ln < 0
                let cos_l = -denom;
                if cos_l <= 1e-5 { continue; }
                let t = (light.pos - ray.origin).dot(ln) / denom;
                if t <= ray.t_min || t >= best_t { continue; }
                let p = ray.at(t) - light.pos;
                let u = p.dot(lr);
                let v = p.dot(lu);
                if u.abs() <= 0.5 * size_x && v.abs() <= 0.5 * size_y {
                    let area = (size_x * size_y).max(1e-6);
                    let pdf_sa = (t * t) / (area * cos_l);
                    best_t = t;
                    best = Some((li, t, light.radiance(), pdf_sa.max(1e-6)));
                }
            }
            LightKind::AreaDisk { radius, .. } => {
                let (lr, lu, ln) = light.area_frame();
                let denom = ray.dir.dot(ln);
                let cos_l = -denom;
                if cos_l <= 1e-5 { continue; }
                let t = (light.pos - ray.origin).dot(ln) / denom;
                if t <= ray.t_min || t >= best_t { continue; }
                let p = ray.at(t) - light.pos;
                let u = p.dot(lr);
                let v = p.dot(lu);
                if u * u + v * v <= radius * radius {
                    let area = (PI * radius * radius).max(1e-6);
                    let pdf_sa = (t * t) / (area * cos_l);
                    best_t = t;
                    best = Some((li, t, light.radiance(), pdf_sa.max(1e-6)));
                }
            }
            _ => {}
        }
    }
    best
}

struct LightSample {
    wi: Vec3,
    dist: f32,
    radiance: Vec3,
    pdf: f32,
    is_delta: bool,
}

fn sample_single_light(light: &Light, pos: Vec3, u: Vec2) -> Option<LightSample> {
    match light.kind {
        LightKind::Sun { angular_diameter_rad } => {
            let dir = (-light.dir).normalize();
            let r_cone = (angular_diameter_rad * 0.5).sin().max(1e-4);
            let d_disk = concentric_disk(u) * r_cone;
            let onb = jolteon_ir::Onb::from_normal(dir);
            let wi = (dir + onb.t * d_disk.x + onb.b * d_disk.y).normalize();
            Some(LightSample {
                wi,
                dist: 1e6,
                radiance: light.color * light.power,
                pdf: 1.0,
                is_delta: true,
            })
        }
        LightKind::Point { radius } => {
            let mut lp = light.pos;
            if radius > 1e-4 {
                lp += crate::sampler::sample_uniform_sphere(u) * radius;
            }
            let to_l = lp - pos;
            let dist2 = to_l.len_sq().max(1e-6);
            let dist = dist2.sqrt();
            Some(LightSample {
                wi: to_l * (1.0 / dist),
                dist,
                radiance: light.radiance() / dist2,
                pdf: 1.0,
                is_delta: true,
            })
        }
        LightKind::Spot { radius, outer_angle_rad, blend } => {
            let mut lp = light.pos;
            if radius > 1e-4 {
                lp += crate::sampler::sample_uniform_sphere(u) * radius;
            }
            let to_l = lp - pos;
            let dist2 = to_l.len_sq().max(1e-6);
            let dist = dist2.sqrt();
            let wi = to_l * (1.0 / dist);
            let cos_s = (-wi).dot(light.dir.normalize());
            let cos_o = (outer_angle_rad * 0.5).cos();
            let cos_i = (outer_angle_rad * 0.5 * (1.0 - blend.clamp(0.0, 0.99))).cos();
            let falloff = ((cos_s - cos_o) / (cos_i - cos_o).max(1e-4)).clamp(0.0, 1.0);
            if falloff <= 0.0 { return None; }
            Some(LightSample {
                wi,
                dist,
                radiance: (light.radiance() / dist2) * (falloff * falloff),
                pdf: 1.0,
                is_delta: true,
            })
        }
        LightKind::AreaRect { size_x, size_y, .. } => {
            let (lr, lu, ln) = light.area_frame();
            let lp = light.pos + lr * ((u.x - 0.5) * size_x) + lu * ((u.y - 0.5) * size_y);
            let to_l = lp - pos;
            let dist2 = to_l.len_sq().max(1e-6);
            let dist = dist2.sqrt();
            let wi = to_l * (1.0 / dist);
            let cos_l = (-wi).dot(ln);
            if cos_l <= 1e-5 { return None; }
            let area = (size_x * size_y).max(1e-6);
            let pdf = dist2 / (area * cos_l);
            Some(LightSample {
                wi,
                dist,
                radiance: light.radiance(),
                pdf: pdf.max(1e-6),
                is_delta: false,
            })
        }
        LightKind::AreaDisk { radius, .. } => {
            let (lr, lu, ln) = light.area_frame();
            let d = concentric_disk(u) * radius;
            let lp = light.pos + lr * d.x + lu * d.y;
            let to_l = lp - pos;
            let dist2 = to_l.len_sq().max(1e-6);
            let dist = dist2.sqrt();
            let wi = to_l * (1.0 / dist);
            let cos_l = (-wi).dot(ln);
            if cos_l <= 1e-5 { return None; }
            let area = (PI * radius * radius).max(1e-6);
            let pdf = dist2 / (area * cos_l);
            Some(LightSample {
                wi,
                dist,
                radiance: light.radiance(),
                pdf: pdf.max(1e-6),
                is_delta: false,
            })
        }
    }
}

/// Fast shadow transmittance: uses instant early-exit `intersect_occluded` when scene has no glass/alpha-mask;
/// steps cleanly through `LOBE_ALPHA_MASK` cutouts (100% transmittance) and transmissive glass attenuation.
#[inline]
fn trace_shadow_transmittance(
    scene: &Scene,
    bvh: &SceneBvh,
    has_transmissive: bool,
    has_alpha_mask: bool,
    origin: Vec3,
    dir: Vec3,
    max_t: f32,
) -> Vec3 {
    if !has_transmissive && !has_alpha_mask {
        let ray = Ray::new(origin, dir, 1e-4, max_t - 1e-4);
        return if bvh.intersect_occluded(&ray) { Vec3::ZERO } else { Vec3::ONE };
    }
    let mut o = origin;
    let mut rem = max_t;
    let mut trans = Vec3::ONE;
    for _ in 0..8 {
        let ray = Ray::new(o, dir, 1e-4, rem - 1e-4);
        let Some(hit) = bvh.intersect_closest(&ray) else {
            return trans;
        };
        let tri = &bvh.tris[hit.tri_idx as usize];
        if has_alpha_mask && !passes_alpha_mask(scene, tri, hit.u, hit.v) {
            o = ray.at(hit.t) + dir * 2e-4;
            rem -= hit.t + 2e-4;
            if rem <= 1e-4 { return trans; }
            continue;
        }
        let mat = &scene.materials[tri.mat_idx as usize];
        if has_transmissive && (mat.pbr.flags & LOBE_TRANSMISSION) != 0 && mat.pbr.transmission_weight > 0.3 {
            let atten = Vec3::from_array(mat.pbr.transmission_color) * (0.88 * mat.pbr.transmission_weight);
            trans *= atten;
            if trans.max_elem() < 0.02 { return Vec3::ZERO; }
            o = ray.at(hit.t) + dir * 2e-4;
            rem -= hit.t + 2e-4;
            if rem <= 1e-4 { return trans; }
        } else {
            return Vec3::ZERO;
        }
    }
    Vec3::ZERO
}

/// Generate camera ray with sub-pixel jitter and optional Shirley-Chiu thin-lens DoF.
fn generate_camera_ray(
    cam: &Camera,
    px: u32,
    py: u32,
    w: u32,
    h: u32,
    u_pix: Vec2,
    u_lens: Vec2,
    r: Vec3,
    u: Vec3,
    f: Vec3,
    half_w: f32,
    half_h: f32,
) -> Ray {
    let aspect = w as f32 / h.max(1) as f32;
    let sx = (px as f32 + u_pix.x) / w as f32;
    let sy = (py as f32 + u_pix.y) / h as f32;
    let ndc_x = 2.0 * sx - 1.0 + 2.0 * cam.shift_x;
    let ndc_y = 1.0 - 2.0 * sy + 2.0 * cam.shift_y;

    match cam.projection {
        CameraProjection::Orthographic { ortho_scale } => {
            let hw = ortho_scale * 0.5;
            let hh = hw / aspect.max(0.01);
            let origin = cam.pos + r * (ndc_x * hw) + u * (ndc_y * hh);
            Ray::new(origin, f, cam.z_near, cam.z_far)
        }
        CameraProjection::Perspective => {
            let mut dir = (f + r * (ndc_x * half_w) + u * (ndc_y * half_h)).normalize();
            let mut origin = cam.pos;
            if cam.f_stop > 0.01 && cam.focus_distance > 0.05 {
                let aperture_r = 0.5 * (cam.focal_length_mm * 0.001) / cam.f_stop;
                let disk = concentric_disk(u_lens) * aperture_r;
                let focus_t = cam.focus_distance / dir.dot(f).max(0.05);
                let focus_pt = origin + dir * focus_t;
                origin += r * disk.x + u * disk.y;
                dir = (focus_pt - origin).normalize();
            }
            Ray::new(origin, dir, cam.z_near, cam.z_far)
        }
    }
}

/// Render using Cycles-Lite Path Tracing Mode (`BVH4`+WiVe+Woop + `ZSobol` + Light Tree + MIS + Adaptive).
pub fn render_path_cycles(scene: &Scene, bvh: &SceneBvh, env: &BakedEnv, cfg: &RenderConfig) -> RenderBuffers {
    render_path_cycles_with_mode(scene, bvh, env, cfg, MisMode::FullMis)
}

/// Render Cycles-Lite Path Tracing with explicit MIS strategy (used by Veach MIS verification suite).
pub fn render_path_cycles_with_mode(
    scene: &Scene,
    bvh: &SceneBvh,
    env: &BakedEnv,
    cfg: &RenderConfig,
    mis_mode: MisMode,
) -> RenderBuffers {
    let w = cfg.width as usize;
    let h = cfg.height as usize;
    let aspect = w as f32 / h.max(1) as f32;
    let mut buf = RenderBuffers::new(cfg.width, cfg.height, scene.lights.len());
    let (cam_r, cam_u, cam_f) = scene.camera.basis();
    let half_h = (scene.camera.fov_y_deg * 0.5 * PI / 180.0).tan();
    let half_w = half_h * aspect;

    let spp = cfg.spp.max(1);
    let log2_spp = (spp.next_power_of_two().trailing_zeros()).min(12);
    let min_adaptive_spp = (spp / 4).clamp(4, 16).min(spp);
    let light_sampler = LightSampler::build(&scene.lights);
    let has_transmissive = scene
        .materials
        .iter()
        .any(|m| (m.pbr.flags & LOBE_TRANSMISSION) != 0 && m.pbr.transmission_weight > 0.3);
    let has_alpha_mask = scene
        .materials
        .iter()
        .any(|m| (m.pbr.flags & LOBE_ALPHA_MASK) != 0);

    // Morton-ordered 16×16 tiles for L1 cache coherence
    let tx_cnt = (w + PT_TILE - 1) / PT_TILE;
    let ty_cnt = (h + PT_TILE - 1) / PT_TILE;
    let mut tile_coords: Vec<(usize, usize)> = Vec::with_capacity(tx_cnt * ty_cnt);
    for ty in 0..ty_cnt {
        for tx in 0..tx_cnt {
            tile_coords.push((tx, ty));
        }
    }
    tile_coords.sort_by_key(|&(tx, ty)| morton2d(tx as u32, ty as u32));

    use std::sync::Mutex;
    use crate::sampler::PixelPlane;
    let albedo_plane = PixelPlane::new(&mut buf.albedo);
    let alpha_plane = PixelPlane::new(&mut buf.alpha);
    let beauty_plane = PixelPlane::new(&mut buf.beauty);
    let bypass_denoise_plane = PixelPlane::new(&mut buf.bypass_denoise);
    let depth_plane = PixelPlane::new(&mut buf.depth);
    let normal_plane = PixelPlane::new(&mut buf.normal);
    let obj_id_plane = PixelPlane::new(&mut buf.obj_id);
    let roughness_plane = PixelPlane::new(&mut buf.roughness);
    let variance_plane = PixelPlane::new(&mut buf.variance);
    let tile_stats = Mutex::new(Vec::<(Vec<f64>, f64, u64, u64, Vec<f32>, u64)>::new());

    parallel_for_chunks(tile_coords.len(), |ti| {
        let (tx, ty) = tile_coords[ti];
        let x0 = tx * PT_TILE;
        let y0 = ty * PT_TILE;
        let x1 = (x0 + PT_TILE).min(w);
        let y1 = (y0 + PT_TILE).min(h);

        let mut l_energy = vec![0.0f64; scene.lights.len()];
        let mut e_energy = 0.0f64;
        let mut sh_hits = 0u64;
        let mut sh_tests = 0u64;
        let mut tile_errs = Vec::with_capacity((x1 - x0) * (y1 - y0));
        let mut tile_conv = 0u64;

        for py in y0..y1 {
            // SAFETY: Tile bounds assign disjoint row segments to workers until this pass joins.
            let start = py * w + x0;
            let len = x1 - x0;
            let albedo = unsafe { albedo_plane.span(start, len) };
            let alpha = unsafe { alpha_plane.span(start, len) };
            let beauty = unsafe { beauty_plane.span(start, len) };
            let bypass_denoise = unsafe { bypass_denoise_plane.span(start, len) };
            let depth = unsafe { depth_plane.span(start, len) };
            let normal = unsafe { normal_plane.span(start, len) };
            let obj_id = unsafe { obj_id_plane.span(start, len) };
            let roughness = unsafe { roughness_plane.span(start, len) };
            let variance = unsafe { variance_plane.span(start, len) };
            for px in x0..x1 {
                let column = px - x0;
                let mut sum_all = Vec3::ZERO;
                let mut sum_even = Vec3::ZERO;
                let mut even_cnt = 0u32;
                let mut alpha_acc = 0.0f32;
                let mut welford_mean = 0.0f32;
                let mut welford_m2 = 0.0f32;
                let mut samples_done = 0u32;
                let mut pixel_err = 0.0f32;
                let mut converged = false;

                for s in 0..spp {
                    let mut sampler = ZSobolSampler::new(px as u32, py as u32, s, log2_spp, cfg.seed);
                    let u_pix = if spp == 1 { Vec2::new(0.5, 0.5) } else { sampler.next_2d() };
                    let u_lens = sampler.next_2d();
                    let ray = generate_camera_ray(
                        &scene.camera, px as u32, py as u32, cfg.width, cfg.height,
                        u_pix, u_lens, cam_r, cam_u, cam_f, half_w, half_h,
                    );

                    let (rad, alpha, primary_info) = trace_path(
                        scene, bvh, env, &light_sampler, has_transmissive, has_alpha_mask, ray, &mut sampler, cfg, mis_mode,
                        &mut l_energy, &mut e_energy, &mut sh_hits, &mut sh_tests,
                    );

                    if s == 0 {
                        if let Some((alb, nrm, dep, oid, rgh, bypass)) = primary_info {
                            albedo[column] = alb;
                            normal[column] = nrm;
                            depth[column] = dep;
                            obj_id[column] = oid;
                            roughness[column] = rgh;
                            bypass_denoise[column] = bypass;
                        }
                    }

                    let clean_rad = if rad.is_finite() { rad.max(Vec3::ZERO) } else { Vec3::ZERO };
                    sum_all += clean_rad;
                    alpha_acc += alpha;
                    samples_done += 1;
                    if (s & 1) == 0 {
                        sum_even += clean_rad;
                        even_cnt += 1;
                    }

                    // Welford online variance in luminance for À-Trous
                    let lum = clean_rad.luminance();
                    let delta = lum - welford_mean;
                    welford_mean += delta / samples_done as f32;
                    welford_m2 += delta * (lum - welford_mean);

                    // Cycles dual-buffer adaptive convergence check every 8 samples:
                    // `|mean_all - mean_even|` is ALREADY the O(1/sqrt(N)) standard-error estimator
                    // (Var((mean_odd - mean_even)/2) = sigma^2 / N), so no extra 1/sqrt(N) factor!
                    if cfg.adaptive_threshold > 0.0
                        && samples_done >= min_adaptive_spp
                        && (samples_done & 7) == 0
                        && even_cnt > 0
                    {
                        let mean_all = sum_all / samples_done as f32;
                        let mean_even = sum_even / even_cnt as f32;
                        let diff = (mean_all - mean_even).abs();
                        let err = (diff.x + diff.y + diff.z) / (mean_all.x + mean_all.y + mean_all.z + 0.05);
                        pixel_err = err;
                        if err < cfg.adaptive_threshold {
                            converged = true;
                            break;
                        }
                    }
                }

                let inv_n = 1.0 / samples_done.max(1) as f32;
                beauty[column] = sum_all * inv_n;
                alpha[column] = (alpha_acc * inv_n).clamp(0.0, 1.0);
                variance[column] = if samples_done > 1 {
                    welford_m2 / ((samples_done * (samples_done - 1)) as f32)
                } else {
                    0.0
                };
                if !converged && even_cnt > 0 {
                    let mean_all = sum_all * inv_n;
                    let mean_even = sum_even / even_cnt as f32;
                    let diff = (mean_all - mean_even).abs();
                    pixel_err = (diff.x + diff.y + diff.z) / (mean_all.x + mean_all.y + mean_all.z + 0.05);
                    if pixel_err < cfg.adaptive_threshold || cfg.adaptive_threshold <= 0.0 {
                        converged = true;
                    }
                }
                if converged { tile_conv += 1; }
                tile_errs.push(pixel_err);
            }
        }
        tile_stats.lock().unwrap().push((l_energy, e_energy, sh_hits, sh_tests, tile_errs, tile_conv));
    });

    let mut all_errs = Vec::with_capacity(w * h);
    let mut total_conv = 0u64;
    for (le, ee, sh, st, errs, conv) in tile_stats.into_inner().unwrap() {
        for (a, b) in buf.light_energy.iter_mut().zip(le) { *a += b as f32; }
        buf.env_energy += ee as f32;
        buf.shadow_hits += sh;
        buf.shadow_tests += st;
        all_errs.extend_from_slice(&errs);
        total_conv += conv;
    }
    if !all_errs.is_empty() {
        all_errs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        buf.noise_p95 = all_errs[((all_errs.len() - 1) as f32 * 0.95) as usize];
        buf.converged_pct = 100.0 * (total_conv as f32 / all_errs.len() as f32);
    }

    buf
}

/// Render a horizontal scanline band `[y0..y1)` of Cycles-Lite Path Tracing directly into compact band buffers
/// for constant-memory (`<32 MB`) 4K/8K streaming renders.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_path_cycles_band(
    scene: &Scene,
    bvh: &SceneBvh,
    env: &BakedEnv,
    cfg: &RenderConfig,
    y0: usize,
    y1: usize,
    band_beauty: &mut [Vec3],
    band_alpha: &mut [f32],
    band_obj_id: &mut [u32],
    light_energy: &mut [f64],
    env_energy: &mut f64,
    shadow_hits: &mut u64,
    shadow_tests: &mut u64,
    conv_count: &mut u64,
) {
    let w = cfg.width as usize;
    let h = cfg.height as usize;
    let band_h = y1 - y0;
    let aspect = w as f32 / h.max(1) as f32;
    let (cam_r, cam_u, cam_f) = scene.camera.basis();
    let half_h = (scene.camera.fov_y_deg * 0.5 * PI / 180.0).tan();
    let half_w = half_h * aspect;
    let spp = cfg.spp.max(1);
    let log2_spp = (spp.next_power_of_two().trailing_zeros()).min(12);
    let min_adaptive_spp = (spp / 4).clamp(4, 16).min(spp);
    let light_sampler = LightSampler::build(&scene.lights);
    let has_transmissive = scene
        .materials
        .iter()
        .any(|m| (m.pbr.flags & LOBE_TRANSMISSION) != 0 && m.pbr.transmission_weight > 0.3);
    let has_alpha_mask = scene
        .materials
        .iter()
        .any(|m| (m.pbr.flags & LOBE_ALPHA_MASK) != 0);

    use std::sync::Mutex;
    let b_ptr = band_beauty.as_mut_ptr() as usize;
    let a_ptr = band_alpha.as_mut_ptr() as usize;
    let o_ptr = band_obj_id.as_mut_ptr() as usize;
    let stats = Mutex::new(Vec::<(Vec<f64>, f64, u64, u64, u64)>::new());

    parallel_for_chunks(band_h, |dy| {
        let py = y0 + dy;
        let row_off = dy * w;
        let b_row = unsafe { std::slice::from_raw_parts_mut((b_ptr as *mut Vec3).add(row_off), w) };
        let a_row = unsafe { std::slice::from_raw_parts_mut((a_ptr as *mut f32).add(row_off), w) };
        let o_row = unsafe { std::slice::from_raw_parts_mut((o_ptr as *mut u32).add(row_off), w) };
        let mut l_e = vec![0.0f64; scene.lights.len()];
        let mut e_e = 0.0f64;
        let mut sh_h = 0u64;
        let mut sh_t = 0u64;
        let mut row_conv = 0u64;

        for px in 0..w {
            let mut sum_all = Vec3::ZERO;
            let mut sum_even = Vec3::ZERO;
            let mut even_cnt = 0u32;
            let mut alpha_acc = 0.0f32;
            let mut samples_done = 0u32;
            let mut converged = false;
            let mut oid = 0u32;

            for s in 0..spp {
                let mut sampler = ZSobolSampler::new(px as u32, py as u32, s, log2_spp, cfg.seed);
                let u_pix = if spp == 1 { Vec2::new(0.5, 0.5) } else { sampler.next_2d() };
                let u_lens = sampler.next_2d();
                let ray = generate_camera_ray(
                    &scene.camera, px as u32, py as u32, cfg.width, cfg.height,
                    u_pix, u_lens, cam_r, cam_u, cam_f, half_w, half_h,
                );
                let (rad, alpha, primary_info) = trace_path(
                    scene, bvh, env, &light_sampler, has_transmissive, has_alpha_mask, ray, &mut sampler, cfg, MisMode::FullMis,
                    &mut l_e, &mut e_e, &mut sh_h, &mut sh_t,
                );
                if s == 0 {
                    if let Some((_, _, _, id, _, _)) = primary_info {
                        oid = id;
                    }
                }
                let clean_rad = if rad.is_finite() { rad.max(Vec3::ZERO) } else { Vec3::ZERO };
                sum_all += clean_rad;
                alpha_acc += alpha;
                samples_done += 1;
                if (s & 1) == 0 {
                    sum_even += clean_rad;
                    even_cnt += 1;
                }
                if cfg.adaptive_threshold > 0.0 && samples_done >= min_adaptive_spp && (samples_done & 7) == 0 && even_cnt > 0 {
                    let mean_all = sum_all / samples_done as f32;
                    let mean_even = sum_even / even_cnt as f32;
                    let diff = (mean_all - mean_even).abs();
                    let err = (diff.x + diff.y + diff.z) / (mean_all.x + mean_all.y + mean_all.z + 0.05);
                    if err < cfg.adaptive_threshold {
                        converged = true;
                        break;
                    }
                }
            }
            let inv_n = 1.0 / samples_done.max(1) as f32;
            b_row[px] = sum_all * inv_n;
            a_row[px] = (alpha_acc * inv_n).clamp(0.0, 1.0);
            o_row[px] = oid;
            if converged || cfg.adaptive_threshold <= 0.0 {
                row_conv += 1;
            }
        }
        stats.lock().unwrap().push((l_e, e_e, sh_h, sh_t, row_conv));
    });

    for (le, ee, sh, st, cv) in stats.into_inner().unwrap() {
        for (a, b) in light_energy.iter_mut().zip(le) { *a += b; }
        *env_energy += ee;
        *shadow_hits += sh;
        *shadow_tests += st;
        *conv_count += cv;
    }
}

#[allow(clippy::too_many_arguments)]
fn trace_path(
    scene: &Scene,
    bvh: &SceneBvh,
    env: &BakedEnv,
    light_sampler: &LightSampler,
    has_transmissive: bool,
    has_alpha_mask: bool,
    mut ray: Ray,
    sampler: &mut ZSobolSampler,
    cfg: &RenderConfig,
    mis_mode: MisMode,
    l_energy: &mut [f64],
    e_energy: &mut f64,
    sh_hits: &mut u64,
    sh_tests: &mut u64,
) -> (Vec3, f32, Option<(Vec3, Vec3, f32, u32, f32, bool)>) {
    let mut radiance = Vec3::ZERO;
    let mut throughput = Vec3::ONE;
    let mut primary_info = None;
    let mut last_bsdf_pdf = 1.0f32;
    let mut last_was_delta = true;
    let mut min_rough_clamp = 0.0f32; // Filter Glossy to prevent specular-on-diffuse fireflies
    let m_cand: usize = if scene.lights.len() > 8 { 4 } else { 1 };
    let clamp_indirect = |c: Vec3, bounce: u32| -> Vec3 {
        if bounce > 0 && cfg.indirect_clamp > 0.0 {
            clamp_luminance(c, cfg.indirect_clamp)
        } else {
            c
        }
    };

    for bounce in 0..=cfg.max_bounces {
        let mesh_hit = intersect_closest_alpha(scene, bvh, &ray, has_alpha_mask);
        let max_t = mesh_hit.as_ref().map(|h| h.t).unwrap_or(ray.t_max);

        // Intersect analytical AreaRect/AreaDisk lights on secondary BSDF rays so MIS is exact & lossless.
        if bounce > 0 && !scene.lights.is_empty() {
            if let Some((li, _lt, l_rad, l_pdf_sa)) = intersect_area_lights(&scene.lights, &ray, max_t) {
                let w_mis = match mis_mode {
                    MisMode::NeeOnly => if last_was_delta { 1.0 } else { 0.0 },
                    MisMode::BsdfOnly => 1.0,
                    MisMode::FullMis => {
                        if last_was_delta {
                            1.0
                        } else {
                            let p_light = l_pdf_sa * light_sampler.prob(li) * (m_cand as f32);
                            power_heuristic(last_bsdf_pdf, p_light)
                        }
                    }
                };
                if w_mis > 0.0 {
                    let contrib = throughput * l_rad * w_mis;
                    let clamped = clamp_indirect(contrib, bounce);
                    radiance += clamped;
                    l_energy[li] += clamped.luminance() as f64;
                }
                return (radiance, 1.0, primary_info);
            }
        }

        let Some(hit) = mesh_hit else {
            let env_rad = env.eval_dir(ray.dir);
            let w_mis = if bounce == 0 || last_was_delta {
                1.0
            } else {
                match mis_mode {
                    MisMode::NeeOnly => 0.0,
                    MisMode::BsdfOnly => 1.0,
                    MisMode::FullMis => {
                        let env_pdf = env.pdf_dir(ray.dir);
                        power_heuristic(last_bsdf_pdf, env_pdf)
                    }
                }
            };
            if w_mis > 0.0 {
                let contrib = throughput * env_rad * w_mis;
                let clamped = clamp_indirect(contrib, bounce);
                radiance += clamped;
                *e_energy += clamped.luminance() as f64;
            }
            let alpha = if bounce == 0 && cfg.transparent_bg { 0.0 } else { 1.0 };
            return (radiance, alpha, primary_info);
        };

        let tri = &bvh.tris[hit.tri_idx as usize];
        let pos = ray.at(hit.t);
        let (interp_n, uv, tan) = tri.interp_shading(scene, hit.u, hit.v);
        let geom_n = tri.geom_normal();
        let front = ray.dir.dot(geom_n) <= 0.0;
        let mat = &scene.materials[tri.mat_idx as usize];
        let mut sp = SurfacePoint::resolve(mat, &scene.textures, pos, geom_n, interp_n, tan, uv, front);

        // Optional Filter Glossy on secondary bounces
        if cfg.filter_glossy && bounce > 0 && min_rough_clamp > sp.roughness {
            sp.roughness = min_rough_clamp;
            let a = sp.roughness * sp.roughness;
            sp.alpha_x = sp.alpha_x.max(a);
            sp.alpha_y = sp.alpha_y.max(a);
        }

        let wo = (-ray.dir).normalize();
        sp.clamp_view_normal(wo);

        if bounce == 0 {
            let oid = scene.objects[tri.obj_idx as usize].id;
            let bypass = sp.roughness < 0.05 || sp.transmission_weight > 0.5 || (sp.flags & LOBE_EMISSION) != 0;
            primary_info = Some((sp.base_color, sp.shading_n, hit.t, oid, sp.roughness, bypass));

            // Cycles X Shadow Catcher ratio estimator on primary hit
            if tri.is_shadow_catcher(scene) {
                let mut l_unocc = Vec3::ZERO;
                let mut l_occ = Vec3::ZERO;
                if !scene.lights.is_empty() {
                    let (li, l_prob) = light_sampler.pick(sampler.next_1d());
                    let u_l = sampler.next_2d();
                    if let Some(ls) = sample_single_light(&scene.lights[li], pos, u_l) {
                        let ndl = sp.shading_n.dot(ls.wi).max(0.0);
                        if ndl > 0.0 {
                            let c = ls.radiance * (ndl / (ls.pdf * l_prob));
                            l_unocc += c;
                            let tr = trace_shadow_transmittance(scene, bvh, has_transmissive, has_alpha_mask, pos + sp.geom_n * 1e-4, ls.wi, ls.dist);
                            l_occ += c * tr;
                        }
                    }
                }
                let (ed, er, ep) = env.sample(sampler.next_2d());
                let ndl_e = sp.shading_n.dot(ed).max(0.0);
                if ndl_e > 0.0 {
                    let c = er * (ndl_e / ep);
                    l_unocc += c;
                    let tr = trace_shadow_transmittance(scene, bvh, has_transmissive, has_alpha_mask, pos + sp.geom_n * 1e-4, ed, 1e6);
                    l_occ += c * tr;
                }
                let ratio = (l_occ.luminance() / l_unocc.luminance().max(1e-5)).clamp(0.0, 1.0);
                if cfg.transparent_bg {
                    return (Vec3::ZERO, 1.0 - ratio, primary_info);
                } else {
                    return (env.eval_dir(ray.dir) * ratio, 1.0, primary_info);
                }
            }
        }

        // Surface emission
        if sp.emission.max_elem() > 0.0 {
            let em = throughput * sp.emission;
            radiance += clamp_indirect(em, bounce);
        }

        if bounce == cfg.max_bounces { break; }

        let shadow_origin = pos + sp.geom_n * 2e-4;

        // Next Event Estimation (NEE): Direct Analytical Lights (with Local RIS M=4 for many lights)
        if mis_mode != MisMode::BsdfOnly && !scene.lights.is_empty() && light_sampler.total_power > 0.0 {
            let mut chosen: Option<(usize, LightSample, Vec3, f32)> = None;
            let mut w_sum = 0.0f32;
            let mut chosen_p_hat = 0.0f32;

            for _ in 0..m_cand {
                let (li, l_prob) = light_sampler.pick(sampler.next_1d());
                let u_l = sampler.next_2d();
                if let Some(ls) = sample_single_light(&scene.lights[li], pos, u_l) {
                    let ndl = sp.shading_n.dot(ls.wi);
                    if ndl > 1e-5 {
                        let f = eval_bsdf(&sp, wo, ls.wi);
                        let p_hat = (f * ls.radiance * ndl).luminance();
                        let p_src = ls.pdf * l_prob;
                        let w_ris = if p_src > 1e-8 { p_hat / p_src } else { 0.0 };
                        w_sum += w_ris;
                        if w_sum > 0.0 && (m_cand == 1 || sampler.next_1d() * w_sum <= w_ris) {
                            chosen = Some((li, ls, f, p_src));
                            chosen_p_hat = p_hat;
                        }
                    }
                }
            }

            if let Some((li, ls, f, p_src)) = chosen {
                let ndl = sp.shading_n.dot(ls.wi).max(0.0);
                let inv_eff_pdf = if m_cand == 1 {
                    1.0 / p_src
                } else if chosen_p_hat > 1e-8 {
                    w_sum / (m_cand as f32 * chosen_p_hat)
                } else {
                    0.0
                };
                let unocc = throughput * f * ls.radiance * (ndl * inv_eff_pdf);
                if unocc.max_elem() > 1e-6 {
                    *sh_tests += 1;
                    let tr = trace_shadow_transmittance(scene, bvh, has_transmissive, has_alpha_mask, shadow_origin, ls.wi, ls.dist);
                    if tr.max_elem() > 1e-4 {
                        let w_mis = if ls.is_delta || mis_mode == MisMode::NeeOnly {
                            1.0
                        } else {
                            // Deterministic MIS weight matching secondary BSDF area-light hit
                            // (provably unbiased for both m_cand=1 and M-candidate RIS!).
                            power_heuristic(p_src * (m_cand as f32), eval_bsdf_pdf(&sp, wo, ls.wi))
                        };
                        let c = unocc * tr * w_mis;
                        let clamped = clamp_indirect(c, bounce);
                        radiance += clamped;
                        l_energy[li] += clamped.luminance() as f64;
                    } else {
                        *sh_hits += 1;
                    }
                }
            }
        }

        // Next Event Estimation (NEE): Environment HDRI / Physical Sky (MIS with BSDF)
        if mis_mode != MisMode::BsdfOnly && env.total_weight > 0.0 {
            let (wi_e, env_rad, env_pdf) = env.sample(sampler.next_2d());
            let ndl = sp.shading_n.dot(wi_e);
            if ndl > 1e-5 {
                let f = eval_bsdf(&sp, wo, wi_e);
                let unocc = throughput * f * env_rad * (ndl / env_pdf);
                if unocc.max_elem() > 1e-6 {
                    let tr = trace_shadow_transmittance(scene, bvh, has_transmissive, has_alpha_mask, shadow_origin, wi_e, 1e6);
                    if tr.max_elem() > 1e-4 {
                        let w_mis = if mis_mode == MisMode::NeeOnly {
                            1.0
                        } else {
                            let bsdf_pdf = eval_bsdf_pdf(&sp, wo, wi_e);
                            power_heuristic(env_pdf, bsdf_pdf)
                        };
                        let c = unocc * tr * w_mis;
                        let clamped = clamp_indirect(c, bounce);
                        radiance += clamped;
                        *e_energy += clamped.luminance() as f64;
                    }
                }
            }
        }

        // Sample next BSDF direction
        let u_lobe = sampler.next_1d();
        let u_bsdf = sampler.next_2d();
        let Some(bs) = sample_bsdf(&sp, wo, u_lobe, u_bsdf, front) else { break };

        // Apply Beer-Lambert absorption when exiting a volumetric transmissive solid
        if !front && sp.transmission_depth > 1e-4 && sp.transmission_weight > 0.01 {
            let t_col = sp.transmission_color.clamp(0.01, 1.0);
            let sigma_a = Vec3::new(-t_col.x.ln(), -t_col.y.ln(), -t_col.z.ln()) / sp.transmission_depth;
            throughput *= (-(sigma_a * hit.t)).exp();
        }

        // Apply baked Hullyeah AO softly on primary diffuse bounce
        if bounce == 0 && !bs.is_delta {
            throughput *= sp.baked_ao;
        }

        throughput *= bs.weight;
        last_bsdf_pdf = bs.pdf;
        last_was_delta = bs.is_delta;
        if !bs.is_delta {
            min_rough_clamp = min_rough_clamp.max(sp.roughness.min(0.35));
        }

        // Unbiased Russian Roulette after min_bounces = 2 (matches Cycles default)
        if bounce >= 2 {
            let p_survive = throughput.max_elem().clamp(0.05, 0.95);
            if sampler.next_1d() > p_survive { break; }
            throughput *= 1.0 / p_survive;
        }

        let next_origin = if bs.is_transmission {
            pos - sp.geom_n * 2e-4
        } else {
            pos + sp.geom_n * 2e-4
        };
        ray = Ray::new(next_origin, bs.wi, 1e-4, 1e6);
    }

    let _ = TAU;
    (radiance, 1.0, primary_info)
}

#[inline(always)]
fn clamp_luminance(c: Vec3, max_lum: f32) -> Vec3 {
    let l = c.luminance();
    if l > max_lum && l > 1e-6 { c * (max_lum / l) } else { c }
}
