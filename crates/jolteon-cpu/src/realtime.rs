//! Unified CPU/WASM `BVH4` Real-Time Mode (`RenderEngineKind::Realtime` — `O(pixels * log N_tris)`,
//! 30–160+ FPS CPU / WASM, zero GPU):
//! 1. **Unified `BVH4`+WiVe+Woop Primary + Exact Shadow Rays** (`16×16` Morton-ordered tiles,
//!    Halton `(2,3)` 16-phase sub-pixel jitter, alpha-mask cutouts, zero shadow-map acne or `O(N_tris)` cliff).
//! 2. **Fast Real-Time PBR + Split-Sum MS-IBL + 4-Tap Half-Res GTAO** — lean GGX/Schlick + Karis
//!    representative-point area lights + L2 SH diffuse + 5-mip GGX specular + Jimenez multi-bounce AO.
//! 3. **Temporal Anti-Aliasing (TAA) + FXAA 3.11 + AMD FidelityFX CAS** — persistent `TemporalHistory`,
//!    exact world-space reprojection, Salvi (2016) 3×3 YCoCg variance-clipped history clamping,
//!    and Lottes (2011) FXAA 3.11 (0 KB LUTs).

use crate::bsdf::{fresnel_dielectric, fresnel_f82_tint, intersect_closest_alpha, SurfacePoint};
use crate::env::BakedEnv;
use crate::postfx::RenderBuffers;
use crate::sampler::{interleaved_gradient_noise, morton2d, parallel_for_chunks};
use jolteon_bvh::SceneBvh;
use jolteon_ir::{
    Camera, CameraProjection, Light, LightKind, Ray, RenderConfig, Scene, Vec2, Vec3, INV_PI,
    LOBE_ALPHA_MASK, PI,
};

const RT_RAY_TILE: usize = 32;

/// Persistent temporal state & reusable scratch buffers for Real-Time TAA across consecutive frames.
#[derive(Clone, Debug, Default)]
pub struct TemporalHistory {
    pub width: u32,
    pub height: u32,
    pub frame_index: u32,
    /// Consecutive frames with an identical camera (enables Snow's exact progressive running average).
    pub still_frames: u32,
    pub prev_cam: Option<Camera>,
    pub prev_hdr: Vec<Vec3>,
    pub prev_depth: Vec<f32>,
    /// Reusable scratch buffers to avoid per-frame multi-MB heap allocation.
    pub scratch_pos: Vec<Vec3>,
    pub scratch_z: Vec<f32>,
    pub scratch_taa: Vec<Vec3>,
    pub scratch_buf: Option<RenderBuffers>,
}

impl TemporalHistory {
    pub fn new() -> Self { Self::default() }

    pub fn reset(&mut self) {
        self.frame_index = 0;
        self.still_frames = 0;
        self.prev_cam = None;
        self.prev_hdr.clear();
        self.prev_depth.clear();
    }

    pub fn is_valid_for(&self, w: u32, h: u32) -> bool {
        self.prev_cam.is_some()
            && self.width == w
            && self.height == h
            && self.prev_hdr.len() == (w * h) as usize
            && self.prev_depth.len() == (w * h) as usize
    }
}

/// Halton (2, 3) 16-phase sub-pixel jitter in `[-0.5, 0.5]` pixels (matches Snow's Halton(2,3) sequence).
#[inline]
pub fn halton_jitter_16(frame_idx: u32) -> (f32, f32) {
    const HALTON_2_3: [(f32, f32); 16] = [
        (0.500000, 0.333333), (0.250000, 0.666667), (0.750000, 0.111111), (0.125000, 0.444444),
        (0.625000, 0.777778), (0.375000, 0.222222), (0.875000, 0.555556), (0.062500, 0.888889),
        (0.562500, 0.037037), (0.312500, 0.370370), (0.812500, 0.703704), (0.187500, 0.148148),
        (0.687500, 0.481481), (0.437500, 0.814815), (0.937500, 0.259259), (0.031250, 0.592593),
    ];
    let (jx, jy) = HALTON_2_3[(frame_idx as usize) & 15];
    (jx - 0.5, jy - 0.5)
}

#[inline(always)]
fn cameras_equal(a: &Camera, b: &Camera) -> bool {
    (a.pos - b.pos).len_sq() < 1e-10
        && (a.target - b.target).len_sq() < 1e-10
        && (a.fov_y_deg - b.fov_y_deg).abs() < 1e-5
}


/// Render a single Real-Time frame (`O(pixels * log N_tris)` unified BVH4 ray engine + GTAO + TAA).
pub fn render_realtime_frame(
    scene: &Scene,
    bvh: &SceneBvh,
    env: &BakedEnv,
    cfg: &RenderConfig,
    history: &mut TemporalHistory,
    use_taa: bool,
) -> RenderBuffers {
    let mut buf = history
        .scratch_buf
        .take()
        .unwrap_or_else(|| RenderBuffers::new_realtime(cfg.width, cfg.height, scene.lights.len()));
    render_realtime_frame_into(&mut buf, scene, bvh, env, cfg, history, use_taa);
    buf
}

/// Zero-allocation in-place Real-Time frame renderer reusing `buf` and `history` scratch buffers.
/// Uses `16×16` Morton-ordered `BVH4` primary + exact shadow rays, half-res GTAO, and Halton TAA.
pub fn render_realtime_frame_into(
    buf: &mut RenderBuffers,
    scene: &Scene,
    bvh: &SceneBvh,
    env: &BakedEnv,
    cfg: &RenderConfig,
    history: &mut TemporalHistory,
    use_taa: bool,
) {
    let w = cfg.width as usize;
    let h = cfg.height as usize;
    let n_px = w * h;
    let aspect = w as f32 / h.max(1) as f32;
    buf.reset_for_realtime(cfg.width, cfg.height, scene.lights.len());
    let (cam_r, cam_u, cam_f) = scene.camera.basis();
    let half_h = (scene.camera.fov_y_deg * 0.5 * PI / 180.0).tan();
    let half_w = half_h * aspect;

    let frame_idx = history.frame_index;
    let (jit_px_x, jit_px_y) = if use_taa { halton_jitter_16(frame_idx) } else { (0.0, 0.0) };

    history.scratch_pos.resize(n_px, Vec3::ZERO);
    history.scratch_z.resize(n_px, f32::INFINITY);

    let has_alpha_mask = scene
        .materials
        .iter()
        .any(|m| (m.pbr.flags & LOBE_ALPHA_MASK) != 0);

    let tx_cnt = (w + RT_RAY_TILE - 1) / RT_RAY_TILE;
    let ty_cnt = (h + RT_RAY_TILE - 1) / RT_RAY_TILE;
    let mut tiles: Vec<(usize, usize)> = Vec::with_capacity(tx_cnt * ty_cnt);
    for ty in 0..ty_cnt {
        for tx in 0..tx_cnt {
            tiles.push((tx, ty));
        }
    }
    tiles.sort_by_key(|&(tx, ty)| morton2d(tx as u32, ty as u32));

    use std::sync::Mutex;
    use crate::sampler::PixelPlane;
    let albedo_plane = PixelPlane::new(&mut buf.albedo);
    let alpha_plane = PixelPlane::new(&mut buf.alpha);
    let beauty_plane = PixelPlane::new(&mut buf.beauty);
    let depth_plane = PixelPlane::new(&mut buf.depth);
    let normal_plane = PixelPlane::new(&mut buf.normal);
    let obj_id_plane = PixelPlane::new(&mut buf.obj_id);
    let roughness_plane = PixelPlane::new(&mut buf.roughness);
    let wp_slice_plane = PixelPlane::new(&mut history.scratch_pos);
    let vz_slice_plane = PixelPlane::new(&mut history.scratch_z);
    let stats = Mutex::new(Vec::<(Vec<f64>, f64, u64, u64)>::new());

    let wf = w.max(1) as f32;
    let hf = h.max(1) as f32;
    let cam = &scene.camera;
    // Precompute per-light basis frames, normalized directions & radiance ONCE per frame!
    let cached_lights: Vec<RtLightPre> = scene.lights.iter().map(RtLightPre::from_light).collect();

    parallel_for_chunks(tiles.len(), |ti| {
        let (tx, ty) = tiles[ti];
        let x0 = tx * RT_RAY_TILE;
        let y0 = ty * RT_RAY_TILE;
        let x1 = (x0 + RT_RAY_TILE).min(w);
        let y1 = (y0 + RT_RAY_TILE).min(h);

        let mut tile_l = vec![0.0f64; scene.lights.len()];
        let mut tile_env = 0.0f64;
        let mut sh_hits = 0u64;
        let mut sh_tests = 0u64;

        for py in y0..y1 {
            // SAFETY: Tile bounds assign disjoint row segments to workers until this pass joins.
            let start = py * w + x0;
            let len = x1 - x0;
            let albedo = unsafe { albedo_plane.span(start, len) };
            let alpha = unsafe { alpha_plane.span(start, len) };
            let beauty = unsafe { beauty_plane.span(start, len) };
            let depth = unsafe { depth_plane.span(start, len) };
            let normal = unsafe { normal_plane.span(start, len) };
            let obj_id = unsafe { obj_id_plane.span(start, len) };
            let roughness = unsafe { roughness_plane.span(start, len) };
            let wp_slice = unsafe { wp_slice_plane.span(start, len) };
            let vz_slice = unsafe { vz_slice_plane.span(start, len) };
            let sy = (py as f32 + 0.5 + jit_px_y) / hf;
            let ndc_y = 1.0 - 2.0 * sy + 2.0 * cam.shift_y;
            for px in x0..x1 {
                let column = px - x0;
                let sx = (px as f32 + 0.5 + jit_px_x) / wf;
                let ndc_x = 2.0 * sx - 1.0 + 2.0 * cam.shift_x;

                let ray = match cam.projection {
                    CameraProjection::Perspective => {
                        let dir = (cam_f + cam_r * (ndc_x * half_w) + cam_u * (ndc_y * half_h)).normalize();
                        Ray::new(cam.pos, dir, cam.z_near, cam.z_far)
                    }
                    CameraProjection::Orthographic { ortho_scale } => {
                        let hw = ortho_scale * 0.5;
                        let hh = hw / aspect.max(0.01);
                        let origin = cam.pos + cam_r * (ndc_x * hw) + cam_u * (ndc_y * hh);
                        Ray::new(origin, cam_f, cam.z_near, cam.z_far)
                    }
                };

                let Some(hit) = intersect_closest_alpha(scene, bvh, &ray, has_alpha_mask) else {
                    let bg = env.eval_dir(ray.dir);
                    beauty[column] = bg;
                    obj_id[column] = 0;
                    depth[column] = f32::INFINITY;
                    vz_slice[column] = f32::INFINITY;
                    alpha[column] = if cfg.transparent_bg { 0.0 } else { 1.0 };
                    tile_env += bg.luminance() as f64;
                    continue;
                };

                let tri = &bvh.tris[hit.tri_idx as usize];
                let pos = ray.at(hit.t);
                let mat = &scene.materials[tri.mat_idx as usize];
                let (interp_n, uv, tan) = if mat.textures.normal.is_some() {
                    tri.interp_shading(scene, hit.u, hit.v)
                } else {
                    let (n, uv) = tri.interp_normal_uv(scene, hit.u, hit.v);
                    (n, uv, [1.0, 0.0, 0.0, 1.0])
                };
                let geom_n = tri.geom_normal();
                let front = ray.dir.dot(geom_n) <= 0.0;
                let mut sp = SurfacePoint::resolve_realtime(mat, &scene.textures, pos, geom_n, interp_n, tan, uv, front);
                let wo = (-ray.dir).normalize();
                let nov_raw = sp.shading_n.dot(wo);
                if nov_raw < 0.05 {
                    let target = (sp.geom_n + wo * 0.2).normalize();
                    let t = ((0.05 - nov_raw) / (target.dot(wo) - nov_raw).max(0.05)).clamp(0.0, 1.0);
                    sp.shading_n = sp.shading_n.lerp(target, t).normalize();
                }
                let z_dist = (pos - cam.pos).dot(cam_f).max(1e-4);

                wp_slice[column] = pos;
                vz_slice[column] = z_dist;
                depth[column] = z_dist;
                normal[column] = sp.shading_n;
                albedo[column] = sp.base_color;
                roughness[column] = sp.roughness;
                obj_id[column] = scene.objects[tri.obj_idx as usize].id;

                // Direct lighting: exact BVH shadow ray (key light) + Precomputed Real-Time PBR
                let shadow_origin = pos + sp.geom_n * 2e-4;
                let mut direct = sp.emission;
                let mut unocc_lum = 0.0f32;
                let mut occ_lum = 0.0f32;
                for (li, light) in cached_lights.iter().enumerate() {
                    let c_unocc = eval_rt_light_pre(&sp, light, wo);
                    let u_lum = c_unocc.luminance();
                    if u_lum <= 1e-5 { continue; }
                    let vis = if li == 0 {
                        let (l_dir, l_dist) = match light.kind {
                            LightKind::Sun { .. } => (light.neg_dir, 1e6),
                            _ => {
                                let to_l = light.pos - pos;
                                let d = to_l.len().max(1e-4);
                                (to_l * (1.0 / d), d)
                            }
                        };
                        sh_tests += 1;
                        if bvh.intersect_occluded(&Ray::new(shadow_origin, l_dir, 1e-4, l_dist - 1e-4)) {
                            sh_hits += 1;
                            0.0
                        } else {
                            1.0
                        }
                    } else {
                        1.0
                    };
                    let c = c_unocc * vis;
                    direct += c;
                    unocc_lum += u_lum;
                    occ_lum += u_lum * vis;
                    tile_l[li] += (u_lum * vis) as f64;
                }

                // Fast Split-Sum MS-IBL + cached L2 SH + baked Hullyeah AO (analytical Karis Ess: 0 LUT init!)
                let nov = sp.shading_n.dot(wo).clamp(0.01, 1.0);
                let r_dir = (-wo).reflect(sp.shading_n);
                let ess = (1.0 - 0.5 * sp.roughness * (1.0 - nov)).clamp(0.15, 1.0);
                let f_ms = (1.0 / ess - 1.0).min(3.0);
                let om = 1.0 - nov;
                let om5 = om * om * om * om * om;
                let f0_d = ((sp.ior - 1.0) / (sp.ior + 1.0)).powi(2) * sp.specular_weight;
                let f_diel = f0_d + (1.0 - f0_d) * om5;
                let f_spec = if sp.metalness > 1e-3 {
                    fresnel_f82_tint(nov, sp.base_color, sp.specular_color) * sp.metalness
                        + Vec3::splat(f_diel) * (1.0 - sp.metalness)
                } else {
                    Vec3::splat(f_diel)
                };
                let irrad_n = env.eval_irradiance_sh(sp.shading_n);
                let spec_env = if sp.roughness >= 0.85 {
                    irrad_n * INV_PI
                } else {
                    env.eval_specular_ibl_fast(r_dir, sp.roughness)
                };
                let spec_ibl = spec_env * f_spec * (ess + f_ms * 0.5);
                let kd = (Vec3::ONE - f_spec) * (1.0 - sp.metalness) * (1.0 - sp.transmission_weight);
                let diff_ibl = irrad_n * sp.base_color * kd * INV_PI;
                let sheen_ibl = if sp.fuzz_weight > 1e-3 {
                    let rim = om * om * om;
                    irrad_n * sp.fuzz_color * (sp.fuzz_weight * (0.28 + 0.72 * rim) * INV_PI)
                } else { Vec3::ZERO };
                let trans_ibl = if sp.transmission_weight > 1e-3 {
                    let eta = 1.0 / sp.ior.max(1.01);
                    let cosi = sp.shading_n.dot(wo).clamp(0.0, 1.0);
                    let k = (1.0 - eta * eta * (1.0 - cosi * cosi)).max(0.0);
                    let refr_dir = (ray.dir * eta + sp.shading_n * (eta * cosi - k.sqrt())).normalize();
                    let f_glass = fresnel_dielectric(nov, 1.0, sp.ior);
                    env.eval_specular_ibl_fast(refr_dir, (sp.roughness * 0.5).max(0.01))
                        * sp.transmission_color
                        * sp.transmission_weight
                        * (1.0 - f_glass)
                        * (1.0 - sp.metalness)
                } else { Vec3::ZERO };
                let ibl = (diff_ibl + spec_ibl + sheen_ibl + trans_ibl) * sp.baked_ao;
                tile_env += ibl.luminance() as f64;

                if tri.is_shadow_catcher(scene) {
                    let ratio = if unocc_lum > 1e-5 { (occ_lum / unocc_lum).clamp(0.0, 1.0) } else { 1.0 };
                    let bg = env.eval_dir(ray.dir);
                    if cfg.transparent_bg {
                        beauty[column] = Vec3::ZERO;
                        alpha[column] = 1.0 - ratio;
                    } else {
                        beauty[column] = bg * ratio;
                    }
                } else {
                    beauty[column] = direct + ibl;
                }
            }
        }
        stats.lock().unwrap().push((tile_l, tile_env, sh_hits, sh_tests));
    });

    for (rl, re, sh, st) in stats.into_inner().unwrap() {
        for (a, b) in buf.light_energy.iter_mut().zip(rl) { *a += b as f32; }
        buf.env_energy += re as f32;
        buf.shadow_hits += sh;
        buf.shadow_tests += st;
    }

    // Pass 2: Ultra-Fast Quarter-Res 4-Tap Horizon GTAO + Jimenez Multi-Bounce AO + Lagarde Specular AO
    if cfg.ssilvb_enabled && w >= 16 && h >= 16 {
        apply_fast_gtao_quarter(buf, &history.scratch_pos, &history.scratch_z, scene.camera.pos, w, h, frame_idx);
    }

    // Pass 3: Snow-grade Real-Time TAA (4-tap depth-validated + negative-lobe Catmull-Rom + YCoCg + still avg)
    if use_taa {
        let is_still = history
            .prev_cam
            .as_ref()
            .map(|pc| cameras_equal(&scene.camera, pc))
            .unwrap_or(false);
        if is_still {
            history.still_frames = history.still_frames.saturating_add(1);
        } else {
            history.still_frames = 0;
        }
        if history.is_valid_for(cfg.width, cfg.height) {
            apply_taa_resolve(buf, history, aspect, is_still);
        }
        history.width = cfg.width;
        history.height = cfg.height;
        history.frame_index = history.frame_index.wrapping_add(1);
        history.prev_cam = Some(scene.camera);
        history.prev_hdr.resize(n_px, Vec3::ZERO);
        history.prev_hdr.copy_from_slice(&buf.beauty);
        history.prev_depth.resize(n_px, f32::INFINITY);
        history.prev_depth.copy_from_slice(&history.scratch_z);
    }
}

/// Precomputed per-frame light basis & radiance so per-pixel shading skips `area_frame()` / `cos()` / `normalize()`.
#[derive(Clone, Copy)]
struct RtLightPre {
    kind: LightKind,
    pos: Vec3,
    neg_dir: Vec3,
    radiance: Vec3,
    lr: Vec3,
    lu: Vec3,
    ln: Vec3,
    cos_outer: f32,
    inv_cos_range: f32,
}

impl RtLightPre {
    fn from_light(l: &Light) -> Self {
        let dir_n = l.dir.normalize();
        let (lr, lu, ln) = l.area_frame();
        let (rad, cos_outer, inv_cos_range) = match l.kind {
            LightKind::Sun { .. } => (l.color * l.power, 0.0, 1.0),
            LightKind::Spot { outer_angle_rad, blend, .. } => {
                let co = (outer_angle_rad * 0.5).cos();
                let ci = (outer_angle_rad * 0.5 * (1.0 - blend.clamp(0.0, 0.99))).cos();
                (l.radiance(), co, 1.0 / (ci - co).max(1e-4))
            }
            _ => (l.radiance(), 0.0, 1.0),
        };
        Self { kind: l.kind, pos: l.pos, neg_dir: -dir_n, radiance: rad, lr, lu, ln, cos_outer, inv_cos_range }
    }
}

/// Fast Real-Time PBR direct light evaluator (lean GGX + Karis representative point; zero per-pixel trig/area_frame).
#[inline]
fn eval_rt_light_pre(sp: &SurfacePoint, light: &RtLightPre, wo: Vec3) -> Vec3 {
    let (wi, rad, light_ang_r, solid_scale) = match light.kind {
        LightKind::Sun { .. } => (light.neg_dir, light.radiance, 0.02, 1.0),
        LightKind::Point { radius } => {
            let to_l = light.pos - sp.pos;
            let d2 = to_l.len_sq().max(1e-4);
            let inv_d = 1.0 / d2.sqrt();
            (to_l * inv_d, light.radiance * (inv_d * inv_d), (radius * inv_d).clamp(0.02, 0.6), 1.0)
        }
        LightKind::Spot { radius, .. } => {
            let to_l = light.pos - sp.pos;
            let d2 = to_l.len_sq().max(1e-4);
            let inv_d = 1.0 / d2.sqrt();
            let wi = to_l * inv_d;
            let cs = wi.dot(light.neg_dir);
            let att = ((cs - light.cos_outer) * light.inv_cos_range).clamp(0.0, 1.0);
            if att <= 0.0 { return Vec3::ZERO; }
            (wi, light.radiance * (inv_d * inv_d * att * att), (radius * inv_d).clamp(0.02, 0.6), 1.0)
        }
        LightKind::AreaRect { size_x, size_y, .. } => {
            let to_c = light.pos - sp.pos;
            let d2 = to_c.len_sq().max(1e-4);
            let inv_d = 1.0 / d2.sqrt();
            let cos_l = (-to_c * inv_d).dot(light.ln);
            if cos_l <= 0.0 { return Vec3::ZERO; }
            let area = size_x * size_y;
            let solid = (area * cos_l / (d2 + area * 0.25)).min(2.0 * PI);
            // Fast representative point clamped to area rectangle
            let r_dir = (-wo).reflect(sp.shading_n);
            let denom = r_dir.dot(light.ln);
            let rep = if denom.abs() > 1e-4 {
                let t = to_c.dot(light.ln) / denom;
                let rel = sp.pos + r_dir * t.max(0.0) - light.pos;
                light.pos + light.lr * rel.dot(light.lr).clamp(-size_x * 0.5, size_x * 0.5)
                    + light.lu * rel.dot(light.lu).clamp(-size_y * 0.5, size_y * 0.5)
            } else { light.pos };
            let wi = (rep - sp.pos).normalize();
            let ang_r = (0.35 * (size_x + size_y) * inv_d).clamp(0.04, 0.75);
            (wi, light.radiance, ang_r, solid)
        }
        LightKind::AreaDisk { radius, .. } => {
            let to_c = light.pos - sp.pos;
            let d2 = to_c.len_sq().max(1e-4);
            let inv_d = 1.0 / d2.sqrt();
            let wi = to_c * inv_d;
            let cos_l = (-wi).dot(light.ln);
            if cos_l <= 0.0 { return Vec3::ZERO; }
            let solid = (PI * radius * radius * cos_l / (d2 + radius * radius)).min(2.0 * PI);
            (wi, light.radiance, (radius * inv_d).clamp(0.04, 0.75), solid)
        }
    };

    let ndl = sp.shading_n.dot(wi);
    if ndl <= 0.0 { return Vec3::ZERO; }
    let nov = sp.shading_n.dot(wo).clamp(0.01, 1.0);
    let h = (wo + wi).normalize();
    let ndh = sp.shading_n.dot(h).max(0.0);
    let voh = wo.dot(h).clamp(0.0, 1.0);

    // Lean isotropic GGX D * Vis + Karis area-light roughness broadening
    let a0 = (sp.roughness * sp.roughness).max(0.004);
    let a = (a0 + light_ang_r * 0.45).clamp(0.04, 1.0);
    let a2 = a * a;
    let d_den = ndh * ndh * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / (PI * d_den * d_den).max(1e-7);
    let vis = 0.5 / (ndl * (nov * (1.0 - a) + a) + nov * (ndl * (1.0 - a) + a)).max(1e-5);
    let f0 = Vec3::splat(((sp.ior - 1.0) / (sp.ior + 1.0)).powi(2) * sp.specular_weight).lerp(sp.base_color, sp.metalness);
    let om = 1.0 - voh;
    let om5 = om * om * om * om * om;
    let fres = f0 + (Vec3::ONE - f0) * om5;
    let norm = (a0 / a).clamp(0.08, 1.0);
    let spec = (fres * (d_ggx * vis * norm.sqrt())).min(Vec3::splat(1.4));

    // Optional cheap clearcoat highlight
    let coat = if sp.coat_weight > 1e-3 {
        let ca = (sp.coat_roughness * sp.coat_roughness + light_ang_r * 0.35).clamp(0.03, 1.0);
        let ca2 = ca * ca;
        let cd = ndh * ndh * (ca2 - 1.0) + 1.0;
        let dc = ca2 / (PI * cd * cd).max(1e-7);
        let fc = 0.04 + 0.96 * om5;
        Vec3::splat((sp.coat_weight * fc * dc * vis * 0.4).min(1.0))
    } else { Vec3::ZERO };

    // Optional cheap Charlie grazing sheen (KHR_materials_sheen velvet/cloth, zero powf!)
    let sheen = if sp.fuzz_weight > 1e-3 {
        let sin_h = (1.0 - ndh * ndh).max(0.0).sqrt();
        let rim = (1.0 - nov) * (1.0 - nov);
        sp.fuzz_color * (sp.fuzz_weight * (0.35 + 0.65 * rim) * sin_h * INV_PI * 0.85)
    } else { Vec3::ZERO };

    let diff = sp.base_color * ((1.0 - sp.metalness) * (1.0 - sp.transmission_weight) * INV_PI);
    (diff + spec + coat + sheen) * rad * (ndl * solid_scale)
}


/// Jimenez (SIGGRAPH 2016) multi-bounce colored AO (from Snow `ao_gi_denoise.wgsl`).
#[inline(always)]
fn multi_bounce_ao(ao: f32, albedo: Vec3) -> Vec3 {
    let a = albedo * 2.0404 - Vec3::splat(0.3324);
    let b = albedo * -4.7951 + Vec3::splat(0.6417);
    let c = albedo * 2.7552 + Vec3::splat(0.6903);
    (Vec3::splat(ao) * (c + Vec3::splat(ao) * (b + Vec3::splat(ao) * a))).clamp(0.25, 1.0)
}

/// Fast Lagarde & de Rousiers (2014) specular micro-occlusion approximation (zero exp2/powf).
#[inline(always)]
fn compute_specular_ao(nv: f32, ao: f32, roughness: f32) -> f32 {
    let base = (nv + ao).min(1.0);
    let sq = base * base;
    let s = sq + (base - sq) * roughness;
    (s - 1.0 + ao).clamp(0.25, 1.0)
}

/// Ultra-fast half-res 4-tap Horizon GTAO + Jimenez multiBounceAO + Lagarde Specular AO (computed at half-res!).
fn apply_fast_gtao_quarter(
    buf: &mut RenderBuffers,
    world_pos: &[Vec3],
    view_z: &[f32],
    cam_pos: Vec3,
    w: usize,
    h: usize,
    frame_idx: u32,
) {
    let hw = (w / 2).max(1);
    let hh = (h / 2).max(1);
    let mut ao_half = vec![Vec3::ONE; hw * hh];
    let ao_ptr = ao_half.as_mut_ptr() as usize;
    let obj_id = &buf.obj_id;
    let normal = &buf.normal;
    let albedo = &buf.albedo;
    let roughness = &buf.roughness;

    parallel_for_chunks(hh, |hy| {
        let fy = (hy * 2).min(h - 1);
        let row = unsafe { std::slice::from_raw_parts_mut((ao_ptr as *mut Vec3).add(hy * hw), hw) };
        for hx in 0..hw {
            let fx = (hx * 2).min(w - 1);
            let idx = fy * w + fx;
            if obj_id[idx] == 0 { continue; }
            let p = world_pos[idx];
            let n = normal[idx];
            let z = view_z[idx];
            let rad = ((w as f32 * 0.035) / z.max(0.5)).clamp(3.0, 18.0);
            let ang = (interleaved_gradient_noise(hx as u32, hy as u32) + (frame_idx as f32) * 0.618_034) * PI;
            let (sa, ca) = ang.sin_cos();
            let mut occ = 0.0f32;
            for &(dx, dy) in &[(ca, sa), (-ca, -sa), (-sa, ca), (sa, -ca)] {
                let sx = (fx as f32 + dx * rad) as i32;
                let sy = (fy as f32 + dy * rad) as i32;
                if sx >= 0 && sx < w as i32 && sy >= 0 && sy < h as i32 {
                    let si = sy as usize * w + sx as usize;
                    if obj_id[si] != 0 {
                        let d = world_pos[si] - p;
                        let d2 = d.len_sq();
                        if d2 > 1e-6 && d2 < (z * 0.45).powi(2) {
                            let h_cos = (d.dot(n) / d2.sqrt()).clamp(0.0, 1.0);
                            occ += h_cos * h_cos;
                        }
                    }
                }
            }
            let ao = (1.0 - occ * 0.24).clamp(0.30, 1.0);
            let mb = multi_bounce_ao(ao, albedo[idx]);
            let nv = n.dot((cam_pos - p).normalize()).clamp(0.05, 1.0);
            let r = roughness[idx].clamp(0.05, 1.0);
            let s_ao = compute_specular_ao(nv, ao, r);
            row[hx] = mb.lerp(Vec3::splat(s_ao), (1.0 - r).clamp(0.0, 0.7));
        }
    });

    // Apply quarter-res AO directly in-place (0.15ms sequential, avoiding a redundant thread-scope barrier)
    for y in 0..h {
        let hy = (y / 2).min(hh - 1);
        let brow = &mut buf.beauty[y * w..(y + 1) * w];
        let orow = &buf.obj_id[y * w..(y + 1) * w];
        let arow = &ao_half[hy * hw..(hy + 1) * hw];
        for x in 0..w {
            if orow[x] != 0 {
                brow[x] *= arow[(x >> 1).min(hw - 1)];
            }
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 3. Snow-Grade Temporal Anti-Aliasing (5-Tap Catmull-Rom + Per-Tap Depth + YCoCg + Still Avg)
// ─────────────────────────────────────────────────────────────────────────────

#[inline(always)]
fn rgb_to_ycocg(c: Vec3) -> Vec3 {
    Vec3::new(
        0.25 * c.x + 0.5 * c.y + 0.25 * c.z,
        0.5 * c.x - 0.5 * c.z,
        -0.25 * c.x + 0.5 * c.y - 0.25 * c.z,
    )
}

#[inline(always)]
fn ycocg_to_rgb(ycc: Vec3) -> Vec3 {
    let tmp = ycc.x - ycc.z;
    Vec3::new(tmp + ycc.y, ycc.x + ycc.z, tmp - ycc.y).max(Vec3::ZERO)
}

/// Fast CPU Catmull-Rom-inspired negative-lobe history sharpen (reuses depth-validated bilinear center + 4 cardinal taps).
#[inline]
fn sharpen_history_catmull(buf: &[Vec3], w: usize, h: usize, cx: usize, cy: usize, center: Vec3) -> Vec3 {
    let xm = cx.saturating_sub(1);
    let xp = (cx + 1).min(w - 1);
    let ym = cy.saturating_sub(1);
    let yp = (cy + 1).min(h - 1);
    let n = buf[ym * w + cx];
    let s = buf[yp * w + cx];
    let wl = buf[cy * w + xm];
    let e = buf[cy * w + xp];
    let avg = (n + s + wl + e) * 0.25;
    let mn = center.min(n.min(s)).min(wl.min(e));
    let mx = center.max(n.max(s)).max(wl.max(e));
    (center + (center - avg) * 0.35).max(mn).min(mx).max(Vec3::ZERO)
}

fn apply_taa_resolve(
    buf: &mut RenderBuffers,
    history: &mut TemporalHistory,
    aspect: f32,
    is_still: bool,
) {
    let Some(prev_cam) = history.prev_cam else { return };
    let w = buf.width as usize;
    let h = buf.height as usize;
    history.scratch_taa.resize(w * h, Vec3::ZERO);
    history.scratch_taa.copy_from_slice(&buf.beauty);
    let cur = history.scratch_taa.as_slice();
    let world_pos = history.scratch_pos.as_slice();
    let view_z = history.scratch_z.as_slice();
    let prev_hdr = history.prev_hdr.as_slice();
    let prev_depth = history.prev_depth.as_slice();
    let still_n = history.still_frames;
    let frame_idx = history.frame_index;
    let out_ptr = buf.beauty.as_mut_ptr() as usize;
    let obj_id = &buf.obj_id;

    parallel_for_chunks(h, |y| {
        let out_row = unsafe { std::slice::from_raw_parts_mut((out_ptr as *mut Vec3).add(y * w), w) };
        for x in 0..w {
            let idx = y * w + x;
            let c_cur = cur[idx];

            // Snow `taa.comp`: exact progressive running average when camera is stationary!
            if is_still {
                let prev_c = prev_hdr[idx];
                let alpha = 1.0 / ((still_n + 1).min(16) as f32);
                let w_cur = alpha / (1.0 + c_cur.luminance());
                let w_hist = (1.0 - alpha) / (1.0 + prev_c.luminance());
                out_row[x] = (c_cur * w_cur + prev_c * w_hist) / (w_cur + w_hist).max(1e-6);
                continue;
            }

            let (pu, pv, pz_expected) = if obj_id[idx] != 0 {
                match prev_cam.project_point(world_pos[idx], aspect) {
                    Some(v) => v,
                    None => continue,
                }
            } else {
                // Skip pure background sky pixels (not adjacent to any geometry silhouette)
                let near_geo = (x > 0 && obj_id[idx - 1] != 0)
                    || (x + 1 < w && obj_id[idx + 1] != 0)
                    || (y > 0 && obj_id[idx - w] != 0)
                    || (y + 1 < h && obj_id[idx + w] != 0);
                if !near_geo {
                    continue;
                }
                ((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32, f32::INFINITY)
            };

            if pu < 0.0 || pu >= 1.0 || pv < 0.0 || pv >= 1.0 {
                continue;
            }

            // Snow `ao_gi_denoise.wgsl` lines 204-235: per-tap depth-validated bilinear history gather!
            let fx = pu * w as f32 - 0.5;
            let fy = pv * h as f32 - 0.5;
            let x0 = (fx.floor() as i32).clamp(0, w as i32 - 1) as usize;
            let y0 = (fy.floor() as i32).clamp(0, h as i32 - 1) as usize;
            let tx = (fx - fx.floor()).clamp(0.0, 1.0);
            let ty = (fy - fy.floor()).clamp(0.0, 1.0);

            let c_hist = if obj_id[idx] != 0 {
                let depth_tol = 0.025 * pz_expected + 0.06;
                let mut acc = Vec3::ZERO;
                let mut w_sum = 0.0f32;
                let mut valid_taps = 0u32;
                for dy in 0..=1usize {
                    let sy = (y0 + dy).min(h - 1);
                    let wy = if dy == 0 { 1.0 - ty } else { ty };
                    for dx in 0..=1usize {
                        let sx = (x0 + dx).min(w - 1);
                        let wx = if dx == 0 { 1.0 - tx } else { tx };
                        let pd = prev_depth[sy * w + sx];
                        if pd.is_finite() && (pd - pz_expected).abs() <= depth_tol {
                            let bw = wx * wy;
                            acc += prev_hdr[sy * w + sx] * bw;
                            w_sum += bw;
                            valid_taps += 1;
                        }
                    }
                }
                if w_sum <= 0.05 {
                    continue; // Immediate disocclusion rejection
                }
                let center = acc / w_sum;
                if valid_taps == 4 {
                    sharpen_history_catmull(prev_hdr, w, h, x0, y0, center)
                } else {
                    center
                }
            } else {
                prev_hdr[y0 * w + x0]
            };

            // Salvi (2016) 3×3 YCoCg variance-clipped color box (zero ghosting!)
            let mut m1 = Vec3::ZERO;
            let mut m2 = Vec3::ZERO;
            for dy in -1i32..=1 {
                let ny = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                for dx in -1i32..=1 {
                    let nx = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
                    let ycc = rgb_to_ycocg(cur[ny * w + nx]);
                    m1 += ycc;
                    m2 += ycc * ycc;
                }
            }
            let mean = m1 * (1.0 / 9.0);
            let var = (m2 * (1.0 / 9.0) - mean * mean).max(Vec3::ZERO);
            let sigma = Vec3::new(var.x.sqrt(), var.y.sqrt(), var.z.sqrt()) * 1.25;
            let lo = mean - sigma;
            let hi = mean + sigma;

            let h_ycc = rgb_to_ycocg(c_hist);
            let h_clamped = Vec3::new(
                h_ycc.x.clamp(lo.x, hi.x),
                h_ycc.y.clamp(lo.y, hi.y),
                h_ycc.z.clamp(lo.z, hi.z),
            );
            let c_hist_clean = ycocg_to_rgb(h_clamped);

            let alpha = (1.0 / ((frame_idx + 1).min(8) as f32)).max(0.14);
            let w_cur = alpha / (1.0 + c_cur.luminance());
            let w_hist = (1.0 - alpha) / (1.0 + c_hist_clean.luminance());
            let _ = view_z;
            out_row[x] = (c_cur * w_cur + c_hist_clean * w_hist) / (w_cur + w_hist).max(1e-6);
        }
    });
}

// ─────────────────────────────────────────────────────────────────────────────
// 5. Contrast-Adaptive Sharpening (AMD FidelityFX CAS, Snow `sharpen.comp`) & Upscaler
// ─────────────────────────────────────────────────────────────────────────────

/// AMD FidelityFX Contrast-Adaptive Sharpening on post-TAA/FXAA RGBA8 (single-luma weight, ~0.4 ms @ 512²).
pub fn apply_cas_rgba8(rgba: &mut [u8], width: u32, height: u32, strength: f32) {
    let s = strength.clamp(0.0, 1.0);
    if s <= 1e-3 { return; }
    let w = width as usize;
    let h = height as usize;
    if w < 4 || h < 4 || rgba.len() < w * h * 4 { return; }

    let src = rgba.to_vec();
    let dst_ptr = rgba.as_mut_ptr() as usize;
    let peak = -(1.0 / (8.0 - 3.0 * s));

    parallel_for_chunks(h - 2, |row_i| {
        let y = row_i + 1;
        let dst_row = unsafe { std::slice::from_raw_parts_mut((dst_ptr as *mut u8).add(y * w * 4), w * 4) };
        for x in 1..(w - 1) {
            let ic = (y * w + x) * 4;
            let in_ = ((y - 1) * w + x) * 4;
            let is_ = ((y + 1) * w + x) * 4;
            let iw = (y * w + (x - 1)) * 4;
            let ie = (y * w + (x + 1)) * 4;
            // Compute CAS amplification once on green/luma channel (matches AMD FidelityFX CAS fast path)
            let gc = src[ic + 1] as f32 * (1.0 / 255.0);
            let gn = src[in_ + 1] as f32 * (1.0 / 255.0);
            let gs = src[is_ + 1] as f32 * (1.0 / 255.0);
            let gw = src[iw + 1] as f32 * (1.0 / 255.0);
            let ge = src[ie + 1] as f32 * (1.0 / 255.0);
            let mn = gc.min(gn.min(gs)).min(gw.min(ge));
            let mx = gc.max(gn.max(gs)).max(gw.max(ge));
            let amp = (mn.min(1.0 - mx) / mx.max(1e-4)).clamp(0.0, 1.0).sqrt();
            let w_tap = amp * peak;
            let inv_norm = 1.0 / (1.0 + 4.0 * w_tap);
            for ch in 0..3 {
                let c = src[ic + ch] as f32;
                let sum = src[in_ + ch] as f32 + src[is_ + ch] as f32 + src[iw + ch] as f32 + src[ie + ch] as f32;
                let sharp = (c + sum * w_tap) * inv_norm;
                dst_row[x * 4 + ch] = sharp.clamp(0.0, 255.0) as u8;
            }
            dst_row[x * 4 + 3] = src[ic + 3];
        }
    });
}

/// Fast parallel bilinear upscale for Schuiten `rt_render_scale < 1.0` (followed by CAS sharpening).
pub fn upscale_rgba8(src: &[u8], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<u8> {
    if sw == dw && sh == dh { return src.to_vec(); }
    let (sw_u, sh_u, dw_u, dh_u) = (sw as usize, sh as usize, dw as usize, dh as usize);
    let mut out = vec![0u8; dw_u * dh_u * 4];
    let out_ptr = out.as_mut_ptr() as usize;
    let sx_scale = sw_u as f32 / dw_u.max(1) as f32;
    let sy_scale = sh_u as f32 / dh_u.max(1) as f32;

    parallel_for_chunks(dh_u, |y| {
        let fy = (y as f32 + 0.5) * sy_scale - 0.5;
        let y0 = (fy.floor() as i32).clamp(0, sh_u as i32 - 1) as usize;
        let y1 = (y0 + 1).min(sh_u - 1);
        let ty = (fy - fy.floor()).clamp(0.0, 1.0);
        let row = unsafe { std::slice::from_raw_parts_mut((out_ptr as *mut u8).add(y * dw_u * 4), dw_u * 4) };
        for x in 0..dw_u {
            let fx = (x as f32 + 0.5) * sx_scale - 0.5;
            let x0 = (fx.floor() as i32).clamp(0, sw_u as i32 - 1) as usize;
            let x1 = (x0 + 1).min(sw_u - 1);
            let tx = (fx - fx.floor()).clamp(0.0, 1.0);
            let o00 = (y0 * sw_u + x0) * 4;
            let o10 = (y0 * sw_u + x1) * 4;
            let o01 = (y1 * sw_u + x0) * 4;
            let o11 = (y1 * sw_u + x1) * 4;
            for c in 0..4 {
                let a = src[o00 + c] as f32 * (1.0 - tx) + src[o10 + c] as f32 * tx;
                let b = src[o01 + c] as f32 * (1.0 - tx) + src[o11 + c] as f32 * tx;
                row[x * 4 + c] = (a * (1.0 - ty) + b * ty + 0.5).clamp(0.0, 255.0) as u8;
            }
        }
    });
    out
}

// ─────────────────────────────────────────────────────────────────────────────
// 4. FXAA 3.11 (Timothy Lottes 2011, 0 KB LUTs, Parallel Row Pass)
// ─────────────────────────────────────────────────────────────────────────────

/// Fast single-pass FXAA 3.11 on post-tonemapped display RGBA8 buffer (~1 ms @ 512²).
pub fn apply_fxaa_rgba8(rgba: &mut [u8], width: u32, height: u32) {
    let w = width as usize;
    let h = height as usize;
    if w < 4 || h < 4 || rgba.len() < w * h * 4 { return; }

    let src = rgba.to_vec();
    let dst_ptr = rgba.as_mut_ptr() as usize;

    let luma_at = |x: usize, y: usize| -> f32 {
        let o = (y * w + x) * 4;
        (0.299 * src[o] as f32 + 0.587 * src[o + 1] as f32 + 0.114 * src[o + 2] as f32) * (1.0 / 255.0)
    };
    let sample_bilin = |fx: f32, fy: f32| -> [u8; 4] {
        let x0 = (fx.floor() as i32).clamp(0, w as i32 - 1) as usize;
        let y0 = (fy.floor() as i32).clamp(0, h as i32 - 1) as usize;
        let x1 = (x0 + 1).min(w - 1);
        let y1 = (y0 + 1).min(h - 1);
        let tx = (fx - fx.floor()).clamp(0.0, 1.0);
        let ty = (fy - fy.floor()).clamp(0.0, 1.0);
        let o00 = (y0 * w + x0) * 4;
        let o10 = (y0 * w + x1) * 4;
        let o01 = (y1 * w + x0) * 4;
        let o11 = (y1 * w + x1) * 4;
        let mut out = [0u8; 4];
        for c in 0..4 {
            let a = src[o00 + c] as f32 * (1.0 - tx) + src[o10 + c] as f32 * tx;
            let b = src[o01 + c] as f32 * (1.0 - tx) + src[o11 + c] as f32 * tx;
            out[c] = (a * (1.0 - ty) + b * ty + 0.5).clamp(0.0, 255.0) as u8;
        }
        out
    };

    const EDGE_THRESHOLD_MIN: f32 = 0.0312;
    const EDGE_THRESHOLD: f32 = 0.125;
    const SUBPIX_QUALITY: f32 = 0.75;

    parallel_for_chunks(h - 2, |row_i| {
        let y = row_i + 1;
        let dst_row = unsafe { std::slice::from_raw_parts_mut((dst_ptr as *mut u8).add(y * w * 4), w * 4) };
        for x in 1..(w - 1) {
            let lm = luma_at(x, y);
            let ln = luma_at(x, y - 1);
            let ls = luma_at(x, y + 1);
            let lw = luma_at(x - 1, y);
            let le = luma_at(x + 1, y);

            let l_min = lm.min(ln.min(ls)).min(lw.min(le));
            let l_max = lm.max(ln.max(ls)).max(lw.max(le));
            let range = l_max - l_min;
            if range < EDGE_THRESHOLD_MIN.max(l_max * EDGE_THRESHOLD) {
                continue;
            }

            let lnw = luma_at(x - 1, y - 1);
            let lne = luma_at(x + 1, y - 1);
            let lsw = luma_at(x - 1, y + 1);
            let lse = luma_at(x + 1, y + 1);

            let edge_h = (lnw - 2.0 * ln + lne).abs()
                + 2.0 * (lw - 2.0 * lm + le).abs()
                + (lsw - 2.0 * ls + lse).abs();
            let edge_v = (lnw - 2.0 * lw + lsw).abs()
                + 2.0 * (ln - 2.0 * lm + ls).abs()
                + (lne - 2.0 * le + lse).abs();
            let is_horiz = edge_h >= edge_v;

            let (l1, l2) = if is_horiz { (ln, ls) } else { (lw, le) };
            let g1 = (l1 - lm).abs();
            let g2 = (l2 - lm).abs();
            let step_sign: f32 = if g1 >= g2 { -1.0 } else { 1.0 };

            let l_avg = (2.0 * (ln + ls + lw + le) + lnw + lne + lsw + lse) * (1.0 / 12.0);
            let subpix = ((l_avg - lm).abs() / range).clamp(0.0, 1.0);
            let subpix_s = (-2.0 * subpix + 3.0) * subpix * subpix;
            let offset = subpix_s * subpix_s * SUBPIX_QUALITY * step_sign;

            let (sx, sy) = if is_horiz {
                (x as f32, y as f32 + offset)
            } else {
                (x as f32 + offset, y as f32)
            };
            let px = sample_bilin(sx, sy);
            dst_row[x * 4..x * 4 + 4].copy_from_slice(&px);
        }
    });
}

// ============================================================================
// Stage 1 Spike B: Unified CPU BVH4 Ray-Realtime Kernel (O(pixels * log N_tris))
// ============================================================================

/// Fast physically-based shading of a single BVH hit using direct analytical lights
/// (exact BVH shadow rays) + SH diffuse / prefiltered specular IBL + optional short-range AO rays.
/// Shared by Spike A (`oracle::probe_audit`) and Spike B (`render_realtime_ray_prototype`).
pub fn shade_bvh_hit_fast(
    scene: &Scene,
    bvh: &SceneBvh,
    env: &BakedEnv,
    ray: &Ray,
    hit: jolteon_bvh::SceneHit,
    ao_rays: u32,
    ao_radius: f32,
    ao_seed: u32,
    l_energy: &mut [f64],
    e_energy: &mut f64,
    sh_hits: &mut u64,
    sh_tests: &mut u64,
) -> (Vec3, u32, Vec3, Vec3, f32) {
    let tri = &bvh.tris[hit.tri_idx as usize];
    let pos = ray.at(hit.t);
    let (interp_n, uv, tan) = tri.interp_shading(scene, hit.u, hit.v);
    let geom_n = tri.geom_normal();
    let front = ray.dir.dot(geom_n) <= 0.0;
    let mat = &scene.materials[tri.mat_idx as usize];
    let mut sp = SurfacePoint::resolve(mat, &scene.textures, pos, geom_n, interp_n, tan, uv, front);
    let wo = (-ray.dir).normalize();
    sp.clamp_view_normal(wo);

    let shadow_origin = pos + sp.geom_n * 2e-4;
    let mut color = sp.emission;

    // 1. Direct analytical lights with exact BVH shadow rays
    for (li, light) in scene.lights.iter().enumerate() {
        let (wi, dist, rad) = match light.kind {
            LightKind::Sun { .. } => ((-light.dir).normalize(), 1e6, light.color * light.power),
            LightKind::Point { .. } => {
                let to_l = light.pos - pos;
                let d2 = to_l.len_sq().max(1e-6);
                let d = d2.sqrt();
                (to_l * (1.0 / d), d, light.radiance() / d2)
            }
            LightKind::Spot { outer_angle_rad, blend, .. } => {
                let to_l = light.pos - pos;
                let d2 = to_l.len_sq().max(1e-6);
                let d = d2.sqrt();
                let wi = to_l * (1.0 / d);
                let cos_s = (-wi).dot(light.dir.normalize());
                let cos_o = (outer_angle_rad * 0.5).cos();
                let cos_i = (outer_angle_rad * 0.5 * (1.0 - blend.clamp(0.0, 0.99))).cos();
                let fall = ((cos_s - cos_o) / (cos_i - cos_o).max(1e-4)).clamp(0.0, 1.0);
                if fall <= 0.0 { continue; }
                (wi, d, (light.radiance() / d2) * (fall * fall))
            }
            LightKind::AreaRect { size_x, size_y, .. } => {
                let (_, _, ln) = light.area_frame();
                let to_l = light.pos - pos;
                let d2 = to_l.len_sq().max(1e-6);
                let d = d2.sqrt();
                let wi = to_l * (1.0 / d);
                let cos_l = (-wi).dot(ln);
                if cos_l <= 1e-4 { continue; }
                let area = (size_x * size_y).max(1e-6);
                (wi, d, light.radiance() * (area * cos_l / d2))
            }
            LightKind::AreaDisk { radius, .. } => {
                let (_, _, ln) = light.area_frame();
                let to_l = light.pos - pos;
                let d2 = to_l.len_sq().max(1e-6);
                let d = d2.sqrt();
                let wi = to_l * (1.0 / d);
                let cos_l = (-wi).dot(ln);
                if cos_l <= 1e-4 { continue; }
                let area = (PI * radius * radius).max(1e-6);
                (wi, d, light.radiance() * (area * cos_l / d2))
            }
        };
        let ndl = sp.shading_n.dot(wi);
        if ndl <= 1e-5 { continue; }
        let f = crate::bsdf::eval_bsdf(&sp, wo, wi);
        let contrib = f * rad * ndl;
        if contrib.max_elem() <= 1e-5 { continue; }
        *sh_tests += 1;
        if !bvh.intersect_occluded(&Ray::new(shadow_origin, wi, 1e-4, dist - 1e-4)) {
            color += contrib;
            if let Some(slot) = l_energy.get_mut(li) {
                *slot += contrib.luminance() as f64;
            }
        } else {
            *sh_hits += 1;
        }
    }

    // 2. Short-range BVH ambient occlusion (optional, 0..2 cosine rays)
    let mut ao = sp.baked_ao;
    if ao_rays > 0 {
        let mut vis = 0.0f32;
        for k in 0..ao_rays {
            let h1 = crate::sampler::hash_u32(ao_seed.wrapping_add(k.wrapping_mul(0x9e37_79b9)));
            let h2 = crate::sampler::hash_u32(h1 ^ 0x85eb_ca6b);
            let u = Vec2::new(
                (h1 >> 8) as f32 * (1.0 / 16_777_216.0),
                (h2 >> 8) as f32 * (1.0 / 16_777_216.0),
            );
            let d_loc = crate::sampler::sample_cosine_hemisphere(u);
            let d_w = sp.onb.to_world(d_loc);
            if !bvh.intersect_occluded(&Ray::new(shadow_origin, d_w, 1e-4, ao_radius)) {
                vis += 1.0;
            }
        }
        ao *= vis / ao_rays as f32;
    }

    // 3. SH Diffuse + Prefiltered Specular IBL (energy-conserving split-sum)
    let nov = sp.shading_n.dot(wo).clamp(0.02, 1.0);
    let r_dir = (-wo).reflect(sp.shading_n).normalize();
    let f0_d = ((sp.ior - 1.0) / (sp.ior + 1.0)).powi(2) * sp.specular_weight;
    let f0 = Vec3::splat(f0_d).lerp(sp.base_color, sp.metalness);
    let ess = crate::bsdf::ggx_ess(nov, sp.roughness);
    let ess5 = crate::bsdf::ggx_ess_f5(nov, sp.roughness);
    let f_ibl = f0 * ess + (Vec3::ONE - f0) * ess5;
    let spec_ibl = env.eval_specular_ibl(r_dir, sp.roughness) * f_ibl;
    let kd = (Vec3::ONE - f_ibl) * (1.0 - sp.metalness) * (1.0 - sp.transmission_weight);
    let diff_ibl = env.eval_irradiance_sh(sp.shading_n) * sp.base_color * kd * INV_PI;
    let ibl_total = (diff_ibl + spec_ibl) * (0.25 + 0.75 * ao);
    color += ibl_total;
    *e_energy += ibl_total.luminance() as f64;

    let oid = scene.objects[tri.obj_idx as usize].id;
    (color, oid, sp.base_color, sp.shading_n, sp.roughness)
}

/// Spike B entry point (unified onto `render_realtime_frame_into` to avoid duplicate codegen).
pub fn render_realtime_ray_prototype(
    scene: &Scene,
    bvh: &SceneBvh,
    env: &BakedEnv,
    cfg: &RenderConfig,
    _ao_rays: u32,
) -> RenderBuffers {
    let mut hist = TemporalHistory::new();
    render_realtime_frame(scene, bvh, env, cfg, &mut hist, false)
}
