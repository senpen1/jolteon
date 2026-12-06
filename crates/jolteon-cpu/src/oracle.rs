//! Agent-Native 9-Invariant `--strict` Mathematical Render Oracle & ~95-Token `inspect()` Summary.
//! "If a question can be answered by a number, never spend a screenshot on it."

use crate::bsdf::white_furnace_check;
use crate::postfx::RenderBuffers;
use jolteon_bvh::SceneBvh;
use jolteon_ir::{fnv1a_64, linear_to_srgb, Ray, RenderConfig, RenderEngineKind, Scene, Vec3};
use std::collections::HashMap;
use std::fmt::Write as FmtWrite;

#[derive(Clone, Debug)]
pub struct ObjectInspect {
    pub id: u32,
    pub name: String,
    pub is_hero: bool,
    pub uv_min: [f32; 2],
    pub uv_max: [f32; 2],
    pub fill_u: f32,
    pub fill_v: f32,
    pub visible_px: u32,
    pub projected_px: u32,
    pub vis_ratio: f32,
    pub border_px: u32,
    pub dom_hex: String,
    pub occluder: Option<String>,
}

#[derive(Clone, Debug)]
pub struct RenderAudit {
    pub strict_pass: bool,
    pub failures: Vec<String>,
    pub hash: u64,
    pub cam_clear_m: f32,
    pub cam_inside: bool,
    pub nan_count: u32,
    pub clip_border_px: u32,
    pub y_p05: f32,
    pub y_p50: f32,
    pub y_p95: f32,
    pub stdev: f32,
    pub black_pct: f32,
    pub blown_pct: f32,
    pub furnace_range: (f32, f32),
    pub noise_p95: f32,
    pub converged_pct: f32,
    pub objects: Vec<ObjectInspect>,
    pub light_shares: Vec<(String, f32)>,
    pub env_share: f32,
    pub shadow_cov_pct: f32,
    pub elapsed_ms: f64,
}

impl RenderAudit {
    /// Format compact ~95-token photometric & spatial `inspect()` summary.
    pub fn format_summary(&self, scene: &Scene, cfg: &RenderConfig) -> String {
        let mut s = String::with_capacity(512);
        let status = if self.strict_pass { "OK" } else { "FAIL" };
        let mode = match cfg.engine {
            RenderEngineKind::Fast => "cpu:fast".to_string(),
            RenderEngineKind::Realtime => {
                let fps = if self.elapsed_ms > 0.01 { 1000.0 / self.elapsed_ms } else { 0.0 };
                let aa = if cfg.taa_frames > 1 {
                    format!("taa={}", cfg.taa_frames)
                } else if cfg.fxaa_enabled {
                    "fxaa".to_string()
                } else {
                    "noaa".to_string()
                };
                format!("cpu:realtime {fps:.1}fps csm={} {aa}", cfg.csm_cascades)
            }
            RenderEngineKind::Path => format!("cpu:pt {}spp", cfg.spp),
        };
        let _ = writeln!(
            s,
            "{status} [{:.1}ms {mode}] {}x{} hash={:016x} strict={}",
            self.elapsed_ms,
            cfg.width,
            cfg.height,
            self.hash,
            if self.strict_pass { "PASS" } else { "FAIL" }
        );
        let c = &scene.camera;
        let _ = writeln!(
            s,
            "cam: pos=({:.2},{:.2},{:.2}) fov={:.0} clear={:.2}m clip={} nan={}",
            c.pos.x, c.pos.y, c.pos.z, c.fov_y_deg, self.cam_clear_m, self.clip_border_px, self.nan_count
        );
        let _ = writeln!(
            s,
            "photo: Y_p05={:.2} p50={:.2} p95={:.2} | black={:.1}% blown={:.1}% stdev={:.2} | noise_p95={:.3} ({:.1}% conv)",
            self.y_p05, self.y_p50, self.y_p95, self.black_pct, self.blown_pct, self.stdev,
            self.noise_p95, self.converged_pct
        );
        const MAX_SUMMARY_OBJS: usize = 8;
        const MAX_SUMMARY_LIGHTS: usize = 8;

        let write_obj_line = |s: &mut String, o: &ObjectInspect| {
            if o.visible_px == 0 {
                if let Some(ref occ) = o.occluder {
                    let _ = writeln!(s, "  {}: OCCLUDED (vis=0% behind={occ})", o.name);
                } else {
                    let _ = writeln!(s, "  {}: OFF_SCREEN (vis=0%)", o.name);
                }
            } else {
                let _ = writeln!(
                    s,
                    "  {}: uv=[{:.2}..{:.2},{:.2}..{:.2}] fill={:.0}x{:.0}% vis={:.0}% border={} dom={}",
                    o.name,
                    o.uv_min[0], o.uv_max[0], o.uv_min[1], o.uv_max[1],
                    o.fill_u * 100.0, o.fill_v * 100.0,
                    (o.vis_ratio * 100.0).min(100.0),
                    o.border_px,
                    o.dom_hex
                );
            }
        };

        let _ = writeln!(s, "objs({}):", self.objects.len());
        if self.objects.len() <= MAX_SUMMARY_OBJS {
            for o in &self.objects {
                write_obj_line(&mut s, o);
            }
        } else {
            // Keep summary compact (~250-350 tokens) even on 1,000+ object scenes:
            // surface occluded heroes first (up to 4), then top visible objects by pixel coverage.
            let mut chosen: Vec<usize> = Vec::with_capacity(MAX_SUMMARY_OBJS);
            for (i, o) in self.objects.iter().enumerate() {
                if o.is_hero && o.visible_px == 0 && o.occluder.is_some() {
                    chosen.push(i);
                    if chosen.len() >= 4 {
                        break;
                    }
                }
            }
            let mut by_vis: Vec<usize> = (0..self.objects.len())
                .filter(|i| !chosen.contains(i))
                .collect();
            by_vis.sort_by(|&a, &b| {
                self.objects[b]
                    .visible_px
                    .cmp(&self.objects[a].visible_px)
                    .then_with(|| a.cmp(&b))
            });
            for i in by_vis {
                if chosen.len() >= MAX_SUMMARY_OBJS {
                    break;
                }
                chosen.push(i);
            }
            for &i in &chosen {
                write_obj_line(&mut s, &self.objects[i]);
            }
            let mut vis_more = 0usize;
            let mut occ_more = 0usize;
            let mut off_more = 0usize;
            for (i, o) in self.objects.iter().enumerate() {
                if chosen.contains(&i) {
                    continue;
                }
                if o.visible_px > 0 {
                    vis_more += 1;
                } else if o.occluder.is_some() {
                    occ_more += 1;
                } else {
                    off_more += 1;
                }
            }
            let hidden = self.objects.len() - chosen.len();
            let _ = writeln!(
                s,
                "  ... (+{hidden} more: {vis_more} visible, {occ_more} occluded, {off_more} off_screen)"
            );
        }

        let _ = write!(s, "lights({}):", self.light_shares.len() + 1);
        if self.light_shares.len() <= MAX_SUMMARY_LIGHTS {
            for (name, pct) in &self.light_shares {
                let _ = write!(s, " {name}={:.0}%", pct * 100.0);
            }
        } else {
            let mut ranked: Vec<usize> = (0..self.light_shares.len()).collect();
            ranked.sort_by(|&a, &b| {
                self.light_shares[b]
                    .1
                    .total_cmp(&self.light_shares[a].1)
                    .then_with(|| a.cmp(&b))
            });
            for &i in ranked.iter().take(MAX_SUMMARY_LIGHTS) {
                let (ref name, pct) = self.light_shares[i];
                let _ = write!(s, " {name}={:.0}%", pct * 100.0);
            }
            let _ = write!(s, " (+{} more)", self.light_shares.len() - MAX_SUMMARY_LIGHTS);
        }
        let _ = writeln!(s, " env={:.0}% (shadow_cov={:.0}%)", self.env_share * 100.0, self.shadow_cov_pct);
        if !self.failures.is_empty() {
            let _ = writeln!(s, "strict_failures:");
            for f in &self.failures {
                let _ = writeln!(s, "  - {f}");
            }
        }
        for w in &scene.warnings {
            let _ = writeln!(s, "warn: {w}");
        }
        s
    }
}

/// Evaluate all 9 falsifiable mathematical invariants on the rendered frame (using constant-memory `StreamingAuditAccum`).
pub fn audit_render(
    scene: &Scene,
    bvh: &SceneBvh,
    buf: &RenderBuffers,
    rgba8: &[u8],
    cfg: &RenderConfig,
    elapsed_ms: f64,
) -> RenderAudit {
    let acc = collect_audit_accum(scene, buf, rgba8);
    acc.finalize(scene, bvh, cfg, elapsed_ms)
}

/// Evaluate all 9 falsifiable mathematical invariants without requiring a prebuilt CPU [`SceneBvh`].
///
/// Traces the few audit rays (camera clearance and occluded-object attribution) directly against
/// object world AABBs sorted nearest-first and local-space triangles.
pub fn audit_render_no_bvh(
    scene: &Scene,
    buf: &RenderBuffers,
    rgba8: &[u8],
    cfg: &RenderConfig,
    elapsed_ms: f64,
) -> RenderAudit {
    let acc = collect_audit_accum(scene, buf, rgba8);
    if !cfg.strict {
        return acc.finalize_with_raycast(scene, cfg, elapsed_ms, |_| None);
    }
    let mesh_aabbs = compute_mesh_local_aabbs(scene);
    let obj_bounds: Vec<(usize, jolteon_ir::Aabb)> = scene
        .objects
        .iter()
        .enumerate()
        .filter(|(_, obj)| {
            obj.visible
                && (!obj.is_collision_hull || cfg.include_collision_hulls)
                && obj.lod_level == cfg.lod_level
        })
        .filter_map(|(oi, obj)| {
            let b = transform_local_aabb(*mesh_aabbs.get(obj.mesh_idx)?, obj.transform);
            b.is_valid().then_some((oi, b))
        })
        .collect();
    acc.finalize_with_raycast_aabbs(scene, &mesh_aabbs, cfg, elapsed_ms, |ray| {
        raycast_scene_direct(scene, &obj_bounds, ray)
    })
}

#[inline]
fn transform_local_aabb(local: jolteon_ir::Aabb, xform: jolteon_ir::Mat4) -> jolteon_ir::Aabb {
    if !local.is_valid() {
        return jolteon_ir::Aabb::EMPTY;
    }
    let mut out = jolteon_ir::Aabb::EMPTY;
    for ix in 0..2 {
        let x = if ix == 0 { local.min.x } else { local.max.x };
        for iy in 0..2 {
            let y = if iy == 0 { local.min.y } else { local.max.y };
            for iz in 0..2 {
                let z = if iz == 0 { local.min.z } else { local.max.z };
                out.grow_point(xform.transform_point(Vec3::new(x, y, z)));
            }
        }
    }
    out
}

fn compute_mesh_local_aabbs(scene: &Scene) -> Vec<jolteon_ir::Aabb> {
    let n = scene.meshes.len();
    let mut out = vec![jolteon_ir::Aabb::EMPTY; n];
    if n == 0 {
        return out;
    }
    let total_verts: usize = scene.meshes.iter().map(|m| m.positions.len()).sum();
    if total_verts < 32_768 || n == 1 {
        for (mi, mesh) in scene.meshes.iter().enumerate() {
            let mut b = jolteon_ir::Aabb::EMPTY;
            for &p in &mesh.positions {
                b.grow_point(p);
            }
            out[mi] = b;
        }
        return out;
    }
    let out_ptr = out.as_mut_ptr() as usize;
    crate::sampler::parallel_for_chunks(n, |mi| {
        let mut b = jolteon_ir::Aabb::EMPTY;
        for &p in &scene.meshes[mi].positions {
            b.grow_point(p);
        }
        // SAFETY: Each mesh index `mi` exclusively writes `out[mi]`.
        unsafe {
            *(out_ptr as *mut jolteon_ir::Aabb).add(mi) = b;
        }
    });
    out
}

fn collect_audit_accum(scene: &Scene, buf: &RenderBuffers, rgba8: &[u8]) -> StreamingAuditAccum {
    let w = buf.width as usize;
    let h = buf.height as usize;
    let mut acc = StreamingAuditAccum::new(buf.width, buf.height, scene.lights.len());

    #[cfg(not(target_arch = "wasm32"))]
    let use_par = w * h >= 32_768 && h >= 16;
    #[cfg(target_arch = "wasm32")]
    let use_par = false;

    if !use_par {
        for y in 0..h {
            let off = y * w;
            acc.push_row(
                y,
                &buf.beauty[off..off + w],
                &rgba8[off * 4..(off + w) * 4],
                &buf.obj_id[off..off + w],
            );
        }
    } else {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let max_oid = scene
                .objects
                .iter()
                .map(|o| o.id)
                .max()
                .unwrap_or(0)
                .min(DENSE_OID_LIMIT - 1) as usize;
            let n_workers = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(2)
                .clamp(2, 8)
                .min(h);
            let rows_per = (h + n_workers - 1) / n_workers;
            let mut partials: Vec<StreamingAuditAccum> = Vec::with_capacity(n_workers);
            for _ in 0..n_workers {
                let mut p = StreamingAuditAccum::new(buf.width, buf.height, 0);
                if max_oid > 0 {
                    p.obj_dense.resize(max_oid + 1, ObjAccum::EMPTY);
                }
                partials.push(p);
            }
            let beauty = &buf.beauty;
            let obj_id = &buf.obj_id;
            let mut exact_hash = 0xcbf2_9ce4_8422_2325u64;
            std::thread::scope(|s| {
                // Compute the exact sequential FNV-1a beauty hash concurrently with row-strip stats.
                let hash_handle = s.spawn(move || {
                    let mut h_val = 0xcbf2_9ce4_8422_2325u64;
                    for &c in beauty {
                        let qr = (crate::postfx::fast_linear_to_srgb(c.x.clamp(0.0, 1.0)) * 255.0) as u8;
                        let qg = (crate::postfx::fast_linear_to_srgb(c.y.clamp(0.0, 1.0)) * 255.0) as u8;
                        let qb = (crate::postfx::fast_linear_to_srgb(c.z.clamp(0.0, 1.0)) * 255.0) as u8;
                        h_val ^= qr as u64;
                        h_val = h_val.wrapping_mul(0x1000_0000_01b3);
                        h_val ^= qg as u64;
                        h_val = h_val.wrapping_mul(0x1000_0000_01b3);
                        h_val ^= qb as u64;
                        h_val = h_val.wrapping_mul(0x1000_0000_01b3);
                    }
                    h_val
                });

                for (ti, part) in partials.iter_mut().enumerate() {
                    let y0 = ti * rows_per;
                    let y1 = (y0 + rows_per).min(h);
                    if y0 >= y1 {
                        continue;
                    }
                    s.spawn(move || {
                        for y in y0..y1 {
                            let off = y * w;
                            part.push_row_no_hash(
                                y,
                                &beauty[off..off + w],
                                &rgba8[off * 4..(off + w) * 4],
                                &obj_id[off..off + w],
                            );
                        }
                    });
                }
                if let Ok(hv) = hash_handle.join() {
                    exact_hash = hv;
                }
            });
            acc.hash = exact_hash;
            for p in partials {
                acc.merge_from(p);
            }
        }
    }
    for (dst, &src) in acc.light_energy.iter_mut().zip(&buf.light_energy) {
        *dst = src as f64;
    }
    acc.env_energy = buf.env_energy as f64;
    acc.shadow_hits = buf.shadow_hits;
    acc.shadow_tests = buf.shadow_tests;
    acc.noise_p95 = buf.noise_p95;
    acc.converged_pct = buf.converged_pct;
    acc
}

/// Fast AABB-slabs hit test returning entry distance if the ray intersects `aabb` within `[t_min, t_max]`.
#[inline]
fn ray_aabb_enter(ray: &Ray, aabb: jolteon_ir::Aabb, t_max: f32) -> Option<f32> {
    let inv = Vec3::new(
        if ray.dir.x.abs() > 1e-12 { 1.0 / ray.dir.x } else { 1e12f32.copysign(ray.dir.x) },
        if ray.dir.y.abs() > 1e-12 { 1.0 / ray.dir.y } else { 1e12f32.copysign(ray.dir.y) },
        if ray.dir.z.abs() > 1e-12 { 1.0 / ray.dir.z } else { 1e12f32.copysign(ray.dir.z) },
    );
    let t0 = (aabb.min - ray.origin) * inv;
    let t1 = (aabb.max - ray.origin) * inv;
    let tmin = t0.min(t1);
    let tmax = t0.max(t1);
    let enter = tmin.x.max(tmin.y).max(tmin.z).max(ray.t_min);
    let exit = tmax.x.min(tmax.y).min(tmax.z).min(t_max);
    (enter <= exit).then_some(enter)
}

/// Direct closest-hit raycast over visible objects using world-AABB pruning and local-space Möller–Trumbore.
fn raycast_scene_direct(
    scene: &Scene,
    obj_bounds: &[(usize, jolteon_ir::Aabb)],
    ray: &Ray,
) -> Option<(f32, usize)> {
    let mut candidates: Vec<(f32, usize)> = obj_bounds
        .iter()
        .filter_map(|&(oi, b)| ray_aabb_enter(ray, b, ray.t_max).map(|t| (t, oi)))
        .collect();
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut best_t = ray.t_max;
    let mut best_obj: Option<usize> = None;
    for (aabb_t, oi) in candidates {
        if aabb_t > best_t {
            break;
        }
        let obj = &scene.objects[oi];
        let Some(mesh) = scene.meshes.get(obj.mesh_idx) else {
            continue;
        };
        let lo = obj.inv_transform.transform_point(ray.origin);
        let ld = obj.inv_transform.transform_vector(ray.dir);
        for &[i0, i1, i2] in &mesh.indices {
            let (i0, i1, i2) = (i0 as usize, i1 as usize, i2 as usize);
            if i0 >= mesh.positions.len() || i1 >= mesh.positions.len() || i2 >= mesh.positions.len() {
                continue;
            }
            let p0 = mesh.positions[i0];
            let e1 = mesh.positions[i1] - p0;
            let e2 = mesh.positions[i2] - p0;
            let h = ld.cross(e2);
            let det = e1.dot(h);
            if det.abs() < 1e-12 {
                continue;
            }
            let inv_det = 1.0 / det;
            let s = lo - p0;
            let u = s.dot(h) * inv_det;
            if !(0.0..=1.0).contains(&u) {
                continue;
            }
            let q = s.cross(e1);
            let v = ld.dot(q) * inv_det;
            if v < 0.0 || u + v > 1.0 {
                continue;
            }
            let t = e2.dot(q) * inv_det;
            if t >= ray.t_min && t < best_t {
                best_t = t;
                best_obj = Some(oi);
            }
        }
    }
    best_obj.map(|oi| (best_t, oi))
}

/// Ray probe at normalized screen `(u, v)` (`[0,1]×[0,1]`, y=0 top) for agent `inspect(probe=(u,v))`.
pub fn probe_pixel(scene: &Scene, bvh: &SceneBvh, u: f32, v: f32, aspect: f32) -> String {
    let (r, up, f) = scene.camera.basis();
    let half_h = (scene.camera.fov_y_deg * 0.5 * std::f32::consts::PI / 180.0).tan();
    let half_w = half_h * aspect;
    let ndc_x = 2.0 * u.clamp(0.0, 1.0) - 1.0 + 2.0 * scene.camera.shift_x;
    let ndc_y = 1.0 - 2.0 * v.clamp(0.0, 1.0) + 2.0 * scene.camera.shift_y;
    let dir = (f + r * (ndc_x * half_w) + up * (ndc_y * half_h)).normalize();
    let ray = Ray::new(scene.camera.pos, dir, scene.camera.z_near, scene.camera.z_far);
    match bvh.intersect_closest(&ray) {
        Some(hit) => {
            let tri = &bvh.tris[hit.tri_idx as usize];
            let obj = &scene.objects[tri.obj_idx as usize];
            let mat = &scene.materials[tri.mat_idx as usize];
            let p = ray.at(hit.t);
            let gn = tri.geom_normal();
            format!(
                "probe({u:.3},{v:.3}): hit='{}' mat='{}' dist={:.3}m pos=({:.3},{:.3},{:.3}) n=({:.2},{:.2},{:.2})",
                obj.name, mat.name, hit.t, p.x, p.y, p.z,
                gn.x, gn.y, gn.z
            )
        }
        None => format!("probe({u:.3},{v:.3}): miss (background/env)"),
    }
}

/// Halton radical-inverse helper for deterministic QMC survey rays.
#[inline]
fn halton_seq(mut idx: u32, base: u32) -> f32 {
    let mut f = 1.0f32;
    let mut r = 0.0f32;
    let inv_b = 1.0 / base as f32;
    while idx > 0 {
        f *= inv_b;
        r += f * (idx % base) as f32;
        idx /= base;
    }
    r
}

/// Stage 1 Spike A (Move 37): Statistical Survey Rendering — Sparse QMC Probe-Field Audit.
/// Casts 4,096 Halton(2,3) camera rays + 256 viewport-perimeter rays + CAM_CLEAR + per-hero centroid
/// rays over `SceneBvh` in `O(4096 * log N_tris)` — completely independent of output resolution
/// (`512²` or `4K`) and allocating ZERO dense `RenderBuffers` framebuffers!
pub fn probe_audit(
    scene: &Scene,
    bvh: &SceneBvh,
    env: &crate::env::BakedEnv,
    cfg: &RenderConfig,
) -> RenderAudit {
    #[cfg(not(target_arch = "wasm32"))]
    let t0 = std::time::Instant::now();

    let w = cfg.width.max(1);
    let h = cfg.height.max(1);
    let aspect = w as f32 / h as f32;
    let (cam_r, cam_u, cam_f) = scene.camera.basis();
    let half_h = (scene.camera.fov_y_deg * 0.5 * std::f32::consts::PI / 180.0).tan();
    let half_w = half_h * aspect;
    let exp_scale = 2.0f32.powf(cfg.exposure_ev);

    let mut failures = Vec::new();
    for pe in &scene.preflight_errors {
        failures.push(pe.clone());
    }

    // 1. CAM_CLEAR (exact same 7-dir + 8-step parity check as full-frame audit_render)
    let mut cam_clear_m = f32::INFINITY;
    let probe_dirs = [
        Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z,
        (scene.camera.target - scene.camera.pos).normalize(),
    ];
    for &d in &probe_dirs {
        if let Some(hit) = bvh.intersect_closest(&Ray::new(scene.camera.pos, d, 1e-5, 1e4)) {
            cam_clear_m = cam_clear_m.min(hit.t);
        }
    }
    let mut parity_hits = 0u32;
    let mut z_origin = scene.camera.pos;
    for _ in 0..8 {
        if let Some(hit) = bvh.intersect_closest(&Ray::new(z_origin, Vec3::Z, 1e-4, 1e4)) {
            parity_hits += 1;
            z_origin = z_origin + Vec3::Z * (hit.t + 2e-4);
        } else { break; }
    }
    let cam_inside = (parity_hits & 1) == 1 && cam_clear_m < 0.5;
    if cam_inside || cam_clear_m < scene.camera.z_near * 1.05 {
        failures.push(format!("CAM_CLEAR: camera too close or inside mesh (clear={cam_clear_m:.3}m, inside={cam_inside})"));
    }

    // Helper: generate primary camera ray at normalized UV (u, v) in [0,1]^2
    let make_ray = |u: f32, v: f32| -> Ray {
        let ndc_x = 2.0 * u - 1.0 + 2.0 * scene.camera.shift_x;
        let ndc_y = 1.0 - 2.0 * v + 2.0 * scene.camera.shift_y;
        let dir = (cam_f + cam_r * (ndc_x * half_w) + cam_u * (ndc_y * half_h)).normalize();
        Ray::new(scene.camera.pos, dir, scene.camera.z_near, scene.camera.z_far)
    };
    let has_alpha_mask = scene.materials.iter().any(|m| {
        (m.pbr.flags & jolteon_ir::LOBE_ALPHA_MASK) != 0
            || (m.pbr.opacity < 0.99 && m.pbr.transmission_weight < 0.1)
    });

    // 2. 4,096 Halton(2,3)-stratified survey rays in parallel chunks of 256
    const N_SURVEY: usize = 4096;
    const CHUNK: usize = 256;
    const N_CHUNKS: usize = N_SURVEY / CHUNK;

    #[derive(Clone, Copy)]
    struct RaySampleOut {
        u: f32,
        v: f32,
        oid: u32,
        y: f32,
        rgb8: [u8; 3],
        is_nan: bool,
    }
    let mut samples = vec![
        RaySampleOut { u: 0.0, v: 0.0, oid: 0, y: 0.0, rgb8: [0; 3], is_nan: false };
        N_SURVEY
    ];
    let samples_ptr = samples.as_mut_ptr() as usize;
    let chunk_stats = std::sync::Mutex::new(Vec::<(Vec<f64>, f64, u64, u64)>::new());

    crate::sampler::parallel_for_chunks(N_CHUNKS, |ci| {
        let mut l_e = vec![0.0f64; scene.lights.len()];
        let mut e_e = 0.0f64;
        let mut sh_h = 0u64;
        let mut sh_t = 0u64;
        let start = ci * CHUNK;
        let slice = unsafe { std::slice::from_raw_parts_mut((samples_ptr as *mut RaySampleOut).add(start), CHUNK) };
        for local_i in 0..CHUNK {
            let i = (start + local_i) as u32 + 1;
            let u = halton_seq(i, 2);
            let v = halton_seq(i, 3);
            let ray = make_ray(u, v);
            let (rad, oid) = if let Some(hit) = crate::bsdf::intersect_closest_alpha(scene, bvh, &ray, has_alpha_mask) {
                let (c, oid, _, _, _) = crate::realtime::shade_bvh_hit_fast(
                    scene, bvh, env, &ray, hit, 0, 0.5, i,
                    &mut l_e, &mut e_e, &mut sh_h, &mut sh_t,
                );
                (c, oid)
            } else {
                let bg = env.eval_dir(ray.dir);
                e_e += bg.luminance() as f64;
                (bg, 0)
            };
            let is_nan = !rad.is_finite();
            let lin = if is_nan { Vec3::ZERO } else { rad * exp_scale };
            let mapped = crate::postfx::apply_tonemap(lin, cfg.tonemap);
            let y_lin = 0.2126 * mapped.x + 0.7152 * mapped.y + 0.0722 * mapped.z;
            let y = linear_to_srgb(y_lin.clamp(0.0, 1.0));
            let r8 = (linear_to_srgb(mapped.x.clamp(0.0, 1.0)) * 255.0 + 0.5) as u8;
            let g8 = (linear_to_srgb(mapped.y.clamp(0.0, 1.0)) * 255.0 + 0.5) as u8;
            let b8 = (linear_to_srgb(mapped.z.clamp(0.0, 1.0)) * 255.0 + 0.5) as u8;
            slice[local_i] = RaySampleOut { u, v, oid, y, rgb8: [r8, g8, b8], is_nan };
        }
        chunk_stats.lock().unwrap().push((l_e, e_e, sh_h, sh_t));
    });

    let mut light_energy = vec![0.0f32; scene.lights.len()];
    let mut env_energy = 0.0f32;
    let mut shadow_hits = 0u64;
    let mut shadow_tests = 0u64;
    for (le, ee, sh, st) in chunk_stats.into_inner().unwrap() {
        for (a, b) in light_energy.iter_mut().zip(le) { *a += b as f32; }
        env_energy += ee as f32;
        shadow_hits += sh;
        shadow_tests += st;
    }

    // 3. Aggregate photometry + object visibility + deterministic probe hash
    let mut nan_count = 0u32;
    let mut lums = Vec::with_capacity(N_SURVEY);
    let mut black_cnt = 0u32;
    let mut blown_cnt = 0u32;
    let mut sum_y = 0.0f64;
    let mut sum_y2 = 0.0f64;
    let mut px_count: HashMap<u32, u32> = HashMap::new();
    let mut uv_minmax: HashMap<u32, [f32; 4]> = HashMap::new();
    let mut col_sum: HashMap<u32, [f64; 3]> = HashMap::new();
    let mut hash_bytes = Vec::with_capacity(N_SURVEY * 3);

    for s in &samples {
        if s.is_nan { nan_count += 1; }
        lums.push(s.y);
        if s.y < 0.02 { black_cnt += 1; }
        if s.y > 0.98 { blown_cnt += 1; }
        sum_y += s.y as f64;
        sum_y2 += (s.y * s.y) as f64;
        hash_bytes.extend_from_slice(&s.rgb8);
        if s.oid != 0 {
            *px_count.entry(s.oid).or_insert(0) += 1;
            let mm = uv_minmax.entry(s.oid).or_insert([1.0, 1.0, 0.0, 0.0]);
            mm[0] = mm[0].min(s.u); mm[1] = mm[1].min(s.v);
            mm[2] = mm[2].max(s.u); mm[3] = mm[3].max(s.v);
            let cs = col_sum.entry(s.oid).or_insert([0.0; 3]);
            cs[0] += s.rgb8[0] as f64;
            cs[1] += s.rgb8[1] as f64;
            cs[2] += s.rgb8[2] as f64;
        }
    }

    // 4. 256 viewport-perimeter rays (64 per border edge) for exact CLIP=0 border detection
    let mut border_count: HashMap<u32, u32> = HashMap::new();
    const PER_EDGE: usize = 64;
    for k in 0..PER_EDGE {
        let t = (k as f32 + 0.5) / PER_EDGE as f32;
        for &(bu, bv) in &[(t, 0.001), (t, 0.999), (0.001, t), (0.999, t)] {
            let ray = make_ray(bu, bv);
            if let Some(hit) = crate::bsdf::intersect_closest_alpha(scene, bvh, &ray, has_alpha_mask) {
                let oid = scene.objects[bvh.tris[hit.tri_idx as usize].obj_idx as usize].id;
                *border_count.entry(oid).or_insert(0) += 1;
            }
        }
    }

    lums.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let pct = |p: f32| lums[((lums.len() - 1) as f32 * p) as usize];
    let y_p01 = pct(0.01);
    let y_p05 = pct(0.05);
    let y_p50 = pct(0.50);
    let y_p95 = pct(0.95);
    let y_p99 = pct(0.99);
    let mean_y = sum_y / N_SURVEY as f64;
    let stdev = (sum_y2 / N_SURVEY as f64 - mean_y * mean_y).max(0.0).sqrt() as f32;
    let black_pct = 100.0 * black_cnt as f32 / N_SURVEY as f32;
    let blown_pct = 100.0 * blown_cnt as f32 / N_SURVEY as f32;

    if nan_count > 0 {
        failures.push(format!("VAR_OK: {nan_count} NaN/Inf probe rays detected"));
    }
    if stdev <= 0.01 || (y_p99 - y_p01) <= 0.05 {
        failures.push(format!("VAR_OK: flat/blank frame (stdev={stdev:.4}, dynamic_range={:.3})", y_p99 - y_p01));
    }
    if y_p50 < 0.04 || y_p50 > 0.85 || black_pct > 55.0 || blown_pct > 25.0 {
        // Closed-form exposure correction hint so agents converge in 1 turn
        let delta_ev = (0.35 / y_p50.max(0.005)).log2().clamp(-6.0, 6.0);
        failures.push(format!(
            "EXP_OK: exposure out of range (Y_p50={y_p50:.2}, black={black_pct:.1}%, blown={blown_pct:.1}%, hint: ev {delta_ev:+.2})"
        ));
    }

    // 5. Per-object visibility, hero framing, border clip, and targeted centroid occluder rays
    let hero_total_b = scene.hero_bounds(cfg.include_collision_hulls, cfg.lod_level);
    let cp = scene.camera.pos;
    let is_interior = hero_total_b.is_valid()
        && cp.x > hero_total_b.min.x && cp.x < hero_total_b.max.x
        && cp.y > hero_total_b.min.y && cp.y < hero_total_b.max.y
        && cp.z > hero_total_b.min.z && cp.z < hero_total_b.max.z;
    let hero_total_vol = if hero_total_b.is_valid() {
        let e = hero_total_b.extent();
        (e.x * e.y * e.z).max(1e-9)
    } else { 1.0 };

    let mut objects_inspect = Vec::new();
    let mut total_hero_border = 0u32;
    let mut total_hero_vis = 0u32;
    let mut any_hero = false;
    let mut hero_uv_min = [1.0f32; 2];
    let mut hero_uv_max = [0.0f32; 2];
    let mut pending_occluded: Vec<(String, String, bool, f32)> = Vec::new();

    for (oi, obj) in scene.objects.iter().enumerate() {
        if !obj.visible || (obj.is_collision_hull && !cfg.include_collision_hulls) || obj.lod_level != cfg.lod_level {
            continue;
        }
        let b = scene.object_bounds(oi);
        let mut vis_hits = px_count.get(&obj.id).copied().unwrap_or(0);
        let b_hits = border_count.get(&obj.id).copied().unwrap_or(0);
        let mut mm = uv_minmax.get(&obj.id).copied().unwrap_or([0.0, 0.0, 0.0, 0.0]);
        let mut occluder = None;
        let mut occluder_is_hero = false;

        // Targeted surface-vertex + centroid rays if 4,096 survey missed a thin/hollow/occluded hero
        // (catches <1px thin chains and chair frames whose AABB center sits in empty space or behind another part).
        if vis_hits == 0 && b.is_valid() {
            let mut probes = Vec::with_capacity(13);
            probes.push(b.center());
            if let Some(mesh) = scene.meshes.get(obj.mesh_idx) {
                let n_v = mesh.positions.len();
                if n_v > 0 {
                    let count = 12usize.min(n_v);
                    for k in 0..count {
                        let vi = (k * n_v) / count;
                        probes.push(obj.transform.transform_point(mesh.positions[vi]));
                    }
                }
            }
            for pt in probes {
                let to_p = pt - scene.camera.pos;
                let dist = to_p.len();
                if dist <= 1e-4 { continue; }
                let Some((cu, cv, _)) = scene.camera.project_point(pt, aspect) else { continue };
                if !(0.0..=1.0).contains(&cu) || !(0.0..=1.0).contains(&cv) { continue; }
                if let Some(hit) = bvh.intersect_closest(&Ray::new(scene.camera.pos, to_p * (1.0 / dist), 1e-4, dist + 0.05)) {
                    let hit_obj = &scene.objects[bvh.tris[hit.tri_idx as usize].obj_idx as usize];
                    if hit_obj.id == obj.id {
                        vis_hits += 1;
                        if vis_hits == 1 {
                            mm = [cu, cv, cu, cv];
                        } else {
                            mm[0] = mm[0].min(cu); mm[1] = mm[1].min(cv);
                            mm[2] = mm[2].max(cu); mm[3] = mm[3].max(cv);
                        }
                        occluder = None;
                        break;
                    } else if occluder.is_none() {
                        occluder = Some(hit_obj.name.clone());
                        occluder_is_hero = hit_obj.is_hero;
                    }
                }
            }
        }

        let fill_u = (mm[2] - mm[0]).max(0.0);
        let fill_v = (mm[3] - mm[1]).max(0.0);
        let dom_hex = if vis_hits > 0 {
            if let Some(cs) = col_sum.get(&obj.id) {
                let r = (cs[0] / vis_hits as f64).clamp(0.0, 255.0) as u8;
                let g = (cs[1] / vis_hits as f64).clamp(0.0, 255.0) as u8;
                let bl = (cs[2] / vis_hits as f64).clamp(0.0, 255.0) as u8;
                format!("#{r:02x}{g:02x}{bl:02x}")
            } else { "#808080".into() }
        } else { "#000000".into() };

        if obj.is_hero {
            any_hero = true;
            total_hero_border += b_hits;
            total_hero_vis += vis_hits;
            if vis_hits > 0 {
                hero_uv_min[0] = hero_uv_min[0].min(mm[0]);
                hero_uv_min[1] = hero_uv_min[1].min(mm[1]);
                hero_uv_max[0] = hero_uv_max[0].max(mm[2]);
                hero_uv_max[1] = hero_uv_max[1].max(mm[3]);
            } else {
                let reason = occluder.as_deref().map(|o| format!("occluded behind '{o}'")).unwrap_or_else(|| "outside frustum".into());
                let vol_frac = if b.is_valid() {
                    let e = b.extent();
                    (e.x * e.y * e.z) / hero_total_vol
                } else { 1.0 };
                pending_occluded.push((obj.name.clone(), reason, occluder_is_hero, vol_frac));
            }
        }

        objects_inspect.push(ObjectInspect {
            id: obj.id,
            name: obj.name.clone(),
            is_hero: obj.is_hero,
            uv_min: [mm[0], mm[1]],
            uv_max: [mm[2], mm[3]],
            fill_u,
            fill_v,
            visible_px: vis_hits,
            projected_px: vis_hits,
            vis_ratio: if vis_hits > 0 { 1.0 } else { 0.0 },
            border_px: b_hits,
            dom_hex,
            occluder,
        });
    }

    if any_hero {
        let is_composed = is_interior || scene.camera_from_asset;
        if is_composed {
            if total_hero_vis == 0 {
                failures.push("VIS_OK: scene has 0 visible rays".into());
            }
        } else {
            for (name, reason, occ_is_hero, vol_frac) in pending_occluded {
                if !(total_hero_vis > 0 && occ_is_hero && vol_frac < 0.015) {
                    failures.push(format!("VIS_OK: hero '{name}' has 0 visible rays ({reason})"));
                }
            }
        }
        let h_fill_u = (hero_uv_max[0] - hero_uv_min[0]).max(0.0);
        let h_fill_v = (hero_uv_max[1] - hero_uv_min[1]).max(0.0);
        if h_fill_u.max(h_fill_v) < 0.08 {
            failures.push(format!("FRAME_OK: hero too small in frame (fill={:.0}x{:.0}%)", h_fill_u * 100.0, h_fill_v * 100.0));
        }
        if !is_composed && total_hero_border > 0 {
            failures.push(format!("CLIP=0: hero clipped by frame edge ({total_hero_border} border rays, hint: fill 0.65)"));
        }
    }

    let furnace_range = white_furnace_check();
    if furnace_range.0 < 0.97 || furnace_range.1 > 1.01 {
        failures.push(format!("FURNACE_OK: BSDF energy conservation violated ({:.3}..{:.3})", furnace_range.0, furnace_range.1));
    }

    let hash = fnv1a_64(&hash_bytes);
    let total_e: f32 = light_energy.iter().sum::<f32>() + env_energy;
    let inv_e = if total_e > 1e-6 { 1.0 / total_e } else { 0.0 };
    let light_shares: Vec<(String, f32)> = scene.lights.iter().enumerate()
        .map(|(i, l)| (l.name.clone(), light_energy.get(i).copied().unwrap_or(0.0) * inv_e))
        .collect();
    let env_share = env_energy * inv_e;
    let shadow_cov_pct = if shadow_tests > 0 { 100.0 * shadow_hits as f32 / shadow_tests as f32 } else { 0.0 };

    #[cfg(not(target_arch = "wasm32"))]
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    #[cfg(target_arch = "wasm32")]
    let elapsed_ms = 0.0;

    RenderAudit {
        strict_pass: failures.is_empty(),
        failures,
        hash,
        cam_clear_m: if cam_clear_m.is_finite() { cam_clear_m } else { 999.0 },
        cam_inside,
        nan_count,
        clip_border_px: total_hero_border,
        y_p05,
        y_p50,
        y_p95,
        stdev,
        black_pct,
        blown_pct,
        furnace_range,
        noise_p95: 0.0,
        converged_pct: 100.0,
        objects: objects_inspect,
        light_shares,
        env_share,
        shadow_cov_pct,
        elapsed_ms,
    }
}

const DENSE_OID_LIMIT: u32 = 65_536;

#[derive(Clone, Copy)]
struct ObjAccum {
    px: u32,
    border: u32,
    uv: [f32; 4], // min_u, min_v, max_u, max_v
    rgb: [u64; 3],
}

impl ObjAccum {
    const EMPTY: Self = Self {
        px: 0,
        border: 0,
        uv: [1.0, 1.0, 0.0, 0.0],
        rgb: [0, 0, 0],
    };

    #[inline(always)]
    fn add_px(&mut self, u: f32, v: f32, on_border: bool, r8: u8, g8: u8, b8: u8) {
        self.px += 1;
        if on_border {
            self.border += 1;
        }
        if u < self.uv[0] { self.uv[0] = u; }
        if v < self.uv[1] { self.uv[1] = v; }
        if u > self.uv[2] { self.uv[2] = u; }
        if v > self.uv[3] { self.uv[3] = v; }
        self.rgb[0] += r8 as u64;
        self.rgb[1] += g8 as u64;
        self.rgb[2] += b8 as u64;
    }

    #[inline(always)]
    fn merge(&mut self, other: &Self) {
        if other.px == 0 {
            return;
        }
        self.px += other.px;
        self.border += other.border;
        if other.uv[0] < self.uv[0] { self.uv[0] = other.uv[0]; }
        if other.uv[1] < self.uv[1] { self.uv[1] = other.uv[1]; }
        if other.uv[2] > self.uv[2] { self.uv[2] = other.uv[2]; }
        if other.uv[3] > self.uv[3] { self.uv[3] = other.uv[3]; }
        self.rgb[0] += other.rgb[0];
        self.rgb[1] += other.rgb[1];
        self.rgb[2] += other.rgb[2];
    }
}

/// Constant-memory (`~12 KB`) streaming 9-invariant `--strict` audit accumulator for tiled 4K/8K renders.
/// Uses a 1024-bin perceptual luminance histogram and streaming FNV-1a hash instead of O(W×H) temporary buffers.
pub struct StreamingAuditAccum {
    w: usize,
    h: usize,
    total_px: u64,
    nan_count: u32,
    lum_hist: [u32; 1024],
    black_cnt: u64,
    blown_cnt: u64,
    sum_y: f64,
    sum_y2: f64,
    hash: u64,
    obj_dense: Vec<ObjAccum>,
    obj_sparse: HashMap<u32, ObjAccum>,
    pub light_energy: Vec<f64>,
    pub env_energy: f64,
    pub shadow_hits: u64,
    pub shadow_tests: u64,
    pub noise_p95: f32,
    pub converged_pct: f32,
}

impl StreamingAuditAccum {
    pub fn new(width: u32, height: u32, num_lights: usize) -> Self {
        Self {
            w: width as usize,
            h: height as usize,
            total_px: 0,
            nan_count: 0,
            lum_hist: [0u32; 1024],
            black_cnt: 0,
            blown_cnt: 0,
            sum_y: 0.0,
            sum_y2: 0.0,
            hash: 0xcbf2_9ce4_8422_2325,
            obj_dense: Vec::new(),
            obj_sparse: HashMap::new(),
            light_energy: vec![0.0; num_lights],
            env_energy: 0.0,
            shadow_hits: 0,
            shadow_tests: 0,
            noise_p95: 0.0,
            converged_pct: 100.0,
        }
    }

    #[inline(always)]
    fn obj_slot_mut(&mut self, oid: u32) -> &mut ObjAccum {
        if oid < DENSE_OID_LIMIT {
            let idx = oid as usize;
            if idx >= self.obj_dense.len() {
                let new_len = (idx + 1).next_power_of_two().min(DENSE_OID_LIMIT as usize);
                self.obj_dense.resize(new_len, ObjAccum::EMPTY);
            }
            &mut self.obj_dense[idx]
        } else {
            self.obj_sparse.entry(oid).or_insert(ObjAccum::EMPTY)
        }
    }

    #[inline]
    fn obj_slot(&self, oid: u32) -> Option<&ObjAccum> {
        if oid < DENSE_OID_LIMIT {
            self.obj_dense.get(oid as usize).filter(|o| o.px > 0)
        } else {
            self.obj_sparse.get(&oid).filter(|o| o.px > 0)
        }
    }

    fn merge_from(&mut self, other: Self) {
        self.total_px += other.total_px;
        self.nan_count += other.nan_count;
        for (d, s) in self.lum_hist.iter_mut().zip(other.lum_hist.iter()) {
            *d += *s;
        }
        self.black_cnt += other.black_cnt;
        self.blown_cnt += other.blown_cnt;
        self.sum_y += other.sum_y;
        self.sum_y2 += other.sum_y2;
        if other.obj_dense.len() > self.obj_dense.len() {
            self.obj_dense.resize(other.obj_dense.len(), ObjAccum::EMPTY);
        }
        for (d, s) in self.obj_dense.iter_mut().zip(other.obj_dense.iter()) {
            d.merge(s);
        }
        for (oid, s) in other.obj_sparse {
            self.obj_sparse.entry(oid).or_insert(ObjAccum::EMPTY).merge(&s);
        }
    }

    /// Accumulate one rendered scanline (`y` in `0..h`) into all 9 oracle invariants in O(W) time and O(1) RAM.
    pub fn push_row(&mut self, y: usize, beauty_row: &[Vec3], rgba_row: &[u8], obj_id_row: &[u32]) {
        let mut hash = self.hash;
        for &c in &beauty_row[..self.w] {
            let qr = (crate::postfx::fast_linear_to_srgb(c.x.clamp(0.0, 1.0)) * 255.0) as u8;
            let qg = (crate::postfx::fast_linear_to_srgb(c.y.clamp(0.0, 1.0)) * 255.0) as u8;
            let qb = (crate::postfx::fast_linear_to_srgb(c.z.clamp(0.0, 1.0)) * 255.0) as u8;
            hash ^= qr as u64; hash = hash.wrapping_mul(0x1000_0000_01b3);
            hash ^= qg as u64; hash = hash.wrapping_mul(0x1000_0000_01b3);
            hash ^= qb as u64; hash = hash.wrapping_mul(0x1000_0000_01b3);
        }
        self.hash = hash;
        self.push_row_no_hash(y, beauty_row, rgba_row, obj_id_row);
    }

    fn push_row_no_hash(&mut self, y: usize, beauty_row: &[Vec3], rgba_row: &[u8], obj_id_row: &[u32]) {
        let w = self.w;
        let inv_w = 1.0 / w.max(1) as f32;
        let v = y as f32 / self.h.max(1) as f32;
        let on_border_y = y == 0 || y + 1 == self.h;

        for x in 0..w {
            if !beauty_row[x].is_finite() {
                self.nan_count += 1;
            }
            let r8 = rgba_row[x * 4];
            let g8 = rgba_row[x * 4 + 1];
            let b8 = rgba_row[x * 4 + 2];
            let r = jolteon_ir::srgb_u8_to_linear(r8);
            let g = jolteon_ir::srgb_u8_to_linear(g8);
            let b = jolteon_ir::srgb_u8_to_linear(b8);
            let y_lin = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let yl = crate::postfx::fast_linear_to_srgb(y_lin);
            let bin = ((yl.clamp(0.0, 1.0) * 1023.0 + 0.5) as usize).min(1023);
            self.lum_hist[bin] += 1;
            if yl < 0.02 { self.black_cnt += 1; }
            if yl > 0.98 { self.blown_cnt += 1; }
            self.sum_y += yl as f64;
            self.sum_y2 += (yl * yl) as f64;

            let oid = obj_id_row[x];
            if oid != 0 {
                let on_border = on_border_y || x == 0 || x + 1 == w;
                let u = x as f32 * inv_w;
                self.obj_slot_mut(oid).add_px(u, v, on_border, r8, g8, b8);
            }
        }
        self.total_px += w as u64;
    }

    fn hist_percentile(&self, p: f32) -> f32 {
        if self.total_px == 0 { return 0.0; }
        let target = ((self.total_px - 1) as f64 * p as f64) as u64;
        let mut acc = 0u64;
        for (i, &c) in self.lum_hist.iter().enumerate() {
            acc += c as u64;
            if acc > target {
                return i as f32 / 1023.0;
            }
        }
        1.0
    }

    pub fn finalize(self, scene: &Scene, bvh: &SceneBvh, cfg: &RenderConfig, elapsed_ms: f64) -> RenderAudit {
        self.finalize_with_raycast(scene, cfg, elapsed_ms, |ray| {
            bvh.intersect_closest(ray)
                .map(|hit| (hit.t, bvh.tris[hit.tri_idx as usize].obj_idx as usize))
        })
    }

    fn finalize_with_raycast<F>(
        self,
        scene: &Scene,
        cfg: &RenderConfig,
        elapsed_ms: f64,
        closest_hit: F,
    ) -> RenderAudit
    where
        F: Fn(&Ray) -> Option<(f32, usize)>,
    {
        let mesh_aabbs = compute_mesh_local_aabbs(scene);
        self.finalize_with_raycast_aabbs(scene, &mesh_aabbs, cfg, elapsed_ms, closest_hit)
    }

    fn finalize_with_raycast_aabbs<F>(
        self,
        scene: &Scene,
        mesh_aabbs: &[jolteon_ir::Aabb],
        cfg: &RenderConfig,
        elapsed_ms: f64,
        closest_hit: F,
    ) -> RenderAudit
    where
        F: Fn(&Ray) -> Option<(f32, usize)>,
    {
        let w = self.w;
        let h = self.h;
        let n = self.total_px.max(1);
        let aspect = w as f32 / h.max(1) as f32;
        let mut failures = Vec::new();

        for pe in &scene.preflight_errors {
            failures.push(pe.clone());
        }

        // 1. CAM_CLEAR
        let mut cam_clear_m = f32::INFINITY;
        let probe_dirs = [
            Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z,
            (scene.camera.target - scene.camera.pos).normalize(),
        ];
        for &d in &probe_dirs {
            if let Some((hit_t, _)) = closest_hit(&Ray::new(scene.camera.pos, d, 1e-5, 1e4)) {
                cam_clear_m = cam_clear_m.min(hit_t);
            }
        }
        let mut parity_hits = 0u32;
        let mut z_origin = scene.camera.pos;
        for _ in 0..8 {
            if let Some((hit_t, _)) = closest_hit(&Ray::new(z_origin, Vec3::Z, 1e-4, 1e4)) {
                parity_hits += 1;
                z_origin = z_origin + Vec3::Z * (hit_t + 2e-4);
            } else { break; }
        }
        let cam_inside = (parity_hits & 1) == 1 && cam_clear_m < 0.5;
        if cam_inside || cam_clear_m < scene.camera.z_near * 1.05 {
            failures.push(format!("CAM_CLEAR: camera too close or inside mesh (clear={cam_clear_m:.3}m, inside={cam_inside})"));
        }

        // 5 & 6. VAR_OK & EXP_OK
        let y_p01 = self.hist_percentile(0.01);
        let y_p05 = self.hist_percentile(0.05);
        let y_p50 = self.hist_percentile(0.50);
        let y_p95 = self.hist_percentile(0.95);
        let y_p99 = self.hist_percentile(0.99);
        let mean_y = self.sum_y / n as f64;
        let stdev = (self.sum_y2 / n as f64 - mean_y * mean_y).max(0.0).sqrt() as f32;
        let black_pct = 100.0 * self.black_cnt as f32 / n as f32;
        let blown_pct = 100.0 * self.blown_cnt as f32 / n as f32;

        if self.nan_count > 0 {
            failures.push(format!("VAR_OK: {} NaN/Inf pixels detected", self.nan_count));
        }
        if stdev <= 0.01 || (y_p99 - y_p01) <= 0.05 {
            failures.push(format!("VAR_OK: flat/blank frame (stdev={stdev:.4}, dynamic_range={:.3})", y_p99 - y_p01));
        }
        if y_p50 < 0.04 || y_p50 > 0.85 || black_pct > 55.0 || blown_pct > 25.0 {
            failures.push(format!("EXP_OK: exposure out of range (Y_p50={y_p50:.2}, black={black_pct:.1}%, blown={blown_pct:.1}%)"));
        }

        // 2, 3, 4. FRAME_OK, CLIP=0, VIS_OK
        let mut objects_inspect = Vec::new();
        let mut total_hero_border = 0u32;
        let mut total_hero_vis_px = 0u32;
        let mut any_hero = false;
        let mut hero_uv_min = [1.0f32; 2];
        let mut hero_uv_max = [0.0f32; 2];

        let mut hero_total_b = jolteon_ir::Aabb::EMPTY;
        for obj in &scene.objects {
            if !obj.visible || !obj.is_hero || (obj.is_collision_hull && !cfg.include_collision_hulls) || obj.lod_level != cfg.lod_level {
                continue;
            }
            if let Some(&lb) = mesh_aabbs.get(obj.mesh_idx) {
                hero_total_b.grow_aabb(transform_local_aabb(lb, obj.transform));
            }
        }
        let cp = scene.camera.pos;
        let is_interior = hero_total_b.is_valid()
            && cp.x > hero_total_b.min.x && cp.x < hero_total_b.max.x
            && cp.y > hero_total_b.min.y && cp.y < hero_total_b.max.y
            && cp.z > hero_total_b.min.z && cp.z < hero_total_b.max.z;
        let hero_total_vol = if hero_total_b.is_valid() {
            let e = hero_total_b.extent();
            (e.x * e.y * e.z).max(1e-9)
        } else { 1.0 };
        let mut pending_occluded: Vec<(String, String, bool, f32)> = Vec::new();

        for obj in &scene.objects {
            if !obj.visible || (obj.is_collision_hull && !cfg.include_collision_hulls) || obj.lod_level != cfg.lod_level {
                continue;
            }
            let b = mesh_aabbs
                .get(obj.mesh_idx)
                .map(|&lb| transform_local_aabb(lb, obj.transform))
                .unwrap_or(jolteon_ir::Aabb::EMPTY);
            let mut p_min = [1.0f32, 1.0];
            let mut p_max = [0.0f32, 0.0];
            let mut any_proj = false;
            if b.is_valid() {
                for ix in 0..2 {
                    for iy in 0..2 {
                        for iz in 0..2 {
                            let p = Vec3::new(
                                if ix == 0 { b.min.x } else { b.max.x },
                                if iy == 0 { b.min.y } else { b.max.y },
                                if iz == 0 { b.min.z } else { b.max.z },
                            );
                            if let Some((u, v, _)) = scene.camera.project_point(p, aspect) {
                                p_min[0] = p_min[0].min(u.clamp(0.0, 1.0));
                                p_min[1] = p_min[1].min(v.clamp(0.0, 1.0));
                                p_max[0] = p_max[0].max(u.clamp(0.0, 1.0));
                                p_max[1] = p_max[1].max(v.clamp(0.0, 1.0));
                                any_proj = true;
                            }
                        }
                    }
                }
            }
            let proj_px = if any_proj {
                ((p_max[0] - p_min[0]).max(0.0) * w as f32 * (p_max[1] - p_min[1]).max(0.0) * h as f32 * 0.55) as u32
            } else { 0 };
            let slot = self.obj_slot(obj.id);
            let vis_px = slot.map_or(0, |s| s.px);
            let b_px = slot.map_or(0, |s| s.border);
            let mm = slot.map_or([p_min[0], p_min[1], p_max[0], p_max[1]], |s| s.uv);
            let fill_u = (mm[2] - mm[0]).max(0.0);
            let fill_v = (mm[3] - mm[1]).max(0.0);
            let vis_ratio = if proj_px > 0 { (vis_px as f32 / proj_px as f32).min(1.0) } else if vis_px > 0 { 1.0 } else { 0.0 };

            let dom_hex = if let Some(s) = slot {
                let r = (s.rgb[0] as f64 / vis_px as f64).clamp(0.0, 255.0) as u8;
                let g = (s.rgb[1] as f64 / vis_px as f64).clamp(0.0, 255.0) as u8;
                let bl = (s.rgb[2] as f64 / vis_px as f64).clamp(0.0, 255.0) as u8;
                format!("#{r:02x}{g:02x}{bl:02x}")
            } else {
                "#000000".into()
            };

            let mut occluder = None;
            let mut occluder_is_hero = false;
            if vis_px == 0 && b.is_valid() {
                let to_c = b.center() - scene.camera.pos;
                let dist = to_c.len();
                if dist > 1e-4 {
                    if let Some((_, hit_oi)) = closest_hit(&Ray::new(scene.camera.pos, to_c * (1.0 / dist), 1e-4, dist)) {
                        let hit_obj = &scene.objects[hit_oi];
                        if hit_obj.id != obj.id {
                            occluder = Some(hit_obj.name.clone());
                            occluder_is_hero = hit_obj.is_hero;
                        }
                    }
                }
            }

            if obj.is_hero {
                any_hero = true;
                total_hero_border += b_px;
                total_hero_vis_px += vis_px;
                if vis_px > 0 {
                    hero_uv_min[0] = hero_uv_min[0].min(mm[0]);
                    hero_uv_min[1] = hero_uv_min[1].min(mm[1]);
                    hero_uv_max[0] = hero_uv_max[0].max(mm[2]);
                    hero_uv_max[1] = hero_uv_max[1].max(mm[3]);
                } else {
                    let reason = occluder.as_deref().map(|o| format!("occluded behind '{o}'")).unwrap_or_else(|| "outside frustum".into());
                    let vol_frac = if b.is_valid() {
                        let e = b.extent();
                        (e.x * e.y * e.z) / hero_total_vol
                    } else { 1.0 };
                    pending_occluded.push((obj.name.clone(), reason, occluder_is_hero, vol_frac));
                }
            }

            objects_inspect.push(ObjectInspect {
                id: obj.id,
                name: obj.name.clone(),
                is_hero: obj.is_hero,
                uv_min: [mm[0], mm[1]],
                uv_max: [mm[2], mm[3]],
                fill_u,
                fill_v,
                visible_px: vis_px,
                projected_px: proj_px,
                vis_ratio,
                border_px: b_px,
                dom_hex,
                occluder,
            });
        }

        if any_hero {
            let is_composed = is_interior || scene.camera_from_asset;
            if is_composed {
                if total_hero_vis_px == 0 {
                    failures.push("VIS_OK: scene has 0 visible hero pixels".into());
                }
            } else {
                for (name, reason, occ_is_hero, vol_frac) in pending_occluded {
                    if !(total_hero_vis_px > 0 && occ_is_hero && vol_frac < 0.015) {
                        failures.push(format!("VIS_OK: hero '{name}' has 0 visible pixels ({reason})"));
                    }
                }
            }
            let h_fill_u = (hero_uv_max[0] - hero_uv_min[0]).max(0.0);
            let h_fill_v = (hero_uv_max[1] - hero_uv_min[1]).max(0.0);
            if h_fill_u.max(h_fill_v) < 0.08 {
                failures.push(format!("FRAME_OK: hero too small in frame (fill={:.0}x{:.0}%)", h_fill_u * 100.0, h_fill_v * 100.0));
            }
            if !is_composed && total_hero_border > 0 {
                failures.push(format!("CLIP=0: hero clipped by frame edge ({total_hero_border} border px)"));
            }
        }

        // 7. FURNACE_OK (43k-sample BSDF self-test; only needed under `--strict`)
        let furnace_range = if cfg.strict { white_furnace_check() } else { (1.0, 1.0) };
        if cfg.strict && (furnace_range.0 < 0.97 || furnace_range.1 > 1.01) {
            failures.push(format!("FURNACE_OK: BSDF energy conservation violated ({:.3}..{:.3})", furnace_range.0, furnace_range.1));
        }

        // 8. NOISE_OK
        if cfg.engine == RenderEngineKind::Path && cfg.spp >= 16 && cfg.adaptive_threshold > 0.0 && self.noise_p95 > cfg.adaptive_threshold * 5.0 {
            failures.push(format!("NOISE_OK: unconverged frame (noise_p95={:.3} > {:.3})", self.noise_p95, cfg.adaptive_threshold * 5.0));
        }

        let total_e: f64 = self.light_energy.iter().sum::<f64>() + self.env_energy;
        let inv_e = if total_e > 1e-6 { 1.0 / total_e } else { 0.0 };
        let light_shares: Vec<(String, f32)> = scene.lights.iter().enumerate()
            .map(|(i, l)| (l.name.clone(), (self.light_energy.get(i).copied().unwrap_or(0.0) * inv_e) as f32))
            .collect();
        let env_share = (self.env_energy * inv_e) as f32;
        let shadow_cov_pct = if self.shadow_tests > 0 {
            100.0 * self.shadow_hits as f32 / self.shadow_tests as f32
        } else { 0.0 };

        RenderAudit {
            strict_pass: failures.is_empty(),
            failures,
            hash: self.hash,
            cam_clear_m: if cam_clear_m.is_finite() { cam_clear_m } else { 999.0 },
            cam_inside,
            nan_count: self.nan_count,
            clip_border_px: total_hero_border,
            y_p05,
            y_p50,
            y_p95,
            stdev,
            black_pct,
            blown_pct,
            furnace_range,
            noise_p95: self.noise_p95,
            converged_pct: self.converged_pct,
            objects: objects_inspect,
            light_shares,
            env_share,
            shadow_cov_pct,
            elapsed_ms,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_summary_caps_large_object_and_light_lists_while_surfacing_occluded_hero() {
        let mut objects = Vec::new();
        for i in 0..500u32 {
            objects.push(ObjectInspect {
                id: i + 1,
                name: format!("prop_{i:03}"),
                is_hero: false,
                uv_min: [0.1, 0.1],
                uv_max: [0.2, 0.2],
                fill_u: 0.1,
                fill_v: 0.1,
                visible_px: if i < 200 { i + 1 } else { 0 },
                projected_px: 100,
                vis_ratio: if i < 200 { 1.0 } else { 0.0 },
                border_px: 0,
                dom_hex: "#808080".into(),
                occluder: None,
            });
        }
        objects[420].name = "hero_widget".into();
        objects[420].is_hero = true;
        objects[420].occluder = Some("blocker_wall".into());

        let light_shares: Vec<(String, f32)> = (0..15)
            .map(|i| (format!("L{i}"), if i == 12 { 0.7 } else { 0.01 }))
            .collect();
        let audit = RenderAudit {
            strict_pass: false,
            failures: vec![],
            hash: 0xdead_beef,
            cam_clear_m: 1.5,
            cam_inside: false,
            nan_count: 0,
            clip_border_px: 0,
            y_p05: 0.1,
            y_p50: 0.4,
            y_p95: 0.8,
            stdev: 0.2,
            black_pct: 1.0,
            blown_pct: 0.0,
            furnace_range: (1.0, 1.0),
            noise_p95: 0.01,
            converged_pct: 99.0,
            objects,
            light_shares,
            env_share: 0.16,
            shadow_cov_pct: 50.0,
            elapsed_ms: 12.3,
        };
        let scene = Scene::default();
        let cfg = RenderConfig::default();
        let summary = audit.format_summary(&scene, &cfg);
        assert!(summary.contains("objs(500):"), "{summary}");
        assert!(summary.contains("hero_widget: OCCLUDED (vis=0% behind=blocker_wall)"), "{summary}");
        assert!(summary.contains("prop_199:"), "{summary}");
        assert!(summary.contains("(+492 more:"), "{summary}");
        assert!(summary.contains("L12=70%"), "{summary}");
        assert!(summary.contains("(+7 more)"), "{summary}");
        assert!(summary.lines().count() <= 16, "summary too long:\n{summary}");
    }
}
