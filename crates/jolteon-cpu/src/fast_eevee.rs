//! Fast / EEVEE-Lite Mode (`<2 MB` CPU / `<1 MB` WASM zero-GPU):
//! - Two-Level Tiled V-Buffer (`64×64` bins, packed `u64 = (rev_z_u32 << 32) | tri_idx`, 28.4 fixed-point)
//! - Tight-frustum Reverse-Z Shadow Map + 16-tap Vogel-IGN PCSS + Blender 4.5 Shadow Terminator Bias
//! - Bend Studio 1D Screen-Space Contact Shadows
//! - LTC Area Lights (Heitz & Hill 2016 algebraic proxy-sphere form factor)
//! - Turquin MS-GGX + Fdez-Agüera MS-IBL + L2 SH + Hullyeah baked AO & tangent-space normals
//! - Half-Res SSILVB (`u32` 32-sector visibility bitmask AO + 1-bounce colored GI + bent normal)
//! - Selective Half-Res Screen-Space Reflections (`roughness < 0.35`, IBL fallback)

use crate::bsdf::{eval_bsdf, fresnel_dielectric, fresnel_f82_tint, ggx_ess, SurfacePoint};
use crate::env::BakedEnv;
use crate::postfx::RenderBuffers;
use crate::sampler::{interleaved_gradient_noise, parallel_for_chunks, vogel_disk_sample};
use jolteon_bvh::{SceneBvh, WorldTri};
use jolteon_ir::{
    Camera, CameraProjection, Light, LightKind, RenderConfig, Scene, Vec2, Vec3, INV_PI, PI, TAU,
};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

const TILE_SIZE: usize = 64;

#[derive(Clone, Copy)]
struct ProjectedTri {
    sx: [f32; 3],
    sy: [f32; 3],
    /// Reverse-Z depth `z_near / z` in `(0, 1]` (`1.0` = near, `0.0` = inf).
    rev_z: [f32; 3],
    min_x: i32,
    max_x: i32,
    min_y: i32,
    max_y: i32,
    tri_idx: u32,
}

#[derive(Clone)]
struct ShadowMap {
    size: usize,
    /// Reverse-Z depth (`1.0` near -> `0.0` far; initialized to `0.0`).
    depth: Vec<f32>,
    origin: Vec3,
    right: Vec3,
    up: Vec3,
    dir: Vec3,
    half_extent: f32,
    z_min: f32,
    z_max: f32,
    light_radius: f32,
}

impl ShadowMap {
    fn build(scene: &Scene, bvh: &SceneBvh, light: &Light, size: usize) -> Option<Self> {
        if !bvh.bounds.is_valid() { return None; }
        let center = bvh.bounds.center();
        let radius = (bvh.bounds.extent().len() * 0.52).max(0.25);

        let (dir, light_radius) = match light.kind {
            LightKind::Sun { angular_diameter_rad } => (light.dir.normalize(), (angular_diameter_rad * radius).max(0.03)),
            LightKind::AreaRect { size_x, size_y, .. } => {
                (light.dir.normalize(), 0.25 * (size_x + size_y))
            }
            LightKind::AreaDisk { radius: r, .. } => (light.dir.normalize(), r * 0.6),
            LightKind::Spot { radius: r, .. } => (light.dir.normalize(), r.max(0.05)),
            LightKind::Point { radius: r } => ((center - light.pos).normalize(), r.max(0.05)),
        };
        let up_ref = if dir.z.abs() > 0.99 { Vec3::Y } else { Vec3::Z };
        let right = dir.cross(up_ref).normalize();
        let up = right.cross(dir).normalize();
        let origin = center - dir * (radius * 2.5);
        let z_min = 0.05;
        let z_max = radius * 5.0;
        let half_extent = radius * 1.15;

        let depth_atomic: Vec<AtomicU32> = (0..size * size).map(|_| AtomicU32::new(0)).collect();
        let s_f = size as f32;
        let inv_2h = 0.5 / half_extent;
        let inv_zrange = 1.0 / (z_max - z_min).max(1e-4);

        const SM_CHUNK: usize = 4096;
        let n_chunks = bvh.tris.len().div_ceil(SM_CHUNK);
        parallel_for_chunks(n_chunks, |ci| {
            let start = ci * SM_CHUNK;
            let end = (start + SM_CHUNK).min(bvh.tris.len());
            for tri in &bvh.tris[start..end] {
                let (p0, p1, p2) = tri.positions(scene);
                let pts = [p0, p1, p2];
                let mut sx = [0.0f32; 3];
                let mut sy = [0.0f32; 3];
                let mut rz = [0.0f32; 3];
                for k in 0..3 {
                    let rel = pts[k] - origin;
                    let lx = rel.dot(right);
                    let ly = rel.dot(up);
                    let lz = rel.dot(dir);
                    sx[k] = (lx * inv_2h + 0.5) * s_f;
                    sy[k] = (0.5 - ly * inv_2h) * s_f;
                    // Reverse-Z linear ortho depth: 1.0 at z_min, 0.0 at z_max
                    rz[k] = (1.0 - (lz - z_min) * inv_zrange).clamp(0.0, 1.0);
                }
                let min_x = (sx[0].min(sx[1]).min(sx[2]).floor() as i32).max(0);
                let max_x = (sx[0].max(sx[1]).max(sx[2]).ceil() as i32).min(size as i32 - 1);
                let min_y = (sy[0].min(sy[1]).min(sy[2]).floor() as i32).max(0);
                let max_y = (sy[0].max(sy[1]).max(sy[2]).ceil() as i32).min(size as i32 - 1);
                if min_x > max_x || min_y > max_y { continue; }

                let area = edge_fn(sx[0], sy[0], sx[1], sy[1], sx[2], sy[2]);
                if area.abs() < 1e-4 { continue; }
                let inv_area = 1.0 / area;

                for py in min_y..=max_y {
                    let y = py as f32 + 0.5;
                    for px in min_x..=max_x {
                        let x = px as f32 + 0.5;
                        let w0 = edge_fn(sx[1], sy[1], sx[2], sy[2], x, y) * inv_area;
                        let w1 = edge_fn(sx[2], sy[2], sx[0], sy[0], x, y) * inv_area;
                        let w2 = 1.0 - w0 - w1;
                        if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                            let z = (w0 * rz[0] + w1 * rz[1] + w2 * rz[2]).max(0.0);
                            let z_bits = z.to_bits();
                            let idx = py as usize * size + px as usize;
                            // Non-negative f32 bit patterns preserve total order; pre-check avoids contention.
                            if z_bits > depth_atomic[idx].load(Ordering::Relaxed) {
                                depth_atomic[idx].fetch_max(z_bits, Ordering::Relaxed);
                            }
                        }
                    }
                }
            }
        });
        let depth: Vec<f32> = depth_atomic
            .into_iter()
            .map(|a| f32::from_bits(a.into_inner()))
            .collect();

        Some(Self { size, depth, origin, right, up, dir, half_extent, z_min, z_max, light_radius })
    }

    /// 16-tap Vogel-IGN PCSS contact-hardening soft shadow visibility `[0, 1]`.
    #[inline]
    fn sample_pcss(&self, pos: Vec3, normal: Vec3, px: u32, py: u32) -> f32 {
        let rel = pos - self.origin;
        let lx = rel.dot(self.right);
        let ly = rel.dot(self.up);
        let lz = rel.dot(self.dir);
        let u = lx / (2.0 * self.half_extent) + 0.5;
        let v = 0.5 - ly / (2.0 * self.half_extent);
        if u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0 { return 1.0; }

        let z_range = (self.z_max - self.z_min).max(1e-4);
        let recv_rz = 1.0 - (lz - self.z_min) / z_range;
        let ndl = normal.dot(-self.dir).clamp(0.05, 1.0);
        // Normal + slope-scaled bias in reverse-Z units
        let texel_world = (2.0 * self.half_extent) / self.size as f32;
        let bias = (texel_world * (1.2 + 2.0 * (1.0 - ndl))) / z_range;

        let phi = interleaved_gradient_noise(px, py) * TAU;
        let search_rad_uv = (self.light_radius / (2.0 * self.half_extent)).clamp(0.002, 0.04);

        // Step 1: 8-tap blocker search
        let mut blocker_sum = 0.0f32;
        let mut blocker_cnt = 0u32;
        for i in 0..8u32 {
            let d = vogel_disk_sample(i, 8, phi);
            let su = ((u + d.x * search_rad_uv) * self.size as f32).clamp(0.0, self.size as f32 - 1.0) as usize;
            let sv = ((v + d.y * search_rad_uv) * self.size as f32).clamp(0.0, self.size as f32 - 1.0) as usize;
            let occ_rz = self.depth[sv * self.size + su];
            if occ_rz > recv_rz + bias {
                blocker_sum += occ_rz;
                blocker_cnt += 1;
            }
        }
        if blocker_cnt == 0 { return 1.0; }

        // Step 2: Contact-hardening penumbra radius
        let avg_blocker_rz = blocker_sum / blocker_cnt as f32;
        let dz = (avg_blocker_rz - recv_rz).max(0.0);
        let penumbra_uv = (dz * z_range * 0.25 * (self.light_radius / (2.0 * self.half_extent))).clamp(1.2 / self.size as f32, 0.05);

        // Step 3: 16-tap Vogel-IGN PCF
        let mut lit = 0.0f32;
        for i in 0..16u32 {
            let d = vogel_disk_sample(i, 16, phi);
            let su = ((u + d.x * penumbra_uv) * self.size as f32).clamp(0.0, self.size as f32 - 1.0) as usize;
            let sv = ((v + d.y * penumbra_uv) * self.size as f32).clamp(0.0, self.size as f32 - 1.0) as usize;
            let occ_rz = self.depth[sv * self.size + su];
            if occ_rz <= recv_rz + bias {
                lit += 1.0;
            }
        }
        lit * (1.0 / 16.0)
    }
}

#[inline(always)]
fn edge_fn(ax: f32, ay: f32, bx: f32, by: f32, cx: f32, cy: f32) -> f32 {
    (cx - ax) * (by - ay) - (cy - ay) * (bx - ax)
}

/// Render using Fast / EEVEE-Lite Mode (two-level tiled V-Buffer + PCSS + Contact + LTC + MS-IBL + SSILVB + SSR).
pub fn render_fast_eevee(scene: &Scene, bvh: &SceneBvh, env: &BakedEnv, cfg: &RenderConfig) -> RenderBuffers {
    let w = cfg.width as usize;
    let h = cfg.height as usize;
    let aspect = w as f32 / h.max(1) as f32;
    let mut buf = RenderBuffers::new(cfg.width, cfg.height, scene.lights.len());
    let (cam_r, cam_u, cam_f) = scene.camera.basis();
    let half_h = (scene.camera.fov_y_deg * 0.5 * PI / 180.0).tan();
    let half_w = half_h * aspect;

    // Pass 1: Tight-frustum Reverse-Z Shadow Map for primary key light (if any)
    let shadow_map = scene.lights.first().and_then(|l| ShadowMap::build(scene, bvh, l, 512));

    // Pass 2: Parallel Vertex Transform + Frustum Clip + 64×64 Tile Binning
    let tiles_x = (w + TILE_SIZE - 1) / TILE_SIZE;
    let tiles_y = (h + TILE_SIZE - 1) / TILE_SIZE;
    const PROJ_CHUNK: usize = 4096;
    let n_chunks = bvh.tris.len().div_ceil(PROJ_CHUNK);
    let mut chunk_proj: Vec<Vec<ProjectedTri>> = (0..n_chunks).map(|_| Vec::new()).collect();
    let cp_ptr = chunk_proj.as_mut_ptr() as usize;

    parallel_for_chunks(n_chunks, |ci| {
        let start = ci * PROJ_CHUNK;
        let end = (start + PROJ_CHUNK).min(bvh.tris.len());
        let mut local_proj = Vec::with_capacity((end - start).min(1024));
        let zn = scene.camera.z_near;
        let cam_pos = scene.camera.pos;
        let shift_x = scene.camera.shift_x;
        let shift_y = scene.camera.shift_y;
        let proj = scene.camera.projection;
        let z_far = scene.camera.z_far;
        let wf = w as f32;
        let hf = h as f32;

        let to_view = |p: Vec3| -> Vec3 {
            let rel = p - cam_pos;
            Vec3::new(rel.dot(cam_r), rel.dot(cam_u), rel.dot(cam_f))
        };
        let proj_v = |v: Vec3| -> (f32, f32, f32) {
            let (ndc_x, ndc_y, rev_z) = match proj {
                CameraProjection::Perspective => {
                    let iw = 1.0 / v.z.max(zn);
                    let nx = v.x * iw / half_w - 2.0 * shift_x;
                    let ny = v.y * iw / half_h - 2.0 * shift_y;
                    (nx, ny, (zn * iw).clamp(1e-7, 1.0))
                }
                CameraProjection::Orthographic { ortho_scale } => {
                    let hw = ortho_scale * 0.5;
                    let hh = hw / aspect.max(0.01);
                    let nx = v.x / hw - 2.0 * shift_x;
                    let ny = v.y / hh - 2.0 * shift_y;
                    let rz = (1.0 - (v.z - zn) / (z_far - zn).max(1.0)).clamp(1e-7, 1.0);
                    (nx, ny, rz)
                }
            };
            (0.5 * (ndc_x + 1.0) * wf, 0.5 * (1.0 - ndc_y) * hf, rev_z)
        };

        for ti in start..end {
            let (p0, p1, p2) = bvh.tris[ti].positions(scene);
            let poly_in = [to_view(p0), to_view(p1), to_view(p2)];
            // Fast all-behind-near rejection
            if poly_in[0].z < zn && poly_in[1].z < zn && poly_in[2].z < zn {
                continue;
            }
            let mut poly = [Vec3::ZERO; 4];
            let mut n_poly = 0usize;
            for i in 0..3 {
                let a = poly_in[i];
                let b = poly_in[(i + 1) % 3];
                let a_in = a.z >= zn;
                let b_in = b.z >= zn;
                if a_in {
                    poly[n_poly] = a;
                    n_poly += 1;
                }
                if a_in != b_in {
                    let t = (zn - a.z) / (b.z - a.z);
                    poly[n_poly] = a + (b - a) * t;
                    n_poly += 1;
                }
            }
            if n_poly < 3 { continue; }

            let pv0 = proj_v(poly[0]);
            for k in 1..(n_poly - 1) {
                let pv1 = proj_v(poly[k]);
                let pv2 = proj_v(poly[k + 1]);
                let min_x = (pv0.0.min(pv1.0).min(pv2.0).floor() as i32).max(0);
                let max_x = (pv0.0.max(pv1.0).max(pv2.0).ceil() as i32).min(w as i32 - 1);
                let min_y = (pv0.1.min(pv1.1).min(pv2.1).floor() as i32).max(0);
                let max_y = (pv0.1.max(pv1.1).max(pv2.1).ceil() as i32).min(h as i32 - 1);
                if min_x > max_x || min_y > max_y { continue; }
                let area = edge_fn(pv0.0, pv0.1, pv1.0, pv1.1, pv2.0, pv2.1);
                if area.abs() < 1e-4 { continue; }

                local_proj.push(ProjectedTri {
                    sx: [pv0.0, pv1.0, pv2.0],
                    sy: [pv0.1, pv1.1, pv2.1],
                    rev_z: [pv0.2, pv1.2, pv2.2],
                    min_x, max_x, min_y, max_y,
                    tri_idx: ti as u32,
                });
            }
        }
        // SAFETY: Each chunk index `ci` is unique across worker iterations.
        unsafe {
            *(cp_ptr as *mut Vec<ProjectedTri>).add(ci) = local_proj;
        }
    });

    let total_proj: usize = chunk_proj.iter().map(Vec::len).sum();
    let mut proj_tris: Vec<ProjectedTri> = Vec::with_capacity(total_proj);
    let mut bins: Vec<Vec<u32>> = vec![Vec::new(); tiles_x * tiles_y];
    for chunk in chunk_proj {
        for pt in chunk {
            let p_idx = proj_tris.len() as u32;
            let tx0 = (pt.min_x as usize) / TILE_SIZE;
            let tx1 = (pt.max_x as usize) / TILE_SIZE;
            let ty0 = (pt.min_y as usize) / TILE_SIZE;
            let ty1 = (pt.max_y as usize) / TILE_SIZE;
            proj_tris.push(pt);
            for ty in ty0..=ty1 {
                for tx in tx0..=tx1 {
                    bins[ty * tiles_x + tx].push(p_idx);
                }
            }
        }
    }

    // Pass 3: Two-Level Tiled V-Buffer Rasterization (packed u64 = rev_z_u32 << 32 | tri_idx_plus_1)
    let vbuf: Vec<AtomicU64> = (0..w * h).map(|_| AtomicU64::new(0)).collect();
    let num_tiles = tiles_x * tiles_y;
    parallel_for_chunks(num_tiles, |tile_id| {
        let tx = tile_id % tiles_x;
        let ty = tile_id / tiles_x;
        let x0 = (tx * TILE_SIZE) as i32;
        let y0 = (ty * TILE_SIZE) as i32;
        let x1 = ((tx + 1) * TILE_SIZE).min(w) as i32 - 1;
        let y1 = ((ty + 1) * TILE_SIZE).min(h) as i32 - 1;
        // 32 KB L1-resident tile V+Z buffer
        let mut local_vz = [0u64; TILE_SIZE * TILE_SIZE];

        for &p_idx in &bins[tile_id] {
            let pt = &proj_tris[p_idx as usize];
            let bx0 = pt.min_x.max(x0);
            let bx1 = pt.max_x.min(x1);
            let by0 = pt.min_y.max(y0);
            let by1 = pt.max_y.min(y1);
            if bx0 > bx1 || by0 > by1 { continue; }

            let area = edge_fn(pt.sx[0], pt.sy[0], pt.sx[1], pt.sy[1], pt.sx[2], pt.sy[2]);
            let inv_area = 1.0 / area;
            let tri_tag = (pt.tri_idx as u64) + 1;

            for py in by0..=by1 {
                let fy = py as f32 + 0.5;
                let row_off = (py - y0) as usize * TILE_SIZE;
                for px in bx0..=bx1 {
                    let fx = px as f32 + 0.5;
                    let w0 = edge_fn(pt.sx[1], pt.sy[1], pt.sx[2], pt.sy[2], fx, fy) * inv_area;
                    let w1 = edge_fn(pt.sx[2], pt.sy[2], pt.sx[0], pt.sy[0], fx, fy) * inv_area;
                    let w2 = 1.0 - w0 - w1;
                    if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                        let rz = (w0 * pt.rev_z[0] + w1 * pt.rev_z[1] + w2 * pt.rev_z[2]).max(0.0);
                        let packed = ((rz.to_bits() as u64) << 32) | tri_tag;
                        let li = row_off + (px - x0) as usize;
                        if packed > local_vz[li] {
                            local_vz[li] = packed;
                        }
                    }
                }
            }
        }

        // Commit tile to full-frame V-Buffer
        for py in y0..=y1 {
            let row_off = (py - y0) as usize * TILE_SIZE;
            let dst_off = py as usize * w + x0 as usize;
            let len = (x1 - x0 + 1) as usize;
            for dx in 0..len {
                let v = local_vz[row_off + dx];
                if v != 0 {
                    vbuf[dst_off + dx].store(v, Ordering::Relaxed);
                }
            }
        }
    });

    // Pass 4: Deferred V-Buffer Resolve + Direct PBR + LTC Area Lights + PCSS + MS-IBL
    // Store raw view-space depth & world pos for SSILVB + Bend Contact Shadows + SSR
    let mut world_pos = vec![Vec3::ZERO; w * h];
    let mut direct_hdr = vec![Vec3::ZERO; w * h];
    let mut view_z = vec![f32::INFINITY; w * h];
    let mut light_accum_total = vec![0.0f64; scene.lights.len()];
    let mut env_accum_total = 0.0f64;

    // Parallel row bands for resolve
    let row_results: Vec<(Vec<f64>, f64, u64, u64)> = {
        use std::sync::Mutex;
        use crate::sampler::PixelPlane;
        let albedo_plane = PixelPlane::new(&mut buf.albedo);
        let alpha_plane = PixelPlane::new(&mut buf.alpha);
        let beauty_plane = PixelPlane::new(&mut buf.beauty);
        let depth_plane = PixelPlane::new(&mut buf.depth);
        let normal_plane = PixelPlane::new(&mut buf.normal);
        let obj_id_plane = PixelPlane::new(&mut buf.obj_id);
        let roughness_plane = PixelPlane::new(&mut buf.roughness);
        let wp_slice_plane = PixelPlane::new(&mut world_pos);
        let dh_slice_plane = PixelPlane::new(&mut direct_hdr);
        let vz_slice_plane = PixelPlane::new(&mut view_z);
        let stats = Mutex::new(Vec::<(Vec<f64>, f64, u64, u64)>::new());

        parallel_for_chunks(h, |y| {
            let mut row_l = vec![0.0f64; scene.lights.len()];
            let mut row_env = 0.0f64;
            let mut sh_hits = 0u64;
            let mut sh_tests = 0u64;

            // SAFETY: Each worker owns a distinct row until this pass joins.
            let start = y * w;
            let albedo = unsafe { albedo_plane.span(start, w) };
            let alpha = unsafe { alpha_plane.span(start, w) };
            let beauty = unsafe { beauty_plane.span(start, w) };
            let depth = unsafe { depth_plane.span(start, w) };
            let normal = unsafe { normal_plane.span(start, w) };
            let obj_id = unsafe { obj_id_plane.span(start, w) };
            let roughness = unsafe { roughness_plane.span(start, w) };
            let wp_slice = unsafe { wp_slice_plane.span(start, w) };
            let dh_slice = unsafe { dh_slice_plane.span(start, w) };
            let vz_slice = unsafe { vz_slice_plane.span(start, w) };
            for x in 0..w {
                let idx = y * w + x;
                let packed = vbuf[idx].load(Ordering::Relaxed);
                let ray_dir = primary_ray_dir(&scene.camera, x as f32 + 0.5, y as f32 + 0.5, w as f32, h as f32, cam_r, cam_u, cam_f, half_w, half_h);

                if packed == 0 {
                    let bg = env.eval_dir(ray_dir);
                    beauty[x] = bg;
                    dh_slice[x] = bg;
                    alpha[x] = if cfg.transparent_bg { 0.0 } else { 1.0 };
                    row_env += bg.luminance() as f64;
                    continue;
                }

                let tri_idx = ((packed & 0xFFFF_FFFF) - 1) as usize;
                let tri = &bvh.tris[tri_idx];
                let (pos, interp_n, uv, tan, z_dist, front) = reconstruct_vbuf_hit(
                    scene, tri, scene.camera.pos, ray_dir, cam_f,
                );
                let mat = &scene.materials[tri.mat_idx as usize];
                let mut sp = SurfacePoint::resolve(mat, &scene.textures, pos, tri.geom_normal(), interp_n, tan, uv, front);
                let wo = (-ray_dir).normalize();
                sp.clamp_view_normal(wo);

                wp_slice[x] = pos;
                vz_slice[x] = z_dist;
                depth[x] = z_dist;
                normal[x] = sp.shading_n;
                albedo[x] = sp.base_color;
                roughness[x] = sp.roughness;
                obj_id[x] = scene.objects[tri.obj_idx as usize].id;

                // Direct Lighting: LTC Area Lights + Sun/Point/Spot + PCSS + Shadow Terminator Bias
                let mut direct = sp.emission;
                let mut unocc_lum = 0.0f32;
                let mut occ_lum = 0.0f32;
                for (li, light) in scene.lights.iter().enumerate() {
                    let vis = if li == 0 {
                        if let Some(ref sm) = shadow_map {
                            sh_tests += 1;
                            let v = sm.sample_pcss(pos, sp.shading_n, x as u32, y as u32);
                            if v < 0.5 { sh_hits += 1; }
                            v
                        } else {
                            1.0
                        }
                    } else {
                        1.0
                    };

                    let contrib_unocc = eval_fast_light(&sp, light, wo);
                    let contrib = contrib_unocc * vis;
                    direct += contrib;
                    unocc_lum += contrib_unocc.luminance();
                    occ_lum += contrib.luminance();
                    row_l[li] += contrib.luminance() as f64;
                }

                // Multi-Scattering Split-Sum IBL (Fdez-Agüera 2019 + L2 SH + baked Hullyeah AO)
                let nov = sp.shading_n.dot(wo).clamp(0.01, 1.0);
                let r_dir = (-wo).reflect(sp.shading_n).normalize();
                let ess = ggx_ess(nov, sp.roughness);
                let f_ms = (1.0 / ess.max(0.1) - 1.0).min(3.5);

                let f0_diel = ((sp.ior - 1.0) / (sp.ior + 1.0)).powi(2) * sp.specular_weight;
                let f_spec_ibl = fresnel_f82_tint(nov, sp.base_color, sp.specular_color) * sp.metalness
                    + Vec3::splat(fresnel_dielectric(nov, 1.0, sp.ior) * sp.specular_weight) * (1.0 - sp.metalness);
                let spec_env = env.eval_specular_ibl(r_dir, sp.roughness);
                let spec_ibl = spec_env * f_spec_ibl * (Vec3::splat(ess) + (sp.base_color * sp.metalness + Vec3::splat(f0_diel * (1.0 - sp.metalness))) * f_ms);

                let diff_irrad = env.eval_irradiance_sh(sp.shading_n);
                let kd = (Vec3::ONE - f_spec_ibl) * (1.0 - sp.metalness) * (1.0 - sp.transmission_weight);
                let diff_ibl = diff_irrad * sp.base_color * kd * INV_PI;

                // Transmission approximation in Fast mode (refracted env lookup)
                let trans_ibl = if sp.transmission_weight > 1e-3 {
                    let refr = ray_dir.normalize();
                    let env_color = if sp.dispersion > 0.0 {
                        sp.refracted_environment(refr, |dir| env.eval_specular_ibl(dir, sp.roughness))
                    } else { env.eval_specular_ibl(refr, sp.roughness) };
                    env_color * sp.transmission_color * sp.transmission_weight * (1.0 - sp.metalness)
                } else {
                    Vec3::ZERO
                };

                let coat_ibl = if sp.coat_weight > 1e-3 {
                    let fc = fresnel_dielectric(nov, 1.0, sp.coat_ior) * sp.coat_weight;
                    env.eval_specular_ibl(r_dir, sp.coat_roughness) * fc
                } else {
                    Vec3::ZERO
                };

                let ibl_total = (diff_ibl + spec_ibl + trans_ibl + coat_ibl) * sp.baked_ao;
                row_env += ibl_total.luminance() as f64;

                if tri.is_shadow_catcher(scene) {
                    let ratio = if unocc_lum > 1e-5 { (occ_lum / unocc_lum).clamp(0.0, 1.0) } else { 1.0 };
                    let bg = env.eval_dir(ray_dir);
                    if cfg.transparent_bg {
                        beauty[x] = Vec3::ZERO;
                        alpha[x] = (1.0 - ratio).clamp(0.0, 1.0);
                    } else {
                        beauty[x] = bg * ratio;
                        alpha[x] = 1.0;
                    }
                    dh_slice[x] = beauty[x];
                } else {
                    let total = direct + ibl_total;
                    beauty[x] = total;
                    dh_slice[x] = total;
                }
            }
            stats.lock().unwrap().push((row_l, row_env, sh_hits, sh_tests));
        });
        stats.into_inner().unwrap()
    };

    for (rl, re, sh, st) in row_results {
        for (a, b) in light_accum_total.iter_mut().zip(rl) { *a += b; }
        env_accum_total += re;
        buf.shadow_hits += sh;
        buf.shadow_tests += st;
    }
    for (i, &v) in light_accum_total.iter().enumerate() { buf.light_energy[i] = v as f32; }
    buf.env_energy = env_accum_total as f32;

    // Pass 5: Bend Studio 1D Screen-Space Contact Shadows (eliminates CAD crevice light leaks)
    if let Some(key_light) = scene.lights.first() {
        apply_contact_shadows(&mut buf, &world_pos, &view_z, &scene.camera, key_light, w, h, aspect);
    }

    // Pass 6: Half-Res SSILVB (`u32` 32-sector visibility bitmask AO + 1-bounce colored GI)
    if cfg.ssilvb_enabled && w >= 16 && h >= 16 {
        apply_ssilvb_halfres(&mut buf, &direct_hdr, &world_pos, &view_z, w, h);
    }

    // Pass 7: Selective Half-Res Screen-Space Reflections (`roughness < 0.35`, IBL fallback)
    if cfg.ssr_enabled && w >= 16 && h >= 16 {
        apply_selective_ssr(&mut buf, &direct_hdr, &world_pos, &view_z, &scene.camera, w, h, aspect);
    }

    buf
}

#[inline(always)]
fn primary_ray_dir(
    cam: &Camera,
    px: f32,
    py: f32,
    w: f32,
    h: f32,
    r: Vec3,
    u: Vec3,
    f: Vec3,
    half_w: f32,
    half_h: f32,
) -> Vec3 {
    let ndc_x = 2.0 * (px / w) - 1.0 + 2.0 * cam.shift_x;
    let ndc_y = 1.0 - 2.0 * (py / h) + 2.0 * cam.shift_y;
    (f + r * (ndc_x * half_w) + u * (ndc_y * half_h)).normalize()
}

/// Analytic V-Buffer ray-triangle reconstruction (exact perspective-correct barycentrics & depth).
#[inline]
fn reconstruct_vbuf_hit(
    scene: &Scene,
    tri: &WorldTri,
    ray_o: Vec3,
    ray_d: Vec3,
    cam_f: Vec3,
) -> (Vec3, Vec3, Vec2, [f32; 4], f32, bool) {
    let (p0, p1, p2) = tri.positions(scene);
    let e1 = p1 - p0;
    let e2 = p2 - p0;
    let pvec = ray_d.cross(e2);
    let det = e1.dot(pvec);
    let inv_det = if det.abs() > 1e-12 { 1.0 / det } else { 0.0 };
    let tvec = ray_o - p0;
    let u = (tvec.dot(pvec) * inv_det).clamp(0.0, 1.0);
    let qvec = tvec.cross(e1);
    let v = (ray_d.dot(qvec) * inv_det).clamp(0.0, 1.0 - u);
    let w = (1.0 - u - v).max(0.0);
    let t = (e2.dot(qvec) * inv_det).max(1e-4);

    let pos = p0 * w + p1 * u + p2 * v;
    let (n, uv, tan) = tri.interp_shading(scene, u, v);
    let view_z = (pos - ray_o).dot(cam_f).max(t * 0.1);
    let front = ray_d.dot(tri.geom_normal()) <= 0.0;
    (pos, n, uv, tan, view_z, front)
}

/// Evaluate analytical direct lighting (with LTC polygonal softboxes & Blender 4.5 Shadow Terminator Bias).
pub(crate) fn eval_fast_light(sp: &SurfacePoint, light: &Light, wo: Vec3) -> Vec3 {
    match light.kind {
        LightKind::Sun { .. } => {
            let wi = (-light.dir).normalize();
            let ndl = sp.shading_n.dot(wi);
            if ndl <= 0.0 { return Vec3::ZERO; }
            let term = shadow_terminator_factor(sp.geom_n, sp.shading_n, wi);
            eval_bsdf(sp, wo, wi) * (light.color * light.power) * (ndl * term)
        }
        LightKind::Point { .. } => {
            let to_l = light.pos - sp.pos;
            let dist2 = to_l.len_sq().max(1e-4);
            let wi = to_l * (1.0 / dist2.sqrt());
            let ndl = sp.shading_n.dot(wi);
            if ndl <= 0.0 { return Vec3::ZERO; }
            let term = shadow_terminator_factor(sp.geom_n, sp.shading_n, wi);
            eval_bsdf(sp, wo, wi) * (light.radiance() / dist2) * (ndl * term)
        }
        LightKind::Spot { outer_angle_rad, blend, .. } => {
            let to_l = light.pos - sp.pos;
            let dist2 = to_l.len_sq().max(1e-4);
            let wi = to_l * (1.0 / dist2.sqrt());
            let ndl = sp.shading_n.dot(wi);
            if ndl <= 0.0 { return Vec3::ZERO; }
            let cos_spot = (-wi).dot(light.dir.normalize());
            let cos_outer = (outer_angle_rad * 0.5).cos();
            let cos_inner = (outer_angle_rad * 0.5 * (1.0 - blend.clamp(0.0, 0.99))).cos();
            let spot = ((cos_spot - cos_outer) / (cos_inner - cos_outer).max(1e-4)).clamp(0.0, 1.0);
            let term = shadow_terminator_factor(sp.geom_n, sp.shading_n, wi);
            eval_bsdf(sp, wo, wi) * (light.radiance() / dist2) * (ndl * spot * spot * term)
        }
        LightKind::AreaRect { size_x, size_y, .. } => {
            // Heitz & Hill (SIGGRAPH 2016) LTC Vector Form Factor + Proxy-Sphere Horizon Clip
            let (lr, lu, ln) = light.area_frame();
            let hx = lr * (size_x * 0.5);
            let hy = lu * (size_y * 0.5);
            let corners = [
                light.pos - hx - hy - sp.pos,
                light.pos + hx - hy - sp.pos,
                light.pos + hx + hy - sp.pos,
                light.pos - hx + hy - sp.pos,
            ];
            let to_c = light.pos - sp.pos;
            if (-to_c).dot(ln) <= 0.0 { return Vec3::ZERO; }

            // Exact cosine irradiance via polygonal vector form factor F = sum (theta/sin(theta)) (v1 x v2)
            let mut f_vec = Vec3::ZERO;
            for i in 0..4 {
                let v1 = corners[i].normalize();
                let v2 = corners[(i + 1) & 3].normalize();
                let cos_t = v1.dot(v2).clamp(-0.9999, 0.9999);
                let theta = cos_t.acos();
                let sin_t = (1.0 - cos_t * cos_t).max(1e-6).sqrt();
                f_vec += v1.cross(v2) * (theta / sin_t);
            }
            let f_len = f_vec.len();
            if f_len < 1e-6 { return Vec3::ZERO; }
            // Hill & Heitz algebraic proxy-sphere horizon clip (0 KB 2nd LUT!)
            let f_z = f_vec.dot(sp.shading_n) / f_len;
            let form_diff = ((f_len * f_len + f_z * f_len) / (f_len + 1.0)).max(0.0) * (0.5 * INV_PI);

            // Closest representative point on rectangle for crisp specular softbox highlight
            let r_dir = (-wo).reflect(sp.shading_n).normalize();
            let denom = r_dir.dot(ln);
            let rep_pt = if denom.abs() > 1e-4 {
                let t = (light.pos - sp.pos).dot(ln) / denom;
                let hit = sp.pos + r_dir * t.max(0.0);
                let rel = hit - light.pos;
                let cx = rel.dot(lr).clamp(-size_x * 0.5, size_x * 0.5);
                let cy = rel.dot(lu).clamp(-size_y * 0.5, size_y * 0.5);
                light.pos + lr * cx + lu * cy
            } else {
                light.pos
            };
            let wi_spec = (rep_pt - sp.pos).normalize();
            let ndl_s = sp.shading_n.dot(wi_spec).max(0.0);
            let solid_ang = (form_diff * PI).min(2.0 * PI);
            let rad = light.radiance();

            // Karis (UE4 2013) roughness-broadened representative-point energy conservation:
            // prevents smooth clearcoat/metal lobes from exploding when multiplied by area solid_ang!
            let dist_rep = (rep_pt - sp.pos).len().max(0.2);
            let light_ang_r = (0.35 * (size_x + size_y) / dist_rep).clamp(0.02, 0.8);
            let mut sp_area = *sp;
            let a_base = (sp.roughness * sp.roughness).max(0.002);
            let a_eff = (a_base + light_ang_r * 0.5).clamp(0.04, 1.0);
            sp_area.roughness = a_eff.sqrt();
            sp_area.alpha_x = sp.alpha_x.max(a_eff);
            sp_area.alpha_y = sp.alpha_y.max(a_eff);
            sp_area.coat_roughness = sp.coat_roughness.max(a_eff.sqrt() * 0.65);

            // Combine analytical LTC diffuse + energy-normalized softbox specular
            let diff_c = sp.base_color * ((1.0 - sp.metalness) * (1.0 - sp.transmission_weight) * form_diff);
            let full_spec = if ndl_s > 1e-4 {
                let total_f = eval_bsdf(&sp_area, wo, wi_spec);
                let pure_diff = sp.base_color * ((1.0 - sp.metalness) * (1.0 - sp.transmission_weight) * INV_PI);
                let norm = (a_base / a_eff).clamp(0.05, 1.0);
                // Specular integral over area light cannot exceed 1.0 * Fresnel * rad
                ((total_f - pure_diff).max(Vec3::ZERO) * (ndl_s * solid_ang * norm.sqrt())).min(Vec3::splat(1.2))
            } else {
                Vec3::ZERO
            };
            (diff_c + full_spec) * rad
        }
        LightKind::AreaDisk { radius, .. } => {
            let (_lr, _lu, ln) = light.area_frame();
            let to_c = light.pos - sp.pos;
            let dist2 = to_c.len_sq().max(1e-4);
            let wi = to_c * (1.0 / dist2.sqrt());
            let ndl = sp.shading_n.dot(wi).max(0.0);
            let cos_l = (-wi).dot(ln).max(0.0);
            if ndl <= 0.0 || cos_l <= 0.0 { return Vec3::ZERO; }
            let solid_ang = (PI * radius * radius * cos_l / (dist2 + radius * radius)).min(2.0 * PI);
            eval_bsdf(sp, wo, wi) * light.radiance() * (ndl * solid_ang)
        }
    }
}

/// Blender 4.5 smooth Shadow Terminator Bias (prevents dark banding on faceted/CAD silhouettes).
#[inline(always)]
fn shadow_terminator_factor(geom_n: Vec3, shading_n: Vec3, wi: Vec3) -> f32 {
    let gn_l = geom_n.dot(wi);
    if gn_l <= 0.0 {
        let sn_l = shading_n.dot(wi).max(0.0);
        return (sn_l * 4.0).clamp(0.0, 1.0);
    }
    1.0
}

/// Bend Studio-style 1D Screen-Space Contact Shadows (parallel row workers).
fn apply_contact_shadows(
    buf: &mut RenderBuffers,
    world_pos: &[Vec3],
    view_z: &[f32],
    cam: &Camera,
    light: &Light,
    w: usize,
    h: usize,
    aspect: f32,
) {
    let wf = w as f32;
    let hf = h as f32;
    let mut shadow_mask = vec![1.0f32; w * h];
    let sm_ptr = shadow_mask.as_mut_ptr() as usize;
    let obj_id = &buf.obj_id;
    let normal = &buf.normal;

    parallel_for_chunks(h, |y| {
        let row_out = unsafe { std::slice::from_raw_parts_mut((sm_ptr as *mut f32).add(y * w), w) };
        for x in 0..w {
            let idx = y * w + x;
            if obj_id[idx] == 0 { continue; }
            let p = world_pos[idx];
            let l_dir = match light.kind {
                LightKind::Sun { .. } => (-light.dir).normalize(),
                _ => (light.pos - p).normalize(),
            };
            if normal[idx].dot(l_dir) <= 0.05 { continue; }
            let step_world = (view_z[idx] * 0.012).clamp(0.004, 0.08);
            let jitter = interleaved_gradient_noise(x as u32, y as u32);
            for s in 1..=8 {
                let sample_p = p + l_dir * (step_world * (s as f32 + jitter * 0.5));
                let Some((u, v, sz)) = cam.project_point(sample_p, aspect) else { break };
                let sx = (u * wf) as i32;
                let sy = (v * hf) as i32;
                if sx < 0 || sx >= w as i32 || sy < 0 || sy >= h as i32 { break; }
                let dz = sz - view_z[sy as usize * w + sx as usize];
                if dz > step_world * 0.6 && dz < step_world * 5.0 {
                    row_out[x] = 0.35;
                    break;
                }
            }
        }
    });

    for i in 0..w * h {
        if shadow_mask[i] < 0.99 {
            buf.beauty[i] *= shadow_mask[i];
        }
    }
}

/// Half-Res SSILVB (Therrien, Levesque & Gilet 2023 / Blender EEVEE Next PR #118924):
/// Computes `u32` 32-sector visibility bitmask AO + 1-bounce colored indirect diffuse GI in parallel,
/// then bilaterally upsamples to full resolution.
fn apply_ssilvb_halfres(
    buf: &mut RenderBuffers,
    direct_hdr: &[Vec3],
    world_pos: &[Vec3],
    view_z: &[f32],
    w: usize,
    h: usize,
) {
    let hw = (w / 2).max(1);
    let hh = (h / 2).max(1);
    let mut ao_half = vec![1.0f32; hw * hh];
    let mut gi_half = vec![Vec3::ZERO; hw * hh];

    const SECTORS: u32 = 32;
    const SLICES: usize = 2;
    const STEPS: usize = 5;

    let ao_ptr = ao_half.as_mut_ptr() as usize;
    let gi_ptr = gi_half.as_mut_ptr() as usize;
    let obj_id = &buf.obj_id;
    let normal = &buf.normal;

    parallel_for_chunks(hh, |hy| {
        let fy = (hy * 2).min(h - 1);
        let ao_row = unsafe { std::slice::from_raw_parts_mut((ao_ptr as *mut f32).add(hy * hw), hw) };
        let gi_row = unsafe { std::slice::from_raw_parts_mut((gi_ptr as *mut Vec3).add(hy * hw), hw) };
        for hx in 0..hw {
            let fx = (hx * 2).min(w - 1);
            let idx = fy * w + fx;
            if obj_id[idx] == 0 { continue; }
            let p = world_pos[idx];
            let n = normal[idx];
            let z = view_z[idx];
            let base_rad_px = ((w as f32 * 0.045) / z.max(0.5)).clamp(4.0, 28.0);
            let rot = interleaved_gradient_noise(hx as u32, hy as u32) * PI;

            let mut vis_sum = 0.0f32;
            let mut gi_sum = Vec3::ZERO;

            for sl in 0..SLICES {
                let ang = rot + (sl as f32) * (PI / SLICES as f32);
                let dx = ang.cos();
                let dy = ang.sin();
                let mut bitmask = 0u32;

                for side in [-1.0f32, 1.0f32] {
                    for st in 1..=STEPS {
                        let t = (st as f32 / STEPS as f32).powf(1.35);
                        let sx = (fx as f32 + side * dx * base_rad_px * t) as i32;
                        let sy = (fy as f32 + side * dy * base_rad_px * t) as i32;
                        if sx < 0 || sx >= w as i32 || sy < 0 || sy >= h as i32 { break; }
                        let si = sy as usize * w + sx as usize;
                        if obj_id[si] == 0 { continue; }
                        let diff = world_pos[si] - p;
                        let d2 = diff.len_sq();
                        if d2 < 1e-6 || d2 > (z * 0.65).powi(2) { continue; }
                        let dir = diff * (1.0 / d2.sqrt());
                        let cos_h = dir.dot(n).clamp(-1.0, 1.0);
                        if cos_h <= 0.02 { continue; }

                        let elev = (cos_h.clamp(0.0, 1.0)).asin() / (PI * 0.5);
                        let b_start = if side > 0.0 { 16 } else { 0 };
                        let sector = ((elev * 15.0) as u32).min(15);
                        let lo = sector.saturating_sub(3);
                        let span_mask = ((1u32 << (sector - lo + 1)) - 1) << (b_start + lo);
                        let newly_lit = span_mask & !bitmask;
                        if newly_lit != 0 {
                            bitmask |= span_mask;
                            let sector_w = (newly_lit.count_ones() as f32) / SECTORS as f32;
                            let facing = normal[si].dot(-dir).max(0.0);
                            gi_sum += direct_hdr[si] * (sector_w * cos_h * facing * 0.65);
                        }
                    }
                }
                let occ = bitmask.count_ones() as f32 / SECTORS as f32;
                vis_sum += 1.0 - occ;
            }
            ao_row[hx] = (vis_sum / SLICES as f32).clamp(0.18, 1.0);
            gi_row[hx] = gi_sum / SLICES as f32;
        }
    });

    // 4-tap bilateral upsample + GTAO multi-bounce albedo polynomial (parallel rows)
    let beauty_ptr = buf.beauty.as_mut_ptr() as usize;
    let albedo = &buf.albedo;
    let obj_id = &buf.obj_id;
    parallel_for_chunks(h, |y| {
        let hy0 = (y / 2).min(hh - 1);
        let hy1 = (hy0 + 1).min(hh - 1);
        let brow = unsafe { std::slice::from_raw_parts_mut((beauty_ptr as *mut Vec3).add(y * w), w) };
        for x in 0..w {
            let idx = y * w + x;
            if obj_id[idx] == 0 { continue; }
            let hx0 = (x / 2).min(hw - 1);
            let hx1 = (hx0 + 1).min(hw - 1);
            let z0 = view_z[idx];
            let mut ao_acc = 0.0f32;
            let mut gi_acc = Vec3::ZERO;
            let mut w_acc = 0.0f32;
            for &(tx, ty) in &[(hx0, hy0), (hx1, hy0), (hx0, hy1), (hx1, hy1)] {
                let fi = (ty * 2).min(h - 1) * w + (tx * 2).min(w - 1);
                let dz = (z0 - view_z[fi]).abs();
                let bw = 1.0 / (1.0 + dz * 4.0);
                ao_acc += ao_half[ty * hw + tx] * bw;
                gi_acc += gi_half[ty * hw + tx] * bw;
                w_acc += bw;
            }
            let ao = (ao_acc / w_acc.max(1e-5)).clamp(0.18, 1.0);
            let gi = gi_acc / w_acc.max(1e-5);
            let alb = albedo[idx];
            let a_col = alb * 2.0404 - Vec3::splat(0.3324);
            let b_col = alb * -4.7951 + Vec3::splat(0.6417);
            let c_col = alb * 2.7552 + Vec3::splat(0.6903);
            let mb_ao = (Vec3::splat(ao) * (Vec3::splat(ao) * (Vec3::splat(ao) * a_col + b_col) + c_col)).clamp(0.2, 1.0);
            brow[x] = brow[x] * mb_ao + gi * alb * 0.45;
        }
    });
}

/// Selective Screen-Space Reflections for smooth glossy/metallic surfaces (`roughness < 0.35`, parallel rows).
fn apply_selective_ssr(
    buf: &mut RenderBuffers,
    direct_hdr: &[Vec3],
    world_pos: &[Vec3],
    view_z: &[f32],
    cam: &Camera,
    w: usize,
    h: usize,
    aspect: f32,
) {
    let wf = w as f32;
    let hf = h as f32;
    let beauty_ptr = buf.beauty.as_mut_ptr() as usize;
    let obj_id = &buf.obj_id;
    let roughness = &buf.roughness;
    let normal = &buf.normal;
    let albedo = &buf.albedo;

    parallel_for_chunks(h, |y| {
        let brow = unsafe { std::slice::from_raw_parts_mut((beauty_ptr as *mut Vec3).add(y * w), w) };
        for x in 0..w {
            let idx = y * w + x;
            if obj_id[idx] == 0 || roughness[idx] >= 0.35 { continue; }
            let p = world_pos[idx];
            let n = normal[idx];
            let v = (cam.pos - p).normalize();
            let r = (-v).reflect(n).normalize();
            let step = (view_z[idx] * 0.035).clamp(0.02, 0.25);
            let mut hit_col = None;
            for s in 1..=14 {
                let sp = p + r * (step * s as f32);
                let Some((u, v_uv, sz)) = cam.project_point(sp, aspect) else { break };
                let sx = (u * wf) as i32;
                let sy = (v_uv * hf) as i32;
                if sx < 0 || sx >= w as i32 || sy < 0 || sy >= h as i32 { break; }
                let si = sy as usize * w + sx as usize;
                let dz = sz - view_z[si];
                if dz > 0.0 && dz < step * 2.5 && obj_id[si] != 0 {
                    let edge = (u.min(1.0 - u).min(v_uv).min(1.0 - v_uv) * 8.0).clamp(0.0, 1.0);
                    hit_col = Some((direct_hdr[si], edge));
                    break;
                }
            }
            if let Some((col, edge)) = hit_col {
                let nov = n.dot(v).clamp(0.01, 1.0);
                let f = fresnel_dielectric(nov, 1.0, 1.5).max(0.25);
                let smooth_w = (1.0 - roughness[idx] / 0.35).clamp(0.0, 1.0);
                let blend = (f * smooth_w * edge * 0.55).clamp(0.0, 0.65);
                brow[x] = brow[x].lerp(col * albedo[idx].max(Vec3::splat(0.35)), blend);
            }
        }
    });
}
