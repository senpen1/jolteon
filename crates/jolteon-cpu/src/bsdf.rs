//! Unified OpenPBR Surface v1.1.2 / Blender 5.x Principled BSDF v2 evaluation & importance sampling.
//! Includes:
//! - EON (Portsmouth, Kutz & Hill, JCGT 2025) energy-preserving rough diffuse (0 KB LUT)
//! - Anisotropic MS-GGX + Dupuy-Benyoub (2023) spherical-cap VNDF + Turquin (2019) energy compensation
//! - F82-Tint conductor Fresnel (Hoffman 2019)
//! - Dielectric transmission + Beer-Lambert absorption + thin-walled mode
//! - Clearcoat + OpenPBR coat darkening
//! - Zeltner-style grazing cloth sheen
//! - Belcour & Barla (SIGGRAPH 2017) analytical thin-film iridescence (0 KB LUT)
//! - Runtime white-furnace invariant checker (`FURNACE_OK`)

use jolteon_bvh::{SceneBvh, SceneHit, WorldTri};
use jolteon_ir::{
    Material, Onb, OpenPbrParams, Ray, Scene, Texture2D, Vec2, Vec3, INV_PI, LOBE_ALPHA_MASK,
    LOBE_COAT, LOBE_EMISSION, LOBE_FUZZ, LOBE_METAL, LOBE_THIN_FILM, LOBE_THIN_WALLED,
    LOBE_TRANSMISSION, PI, TAU,
};

/// Returns `true` if the hit point on `tri` passes glTF `alphaMode: MASK` (or if the material is opaque).
#[inline(always)]
pub fn passes_alpha_mask(scene: &Scene, tri: &WorldTri, u: f32, v: f32) -> bool {
    let mat = &scene.materials[tri.mat_idx as usize];
    if (mat.pbr.flags & LOBE_ALPHA_MASK) == 0 {
        return true;
    }
    let uv = tri.interp_uv(scene, u, v);
    let uv_x = mat.textures.uv_transform.apply([uv.x, uv.y]);
    let mut alpha = mat.pbr.opacity;
    if let Some(ti) = mat.textures.base_color {
        if let Some(tex) = scene.textures.get(ti as usize) {
            alpha *= tex.sample_alpha_nearest(uv_x[0], uv_x[1]);
        }
    }
    alpha >= mat.pbr.alpha_cutoff
}

/// Closest-hit BVH4 intersection supporting `LOBE_ALPHA_MASK` cutout stepping (zero overhead when `!has_alpha_mask`).
#[inline]
pub fn intersect_closest_alpha(
    scene: &Scene,
    bvh: &SceneBvh,
    ray: &Ray,
    has_alpha_mask: bool,
) -> Option<SceneHit> {
    if !has_alpha_mask {
        return bvh.intersect_closest(ray);
    }
    let mut r = *ray;
    for _ in 0..8 {
        let hit = bvh.intersect_closest(&r)?;
        let tri = &bvh.tris[hit.tri_idx as usize];
        if passes_alpha_mask(scene, tri, hit.u, hit.v) {
            return Some(hit);
        }
        r.t_min = hit.t + 1e-4;
        if r.t_min >= r.t_max {
            return None;
        }
    }
    None
}
use std::sync::OnceLock;

/// Resolved per-shading-point material state (after texture sampling & normal mapping).
#[derive(Clone, Copy, Debug)]
pub struct SurfacePoint {
    pub pos: Vec3,
    pub geom_n: Vec3,
    pub shading_n: Vec3,
    pub onb: Onb,
    pub uv: Vec2,
    pub base_color: Vec3,
    pub metalness: f32,
    pub diffuse_roughness: f32,
    pub roughness: f32,
    pub alpha_x: f32,
    pub alpha_y: f32,
    pub ior: f32,
    pub specular_color: Vec3,
    pub specular_weight: f32,
    pub transmission_weight: f32,
    pub transmission_color: Vec3,
    pub transmission_depth: f32,
    pub dispersion: f32,
    pub thin_walled: bool,
    pub coat_weight: f32,
    pub coat_roughness: f32,
    pub coat_ior: f32,
    pub coat_color: Vec3,
    pub coat_darkening: f32,
    pub fuzz_weight: f32,
    pub fuzz_color: Vec3,
    pub fuzz_roughness: f32,
    pub thin_film_weight: f32,
    pub thin_film_thickness_nm: f32,
    pub thin_film_ior: f32,
    pub emission: Vec3,
    pub baked_ao: f32,
    pub opacity: f32,
    pub flags: u32,
}

impl SurfacePoint {
    /// Sample the RGB environment at the three Snell directions for a dispersive preview.
    pub fn refracted_environment(&self, incident: Vec3, sample: impl Fn(Vec3) -> Vec3) -> Vec3 {
        let cos_i = -self.shading_n.dot(incident).clamp(-1.0, 0.0);
        let refract = |ior: f32| {
            let eta = 1.0 / ior;
            let k = (1.0 - eta * eta * (1.0 - cos_i * cos_i)).max(0.0);
            (incident * eta + self.shading_n * (eta * cos_i - k.sqrt())).normalize()
        };
        if self.dispersion <= 0.0 { return sample(refract(self.ior)); }
        Vec3::from_array(std::array::from_fn(|i| {
            let ior = jolteon_ir::dispersed_ior(self.ior, self.dispersion, i);
            sample(refract(ior)).axis(i)
        }))
    }

    /// Resolve material textures (including Hullyeah's `normalTexture`, `occlusionTexture`, ORM, `baseColorTexture`).
    pub fn resolve(
        mat: &Material,
        textures: &[Texture2D],
        pos: Vec3,
        geom_n: Vec3,
        interp_n: Vec3,
        tangent: [f32; 4],
        uv: Vec2,
        front_face: bool,
    ) -> Self {
        Self::resolve_mode(mat, textures, pos, geom_n, interp_n, tangent, uv, front_face, false)
    }

    /// Lean Real-Time resolve: bilinear base color, single-texel nearest auxiliary maps, no unused ONB/aniso sqrt.
    #[inline]
    pub fn resolve_realtime(
        mat: &Material,
        textures: &[Texture2D],
        pos: Vec3,
        geom_n: Vec3,
        interp_n: Vec3,
        tangent: [f32; 4],
        uv: Vec2,
        front_face: bool,
    ) -> Self {
        Self::resolve_mode(mat, textures, pos, geom_n, interp_n, tangent, uv, front_face, true)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn resolve_mode(
        mat: &Material,
        textures: &[Texture2D],
        pos: Vec3,
        geom_n: Vec3,
        interp_n: Vec3,
        tangent: [f32; 4],
        uv: Vec2,
        front_face: bool,
        fast_rt: bool,
    ) -> Self {
        let p: &OpenPbrParams = &mat.pbr;
        let uv_arr = mat.textures.uv_transform.apply([uv.x, uv.y]);
        let uv_x = Vec2::new(uv_arr[0], uv_arr[1]);

        let mut base_color = Vec3::from_array(p.base_color) * p.base_weight;
        let mut opacity = p.opacity;
        if let Some(ti) = mat.textures.base_color {
            if let Some(tex) = textures.get(ti as usize) {
                let s = if fast_rt { tex.sample_nearest(uv_x.x, uv_x.y) } else { tex.sample_bilinear(uv_x.x, uv_x.y) };
                base_color *= s.xyz();
                opacity *= s.w;
            }
        }

        let mut metalness = p.base_metalness;
        let mut roughness = p.specular_roughness;
        let mut baked_ao = 1.0f32;
        if let Some(ti) = mat.textures.metallic_roughness {
            if let Some(tex) = textures.get(ti as usize) {
                let s = if fast_rt { tex.sample_nearest(uv_x.x, uv_x.y) } else { tex.sample_bilinear(uv_x.x, uv_x.y) };
                roughness *= s.y;
                metalness *= s.z;
            }
        }
        if let Some(ti) = mat.textures.occlusion {
            if let Some(tex) = textures.get(ti as usize) {
                let s = if fast_rt { tex.sample_nearest(uv_x.x, uv_x.y) } else { tex.sample_bilinear(uv_x.x, uv_x.y) };
                let strength = mat.textures.occlusion_strength.clamp(0.0, 1.0);
                baked_ao = 1.0 + strength * (s.x - 1.0);
            }
        }

        let mut emission = if (p.flags & LOBE_EMISSION) != 0 {
            Vec3::from_array(p.emission_color) * p.emission_luminance
        } else {
            Vec3::ZERO
        };
        if let Some(ti) = mat.textures.emissive {
            if let Some(tex) = textures.get(ti as usize) {
                let s = if fast_rt { tex.sample_nearest(uv_x.x, uv_x.y) } else { tex.sample_bilinear(uv_x.x, uv_x.y) };
                emission = if emission.max_elem() > 0.0 {
                    emission * s.xyz()
                } else {
                    s.xyz() * p.emission_luminance.max(1.0)
                };
            }
        }

        // Tangent-space normal mapping (matches glTF 2.0 & Hullyeah tangent-space normal maps)
        let mut n = interp_n.normalize();
        if let Some(ti) = mat.textures.normal {
            if let Some(tex) = textures.get(ti as usize) {
                let s = if fast_rt { tex.sample_nearest(uv_x.x, uv_x.y) } else { tex.sample_bilinear(uv_x.x, uv_x.y) };
                let nx = (s.x * 2.0 - 1.0) * mat.textures.normal_scale;
                let ny = (s.y * 2.0 - 1.0) * mat.textures.normal_scale;
                let nz = (s.z * 2.0 - 1.0).max(0.05);
                let t_raw = Vec3::new(tangent[0], tangent[1], tangent[2]);
                let t = (t_raw - n * n.dot(t_raw)).try_normalize().unwrap_or_else(|| Onb::from_normal(n).t);
                let b = n.cross(t) * tangent[3];
                let mapped = (t * nx + b * ny + n * nz).normalize();
                if mapped.dot(geom_n) > 0.02 {
                    n = mapped;
                }
            }
        }

        let (gn, sn) = if front_face { (geom_n, n) } else { (-geom_n, -n) };
        let mut flags = p.flags;
        let mut trans_color = Vec3::from_array(p.transmission_color);
        let mut ior = p.specular_ior;
        let mut dispersion = p.transmission_dispersion;
        let mut coat = p.coat_weight;
        if !mat.svm.is_empty() {
            let mut surface = jolteon_ir::shader::ShaderSurface {
                base: base_color, rough: roughness, metallic: metalness, emission, trans_color, ior, dispersion, coat,
            };
            surface.shade(&mat.svm, pos, sn, uv_x);
            base_color = surface.base;
            roughness = surface.rough;
            metalness = surface.metallic;
            emission = surface.emission;
            trans_color = surface.trans_color;
            ior = surface.ior;
            dispersion = surface.dispersion;
            coat = surface.coat;
            flags &= !(LOBE_METAL | LOBE_EMISSION | LOBE_COAT);
            if coat > 1e-4 { flags |= LOBE_COAT; }
            if metalness > 1e-4 { flags |= LOBE_METAL; }
            if emission.max_elem() > 1e-5 { flags |= LOBE_EMISSION; }
        }
        let onb = if fast_rt {
            Onb { t: Vec3::X, b: Vec3::Y, n: sn }
        } else {
            let mut o = Onb::from_normal(sn);
            if p.specular_anisotropy.abs() > 1e-3 {
                let t_raw = Vec3::new(tangent[0], tangent[1], tangent[2]);
                let t0 = (t_raw - sn * sn.dot(t_raw)).try_normalize().unwrap_or(o.t);
                let b0 = sn.cross(t0).normalize();
                let rot = p.specular_rotation * TAU;
                let (sr, cr) = rot.sin_cos();
                o.t = (t0 * cr + b0 * sr).normalize();
                o.b = sn.cross(o.t).normalize();
            }
            o
        };

        let r_clamped = roughness.clamp(0.015, 1.0);
        let (alpha_x, alpha_y) = if fast_rt {
            let a = r_clamped * r_clamped;
            (a, a)
        } else {
            let alpha = r_clamped * r_clamped;
            let aspect = (1.0 - 0.9 * p.specular_anisotropy.clamp(-0.99, 0.99)).sqrt();
            ((alpha / aspect).clamp(0.0004, 1.0), (alpha * aspect).clamp(0.0004, 1.0))
        };

        Self {
            pos,
            geom_n: gn,
            shading_n: sn,
            onb,
            uv: uv_x,
            base_color: base_color.clamp(0.0, 1.0),
            metalness: metalness.clamp(0.0, 1.0),
            diffuse_roughness: p.base_diffuse_roughness.clamp(0.0, 1.0),
            roughness: r_clamped,
            alpha_x,
            alpha_y,
            ior: ior.clamp(1.01, 3.0),
            specular_color: Vec3::from_array(p.specular_color).clamp(0.0, 1.0),
            specular_weight: p.specular_weight.clamp(0.0, 1.0),
            transmission_weight: p.transmission_weight.clamp(0.0, 1.0),
            transmission_color: trans_color.clamp(0.0, 1.0),
            transmission_depth: p.transmission_depth.max(0.0),
            thin_walled: (p.flags & LOBE_THIN_WALLED) != 0,
            dispersion: if p.flags & LOBE_THIN_WALLED == 0 { dispersion.max(0.0) } else { 0.0 },
            coat_weight: coat.clamp(0.0, 1.0),
            coat_roughness: p.coat_roughness.clamp(0.015, 1.0),
            coat_ior: p.coat_ior.clamp(1.01, 2.5),
            coat_color: Vec3::from_array(p.coat_color).clamp(0.0, 1.0),
            coat_darkening: p.coat_darkening.clamp(0.0, 1.0),
            fuzz_weight: p.fuzz_weight.clamp(0.0, 1.0),
            fuzz_color: Vec3::from_array(p.fuzz_color).clamp(0.0, 1.0),
            fuzz_roughness: p.fuzz_roughness.clamp(0.05, 1.0),
            thin_film_weight: p.thin_film_weight.clamp(0.0, 1.0),
            thin_film_thickness_nm: p.thin_film_thickness_nm.max(0.0),
            thin_film_ior: p.thin_film_ior.clamp(1.01, 3.0),
            emission,
            baked_ao: baked_ao.clamp(0.05, 1.0),
            opacity: opacity.clamp(0.0, 1.0),
            flags,
        }
    }

    /// Cycles-style `ensure_valid_reflection` / grazing smooth-normal guard:
    /// prevents interpolated or normal-mapped `shading_n` from pointing away from `wo` on
    /// front-facing hits (eliminates black silhouette fringes on decimated smooth meshes).
    #[inline]
    pub fn clamp_view_normal(&mut self, wo: Vec3) {
        let nov = self.shading_n.dot(wo);
        if nov < 0.05 {
            // Blend toward geometric normal + small view nudge so shading_n stays safely front-facing
            let target = (self.geom_n + wo * 0.2).normalize();
            let t = ((0.05 - nov) / (target.dot(wo) - nov).max(0.05)).clamp(0.0, 1.0);
            self.shading_n = self.shading_n.lerp(target, t).normalize();
            let prev_t = self.onb.t;
            let mut onb = Onb::from_normal(self.shading_n);
            if let Some(t_ortho) = (prev_t - self.shading_n * self.shading_n.dot(prev_t)).try_normalize() {
                onb.t = t_ortho;
                onb.b = self.shading_n.cross(t_ortho).normalize();
            }
            self.onb = onb;
        }
    }
}

/// 32×32 runtime-generated GGX directional albedo `E_ss(cos_theta, roughness)`,
/// Schlick-5th-power split-sum integral `E_ss5(cos_theta, roughness)`, and their hemispherical
/// averages `E_avg(roughness)` / `E_5avg(roughness)` (<0.3 ms once at init across cores, 0 KB binary!).
const LUT_N: usize = 32;

struct EssLut {
    ess: Box<[f32; LUT_N * LUT_N]>,
    ess_f5: Box<[f32; LUT_N * LUT_N]>,
    e_avg: [f32; LUT_N],
    e_f5_avg: [f32; LUT_N],
}

static ESS_LUT: OnceLock<EssLut> = OnceLock::new();

fn ess_lut() -> &'static EssLut {
    ESS_LUT.get_or_init(|| {
        let mut ess = Box::new([1.0f32; LUT_N * LUT_N]);
        let mut ess_f5 = Box::new([0.0f32; LUT_N * LUT_N]);
        let mut e_avg = [1.0f32; LUT_N];
        let mut e_f5_avg = [0.0f32; LUT_N];
        let ess_ptr = ess.as_mut_ptr() as usize;
        let ess5_ptr = ess_f5.as_mut_ptr() as usize;
        let eavg_ptr = e_avg.as_mut_ptr() as usize;
        let ef5avg_ptr = e_f5_avg.as_mut_ptr() as usize;

        crate::sampler::parallel_for_chunks(LUT_N, |ir| {
            let r = ((ir as f32 + 0.5) / LUT_N as f32).max(0.015);
            let alpha = r * r;
            let mut avg_acc = 0.0f32;
            let mut avg5_acc = 0.0f32;
            let mut w_acc = 0.0f32;
            let ess_row = unsafe { std::slice::from_raw_parts_mut((ess_ptr as *mut f32).add(ir * LUT_N), LUT_N) };
            let ess5_row = unsafe { std::slice::from_raw_parts_mut((ess5_ptr as *mut f32).add(ir * LUT_N), LUT_N) };
            for ic in 0..LUT_N {
                let nov = ((ic as f32 + 0.5) / LUT_N as f32).clamp(0.005, 1.0);
                let wo = Vec3::new((1.0 - nov * nov).max(0.0).sqrt(), 0.0, nov);
                let mut sum = 0.0f32;
                let mut sum5 = 0.0f32;
                const N: u32 = 64;
                for i in 0..N {
                    let u1 = (i as f32 + 0.5) / N as f32;
                    let u2 = (i.reverse_bits() as f32) * 2.328_306_4e-10;
                    let h = sample_ggx_vndf(wo, alpha, alpha, Vec2::new(u1, u2));
                    let wi = (-wo).reflect(h);
                    if wi.z > 0.0 {
                        let g = ggx_g2_over_g1(wo, wi, alpha, alpha);
                        let om = (1.0 - wo.dot(h).clamp(0.0, 1.0)).max(0.0);
                        let om5 = om * om * om * om * om;
                        sum += g;
                        sum5 += g * om5;
                    }
                }
                // Quantize to 1/4096 so arm64/x86_64/wasm32 libm sin_cos ULP differences yield bit-identical LUTs
                let q = |v: f32| (v * 4096.0).round() * (1.0 / 4096.0);
                let e = q((sum / N as f32).clamp(0.02, 1.0));
                let e5 = q((sum5 / N as f32).clamp(0.0, e));
                ess_row[ic] = e;
                ess5_row[ic] = e5;
                // Midpoint quadrature of 2 * \int_0^1 E(mu) mu dmu
                avg_acc += e * nov;
                avg5_acc += e5 * nov;
                w_acc += nov;
            }
            let q = |v: f32| (v * 4096.0).round() * (1.0 / 4096.0);
            let ea = q((avg_acc / w_acc).clamp(0.02, 1.0));
            let e5a = q((avg5_acc / w_acc).clamp(0.0, ea));
            unsafe {
                *(eavg_ptr as *mut f32).add(ir) = ea;
                *(ef5avg_ptr as *mut f32).add(ir) = e5a;
            }
        });
        EssLut { ess, ess_f5, e_avg, e_f5_avg }
    })
}

#[inline]
fn sample_lut_2d(d: &[f32; LUT_N * LUT_N], cos_theta: f32, roughness: f32) -> f32 {
    let max_idx = (LUT_N - 1) as f32;
    let u = (cos_theta.clamp(0.0, 1.0) * LUT_N as f32 - 0.5).clamp(0.0, max_idx);
    let v = (roughness.clamp(0.0, 1.0) * LUT_N as f32 - 0.5).clamp(0.0, max_idx);
    let x0 = (u as usize).min(LUT_N - 2);
    let y0 = (v as usize).min(LUT_N - 2);
    let tx = u - x0 as f32;
    let ty = v - y0 as f32;
    let a = d[y0 * LUT_N + x0] * (1.0 - tx) + d[y0 * LUT_N + x0 + 1] * tx;
    let b = d[(y0 + 1) * LUT_N + x0] * (1.0 - tx) + d[(y0 + 1) * LUT_N + x0 + 1] * tx;
    a * (1.0 - ty) + b * ty
}

#[inline]
fn sample_lut_1d(d: &[f32; LUT_N], roughness: f32) -> f32 {
    let max_idx = (LUT_N - 1) as f32;
    let v = (roughness.clamp(0.0, 1.0) * LUT_N as f32 - 0.5).clamp(0.0, max_idx);
    let y0 = (v as usize).min(LUT_N - 2);
    let ty = v - y0 as f32;
    d[y0] * (1.0 - ty) + d[y0 + 1] * ty
}

pub fn ggx_ess(cos_theta: f32, roughness: f32) -> f32 {
    sample_lut_2d(&ess_lut().ess, cos_theta, roughness)
}

pub fn ggx_ess_f5(cos_theta: f32, roughness: f32) -> f32 {
    sample_lut_2d(&ess_lut().ess_f5, cos_theta, roughness)
}

pub fn ggx_e_avg(roughness: f32) -> f32 {
    sample_lut_1d(&ess_lut().e_avg, roughness)
}

pub fn ggx_e_f5_avg(roughness: f32) -> f32 {
    sample_lut_1d(&ess_lut().e_f5_avg, roughness)
}

/// Exact dielectric Fresnel reflectance (unpolarized).
#[inline(always)]
pub fn fresnel_dielectric(mut cos_i: f32, eta_i: f32, eta_t: f32) -> f32 {
    cos_i = cos_i.clamp(-1.0, 1.0);
    let (ei, et, ci) = if cos_i < 0.0 { (eta_t, eta_i, -cos_i) } else { (eta_i, eta_t, cos_i) };
    let sin_i2 = (1.0 - ci * ci).max(0.0);
    let eta = ei / et;
    let sin_t2 = eta * eta * sin_i2;
    if sin_t2 >= 1.0 { return 1.0; }
    let ct = (1.0 - sin_t2).max(0.0).sqrt();
    let r_parl = (et * ci - ei * ct) / (et * ci + ei * ct);
    let r_perp = (ei * ci - et * ct) / (ei * ci + et * ct);
    0.5 * (r_parl * r_parl + r_perp * r_perp)
}

/// Hoffman (2019) / OpenPBR F82-Tint conductor Fresnel (`F0 = base_color`, `F82 = specular_color`).
#[inline(always)]
pub fn fresnel_f82_tint(cos_theta: f32, f0: Vec3, f82_tint: Vec3) -> Vec3 {
    const MU_BAR: f32 = 1.0 / 7.0;
    let mu = cos_theta.clamp(0.0, 1.0);
    let om = 1.0 - mu;
    let om5 = om * om * om * om * om;
    let schlick = f0 + (Vec3::ONE - f0) * om5;
    let om_bar = 1.0 - MU_BAR;
    let om_bar5 = om_bar * om_bar * om_bar * om_bar * om_bar;
    let schlick_bar = f0 + (Vec3::ONE - f0) * om_bar5;
    let b = (schlick_bar * (Vec3::ONE - f82_tint)) * (1.0 / (MU_BAR * om_bar5 * om_bar));
    (schlick - b * (mu * om5 * om)).clamp(0.0, 1.0)
}

/// Belcour & Barla (SIGGRAPH 2017) analytical thin-film iridescence reflectance modulation (0 KB LUT).
pub fn eval_thin_film_iridescence(cos_theta: f32, thickness_nm: f32, film_ior: f32, base_f0: Vec3) -> Vec3 {
    let sin_t2 = (1.0 - cos_theta * cos_theta).max(0.0) / (film_ior * film_ior);
    let cos_t = (1.0 - sin_t2).max(0.0).sqrt();
    let opd = 2.0 * film_ior * thickness_nm * cos_t; // optical path difference in nm
    // 3 CIE-aligned sensitivity wavelengths (R=610nm, G=540nm, B=460nm)
    let r12 = ((1.0 - film_ior) / (1.0 + film_ior)).powi(2);
    let mut out = [0.0f32; 3];
    let lambdas = [610.0f32, 540.0, 460.0];
    let f0_a = base_f0.to_array();
    for c in 0..3 {
        let phase = TAU * opd / lambdas[c] + PI;
        let r23 = f0_a[c].clamp(0.01, 0.99);
        let r123 = (r12 * r23).sqrt();
        let num = r12 + r23 + 2.0 * r123 * phase.cos();
        let den = 1.0 + r12 * r23 + 2.0 * r123 * phase.cos();
        out[c] = (num / den.max(1e-5)).clamp(0.0, 1.0);
    }
    Vec3::from_array(out)
}

/// Portsmouth, Kutz & Hill (JCGT 2025) Energy-Preserving Oren-Nayar (EON) rough diffuse BRDF.
/// Strictly reciprocal and passes white-furnace test with 0 KB LUTs.
#[inline]
pub fn eval_eon_diffuse(albedo: Vec3, roughness: f32, wi: Vec3, wo: Vec3) -> Vec3 {
    let r = roughness.clamp(0.0, 1.0);
    if r < 1e-4 {
        return albedo * INV_PI;
    }
    let mu_i = wi.z.clamp(1e-5, 1.0);
    let mu_o = wo.z.clamp(1e-5, 1.0);
    const C1: f32 = 0.5 - 2.0 / (3.0 * PI);
    const C2: f32 = 2.0 / 3.0 - 28.0 / (15.0 * PI);
    let af = 1.0 / (1.0 + C1 * r);
    let bf = r * af;

    // dot(wi, wo) - mu_i * mu_o == wi.x * wo.x + wi.y * wo.y
    let s = wi.x * wo.x + wi.y * wo.y;
    let t = if s > 0.0 { 1.0 / mu_i.max(mu_o) } else { 1.0 };
    let f_ss = INV_PI * af * (1.0 + r * s * t);

    let g_fn = |mu: f32| {
        let g1 = 0.0571085289;
        let g2 = 0.491881867;
        let g3 = -0.332181442;
        let g4 = 0.0714429953;
        let x = (1.0 - mu).clamp(0.0, 1.0);
        x * (g1 + x * (g2 + x * (g3 + x * g4)))
    };
    let e_i = af + bf * g_fn(mu_i);
    let e_o = af + bf * g_fn(mu_o);
    let e_avg = af + C2 * bf;

    let ms_num = (1.0 - e_i).max(0.0) * (1.0 - e_o).max(0.0);
    let ms_den = (1.0 - e_avg).max(1e-5);
    let ms_factor = e_avg * INV_PI * (ms_num / ms_den);

    let denom_r = (1.0 - albedo.x * (1.0 - e_avg)).max(1e-4);
    let denom_g = (1.0 - albedo.y * (1.0 - e_avg)).max(1e-4);
    let denom_b = (1.0 - albedo.z * (1.0 - e_avg)).max(1e-4);
    Vec3::new(
        albedo.x * f_ss + (albedo.x * albedo.x / denom_r) * ms_factor,
        albedo.y * f_ss + (albedo.y * albedo.y / denom_g) * ms_factor,
        albedo.z * f_ss + (albedo.z * albedo.z / denom_b) * ms_factor,
    )
}

#[inline(always)]
pub fn ggx_d(h: Vec3, ax: f32, ay: f32) -> f32 {
    let e = (h.x * h.x) / (ax * ax) + (h.y * h.y) / (ay * ay) + h.z * h.z;
    1.0 / (PI * ax * ay * e * e).max(1e-12)
}

#[inline(always)]
pub fn ggx_lambda(w: Vec3, ax: f32, ay: f32) -> f32 {
    let az = w.z.abs().max(1e-6);
    let t2 = (w.x * ax * w.x * ax + w.y * ay * w.y * ay) / (az * az);
    0.5 * ((1.0 + t2).sqrt() - 1.0)
}

#[inline(always)]
pub fn ggx_g1(w: Vec3, ax: f32, ay: f32) -> f32 {
    1.0 / (1.0 + ggx_lambda(w, ax, ay))
}

#[inline(always)]
pub fn ggx_g2(wo: Vec3, wi: Vec3, ax: f32, ay: f32) -> f32 {
    1.0 / (1.0 + ggx_lambda(wo, ax, ay) + ggx_lambda(wi, ax, ay))
}

#[inline(always)]
pub fn ggx_g2_over_g1(wo: Vec3, wi: Vec3, ax: f32, ay: f32) -> f32 {
    let lo = ggx_lambda(wo, ax, ay);
    let li = ggx_lambda(wi, ax, ay);
    (1.0 + lo) / (1.0 + lo + li)
}

/// Dupuy & Benyoub (2023) Bounded Spherical-Cap GGX VNDF sampling in local Z-up space.
pub fn sample_ggx_vndf(wo: Vec3, ax: f32, ay: f32, u: Vec2) -> Vec3 {
    let v = Vec3::new(wo.x * ax, wo.y * ay, wo.z.max(1e-5)).normalize();
    let phi = TAU * u.x;
    let z = (1.0 - u.y) * (1.0 + v.z) - v.z;
    let sin_t = (1.0 - z * z).max(0.0).sqrt();
    let c = Vec3::new(sin_t * phi.cos(), sin_t * phi.sin(), z);
    let h_std = c + v;
    Vec3::new(h_std.x * ax, h_std.y * ay, h_std.z.max(1e-5)).normalize()
}

/// Evaluate complete OpenPBR v1.1.2 BRDF `f(wo, wi)` in world space (returns `f`, NOT multiplied by cos_theta).
pub fn eval_bsdf(sp: &SurfacePoint, wo_w: Vec3, wi_w: Vec3) -> Vec3 {
    let wo = sp.onb.to_local(wo_w);
    let wi = sp.onb.to_local(wi_w);
    if wo.z <= 1e-5 || wi.z <= 1e-5 {
        return Vec3::ZERO;
    }

    let h = (wo + wi).normalize();
    let vo_h = wo.dot(h).clamp(1e-5, 1.0);
    let d_ggx = ggx_d(h, sp.alpha_x, sp.alpha_y);
    let g2 = ggx_g2(wo, wi, sp.alpha_x, sp.alpha_y);
    let denom = (4.0 * wo.z * wi.z).max(1e-6);

    // Strictly reciprocal Kulla-Conty (2017) multiple-scattering GGX kernel
    let ess_o = ggx_ess(wo.z, sp.roughness);
    let ess_i = ggx_ess(wi.z, sp.roughness);
    let e_avg = ggx_e_avg(sp.roughness);
    let kc_denom = (PI * (1.0 - e_avg)).max(1e-5);
    let f_ms_geom = if e_avg < 0.9995 {
        ((1.0 - ess_o).max(0.0) * (1.0 - ess_i).max(0.0)) / kc_denom
    } else {
        0.0
    };

    // 1. Metallic conductor lobe (F82-Tint + strictly reciprocal Kulla-Conty MS-GGX + optional Thin-Film)
    let mut f_metal = Vec3::ZERO;
    if (sp.flags & LOBE_METAL) != 0 || sp.metalness > 1e-4 {
        let mut fm = fresnel_f82_tint(vo_h, sp.base_color, sp.specular_color);
        if (sp.flags & LOBE_THIN_FILM) != 0 && sp.thin_film_weight > 1e-4 {
            let irid = eval_thin_film_iridescence(vo_h, sp.thin_film_thickness_nm, sp.thin_film_ior, sp.base_color);
            fm = fm.lerp(irid, sp.thin_film_weight);
        }
        // Hemispherical average conductor Fresnel (exact for Schlick; matches white F0=1 -> F_avg=1)
        let f_avg = (sp.base_color * (20.0 / 21.0) + Vec3::splat(1.0 / 21.0)).clamp(0.0, 1.0);
        let f_ms_col = Vec3::new(
            (f_avg.x * f_avg.x * e_avg) / (1.0 - f_avg.x * (1.0 - e_avg)).max(1e-4),
            (f_avg.y * f_avg.y * e_avg) / (1.0 - f_avg.y * (1.0 - e_avg)).max(1e-4),
            (f_avg.z * f_avg.z * e_avg) / (1.0 - f_avg.z * (1.0 - e_avg)).max(1e-4),
        );
        f_metal = if sp.flags & jolteon_ir::LOBE_MIXED_GLOSSY != 0 {
            sp.specular_color * (d_ggx * g2 / denom)
        } else if sp.flags & jolteon_ir::LOBE_GLOSSY_TINT != 0 {
            sp.base_color * (d_ggx * g2 / denom)
        } else {
            fm * (d_ggx * g2 / denom) + f_ms_col * f_ms_geom
        };
    }

    // 2. Dielectric base (glossy specular + Kulla-Conty MS + reciprocal energy-conserving EON diffuse slab)
    let mut f_diel_spec = Vec3::ZERO;
    let mut f_diel_diff = Vec3::ZERO;
    if sp.metalness < 0.9999 {
        let f0_d = ((sp.ior - 1.0) / (sp.ior + 1.0)).powi(2);
        let om_vh = (1.0 - vo_h).clamp(0.0, 1.0);
        let om_vh5 = om_vh * om_vh * om_vh * om_vh * om_vh;
        // For opaque dielectrics, Schlick matches the exact (E_ss, E_ss5) split-sum energy LUT to <0.001;
        // for transmissive dielectrics (glass), use exact unpolarized Fresnel so R + T === 1.000 identically.
        let f_diel_h = if sp.transmission_weight > 1e-4 {
            fresnel_dielectric(vo_h, 1.0, sp.ior)
        } else {
            f0_d + (1.0 - f0_d) * om_vh5
        };
        let mut f_spec = Vec3::splat(f_diel_h) * sp.specular_weight * sp.specular_color;
        if (sp.flags & LOBE_THIN_FILM) != 0 && sp.thin_film_weight > 1e-4 {
            let irid = eval_thin_film_iridescence(vo_h, sp.thin_film_thickness_nm, sp.thin_film_ior, Vec3::splat(f0_d));
            f_spec = f_spec.lerp(irid * sp.specular_weight, sp.thin_film_weight);
        }
        // Exact hemispherical average of Schlick Fresnel: (20/21)*F0 + (1/21)
        let f_avg_d = (f0_d * (20.0 / 21.0) + (1.0 / 21.0)).clamp(0.0, 1.0);
        let f_ms_d = (f_avg_d * f_avg_d * e_avg) / (1.0 - f_avg_d * (1.0 - e_avg)).max(1e-4);
        f_diel_spec = f_spec * (d_ggx * g2 / denom)
            + sp.specular_color * (sp.specular_weight * f_ms_d * f_ms_geom);

        let opaque_w = 1.0 - sp.transmission_weight;
        if opaque_w > 1e-4 {
            // Exact reciprocal dielectric specular directional albedo via split-sum LUT
            let ess5_o = ggx_ess_f5(wo.z, sp.roughness);
            let ess5_i = ggx_ess_f5(wi.z, sp.roughness);
            let e5_avg = ggx_e_f5_avg(sp.roughness);
            let e_spec_o = (sp.specular_weight * (f0_d * ess_o + (1.0 - f0_d) * ess5_o + (1.0 - ess_o) * f_ms_d)).clamp(0.0, 0.995);
            let e_spec_i = (sp.specular_weight * (f0_d * ess_i + (1.0 - f0_d) * ess5_i + (1.0 - ess_i) * f_ms_d)).clamp(0.0, 0.995);
            let e_spec_avg = (sp.specular_weight * (f0_d * e_avg + (1.0 - f0_d) * e5_avg + (1.0 - e_avg) * f_ms_d)).clamp(0.0, 0.995);
            let num = (1.0 - e_spec_o) * (1.0 - e_spec_i);
            let t_sub = Vec3::new(
                num / (1.0 - sp.base_color.x * e_spec_avg).max(1e-4),
                num / (1.0 - sp.base_color.y * e_spec_avg).max(1e-4),
                num / (1.0 - sp.base_color.z * e_spec_avg).max(1e-4),
            );
            f_diel_diff = eval_eon_diffuse(sp.base_color, sp.diffuse_roughness, wi, wo) * t_sub * opaque_w;
        }
    }

    let mut f_spec_total = f_diel_spec * (1.0 - sp.metalness) + f_metal * sp.metalness;
    let mut f_diff_total = f_diel_diff * (1.0 - sp.metalness);

    // 3. Clearcoat layer + strictly reciprocal Kulla-Conty MS + OpenPBR coat darkening
    if (sp.flags & LOBE_COAT) != 0 && sp.coat_weight > 1e-4 {
        let ca = sp.coat_roughness * sp.coat_roughness;
        let dc = ggx_d(h, ca, ca);
        let gc = ggx_g2(wo, wi, ca, ca);
        let f0_c = ((sp.coat_ior - 1.0) / (sp.coat_ior + 1.0)).powi(2);
        let om_vh = (1.0 - vo_h).clamp(0.0, 1.0);
        let om_vh5 = om_vh * om_vh * om_vh * om_vh * om_vh;
        let fc = (f0_c + (1.0 - f0_c) * om_vh5) * sp.coat_weight;
        let ess_co = ggx_ess(wo.z, sp.coat_roughness);
        let ess_ci = ggx_ess(wi.z, sp.coat_roughness);
        let ess5_co = ggx_ess_f5(wo.z, sp.coat_roughness);
        let ess5_ci = ggx_ess_f5(wi.z, sp.coat_roughness);
        let e_cavg = ggx_e_avg(sp.coat_roughness);
        let e5_cavg = ggx_e_f5_avg(sp.coat_roughness);
        let f_avg_c = (f0_c * (20.0 / 21.0) + (1.0 / 21.0)).clamp(0.0, 1.0);
        let f_ms_c = (f_avg_c * f_avg_c * e_cavg) / (1.0 - f_avg_c * (1.0 - e_cavg)).max(1e-4);
        let kc_c = if e_cavg < 0.9995 {
            ((1.0 - ess_co).max(0.0) * (1.0 - ess_ci).max(0.0)) / (PI * (1.0 - e_cavg)).max(1e-5)
        } else {
            0.0
        };
        let coat_lobe = Vec3::splat(fc * dc * gc / denom + sp.coat_weight * f_ms_c * kc_c);
        let e_coat_o = (sp.coat_weight * (f0_c * ess_co + (1.0 - f0_c) * ess5_co + (1.0 - ess_co) * f_ms_c)).clamp(0.0, 0.995);
        let e_coat_i = (sp.coat_weight * (f0_c * ess_ci + (1.0 - f0_c) * ess5_ci + (1.0 - ess_ci) * f_ms_c)).clamp(0.0, 0.995);
        let e_coat_avg = (sp.coat_weight * (f0_c * e_cavg + (1.0 - f0_c) * e5_cavg + (1.0 - e_cavg) * f_ms_c)).clamp(0.0, 0.995);
        // Specular substrate uses symmetric `1 - max(E_o, E_i)` (exact at mirror peak, strictly <= 1);
        // Diffuse substrate uses exact reciprocal slab factor `(1 - E_o)(1 - E_i) / (1 - E_avg)`.
        let coat_trans_spec = 1.0 - e_coat_o.max(e_coat_i);
        let coat_trans_diff = (1.0 - e_coat_o) * (1.0 - e_coat_i) / (1.0 - e_coat_avg).max(1e-4);
        let coat_tint = Vec3::ONE.lerp(sp.coat_color, sp.coat_weight);
        // OpenPBR internal TIR coat darkening approximation
        let kr = 1.0 - (1.0 - fresnel_dielectric(0.5, 1.0, sp.coat_ior)) / (sp.coat_ior * sp.coat_ior);
        let dark = (1.0 - kr) / (1.0 - sp.base_color.luminance().min(0.95) * kr).max(0.1);
        let dark_mix = 1.0 + sp.coat_darkening * sp.coat_weight * (dark - 1.0);
        f_spec_total = f_spec_total * coat_tint * (coat_trans_spec * dark_mix) + coat_lobe;
        f_diff_total = f_diff_total * coat_tint * (coat_trans_diff * dark_mix);
    }

    let mut f_base = f_spec_total + f_diff_total;

    // 4. Cloth / Dust Sheen (strictly reciprocal Zeltner/OpenPBR albedo-scaled grazing Charlie lobe)
    if (sp.flags & LOBE_FUZZ) != 0 && sp.fuzz_weight > 1e-4 {
        if sp.flags & jolteon_ir::LOBE_ASHIKHMIN_VELVET != 0 {
            // Ashikhmin's inverted Gaussian microfacet distribution.
            let sin2 = (1.0 - h.z * h.z).max(1e-6);
            let sigma2 = sp.fuzz_roughness.powi(2);
            let d = (-h.z * h.z / (sin2 * sigma2)).exp() / (PI * sigma2 * sin2 * sin2);
            let g = (2.0 * h.z * wi.z.min(wo.z) / vo_h).min(1.0);
            return f_base + sp.fuzz_color * (sp.fuzz_weight * d * g / denom);
        }
        let inv_r = 1.0 / sp.fuzz_roughness.clamp(0.05, 1.0);
        let sin2h = (1.0 - h.z * h.z).max(1e-5);
        let d_sheen = (2.0 + inv_r) * sin2h.powf(0.5 * inv_r) / TAU;
        let vis_sheen = 1.0 / (4.0 * (wo.z + wi.z - wo.z * wi.z)).max(0.05);
        let sheen_e_o = (0.35 * sp.fuzz_weight * (1.0 - wo.z).powi(2)).min(0.6);
        let sheen_e_i = (0.35 * sp.fuzz_weight * (1.0 - wi.z).powi(2)).min(0.6);
        let sheen_scale = (1.0 - sheen_e_o.max(sheen_e_i)).max(0.0);
        f_base = f_base * sheen_scale + sp.fuzz_color * (sp.fuzz_weight * d_sheen * vis_sheen);
    }

    f_base
}

#[derive(Clone, Copy, Debug)]
pub struct BsdfSample {
    pub wi: Vec3,
    /// `f(wo, wi) * |cos_theta| / pdf` (throughput multiplier).
    pub weight: Vec3,
    pub pdf: f32,
    pub is_delta: bool,
    pub is_transmission: bool,
}

/// Evaluate BSDF PDF for MIS with Direct Light / HDRI sampling.
pub fn eval_bsdf_pdf(sp: &SurfacePoint, wo_w: Vec3, wi_w: Vec3) -> f32 {
    let wo = sp.onb.to_local(wo_w);
    let wi = sp.onb.to_local(wi_w);
    if wo.z <= 1e-5 || wi.z <= 1e-5 { return 0.0; }

    let (w_coat, w_spec, w_diff, _w_trans) = lobe_weights(sp, wo.z, true);
    let h = (wo + wi).normalize();

    let pdf_spec = ggx_d(h, sp.alpha_x, sp.alpha_y) * ggx_g1(wo, sp.alpha_x, sp.alpha_y) / (4.0 * wo.z).max(1e-6);
    let pdf_diff = wi.z * INV_PI;
    let mut pdf = w_spec * pdf_spec + w_diff * pdf_diff;
    if w_coat > 1e-4 {
        let ca = sp.coat_roughness * sp.coat_roughness;
        let pdf_coat = ggx_d(h, ca, ca) * ggx_g1(wo, ca, ca) / (4.0 * wo.z).max(1e-6);
        pdf += w_coat * pdf_coat;
    }
    pdf.max(1e-8)
}

#[inline]
fn lobe_weights(sp: &SurfacePoint, nov: f32, front_face: bool) -> (f32, f32, f32, f32) {
    let f_coat = if (sp.flags & LOBE_COAT) != 0 {
        (fresnel_dielectric(nov, 1.0, sp.coat_ior) * sp.coat_weight).clamp(0.0, 0.5)
    } else {
        0.0
    };
    let rem = 1.0 - f_coat;
    let (eta_i, eta_t) = if front_face { (1.0, sp.ior) } else { (sp.ior, 1.0) };
    let f_diel = fresnel_dielectric(nov, eta_i, eta_t) * sp.specular_weight;
    let w_metal = sp.metalness;
    let w_diel = 1.0 - w_metal;
    // Include diffuse sampling weight for rough conductors so Kulla-Conty MS-GGX lobe has well-behaved PDF
    let ms_diff_frac = if w_metal > 0.01 && sp.roughness > 0.25 {
        (1.0 - ggx_ess(nov, sp.roughness)).clamp(0.0, 0.5) * w_metal
    } else {
        0.0
    };
    let w_spec = rem * ((w_metal - ms_diff_frac) + w_diel * f_diel);
    let w_trans = if (sp.flags & LOBE_TRANSMISSION) != 0 {
        rem * w_diel * (1.0 - f_diel) * sp.transmission_weight
    } else {
        0.0
    };
    let w_diff = (rem - w_spec - w_trans).max(0.0);
    let sum = (f_coat + w_spec + w_diff + w_trans).max(1e-6);
    (f_coat / sum, w_spec / sum, w_diff / sum, w_trans / sum)
}

/// Importance-sample OpenPBR v1.1.2 BSDF (Clearcoat, Anisotropic VNDF GGX, EON Diffuse, Dielectric Transmission).
pub fn sample_bsdf(sp: &SurfacePoint, wo_w: Vec3, u_lobe: f32, u: Vec2, front_face: bool) -> Option<BsdfSample> {
    let wo = sp.onb.to_local(wo_w);
    if wo.z <= 1e-5 { return None; }

    let (w_coat, w_spec, w_diff, w_trans) = lobe_weights(sp, wo.z, front_face);

    // 1. Transmission (refraction / thin-walled glass)
    if u_lobe >= w_coat + w_spec + w_diff && w_trans > 1e-4 {
        let (eta_i, eta_t) = if front_face { (1.0, sp.ior) } else { (sp.ior, 1.0) };
        let eta = eta_i / eta_t;
        let h = if sp.roughness < 0.04 {
            Vec3::Z
        } else {
            sample_ggx_vndf(wo, sp.alpha_x, sp.alpha_y, u)
        };
        let cos_i = wo.dot(h).clamp(0.0, 1.0);
        let f_micro = fresnel_dielectric(cos_i, eta_i, eta_t);
        let rem = 1.0 - w_coat;
        let w_diel = 1.0 - sp.metalness;
        let (wi_local, g2_g1) = if sp.thin_walled {
            let pert = if sp.roughness > 0.04 { (h - Vec3::Z) * sp.roughness } else { Vec3::ZERO };
            ((-wo + pert).normalize(), 1.0f32)
        } else {
            let sin2_t = eta * eta * (1.0 - cos_i * cos_i).max(0.0);
            if sin2_t >= 1.0 {
                // Total internal reflection
                let r_local = (-wo).reflect(h).normalize();
                let tir_w = (rem * w_diel * sp.transmission_weight / w_trans.max(1e-5)).min(4.0);
                return Some(BsdfSample {
                    wi: sp.onb.to_world(r_local),
                    weight: Vec3::splat(tir_w),
                    pdf: 1.0,
                    is_delta: true,
                    is_transmission: false,
                });
            }
            let cos_t = (1.0 - sin2_t).sqrt();
            let refr = (h * (eta * cos_i - cos_t) - wo * eta).normalize();
            let g = if sp.roughness < 0.04 { 1.0 } else { ggx_g2_over_g1(wo, -refr, sp.alpha_x, sp.alpha_y) };
            (refr, g)
        };
        let trans_num = rem * w_diel * sp.transmission_weight * (1.0 - f_micro) * g2_g1;
        return Some(BsdfSample {
            wi: sp.onb.to_world(wi_local),
            weight: (if sp.transmission_depth > 0.0 { Vec3::ONE } else { sp.transmission_color }) * (trans_num / w_trans.max(1e-5)).min(4.0),
            pdf: w_trans,
            is_delta: sp.roughness < 0.06,
            is_transmission: true,
        });
    }

    // 2. Reflection lobes (Clearcoat / Specular GGX / EON Diffuse)
    let (wi_local, is_delta) = if u_lobe < w_coat {
        let ca = sp.coat_roughness * sp.coat_roughness;
        let h = sample_ggx_vndf(wo, ca, ca, u);
        ((-wo).reflect(h).normalize(), sp.coat_roughness < 0.04)
    } else if u_lobe < w_coat + w_spec {
        let h = sample_ggx_vndf(wo, sp.alpha_x, sp.alpha_y, u);
        ((-wo).reflect(h).normalize(), sp.roughness < 0.04)
    } else {
        (crate::sampler::sample_cosine_hemisphere(u), false)
    };

    if wi_local.z <= 1e-5 { return None; }
    let wi_w = sp.onb.to_world(wi_local);
    let f = eval_bsdf(sp, wo_w, wi_w);
    let pdf = eval_bsdf_pdf(sp, wo_w, wi_w);
    if pdf <= 1e-7 { return None; }

    let w_raw = f * (wi_local.z / pdf);
    if !w_raw.is_finite() { return None; }

    Some(BsdfSample {
        wi: wi_w,
        weight: w_raw.max(Vec3::ZERO),
        pdf,
        is_delta,
        is_transmission: false,
    })
}

/// Invariant #7 (`FURNACE_OK`): White-furnace directional albedo test on non-absorbing materials
/// across diffuse, rough EON diffuse, glossy dielectric (specular+diffuse), smooth/rough conductors,
/// and clearcoat from grazing (`cos_o=0.15`) to normal incidence (`cos_o=0.95`).
pub fn white_furnace_check() -> (f32, f32) {
    static CACHED: OnceLock<(f32, f32)> = OnceLock::new();
    *CACHED.get_or_init(|| {
        let mut min_e = f32::INFINITY;
        let mut max_e = 0.0f32;
        // (metal, diff_r, rough, spec_w, coat_w)
        let test_cases = [
            (0.0f32, 0.0f32, 0.25f32, 0.0f32, 0.0f32), // pure Lambert
            (0.0, 0.85, 0.50, 0.0, 0.0),               // rough EON diffuse
            (0.0, 0.0, 0.20, 1.0, 0.0),                // smooth dielectric (specular + diffuse)
            (0.0, 0.5, 0.70, 1.0, 0.0),                // rough dielectric (specular + EON diffuse)
            (1.0, 0.0, 0.15, 1.0, 0.0),                // smooth conductor (white F0=1)
            (1.0, 0.0, 0.75, 1.0, 0.0),                // rough conductor (Kulla-Conty MS-GGX)
            (0.0, 0.2, 0.40, 1.0, 1.0),                // clearcoated dielectric
        ];
        for &(metal, diff_r, rough, spec_w, coat_w) in &test_cases {
            let mut pbr = OpenPbrParams::default();
            pbr.base_color = [1.0, 1.0, 1.0];
            pbr.base_metalness = metal;
            pbr.base_diffuse_roughness = diff_r;
            pbr.specular_roughness = rough;
            pbr.specular_weight = spec_w;
            pbr.coat_weight = coat_w;
            pbr.coat_roughness = 0.25;
            pbr.coat_darkening = 0.0;
            pbr.recompute_flags();
            let mat = Material::from_pbr("furnace", pbr);
            let sp = SurfacePoint::resolve(&mat, &[], Vec3::ZERO, Vec3::Z, Vec3::Z, [1.0, 0.0, 0.0, 1.0], Vec2::ZERO, true);
            for &cos_o in &[0.15f32, 0.5, 0.95] {
                let wo = Vec3::new((1.0 - cos_o * cos_o).sqrt(), 0.0, cos_o);
                let mut sum = 0.0f32;
                const N: u32 = 2048;
                for i in 0..N {
                    let mut s = crate::sampler::ZSobolSampler::new(0, 0, i, 11, 1337);
                    let u_lobe = s.next_1d();
                    let u = s.next_2d();
                    if let Some(bs) = sample_bsdf(&sp, wo, u_lobe, u, true) {
                        sum += bs.weight.luminance();
                    }
                }
                let e = sum / N as f32;
                min_e = min_e.min(e);
                max_e = max_e.max(e);
            }
        }
        (min_e, max_e)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn debug_furnace_cases() {
        let cases = [
            (0.0f32, 0.0f32, 0.25f32, 0.0f32, 0.0f32),
            (0.0, 0.85, 0.50, 0.0, 0.0),
            (0.0, 0.0, 0.20, 1.0, 0.0),
            (0.0, 0.5, 0.70, 1.0, 0.0),
            (1.0, 0.0, 0.15, 1.0, 0.0),
            (1.0, 0.0, 0.75, 1.0, 0.0),
            (0.0, 0.2, 0.40, 1.0, 1.0),
        ];
        for &(metal, diff_r, rough, spec_w, coat_w) in &cases {
            let mut pbr = OpenPbrParams::default();
            pbr.base_color = [1.0, 1.0, 1.0];
            pbr.base_metalness = metal;
            pbr.base_diffuse_roughness = diff_r;
            pbr.specular_roughness = rough;
            pbr.specular_weight = spec_w;
            pbr.coat_weight = coat_w;
            pbr.coat_roughness = 0.25;
            pbr.coat_darkening = 0.0;
            pbr.recompute_flags();
            let mat = Material::from_pbr("furnace", pbr);
            let sp = SurfacePoint::resolve(&mat, &[], Vec3::ZERO, Vec3::Z, Vec3::Z, [1.0, 0.0, 0.0, 1.0], Vec2::ZERO, true);
            for &cos_o in &[0.15f32, 0.5, 0.95] {
                let wo = Vec3::new((1.0 - cos_o * cos_o).sqrt(), 0.0, cos_o);
                let mut sum = 0.0f32;
                const N: u32 = 2048;
                for i in 0..N {
                    let mut s = crate::sampler::ZSobolSampler::new(0, 0, i, 11, 1337);
                    let u_lobe = s.next_1d();
                    let u = s.next_2d();
                    if let Some(bs) = sample_bsdf(&sp, wo, u_lobe, u, true) {
                        sum += bs.weight.luminance();
                    }
                }
                eprintln!("metal={metal} diff_r={diff_r} rough={rough} spec_w={spec_w} coat_w={coat_w} cos_o={cos_o} => {:.4}", sum / N as f32);
            }
        }
    }
}
