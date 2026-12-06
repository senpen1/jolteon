//! `#[repr(C)]` Unified-Memory GPU data structures matching `shaders.metal` and `ray_query.slang` byte-for-byte.
//!
//! Uses 2-level BLAS/TLAS instancing with compact indexed vertices (`32 B/vert`) and per-instance
//! transform/material/mask records (`112 B/instance`), eliminating flat world-space triangle duplication.

use jolteon_cpu::env::BakedEnv;
use jolteon_cpu::sampler::parallel_for_chunks;
use jolteon_ir::{
    Camera, CameraProjection, LightKind, Mat4, RenderConfig, Scene, Vec2, Vec3, LOBE_ALPHA_MASK,
    LOBE_TRANSMISSION, PI,
};

/// TLAS hardware visibility masks (shared by Metal 3 and Vulkan 1.2).
pub const MASK_OPAQUE_SHADOW: u32 = 0x01;
pub const MASK_OPAQUE_NOSHADOW: u32 = 0x02;
pub const MASK_ALPHA_SHADOW: u32 = 0x04;
pub const MASK_ALPHA_NOSHADOW: u32 = 0x08;
pub const MASK_TRANS_SHADOW: u32 = 0x10;
pub const MASK_TRANS_NOSHADOW: u32 = 0x20;

/// Compact 32-byte local-space vertex (`pos_u.xyz` is consumed directly by Metal/Vulkan BLAS builders
/// with `vertexStride = 32`, `offset = 0`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuVertex {
    /// `xyz = local position`, `w = uv.x`.
    pub pos_u: [f32; 4],
    /// `x = oct_snorm16x2(normal)`, `y = uv.y.to_bits()`, `z = oct_snorm16x2(tangent.xyz)`,
    /// `w = tangent handedness flag (0 = +1.0, 1 = -1.0)`.
    pub attr: [u32; 4],
}
const _: () = assert!(std::mem::size_of::<GpuVertex>() == 32);

/// 112-byte per-instance GPU shading & transform record (indexed by `instance_id` on ray hit).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuInstance {
    /// Object-to-world 3×4 transform rows (`[m00, m01, m02, tx]`, etc.).
    pub xform_r0: [f32; 4],
    pub xform_r1: [f32; 4],
    pub xform_r2: [f32; 4],
    /// Inverse-transpose 3×3 normal matrix rows; `.w` lanes carry `vert_offset`, `tri_offset`, `mat_override`.
    pub nrm_r0: [f32; 4],
    pub nrm_r1: [f32; 4],
    pub nrm_r2: [f32; 4],
    /// `x = packed_oid (oid | no_shadow<<30 | shadow_catcher<<31)`,
    /// `y = flags (bit0=has_normals, bit1=has_tangents, bit2=has_alpha_mask, bit3=has_transmissive)`,
    /// `z = blas_idx`, `w = hw_mask`.
    pub meta: [u32; 4],
}
const _: () = assert!(std::mem::size_of::<GpuInstance>() == 112);

/// Unique mesh slice descriptor for building one BLAS per referenced mesh.
#[derive(Clone, Copy, Debug)]
pub struct BlasMeshDesc {
    pub scene_mesh_idx: usize,
    pub vert_offset: usize,
    pub vert_count: usize,
    pub tri_offset: usize,
    pub tri_count: usize,
    pub opaque: bool,
}

/// Per-instance descriptor for building the hardware TLAS.
#[derive(Clone, Copy, Debug)]
pub struct TlasInstanceDesc {
    pub transform: Mat4,
    pub blas_index: u32,
    pub mask: u32,
    pub opaque: bool,
}

/// Per-mesh-slice copy/bake record consumed by `pack_unique_meshes_into`.
#[derive(Clone, Copy, Debug)]
pub struct MeshPackSlice {
    pub scene_mesh_idx: usize,
    /// `Some(oi)` when coalesced into a static world-space BLAS; `None` for local-space instanced BLAS.
    pub static_obj_idx: Option<usize>,
    pub vert_offset: usize,
    pub vert_count: usize,
    pub local_vert_base: u32,
    pub tri_offset: usize,
    pub tri_count: usize,
    pub mat_override: Option<u32>,
    pub oid_slot: u32,
}

/// Precomputed layout plan for zero-copy BLAS/TLAS scene upload.
pub struct InstancedScenePlan {
    pub meshes: Vec<BlasMeshDesc>,
    pub pack_slices: Vec<MeshPackSlice>,
    pub tlas_instances: Vec<TlasInstanceDesc>,
    pub gpu_instances: Vec<GpuInstance>,
    pub total_verts: usize,
    pub total_tris: usize,
    pub has_transmissive: bool,
    pub has_alpha_mask: bool,
}

/// 176-byte per-material GPU payload (matches `GpuMaterial` in `shaders.metal`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuMaterial {
    pub specular_color: [f32; 4],
    pub shader_range: [u32; 4], // first instruction, count, transmission depth bits, fuzz_roughness bits
    pub base_color_metal: [f32; 4],   // rgb, metalness
    pub spec_rough_ior_w: [f32; 4],   // roughness, ior, spec_weight, coat_weight
    pub trans_col_w: [f32; 4],        // trans_rgb, trans_weight
    pub fuzz_col_w: [f32; 4],         // fuzz_rgb, fuzz_weight
    pub emit_coat_fuzz_r: [f32; 4],   // emit_rgb * lum, coat_rough
    pub uv_xform: [f32; 4],           // offset.xy, scale.xy
    pub tex_ids_a: [i32; 4],          // base, mr, normal, occ (-1 = none)
    pub tex_ids_b: [f32; 4],          // emissive_id_bits, normal_scale, occ_strength, flags_bits
    pub alpha_uv_rot: [f32; 4],       // opacity, alpha_cutoff, uv_rotation, dispersion
}
const _: () = assert!(std::mem::size_of::<GpuMaterial>() == 176);

/// 16-byte descriptor into the flat mipmapped RGBA8 texture heap.
/// `is_srgb` packs `(is_srgb_flag & 1) | (mip_count << 8)`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuTexDesc {
    pub offset: u32,
    pub width: u32,
    pub height: u32,
    pub is_srgb: u32,
}
const _: () = assert!(std::mem::size_of::<GpuTexDesc>() == 16);

/// 112-byte GPU light payload (matches `GpuLight` in `shaders.metal`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuLight {
    pub profile: [f32; 4],   // angular texture id, radiance scale, camera visibility, falloff smoothing
    pub pos_kind: [f32; 4],  // xyz = pos, w = kind (0=sun, 1=point, 2=spot, 3=area_rect, 4=area_disk, 5=mesh_emitter)
    pub dir_power: [f32; 4], // xyz = dir, w = power/radiance_scale
    pub up_sx: [f32; 4],     // xyz = up/right, w = size_x or radius
    pub color_sy: [f32; 4],  // rgb = color/rad, w = size_y or outer_angle or area
    pub extra: [f32; 4],     // sun/point/spot: [ang/blend, rad, prob, area]; area: [lu.xyz, prob]
    pub cdf_info: [f32; 4],  // x = pick_prob, y = cumulative_cdf, z = power_weight, w = 0
}
const _: () = assert!(std::mem::size_of::<GpuLight>() == 112);

/// 192-byte GPU environment header (L2 SH9 + dimensions + rotation).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuEnvHeader {
    pub sh_l2: [[f32; 4]; 9], // 144 B
    pub dims: [u32; 4],       // width, height, total_weight_bits, rotation_rad_bits
    pub mip_info: [u32; 4],   // reserved
    pub _pad: [u32; 4],
}
const _: () = assert!(std::mem::size_of::<GpuEnvHeader>() == 192);

/// 240-byte per-frame uniform block (matches `GpuFrameParams` in `shaders.metal`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuFrameParams {
    pub path_clamp: [f32; 4],       // direct, indirect, authored Cycles settings, adaptive_threshold
    pub lens: [f32; 4],             // radius, focus distance, blade count, blade rotation
    pub aperture_scale: [f32; 4],   // horizontal anamorphic scale, padding
    pub cam_pos_near: [f32; 4],
    pub cam_right_hw: [f32; 4],
    pub cam_up_hh: [f32; 4],
    pub cam_fwd_far: [f32; 4],
    pub shift_jit: [f32; 4],        // shift_x, shift_y, jit_px_x, jit_px_y
    pub dims_spp_bounces: [u32; 4], // width, height, spp, max_bounces
    pub flags_seed: [u32; 4],       // root_node/unused, num_lights, seed, frame_idx/row_offset
    pub opts: [u32; 4],             // flags(bit0=trans,bit1=alpha,bit2=area_lights), transparent_bg, use_ortho, ortho_scale_bits
    pub prev_pos_taa: [f32; 4],     // prev_cam_pos.xyz, taa_alpha (0 = disabled)
    pub prev_fwd_still: [f32; 4],   // prev_cam_fwd.xyz, is_still (1.0 or 0.0)
    pub prev_right_hw: [f32; 4],    // prev_cam_right.xyz, prev_half_w
    pub prev_up_hh: [f32; 4],       // prev_cam_up.xyz, prev_half_h
}
const _: () = assert!(std::mem::size_of::<GpuFrameParams>() == 240);

/// 32-byte parameter block for `MetalSR` v6 & `MetalRR` v7 passes.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuNeuralParams {
    pub dims: [u32; 4],      // in_w, in_h, out_w, out_h
    pub jit_flags: [f32; 4], // jit_x, jit_y, reset_history (0/1), step_or_spp
}
const _: () = assert!(std::mem::size_of::<GpuNeuralParams>() == 32);

/// 32-byte post-FX tonemap + CAS parameter block (matches `GpuPostParams` in `shaders.metal`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuPostParams {
    pub dims: [u32; 4],      // src_w, src_h, dst_w, dst_h
    pub tone_opts: [f32; 4], // exposure_scale, sharpen, transparent_bg (0/1), tonemap_mode
}
const _: () = assert!(std::mem::size_of::<GpuPostParams>() == 32);

/// 64-byte per-pixel output struct written by compute shaders -> unpacked to `RenderBuffers`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuPixelOut {
    pub beauty_alpha: [f32; 4], // rgb beauty, a alpha
    pub albedo_rough: [f32; 4], // rgb albedo, w roughness
    pub normal_depth: [f32; 4], // xyz normal, w depth
    pub meta: [f32; 4],         // x variance, y obj_id_bits, z bypass_bits, w shadow_hit_frac
}
const _: () = assert!(std::mem::size_of::<GpuPixelOut>() == 64);

pub struct PackedNonGeometryArrays {
    pub materials: Vec<GpuMaterial>,
    pub shader_ops: Vec<jolteon_ir::SvmOp>,
    pub tex_descs: Vec<GpuTexDesc>,
    pub tex_pixels: Vec<u8>,
    pub lights: Vec<GpuLight>,
    pub env_header: GpuEnvHeader,
    pub env_pixels: Vec<[f32; 4]>,
    pub env_row_cdf: Vec<f32>,
    pub env_cond_cdf: Vec<f32>,
    pub has_transmissive: bool,
    pub has_alpha_mask: bool,
    pub has_area_lights: bool,
}

#[inline(always)]
fn oct_encode_snorm16x2(n: Vec3) -> u32 {
    let l1 = n.x.abs() + n.y.abs() + n.z.abs();
    let inv = if l1 > 1e-12 { 1.0 / l1 } else { 0.0 };
    let mut x = n.x * inv;
    let mut y = n.y * inv;
    if n.z < 0.0 {
        let ox = (1.0 - y.abs()).copysign(x);
        let oy = (1.0 - x.abs()).copysign(y);
        x = ox;
        y = oy;
    }
    let ix = (x.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16;
    let iy = (y.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16;
    (ix as u32) | ((iy as u32) << 16)
}

/// Build the 2-level BLAS/TLAS instancing plan from `Scene` without duplicating shared meshes,
/// coalescing groups of `>= 4` single-use static objects into unified world-space BLASes to
/// eliminate TLAS overlap and driver per-BLAS build overhead.
pub fn plan_instanced_scene(
    scene: &Scene,
    include_hulls: bool,
    lod_level: u8,
) -> InstancedScenePlan {
    let mat_cap = scene.materials.len().saturating_sub(1) as u32;
    let mat_is_alpha: Vec<bool> = scene
        .materials
        .iter()
        .map(|m| (m.pbr.flags & LOBE_ALPHA_MASK) != 0)
        .collect();
    let mat_is_trans: Vec<bool> = scene
        .materials
        .iter()
        .map(|m| (m.pbr.flags & LOBE_TRANSMISSION) != 0 && m.pbr.transmission_weight > 0.3)
        .collect();

    // 1. Collect visible objects and count per-mesh references to separate shared vs single-use meshes.
    let mut visible_objs: Vec<usize> = Vec::with_capacity(scene.objects.len());
    let mut mesh_ref_count: Vec<u32> = vec![0; scene.meshes.len()];
    for (oi, obj) in scene.objects.iter().enumerate() {
        if !obj.visible || (obj.is_collision_hull && !include_hulls) || obj.lod_level != lod_level {
            continue;
        }
        let Some(mesh) = scene.meshes.get(obj.mesh_idx) else {
            continue;
        };
        if mesh.indices.is_empty() || mesh.positions.is_empty() {
            continue;
        }
        visible_objs.push(oi);
        mesh_ref_count[obj.mesh_idx] += 1;
    }

    // Compute per-mesh intrinsic alpha/transmissive flags once.
    let mut mesh_flags_cache: Vec<Option<(bool, bool)>> = vec![None; scene.meshes.len()];
    let mut get_mesh_flags = |mesh_idx: usize| -> (bool, bool) {
        if let Some(f) = mesh_flags_cache[mesh_idx] {
            return f;
        }
        let mesh = &scene.meshes[mesh_idx];
        let mut m_alpha = false;
        let mut m_trans = false;
        if mesh.tri_materials.is_empty() {
            m_alpha = *mat_is_alpha.first().unwrap_or(&false);
            m_trans = *mat_is_trans.first().unwrap_or(&false);
        } else {
            for &mi in &mesh.tri_materials {
                let idx = mi.min(mat_cap) as usize;
                if *mat_is_alpha.get(idx).unwrap_or(&false) {
                    m_alpha = true;
                }
                if *mat_is_trans.get(idx).unwrap_or(&false) {
                    m_trans = true;
                }
                if m_alpha && m_trans {
                    break;
                }
            }
        }
        mesh_flags_cache[mesh_idx] = Some((m_alpha, m_trans));
        (m_alpha, m_trans)
    };

    // 2. Bucket single-use objects by `(mask, has_normals, has_tangents)` to coalesce `>= 4` into static BLASes.
    let can_pack_16 = mat_cap < 65_535 && visible_objs.len() * 2 < 65_535;
    let mut static_buckets: std::collections::BTreeMap<(u32, bool, bool), Vec<usize>> =
        std::collections::BTreeMap::new();
    let mut obj_info: Vec<(usize, bool, bool, u32, bool, bool)> = Vec::with_capacity(visible_objs.len());
    for &oi in &visible_objs {
        let obj = &scene.objects[oi];
        let mesh = &scene.meshes[obj.mesh_idx];
        let (m_alpha, m_trans) = get_mesh_flags(obj.mesh_idx);
        let (inst_alpha, inst_trans) = if let Some(ov) = obj.material_override {
            let idx = ov.min(mat_cap) as usize;
            (
                *mat_is_alpha.get(idx).unwrap_or(&false),
                *mat_is_trans.get(idx).unwrap_or(&false),
            )
        } else {
            (m_alpha, m_trans)
        };
        let mask = match (inst_alpha, inst_trans, obj.casts_shadow) {
            (true, _, true) => MASK_ALPHA_SHADOW,
            (true, _, false) => MASK_ALPHA_NOSHADOW,
            (false, true, true) => MASK_TRANS_SHADOW,
            (false, true, false) => MASK_TRANS_NOSHADOW,
            (false, false, true) => MASK_OPAQUE_SHADOW,
            (false, false, false) => MASK_OPAQUE_NOSHADOW,
        };
        let has_normals = mesh.normals.len() == mesh.positions.len();
        let has_tangents = mesh.tangents.len() == mesh.positions.len();
        obj_info.push((oi, inst_alpha, inst_trans, mask, has_normals, has_tangents));
        // Coalesce small/medium single-use static objects (`<= 50k` tris each); leave mega-meshes
        // as individual BLASes so the GPU BVH builder can construct them concurrently.
        if can_pack_16 && mesh_ref_count[obj.mesh_idx] == 1 && mesh.indices.len() <= 50_000 {
            static_buckets.entry((mask, has_normals, has_tangents)).or_default().push(oi);
        }
    }

    let mut is_coalesced_obj = vec![false; scene.objects.len()];
    let mut coalesced_groups: Vec<((u32, bool, bool), Vec<usize>)> = Vec::new();
    for (key, objs) in static_buckets {
        if objs.len() >= 4 {
            for &oi in &objs {
                is_coalesced_obj[oi] = true;
            }
            coalesced_groups.push((key, objs));
        }
    }

    let mut meshes: Vec<BlasMeshDesc> = Vec::new();
    let mut pack_slices: Vec<MeshPackSlice> = Vec::new();
    let mut tlas_instances: Vec<TlasInstanceDesc> = Vec::with_capacity(visible_objs.len());
    let mut gpu_instances: Vec<GpuInstance> = Vec::with_capacity(visible_objs.len());
    let mut total_verts = 0usize;
    let mut total_tris = 0usize;
    let mut any_alpha = false;
    let mut any_trans = false;

    // 3. Emit normal 2-level instanced BLASes & TLAS instances for non-coalesced objects.
    let mut mesh_to_blas: Vec<Option<usize>> = vec![None; scene.meshes.len()];
    for &(oi, inst_alpha, inst_trans, mask, has_normals, has_tangents) in &obj_info {
        if is_coalesced_obj[oi] {
            continue;
        }
        let obj = &scene.objects[oi];
        let mesh = &scene.meshes[obj.mesh_idx];
        let blas_idx = if let Some(bi) = mesh_to_blas[obj.mesh_idx] {
            bi
        } else {
            let bi = meshes.len();
            mesh_to_blas[obj.mesh_idx] = Some(bi);
            let (m_alpha, _) = get_mesh_flags(obj.mesh_idx);
            let vo = total_verts;
            let to = total_tris;
            meshes.push(BlasMeshDesc {
                scene_mesh_idx: obj.mesh_idx,
                vert_offset: vo,
                vert_count: mesh.positions.len(),
                tri_offset: to,
                tri_count: mesh.indices.len(),
                opaque: !m_alpha,
            });
            pack_slices.push(MeshPackSlice {
                scene_mesh_idx: obj.mesh_idx,
                static_obj_idx: None,
                vert_offset: vo,
                vert_count: mesh.positions.len(),
                local_vert_base: 0,
                tri_offset: to,
                tri_count: mesh.indices.len(),
                mat_override: None,
                oid_slot: 0,
            });
            total_verts += mesh.positions.len();
            total_tris += mesh.indices.len();
            bi
        };
        if inst_alpha {
            meshes[blas_idx].opaque = false;
        }
        any_alpha |= inst_alpha;
        any_trans |= inst_trans;

        let desc = meshes[blas_idx];
        let m = obj.transform.cols;
        let inv = obj.inv_transform.cols;
        let inst_flags = u32::from(has_normals)
            | (u32::from(has_tangents) << 1)
            | (u32::from(inst_alpha) << 2)
            | (u32::from(inst_trans) << 3);
        let shadow_flag = if obj.casts_shadow { 0 } else { 1u32 << 30 };
        let packed_oid = obj.id | shadow_flag | if obj.is_shadow_catcher { 1u32 << 31 } else { 0 };
        let mat_ov = obj.material_override.map(|v| v.min(mat_cap)).unwrap_or(u32::MAX);

        tlas_instances.push(TlasInstanceDesc {
            transform: obj.transform,
            blas_index: blas_idx as u32,
            mask,
            opaque: !inst_alpha,
        });
        gpu_instances.push(GpuInstance {
            xform_r0: [m[0][0], m[1][0], m[2][0], m[3][0]],
            xform_r1: [m[0][1], m[1][1], m[2][1], m[3][1]],
            xform_r2: [m[0][2], m[1][2], m[2][2], m[3][2]],
            nrm_r0: [inv[0][0], inv[0][1], inv[0][2], f32::from_bits(desc.vert_offset as u32)],
            nrm_r1: [inv[1][0], inv[1][1], inv[1][2], f32::from_bits(desc.tri_offset as u32)],
            nrm_r2: [inv[2][0], inv[2][1], inv[2][2], f32::from_bits(mat_ov)],
            meta: [packed_oid, inst_flags, blas_idx as u32, mask],
        });
    }

    // 4. Emit one coalesced static world-space BLAS per bucket (`>= 4` single-use objects).
    // Append per-sub-object `packed_oid` records after `tlas_instances.len()` in `gpu_instances`.
    let tlas_total_final = tlas_instances.len() + coalesced_groups.len();
    let mut extra_oid_records: Vec<GpuInstance> = Vec::new();
    for ((mask, has_normals, has_tangents), objs) in coalesced_groups {
        let inst_alpha = mask == MASK_ALPHA_SHADOW || mask == MASK_ALPHA_NOSHADOW;
        let inst_trans = mask == MASK_TRANS_SHADOW || mask == MASK_TRANS_NOSHADOW;
        any_alpha |= inst_alpha;
        any_trans |= inst_trans;

        let blas_idx = meshes.len();
        let batch_vo = total_verts;
        let batch_to = total_tris;
        let mut batch_vc = 0usize;
        let mut batch_tc = 0usize;
        for &oi in &objs {
            let obj = &scene.objects[oi];
            let mesh = &scene.meshes[obj.mesh_idx];
            let oid_slot = (tlas_total_final + extra_oid_records.len()) as u32;
            let shadow_flag = if obj.casts_shadow { 0 } else { 1u32 << 30 };
            let packed_oid = obj.id | shadow_flag | if obj.is_shadow_catcher { 1u32 << 31 } else { 0 };
            extra_oid_records.push(GpuInstance {
                meta: [packed_oid, 0, 0, mask],
                ..GpuInstance::default()
            });
            pack_slices.push(MeshPackSlice {
                scene_mesh_idx: obj.mesh_idx,
                static_obj_idx: Some(oi),
                vert_offset: batch_vo + batch_vc,
                vert_count: mesh.positions.len(),
                local_vert_base: batch_vc as u32,
                tri_offset: batch_to + batch_tc,
                tri_count: mesh.indices.len(),
                mat_override: obj.material_override.map(|v| v.min(mat_cap)),
                oid_slot,
            });
            batch_vc += mesh.positions.len();
            batch_tc += mesh.indices.len();
        }
        meshes.push(BlasMeshDesc {
            scene_mesh_idx: usize::MAX,
            vert_offset: batch_vo,
            vert_count: batch_vc,
            tri_offset: batch_to,
            tri_count: batch_tc,
            opaque: !inst_alpha,
        });
        total_verts += batch_vc;
        total_tris += batch_tc;

        // bit 4 (16u) signals merged static world-space BLAS: tri_mats packs (mat16 | oid_slot16<<16).
        let inst_flags = u32::from(has_normals)
            | (u32::from(has_tangents) << 1)
            | (u32::from(inst_alpha) << 2)
            | (u32::from(inst_trans) << 3)
            | (1u32 << 4);
        tlas_instances.push(TlasInstanceDesc {
            transform: Mat4::IDENTITY,
            blas_index: blas_idx as u32,
            mask,
            opaque: !inst_alpha,
        });
        gpu_instances.push(GpuInstance {
            xform_r0: [1.0, 0.0, 0.0, 0.0],
            xform_r1: [0.0, 1.0, 0.0, 0.0],
            xform_r2: [0.0, 0.0, 1.0, 0.0],
            nrm_r0: [1.0, 0.0, 0.0, f32::from_bits(batch_vo as u32)],
            nrm_r1: [0.0, 1.0, 0.0, f32::from_bits(batch_to as u32)],
            nrm_r2: [0.0, 0.0, 1.0, f32::from_bits(u32::MAX)],
            meta: [0, inst_flags, blas_idx as u32, mask],
        });
    }
    debug_assert_eq!(tlas_instances.len(), tlas_total_final);
    gpu_instances.extend(extra_oid_records);

    InstancedScenePlan {
        meshes,
        pack_slices,
        tlas_instances,
        gpu_instances,
        total_verts,
        total_tris,
        has_transmissive: any_trans,
        has_alpha_mask: any_alpha,
    }
}

/// Fill unique local-space (instanced) and baked world-space (coalesced static) `GpuVertex`,
/// `indices`, and `tri_mats` buffers in parallel across CPU cores.
pub fn pack_unique_meshes_into(
    scene: &Scene,
    plan: &InstancedScenePlan,
    verts_out: &mut [GpuVertex],
    indices_out: &mut [u32],
    tri_mats_out: &mut [u32],
) {
    assert!(verts_out.len() >= plan.total_verts);
    assert!(indices_out.len() >= plan.total_tris * 3);
    assert!(tri_mats_out.len() >= plan.total_tris);

    let mat_cap = scene.materials.len().saturating_sub(1) as u32;
    const VERT_CHUNK: usize = 8192;
    struct VertChunk {
        scene_mesh_idx: usize,
        static_obj_idx: Option<usize>,
        src_start: usize,
        count: usize,
        dst_offset: usize,
    }
    let mut v_chunks = Vec::new();
    for s_desc in &plan.pack_slices {
        let mut s = 0usize;
        while s < s_desc.vert_count {
            let c = (s_desc.vert_count - s).min(VERT_CHUNK);
            v_chunks.push(VertChunk {
                scene_mesh_idx: s_desc.scene_mesh_idx,
                static_obj_idx: s_desc.static_obj_idx,
                src_start: s,
                count: c,
                dst_offset: s_desc.vert_offset + s,
            });
            s += c;
        }
    }

    let vp = verts_out.as_mut_ptr() as usize;
    parallel_for_chunks(v_chunks.len(), |ci| {
        let ch = &v_chunks[ci];
        let mesh = &scene.meshes[ch.scene_mesh_idx];
        let has_n = mesh.normals.len() == mesh.positions.len();
        let has_uv = mesh.uvs.len() == mesh.positions.len();
        let has_t = mesh.tangents.len() == mesh.positions.len();
        // SAFETY: Chunks partition `[0..plan.total_verts)` disjointly.
        let dst = unsafe {
            std::slice::from_raw_parts_mut((vp as *mut GpuVertex).add(ch.dst_offset), ch.count)
        };
        if let Some(oi) = ch.static_obj_idx {
            let obj = &scene.objects[oi];
            let xform = obj.transform;
            let inv = obj.inv_transform;
            for k in 0..ch.count {
                let vi = ch.src_start + k;
                let p = xform.transform_point(mesh.positions[vi]);
                let uv = if has_uv { mesh.uvs[vi] } else { Vec2::ZERO };
                let n_oct = if has_n {
                    oct_encode_snorm16x2(Mat4::transform_normal_with_inv(inv, mesh.normals[vi]))
                } else {
                    0
                };
                let (t_oct, t_sign) = if has_t {
                    let tv = mesh.tangents[vi];
                    let wt = xform.transform_vector(Vec3::new(tv[0], tv[1], tv[2])).normalize();
                    (oct_encode_snorm16x2(wt), u32::from(tv[3] < 0.0))
                } else {
                    (0, 0)
                };
                dst[k] = GpuVertex {
                    pos_u: [p.x, p.y, p.z, uv.x],
                    attr: [n_oct, uv.y.to_bits(), t_oct, t_sign],
                };
            }
        } else {
            for k in 0..ch.count {
                let vi = ch.src_start + k;
                let p = mesh.positions[vi];
                let uv = if has_uv { mesh.uvs[vi] } else { Vec2::ZERO };
                let n_oct = if has_n { oct_encode_snorm16x2(mesh.normals[vi]) } else { 0 };
                let (t_oct, t_sign) = if has_t {
                    let tv = mesh.tangents[vi];
                    (
                        oct_encode_snorm16x2(Vec3::new(tv[0], tv[1], tv[2])),
                        u32::from(tv[3] < 0.0),
                    )
                } else {
                    (0, 0)
                };
                dst[k] = GpuVertex {
                    pos_u: [p.x, p.y, p.z, uv.x],
                    attr: [n_oct, uv.y.to_bits(), t_oct, t_sign],
                };
            }
        }
    });

    // Copy indices and per-triangle materials in parallel across fixed-size triangle chunks
    // so large mega-meshes scale across all CPU cores too.
    const TRI_CHUNK: usize = 16_384;
    struct TriChunk {
        slice_idx: usize,
        src_start: usize,
        count: usize,
    }
    let mut t_chunks = Vec::with_capacity(plan.pack_slices.len());
    for (si, s_desc) in plan.pack_slices.iter().enumerate() {
        let mut s = 0usize;
        while s < s_desc.tri_count {
            let c = (s_desc.tri_count - s).min(TRI_CHUNK);
            t_chunks.push(TriChunk { slice_idx: si, src_start: s, count: c });
            s += c;
        }
    }
    let ip = indices_out.as_mut_ptr() as usize;
    let mp = tri_mats_out.as_mut_ptr() as usize;
    parallel_for_chunks(t_chunks.len(), |ci| {
        let ch = &t_chunks[ci];
        let s_desc = &plan.pack_slices[ch.slice_idx];
        let mesh = &scene.meshes[s_desc.scene_mesh_idx];
        let max_v = s_desc.vert_count.saturating_sub(1) as u32;
        let v_base = s_desc.local_vert_base;
        let is_static = s_desc.static_obj_idx.is_some();
        let oid_hi = s_desc.oid_slot << 16;
        let dst_tri_off = s_desc.tri_offset + ch.src_start;
        // SAFETY: Chunks partition `[0..plan.total_tris)` disjointly.
        let (idx_dst, mat_dst) = unsafe {
            (
                std::slice::from_raw_parts_mut(
                    (ip as *mut u32).add(dst_tri_off * 3),
                    ch.count * 3,
                ),
                std::slice::from_raw_parts_mut(
                    (mp as *mut u32).add(dst_tri_off),
                    ch.count,
                ),
            )
        };
        let tris = &mesh.indices[ch.src_start..ch.src_start + ch.count];
        for (k, &[a, b, c]) in tris.iter().enumerate() {
            idx_dst[k * 3] = v_base + a.min(max_v);
            idx_dst[k * 3 + 1] = v_base + b.min(max_v);
            idx_dst[k * 3 + 2] = v_base + c.min(max_v);
            let ti = ch.src_start + k;
            let mat = s_desc
                .mat_override
                .unwrap_or_else(|| mesh.tri_materials.get(ti).copied().unwrap_or(0).min(mat_cap));
            mat_dst[k] = if is_static { (mat & 0xFFFF) | oid_hi } else { mat };
        }
    });
}

/// Precomputed flat RGBA8 texture heap layout for zero-copy GPU upload.
pub struct TextureHeapPlan {
    pub descs: Vec<GpuTexDesc>,
    pub total_bytes: usize,
}

/// Compute flat RGBA8 texture descriptors and total byte count without copying any pixels.
pub fn plan_texture_heap(scene: &Scene) -> TextureHeapPlan {
    let mut descs = Vec::with_capacity(scene.textures.len().max(1));
    let mut offset = 0usize;
    for tex in &scene.textures {
        let byte_len = if !tex.rgba8.is_empty() {
            tex.rgba8.len()
        } else {
            (tex.width as usize) * (tex.height as usize) * 4
        };
        descs.push(GpuTexDesc {
            offset: offset as u32,
            width: tex.width,
            height: tex.height,
            is_srgb: u32::from(tex.is_srgb),
        });
        offset += byte_len;
    }
    if descs.is_empty() {
        descs.push(GpuTexDesc { offset: 0, width: 1, height: 1, is_srgb: 0 });
    }
    TextureHeapPlan {
        descs,
        total_bytes: offset.max(4),
    }
}

/// Copy all scene textures directly into a pre-sized GPU buffer in parallel (zero intermediate `Vec<u8>`).
pub fn pack_textures_into(scene: &Scene, plan: &TextureHeapPlan, dst: &mut [u8]) {
    assert!(dst.len() >= plan.total_bytes);
    if scene.textures.is_empty() {
        dst[..4].copy_from_slice(&[255, 255, 255, 255]);
        return;
    }
    let dst_ptr = dst.as_mut_ptr() as usize;
    parallel_for_chunks(scene.textures.len(), |ti| {
        let tex = &scene.textures[ti];
        let off = plan.descs[ti].offset as usize;
        let byte_len = if !tex.rgba8.is_empty() {
            tex.rgba8.len()
        } else {
            (tex.width as usize) * (tex.height as usize) * 4
        };
        // SAFETY: Each texture owns a disjoint `[off .. off + byte_len)` slice in `dst`.
        let slice = unsafe { std::slice::from_raw_parts_mut((dst_ptr as *mut u8).add(off), byte_len) };
        if !tex.rgba8.is_empty() {
            slice.copy_from_slice(&tex.rgba8);
        } else if !tex.rgba32f.is_empty() {
            for (out, &v) in slice.iter_mut().zip(tex.rgba32f.iter()) {
                *out = (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        } else {
            slice.fill(255);
        }
    });
}

/// Pack materials, textures, power-CDF lights, and environment buffers.
pub fn pack_scene_non_geometry_only(
    scene: &Scene,
    env: &BakedEnv,
    plan_has_trans: bool,
    plan_has_alpha: bool,
) -> PackedNonGeometryArrays {
    let tex_plan = plan_texture_heap(scene);
    let mut tex_pixels = vec![0u8; tex_plan.total_bytes];
    pack_textures_into(scene, &tex_plan, &mut tex_pixels);
    let mut packed = pack_scene_metadata_only(scene, env, plan_has_trans, plan_has_alpha);
    packed.tex_descs = tex_plan.descs;
    packed.tex_pixels = tex_pixels;
    packed
}

/// Pack materials, power-CDF lights, and environment buffers without touching texture pixels
/// (pairs with zero-copy `plan_texture_heap` + `pack_textures_into`).
pub fn pack_scene_metadata_only(
    scene: &Scene,
    env: &BakedEnv,
    plan_has_trans: bool,
    plan_has_alpha: bool,
) -> PackedNonGeometryArrays {
    let tex_descs = Vec::new();
    let tex_pixels = Vec::new();

    // 2. Materials
    let mut has_transmissive = plan_has_trans;
    let mut has_alpha_mask = plan_has_alpha;
    let mut shader_ops = Vec::new();
    let mut materials = Vec::with_capacity(scene.materials.len().max(1));
    for mat in &scene.materials {
        let p = &mat.pbr;
        if (p.flags & LOBE_TRANSMISSION) != 0 && p.transmission_weight > 0.3 {
            has_transmissive = true;
        }
        if (p.flags & LOBE_ALPHA_MASK) != 0 {
            has_alpha_mask = true;
        }
        let mt = &mat.textures;
        let tid = |o: Option<u32>| o.map(|v| v as i32).unwrap_or(-1);
        let offset = shader_ops.len() as u32;
        let count = mat.svm.len().min(jolteon_ir::shader::MAX_OPS);
        shader_ops.extend_from_slice(&mat.svm[..count]);
        materials.push(GpuMaterial {
            specular_color: [p.specular_color[0], p.specular_color[1], p.specular_color[2], 0.0],
            shader_range: [
                offset,
                count as u32,
                p.transmission_depth.to_bits(),
                p.fuzz_roughness.to_bits(),
            ],
            base_color_metal: [p.base_color[0], p.base_color[1], p.base_color[2], p.base_metalness],
            spec_rough_ior_w: [
                p.specular_roughness.clamp(0.01, 1.0),
                p.specular_ior,
                p.specular_weight,
                p.coat_weight,
            ],
            trans_col_w: [
                p.transmission_color[0],
                p.transmission_color[1],
                p.transmission_color[2],
                p.transmission_weight,
            ],
            fuzz_col_w: [p.fuzz_color[0], p.fuzz_color[1], p.fuzz_color[2], p.fuzz_weight],
            emit_coat_fuzz_r: [
                p.emission_color[0] * p.emission_luminance,
                p.emission_color[1] * p.emission_luminance,
                p.emission_color[2] * p.emission_luminance,
                p.coat_roughness.clamp(0.01, 1.0),
            ],
            uv_xform: [
                mt.uv_transform.offset[0],
                mt.uv_transform.offset[1],
                mt.uv_transform.scale[0],
                mt.uv_transform.scale[1],
            ],
            tex_ids_a: [
                tid(mt.base_color),
                tid(mt.metallic_roughness),
                tid(mt.normal),
                tid(mt.occlusion),
            ],
            tex_ids_b: [
                f32::from_bits(tid(mt.emissive) as u32),
                mt.normal_scale,
                mt.occlusion_strength,
                f32::from_bits(p.flags),
            ],
            alpha_uv_rot: [p.opacity, p.alpha_cutoff, mt.uv_transform.rotation, p.transmission_dispersion],
        });
    }
    if shader_ops.is_empty() {
        shader_ops.push(jolteon_ir::SvmOp::default());
    }

    // 3. Lights with power-weighted CDF (suns weighted 20x, matching CPU LightSampler)
    let mut lights = Vec::with_capacity(scene.lights.len().max(1));
    let mut has_area_lights = false;
    let weights: Vec<f32> = scene
        .lights
        .iter()
        .map(|l| {
            let w = match l.kind {
                LightKind::Sun { .. } => l.color.luminance() * l.power * 20.0,
                _ => l.color.luminance() * l.power,
            };
            w.max(1e-4)
        })
        .collect();
    let total_w: f32 = weights.iter().sum::<f32>().max(1e-5);
    let mut cdf_acc = 0.0f32;
    let n_lights = scene.lights.len();
    for (li, l) in scene.lights.iter().enumerate() {
        let prob = (weights[li] / total_w).max(1e-6);
        cdf_acc += prob;
        let cdf = if li + 1 == n_lights { 1.0 } else { cdf_acc.min(1.0) };
        let cdf_info = [prob, cdf, weights[li], 0.0];
        let rad = l.radiance();
        let (id, scale) = l.angular_profile.map_or((-1.0, 0.0), |(id, scale)| (id as f32, scale));
        let profile = [id, scale, u8::from(l.visible_camera) as f32, l.falloff_smooth];
        match l.kind {
            LightKind::Sun { angular_diameter_rad } => lights.push(GpuLight {
                profile,
                pos_kind: [0.0, 0.0, 0.0, 0.0],
                dir_power: [l.dir.x, l.dir.y, l.dir.z, l.power],
                up_sx: [l.up.x, l.up.y, l.up.z, angular_diameter_rad],
                color_sy: [l.color.x * l.power, l.color.y * l.power, l.color.z * l.power, 0.0],
                extra: [angular_diameter_rad, 0.0, prob, 1.0],
                cdf_info,
            }),
            LightKind::Point { radius } => lights.push(GpuLight {
                profile,
                pos_kind: [l.pos.x, l.pos.y, l.pos.z, 1.0],
                dir_power: [0.0, 0.0, -1.0, l.power],
                up_sx: [0.0, 0.0, 1.0, radius],
                color_sy: [rad.x, rad.y, rad.z, 0.0],
                extra: [0.0, radius, prob, 1.0],
                cdf_info,
            }),
            LightKind::Spot { radius, outer_angle_rad, blend } => lights.push(GpuLight {
                profile,
                pos_kind: [l.pos.x, l.pos.y, l.pos.z, 2.0],
                dir_power: [l.dir.x, l.dir.y, l.dir.z, l.power],
                up_sx: [l.up.x, l.up.y, l.up.z, radius],
                color_sy: [rad.x, rad.y, rad.z, outer_angle_rad],
                extra: [blend, radius, prob, 1.0],
                cdf_info,
            }),
            LightKind::AreaRect { size_x, size_y, .. } => {
                has_area_lights = true;
                let (lr, lu, ln) = l.area_frame();
                lights.push(GpuLight {
                    profile,
                    pos_kind: [l.pos.x, l.pos.y, l.pos.z, if l.mesh_emitter { 5.0 } else { 3.0 }],
                    dir_power: [ln.x, ln.y, ln.z, l.power],
                    up_sx: [lr.x, lr.y, lr.z, size_x],
                    color_sy: [rad.x, rad.y, rad.z, size_y],
                    extra: [lu.x, lu.y, lu.z, prob],
                    cdf_info,
                });
            }
            LightKind::AreaDisk { radius, .. } => {
                has_area_lights = true;
                let (lr, lu, ln) = l.area_frame();
                lights.push(GpuLight {
                    profile,
                    pos_kind: [l.pos.x, l.pos.y, l.pos.z, 4.0],
                    dir_power: [ln.x, ln.y, ln.z, l.power],
                    up_sx: [lr.x, lr.y, lr.z, radius],
                    color_sy: [rad.x, rad.y, rad.z, PI * radius * radius],
                    extra: [lu.x, lu.y, lu.z, prob],
                    cdf_info,
                });
            }
        }
    }

    // 4. Environment (disable redundant 2D CDF NEE for constant/solid or pitch-black skies!)
    let mut sh_l2 = [[0.0f32; 4]; 9];
    for i in 0..9 {
        sh_l2[i] = [env.sh_l2[i].x, env.sh_l2[i].y, env.sh_l2[i].z, 0.0];
    }
    let skip_env_nee = matches!(scene.env.preset, jolteon_ir::EnvPreset::Solid(_))
        || env.pixels.iter().all(|p| p.luminance() <= 1e-5);
    let env_tw = if skip_env_nee { 0.0f32 } else { env.total_weight };
    let env_header = GpuEnvHeader {
        sh_l2,
        dims: [
            env.width as u32,
            env.height as u32,
            env_tw.to_bits(),
            env.rotation_rad.to_bits(),
        ],
        mip_info: [0; 4],
        _pad: [0; 4],
    };
    let env_pixels: Vec<[f32; 4]> = env.pixels.iter().map(|c| [c.x, c.y, c.z, 0.0]).collect();

    PackedNonGeometryArrays {
        materials,
        shader_ops,
        tex_descs,
        tex_pixels,
        lights,
        env_header,
        env_pixels,
        env_row_cdf: env.row_cdf.clone(),
        env_cond_cdf: env.cond_cdf.clone(),
        has_transmissive,
        has_alpha_mask,
        has_area_lights,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn build_frame_params(
    cam: &Camera,
    cfg: &RenderConfig,
    root_node: u32,
    num_lights: u32,
    has_transmissive: bool,
    has_alpha_mask: bool,
    has_area_lights: bool,
    frame_idx: u32,
    jit_px: (f32, f32),
    prev_cam: Option<&Camera>,
    taa_alpha: f32,
    is_still: bool,
) -> GpuFrameParams {
    let aspect = cfg.width as f32 / cfg.height.max(1) as f32;
    let (r, u, f) = cam.basis();
    let half_h = (cam.fov_y_deg * 0.5 * PI / 180.0).tan();
    let half_w = half_h * aspect;
    let (use_ortho, ortho_scale) = match cam.projection {
        CameraProjection::Perspective => (0u32, 1.0f32),
        CameraProjection::Orthographic { ortho_scale } => (1u32, ortho_scale),
    };
    let (p_pos, p_r, p_u, p_f, p_hw, p_hh) = if let Some(pc) = prev_cam {
        let (pr, pu, pf) = pc.basis();
        let phh = (pc.fov_y_deg * 0.5 * PI / 180.0).tan();
        let phw = phh * aspect;
        (pc.pos, pr, pu, pf, phw, phh)
    } else {
        (cam.pos, r, u, f, half_w, half_h)
    };
    let adaptive_thr = if cfg.spp >= 16 && cfg.adaptive_threshold > 0.0 {
        cfg.adaptive_threshold
    } else {
        0.0
    };
    GpuFrameParams {
        path_clamp: [0.0, cfg.indirect_clamp, 0.0, adaptive_thr],
        lens: [cam.aperture_radius(), cam.focus_distance, cam.aperture_blades as f32, cam.aperture_rotation],
        aperture_scale: [1.0 / cam.aperture_ratio.max(0.01), 0.0, 0.0, 0.0],
        cam_pos_near: [cam.pos.x, cam.pos.y, cam.pos.z, cam.z_near],
        cam_right_hw: [r.x, r.y, r.z, half_w],
        cam_up_hh: [u.x, u.y, u.z, half_h],
        cam_fwd_far: [f.x, f.y, f.z, cam.z_far],
        shift_jit: [cam.shift_x, cam.shift_y, jit_px.0, jit_px.1],
        dims_spp_bounces: [cfg.width, cfg.height, cfg.spp.max(1), cfg.max_bounces],
        flags_seed: [root_node, num_lights, cfg.seed, frame_idx],
        opts: [
            u32::from(has_transmissive)
                | (u32::from(has_alpha_mask) << 1)
                | (u32::from(has_area_lights) << 2),
            u32::from(cfg.transparent_bg),
            use_ortho,
            ortho_scale.to_bits(),
        ],
        prev_pos_taa: [p_pos.x, p_pos.y, p_pos.z, taa_alpha],
        prev_fwd_still: [p_f.x, p_f.y, p_f.z, if is_still { 1.0 } else { 0.0 }],
        prev_right_hw: [p_r.x, p_r.y, p_r.z, p_hw],
        prev_up_hh: [p_u.x, p_u.y, p_u.z, p_hh],
    }
}
