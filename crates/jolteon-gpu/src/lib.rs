//! Optional native GPU renderer. Metal and Vulkan share scene packing, shader
//! arithmetic, render passes, neural weights and the CPU image-quality audit.

#[cfg(target_os = "macos")]
mod metal_ffi;
#[cfg(any(target_os = "macos", test))]
mod shader_preamble;
pub mod upload;

#[inline]
#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
fn halton(mut idx: u32, base: u32) -> f32 {
    let mut f = 1.0f32;
    let mut r = 0.0f32;
    let inv_b = 1.0f32 / base as f32;
    while idx > 0 {
        f *= inv_b;
        r += f * (idx % base) as f32;
        idx /= base;
    }
    r
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod vulkan;

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
mod imp {
    use super::halton;
    #[cfg(target_os = "macos")]
    use crate::metal_ffi::{
        MetalAccelerationStructure as AccelerationStructure, MetalArg as Arg, MetalBuffer as Buffer,
        MetalCommandQueue as CommandQueue, MetalComputePipeline as ComputePipeline,
        MetalDevice as Device, MetalLibrary as Library,
    };
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    use crate::vulkan::{AccelerationStructure, Arg, Buffer, CommandQueue, ComputePipeline, Device, Library};
    #[cfg(target_os = "macos")]
    use crate::upload::{pack_scene_metadata_only, pack_textures_into, plan_texture_heap};
    #[cfg(not(target_os = "macos"))]
    use crate::upload::{pack_scene_non_geometry_only, PackedNonGeometryArrays};
    use crate::upload::{
        build_frame_params, pack_unique_meshes_into, plan_instanced_scene, GpuFrameParams,
        GpuNeuralParams, GpuPixelOut, GpuPostParams, GpuVertex,
    };
    use jolteon_bvh::SceneBvh;
    use jolteon_cpu::env::BakedEnv;
    use jolteon_cpu::postfx::RenderBuffers;
    use jolteon_cpu::sampler::parallel_for_chunks;
    use jolteon_cpu::{oracle, postfx, realtime, RenderOutput};
    use jolteon_ir::{Camera, DenoiseMode, RenderConfig, RenderEngineKind, Scene, ToneMapper, Vec3};
    use std::cell::OnceCell;
    use std::time::Instant;

    #[cfg(target_os = "macos")]
    const MSL_SOURCE: &str = include_str!("shaders.metal");
    const METAL_SR_WEIGHTS: &[u8] = include_bytes!("../weights/metal_sr_kpcn.bin");
    const METAL_RR_WEIGHTS: &[u8] = include_bytes!("../weights/metal_rr_kpcn.bin");
    const METAL_RR_BANK_BYTES: usize = 1416;
    const METAL_RR_V7_BYTES: usize = METAL_RR_BANK_BYTES * 5;
    const _: () = assert!(METAL_SR_WEIGHTS.len() == 552);
    const _: () = assert!(
        METAL_RR_WEIGHTS.len() == METAL_RR_BANK_BYTES || METAL_RR_WEIGHTS.len() == METAL_RR_V7_BYTES
    );
    const SHARC_SLOTS: usize = 65536;

    /// Promote a legacy 1,416 B v6 `KPCNWeights` bank into an exact-equivalent 7,080 B v7 5-bank table.
    fn expand_v6_rr_weights_to_v7(v6: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; METAL_RR_V7_BYTES];
        // Bank 0 (diffuse step=1): copy v6 bank and zero outputs 9..11 (W2 rows 9..12, B2[9..12])
        out[..METAL_RR_BANK_BYTES].copy_from_slice(v6);
        out[1248..1392].fill(0);
        out[1410..1416].fill(0);
        // Banks 1 & 2 (diffuse step=2, 4): exact v6 3x3 Gaussian logits in B2[0..9]
        const F16_LN_0625: u16 = 0xC18C;
        const F16_LN_125: u16 = 0xC029;
        const F16_LN_25: u16 = 0xBD8C;
        const GAUSS_B2: [u16; 9] = [
            F16_LN_0625, F16_LN_125, F16_LN_0625,
            F16_LN_125,  F16_LN_25,  F16_LN_125,
            F16_LN_0625, F16_LN_125, F16_LN_0625,
        ];
        for bank in [1usize, 2usize] {
            let base = bank * METAL_RR_BANK_BYTES + 1392;
            for (i, bits) in GAUSS_B2.iter().enumerate() {
                let le = bits.to_le_bytes();
                out[base + i * 2] = le[0];
                out[base + i * 2 + 1] = le[1];
            }
        }
        // Banks 3 & 4 (specular step=1, 2): exact v6 center=1.0, neighbors=0.5 logits in B2[0..9]
        const F16_LN_50: u16 = 0xB98C;
        const SPEC_B2: [u16; 9] = [
            F16_LN_50, F16_LN_50, F16_LN_50,
            F16_LN_50, 0x0000,    F16_LN_50,
            F16_LN_50, F16_LN_50, F16_LN_50,
        ];
        for bank in [3usize, 4usize] {
            let base = bank * METAL_RR_BANK_BYTES + 1392;
            for (i, bits) in SPEC_B2.iter().enumerate() {
                let le = bits.to_le_bytes();
                out[base + i * 2] = le[0];
                out[base + i * 2 + 1] = le[1];
            }
        }
        out
    }

    /// Native compute device with ray queries, `MetalSR` v6 (552 B), and `MetalRR` v7 (7,080 B 5-bank KPCN + SHaRC) pipelines.
    /// Compute pipelines are compiled lazily on first use so cold single-mode renders skip unused kernels.
    pub struct GpuContext {
        device: Device,
        queue: CommandQueue,
        lib: Library,
        pso_realtime: OnceCell<ComputePipeline>,
        pso_pathtrace: OnceCell<ComputePipeline>,
        pso_tonemap_cas: OnceCell<ComputePipeline>,
        pso_sr_analysis: OnceCell<ComputePipeline>,
        pso_sr_resolve: OnceCell<ComputePipeline>,
        pso_copy_prev_nd: OnceCell<ComputePipeline>,
        pso_tonemap_cas_sr: OnceCell<ComputePipeline>,
        pso_rr_sharc_pre: OnceCell<ComputePipeline>,
        pso_rr_kpcn_diffuse: OnceCell<ComputePipeline>,
        pso_rr_spec_filter: OnceCell<ComputePipeline>,
        pso_rr_remod: OnceCell<ComputePipeline>,
        sr_weights: Buffer,
        rr_weights: Buffer,
        filmic_lut: Buffer,
        device_name: String,
    }

    pub const BACKEND_NAME: &str = if cfg!(target_os = "macos") { "metal" } else { "vulkan" };

    impl GpuContext {
        pub fn new() -> Result<Self, String> {
            let sr_env = std::env::var("JOLTEON_SR_WEIGHTS")
                .ok()
                .filter(|s| !s.is_empty())
                .map(|p| std::fs::read(&p).map_err(|e| format!("read JOLTEON_SR_WEIGHTS '{p}': {e}")))
                .transpose()?;
            let rr_env = std::env::var("JOLTEON_RR_WEIGHTS")
                .ok()
                .filter(|s| !s.is_empty())
                .map(|p| std::fs::read(&p).map_err(|e| format!("read JOLTEON_RR_WEIGHTS '{p}': {e}")))
                .transpose()?;
            Self::new_with_weights(sr_env.as_deref(), rr_env.as_deref())
        }

        pub fn new_with_weights(
            sr_override: Option<&[u8]>,
            rr_override: Option<&[u8]>,
        ) -> Result<Self, String> {
            let sr_bytes = match sr_override {
                Some(b) => {
                    if b.len() != METAL_SR_WEIGHTS.len() {
                        return Err(format!(
                            "MetalSR weights must be {} bytes, got {} bytes",
                            METAL_SR_WEIGHTS.len(),
                            b.len()
                        ));
                    }
                    b
                }
                None => METAL_SR_WEIGHTS,
            };
            let rr_raw = rr_override.unwrap_or(METAL_RR_WEIGHTS);
            let rr_expanded: Vec<u8>;
            let rr_bytes: &[u8] = match rr_raw.len() {
                METAL_RR_V7_BYTES => rr_raw,
                METAL_RR_BANK_BYTES => {
                    rr_expanded = expand_v6_rr_weights_to_v7(rr_raw);
                    &rr_expanded
                }
                other => {
                    return Err(format!(
                        "MetalRR weights must be {} bytes (v7) or {} bytes (v6), got {} bytes",
                        METAL_RR_V7_BYTES, METAL_RR_BANK_BYTES, other
                    ));
                }
            };
            let device = Device::system_default()?;
            let device_name = device.name();
            let queue = device.new_command_queue()?;
            #[cfg(target_os = "macos")]
            let lib = {
                if !device.supports_raytracing() {
                    return Err(format!("Metal device '{}' does not support Metal 3 hardware ray tracing", device.name()));
                }
                let source = crate::shader_preamble::generate() + MSL_SOURCE;
                device.new_library_with_source(&source)?
            };
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            let lib = Library;
            let sr_weights = device.new_buffer_from_slice(sr_bytes)?;
            let rr_weights = device.new_buffer_from_slice(rr_bytes)?;
            let filmic_lut = device.new_buffer_from_slice(&postfx::FILMIC_LUT.map(u32::from))?;
            Ok(Self {
                device,
                queue,
                lib,
                pso_realtime: OnceCell::new(),
                pso_pathtrace: OnceCell::new(),
                pso_tonemap_cas: OnceCell::new(),
                pso_sr_analysis: OnceCell::new(),
                pso_sr_resolve: OnceCell::new(),
                pso_copy_prev_nd: OnceCell::new(),
                pso_tonemap_cas_sr: OnceCell::new(),
                pso_rr_sharc_pre: OnceCell::new(),
                pso_rr_kpcn_diffuse: OnceCell::new(),
                pso_rr_spec_filter: OnceCell::new(),
                pso_rr_remod: OnceCell::new(),
                sr_weights,
                rr_weights,
                filmic_lut,
                device_name,
            })
        }

        fn pso_for<'a>(
            &'a self,
            slot: &'a OnceCell<ComputePipeline>,
            name: &'static str,
        ) -> Result<&'a ComputePipeline, String> {
            if let Some(p) = slot.get() {
                return Ok(p);
            }
            let built = self.device.new_compute_pipeline(&self.lib, name)?;
            Ok(slot.get_or_init(|| built))
        }

        fn pso_realtime(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_realtime, "kernel_realtime") }
        fn pso_pathtrace(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_pathtrace, "kernel_pathtrace") }
        fn pso_tonemap_cas(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_tonemap_cas, "kernel_tonemap_cas") }
        fn pso_sr_analysis(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_sr_analysis, "kernel_sr_analysis") }
        fn pso_sr_resolve(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_sr_resolve, "kernel_sr_resolve") }
        fn pso_copy_prev_nd(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_copy_prev_nd, "kernel_copy_prev_nd") }
        fn pso_tonemap_cas_sr(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_tonemap_cas_sr, "kernel_tonemap_cas_sr") }
        fn pso_rr_sharc_pre(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_rr_sharc_pre, "kernel_rr_sharc_pre") }
        fn pso_rr_kpcn_diffuse(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_rr_kpcn_diffuse, "kernel_rr_kpcn_diffuse") }
        fn pso_rr_spec_filter(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_rr_spec_filter, "kernel_rr_spec_filter") }
        fn pso_rr_remod(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_rr_remod, "kernel_rr_remod") }

        pub fn device_name(&self) -> &str {
            &self.device_name
        }

        /// Pre-warm the exact compute pipelines needed for `cfg` (safe to call on the background
        /// startup thread while scene loading runs on the main thread).
        pub fn warm_pipelines(&self, cfg: &RenderConfig) {
            match cfg.engine {
                RenderEngineKind::Path => {
                    let _ = self.pso_pathtrace();
                    if cfg.denoise != DenoiseMode::Off {
                        let _ = self.pso_rr_sharc_pre();
                        let _ = self.pso_rr_kpcn_diffuse();
                        let _ = self.pso_rr_spec_filter();
                        let _ = self.pso_rr_remod();
                    }
                }
                RenderEngineKind::Realtime => {
                    let _ = self.pso_realtime();
                    let scale = cfg.rt_render_scale.clamp(0.5, 1.0);
                    let rw = scaled_extent(cfg.width, scale);
                    let rh = scaled_extent(cfg.height, scale);
                    if rw != cfg.width || rh != cfg.height {
                        let _ = self.pso_sr_analysis();
                        let _ = self.pso_sr_resolve();
                        let _ = self.pso_copy_prev_nd();
                        let _ = self.pso_tonemap_cas_sr();
                    }
                }
                RenderEngineKind::Fast => {
                    let _ = self.pso_realtime();
                }
            }
        }
    }

    /// Scene geometry (2-level BLAS/TLAS + compact indexed vertices/instances), materials,
    /// mipmapped RGBA8 textures, power-CDF lights, and environment buffers.
    /// Reused across turntable / interactive camera frames with 0 ms re-upload.
    pub struct GpuUploadedScene {
        pub accel: AccelerationStructure,
        pub verts: Buffer,
        pub tri_indices: Buffer,
        pub tri_mats: Buffer,
        pub instances: Buffer,
        pub materials: Buffer,
        pub shader_ops: Buffer,
        pub tex_descs: Buffer,
        pub tex_pixels: Buffer,
        pub lights: Buffer,
        pub env_header: Buffer,
        pub env_pixels: Buffer,
        pub env_row_cdf: Buffer,
        pub env_cond_cdf: Buffer,
        pub root_node: u32,
        pub num_lights: u32,
        pub has_transmissive: bool,
        pub has_alpha_mask: bool,
        pub has_area_lights: bool,
    }

    impl GpuUploadedScene {
        /// Upload geometry via 2-level BLAS/TLAS instancing and compact indexed vertex attributes
        /// directly from `Scene` without building a CPU `SceneBvh`.
        pub fn upload_scene(
            ctx: &GpuContext,
            scene: &Scene,
            env: &BakedEnv,
            include_hulls: bool,
            lod_level: u8,
        ) -> Result<Self, String> {
            let plan = plan_instanced_scene(scene, include_hulls, lod_level);
            if plan.total_tris == 0 || plan.total_verts == 0 || plan.tlas_instances.is_empty() {
                return Err("GPU HW-BVH: empty scene geometry".into());
            }

            #[cfg(target_os = "macos")]
            {
                // Zero-copy Apple Silicon Unified Memory path: pack unique local-space vertices
                // and indices directly into shared MTLBuffers and build unique BLASes + 1 TLAS
                // while overlapping zero-copy texture + material/light/env upload on CPU.
                let mut verts = ctx
                    .device
                    .new_buffer_empty(plan.total_verts * std::mem::size_of::<GpuVertex>())?;
                let mut tri_indices = ctx
                    .device
                    .new_buffer_empty(plan.total_tris * 3 * std::mem::size_of::<u32>())?;
                let mut tri_mats = ctx
                    .device
                    .new_buffer_empty(plan.total_tris * std::mem::size_of::<u32>())?;
                pack_unique_meshes_into(
                    scene,
                    &plan,
                    verts.as_mut_slice::<GpuVertex>(plan.total_verts),
                    tri_indices.as_mut_slice::<u32>(plan.total_tris * 3),
                    tri_mats.as_mut_slice::<u32>(plan.total_tris),
                );
                let (accel, rest) = ctx.device.build_instanced_acceleration_structure_with_overlap(
                    &ctx.queue,
                    &verts,
                    &tri_indices,
                    &plan.meshes,
                    &plan.tlas_instances,
                    || {
                        let instances = ctx.device.new_buffer_from_slice(&plan.gpu_instances)?;
                        let tex_plan = plan_texture_heap(scene);
                        let mut tex_pixels = ctx.device.new_buffer_empty(tex_plan.total_bytes)?;
                        pack_textures_into(
                            scene,
                            &tex_plan,
                            tex_pixels.as_mut_slice::<u8>(tex_plan.total_bytes),
                        );
                        let tex_descs = ctx.device.new_buffer_from_slice(&tex_plan.descs)?;
                        let meta = pack_scene_metadata_only(
                            scene,
                            env,
                            plan.has_transmissive,
                            plan.has_alpha_mask,
                        );
                        let materials = ctx.device.new_buffer_from_slice(&meta.materials)?;
                        let shader_ops = ctx.device.new_buffer_from_slice(&meta.shader_ops)?;
                        let lights = ctx.device.new_buffer_from_slice(&meta.lights)?;
                        let env_header = ctx.device.new_buffer_from_slice(&[meta.env_header])?;
                        let env_pixels = ctx.device.new_buffer_from_slice(&meta.env_pixels)?;
                        let env_row_cdf = ctx.device.new_buffer_from_slice(&meta.env_row_cdf)?;
                        let env_cond_cdf = ctx.device.new_buffer_from_slice(&meta.env_cond_cdf)?;
                        Ok((
                            instances,
                            materials,
                            shader_ops,
                            tex_descs,
                            tex_pixels,
                            lights,
                            env_header,
                            env_pixels,
                            env_row_cdf,
                            env_cond_cdf,
                            meta.has_transmissive,
                            meta.has_alpha_mask,
                            meta.has_area_lights,
                        ))
                    },
                )?;
                let (
                    instances,
                    materials,
                    shader_ops,
                    tex_descs,
                    tex_pixels,
                    lights,
                    env_header,
                    env_pixels,
                    env_row_cdf,
                    env_cond_cdf,
                    has_transmissive,
                    has_alpha_mask,
                    has_area_lights,
                ) = rest;
                Ok(Self {
                    accel,
                    verts,
                    tri_indices,
                    tri_mats,
                    instances,
                    materials,
                    shader_ops,
                    tex_descs,
                    tex_pixels,
                    lights,
                    env_header,
                    env_pixels,
                    env_row_cdf,
                    env_cond_cdf,
                    root_node: 0,
                    num_lights: scene.lights.len() as u32,
                    has_transmissive,
                    has_alpha_mask,
                    has_area_lights,
                })
            }

            #[cfg(not(target_os = "macos"))]
            {
                let mut v_vec = vec![GpuVertex::default(); plan.total_verts];
                let mut i_vec = vec![0u32; plan.total_tris * 3];
                let mut m_vec = vec![0u32; plan.total_tris];
                pack_unique_meshes_into(scene, &plan, &mut v_vec, &mut i_vec, &mut m_vec);
                let accel = ctx.device.build_instanced_acceleration_structure(
                    &ctx.queue,
                    &v_vec,
                    &i_vec,
                    &plan.meshes,
                    &plan.tlas_instances,
                )?;
                let verts = ctx.device.new_buffer_from_slice(&v_vec)?;
                let tri_indices = ctx.device.new_buffer_from_slice(&i_vec)?;
                let tri_mats = ctx.device.new_buffer_from_slice(&m_vec)?;
                let instances = ctx.device.new_buffer_from_slice(&plan.gpu_instances)?;
                let packed = pack_scene_non_geometry_only(
                    scene,
                    env,
                    plan.has_transmissive,
                    plan.has_alpha_mask,
                );
                Self::upload_non_geometry(
                    ctx,
                    scene,
                    accel,
                    verts,
                    tri_indices,
                    tri_mats,
                    instances,
                    packed,
                )
            }
        }

        pub fn upload(
            ctx: &GpuContext,
            scene: &Scene,
            _bvh: &SceneBvh,
            env: &BakedEnv,
        ) -> Result<Self, String> {
            Self::upload_scene(ctx, scene, env, false, 0)
        }

        #[cfg(not(target_os = "macos"))]
        #[allow(clippy::too_many_arguments)]
        fn upload_non_geometry(
            ctx: &GpuContext,
            scene: &Scene,
            accel: AccelerationStructure,
            verts: Buffer,
            tri_indices: Buffer,
            tri_mats: Buffer,
            instances: Buffer,
            packed: PackedNonGeometryArrays,
        ) -> Result<Self, String> {
            let materials = ctx.device.new_buffer_from_slice(&packed.materials)?;
            let tex_descs = ctx.device.new_buffer_from_slice(&packed.tex_descs)?;
            let tex_pixels = ctx.device.new_buffer_from_slice(&packed.tex_pixels)?;
            let lights = ctx.device.new_buffer_from_slice(&packed.lights)?;
            let env_header = ctx.device.new_buffer_from_slice(&[packed.env_header])?;
            let env_pixels = ctx.device.new_buffer_from_slice(&packed.env_pixels)?;
            let env_row_cdf = ctx.device.new_buffer_from_slice(&packed.env_row_cdf)?;
            let env_cond_cdf = ctx.device.new_buffer_from_slice(&packed.env_cond_cdf)?;
            Ok(Self {
                accel,
                verts,
                tri_indices,
                tri_mats,
                instances,
                materials,
                shader_ops: ctx.device.new_buffer_from_slice(&packed.shader_ops)?,
                tex_descs,
                tex_pixels,
                lights,
                env_header,
                env_pixels,
                env_row_cdf,
                env_cond_cdf,
                root_node: 0,
                num_lights: scene.lights.len() as u32,
                has_transmissive: packed.has_transmissive,
                has_alpha_mask: packed.has_alpha_mask,
                has_area_lights: packed.has_area_lights,
            })
        }
    }

    /// Reusable per-resolution Unified Memory ping-pong buffers for zero-alloc GPU real-time + `MetalSR` v6 frames.
    pub struct GpuRealtimeSession {
        out_buf: Buffer,
        history_buf: Buffer,
        mv_buf: Buffer,
        prev_nd_buf: Buffer,
        sr_ctrl0: Buffer,
        sr_ctrl1: Buffer,
        sr_ycc_m1: Buffer,
        sr_ycc_sig: Buffer,
        sr_hist_a: Buffer,
        sr_hist_b: Buffer,
        fp_buf: Buffer,
        np_buf: Buffer,
        pp_buf: Buffer,
        rgba8_buf: Buffer,
        render_w: u32,
        render_h: u32,
        out_w: u32,
        out_h: u32,
        frame_idx: u32,
        ping_pong: bool,
        prev_cam: Option<Camera>,
    }

    fn pixel_count(width: u32, height: u32) -> Result<usize, String> {
        let count = width.checked_mul(height).filter(|&n| n > 0)
            .ok_or("GPU image dimensions must fit a nonempty 32-bit pixel grid")? as usize;
        if count > isize::MAX as usize / std::mem::size_of::<GpuPixelOut>() {
            return Err("GPU image buffers exceed the address space".into());
        }
        Ok(count)
    }

    fn scaled_extent(full: u32, scale: f32) -> u32 {
        if scale >= 1.0 { return full; }
        let rounded = (full as f32 * scale).round() as u32;
        (rounded.saturating_add(1) & !1).max(32).min(full)
    }

    impl GpuRealtimeSession {
        pub fn new(ctx: &GpuContext, render_w: u32, render_h: u32, _num_lights: usize) -> Result<Self, String> {
            Self::new_with_out(ctx, render_w, render_h, render_w, render_h)
        }

        fn new_with_out(ctx: &GpuContext, render_w: u32, render_h: u32, out_w: u32, out_h: u32) -> Result<Self, String> {
            let n = pixel_count(render_w, render_h)?;
            let n_out = pixel_count(out_w, out_h)?;
            let out_buf = ctx.device.new_readback_buffer(n * std::mem::size_of::<GpuPixelOut>())?;
            let history_buf = ctx.device.new_buffer_empty(n * std::mem::size_of::<[f32; 4]>())?;
            let mv_buf = ctx.device.new_buffer_empty(n * std::mem::size_of::<[f32; 2]>())?;
            let prev_nd_buf = ctx.device.new_buffer_empty(n * std::mem::size_of::<[f32; 4]>())?;
            let sr_ctrl0 = ctx.device.new_buffer_empty(n * 8)?;    // half4
            let sr_ctrl1 = ctx.device.new_buffer_empty(n * 8)?;    // half4
            let sr_ycc_m1 = ctx.device.new_buffer_empty(n * 8)?;   // half4
            let sr_ycc_sig = ctx.device.new_buffer_empty(n * 8)?;  // half4
            let sr_hist_a = ctx.device.new_buffer_empty(n_out * 8)?; // half4
            let sr_hist_b = ctx.device.new_buffer_empty(n_out * 8)?; // half4
            let fp_buf = ctx.device.new_buffer_empty(std::mem::size_of::<GpuFrameParams>())?;
            let np_buf = ctx.device.new_buffer_empty(std::mem::size_of::<GpuNeuralParams>())?;
            let pp_buf = ctx.device.new_buffer_empty(std::mem::size_of::<GpuPostParams>())?;
            let rgba8_buf = ctx.device.new_readback_buffer(n_out * 4)?;
            Ok(Self {
                out_buf,
                history_buf,
                mv_buf,
                prev_nd_buf,
                sr_ctrl0,
                sr_ctrl1,
                sr_ycc_m1,
                sr_ycc_sig,
                sr_hist_a,
                sr_hist_b,
                fp_buf,
                np_buf,
                pp_buf,
                rgba8_buf,
                render_w,
                render_h,
                out_w,
                out_h,
                frame_idx: 0,
                ping_pong: false,
                prev_cam: None,
            })
        }

        fn ensure_size(&mut self, ctx: &GpuContext, rw: u32, rh: u32, ow: u32, oh: u32) -> Result<(), String> {
            if self.render_w == rw && self.render_h == rh && self.out_w == ow && self.out_h == oh {
                return Ok(());
            }
            *self = Self::new_with_out(ctx, rw, rh, ow, oh)?;
            Ok(())
        }
    }

    fn tonemap_to_u32(t: ToneMapper) -> f32 {
        match t {
            ToneMapper::Agx => 0.0,
            ToneMapper::AgxPunchy => 1.0,
            ToneMapper::AgxHighContrast => 2.0,
            ToneMapper::PbrNeutral => 3.0,
            ToneMapper::AcesFitted => 4.0,
            ToneMapper::Standard => 5.0,
            ToneMapper::Filmic => 6.0,
        }
    }

    fn unpack_gpu_pixels(raw: &[GpuPixelOut], buf: &mut RenderBuffers, width: u32, height: u32, num_lights: usize) {
        let w = width as usize;
        let h = height as usize;
        let n = w * h;
        if buf.width != width || buf.height != height || buf.beauty.len() != n {
            *buf = RenderBuffers::new(width, height, num_lights);
        }

        let beauty_ptr = buf.beauty.as_mut_ptr() as usize;
        let alpha_ptr = buf.alpha.as_mut_ptr() as usize;
        let albedo_ptr = buf.albedo.as_mut_ptr() as usize;
        let rough_ptr = buf.roughness.as_mut_ptr() as usize;
        let normal_ptr = buf.normal.as_mut_ptr() as usize;
        let depth_ptr = buf.depth.as_mut_ptr() as usize;
        let var_ptr = buf.variance.as_mut_ptr() as usize;
        let oid_ptr = buf.obj_id.as_mut_ptr() as usize;
        let bypass_ptr = buf.bypass_denoise.as_mut_ptr() as usize;

        let mut row_stats: Vec<(u64, u64, usize)> = vec![(0, 0, 0); h];
        let stats_ptr = row_stats.as_mut_ptr() as usize;
        let mut vars: Vec<f32> = vec![0.0; (n + 3) / 4];
        let vars_ptr = vars.as_mut_ptr() as usize;

        parallel_for_chunks(h, |y| {
            let row_off = y * w;
            let mut sh_hits = 0u64;
            let mut sh_tests = 0u64;
            let mut conv_cnt = 0usize;

            // SAFETY: Each row `y` accesses disjoint pixel ranges `[y*w .. (y+1)*w)`, `row_stats[y]`,
            // and disjoint `vars[i / 4]` indices (`i & 3 == 0` maps uniquely across all rows).
            unsafe {
                let beauty = std::slice::from_raw_parts_mut((beauty_ptr as *mut Vec3).add(row_off), w);
                let alpha = std::slice::from_raw_parts_mut((alpha_ptr as *mut f32).add(row_off), w);
                let albedo = std::slice::from_raw_parts_mut((albedo_ptr as *mut Vec3).add(row_off), w);
                let rough = std::slice::from_raw_parts_mut((rough_ptr as *mut f32).add(row_off), w);
                let normal = std::slice::from_raw_parts_mut((normal_ptr as *mut Vec3).add(row_off), w);
                let depth = std::slice::from_raw_parts_mut((depth_ptr as *mut f32).add(row_off), w);
                let variance = std::slice::from_raw_parts_mut((var_ptr as *mut f32).add(row_off), w);
                let obj_id = std::slice::from_raw_parts_mut((oid_ptr as *mut u32).add(row_off), w);
                let bypass = std::slice::from_raw_parts_mut((bypass_ptr as *mut bool).add(row_off), w);

                for x in 0..w {
                    let i = row_off + x;
                    let p = &raw[i];
                    beauty[x] = Vec3::new(p.beauty_alpha[0], p.beauty_alpha[1], p.beauty_alpha[2]);
                    alpha[x] = p.beauty_alpha[3];
                    albedo[x] = Vec3::new(p.albedo_rough[0], p.albedo_rough[1], p.albedo_rough[2]);
                    rough[x] = p.albedo_rough[3];
                    normal[x] = Vec3::new(p.normal_depth[0], p.normal_depth[1], p.normal_depth[2]);
                    let d = if p.normal_depth[3] >= 1e20 { f32::INFINITY } else { p.normal_depth[3] };
                    depth[x] = d;
                    variance[x] = p.meta[0];
                    obj_id[x] = p.meta[1].to_bits();
                    bypass[x] = p.meta[2].to_bits() != 0;

                    if d.is_finite() {
                        sh_tests += 1;
                        if p.meta[3] > 0.25 {
                            sh_hits += 1;
                        }
                    }
                    if i & 3 == 0 {
                        let sd = p.meta[0].max(0.0).sqrt();
                        *(vars_ptr as *mut f32).add(i >> 2) = sd;
                        if sd < 0.03 {
                            conv_cnt += 1;
                        }
                    }
                }
                *(stats_ptr as *mut (u64, u64, usize)).add(y) = (sh_hits, sh_tests, conv_cnt);
            }
        });

        let mut sh_hits = 0u64;
        let mut sh_tests = 0u64;
        let mut conv_cnt = 0usize;
        for (h_cnt, t_cnt, c_cnt) in row_stats {
            sh_hits += h_cnt;
            sh_tests += t_cnt;
            conv_cnt += c_cnt;
        }
        buf.shadow_hits = sh_hits;
        buf.shadow_tests = sh_tests;
        if !vars.is_empty() {
            let p95_idx = ((vars.len() - 1) as f32 * 0.95) as usize;
            let (_, &mut p95, _) = vars.select_nth_unstable_by(p95_idx, |a, b| a.total_cmp(b));
            buf.noise_p95 = p95;
            buf.converged_pct = 100.0 * conv_cnt as f32 / vars.len() as f32;
        }
    }

    fn cameras_match(a: &Camera, b: &Camera) -> bool {
        (a.pos - b.pos).len_sq() < 1e-8
            && (a.target - b.target).len_sq() < 1e-8
            && (a.fov_y_deg - b.fov_y_deg).abs() < 1e-4
    }

    /// Render a path-traced, fast, or realtime frame on the selected native GPU.
    pub fn render_scene_gpu(
        ctx: &GpuContext,
        scene: &Scene,
        cfg: &RenderConfig,
    ) -> Result<RenderOutput, String> {
        let pixel_count = pixel_count(cfg.width, cfg.height)?;
        let prof = std::env::var_os("JOLTEON_PROFILE").is_some();
        let t0 = Instant::now();
        let baked_env = BakedEnv::build(&scene.env);
        let t_env = t0.elapsed().as_secs_f64() * 1000.0;
        let t_up0 = Instant::now();
        let gpu_scene = GpuUploadedScene::upload_scene(
            ctx,
            scene,
            &baked_env,
            cfg.include_collision_hulls,
            cfg.lod_level,
        )?;
        let t_upload = t_up0.elapsed().as_secs_f64() * 1000.0;
        let t_kern0 = Instant::now();

        let mut gpu_rr_applied = false;
        let mut gpu_sr_applied = false;
        let mut buffers = match cfg.engine {
            RenderEngineKind::Path => {
                let n = pixel_count;
                let w = cfg.width as usize;
                let h = cfg.height as usize;
                let out_buf = ctx.device.new_readback_buffer(n * std::mem::size_of::<GpuPixelOut>())?;
                let rr_diff_a = ctx.device.new_buffer_empty(n * 8)?;
                let rr_diff_b = ctx.device.new_buffer_empty(n * 8)?;
                let rr_spec_a = ctx.device.new_buffer_empty(n * 8)?;
                let rr_spec_b = ctx.device.new_buffer_empty(n * 8)?;
                let rr_diff_alb = ctx.device.new_buffer_empty(n * 8)?;
                let rr_spec_alb = ctx.device.new_buffer_empty(n * 8)?;
                let rr_wpos = ctx.device.new_buffer_empty(n * 16)?;
                let rr_emit = ctx.device.new_buffer_empty(n * 8)?;
                let mut sharc_buf = ctx.device.new_buffer_empty(SHARC_SLOTS * 8)?;
                sharc_buf.as_mut_slice::<u64>(SHARC_SLOTS).fill(0);

                let mut fp = build_frame_params(
                    &scene.camera,
                    cfg,
                    gpu_scene.root_node,
                    gpu_scene.num_lights,
                    gpu_scene.has_transmissive,
                    gpu_scene.has_alpha_mask,
                    gpu_scene.has_area_lights,
                    0,
                    (0.0, 0.0),
                    None,
                    0.0,
                    true,
                );
                if let Some(s) = scene.cycles_sampling {
                    fp.dims_spp_bounces[3] = s.max_bounces;
                    fp.path_clamp = [s.direct_clamp, s.indirect_clamp, 1.0, fp.path_clamp[3]];
                }
                let fp_buf = ctx.device.new_buffer_from_slice(&[fp])?;
                let pt_args: [Arg<'_>; 22] = [
                    Arg::Accel(&gpu_scene.accel),
                    Arg::Buffer(&gpu_scene.verts),
                    Arg::Buffer(&gpu_scene.tri_indices),
                    Arg::Buffer(&gpu_scene.tri_mats),
                    Arg::Buffer(&gpu_scene.instances),
                    Arg::Buffer(&gpu_scene.materials),
                    Arg::Buffer(&gpu_scene.tex_descs),
                    Arg::Buffer(&gpu_scene.tex_pixels),
                    Arg::Buffer(&gpu_scene.lights),
                    Arg::Buffer(&gpu_scene.env_header),
                    Arg::Buffer(&gpu_scene.env_pixels),
                    Arg::Buffer(&gpu_scene.env_row_cdf),
                    Arg::Buffer(&gpu_scene.env_cond_cdf),
                    Arg::Buffer(&fp_buf),
                    Arg::Buffer(&out_buf),
                    Arg::Buffer(&rr_diff_a),
                    Arg::Buffer(&rr_spec_a),
                    Arg::Buffer(&rr_diff_alb),
                    Arg::Buffer(&rr_spec_alb),
                    Arg::Buffer(&rr_wpos),
                    Arg::Buffer(&rr_emit),
                    Arg::Buffer(&gpu_scene.shader_ops),
                ];

                let dump_aov_dir = std::env::var("JOLTEON_DUMP_AOV")
                    .ok()
                    .filter(|s| !s.is_empty())
                    .map(std::path::PathBuf::from);

                let dump_raw_aovs = |dir: &std::path::Path| -> Result<(), String> {
                    std::fs::create_dir_all(dir)
                        .map_err(|e| format!("create dump dir '{}': {e}", dir.display()))?;
                    let write_buf = |name: &str, buf: &Buffer, bytes: usize| -> Result<(), String> {
                        std::fs::write(dir.join(name), buf.as_slice::<u8>(bytes))
                            .map_err(|e| format!("write {name}: {e}"))
                    };
                    write_buf("pixel_out.f32", &out_buf, n * std::mem::size_of::<GpuPixelOut>())?;
                    write_buf("rr_diff.f16", &rr_diff_a, n * 8)?;
                    write_buf("rr_spec.f16", &rr_spec_a, n * 8)?;
                    write_buf("rr_diff_alb.f16", &rr_diff_alb, n * 8)?;
                    write_buf("rr_spec_alb.f16", &rr_spec_alb, n * 8)?;
                    write_buf("rr_wpos.f32", &rr_wpos, n * 16)?;
                    write_buf("rr_emit.f16", &rr_emit, n * 8)?;
                    let meta = format!(
                        "{{\"width\":{},\"height\":{},\"spp\":{},\"seed\":{},\"exposure_ev\":{},\"max_bounces\":{},\"denoise\":\"{:?}\"}}\n",
                        cfg.width, cfg.height, cfg.spp, cfg.seed, cfg.exposure_ev, cfg.max_bounces, cfg.denoise
                    );
                    std::fs::write(dir.join("meta.json"), meta)
                        .map_err(|e| format!("write meta.json: {e}"))?;
                    Ok(())
                };

                let pso_pt = ctx.pso_pathtrace()?;
                // Limit work per command buffer for high-sample stills. Each pixel
                // keeps its full sample sequence and the denoiser sees the complete frame.
                let rows = (500_000 / w.max(1) / cfg.spp.max(1) as usize).clamp(1, h);
                let tiled = rows < h && cfg.spp > 128;
                if tiled {
                    for y in (0..h).step_by(rows) {
                        let mut tile = fp;
                        tile.flags_seed[3] = y as u32;
                        let uniforms = ctx.device.new_buffer_from_slice(&[tile])?;
                        let mut args = pt_args;
                        args[13] = Arg::Buffer(&uniforms);
                        ctx.queue.dispatch_2d_args_sync(pso_pt, &args, w, rows.min(h - y))?;
                    }
                }
                if cfg.denoise != DenoiseMode::Off {
                    let pso_rr_sharc_pre = ctx.pso_rr_sharc_pre()?;
                    let pso_rr_kpcn_diffuse = ctx.pso_rr_kpcn_diffuse()?;
                    let pso_rr_spec_filter = ctx.pso_rr_spec_filter()?;
                    let pso_rr_remod = ctx.pso_rr_remod()?;
                    // Run Path Trace + full 7-pass MetalRR v6 (SHaRC + 1,416 B KPCN 1->2->4 + Specular 1->2 + Remod)
                    let np1 = ctx.device.new_buffer_from_slice(&[GpuNeuralParams {
                        dims: [cfg.width, cfg.height, cfg.width, cfg.height],
                        jit_flags: [0.0, 0.0, 1.0, 1.0], // reset=1 for single-still-frame (avoids concurrent SHaRC race)
                    }])?;
                    let np2 = ctx.device.new_buffer_from_slice(&[GpuNeuralParams {
                        dims: [cfg.width, cfg.height, cfg.width, cfg.height],
                        jit_flags: [0.0, 0.0, 0.0, 2.0],
                    }])?;
                    let np4 = ctx.device.new_buffer_from_slice(&[GpuNeuralParams {
                        dims: [cfg.width, cfg.height, cfg.width, cfg.height],
                        jit_flags: [0.0, 0.0, 0.0, 4.0],
                    }])?;

                    let pre_args: [Arg<'_>; 8] = [
                        Arg::Buffer(&np1),
                        Arg::Buffer(&sharc_buf),
                        Arg::Buffer(&out_buf),
                        Arg::Buffer(&rr_diff_a),
                        Arg::Buffer(&rr_spec_a),
                        Arg::Buffer(&rr_wpos),
                        Arg::Buffer(&rr_diff_b),
                        Arg::Buffer(&rr_spec_b),
                    ];
                    let d1_args: [Arg<'_>; 5] = [
                        Arg::Buffer(&np1),
                        Arg::Buffer(&ctx.rr_weights),
                        Arg::Buffer(&out_buf),
                        Arg::Buffer(&rr_diff_b),
                        Arg::Buffer(&rr_diff_a),
                    ];
                    let d2_args: [Arg<'_>; 5] = [
                        Arg::Buffer(&np2),
                        Arg::Buffer(&ctx.rr_weights),
                        Arg::Buffer(&out_buf),
                        Arg::Buffer(&rr_diff_a),
                        Arg::Buffer(&rr_diff_b),
                    ];
                    let d4_args: [Arg<'_>; 5] = [
                        Arg::Buffer(&np4),
                        Arg::Buffer(&ctx.rr_weights),
                        Arg::Buffer(&out_buf),
                        Arg::Buffer(&rr_diff_b),
                        Arg::Buffer(&rr_diff_a),
                    ];
                    let s1_args: [Arg<'_>; 5] = [
                        Arg::Buffer(&np1),
                        Arg::Buffer(&ctx.rr_weights),
                        Arg::Buffer(&out_buf),
                        Arg::Buffer(&rr_spec_b),
                        Arg::Buffer(&rr_spec_a),
                    ];
                    let s2_args: [Arg<'_>; 5] = [
                        Arg::Buffer(&np2),
                        Arg::Buffer(&ctx.rr_weights),
                        Arg::Buffer(&out_buf),
                        Arg::Buffer(&rr_spec_a),
                        Arg::Buffer(&rr_spec_b),
                    ];
                    let rem_args: [Arg<'_>; 7] = [
                        Arg::Buffer(&np1),
                        Arg::Buffer(&rr_diff_a),
                        Arg::Buffer(&rr_spec_b),
                        Arg::Buffer(&rr_diff_alb),
                        Arg::Buffer(&rr_spec_alb),
                        Arg::Buffer(&rr_emit),
                        Arg::Buffer(&out_buf),
                    ];
                    let fast_rem_args: [Arg<'_>; 7] = [
                        Arg::Buffer(&np1),
                        Arg::Buffer(&rr_diff_a),
                        Arg::Buffer(&rr_spec_a),
                        Arg::Buffer(&rr_diff_alb),
                        Arg::Buffer(&rr_spec_alb),
                        Arg::Buffer(&rr_emit),
                        Arg::Buffer(&out_buf),
                    ];

                    if tiled || dump_aov_dir.is_some() {
                        if !tiled {
                            ctx.queue.dispatch_2d_args_sync(pso_pt, &pt_args, w, h)?;
                        }
                        if let Some(ref dir) = dump_aov_dir { dump_raw_aovs(dir)?; }
                        if cfg.denoise == DenoiseMode::Fast3x3 {
                            ctx.queue.dispatch_2d_chain_sync(&[
                                (pso_rr_sharc_pre, &pre_args, w, h),
                                (pso_rr_kpcn_diffuse, &d1_args, w, h),
                                (pso_rr_spec_filter, &s1_args, w, h),
                                (pso_rr_remod, &fast_rem_args, w, h),
                            ])?;
                        } else {
                            ctx.queue.dispatch_2d_chain_sync(&[
                                (pso_rr_sharc_pre, &pre_args, w, h),
                                (pso_rr_kpcn_diffuse, &d1_args, w, h),
                                (pso_rr_kpcn_diffuse, &d2_args, w, h),
                                (pso_rr_kpcn_diffuse, &d4_args, w, h),
                                (pso_rr_spec_filter, &s1_args, w, h),
                                (pso_rr_spec_filter, &s2_args, w, h),
                                (pso_rr_remod, &rem_args, w, h),
                            ])?;
                        }
                        if let Some(ref dir) = dump_aov_dir {
                            std::fs::write(
                                dir.join("gpu_denoised_pixel_out.f32"),
                                out_buf.as_slice::<u8>(n * std::mem::size_of::<GpuPixelOut>()),
                            ).map_err(|e| format!("write gpu_denoised_pixel_out.f32: {e}"))?;
                        }
                    } else if cfg.denoise == DenoiseMode::Fast3x3 {
                        ctx.queue.dispatch_2d_chain_sync(&[
                            (pso_pt, &pt_args, w, h),
                            (pso_rr_sharc_pre, &pre_args, w, h),
                            (pso_rr_kpcn_diffuse, &d1_args, w, h),
                            (pso_rr_spec_filter, &s1_args, w, h),
                            (pso_rr_remod, &fast_rem_args, w, h),
                        ])?;
                    } else {
                        ctx.queue.dispatch_2d_chain_sync(&[
                            (pso_pt, &pt_args, w, h),
                            (pso_rr_sharc_pre, &pre_args, w, h),
                            (pso_rr_kpcn_diffuse, &d1_args, w, h),
                            (pso_rr_kpcn_diffuse, &d2_args, w, h),
                            (pso_rr_kpcn_diffuse, &d4_args, w, h),
                            (pso_rr_spec_filter, &s1_args, w, h),
                            (pso_rr_spec_filter, &s2_args, w, h),
                            (pso_rr_remod, &rem_args, w, h),
                        ])?;
                    }
                    gpu_rr_applied = true;
                } else {
                    if !tiled {
                        ctx.queue.dispatch_2d_args_sync(pso_pt, &pt_args, w, h)?;
                    }
                    if let Some(ref dir) = dump_aov_dir {
                        dump_raw_aovs(dir)?;
                    }
                }

                let mut rb = RenderBuffers::new(cfg.width, cfg.height, scene.lights.len());
                unpack_gpu_pixels(out_buf.as_slice::<GpuPixelOut>(n), &mut rb, cfg.width, cfg.height, scene.lights.len());
                rb
            }
            RenderEngineKind::Realtime | RenderEngineKind::Fast => {
                let scale = if cfg.engine == RenderEngineKind::Realtime {
                    cfg.rt_render_scale.clamp(0.5, 1.0)
                } else {
                    1.0
                };
                let rw = scaled_extent(cfg.width, scale);
                let rh = scaled_extent(cfg.height, scale);
                let mut rt_cfg = *cfg;
                rt_cfg.width = rw;
                rt_cfg.height = rh;

                let frames = if cfg.engine == RenderEngineKind::Fast {
                    cfg.taa_frames.max(4)
                } else {
                    cfg.taa_frames.max(1)
                };
                let n = (rw * rh) as usize;
                let out_buf = ctx.device.new_readback_buffer(n * std::mem::size_of::<GpuPixelOut>())?;
                let history_buf = ctx.device.new_buffer_empty(n * std::mem::size_of::<[f32; 4]>())?;
                let mv_buf = ctx.device.new_buffer_empty(n * std::mem::size_of::<[f32; 2]>())?;

                let pso_rt = ctx.pso_realtime()?;
                let use_metal_sr = cfg.engine == RenderEngineKind::Realtime && (rw != cfg.width || rh != cfg.height);
                if use_metal_sr {
                    let pso_sr_analysis = ctx.pso_sr_analysis()?;
                    let pso_sr_resolve = ctx.pso_sr_resolve()?;
                    let pso_copy_prev_nd = ctx.pso_copy_prev_nd()?;
                    let pso_tonemap_cas_sr = ctx.pso_tonemap_cas_sr()?;
                    let mut sess = GpuRealtimeSession::new_with_out(ctx, rw, rh, cfg.width, cfg.height)?;
                    for f in 0..frames {
                        let jit = if frames > 1 {
                            let phase = (f % 16) + 1;
                            (halton(phase, 2) - 0.5, halton(phase, 3) - 0.5)
                        } else {
                            (0.0, 0.0)
                        };
                        let fp = build_frame_params(
                            &scene.camera, &rt_cfg, gpu_scene.root_node, gpu_scene.num_lights,
                            gpu_scene.has_transmissive, gpu_scene.has_alpha_mask, gpu_scene.has_area_lights,
                            f, jit, Some(&scene.camera), 0.0, true,
                        );
                        sess.fp_buf.as_mut_slice::<GpuFrameParams>(1)[0] = fp;
                        sess.np_buf.as_mut_slice::<GpuNeuralParams>(1)[0] = GpuNeuralParams {
                            dims: [rw, rh, cfg.width, cfg.height],
                            jit_flags: [jit.0, jit.1, if f == 0 { 1.0 } else { 0.0 }, 0.0],
                        };
                        let (prev_h, curr_h) = if sess.ping_pong {
                            (&sess.sr_hist_b, &sess.sr_hist_a)
                        } else {
                            (&sess.sr_hist_a, &sess.sr_hist_b)
                        };
                        let rt_args: [Arg<'_>; 16] = [
                            Arg::Accel(&gpu_scene.accel),
                            Arg::Buffer(&gpu_scene.verts),
                            Arg::Buffer(&gpu_scene.tri_indices),
                            Arg::Buffer(&gpu_scene.tri_mats),
                            Arg::Buffer(&gpu_scene.instances),
                            Arg::Buffer(&gpu_scene.materials),
                            Arg::Buffer(&gpu_scene.tex_descs),
                            Arg::Buffer(&gpu_scene.tex_pixels),
                            Arg::Buffer(&gpu_scene.lights),
                            Arg::Buffer(&gpu_scene.env_header),
                            Arg::Buffer(&gpu_scene.env_pixels),
                            Arg::Buffer(&sess.fp_buf),
                            Arg::Buffer(&sess.out_buf),
                            Arg::Buffer(&sess.history_buf),
                            Arg::Buffer(&sess.mv_buf),
                            Arg::Buffer(&gpu_scene.shader_ops),
                        ];
                        let sr1_args: [Arg<'_>; 10] = [
                            Arg::Buffer(&sess.np_buf),
                            Arg::Buffer(&ctx.sr_weights),
                            Arg::Buffer(&sess.out_buf),
                            Arg::Buffer(&sess.mv_buf),
                            Arg::Buffer(prev_h),
                            Arg::Buffer(&sess.prev_nd_buf),
                            Arg::Buffer(&sess.sr_ctrl0),
                            Arg::Buffer(&sess.sr_ctrl1),
                            Arg::Buffer(&sess.sr_ycc_m1),
                            Arg::Buffer(&sess.sr_ycc_sig),
                        ];
                        let sr2_args: [Arg<'_>; 10] = [
                            Arg::Buffer(&sess.np_buf),
                            Arg::Buffer(&sess.out_buf),
                            Arg::Buffer(&sess.mv_buf),
                            Arg::Buffer(&sess.sr_ctrl0),
                            Arg::Buffer(&sess.sr_ctrl1),
                            Arg::Buffer(&sess.sr_ycc_m1),
                            Arg::Buffer(&sess.sr_ycc_sig),
                            Arg::Buffer(prev_h),
                            Arg::Buffer(&sess.prev_nd_buf),
                            Arg::Buffer(curr_h),
                        ];
                        let cp_args: [Arg<'_>; 3] = [
                            Arg::Buffer(&sess.np_buf),
                            Arg::Buffer(&sess.out_buf),
                            Arg::Buffer(&sess.prev_nd_buf),
                        ];
                        ctx.queue.dispatch_2d_chain_sync(&[
                            (pso_rt, &rt_args, rw as usize, rh as usize),
                            (pso_sr_analysis, &sr1_args, rw as usize, rh as usize),
                            (pso_sr_resolve, &sr2_args, cfg.width as usize, cfg.height as usize),
                            (pso_copy_prev_nd, &cp_args, rw as usize, rh as usize),
                        ])?;
                        sess.ping_pong = !sess.ping_pong;
                    }
                    // Unpack low-res AOVs for audit, and overwrite beauty with MetalSR output!
                    let mut rb = RenderBuffers::new(rw, rh, scene.lights.len());
                    unpack_gpu_pixels(sess.out_buf.as_slice::<GpuPixelOut>(n), &mut rb, rw, rh, scene.lights.len());
                    // Also resolve full-res SR RGBA8 directly via GPU MetalSR tonemap!
                    let final_h = if sess.ping_pong { &sess.sr_hist_b } else { &sess.sr_hist_a };
                    sess.pp_buf.as_mut_slice::<GpuPostParams>(1)[0] = GpuPostParams {
                        dims: [rw, rh, cfg.width, cfg.height],
                        tone_opts: [
                            2.0f32.powf(cfg.exposure_ev),
                            cfg.rt_sharpen,
                            if cfg.transparent_bg { 1.0 } else { 0.0 },
                            tonemap_to_u32(cfg.tonemap),
                        ],
                    };
                    ctx.queue.dispatch_2d_args_sync(
                        pso_tonemap_cas_sr,
                        &[
                            Arg::Buffer(final_h),
                            Arg::Buffer(&sess.pp_buf),
                            Arg::Buffer(&sess.rgba8_buf),
                            Arg::Buffer(&ctx.filmic_lut),
                        ],
                        cfg.width as usize,
                        cfg.height as usize,
                    )?;
                    let sr_rgba8 = sess.rgba8_buf.as_slice::<u8>((cfg.width * cfg.height * 4) as usize).to_vec();
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let mut audit_cfg = *cfg;
                    audit_cfg.width = rw;
                    audit_cfg.height = rh;
                    let t_aud0 = Instant::now();
                    let audit_rgba = postfx::resolve_to_rgba8(&rb, cfg.tonemap, cfg.exposure_ev, cfg.auto_exposure, cfg.transparent_bg);
                    let audit = oracle::audit_render_no_bvh(scene, &rb, &audit_rgba, &audit_cfg, elapsed_ms);
                    if prof {
                        eprintln!(
                            "PROFILE[gpu_sr]: env={t_env:.1}ms upload={t_upload:.1}ms kern+sr={:.1}ms audit={:.1}ms total={elapsed_ms:.1}ms",
                            t_aud0.duration_since(t_kern0).as_secs_f64() * 1000.0,
                            t_aud0.elapsed().as_secs_f64() * 1000.0
                        );
                    }
                    let mut summary = audit.format_summary(scene, cfg);
                    let backend_tag = format!(" {BACKEND_NAME}({}+sr):", ctx.device_name());
                    summary = summary.replacen(" cpu:", &backend_tag, 1);
                    return Ok(RenderOutput { buffers: rb, rgba8: sr_rgba8, audit, summary });
                }

                // Chain all TAA/Fast passes into ONE GPU command buffer (zero inter-frame CPU sync stalls).
                let mut fp_bufs: Vec<Buffer> = Vec::with_capacity(frames as usize);
                for f in 0..frames {
                    let jit = if frames > 1 {
                        let phase = (f % 16) + 1;
                        (halton(phase, 2) - 0.5, halton(phase, 3) - 0.5)
                    } else {
                        (0.0, 0.0)
                    };
                    let taa_alpha = if f == 0 { 0.0 } else { 1.0 / (f + 1) as f32 };
                    let fp = build_frame_params(
                        &scene.camera,
                        &rt_cfg,
                        gpu_scene.root_node,
                        gpu_scene.num_lights,
                        gpu_scene.has_transmissive,
                        gpu_scene.has_alpha_mask,
                        gpu_scene.has_area_lights,
                        f,
                        jit,
                        Some(&scene.camera),
                        taa_alpha,
                        true,
                    );
                    fp_bufs.push(ctx.device.new_buffer_from_slice(&[fp])?);
                }
                let arg_sets: Vec<[Arg<'_>; 16]> = fp_bufs
                    .iter()
                    .map(|fb| {
                        [
                            Arg::Accel(&gpu_scene.accel),
                            Arg::Buffer(&gpu_scene.verts),
                            Arg::Buffer(&gpu_scene.tri_indices),
                            Arg::Buffer(&gpu_scene.tri_mats),
                            Arg::Buffer(&gpu_scene.instances),
                            Arg::Buffer(&gpu_scene.materials),
                            Arg::Buffer(&gpu_scene.tex_descs),
                            Arg::Buffer(&gpu_scene.tex_pixels),
                            Arg::Buffer(&gpu_scene.lights),
                            Arg::Buffer(&gpu_scene.env_header),
                            Arg::Buffer(&gpu_scene.env_pixels),
                            Arg::Buffer(fb),
                            Arg::Buffer(&out_buf),
                            Arg::Buffer(&history_buf),
                            Arg::Buffer(&mv_buf),
                            Arg::Buffer(&gpu_scene.shader_ops),
                        ]
                    })
                    .collect();
                let passes: Vec<(&ComputePipeline, &[Arg<'_>], usize, usize)> = arg_sets
                    .iter()
                    .map(|a| (pso_rt, a.as_slice(), rw as usize, rh as usize))
                    .collect();
                ctx.queue.dispatch_2d_chain_sync(&passes)?;
                let mut rb = RenderBuffers::new(rw, rh, scene.lights.len());
                unpack_gpu_pixels(out_buf.as_slice::<GpuPixelOut>(n), &mut rb, rw, rh, scene.lights.len());
                let _ = &mut gpu_sr_applied;
                rb
            }
        };

        let t_kern = t_kern0.elapsed().as_secs_f64() * 1000.0;
        let t_post0 = Instant::now();
        if cfg.engine == RenderEngineKind::Path && !gpu_rr_applied {
            postfx::denoise_atrous(&mut buffers, cfg.denoise);
        }
        if cfg.bloom_strength > 1e-4 && cfg.engine != RenderEngineKind::Realtime {
            postfx::apply_dual_kawase_bloom(
                &mut buffers.beauty,
                buffers.width as usize,
                buffers.height as usize,
                cfg.bloom_strength,
            );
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

        let t_post = t_post0.elapsed().as_secs_f64() * 1000.0;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t_aud0 = Instant::now();
        let mut audit_cfg = *cfg;
        let resized_audit: Option<Vec<u8>> = if buffers.width != cfg.width || buffers.height != cfg.height {
            audit_cfg.width = buffers.width;
            audit_cfg.height = buffers.height;
            Some(postfx::resolve_to_rgba8(&buffers, cfg.tonemap, cfg.exposure_ev, cfg.auto_exposure, cfg.transparent_bg))
        } else {
            None
        };
        let audit_slice = resized_audit.as_deref().unwrap_or(&rgba8);
        let audit = oracle::audit_render_no_bvh(scene, &buffers, audit_slice, &audit_cfg, elapsed_ms);
        if prof {
            eprintln!(
                "PROFILE[gpu]: env={t_env:.1}ms upload={t_upload:.1}ms kern+unpack={t_kern:.1}ms postfx={t_post:.1}ms audit={:.1}ms total={:.1}ms",
                t_aud0.elapsed().as_secs_f64() * 1000.0,
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        let mut summary = audit.format_summary(scene, cfg);
        let suffix = if gpu_rr_applied { "+rr" } else { "" };
        let backend_tag = format!(" {BACKEND_NAME}({}{suffix}):", ctx.device_name());
        summary = summary.replacen(" cpu:", &backend_tag, 1);

        Ok(RenderOutput { buffers, rgba8, audit, summary })
    }

    /// Render one realtime GPU frame using the resident scene and temporal history.
    pub fn render_realtime_step_gpu(
        ctx: &GpuContext,
        gpu_scene: &GpuUploadedScene,
        scene: &Scene,
        cfg: &RenderConfig,
        session: &mut GpuRealtimeSession,
    ) -> Result<Vec<u8>, String> {
        let scale = cfg.rt_render_scale.clamp(0.5, 1.0);
        let rw = scaled_extent(cfg.width, scale);
        let rh = scaled_extent(cfg.height, scale);
        let ow = cfg.width;
        let oh = cfg.height;
        session.ensure_size(ctx, rw, rh, ow, oh)?;

        let mut rt_cfg = *cfg;
        rt_cfg.width = rw;
        rt_cfg.height = rh;

        let use_metal_sr = rw != ow || rh != oh || cfg.taa_frames > 1;
        let is_still = session.prev_cam.as_ref().map(|pc| cameras_match(pc, &scene.camera)).unwrap_or(false);
        let jit = if use_metal_sr {
            let phase = (session.frame_idx % 16) + 1;
            (halton(phase, 2) - 0.5, halton(phase, 3) - 0.5)
        } else {
            (0.0, 0.0)
        };
        let taa_alpha = if !use_metal_sr && is_still && session.frame_idx > 0 { 0.12 } else { 0.0 };
        let fp = build_frame_params(
            &scene.camera,
            &rt_cfg,
            gpu_scene.root_node,
            gpu_scene.num_lights,
            gpu_scene.has_transmissive,
            gpu_scene.has_alpha_mask,
            gpu_scene.has_area_lights,
            session.frame_idx,
            jit,
            session.prev_cam.as_ref(),
            taa_alpha,
            is_still,
        );
        session.fp_buf.as_mut_slice::<GpuFrameParams>(1)[0] = fp;

        let pp = GpuPostParams {
            dims: [rw, rh, ow, oh],
            tone_opts: [
                2.0f32.powf(cfg.exposure_ev),
                cfg.rt_sharpen,
                if cfg.transparent_bg { 1.0 } else { 0.0 },
                tonemap_to_u32(cfg.tonemap),
            ],
        };
        session.pp_buf.as_mut_slice::<GpuPostParams>(1)[0] = pp;

        let args1: [Arg<'_>; 16] = [
            Arg::Accel(&gpu_scene.accel),
            Arg::Buffer(&gpu_scene.verts),
            Arg::Buffer(&gpu_scene.tri_indices),
            Arg::Buffer(&gpu_scene.tri_mats),
            Arg::Buffer(&gpu_scene.instances),
            Arg::Buffer(&gpu_scene.materials),
            Arg::Buffer(&gpu_scene.tex_descs),
            Arg::Buffer(&gpu_scene.tex_pixels),
            Arg::Buffer(&gpu_scene.lights),
            Arg::Buffer(&gpu_scene.env_header),
            Arg::Buffer(&gpu_scene.env_pixels),
            Arg::Buffer(&session.fp_buf),
            Arg::Buffer(&session.out_buf),
            Arg::Buffer(&session.history_buf),
            Arg::Buffer(&session.mv_buf),
            Arg::Buffer(&gpu_scene.shader_ops),
        ];

        let pso_rt = ctx.pso_realtime()?;
        if use_metal_sr {
            let pso_sr_analysis = ctx.pso_sr_analysis()?;
            let pso_sr_resolve = ctx.pso_sr_resolve()?;
            let pso_copy_prev_nd = ctx.pso_copy_prev_nd()?;
            let pso_tonemap_cas_sr = ctx.pso_tonemap_cas_sr()?;
            session.np_buf.as_mut_slice::<GpuNeuralParams>(1)[0] = GpuNeuralParams {
                dims: [rw, rh, ow, oh],
                jit_flags: [jit.0, jit.1, if session.frame_idx == 0 { 1.0 } else { 0.0 }, 0.0],
            };
            let (prev_h, curr_h) = if session.ping_pong {
                (&session.sr_hist_b, &session.sr_hist_a)
            } else {
                (&session.sr_hist_a, &session.sr_hist_b)
            };
            let sr1: [Arg<'_>; 10] = [
                Arg::Buffer(&session.np_buf),
                Arg::Buffer(&ctx.sr_weights),
                Arg::Buffer(&session.out_buf),
                Arg::Buffer(&session.mv_buf),
                Arg::Buffer(prev_h),
                Arg::Buffer(&session.prev_nd_buf),
                Arg::Buffer(&session.sr_ctrl0),
                Arg::Buffer(&session.sr_ctrl1),
                Arg::Buffer(&session.sr_ycc_m1),
                Arg::Buffer(&session.sr_ycc_sig),
            ];
            let sr2: [Arg<'_>; 10] = [
                Arg::Buffer(&session.np_buf),
                Arg::Buffer(&session.out_buf),
                Arg::Buffer(&session.mv_buf),
                Arg::Buffer(&session.sr_ctrl0),
                Arg::Buffer(&session.sr_ctrl1),
                Arg::Buffer(&session.sr_ycc_m1),
                Arg::Buffer(&session.sr_ycc_sig),
                Arg::Buffer(prev_h),
                Arg::Buffer(&session.prev_nd_buf),
                Arg::Buffer(curr_h),
            ];
            let cp: [Arg<'_>; 3] = [
                Arg::Buffer(&session.np_buf),
                Arg::Buffer(&session.out_buf),
                Arg::Buffer(&session.prev_nd_buf),
            ];
            let tm: [Arg<'_>; 4] = [
                Arg::Buffer(curr_h),
                Arg::Buffer(&session.pp_buf),
                Arg::Buffer(&session.rgba8_buf),
                Arg::Buffer(&ctx.filmic_lut),
            ];
            ctx.queue.dispatch_2d_chain_sync(&[
                (pso_rt, &args1, rw as usize, rh as usize),
                (pso_sr_analysis, &sr1, rw as usize, rh as usize),
                (pso_sr_resolve, &sr2, ow as usize, oh as usize),
                (pso_copy_prev_nd, &cp, rw as usize, rh as usize),
                (pso_tonemap_cas_sr, &tm, ow as usize, oh as usize),
            ])?;
            session.ping_pong = !session.ping_pong;
        } else {
            let pso_tonemap_cas = ctx.pso_tonemap_cas()?;
            let args2: [Arg<'_>; 4] = [
                Arg::Buffer(&session.out_buf),
                Arg::Buffer(&session.pp_buf),
                Arg::Buffer(&session.rgba8_buf),
                Arg::Buffer(&ctx.filmic_lut),
            ];
            ctx.queue.dispatch_2d_chain_sync(&[
                (pso_rt, &args1, rw as usize, rh as usize),
                (pso_tonemap_cas, &args2, ow as usize, oh as usize),
            ])?;
        }

        let rgba8 = session.rgba8_buf.as_slice::<u8>((ow * oh * 4) as usize).to_vec();
        session.prev_cam = Some(scene.camera.clone());
        session.frame_idx = session.frame_idx.wrapping_add(1);
        Ok(rgba8)
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
mod imp {
    use jolteon_bvh::SceneBvh;
    use jolteon_cpu::env::BakedEnv;
    use jolteon_cpu::RenderOutput;
    use jolteon_ir::{RenderConfig, Scene};

    pub const BACKEND_NAME: &str = "unavailable";
    pub struct GpuContext;
    impl GpuContext {
        pub fn new() -> Result<Self, String> {
            Err("No GPU backend for this operating system (falling back to Tier 1 CPU)".into())
        }
        pub fn new_with_weights(_sr: Option<&[u8]>, _rr: Option<&[u8]>) -> Result<Self, String> {
            Err("No GPU backend for this operating system (falling back to Tier 1 CPU)".into())
        }
        pub fn device_name(&self) -> &str { "none" }
    }

    pub struct GpuUploadedScene;
    impl GpuUploadedScene {
        pub fn upload_scene(
            _ctx: &GpuContext,
            _scene: &Scene,
            _env: &BakedEnv,
            _include_hulls: bool,
            _lod_level: u8,
        ) -> Result<Self, String> {
            Err("No GPU backend for this operating system".into())
        }

        pub fn upload(_ctx: &GpuContext, _scene: &Scene, _bvh: &SceneBvh, _env: &BakedEnv) -> Result<Self, String> {
            Err("No GPU backend for this operating system".into())
        }
    }

    pub struct GpuRealtimeSession;
    impl GpuRealtimeSession {
        pub fn new(_ctx: &GpuContext, _w: u32, _h: u32, _nl: usize) -> Result<Self, String> {
            Err("No GPU backend for this operating system".into())
        }
    }

    pub fn render_scene_gpu(_ctx: &GpuContext, _scene: &Scene, _cfg: &RenderConfig) -> Result<RenderOutput, String> {
        Err("No GPU backend for this operating system".into())
    }

    pub fn render_realtime_step_gpu(
        _ctx: &GpuContext,
        _gpu_scene: &GpuUploadedScene,
        _scene: &Scene,
        _cfg: &RenderConfig,
        _session: &mut GpuRealtimeSession,
    ) -> Result<Vec<u8>, String> {
        Err("No GPU backend for this operating system".into())
    }
}

pub use imp::{
    render_realtime_step_gpu, render_scene_gpu, GpuContext, GpuRealtimeSession, GpuUploadedScene, BACKEND_NAME,
};

#[cfg(test)]
mod tests {
    use super::*;
    use jolteon_bvh::{Bvh4Node, SceneBvh, Tri4SoA};
    use jolteon_cpu::env::BakedEnv;
    use jolteon_cpu::fixtures::{make_sphere, make_studio_cyclorama};
    use jolteon_ir::{kelvin_to_rgb, Light, Material, OpenPbrParams, RenderConfig, RenderEngineKind, Scene, SceneObject, Vec3};

    fn make_test_scene() -> Scene {
        let mut scene = Scene::default();
        let mat_cyc = scene.materials.len() as u32;
        let mut p_cyc = OpenPbrParams::default();
        p_cyc.base_color = [0.22, 0.23, 0.25];
        p_cyc.specular_roughness = 0.85;
        scene.materials.push(Material::from_pbr("cyc", p_cyc));

        let mat_gold = scene.materials.len() as u32;
        let mut p_gold = OpenPbrParams::default();
        p_gold.base_color = [0.95, 0.72, 0.25];
        p_gold.base_metalness = 1.0;
        p_gold.specular_roughness = 0.22;
        scene.materials.push(Material::from_pbr("gold", p_gold));

        let m_cyc = scene.add_mesh(make_studio_cyclorama("cyc", 16.0));
        let mut cyc = SceneObject::new(1, "cyc", m_cyc);
        cyc.material_override = Some(mat_cyc);
        cyc.is_hero = false;
        scene.objects.push(cyc);

        let m_sph = scene.add_mesh(make_sphere("hero_sphere", 0.6, 24, 16));
        let mut sph = SceneObject::new(2, "hero_sphere", m_sph);
        sph.material_override = Some(mat_gold);
        scene.objects.push(sph);

        let b = scene.hero_bounds(false, 0);
        scene.camera.frame_aabb(b, 0.72, 32.0, 22.0, 1.0);
        scene.lights.push(Light::area_rect(
            "key", Vec3::new(2.5, -2.0, 3.0), Vec3::new(0.0, 0.0, 0.6), 1.8, 1.4, kelvin_to_rgb(5600.0), 120.0,
        ));
        scene
    }

    #[test]
    fn embedded_vulkan_kernels_match_shader_inputs() {
        let preamble = crate::shader_preamble::generate();
        let inputs = [include_str!("shaders.metal"), include_str!("../vulkan/ray_query.slang"),
            include_str!("../vulkan/compile.py"), &preamble];
        let mut hash = 0xcbf29ce484222325u64;
        for input in inputs {
            for byte in input.replace("\r\n", "\n").bytes() {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
            }
        }
        assert_eq!(format!("{hash:016x}"), include_str!("../vulkan/spv/inputs.fnv").trim(),
            "shader inputs changed; rebuild the Vulkan modules with vulkan/compile.py");
    }

    #[test]
    fn alpha_mask_controls_gpu_primary_visibility() {
        let Some(ctx) = test_gpu_context() else { return };
        let mut scene = make_test_scene();
        let sphere = scene.objects[1].id;
        let mat = scene.objects[1].material_override.unwrap() as usize;
        let cfg = RenderConfig { width: 37, height: 45, engine: RenderEngineKind::Path,
            spp: 1, denoise: jolteon_ir::DenoiseMode::Off, ..RenderConfig::default() };
        scene.materials[mat].pbr.flags |= jolteon_ir::LOBE_ALPHA_MASK;
        scene.materials[mat].pbr.alpha_cutoff = 0.5;
        let render = |s: &Scene| render_scene_gpu(&ctx, s, &cfg).unwrap().buffers.obj_id;
        assert!(render(&scene).contains(&sphere));
        scene.materials[mat].pbr.opacity = 0.0;
        let ids = render(&scene);
        assert!(!ids.contains(&sphere));
        assert!(ids.contains(&scene.objects[0].id));
    }

    #[test]
    fn scaled_realtime_resolves_filmic_and_preserves_output_size() {
        let Some(ctx) = test_gpu_context() else { return };
        let scene = make_test_scene();
        let bvh = SceneBvh::build(&scene, false, 0);
        let env = BakedEnv::build(&scene.env);
        let uploaded = GpuUploadedScene::upload(&ctx, &scene, &bvh, &env).unwrap();
        let mut session = GpuRealtimeSession::new(&ctx, 32, 32, scene.lights.len()).unwrap();
        let cfg = RenderConfig {
            engine: RenderEngineKind::Realtime, width: 65, height: 53, rt_render_scale: 0.5,
            tonemap: jolteon_ir::ToneMapper::Filmic, ..RenderConfig::default()
        };
        for _ in 0..2 {
            let rgba = render_realtime_step_gpu(&ctx, &uploaded, &scene, &cfg, &mut session).unwrap();
            assert_eq!(rgba.len(), 65 * 53 * 4);
            assert!(rgba.chunks_exact(4).any(|pixel| pixel[0] > 10 && pixel[0] < 245));
        }
        let fast = RenderConfig { engine: RenderEngineKind::Fast, ..cfg };
        let frame = render_scene_gpu(&ctx, &scene, &fast).unwrap();
        assert_eq!((frame.buffers.width, frame.buffers.height), (65, 53));
        assert_eq!(frame.rgba8.len(), 65 * 53 * 4);
    }

    #[test]
    fn gpu_struct_layouts_match_shaders() {
        assert_eq!(std::mem::size_of::<Bvh4Node>(), 128);
        assert_eq!(std::mem::size_of::<Tri4SoA>(), 160);
        assert_eq!(std::mem::size_of::<upload::GpuVertex>(), 32);
        assert_eq!(std::mem::size_of::<upload::GpuInstance>(), 112);
        assert_eq!(std::mem::size_of::<upload::GpuMaterial>(), 176);
        assert_eq!(std::mem::size_of::<upload::GpuTexDesc>(), 16);
        assert_eq!(std::mem::size_of::<upload::GpuLight>(), 112);
        assert_eq!(std::mem::size_of::<upload::GpuEnvHeader>(), 192);
        assert_eq!(std::mem::size_of::<upload::GpuFrameParams>(), 240);
        assert_eq!(std::mem::size_of::<upload::GpuNeuralParams>(), 32);
        assert_eq!(std::mem::size_of::<upload::GpuPostParams>(), 32);
        assert_eq!(std::mem::size_of::<upload::GpuPixelOut>(), 64);
    }

    fn test_gpu_context() -> Option<GpuContext> {
        // If JOLTEON_REQUIRE_GPU=1 is set (host GPU gate), a GPU must be available (never silently skip!).
        let require_gpu = std::env::var("JOLTEON_REQUIRE_GPU")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        match GpuContext::new() {
            Ok(c) => Some(c),
            Err(e) => {
                if require_gpu {
                    panic!("JOLTEON_REQUIRE_GPU=1 set, but GpuContext::new() failed: {e}");
                }
                None
            }
        }
    }

    #[test]
    fn gpu_surface_program_and_path_optics_affect_rendered_hits() {
        use jolteon_ir::{shader::op, DenoiseMode, SvmOp};
        let Some(ctx) = test_gpu_context() else { return };
        let mut scene = make_test_scene();
        let material = scene.objects[1].material_override.unwrap() as usize;
        scene.materials[material] = Material::preset("glass");
        scene.materials[material].svm = vec![
            SvmOp { op: op::CONSTANT, a: 0.25f32.to_bits(), b: 0, c: 0 },
            SvmOp { op: op::SET_BASE, a: 0, b: 0, c: 0 },
        ];
        let cfg = RenderConfig { width: 64, height: 64, engine: RenderEngineKind::Path,
            spp: 16, denoise: DenoiseMode::Off, ..RenderConfig::default() };
        let render = |scene: &Scene| render_scene_gpu(&ctx, scene, &cfg).unwrap().buffers;
        let pinhole = render(&scene);
        let id = scene.objects[1].id;
        let hit = pinhole.obj_id.iter().position(|oid| *oid == id).unwrap();
        assert_eq!(pinhole.albedo[hit], Vec3::splat(0.25));
        // Keep the RNG consumption identical on either side of each comparison.
        scene.camera.f_stop = 0.5;
        scene.camera.focus_distance = 0.2;
        let near_focus = render(&scene);
        scene.camera.aperture_blades = 3;
        let triangular = render(&scene);
        assert_ne!(near_focus.beauty, triangular.beauty, "blade count must affect defocus");
        scene.camera.aperture_rotation = 0.5;
        assert_ne!(triangular.beauty, render(&scene).beauty, "blade rotation must rotate bokeh");
        scene.camera.aperture_blades = 0;
        scene.camera.focus_distance = 3.0;
        let far_focus = render(&scene);
        assert_ne!(near_focus.obj_id, far_focus.obj_id, "focus must move primary rays");
        scene.camera.f_stop = 0.0;
        assert_eq!(pinhole.beauty, render(&scene).beauty, "pinhole ignores focus");
        scene.materials[material].pbr.transmission_dispersion = 1e-8;
        let weak = render(&scene);
        assert_eq!(pinhole.beauty, weak.beauty, "equal RGB indices reproduce ordinary glass");
        scene.materials[material].pbr.transmission_dispersion = 4.0;
        let strong = render(&scene);
        assert_eq!(strong.obj_id, weak.obj_id, "dispersion preserves primary visibility");
        assert!(weak.beauty.iter().zip(strong.beauty).any(|(a, b)| (*a - b).abs().max_elem() > 0.02),
            "dispersion strength must affect refracted radiance");
    }

    #[test]
    fn gpu_scene_packing_and_render_parity() {
        let scene = make_test_scene();
        let env = BakedEnv::build(&scene.env);
        let plan = upload::plan_instanced_scene(&scene, false, 0);
        assert_eq!(plan.meshes.len(), scene.meshes.len());
        assert_eq!(plan.gpu_instances.len(), scene.objects.len());
        let packed = upload::pack_scene_non_geometry_only(
            &scene,
            &env,
            plan.has_transmissive,
            plan.has_alpha_mask,
        );
        assert_eq!(packed.materials.len(), scene.materials.len());
        assert!(!packed.env_pixels.is_empty());

        let Some(ctx) = test_gpu_context() else { return };

        let mut cfg = RenderConfig::default();
        cfg.width = 128;
        cfg.height = 128;
        cfg.engine = RenderEngineKind::Realtime;
        let rt_out = render_scene_gpu(&ctx, &scene, &cfg).expect("GPU realtime render");
        assert!(rt_out.audit.strict_pass, "GPU realtime strict failed: {:?}", rt_out.audit.failures);

        cfg.engine = RenderEngineKind::Path;
        cfg.spp = 16;
        let pt_out = render_scene_gpu(&ctx, &scene, &cfg).expect("GPU path render");
        assert!(pt_out.audit.strict_pass, "GPU path strict failed: {:?}", pt_out.audit.failures);

        // CPU <-> GPU GPU pixel parity measurement (mean sRGB L1)
        let cpu_pt = jolteon_cpu::render_scene(&scene, &cfg);
        let mut l1_sum = 0.0f64;
        let px_n = (cfg.width * cfg.height) as usize;
        for i in 0..px_n {
            for c in 0..3 {
                let a = pt_out.rgba8[i * 4 + c] as f64 / 255.0;
                let b = cpu_pt.rgba8[i * 4 + c] as f64 / 255.0;
                l1_sum += (a - b).abs();
            }
        }
        let mean_l1 = l1_sum / (px_n * 3) as f64;
        eprintln!("CPU <-> GPU PT parity (128x128, 16spp): mean_L1={mean_l1:.4}");
        assert!(
            mean_l1 < 0.12,
            "CPU vs GPU PT diverged severely: mean_L1={mean_l1:.4}"
        );
    }

    #[test]
    fn gpu_two_level_instancing_shares_blas_with_distinct_transforms_and_materials() {
        use jolteon_ir::{Mat4, OpenPbrParams};
        let mut scene = make_test_scene();
        let red = scene.materials.len() as u32;
        scene.materials.push(Material::from_pbr(
            "red",
            OpenPbrParams { base_color: [0.85, 0.12, 0.10], specular_roughness: 0.35, ..OpenPbrParams::default() },
        ));
        let blue = scene.materials.len() as u32;
        scene.materials.push(Material::from_pbr(
            "blue",
            OpenPbrParams { base_color: [0.10, 0.20, 0.85], specular_roughness: 0.35, ..OpenPbrParams::default() },
        ));

        // Reuse sphere mesh (mesh_idx = 1) for two distinct transformed instances with different materials.
        let mut left = scene.objects[1].clone();
        left.id = 101;
        left.name = "sphere_left".into();
        left.set_transform(Mat4::from_translation(Vec3::new(-0.9, 0.0, 0.7)));
        left.material_override = Some(red);

        let mut right = scene.objects[1].clone();
        right.id = 102;
        right.name = "sphere_right".into();
        right.set_transform(Mat4::from_translation(Vec3::new(0.9, 0.0, 0.7)));
        right.material_override = Some(blue);

        scene.objects.truncate(1); // keep floor (mesh 0)
        scene.objects.push(left);
        scene.objects.push(right);
        let b = scene.hero_bounds(false, 0);
        scene.camera.frame_aabb(b, 0.72, 32.0, 22.0, 1.0);

        let plan = upload::plan_instanced_scene(&scene, false, 0);
        assert_eq!(plan.meshes.len(), 2, "2 unique meshes (floor + 1 shared sphere BLAS)");
        assert_eq!(plan.tlas_instances.len(), 3, "3 TLAS instances (floor + 2 spheres)");
        assert_eq!(plan.tlas_instances[1].blas_index, plan.tlas_instances[2].blas_index);

        let Some(ctx) = test_gpu_context() else { return };
        for engine in [RenderEngineKind::Realtime, RenderEngineKind::Path] {
            let cfg = RenderConfig {
                width: 96,
                height: 96,
                engine,
                spp: 4,
                denoise: jolteon_ir::DenoiseMode::Off,
                ..RenderConfig::default()
            };
            let out = render_scene_gpu(&ctx, &scene, &cfg).expect("instanced GPU render");
            let left_px = out.buffers.obj_id.iter().position(|&id| id == 101).expect("left instance visible");
            let right_px = out.buffers.obj_id.iter().position(|&id| id == 102).expect("right instance visible");
            let left_alb = out.buffers.albedo[left_px];
            let right_alb = out.buffers.albedo[right_px];
            assert!(left_alb.x > 0.7 && left_alb.z < 0.2, "left instance must be red, got {left_alb:?}");
            assert!(right_alb.z > 0.7 && right_alb.x < 0.2, "right instance must be blue, got {right_alb:?}");
        }
    }
}
