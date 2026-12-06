use crate::{Aabb, Mat4, Material, Texture2D, Vec2, Vec3, PI};

/// Indexed triangle mesh in local space (Z-up meters).
#[derive(Clone, Debug, Default)]
pub struct Mesh {
    pub name: String,
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub uvs: Vec<Vec2>,
    /// Optional tangent `[tx, ty, tz, handedness]` (matches glTF `TANGENT` / Hullyeah normal baking).
    pub tangents: Vec<[f32; 4]>,
    pub indices: Vec<[u32; 3]>,
    /// Per-triangle material index into `Scene::materials`.
    pub tri_materials: Vec<u32>,
    pub bounds: Aabb,
}

impl Mesh {
    pub fn recompute_bounds(&mut self) {
        let mut b = Aabb::EMPTY;
        for &p in &self.positions {
            b.grow_point(p);
        }
        self.bounds = b;
    }

    pub fn ensure_normals(&mut self) {
        if self.normals.len() == self.positions.len() && !self.normals.is_empty() {
            return;
        }
        let mut acc = vec![Vec3::ZERO; self.positions.len()];
        for &[i0, i1, i2] in &self.indices {
            let (p0, p1, p2) = (
                self.positions[i0 as usize],
                self.positions[i1 as usize],
                self.positions[i2 as usize],
            );
            let fn_ = (p1 - p0).cross(p2 - p0);
            acc[i0 as usize] += fn_;
            acc[i1 as usize] += fn_;
            acc[i2 as usize] += fn_;
        }
        self.normals = acc.into_iter().map(|n| n.normalize()).collect();
    }

    pub fn ensure_uvs(&mut self) {
        if self.uvs.len() == self.positions.len() && !self.uvs.is_empty() {
            return;
        }
        // Box/triplanar fallback UVs so materials always have deterministic UVs
        self.uvs = self.positions.iter().enumerate().map(|(i, &p)| {
            let n = self.normals.get(i).copied().unwrap_or(Vec3::Z).abs();
            if n.z >= n.x && n.z >= n.y {
                Vec2::new(p.x, p.y)
            } else if n.x >= n.y {
                Vec2::new(p.y, p.z)
            } else {
                Vec2::new(p.x, p.z)
            }
        }).collect();
    }

    pub fn ensure_tangents(&mut self) {
        if self.tangents.len() == self.positions.len() && !self.tangents.is_empty() {
            return;
        }
        self.ensure_normals();
        self.ensure_uvs();
        let n_verts = self.positions.len();
        let mut tan1 = vec![Vec3::ZERO; n_verts];
        let mut tan2 = vec![Vec3::ZERO; n_verts];
        for &[i0, i1, i2] in &self.indices {
            let (i0, i1, i2) = (i0 as usize, i1 as usize, i2 as usize);
            let e1 = self.positions[i1] - self.positions[i0];
            let e2 = self.positions[i2] - self.positions[i0];
            let du1 = self.uvs[i1].x - self.uvs[i0].x;
            let dv1 = self.uvs[i1].y - self.uvs[i0].y;
            let du2 = self.uvs[i2].x - self.uvs[i0].x;
            let dv2 = self.uvs[i2].y - self.uvs[i0].y;
            let det = du1 * dv2 - du2 * dv1;
            if det.abs() > 1e-10 {
                let r = 1.0 / det;
                let sdir = (e1 * dv2 - e2 * dv1) * r;
                let tdir = (e2 * du1 - e1 * du2) * r;
                tan1[i0] += sdir; tan1[i1] += sdir; tan1[i2] += sdir;
                tan2[i0] += tdir; tan2[i1] += tdir; tan2[i2] += tdir;
            }
        }
        self.tangents = (0..n_verts).map(|i| {
            let n = self.normals[i];
            let t = tan1[i];
            let ortho = (t - n * n.dot(t)).try_normalize().unwrap_or_else(|| {
                let up = if n.z.abs() < 0.999 { Vec3::Z } else { Vec3::X };
                up.cross(n).normalize()
            });
            let w = if n.cross(t).dot(tan2[i]) < 0.0 { -1.0 } else { 1.0 };
            [ortho.x, ortho.y, ortho.z, w]
        }).collect();
    }

    pub fn tri_count(&self) -> usize { self.indices.len() }
}

/// Scene object instance referencing a `Mesh`.
#[derive(Clone, Debug)]
pub struct SceneObject {
    pub id: u32,
    pub name: String,
    pub mesh_idx: usize,
    pub transform: Mat4,
    pub inv_transform: Mat4,
    pub material_override: Option<u32>,
    pub is_hero: bool,
    pub is_shadow_catcher: bool,
    pub visible: bool,
    pub casts_shadow: bool,
    /// Automatically flagged for `UCX_*` / `UBX_*` / `USP_*` collision hulls (e.g. from Hullyeah).
    pub is_collision_hull: bool,
    /// Optional LOD index parsed from `*_LOD1` / `*_LOD2` (default 0 = base mesh).
    pub lod_level: u8,
}

impl SceneObject {
    pub fn new(id: u32, name: impl Into<String>, mesh_idx: usize) -> Self {
        Self {
            id,
            name: name.into(),
            mesh_idx,
            transform: Mat4::IDENTITY,
            inv_transform: Mat4::IDENTITY,
            material_override: None,
            is_hero: true,
            is_shadow_catcher: false,
            visible: true,
            casts_shadow: true,
            is_collision_hull: false,
            lod_level: 0,
        }
    }

    pub fn set_transform(&mut self, m: Mat4) {
        self.transform = m;
        self.inv_transform = m.inverse();
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CameraProjection {
    Perspective,
    Orthographic { ortho_scale: f32 },
}

/// Physical camera with Blender-exact lens/sensor/shift/DoF parity.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub pos: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    /// Vertical field of view in degrees (auto-computed if focal_length_mm is set via `from_lens`).
    pub fov_y_deg: f32,
    pub focal_length_mm: f32,
    pub sensor_width_mm: f32,
    /// Architectural lens shift (fraction of sensor width/height; 0 = centered).
    pub shift_x: f32,
    pub shift_y: f32,
    /// Depth of field: `0.0` disables thin-lens aperture (pinhole).
    pub f_stop: f32,
    pub focus_distance: f32,
    pub aperture_blades: u32,
    pub aperture_rotation: f32,
    pub aperture_ratio: f32,
    pub z_near: f32,
    pub z_far: f32,
    pub projection: CameraProjection,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            pos: Vec3::new(3.0, -4.0, 2.4),
            target: Vec3::new(0.0, 0.0, 0.5),
            up: Vec3::Z,
            fov_y_deg: 40.0,
            focal_length_mm: 50.0,
            sensor_width_mm: 36.0,
            shift_x: 0.0,
            shift_y: 0.0,
            f_stop: 0.0,
            focus_distance: 5.0,
            aperture_blades: 0,
            aperture_rotation: 0.0,
            aperture_ratio: 1.0,
            z_near: 0.05,
            z_far: 1000.0,
            projection: CameraProjection::Perspective,
        }
    }
}

impl Camera {
    /// Radius in scene meters of the perspective camera's circular aperture.
    pub fn aperture_radius(&self) -> f32 {
        if matches!(self.projection, CameraProjection::Perspective)
            && self.f_stop > 0.01 && self.focus_distance > 0.05 {
            0.0005 * self.focal_length_mm / self.f_stop
        } else {
            0.0
        }
    }

    /// Compute orthonormal camera basis `(right, up, forward)` in Z-up world space.
    pub fn basis(&self) -> (Vec3, Vec3, Vec3) {
        let forward = (self.target - self.pos).normalize();
        let up_ref = if forward.dot(self.up).abs() > 0.999 { Vec3::Y } else { self.up };
        let right = forward.cross(up_ref).normalize();
        let up = right.cross(forward).normalize();
        (right, up, forward)
    }

    pub fn set_lens_mm(&mut self, focal_mm: f32, sensor_width_mm: f32, aspect: f32) {
        self.focal_length_mm = focal_mm.max(1.0);
        self.sensor_width_mm = sensor_width_mm.max(1.0);
        let fov_x = 2.0 * (0.5 * self.sensor_width_mm / self.focal_length_mm).atan();
        let fov_y = 2.0 * ((fov_x * 0.5).tan() / aspect.max(0.01)).atan();
        self.fov_y_deg = fov_y * (180.0 / PI);
    }

    /// Position camera to frame a world-space AABB at given azimuth/elevation (deg) and fill factor.
    pub fn frame_aabb(&mut self, bounds: Aabb, fill: f32, az_deg: f32, el_deg: f32, aspect: f32) {
        if !bounds.is_valid() { return; }
        let center = bounds.center();
        let ext = bounds.extent();
        let radius = (ext.len() * 0.5).max(0.01);
        let az = az_deg * (PI / 180.0);
        let el = el_deg * (PI / 180.0);
        // Convention: az=0 sits on -Y looking toward +Y (standard Blender front view), +az orbits CCW around +Z.
        let dir_from_target = Vec3::new(
            az.sin() * el.cos(),
            -az.cos() * el.cos(),
            el.sin(),
        ).normalize();
        let half_fov_y = (self.fov_y_deg * 0.5 * PI / 180.0).max(0.05);
        let half_fov_x = (half_fov_y.tan() * aspect.max(0.1)).atan();
        let min_half_fov = half_fov_y.min(half_fov_x);
        let fill_clamped = fill.clamp(0.15, 0.92);
        let dist = radius / (min_half_fov.sin() * fill_clamped);
        self.target = center;
        self.pos = center + dir_from_target * dist;
        self.up = Vec3::Z;
        self.focus_distance = dist;
    }

    /// Project a world-space point into normalized screen UV `[0,1]×[0,1]` (y=0 top) and view depth `z > 0`.
    pub fn project_point(&self, p: Vec3, aspect: f32) -> Option<(f32, f32, f32)> {
        let (right, up, forward) = self.basis();
        let rel = p - self.pos;
        let z = rel.dot(forward);
        if z <= self.z_near { return None; }
        let x = rel.dot(right);
        let y = rel.dot(up);
        match self.projection {
            CameraProjection::Perspective => {
                let half_h = (self.fov_y_deg * 0.5 * PI / 180.0).tan();
                let half_w = half_h * aspect;
                let ndc_x = x / (z * half_w) - 2.0 * self.shift_x;
                let ndc_y = y / (z * half_h) - 2.0 * self.shift_y;
                Some((0.5 * (ndc_x + 1.0), 0.5 * (1.0 - ndc_y), z))
            }
            CameraProjection::Orthographic { ortho_scale } => {
                let half_w = ortho_scale * 0.5;
                let half_h = half_w / aspect.max(0.01);
                let ndc_x = x / half_w - 2.0 * self.shift_x;
                let ndc_y = y / half_h - 2.0 * self.shift_y;
                Some((0.5 * (ndc_x + 1.0), 0.5 * (1.0 - ndc_y), z))
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum LightKind {
    AreaRect { size_x: f32, size_y: f32, spread_rad: f32 },
    AreaDisk { radius: f32, spread_rad: f32 },
    Sun { angular_diameter_rad: f32 },
    Point { radius: f32 },
    Spot { radius: f32, outer_angle_rad: f32, blend: f32 },
}

/// Physical light using exact Cycles photometric normalization.
#[derive(Clone, Debug)]
pub struct Light {
    /// A visible mesh supplies the radiance on rays that hit this area light.
    pub mesh_emitter: bool,
    /// Angular emission sampled over azimuth and squared sine of polar angle.
    pub angular_profile: Option<(u32, f32)>,
    pub visible_camera: bool,
    pub name: String,
    pub kind: LightKind,
    pub pos: Vec3,
    /// Unit direction the light shines toward (for Sun/Area/Spot).
    pub dir: Vec3,
    pub up: Vec3,
    /// Linear RGB tint (or converted from Kelvin).
    pub color: Vec3,
    /// Watts for Point/Spot/Area; W/m² irradiance for Sun.
    pub power: f32,
    /// Cycles Light Falloff smoothing in squared scene units.
    pub falloff_smooth: f32,
}

impl Light {
    pub fn area_rect(name: impl Into<String>, pos: Vec3, target: Vec3, size_x: f32, size_y: f32, color: Vec3, power: f32) -> Self {
        let dir = (target - pos).normalize();
        let up = if dir.z.abs() > 0.99 { Vec3::Y } else { Vec3::Z };
        Self {
            name: name.into(),
            mesh_emitter: false,
            angular_profile: None,
            falloff_smooth: 0.0,
            visible_camera: false,
            kind: LightKind::AreaRect { size_x: size_x.max(0.01), size_y: size_y.max(0.01), spread_rad: PI },
            pos,
            dir,
            up,
            color,
            power,
        }
    }

    pub fn area_disk(name: impl Into<String>, pos: Vec3, target: Vec3, radius: f32, color: Vec3, power: f32) -> Self {
        let dir = (target - pos).normalize();
        let up = if dir.z.abs() > 0.99 { Vec3::Y } else { Vec3::Z };
        Self {
            name: name.into(),
            mesh_emitter: false,
            angular_profile: None,
            falloff_smooth: 0.0,
            visible_camera: false,
            kind: LightKind::AreaDisk { radius: radius.max(0.005), spread_rad: PI },
            pos,
            dir,
            up,
            color,
            power,
        }
    }

    pub fn sun(name: impl Into<String>, dir_to_sun: Vec3, color: Vec3, irradiance: f32, angle_deg: f32) -> Self {
        Self {
            name: name.into(),
            mesh_emitter: false,
            angular_profile: None,
            falloff_smooth: 0.0,
            visible_camera: false,
            kind: LightKind::Sun { angular_diameter_rad: (angle_deg.max(0.05)) * PI / 180.0 },
            pos: Vec3::ZERO,
            dir: (-dir_to_sun).normalize(),
            up: Vec3::Z,
            color,
            power: irradiance,
        }
    }

    pub fn point(name: impl Into<String>, pos: Vec3, color: Vec3, power: f32, radius: f32) -> Self {
        Self {
            name: name.into(),
            mesh_emitter: false,
            angular_profile: None,
            falloff_smooth: 0.0,
            visible_camera: false,
            kind: LightKind::Point { radius: radius.max(0.0) },
            pos,
            dir: Vec3::new(0.0, 0.0, -1.0),
            up: Vec3::Y,
            color,
            power,
        }
    }

    pub fn spot(
        name: impl Into<String>,
        pos: Vec3,
        dir: Vec3,
        color: Vec3,
        power: f32,
        outer_angle_rad: f32,
        blend: f32,
        radius: f32,
    ) -> Self {
        let d = dir.normalize();
        let up = if d.z.abs() > 0.99 { Vec3::Y } else { Vec3::Z };
        Self {
            name: name.into(),
            mesh_emitter: false,
            angular_profile: None,
            falloff_smooth: 0.0,
            visible_camera: false,
            kind: LightKind::Spot {
                radius: radius.max(0.0),
                outer_angle_rad: outer_angle_rad.clamp(0.02, PI),
                blend: blend.clamp(0.0, 1.0),
            },
            pos,
            dir: d,
            up,
            color,
            power,
        }
    }

    /// Build orthonormal `(right, up, normal_out)` for an area light (shines along `normal_out = self.dir`).
    pub fn area_frame(&self) -> (Vec3, Vec3, Vec3) {
        let n = self.dir.normalize();
        let ref_up = if n.dot(self.up).abs() > 0.99 { Vec3::Y } else { self.up };
        let right = n.cross(ref_up).normalize();
        let up = right.cross(n).normalize();
        (right, up, n)
    }

    pub fn emitted_radiance(&self, direction: Vec3, textures: &[Texture2D]) -> Vec3 {
        let Some((id, scale)) = self.angular_profile else { return self.radiance() };
        let axis = if self.dir.z.abs() < 0.99 { Vec3::Z } else { Vec3::X };
        let tangent = self.dir.cross(axis).normalize();
        let azimuth = direction.dot(self.dir.cross(tangent)).atan2(direction.dot(tangent));
        let cosine = direction.dot(self.dir).clamp(0.0, 1.0);
        let image = &textures[id as usize];
        let half_texel = 0.5 / image.height as f32;
        let v = (1.0 - cosine * cosine).clamp(half_texel, 1.0 - half_texel);
        image.sample_bilinear(azimuth / std::f32::consts::TAU, v).xyz() * scale
    }

    /// Physical surface radiance (W/sr/m²) for Area lights or flux proxy for importance weighting.
    pub fn radiance(&self) -> Vec3 {
        match self.kind {
            LightKind::AreaRect { size_x, size_y, .. } => self.color * (self.power / (size_x * size_y * PI).max(1e-6)),
            LightKind::AreaDisk { radius, .. } => self.color * (self.power / (PI * radius * radius * PI).max(1e-6)),
            LightKind::Sun { .. } => self.color * self.power,
            LightKind::Point { .. } | LightKind::Spot { .. } => self.color * (self.power / (4.0 * PI)),
        }
    }
}

#[derive(Clone, Debug)]
pub enum EnvPreset {
    StudioSoft,
    Studio3Point,
    ProductDarkRim,
    ArchOvercast,
    ClearDaySky,
    GoldenHourSky,
    PhysicalSky {
        sun_elevation_deg: f32,
        sun_azimuth_deg: f32,
        air_density: f32,
        dust_density: f32,
        ozone_density: f32,
        altitude_m: f32,
    },
    Solid(Vec3),
    Hdri(Texture2D),
}

#[derive(Clone, Debug)]
pub struct EnvConfig {
    pub preset: EnvPreset,
    pub exposure_ev: f32,
    pub rotation_deg: f32,
}

impl Default for EnvConfig {
    fn default() -> Self {
        Self {
            preset: EnvPreset::StudioSoft,
            exposure_ev: 0.0,
            rotation_deg: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToneMapper {
    Agx,
    AgxPunchy,
    AgxHighContrast,
    PbrNeutral,
    AcesFitted,
    Filmic,
    Standard,
}

impl ToneMapper {
    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "agx" => Some(Self::Agx),
            "agx_punchy" | "agx-punchy" | "punchy" => Some(Self::AgxPunchy),
            "agx_high_contrast" | "agx-high-contrast" | "high_contrast" => Some(Self::AgxHighContrast),
            "pbr_neutral" | "pbr-neutral" | "neutral" | "khronos" => Some(Self::PbrNeutral),
            "aces" | "aces_fitted" => Some(Self::AcesFitted),
            "filmic" => Some(Self::Filmic),
            "standard" | "srgb" | "none" => Some(Self::Standard),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderEngineKind {
    /// Fast / EEVEE-Lite Mode: Studio hybrid raster (PCSS + Contact + LTC + MS-IBL + SSILVB + SSR).
    Fast,
    /// Real-Time Mode: 3-Cascade CSM + backface-culled SIMD V-Buffer + fast PBR/GTAO + Halton TAA / FXAA 3.11.
    Realtime,
    /// Path / Cycles-Lite Mode: BVH4 + WiVe + Woop Tri4SoA + ZSobol + Light Tree + MIS + Adaptive + À-Trous.
    Path,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenoiseMode {
    Off,
    Fast3x3,
    Atrous5x5,
}

#[derive(Clone, Copy, Debug)]
pub struct RenderConfig {
    pub width: u32,
    pub height: u32,
    pub engine: RenderEngineKind,
    pub spp: u32,
    pub max_bounces: u32,
    pub adaptive_threshold: f32,
    pub denoise: DenoiseMode,
    pub tonemap: ToneMapper,
    pub exposure_ev: f32,
    pub auto_exposure: bool,
    pub bloom_strength: f32,
    pub ssr_enabled: bool,
    pub ssilvb_enabled: bool,
    pub sdf_ao_enabled: bool,
    /// Real-Time Mode: number of Halton-jittered TAA accumulation frames (1 = single-frame FXAA 3.11; >=2 = TAA).
    pub taa_frames: u32,
    /// Real-Time Mode: number of Cascaded Shadow Map splits (1..=4, default 3).
    pub csm_cascades: u32,
    /// Real-Time Mode: enable FXAA 3.11 edge AA (used on single-frame or post-TAA).
    pub fxaa_enabled: bool,
    /// Real-Time Mode: internal render resolution scale `0.5..=1.0` (Schuiten `post.cpp` pattern).
    pub rt_render_scale: f32,
    /// Real-Time Mode: post-TAA/FXAA Contrast-Adaptive Sharpening (CAS, `0.0..=1.0`, default `0.35`).
    pub rt_sharpen: f32,
    pub seed: u32,
    pub strict: bool,
    pub include_collision_hulls: bool,
    pub lod_level: u8,
    pub transparent_bg: bool,
    /// Indirect bounce radiance luminance clamp (`<= 0.0` disables clamping for unbiased verification).
    pub indirect_clamp: f32,
    /// Secondary-bounce glossy roughness clamping (Filter Glossy; `false` for unbiased verification).
    pub filter_glossy: bool,
}

impl Default for RenderConfig {
    fn default() -> Self {
        Self {
            width: 512,
            height: 512,
            engine: RenderEngineKind::Fast,
            spp: 16,
            max_bounces: 6,
            adaptive_threshold: 0.02,
            denoise: DenoiseMode::Atrous5x5,
            tonemap: ToneMapper::Agx,
            exposure_ev: 0.0,
            auto_exposure: false,
            bloom_strength: 0.03,
            ssr_enabled: true,
            ssilvb_enabled: true,
            sdf_ao_enabled: false,
            taa_frames: 1,
            csm_cascades: 3,
            fxaa_enabled: true,
            rt_render_scale: 1.0,
            rt_sharpen: 0.35,
            seed: 42,
            strict: true,
            include_collision_hulls: false,
            lod_level: 0,
            transparent_bg: false,
            indirect_clamp: 10.0,
            filter_glossy: true,
        }
    }
}

/// Authored Cycles path limits and per-sample mean RGB clamps. Zero disables a clamp.
#[derive(Clone, Copy, Debug)]
pub struct CyclesSampling {
    pub max_bounces: u32,
    pub direct_clamp: f32,
    pub indirect_clamp: f32,
}

impl CyclesSampling {
    pub fn clamp(self, c: Vec3, bounce: u32) -> Vec3 {
        let limit = if bounce == 0 { self.direct_clamp } else { self.indirect_clamp };
        let mean = (c.x.abs() + c.y.abs() + c.z.abs()) / 3.0;
        if limit > 0.0 && mean > limit { c * (limit / mean) } else { c }
    }
}

/// Complete Scene IR shared across CPU, WASM, DSL, MCP, and future GPU crate.
/// Heavy payloads (`meshes` via `Arc<Mesh>`, `textures` via `Arc<Vec<u8>>` inside `Texture2D`)
/// make `Scene::clone()` genuinely O(1) CoW for transactional `Session::snapshot()`.
#[derive(Clone, Debug)]
pub struct Scene {
    pub meshes: Vec<std::sync::Arc<Mesh>>,
    pub materials: Vec<Material>,
    pub textures: Vec<Texture2D>,
    pub objects: Vec<SceneObject>,
    pub lights: Vec<Light>,
    pub camera: Camera,
    /// True if `camera` was explicitly imported from a loaded `.glb`/`.gltf`/`.blend` scene.
    pub camera_from_asset: bool,
    pub view_transform: Option<ToneMapper>,
    pub exposure_ev: Option<f32>,
    pub cycles_sampling: Option<CyclesSampling>,
    pub env: EnvConfig,
    /// Non-fatal diagnostics (e.g. `.blend` unsupported nodes, loader warnings).
    pub warnings: Vec<String>,
    /// Fatal preflight issues when `--strict` is active (e.g. `.blend` unapplied modifiers/GeoNodes).
    pub preflight_errors: Vec<String>,
}

impl Default for Scene {
    fn default() -> Self {
        Self {
            meshes: Vec::new(),
            materials: vec![Material::default()],
            textures: Vec::new(),
            objects: Vec::new(),
            lights: Vec::new(),
            camera: Camera::default(),
            camera_from_asset: false,
            view_transform: None,
            exposure_ev: None,
            cycles_sampling: None,
            env: EnvConfig::default(),
            warnings: Vec::new(),
            preflight_errors: Vec::new(),
        }
    }
}

impl Scene {
    pub fn add_material(&mut self, mat: Material) -> u32 {
        let idx = self.materials.len() as u32;
        self.materials.push(mat);
        idx
    }

    pub fn add_texture(&mut self, tex: Texture2D) -> u32 {
        let idx = self.textures.len() as u32;
        self.textures.push(tex);
        idx
    }

    pub fn add_mesh(&mut self, mut mesh: Mesh) -> usize {
        mesh.ensure_normals();
        mesh.ensure_uvs();
        mesh.ensure_tangents();
        mesh.recompute_bounds();
        let idx = self.meshes.len();
        self.meshes.push(std::sync::Arc::new(mesh));
        idx
    }

    pub fn add_object(&mut self, mut obj: SceneObject) -> usize {
        obj.id = (self.objects.len() + 1) as u32;
        let idx = self.objects.len();
        self.objects.push(obj);
        idx
    }

    pub fn hero_bounds(&self, include_hulls: bool, lod_level: u8) -> Aabb {
        let mut b = Aabb::EMPTY;
        for obj in &self.objects {
            if !obj.visible || !obj.is_hero { continue; }
            if obj.is_collision_hull && !include_hulls { continue; }
            if obj.lod_level != lod_level { continue; }
            if let Some(m) = self.meshes.get(obj.mesh_idx) {
                b.grow_aabb(m.bounds.transform(obj.transform));
            }
        }
        if !b.is_valid() {
            for obj in &self.objects {
                if !obj.visible { continue; }
                if obj.is_collision_hull && !include_hulls { continue; }
                if let Some(m) = self.meshes.get(obj.mesh_idx) {
                    b.grow_aabb(m.bounds.transform(obj.transform));
                }
            }
        }
        b
    }

    pub fn object_bounds(&self, obj_idx: usize) -> Aabb {
        let Some(obj) = self.objects.get(obj_idx) else { return Aabb::EMPTY; };
        let Some(m) = self.meshes.get(obj.mesh_idx) else { return Aabb::EMPTY; };
        m.bounds.transform(obj.transform)
    }

    pub fn find_object(&self, name: &str) -> Option<usize> {
        self.objects.iter().position(|o| o.name == name)
    }
}
