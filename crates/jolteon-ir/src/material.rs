use crate::Vec3;

/// Active lobe bitflags for branch-free fast-path skipping in BSDF evaluation.
pub const LOBE_METAL: u32 = 1 << 0;
pub const LOBE_TRANSMISSION: u32 = 1 << 1;
pub const LOBE_THIN_WALLED: u32 = 1 << 2;
pub const LOBE_COAT: u32 = 1 << 3;
pub const LOBE_FUZZ: u32 = 1 << 4;
pub const LOBE_THIN_FILM: u32 = 1 << 5;
pub const LOBE_SSS: u32 = 1 << 6;
pub const LOBE_EMISSION: u32 = 1 << 7;
pub const LOBE_UNLIT: u32 = 1 << 8;
pub const LOBE_ANISO: u32 = 1 << 9;
pub const LOBE_ALPHA_MASK: u32 = 1 << 10;
pub const LOBE_ALPHA_BLEND: u32 = 1 << 11;
pub const LOBE_DOUBLE_SIDED: u32 = 1 << 12;

/// Legacy Blender Glossy reflects a constant RGB tint at every angle.
pub const LOBE_GLOSSY_TINT: u32 = 1 << 13;
pub const LOBE_ASHIKHMIN_VELVET: u32 = 1 << 14;
pub const LOBE_MIXED_GLOSSY: u32 = 1 << 15;

/// Exact 160-byte (10 × vec4) `#[repr(C)]` OpenPBR v1.1.2 GPU/CPU-shared material parameters.
/// Matches ASWF OpenPBR Surface v1.1.2, Blender 4.x/5.x Principled BSDF v2, and glTF 2.0 KHR.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct OpenPbrParams {
    pub base_color: [f32; 3],
    pub base_weight: f32,

    pub base_metalness: f32,
    pub base_diffuse_roughness: f32,
    pub specular_roughness: f32,
    pub specular_ior: f32,

    pub specular_color: [f32; 3],
    pub specular_weight: f32,

    pub specular_anisotropy: f32,
    pub specular_rotation: f32,
    pub thin_film_weight: f32,
    pub thin_film_thickness_nm: f32,

    pub transmission_color: [f32; 3],
    pub transmission_weight: f32,

    pub transmission_depth: f32,
    pub transmission_dispersion: f32,
    pub diffuse_transmission_weight: f32,
    pub thin_film_ior: f32,

    pub coat_color: [f32; 3],
    pub coat_weight: f32,

    pub coat_roughness: f32,
    pub coat_ior: f32,
    pub coat_darkening: f32,
    pub fuzz_weight: f32,

    pub fuzz_color: [f32; 3],
    pub fuzz_roughness: f32,

    pub sss_radius: [f32; 3],
    pub sss_weight: f32,

    pub emission_color: [f32; 3],
    pub emission_luminance: f32,

    pub opacity: f32,
    pub alpha_cutoff: f32,
    pub sss_anisotropy: f32,
    pub flags: u32,
}

const _: () = assert!(std::mem::size_of::<OpenPbrParams>() == 192);

impl Default for OpenPbrParams {
    fn default() -> Self {
        Self {
            base_color: [0.8, 0.8, 0.8],
            base_weight: 1.0,
            base_metalness: 0.0,
            base_diffuse_roughness: 0.0,
            specular_roughness: 0.35,
            specular_ior: 1.5,
            specular_color: [1.0, 1.0, 1.0],
            specular_weight: 1.0,
            specular_anisotropy: 0.0,
            specular_rotation: 0.0,
            thin_film_weight: 0.0,
            thin_film_thickness_nm: 400.0,
            transmission_color: [1.0, 1.0, 1.0],
            transmission_weight: 0.0,
            transmission_depth: 0.0,
            transmission_dispersion: 0.0,
            diffuse_transmission_weight: 0.0,
            thin_film_ior: 1.5,
            coat_color: [1.0, 1.0, 1.0],
            coat_weight: 0.0,
            coat_roughness: 0.05,
            coat_ior: 1.5,
            coat_darkening: 1.0,
            fuzz_weight: 0.0,
            fuzz_color: [1.0, 1.0, 1.0],
            fuzz_roughness: 0.5,
            sss_radius: [0.02, 0.01, 0.005],
            sss_weight: 0.0,
            emission_color: [1.0, 1.0, 1.0],
            emission_luminance: 0.0,
            opacity: 1.0,
            alpha_cutoff: 0.5,
            sss_anisotropy: 0.0,
            flags: 0,
        }
    }
}

/// Three-band approximation from KHR_materials_dispersion (channels ordered RGB).
pub fn dispersed_ior(ior: f32, dispersion: f32, channel: usize) -> f32 {
    (ior + (channel as f32 - 1.0) * (ior - 1.0) * 0.025 * dispersion).max(1.0)
}

/// Cauchy IOR offset and signed linear-sRGB response integrated from CIE 1931 under D65.
/// Boundaries in nm: 380, 435, 455, 475, 495, 515, 535, 555, 575, 595, 615, 640, 780.
/// Each bin uses its response-weighted mean inverse-square wavelength. The first bin
/// is nearest the Fraunhofer d line and doubles as the common camera/lighting sample.
pub const PATH_SPECTRAL_BANDS: [(f32, Vec3); 12] = [
    (0.00080986, Vec3::new(0.32482715, 0.10616897, -0.01967028)),
    (-0.00411931, Vec3::new(0.41757726, 0.01288965, -0.01000691)),
    (0.00621977, Vec3::new(0.12411759, 0.22010996, -0.0295117)),
    (-0.0088898, Vec3::new(0.36971206, -0.02334691, -0.00457257)),
    (0.01274434, Vec3::new(-0.06886628, 0.29145646, -0.03193627)),
    (-0.01482864, Vec3::new(0.17448379, -0.0172626, -0.00138426)),
    (0.01927148, Vec3::new(-0.17368541, 0.27144274, -0.01709472)),
    (0.02679174, Vec3::new(-0.145474, 0.15661374, 0.03173229)),
    (0.03588665, Vec3::new(-0.07868721, 0.05958545, 0.14362112)),
    (0.04593016, Vec3::new(-0.01251102, -0.00845832, 0.3474599)),
    (0.05656394, Vec3::new(0.03790928, -0.04135857, 0.38551431)),
    (0.06977394, Vec3::new(0.03059676, -0.02784056, 0.20584907)),
];

impl OpenPbrParams {
    pub fn recompute_flags(&mut self) {
        let mut f = self.flags & (LOBE_THIN_WALLED | LOBE_UNLIT | LOBE_ALPHA_MASK | LOBE_ALPHA_BLEND | LOBE_DOUBLE_SIDED | LOBE_GLOSSY_TINT | LOBE_ASHIKHMIN_VELVET | LOBE_MIXED_GLOSSY);
        if self.base_metalness > 1e-4 { f |= LOBE_METAL; }
        if self.transmission_weight > 1e-4 || self.diffuse_transmission_weight > 1e-4 { f |= LOBE_TRANSMISSION; }
        if self.coat_weight > 1e-4 { f |= LOBE_COAT; }
        if self.fuzz_weight > 1e-4 { f |= LOBE_FUZZ; }
        if self.thin_film_weight > 1e-4 { f |= LOBE_THIN_FILM; }
        if self.sss_weight > 1e-4 { f |= LOBE_SSS; }
        if self.emission_luminance > 1e-5 && Vec3::from_array(self.emission_color).max_elem() > 1e-5 {
            f |= LOBE_EMISSION;
        }
        if self.specular_anisotropy.abs() > 1e-3 { f |= LOBE_ANISO; }
        self.flags = f;
    }
}

/// Cycles-style `[u32; 4]` Shader Virtual Machine instruction (shared by Rust and Metal).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct SvmOp {
    pub op: u32,
    pub a: u32,
    pub b: u32,
    pub c: u32,
}

const _: () = assert!(std::mem::size_of::<SvmOp>() == 16);

pub mod svm_op {
    pub const NOP: u32 = 0;
    pub const CONST_COLOR: u32 = 1;
    pub const IMAGE_TEX: u32 = 2;
    pub const NOISE_FBM: u32 = 3;
    pub const CHECKER: u32 = 4;
    pub const MIX_COLOR: u32 = 5;
    pub const COLOR_RAMP: u32 = 6;
    pub const MATH: u32 = 7;
    pub const MAP_RANGE: u32 = 8;
    pub const NORMAL_MAP: u32 = 9;
    pub const BUMP: u32 = 10;
    pub const FRESNEL: u32 = 11;
    pub const LAYER_WEIGHT: u32 = 12;
    pub const PRINCIPLED_OUT: u32 = 13;
    pub const EMISSION_OUT: u32 = 14;
    pub const GLASS_OUT: u32 = 15;
}

/// Optional UV transform (`KHR_texture_transform` / Blender `Mapping` node).
#[derive(Clone, Copy, Debug)]
pub struct UvTransform {
    pub offset: [f32; 2],
    pub scale: [f32; 2],
    pub rotation: f32,
}

impl Default for UvTransform {
    fn default() -> Self {
        Self { offset: [0.0, 0.0], scale: [1.0, 1.0], rotation: 0.0 }
    }
}

impl UvTransform {
    #[inline(always)]
    pub fn apply(self, uv: [f32; 2]) -> [f32; 2] {
        let u = uv[0] * self.scale[0];
        let v = uv[1] * self.scale[1];
        if self.rotation.abs() > 1e-6 {
            let (s, c) = self.rotation.sin_cos();
            [u * c - v * s + self.offset[0], u * s + v * c + self.offset[1]]
        } else {
            [u + self.offset[0], v + self.offset[1]]
        }
    }
}

/// Texture bindings for a material (1:1 parity with Forma & Hullyeah `.glb` PBR outputs).
#[derive(Clone, Copy, Debug, Default)]
pub struct MaterialTextures {
    pub base_color: Option<u32>,
    /// glTF metallicRoughnessTexture (G = roughness, B = metallic; R may carry AO in Hullyeah ORM).
    pub metallic_roughness: Option<u32>,
    /// Tangent-space normal map (decoded using vertex `TANGENT` + bitangent sign, matching Hullyeah).
    pub normal: Option<u32>,
    pub normal_scale: f32,
    /// Occlusion texture (R channel = baked AO, matching Hullyeah Multi-Cone SDF-AO).
    pub occlusion: Option<u32>,
    pub occlusion_strength: f32,
    pub emissive: Option<u32>,
    pub uv_transform: UvTransform,
}

impl MaterialTextures {
    pub fn new() -> Self {
        Self {
            normal_scale: 1.0,
            occlusion_strength: 1.0,
            ..Self::default()
        }
    }
}

/// Full named material in `Scene`.
#[derive(Clone, Debug)]
pub struct Material {
    pub name: String,
    pub pbr: OpenPbrParams,
    pub textures: MaterialTextures,
    pub svm: Vec<SvmOp>,
    pub svm_consts: Vec<f32>,
}

impl Default for Material {
    fn default() -> Self {
        let mut pbr = OpenPbrParams::default();
        pbr.recompute_flags();
        Self {
            name: "default".into(),
            pbr,
            textures: MaterialTextures::new(),
            svm: Vec::new(),
            svm_consts: Vec::new(),
        }
    }
}

impl Material {
    pub fn from_pbr(name: impl Into<String>, mut pbr: OpenPbrParams) -> Self {
        pbr.recompute_flags();
        Self {
            name: name.into(),
            pbr,
            textures: MaterialTextures::new(),
            svm: Vec::new(),
            svm_consts: Vec::new(),
        }
    }

    pub fn preset(name: &str) -> Self {
        let mut p = OpenPbrParams::default();
        match name {
            "brushed_steel" | "steel" => {
                p.base_color = [0.68, 0.72, 0.78];
                p.base_metalness = 0.95;
                p.specular_roughness = 0.22;
                p.specular_anisotropy = 0.55;
            }
            "gold" => {
                p.base_color = [0.94, 0.77, 0.37];
                p.specular_color = [1.0, 0.92, 0.68];
                p.base_metalness = 1.0;
                p.specular_roughness = 0.16;
            }
            "copper" => {
                p.base_color = [0.92, 0.52, 0.38];
                p.base_metalness = 1.0;
                p.specular_roughness = 0.20;
            }
            "glass" | "clear_glass" => {
                p.base_color = [0.98, 0.99, 1.0];
                p.transmission_color = [0.96, 0.99, 0.98];
                p.transmission_weight = 1.0;
                p.specular_roughness = 0.02;
                p.specular_ior = 1.52;
                p.transmission_depth = 0.5;
            }
            "frosted_glass" => {
                p.base_color = [0.95, 0.97, 0.99];
                p.transmission_weight = 0.95;
                p.specular_roughness = 0.25;
                p.specular_ior = 1.5;
            }
            "car_paint" => {
                p.base_color = [0.58, 0.05, 0.06];
                p.base_metalness = 0.35;
                p.specular_roughness = 0.28;
                p.coat_weight = 1.0;
                p.coat_roughness = 0.03;
                p.coat_ior = 1.55;
            }
            "ceramic" | "porcelain" => {
                p.base_color = [0.88, 0.87, 0.84];
                p.specular_roughness = 0.18;
                p.coat_weight = 0.6;
                p.coat_roughness = 0.04;
            }
            "velvet" | "cloth" => {
                p.base_color = [0.16, 0.22, 0.38];
                p.base_diffuse_roughness = 0.75;
                p.specular_weight = 0.15;
                p.specular_roughness = 0.85;
                p.fuzz_weight = 0.9;
                p.fuzz_color = [0.55, 0.65, 0.9];
                p.fuzz_roughness = 0.45;
            }
            "iridescent" => {
                p.base_color = [0.22, 0.25, 0.32];
                p.base_metalness = 0.8;
                p.specular_roughness = 0.18;
                p.thin_film_weight = 1.0;
                p.thin_film_thickness_nm = 460.0;
                p.thin_film_ior = 1.45;
            }
            "clay" | "matte" => {
                p.base_color = [0.65, 0.63, 0.60];
                p.base_diffuse_roughness = 0.6;
                p.specular_weight = 0.25;
                p.specular_roughness = 0.7;
            }
            _ => {}
        }
        Self::from_pbr(name, p)
    }
}
