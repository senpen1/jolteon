//! Straight-line surface programs shared by Rust and Metal. Each instruction writes
//! one vector register. Scalar expressions broadcast across all three components.

mod compiler;
pub use compiler::compile;

use crate::{SvmOp, Vec2, Vec3};

/// Bounds per-hit register storage and per-material work on both backends.
pub const MAX_OPS: usize = 64;

// Generate the Metal defines from the same numbers used by the compiler and CPU.
macro_rules! opcodes {
    ($($name:ident = $id:literal),* $(,)?) => {
        pub mod op { $(pub const $name: u32 = $id;)* }
        pub const METAL_DEFINES: &str = concat!($( "#define SVM_", stringify!($name), " ", stringify!($id), "u\n", )*);
    };
}

opcodes! {
    CONSTANT = 1, POSITION = 16, NORMAL = 17, UV = 18,
    BASE = 19, ROUGH = 20, METALLIC = 21, EMISSION = 22,
    ADD = 23, SUB = 24, MUL = 25, DIV = 26, NEG = 27,
    SIN = 28, COS = 29, ABS = 30, FLOOR = 31, FRACT = 32,
    MIN = 33, MAX = 34, MIX = 35, RGB = 36, DOT = 37, LENGTH = 38,
    X = 39, Y = 40, Z = 41, NOISE = 42,
    SET_BASE = 43, SET_ROUGH = 44, SET_METALLIC = 45, SET_EMISSION = 46,
    IOR = 47, DISPERSION = 48, COAT = 49, SET_IOR = 50, SET_DISPERSION = 51, SET_COAT = 52, TRANS_COLOR = 53, SET_TRANS_COLOR = 54,
}

/// Texture-resolved values available for both reading and writing in a shader.
#[derive(Clone, Copy, Debug)]
pub struct ShaderSurface {
    pub base: Vec3,
    pub rough: f32,
    pub metallic: f32,
    pub emission: Vec3,
    pub trans_color: Vec3,
    pub ior: f32,
    pub dispersion: f32,
    pub coat: f32,
}

// Periodic 3D value noise. The integer hash is identical on all backends.
fn noise(p: Vec3) -> f32 {
    let cell = Vec3::from_array(p.to_array().map(f32::floor));
    let [x, y, z] = cell.to_array().map(|v| v.rem_euclid(256.0) as u32);
    let t = p - cell;
    let t = t * t * (Vec3::splat(3.0) - t * 2.0);
    let lattice = |i: u32, j: u32, k: u32| {
        let mut h = (i & 255) | ((j & 255) << 8) | ((k & 255) << 16);
        h = (h ^ (h >> 16)).wrapping_mul(0x7feb352d);
        h = (h ^ (h >> 15)).wrapping_mul(0x846ca68b);
        ((h ^ (h >> 16)) >> 8) as f32 / 16777216.0
    };
    let mix = |a: f32, b: f32, w: f32| a + (b - a) * w;
    let row = |j, k| mix(lattice(x, j, k), lattice(x + 1, j, k), t.x);
    let plane = |k| mix(row(y, k), row(y + 1, k), t.y);
    mix(plane(z), plane(z + 1), t.z)
}

impl ShaderSurface {
    /// Execute a compiled program after texture sampling and before BSDF evaluation.
    pub fn shade(&mut self, program: &[SvmOp], pos: Vec3, normal: Vec3, uv: Vec2) {
        let mut reg = [Vec3::ZERO; MAX_OPS];
        for (pc, inst) in program.iter().take(MAX_OPS).enumerate() {
            let read = |i: u32| reg.get(i as usize).copied().unwrap_or(Vec3::ZERO);
            let a = read(inst.a);
            let b = read(inst.b);
            let c = read(inst.c);
            let value = match inst.op {
                op::CONSTANT => Vec3::splat(f32::from_bits(inst.a)),
                op::POSITION => pos,
                op::NORMAL => normal,
                op::UV => Vec3::new(uv.x, uv.y, 0.0),
                op::BASE => self.base,
                op::ROUGH => Vec3::splat(self.rough),
                op::METALLIC => Vec3::splat(self.metallic),
                op::EMISSION => self.emission,
                op::TRANS_COLOR => self.trans_color,
                op::SET_TRANS_COLOR => {
                    self.trans_color = a.clamp(0.0, 1.0);
                    self.trans_color
                }
                op::IOR => Vec3::splat(self.ior),
                op::DISPERSION => Vec3::splat(self.dispersion),
                op::COAT => Vec3::splat(self.coat),
                op::SET_IOR => {
                    self.ior = a.x.clamp(1.01, 3.0);
                    Vec3::splat(self.ior)
                }
                op::SET_DISPERSION => {
                    self.dispersion = a.x.max(0.0);
                    Vec3::splat(self.dispersion)
                }
                op::SET_COAT => {
                    self.coat = a.x.clamp(0.0, 1.0);
                    Vec3::splat(self.coat)
                }
                op::ADD => a + b,
                op::SUB => a - b,
                op::MUL => a * b,
                op::DIV => a.div_elem(b),
                op::NEG => -a,
                op::SIN => Vec3::from_array(a.to_array().map(f32::sin)),
                op::COS => Vec3::from_array(a.to_array().map(f32::cos)),
                op::ABS => a.abs(),
                op::FLOOR => Vec3::from_array(a.to_array().map(f32::floor)),
                op::FRACT => Vec3::from_array(a.to_array().map(|v| v - v.floor())),
                op::MIN => a.min(b),
                op::MAX => a.max(b),
                op::MIX => a + (b - a) * c,
                op::RGB => Vec3::new(a.x, b.x, c.x),
                op::DOT => Vec3::splat(a.dot(b)),
                op::LENGTH => Vec3::splat(a.len()),
                op::X => Vec3::splat(a.x),
                op::Y => Vec3::splat(a.y),
                op::Z => Vec3::splat(a.z),
                op::NOISE => Vec3::splat(noise(a)),
                op::SET_BASE => {
                    self.base = a.clamp(0.0, 1.0);
                    self.base
                }
                op::SET_ROUGH => {
                    self.rough = a.x.clamp(0.015, 1.0);
                    Vec3::splat(self.rough)
                }
                op::SET_METALLIC => {
                    self.metallic = a.x.clamp(0.0, 1.0);
                    Vec3::splat(self.metallic)
                }
                op::SET_EMISSION => {
                    self.emission = a.max(Vec3::ZERO);
                    self.emission
                }
                _ => Vec3::ZERO,
            };
            reg[pc] = if value.is_finite() { value } else { Vec3::ZERO };
        }
    }
}
