//! `jolteon-ir` — Zero-dependency Scene IR, math, OpenPBR v1.1.2 material & SVM bytecode.
//! Native coordinate system: right-handed Z-up meters (1:1 parity with Blender, Forma, and Hullyeah).

pub mod math;
pub mod material;
pub mod scene;
pub mod shader;
pub mod texture;

pub use material::*;
pub use math::*;
pub use scene::*;
pub use texture::*;
