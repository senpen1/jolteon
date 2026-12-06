// Used by vulkan/compile.py to obtain the exact constants of the current renderer.
#[path = "../src/shader_preamble.rs"]
mod shader_preamble;

fn main() {
    print!("{}", shader_preamble::generate());
}
