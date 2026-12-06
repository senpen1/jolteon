//! Constants shared by runtime Metal compilation and offline SPIR-V compilation.
pub fn generate() -> String {
    let bands = jolteon_ir::PATH_SPECTRAL_BANDS
        .iter()
        .map(|(offset, rgb)| {
            format!(
                "float4({offset:.8}, {:.8}, {:.8}, {:.8})",
                rgb.x, rgb.y, rgb.z
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!("{}\n#define SVM_LIMIT {}\n#define SPECTRAL_BANDS {bands}\n",
            jolteon_ir::shader::METAL_DEFINES, jolteon_ir::shader::MAX_OPS)
}
