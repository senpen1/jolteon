//! Zero-LUT `ZSobol` + Burley (2020) Hash-Based Owen Scrambling, IGN, Vogel disk, and zero-dep
//! Morton-ordered parallel tile scheduler (`std::thread::scope` native / sequential `wasm32`).

use jolteon_ir::{Vec2, PI, TAU};

/// Laine-Karras (2011) / Burley (2020) reversible Owen-scrambling permutation hash.
#[inline(always)]
pub fn laine_karras_perm(mut x: u32, seed: u32) -> u32 {
    x = x.wrapping_add(seed);
    x ^= x.wrapping_mul(0x6c50_b47c);
    x ^= x.wrapping_mul(0xb82f_1e52);
    x ^= x.wrapping_mul(0xc7af_e638);
    x ^= x.wrapping_mul(0x8d22_f6e6);
    x
}

#[inline(always)]
pub fn owen_scramble(x: u32, seed: u32) -> u32 {
    laine_karras_perm(x.reverse_bits(), seed).reverse_bits()
}

#[inline(always)]
pub fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

/// 2D Morton Z-order interleave (Ahmed & Wonka 2020 `ZSobol` blue-noise error diffusion).
#[inline(always)]
pub fn morton2d(x: u32, y: u32) -> u32 {
    fn part1by1(mut n: u32) -> u32 {
        n &= 0x0000_ffff;
        n = (n ^ (n << 8)) & 0x00ff_00ff;
        n = (n ^ (n << 4)) & 0x0f0f_0f0f;
        n = (n ^ (n << 2)) & 0x3333_3333;
        n = (n ^ (n << 1)) & 0x5555_5555;
        n
    }
    part1by1(x) | (part1by1(y) << 1)
}

/// For the second Sobol coordinate, direction column j has a one at every
/// reversed bit position k whose set bits are a subset of j. Each stage XORs
/// the upper half of each block into the lower half, applying all 32 columns.
#[inline(always)]
fn sobol_second(mut index: u32) -> u32 {
    index ^= (index >> 1) & 0x5555_5555;
    index ^= (index >> 2) & 0x3333_3333;
    index ^= (index >> 4) & 0x0f0f_0f0f;
    index ^= (index >> 8) & 0x00ff_00ff;
    index ^= index >> 16;
    index.reverse_bits()
}

/// Zero-LUT `ZSobol` sampler with Burley hash-based Owen scrambling (pbrt-v4 default pattern).
#[derive(Clone, Copy, Debug)]
pub struct ZSobolSampler {
    morton_idx: u32,
    dim: u32,
    seed: u32,
}

impl ZSobolSampler {
    #[inline(always)]
    pub fn new(px: u32, py: u32, sample_idx: u32, log2_spp: u32, seed: u32) -> Self {
        let morton_idx = (morton2d(px, py) << log2_spp) | sample_idx;
        Self { morton_idx, dim: 0, seed }
    }

    #[inline(always)]
    pub fn next_1d(&mut self) -> f32 {
        let d = self.dim;
        self.dim = self.dim.wrapping_add(1);
        // Burley (2020) / pbrt-v4 ZSobol 1D: Owen-permute the Morton sample index per dimension
        // (preserving exact dyadic 1D strata for every power-of-2 spp), then apply Van der Corput
        // bit-reversal + independent output Owen scramble.
        let s_idx = owen_scramble(self.morton_idx, hash_u32(self.seed ^ d.wrapping_mul(0x9e37_79b9)));
        let raw = s_idx.reverse_bits();
        let scrambled = owen_scramble(raw, hash_u32(self.seed ^ (d.wrapping_add(1)).wrapping_mul(0x85eb_ca6b)));
        ((scrambled >> 8) as f32) * (1.0 / 16_777_216.0)
    }

    /// Reserve the lens dimensions on pinhole cameras so later samples keep
    /// their original scrambles without evaluating an unused coordinate pair.
    #[inline]
    pub(crate) fn lens_sample(&mut self, has_aperture: bool) -> Vec2 {
        if has_aperture {
            self.next_2d()
        } else {
            self.dim = self.dim.wrapping_add(2);
            Vec2::ZERO
        }
    }

    #[inline(always)]
    pub fn next_2d(&mut self) -> Vec2 {
        let d = self.dim;
        self.dim = self.dim.wrapping_add(2);
        let pair_seed = hash_u32(self.seed ^ d.wrapping_mul(0x9e37_79b9));
        let idx = owen_scramble(self.morton_idx, pair_seed);
        let x = owen_scramble(idx.reverse_bits(), hash_u32(pair_seed ^ 0x517c_c1b7));
        let y = owen_scramble(sobol_second(idx), hash_u32(pair_seed ^ 0x6c62_272e));
        Vec2::new(
            ((x >> 8) as f32) * (1.0 / 16_777_216.0),
            ((y >> 8) as f32) * (1.0 / 16_777_216.0),
        )
    }
}

/// Jimenez (2014) Interleaved Gradient Noise for PCSS / SSILVB / dithering (`[0, 1)`).
#[inline(always)]
pub fn interleaved_gradient_noise(x: u32, y: u32) -> f32 {
    let v = 0.06711056_f32 * x as f32 + 0.00583715_f32 * y as f32;
    (52.9829189_f32 * v.fract()).fract()
}

/// 16-tap Vogel spiral disk sample rotated by `phi` radians.
#[inline(always)]
pub fn vogel_disk_sample(idx: u32, count: u32, phi: f32) -> Vec2 {
    const GOLDEN_ANGLE: f32 = 2.399_963_2;
    let r = ((idx as f32 + 0.5) / count as f32).sqrt();
    let theta = idx as f32 * GOLDEN_ANGLE + phi;
    Vec2::new(r * theta.cos(), r * theta.sin())
}

/// Shirley-Chiu concentric disk mapping `[0,1]^2 -> unit disk`.
#[inline(always)]
pub fn concentric_disk(u: Vec2) -> Vec2 {
    let sx = 2.0 * u.x - 1.0;
    let sy = 2.0 * u.y - 1.0;
    if sx == 0.0 && sy == 0.0 { return Vec2::ZERO; }
    let (r, theta) = if sx.abs() > sy.abs() {
        (sx, (PI * 0.25) * (sy / sx))
    } else {
        (sy, (PI * 0.5) - (PI * 0.25) * (sx / sy))
    };
    Vec2::new(r * theta.cos(), r * theta.sin())
}

/// Cosine-weighted hemisphere sampling in local Z-up space.
#[inline(always)]
pub fn sample_cosine_hemisphere(u: Vec2) -> jolteon_ir::Vec3 {
    let d = concentric_disk(u);
    let z = (1.0 - d.x * d.x - d.y * d.y).max(0.0).sqrt();
    jolteon_ir::Vec3::new(d.x, d.y, z)
}

/// Uniform sphere sampling.
#[inline(always)]
pub fn sample_uniform_sphere(u: Vec2) -> jolteon_ir::Vec3 {
    let z = 1.0 - 2.0 * u.x;
    let r = (1.0 - z * z).max(0.0).sqrt();
    let phi = TAU * u.y;
    jolteon_ir::Vec3::new(r * phi.cos(), r * phi.sin(), z)
}

/// Zero-dependency parallel work distributor using `std::thread::scope` (sequential on `wasm32`).
pub fn parallel_for_chunks<F>(count: usize, f: F)
where
    F: Fn(usize) + Sync,
{
    if count == 0 { return; }
    #[cfg(target_arch = "wasm32")]
    {
        for i in 0..count { f(i); }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(count);
        if threads <= 1 {
            for i in 0..count { f(i); }
            return;
        }
        #[repr(align(64))]
        struct AlignedAtomic(AtomicUsize);
        let next = AlignedAtomic(AtomicUsize::new(0));
        let batch = (count / (threads * 8)).clamp(1, 16);
        let work = || loop {
            let start = next.0.fetch_add(batch, Ordering::Relaxed);
            if start >= count { break; }
            let end = (start + batch).min(count);
            for idx in start..end {
                f(idx);
            }
        };
        std::thread::scope(|s| {
            for _ in 1..threads {
                s.spawn(&work);
            }
            work();
        });
    }
}

/// Scoped write access to disjoint pixel spans in a parallel render pass.
pub(crate) struct PixelPlane<'a, T> {
    ptr: *mut T,
    len: usize,
    borrow: std::marker::PhantomData<&'a mut [T]>,
}

// SAFETY: span callers guarantee exclusive access to each element.
unsafe impl<T: Send> Sync for PixelPlane<'_, T> {}

impl<'a, T> PixelPlane<'a, T> {
    pub fn new(values: &'a mut [T]) -> Self {
        Self {
            ptr: values.as_mut_ptr(),
            len: values.len(),
            borrow: std::marker::PhantomData,
        }
    }

    /// # Safety
    /// No other live reference may overlap this range.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn span(&self, start: usize, len: usize) -> &mut [T] {
        assert!(len <= self.len && start <= self.len - len);
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(start), len) }
    }
}

#[cfg(test)]
mod tests {
    use super::{parallel_for_chunks, sobol_second, PixelPlane, ZSobolSampler};

    #[test]
    fn pinhole_preserves_the_subsequent_sample_dimensions() {
        let mut pinhole = ZSobolSampler::new(10, 20, 3, 5, 42);
        let mut lens = pinhole;
        pinhole.lens_sample(false);
        lens.lens_sample(true);
        assert_eq!(pinhole.next_1d(), lens.next_1d());
        assert_eq!(pinhole.next_2d(), lens.next_2d());
    }

    #[test]
    fn second_sobol_coordinate_matches_direction_numbers() {
        // Each column is obtained by the Sobol direction-number recurrence.
        let mut direction = 1u32 << 31;
        for bit in 0..32 {
            assert_eq!(sobol_second(1 << bit), direction);
            direction ^= direction >> 1;
        }
        for index in [0, 3, 0x1234_5678, u32::MAX] {
            let mut direction = 1u32 << 31;
            let mut expected = 0;
            for bit in 0..32 {
                if index & (1 << bit) != 0 {
                    expected ^= direction;
                }
                direction ^= direction >> 1;
            }
            assert_eq!(sobol_second(index), expected);
        }
    }

    #[test]
    fn partial_tiles_write_their_own_pixels() {
        const WIDTH: usize = 37;
        const HEIGHT: usize = 19;
        const TILE: usize = 16;
        let mut pixels = vec![0; WIDTH * HEIGHT];
        let plane = PixelPlane::new(&mut pixels);
        let columns = WIDTH.div_ceil(TILE);
        parallel_for_chunks(columns * HEIGHT.div_ceil(TILE), |tile| {
            let x = (tile % columns) * TILE;
            let y = (tile / columns) * TILE;
            let width = TILE.min(WIDTH - x);
            for row in y..HEIGHT.min(y + TILE) {
                // SAFETY: Each tile owns a distinct column range on these rows.
                let span = unsafe { plane.span(row * WIDTH + x, width) };
                span.fill(tile + 1);
            }
        });
        for (i, value) in pixels.into_iter().enumerate() {
            assert_eq!(value, (i / WIDTH / TILE) * columns + (i % WIDTH) / TILE + 1);
        }
    }
}
