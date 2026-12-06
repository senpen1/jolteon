//! Display "looks": a CPU post pass on the final sRGB `rgba8` frame, shared by every backend so a
//! CPU and a Vulkan render of the same scene get the same treatment. `Look::Default` is a no-op.
//!
//! `anime`: blue-violet black lift (black -> ~sRGB (12,11,22), white stays 255), a slight cool shift
//! in the mid-tones (B up, R down), mild saturation compression, and - where the first-hit AOVs
//! (`obj_id`, `depth`, `normal`) match the frame - a faint blue-violet contour trace.
use crate::postfx::RenderBuffers;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Look {
    #[default]
    Default,
    Anime,
}

impl Look {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "default" | "none" | "off" => Ok(Self::Default),
            "anime" => Ok(Self::Anime),
            other => Err(format!("unknown look '{other}' (valid: default, anime)")),
        }
    }
}

const LIFT: [f32; 3] = [12.0, 11.0, 22.0];
const TRACE: [f32; 3] = [58.0, 50.0, 112.0];
const TRACE_ALPHA: f32 = 0.30;
const SAT_KEEP: f32 = 0.88;

/// Apply `look` in place. Returns what was done: `"none"`, `"grade+trace"` or `"grade only (no AOV)"`.
pub fn apply_look(rgba: &mut [u8], width: u32, height: u32, buffers: Option<&RenderBuffers>, look: Look) -> &'static str {
    if look == Look::Default {
        return "none";
    }
    let (w, h) = (width as usize, height as usize);
    let n = w * h;
    if rgba.len() < n * 4 {
        return "none";
    }
    let aov = buffers.filter(|b| {
        b.width as usize == w && b.height as usize == h && b.obj_id.len() == n && b.depth.len() == n && b.normal.len() == n
    });
    // contour strength between two pixels from the first-hit AOVs (object id change, depth step, normal crease)
    let pair = |b: &RenderBuffers, a: usize, c: usize| -> f32 {
        if b.obj_id[a] != b.obj_id[c] {
            return 1.0;
        }
        if b.obj_id[a] == 0 {
            return 0.0;
        }
        let (da, dc) = (b.depth[a], b.depth[c]);
        let mut s = 0.0f32;
        if da.is_finite() && dc.is_finite() {
            let rel = (da - dc).abs() / da.min(dc).max(1e-4);
            s = ((rel - 0.015) / 0.035).clamp(0.0, 1.0);
        }
        let (na, nc) = (b.normal[a], b.normal[c]);
        let d = na.x * nc.x + na.y * nc.y + na.z * nc.z;
        s.max(((0.85 - d) / 0.35).clamp(0.0, 1.0))
    };
    let shade_rows = |rows: &mut [u8], y0: usize| {
        for (ry, row) in rows.chunks_exact_mut(w * 4).enumerate() {
            let y = y0 + ry;
            for x in 0..w {
                let px = &mut row[x * 4..x * 4 + 3];
                let mut c = [px[0] as f32, px[1] as f32, px[2] as f32];
                let l = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
                let t = l * (1.0 / 255.0);
                let mid = 4.0 * t * (1.0 - t);
                for k in 0..3 {
                    c[k] = l + (c[k] - l) * SAT_KEEP;
                }
                c[0] -= 4.0 * mid;
                c[2] += 5.0 * mid;
                for k in 0..3 {
                    c[k] = LIFT[k] + c[k].clamp(0.0, 255.0) * (255.0 - LIFT[k]) * (1.0 / 255.0);
                }
                if let Some(b) = aov {
                    let i = y * w + x;
                    let mut e = 0.0f32;
                    if x + 1 < w { e = e.max(pair(b, i, i + 1)); }
                    if x > 0 { e = e.max(pair(b, i, i - 1)); }
                    if y + 1 < h { e = e.max(pair(b, i, i + w)); }
                    if y > 0 { e = e.max(pair(b, i, i - w)); }
                    let a = TRACE_ALPHA * e;
                    if a > 0.0 {
                        for k in 0..3 {
                            c[k] += (TRACE[k] - c[k]) * a;
                        }
                    }
                }
                for k in 0..3 {
                    px[k] = (c[k] + 0.5).clamp(0.0, 255.0) as u8;
                }
            }
        }
    };
    // row bands on scoped threads (pure function of the input pixel + read-only AOVs: deterministic)
    let threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4).clamp(1, 16);
    let band = h.div_ceil(threads).max(16);
    if h <= band {
        shade_rows(&mut rgba[..n * 4], 0);
    } else {
        std::thread::scope(|sc| {
            for (bi, rows) in rgba[..n * 4].chunks_mut(band * w * 4).enumerate() {
                let shade = &shade_rows;
                sc.spawn(move || shade(rows, bi * band));
            }
        });
    }
    if aov.is_some() {
        "grade+trace"
    } else {
        "grade only (no AOV)"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_noop_and_anime_lifts_black_keeps_white() {
        let mut px = vec![0u8, 0, 0, 255, 255, 255, 255, 255, 128, 128, 128, 255];
        let orig = px.clone();
        assert_eq!(apply_look(&mut px, 3, 1, None, Look::Default), "none");
        assert_eq!(px, orig);
        assert_eq!(apply_look(&mut px, 3, 1, None, Look::Anime), "grade only (no AOV)");
        assert_eq!(&px[0..3], &[12, 11, 22]);
        assert_eq!(&px[4..7], &[255, 255, 255]);
        assert!(px[10] > px[8], "mid grey turns cool (B > R): {:?}", &px[8..11]);
    }
}
