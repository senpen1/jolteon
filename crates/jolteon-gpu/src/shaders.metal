#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

constant float PI = 3.14159265359f;
constant float TAU = 6.28318530718f;
constant float INV_PI = 0.31830988618f;
constant uint INVALID_PRIM = 0xFFFFFFFFu;

struct Bvh4Node {
    float4 min_x; float4 max_x;
    float4 min_y; float4 max_y;
    float4 min_z; float4 max_z;
    uint4 child;
    uchar octant_perm[8];
    uchar _pad[8];
};

struct Tri4SoA {
    float4 v0x; float4 v0y; float4 v0z;
    float4 v1x; float4 v1y; float4 v1z;
    float4 v2x; float4 v2y; float4 v2z;
    uint4 prim_id;
};

constant uint MASK_OPAQUE_SHADOW = 0x01u;
constant uint MASK_OPAQUE_NOSHADOW = 0x02u;
constant uint MASK_ALPHA_SHADOW = 0x04u;
constant uint MASK_ALPHA_NOSHADOW = 0x08u;
constant uint MASK_TRANS_SHADOW = 0x10u;
constant uint MASK_TRANS_NOSHADOW = 0x20u;
constant uint MASK_ALL_VISIBLE = 0x3Fu;
constant uint MASK_ALL_SHADOW = 0x15u;

struct GpuVertex {
    float4 pos_u;
    uint4 attr;
};

struct GpuInstance {
    float4 xform_r0;
    float4 xform_r1;
    float4 xform_r2;
    float4 nrm_r0;
    float4 nrm_r1;
    float4 nrm_r2;
    uint4 meta;
};

struct GpuMaterial {
    float4 specular_color;
    uint4 shader_range;
    float4 base_color_metal;
    float4 spec_rough_ior_w;
    float4 trans_col_w;
    float4 fuzz_col_w;
    float4 emit_coat_fuzz_r;
    float4 uv_xform;
    int4 tex_ids_a;
    float4 tex_ids_b;
    float4 alpha_uv_rot; // opacity, alpha_cutoff, uv_rotation, dispersion
};

struct GpuTexDesc {
    uint offset;
    uint width;
    uint height;
    uint is_srgb;
};

constant float4 path_spectrum[] = { SPECTRAL_BANDS };

struct GpuLight {
    float4 profile;
    float4 pos_kind;
    float4 dir_power;
    float4 up_sx;
    float4 color_sy;
    float4 extra;
    float4 cdf_info;
};

struct GpuEnvHeader {
    float4 sh_l2[9];
    uint4 dims;
    uint4 mip_info;
    uint4 _pad;
};

struct GpuFrameParams {
    float4 path_clamp;
    float4 lens; // radius, focus distance, blade count, rotation
    float4 aperture_scale;
    float4 cam_pos_near;
    float4 cam_right_hw;
    float4 cam_up_hh;
    float4 cam_fwd_far;
    float4 shift_jit;
    uint4 dims_spp_bounces;
    uint4 flags_seed;
    uint4 opts;
    float4 prev_pos_taa;
    float4 prev_fwd_still;
    float4 prev_right_hw;
    float4 prev_up_hh;
};

struct GpuNeuralParams {
    uint4 dims;       // in_w, in_h, out_w, out_h
    float4 jit_flags; // jit_x, jit_y, reset_history (0/1), step_or_spp
};

struct SRControllerWeights {
    half4 W1[16][3];
    half4 B1[4];
    half4 W2[4][4];
    half4 B2;
};

struct KPCNWeights {
    half4 W1[24][4];
    half4 B1[6];
    half4 W2[12][6];
    half4 B2[3];
};

constant uint WORLD_HASH_MASK = 65535u;

inline uint world_hash_key(float3 pos, float3 n) {
    int3 q = int3(floor(pos * 8.5f + 0.5f));
    uint oct = (n.x >= 0.0f ? 1u : 0u) | (n.y >= 0.0f ? 2u : 0u) | (n.z >= 0.0f ? 4u : 0u);
    uint h = uint(q.x) * 73856093u ^ uint(q.y) * 19349663u ^ uint(q.z) * 83492791u ^ (oct * 2654435761u);
    h ^= (h >> 16u);
    h *= 0x7feb352du;
    h ^= (h >> 15u);
    return h & WORLD_HASH_MASK;
}

struct GpuPixelOut {
    float4 beauty_alpha;
    float4 albedo_rough;
    float4 normal_depth;
    float4 meta;
};

// ── PCG32 + Hash RNG + Owen-Scrambled ZSobol QMC ─────────────────────────────
inline uint pcg_next(thread uint& state) {
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

inline float rng_f32(thread uint& state) {
    return float(pcg_next(state) >> 8u) * (1.0f / 16777216.0f);
}

inline uint hash_u32(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

inline uint laine_karras_perm(uint x, uint seed) {
    x += seed;
    x ^= x * 0x6c50b47cu;
    x ^= x * 0xb82f1e52u;
    x ^= x * 0xc7afe638u;
    x ^= x * 0x8d22f6e6u;
    return x;
}

inline uint owen_scramble(uint x, uint seed) {
    return reverse_bits(laine_karras_perm(reverse_bits(x), seed));
}

inline uint part1by1(uint n) {
    n &= 0x0000ffffu;
    n = (n ^ (n << 8u)) & 0x00ff00ffu;
    n = (n ^ (n << 4u)) & 0x0f0f0f0fu;
    n = (n ^ (n << 2u)) & 0x33333333u;
    n = (n ^ (n << 1u)) & 0x55555555u;
    return n;
}

inline uint morton2d(uint x, uint y) {
    return part1by1(x) | (part1by1(y) << 1u);
}

inline uint sobol_second(uint index) {
    index ^= (index >> 1u) & 0x55555555u;
    index ^= (index >> 2u) & 0x33333333u;
    index ^= (index >> 4u) & 0x0f0f0f0fu;
    index ^= (index >> 8u) & 0x00ff00ffu;
    index ^= index >> 16u;
    return reverse_bits(index);
}

struct ZSobolState {
    uint morton_idx;
    uint dim;
    uint seed;
};

inline ZSobolState zsobol_init(uint px, uint py, uint sample_idx, uint log2_spp, uint seed) {
    ZSobolState zs;
    zs.morton_idx = (morton2d(px, py) << log2_spp) | sample_idx;
    zs.dim = 0u;
    zs.seed = seed;
    return zs;
}

inline float zsobol_next_1d(thread ZSobolState& zs) {
    uint d = zs.dim;
    zs.dim += 1u;
    uint s_idx = owen_scramble(zs.morton_idx, hash_u32(zs.seed ^ (d * 0x9e3779b9u)));
    uint scrambled = owen_scramble(reverse_bits(s_idx), hash_u32(zs.seed ^ ((d + 1u) * 0x85ebca6bu)));
    return float(scrambled >> 8u) * (1.0f / 16777216.0f);
}

inline float2 zsobol_next_2d(thread ZSobolState& zs) {
    uint d = zs.dim;
    zs.dim += 2u;
    uint pair_seed = hash_u32(zs.seed ^ (d * 0x9e3779b9u));
    uint idx = owen_scramble(zs.morton_idx, pair_seed);
    uint x = owen_scramble(reverse_bits(idx), hash_u32(pair_seed ^ 0x517cc1b7u));
    uint y = owen_scramble(sobol_second(idx), hash_u32(pair_seed ^ 0x6c62272eu));
    return float2(float(x >> 8u) * (1.0f / 16777216.0f), float(y >> 8u) * (1.0f / 16777216.0f));
}

inline float2 zsobol_lens_sample(thread ZSobolState& zs, bool has_aperture) {
    if (has_aperture) return zsobol_next_2d(zs);
    zs.dim += 2u;
    return float2(0.0f);
}

inline float3 decode_oct_u32(uint packed) {
    int ix = int(packed << 16u) >> 16;
    int iy = int(packed) >> 16;
    float x = clamp(float(ix) * (1.0f / 32767.0f), -1.0f, 1.0f);
    float y = clamp(float(iy) * (1.0f / 32767.0f), -1.0f, 1.0f);
    float z = 1.0f - abs(x) - abs(y);
    if (z < 0.0f) {
        float ox = (1.0f - abs(y)) * (x >= 0.0f ? 1.0f : -1.0f);
        float oy = (1.0f - abs(x)) * (y >= 0.0f ? 1.0f : -1.0f);
        x = ox;
        y = oy;
    }
    return normalize(float3(x, y, z));
}

inline float3 inst_xform_dir(GpuInstance inst, float3 v) {
    return float3(dot(inst.xform_r0.xyz, v), dot(inst.xform_r1.xyz, v), dot(inst.xform_r2.xyz, v));
}

inline float3 inst_xform_normal(GpuInstance inst, float3 n) {
    return float3(dot(inst.nrm_r0.xyz, n), dot(inst.nrm_r1.xyz, n), dot(inst.nrm_r2.xyz, n));
}

inline uint resolve_mat_idx(GpuInstance inst, uint prim_id, device const uint* tri_mats) {
    if ((inst.meta.y & 16u) != 0u) {
        uint tri_off = as_type<uint>(inst.nrm_r1.w);
        return tri_mats[tri_off + prim_id] & 0xFFFFu;
    }
    uint ov = as_type<uint>(inst.nrm_r2.w);
    if (ov != 0xFFFFFFFFu) return ov;
    uint tri_off = as_type<uint>(inst.nrm_r1.w);
    return tri_mats[tri_off + prim_id];
}

inline float luma(float3 c) {
    return dot(c, float3(0.2126f, 0.7152f, 0.0722f));
}

inline float3 clamp_path(float3 c, uint bounce, float4 settings) {
    float max_l = bounce == 0u ? settings.x : settings.y;
    if (max_l <= 0.0f) return c;
    float l = settings.z > 0.0f ? dot(abs(c), float3(1.0f/3.0f)) : luma(c);
    return (l > max_l && l > 1e-6f) ? (c * (max_l / l)) : c;
}

inline float srgb_to_lin(float c) {
    return (c <= 0.04045f) ? (c * (1.0f / 12.92f)) : (c * (c * (c * 0.305306011f + 0.682171111f) + 0.012522878f));
}

inline float4 fetch_texel(
    uint base,
    uint w,
    uint x,
    uint y,
    uint is_srgb,
    device const uchar* pixels
) {
    uint o = base + (y * w + x) * 4u;
    float4 c = float4(pixels[o], pixels[o + 1u], pixels[o + 2u], pixels[o + 3u]) * (1.0f / 255.0f);
    if (is_srgb != 0u) {
        c.x = srgb_to_lin(c.x);
        c.y = srgb_to_lin(c.y);
        c.z = srgb_to_lin(c.z);
    }
    return c;
}

inline float4 sample_tex_bilinear(
    int tex_id,
    float2 uv,
    device const GpuTexDesc* descs,
    device const uchar* pixels
) {
    if (tex_id < 0) return float4(1.0f);
    GpuTexDesc d = descs[tex_id];
    if (d.width == 0u || d.height == 0u) return float4(1.0f);
    uint is_srgb = d.is_srgb & 1u;
    uint w = d.width, h = d.height;
    uint base = d.offset;
    float u = uv.x - floor(uv.x);
    float v = uv.y - floor(uv.y);
    float fx = u * float(w) - 0.5f;
    float fy = v * float(h) - 0.5f;
    int x0 = int(floor(fx));
    int y0 = int(floor(fy));
    float tx = fx - float(x0);
    float ty = fy - float(y0);
    uint ix0 = uint(((x0 % int(w)) + int(w)) % int(w));
    uint iy0 = uint(((y0 % int(h)) + int(h)) % int(h));
    uint ix1 = (ix0 + 1u) % w;
    uint iy1 = (iy0 + 1u) % h;

    float4 c00 = fetch_texel(base, w, ix0, iy0, is_srgb, pixels);
    float4 c10 = fetch_texel(base, w, ix1, iy0, is_srgb, pixels);
    float4 c01 = fetch_texel(base, w, ix0, iy1, is_srgb, pixels);
    float4 c11 = fetch_texel(base, w, ix1, iy1, is_srgb, pixels);
    return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

inline float4 sample_tex_nearest(
    int tex_id,
    float2 uv,
    device const GpuTexDesc* descs,
    device const uchar* pixels
) {
    if (tex_id < 0) return float4(1.0f);
    GpuTexDesc d = descs[tex_id];
    if (d.width == 0u || d.height == 0u) return float4(1.0f);
    float u = uv.x - floor(uv.x);
    float v = uv.y - floor(uv.y);
    uint ix = min(uint(u * float(d.width)), d.width - 1u);
    uint iy = min(uint(v * float(d.height)), d.height - 1u);
    return fetch_texel(d.offset, d.width, ix, iy, d.is_srgb & 1u, pixels);
}

// ── Metal 3 Native 2-Level Hardware BVH Intersector (`MTLInstanceAccelerationStructure`) ──
struct HitInfo {
    float t;
    float u;
    float v;
    uint inst_id;
    uint prim_id;
};

inline float2 apply_uv_xform(float2 uv, float4 xform, float rot) {
    float u = uv.x * xform.z;
    float v = uv.y * xform.w;
    if (abs(rot) > 1e-6f) {
        float s = sin(rot), c = cos(rot);
        return float2(u * c - v * s + xform.x, u * s + v * c + xform.y);
    }
    return float2(u + xform.x, v + xform.y);
}

inline bool tri_passes_alpha_mask(
    uint inst_id,
    uint prim_id,
    float2 bary,
    device const GpuVertex* verts,
    device const uint* tri_indices,
    device const uint* tri_mats,
    device const GpuInstance* instances,
    device const GpuMaterial* mats,
    device const GpuTexDesc* tex_descs,
    device const uchar* tex_pixels
) {
    GpuInstance inst = instances[inst_id];
    if ((inst.meta.y & 4u) == 0u) return true;
    uint mat_idx = resolve_mat_idx(inst, prim_id, tri_mats);
    GpuMaterial m = mats[mat_idx];
    uint flags = as_type<uint>(m.tex_ids_b.w);
    if ((flags & 1024u) == 0u) return true; // LOBE_ALPHA_MASK = 1 << 10
    uint vert_off = as_type<uint>(inst.nrm_r0.w);
    uint tri_off = as_type<uint>(inst.nrm_r1.w);
    uint idx_base = (tri_off + prim_id) * 3u;
    GpuVertex v0 = verts[vert_off + tri_indices[idx_base]];
    GpuVertex v1 = verts[vert_off + tri_indices[idx_base + 1u]];
    GpuVertex v2 = verts[vert_off + tri_indices[idx_base + 2u]];
    float wb = max(1.0f - bary.x - bary.y, 0.0f);
    float2 uv0 = float2(v0.pos_u.w, as_type<float>(v0.attr.y));
    float2 uv1 = float2(v1.pos_u.w, as_type<float>(v1.attr.y));
    float2 uv2 = float2(v2.pos_u.w, as_type<float>(v2.attr.y));
    float2 uv = apply_uv_xform(uv0 * wb + uv1 * bary.x + uv2 * bary.y, m.uv_xform, m.alpha_uv_rot.z);
    float alpha = m.alpha_uv_rot.x;
    if (m.tex_ids_a.x >= 0) {
        alpha *= sample_tex_bilinear(m.tex_ids_a.x, uv, tex_descs, tex_pixels).w;
    }
    return alpha >= m.alpha_uv_rot.y;
}

inline bool hw_closest(
    instance_acceleration_structure accel,
    bool has_alpha_mask,
    device const GpuVertex* verts,
    device const uint* tri_indices,
    device const uint* tri_mats,
    device const GpuInstance* instances,
    device const GpuMaterial* mats,
    device const GpuTexDesc* tex_descs,
    device const uchar* tex_pixels,
    float3 o,
    float3 d,
    float t_min,
    float t_max,
    thread HitInfo& best,
    bool shadow_ray = false,
    uint ray_mask = MASK_ALL_VISIBLE
) {
    ray r;
    r.origin = o;
    r.direction = d;
    r.min_distance = t_min;
    r.max_distance = t_max;

    uint mask = shadow_ray ? (ray_mask & MASK_ALL_SHADOW) : ray_mask;
    intersector<triangle_data, instancing> inter;
    inter.assume_geometry_type(geometry_type::triangle);
    inter.force_opacity(forced_opacity::opaque);

    int steps = has_alpha_mask ? 8 : 1;
    for (int s = 0; s < steps; ++s) {
        auto res = inter.intersect(r, accel, mask);
        if (res.type != intersection_type::triangle) {
            best.inst_id = INVALID_PRIM;
            best.prim_id = INVALID_PRIM;
            return false;
        }
        if (!has_alpha_mask || tri_passes_alpha_mask(res.instance_id, res.primitive_id, res.triangle_barycentric_coord, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels)) {
            best.t = res.distance;
            best.u = res.triangle_barycentric_coord.x;
            best.v = res.triangle_barycentric_coord.y;
            best.inst_id = res.instance_id;
            best.prim_id = res.primitive_id;
            return true;
        }
        r.min_distance = res.distance + 1e-4f;
        if (r.min_distance >= r.max_distance) break;
    }
    best.inst_id = INVALID_PRIM;
    best.prim_id = INVALID_PRIM;
    return false;
}

inline bool hw_occluded(
    instance_acceleration_structure accel,
    bool has_alpha_mask,
    device const GpuVertex* verts,
    device const uint* tri_indices,
    device const uint* tri_mats,
    device const GpuInstance* instances,
    device const GpuMaterial* mats,
    device const GpuTexDesc* tex_descs,
    device const uchar* tex_pixels,
    float3 o,
    float3 d,
    float t_min,
    float t_max,
    uint ray_mask = MASK_ALL_SHADOW
) {
    ray r;
    r.origin = o;
    r.direction = d;
    r.min_distance = t_min;
    r.max_distance = t_max;

    intersector<triangle_data, instancing> inter;
    inter.assume_geometry_type(geometry_type::triangle);
    inter.force_opacity(forced_opacity::opaque);
    if (!has_alpha_mask) {
        inter.accept_any_intersection(true);
        return inter.intersect(r, accel, ray_mask).type != intersection_type::none;
    }
    // Two-stage mask-aware reject: solid blockers terminate on first hit without looping over opaque geometry.
    uint solid_mask = ray_mask & (MASK_OPAQUE_SHADOW | MASK_TRANS_SHADOW);
    if (solid_mask != 0u) {
        inter.accept_any_intersection(true);
        if (inter.intersect(r, accel, solid_mask).type != intersection_type::none) {
            return true;
        }
    }
    uint alpha_mask = ray_mask & MASK_ALPHA_SHADOW;
    if (alpha_mask == 0u) return false;
    inter.accept_any_intersection(false);
    for (int s = 0; s < 8; ++s) {
        auto res = inter.intersect(r, accel, alpha_mask);
        if (res.type != intersection_type::triangle) return false;
        if (tri_passes_alpha_mask(res.instance_id, res.primitive_id, res.triangle_barycentric_coord, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels)) {
            return true;
        }
        r.min_distance = res.distance + 1e-4f;
        if (r.min_distance >= r.max_distance) return false;
    }
    return false;
}

// ── Environment Evaluation & 2D CDF Importance Sampling ──────────────────────
inline float3 eval_env_dir(
    float3 dir,
    device const GpuEnvHeader& eh,
    device const float4* env_pix
) {
    uint w = eh.dims.x, h = eh.dims.y;
    if (w == 0u || h == 0u) return float3(0.18f);
    float rot = as_type<float>(eh.dims.w);
    float phi = atan2(dir.y, dir.x) + rot;
    float u = phi * (1.0f / TAU);
    u -= floor(u);
    float v = acos(clamp(dir.z, -1.0f, 1.0f)) * INV_PI;
    float fx = u * float(w) - 0.5f;
    float fy = v * float(h) - 0.5f;
    int x0 = int(floor(fx));
    int y0 = clamp(int(floor(fy)), 0, int(h) - 1);
    int y1 = min(y0 + 1, int(h) - 1);
    uint ix0 = uint(((x0 % int(w)) + int(w)) % int(w));
    uint ix1 = (ix0 + 1u) % w;
    float tx = fx - float(x0);
    float ty = clamp(fy - float(y0), 0.0f, 1.0f);
    float3 c0 = mix(env_pix[uint(y0) * w + ix0].xyz, env_pix[uint(y0) * w + ix1].xyz, tx);
    float3 c1 = mix(env_pix[uint(y1) * w + ix0].xyz, env_pix[uint(y1) * w + ix1].xyz, tx);
    return mix(c0, c1, ty);
}

inline float3 eval_env_sh(float3 n, device const GpuEnvHeader& eh) {
    float x = n.x, y = n.y, z = n.z;
    const float c0 = PI;
    const float c1 = (2.0f * PI) / 3.0f;
    const float c2 = PI * 0.25f;
    float3 c = eh.sh_l2[0].xyz * (0.282095f * c0)
        + eh.sh_l2[1].xyz * (0.488603f * y * c1)
        + eh.sh_l2[2].xyz * (0.488603f * z * c1)
        + eh.sh_l2[3].xyz * (0.488603f * x * c1)
        + eh.sh_l2[4].xyz * (1.092548f * x * y * c2)
        + eh.sh_l2[5].xyz * (1.092548f * y * z * c2)
        + eh.sh_l2[6].xyz * (0.315392f * (3.0f * z * z - 1.0f) * c2)
        + eh.sh_l2[7].xyz * (1.092548f * x * z * c2)
        + eh.sh_l2[8].xyz * (0.546274f * (x * x - y * y) * c2);
    return max(c, float3(0.0f));
}

inline float env_pdf_dir(float3 dir, device const GpuEnvHeader& eh, device const float4* env_pix) {
    float tw = as_type<float>(eh.dims.z);
    if (tw <= 1e-6f) return 1.0f / (4.0f * PI);
    uint w = eh.dims.x, h = eh.dims.y;
    float rot = as_type<float>(eh.dims.w);
    float phi = atan2(dir.y, dir.x) + rot;
    float u = phi * (1.0f / TAU);
    u -= floor(u);
    float theta = acos(clamp(dir.z, -1.0f, 1.0f));
    float sin_t = max(sin(theta), 1e-4f);
    uint x = min(uint(u * float(w)), w - 1u);
    uint y = min(uint((theta * INV_PI) * float(h)), h - 1u);
    float lum = max(luma(env_pix[y * w + x].xyz), 1e-5f);
    return (lum * float(w * h)) / (tw * 2.0f * PI * PI * sin_t);
}

inline void sample_env(
    float2 u_rand,
    device const GpuEnvHeader& eh,
    device const float4* env_pix,
    device const float* row_cdf,
    device const float* cond_cdf,
    thread float3& out_dir,
    thread float3& out_rad,
    thread float& out_pdf
) {
    uint w = eh.dims.x, h = eh.dims.y;
    // Binary search row CDF
    uint lo = 0u, hi = h - 1u;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        if (row_cdf[mid] < u_rand.y) lo = mid + 1u; else hi = mid;
    }
    uint y = lo;
    // Binary search conditional CDF
    uint row_off = y * w;
    lo = 0u; hi = w - 1u;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        if (cond_cdf[row_off + mid] < u_rand.x) lo = mid + 1u; else hi = mid;
    }
    uint x = lo;
    float rot = as_type<float>(eh.dims.w);
    float u = (float(x) + 0.5f) / float(w);
    float v = (float(y) + 0.5f) / float(h);
    float theta = v * PI;
    float phi = u * TAU - rot;
    float sin_t = max(sin(theta), 1e-4f);
    out_dir = float3(sin_t * cos(phi), sin_t * sin(phi), cos(theta));
    out_rad = env_pix[row_off + x].xyz;
    float tw = max(as_type<float>(eh.dims.z), 1e-6f);
    float lum = max(luma(out_rad), 1e-5f);
    out_pdf = max((lum * float(w * h)) / (tw * 2.0f * PI * PI * sin_t), 1e-5f);
}

// ── OpenPBR Surface Resolution & BSDF ────────────────────────────────────────
struct Surface {
    float3 specular_color;
    float3 pos;
    float3 geom_n;
    float3 n;
    float3 base_color;
    float roughness;
    float metalness;
    float ior;
    float spec_w;
    float coat_w;
    float coat_r;
    float trans_w;
    float dispersion;
    float transmission_depth;
    float3 trans_col;
    uint material_flags;
    float fuzz_r;
    float fuzz_w;
    float3 fuzz_col;
    float3 emission;
    float baked_ao;
    uint obj_id;
    bool shadow_catcher;
    bool front;
};

inline void make_onb(float3 n, thread float3& t, thread float3& b) {
    float3 up = abs(n.z) < 0.999f ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
    t = normalize(cross(up, n));
    b = cross(n, t);
}

inline float lattice_value(uint3 point) {
    uint3 p = point & 255u;
    uint h = p.x | (p.y << 8u) | (p.z << 16u);
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    return float((h ^ (h >> 16u)) >> 8u) / 16777216.0f;
}

inline float value_noise(float3 p) {
    float3 cell = floor(p);
    uint3 origin = uint3(cell - floor(cell / 256.0f) * 256.0f);
    float3 t = fract(p);
    t = t * t * (3.0f - 2.0f * t);
    float rows[4];
    for (uint i = 0; i < 4; ++i) {
        uint3 v = origin + uint3(0, i & 1u, i >> 1u);
        rows[i] = mix(lattice_value(v), lattice_value(v + uint3(1, 0, 0)), t.x);
    }
    return mix(mix(rows[0], rows[1], t.y), mix(rows[2], rows[3], t.y), t.z);
}

inline void shade_program(thread Surface& sp, float2 uv, device const uint4* program, uint offset, uint count) {
    float3 reg[SVM_LIMIT];
    for (uint pc = 0; pc < min(count, uint(SVM_LIMIT)); ++pc) {
        uint4 inst = program[offset + pc];
        float3 a = inst.y < pc ? reg[inst.y] : float3(0.0f);
        float3 b = inst.z < pc ? reg[inst.z] : float3(0.0f);
        float3 c = inst.w < pc ? reg[inst.w] : float3(0.0f);
        float3 v = float3(0.0f);
        switch (inst.x) {
            case SVM_CONSTANT: v = as_type<float>(inst.y); break;
            case SVM_POSITION: v = sp.pos; break;
            case SVM_NORMAL: v = sp.n; break;
            case SVM_UV: v = float3(uv, 0.0f); break;
            case SVM_BASE: v = sp.base_color; break;
            case SVM_ROUGH: v = sp.roughness; break;
            case SVM_METALLIC: v = sp.metalness; break;
            case SVM_EMISSION: v = sp.emission; break;
            case SVM_TRANS_COLOR: v = sp.trans_col; break;
            case SVM_SET_TRANS_COLOR: sp.trans_col = saturate(a); v = sp.trans_col; break;
            case SVM_IOR: v = sp.ior; break;
            case SVM_DISPERSION: v = sp.dispersion; break;
            case SVM_COAT: v = sp.coat_w; break;
            case SVM_SET_IOR: sp.ior = clamp(a.x, 1.01f, 3.0f); v = sp.ior; break;
            case SVM_SET_DISPERSION: sp.dispersion = max(a.x, 0.0f); v = sp.dispersion; break;
            case SVM_SET_COAT: sp.coat_w = saturate(a.x); v = sp.coat_w; break;
            case SVM_ADD: v = a + b; break;
            case SVM_SUB: v = a - b; break;
            case SVM_MUL: v = a * b; break;
            case SVM_DIV: v = all(b != 0.0f) ? a / b : float3(0.0f); break;
            case SVM_NEG: v = -a; break;
            case SVM_SIN: v = sin(a); break;
            case SVM_COS: v = cos(a); break;
            case SVM_ABS: v = abs(a); break;
            case SVM_FLOOR: v = floor(a); break;
            case SVM_FRACT: v = fract(a); break;
            case SVM_MIN: v = min(a, b); break;
            case SVM_MAX: v = max(a, b); break;
            case SVM_MIX: v = mix(a, b, c); break;
            case SVM_RGB: v = float3(a.x, b.x, c.x); break;
            case SVM_DOT: v = dot(a, b); break;
            case SVM_LENGTH: v = length(a); break;
            case SVM_X: v = a.x; break;
            case SVM_Y: v = a.y; break;
            case SVM_Z: v = a.z; break;
            case SVM_NOISE: v = value_noise(a); break;
            case SVM_SET_BASE: sp.base_color = saturate(a); v = sp.base_color; break;
            case SVM_SET_ROUGH: sp.roughness = clamp(a.x, 0.015f, 1.0f); v = sp.roughness; break;
            case SVM_SET_METALLIC: sp.metalness = saturate(a.x); v = sp.metalness; break;
            case SVM_SET_EMISSION: sp.emission = max(a, 0.0f); v = sp.emission; break;
        }
        reg[pc] = all(isfinite(v)) ? v : float3(0.0f);
    }
}

inline Surface resolve_surface(
    HitInfo hit,
    float3 ray_o,
    float3 ray_d,
    device const GpuVertex* verts,
    device const uint* tri_indices,
    device const uint* tri_mats,
    device const GpuInstance* instances,
    device const GpuMaterial* mats,
    device const GpuTexDesc* tex_descs,
    device const uchar* tex_pixels,
    device const uint4* shader_ops,
    uint bounce = 0u
) {
    GpuInstance inst = instances[hit.inst_id];
    uint vert_off = as_type<uint>(inst.nrm_r0.w);
    uint tri_off = as_type<uint>(inst.nrm_r1.w);
    uint idx_base = (tri_off + hit.prim_id) * 3u;
    GpuVertex v0 = verts[vert_off + tri_indices[idx_base]];
    GpuVertex v1 = verts[vert_off + tri_indices[idx_base + 1u]];
    GpuVertex v2 = verts[vert_off + tri_indices[idx_base + 2u]];

    float wb = max(1.0f - hit.u - hit.v, 0.0f);
    float3 pos = ray_o + ray_d * hit.t;
    bool is_static = (inst.meta.y & 16u) != 0u;
    float3 de1 = v1.pos_u.xyz - v0.pos_u.xyz;
    float3 de2 = v2.pos_u.xyz - v0.pos_u.xyz;
    float3 e1 = is_static ? de1 : inst_xform_dir(inst, de1);
    float3 e2 = is_static ? de2 : inst_xform_dir(inst, de2);
    float l1 = length(e1), l2 = length(e2);
    float3 gc = (l1 > 1e-18f && l2 > 1e-18f) ? cross(e1 / l1, e2 / l2) : float3(0.0f);
    float gl = length(gc);
    float3 gn = (gl > 1e-7f) ? (gc / gl) : float3(0.0f, 0.0f, 1.0f);
    bool front = dot(ray_d, gn) <= 0.0f;
    if (!front) gn = -gn;

    float3 n = gn;
    if ((inst.meta.y & 1u) != 0u) {
        float3 n0 = decode_oct_u32(v0.attr.x);
        float3 n1 = decode_oct_u32(v1.attr.x);
        float3 n2 = decode_oct_u32(v2.attr.x);
        float3 n_loc = n0 * wb + n1 * hit.u + n2 * hit.v;
        float3 n_w = is_static ? n_loc : inst_xform_normal(inst, n_loc);
        float nl = length(n_w);
        if (nl > 1e-6f) {
            n = n_w / nl;
            if (!front) n = -n;
        }
    }
    float2 uv0 = float2(v0.pos_u.w, as_type<float>(v0.attr.y));
    float2 uv1 = float2(v1.pos_u.w, as_type<float>(v1.attr.y));
    float2 uv2 = float2(v2.pos_u.w, as_type<float>(v2.attr.y));
    float2 uv = uv0 * wb + uv1 * hit.u + uv2 * hit.v;

    uint mat_idx;
    uint packed_oid;
    if (is_static) {
        uint pm = tri_mats[tri_off + hit.prim_id];
        mat_idx = pm & 0xFFFFu;
        packed_oid = instances[pm >> 16u].meta.x;
    } else {
        mat_idx = resolve_mat_idx(inst, hit.prim_id, tri_mats);
        packed_oid = inst.meta.x;
    }
    GpuMaterial m = mats[mat_idx];
    uv = apply_uv_xform(uv, m.uv_xform, m.alpha_uv_rot.z);

    Surface sp;
    sp.specular_color = m.specular_color.xyz;
    sp.pos = pos;
    sp.geom_n = gn;
    sp.n = n;
    sp.base_color = m.base_color_metal.xyz;
    sp.metalness = m.base_color_metal.w;
    sp.roughness = m.spec_rough_ior_w.x;
    sp.ior = m.spec_rough_ior_w.y;
    sp.spec_w = m.spec_rough_ior_w.z;
    sp.coat_w = m.spec_rough_ior_w.w;
    sp.coat_r = m.emit_coat_fuzz_r.w;
    sp.trans_col = m.trans_col_w.xyz;
    sp.trans_w = m.trans_col_w.w;
    sp.dispersion = m.alpha_uv_rot.w;
    sp.transmission_depth = as_type<float>(m.shader_range.z);
    sp.fuzz_col = m.fuzz_col_w.xyz;
    sp.fuzz_w = m.fuzz_col_w.w;
    sp.fuzz_r = max(0.05f, as_type<float>(m.shader_range.w));
    sp.material_flags = as_type<uint>(m.tex_ids_b.w);
    sp.emission = m.emit_coat_fuzz_r.xyz;
    sp.baked_ao = 1.0f;
    sp.obj_id = packed_oid & 0x3FFFFFFFu;
    sp.shadow_catcher = (packed_oid & 0x80000000u) != 0u;
    sp.front = front;

    bool fast_tex = (bounce >= 2u);
    if (m.tex_ids_a.x >= 0) {
        float4 bc = fast_tex
            ? sample_tex_nearest(m.tex_ids_a.x, uv, tex_descs, tex_pixels)
            : sample_tex_bilinear(m.tex_ids_a.x, uv, tex_descs, tex_pixels);
        sp.base_color *= bc.xyz;
    }
    if (m.tex_ids_a.y >= 0) {
        float4 mr = fast_tex
            ? sample_tex_nearest(m.tex_ids_a.y, uv, tex_descs, tex_pixels)
            : sample_tex_bilinear(m.tex_ids_a.y, uv, tex_descs, tex_pixels);
        sp.roughness = clamp(sp.roughness * mr.y, 0.02f, 1.0f);
        sp.metalness = clamp(sp.metalness * mr.z, 0.0f, 1.0f);
    }
    if (bounce == 0u && m.tex_ids_a.w >= 0) {
        float occ = sample_tex_bilinear(m.tex_ids_a.w, uv, tex_descs, tex_pixels).x;
        sp.baked_ao = mix(1.0f, occ, m.tex_ids_b.z);
    }
    int em_id = int(as_type<uint>(m.tex_ids_b.x));
    if (em_id >= 0) {
        float4 em = fast_tex
            ? sample_tex_nearest(em_id, uv, tex_descs, tex_pixels)
            : sample_tex_bilinear(em_id, uv, tex_descs, tex_pixels);
        sp.emission *= em.xyz;
    }
    if (m.tex_ids_a.z >= 0 && (bounce == 0u || (bounce == 1u && sp.roughness < 0.35f))) {
        float3 tan_w = float3(1.0f, 0.0f, 0.0f);
        float t_sign = 1.0f;
        if ((inst.meta.y & 2u) != 0u) {
            float3 t0 = decode_oct_u32(v0.attr.z);
            float3 t1 = decode_oct_u32(v1.attr.z);
            float3 t2 = decode_oct_u32(v2.attr.z);
            float3 t_loc = t0 * wb + t1 * hit.u + t2 * hit.v;
            tan_w = is_static ? t_loc : inst_xform_dir(inst, t_loc);
            t_sign = (v0.attr.w != 0u) ? -1.0f : 1.0f;
        }
        float twl = length(tan_w);
        if (twl > 1e-12f) {
            tan_w /= twl;
            float3 t_orth = tan_w - n * dot(tan_w, n);
            float tl = length(t_orth);
            if (tl > 1e-4f) {
                float3 T = t_orth / tl;
                float3 B = cross(n, T) * t_sign;
                float3 nm = sample_tex_bilinear(m.tex_ids_a.z, uv, tex_descs, tex_pixels).xyz * 2.0f - 1.0f;
                nm.xy *= m.tex_ids_b.y;
                sp.n = normalize(T * nm.x + B * nm.y + n * max(nm.z, 0.05f));
            }
        }
    }
    if (m.shader_range.y > 0u) shade_program(sp, uv, shader_ops, m.shader_range.x, m.shader_range.y);
    if (as_type<uint>(m.tex_ids_b.w) & 4u) sp.dispersion = 0.0f; // thin-walled surface
    // Clamp shading normal facing view to avoid dark grazing rims on decimated/normal-mapped meshes
    float3 wo = normalize(-ray_d);
    float ndv = dot(sp.n, wo);
    if (ndv < 0.02f) {
        sp.n = normalize(sp.n + wo * (0.04f - ndv));
    }
    return sp;
}

inline float fresnel_schlick_s(float cos_t, float f0) {
    float om = clamp(1.0f - cos_t, 0.0f, 1.0f);
    float om2 = om * om;
    return f0 + (1.0f - f0) * (om2 * om2 * om);
}

inline void eval_bsdf_pbr_split(Surface sp, float3 wo, float3 wi, thread float3& out_diff, thread float3& out_spec) {
    float ndl = dot(sp.n, wi);
    float ndv = max(dot(sp.n, wo), 0.01f);
    if (ndl <= 0.0f) { out_diff = float3(0.0f); out_spec = float3(0.0f); return; }
    float3 h = normalize(wo + wi);
    float ndh = max(dot(sp.n, h), 0.0f);
    float voh = clamp(dot(wo, h), 0.0f, 1.0f);

    float a = max(sp.roughness * sp.roughness, 0.004f);
    float a2 = a * a;
    float d_den = ndh * ndh * (a2 - 1.0f) + 1.0f;
    float D = a2 / max(PI * d_den * d_den, 1e-7f);
    float vis = 0.5f / max(ndl * (ndv * (1.0f - a) + a) + ndv * (ndl * (1.0f - a) + a), 1e-5f);
    float f0_d = pow((sp.ior - 1.0f) / (sp.ior + 1.0f), 2.0f);
    float om = 1.0f - voh;
    float om5 = om * om * om * om * om;
    float3 metal_f = (sp.material_flags & (1u << 13)) ? sp.base_color : mix(sp.base_color, float3(1.0f), om5);
    float3 F = mix(float3(sp.spec_w * mix(f0_d, 1.0f, om5)), metal_f, sp.metalness);
    if (sp.material_flags & (1u << 15)) {
        out_diff = sp.base_color * ((1.0f - sp.metalness) * INV_PI);
        out_spec = sp.specular_color * (sp.metalness * D * vis);
        return;
    }
    float3 spec = F * (D * vis);

    float3 coat = float3(0.0f);
    float coat_atten = 1.0f;
    if (sp.coat_w > 1e-3f) {
        float ca = max(sp.coat_r * sp.coat_r, 0.004f);
        float ca2 = ca * ca;
        float cd = ndh * ndh * (ca2 - 1.0f) + 1.0f;
        float Dc = ca2 / max(PI * cd * cd, 1e-7f);
        float Fc = 0.04f + 0.96f * om5;
        coat = float3(sp.coat_w * Fc * Dc * vis);
        coat_atten = 1.0f - sp.coat_w * Fc;
    }

    float3 sheen = float3(0.0f);
    if (sp.fuzz_w > 1e-3f && (sp.material_flags & (1u << 14))) {
        float sin2 = max(1.0f - ndh * ndh, 1e-6f);
        float sigma2 = sp.fuzz_r * sp.fuzz_r;
        float velvet_d = exp(-ndh * ndh / (sin2 * sigma2)) / (PI * sigma2 * sin2 * sin2);
        float velvet_g = min(1.0f, 2.0f * ndh * min(ndl, ndv) / max(voh, 1e-5f));
        sheen = sp.fuzz_col * (sp.fuzz_w * velvet_d * velvet_g / max(4.0f * ndl * ndv, 1e-6f));
    } else if (sp.fuzz_w > 1e-3f) {
        float rim = (1.0f - ndv) * (1.0f - ndv);
        sheen = sp.fuzz_col * (sp.fuzz_w * (0.30f + 0.70f * rim) * INV_PI * 0.85f);
    }

    float3 kd = (1.0f - F) * (1.0f - sp.metalness) * (1.0f - sp.trans_w);
    float3 diff = sp.base_color * (kd * INV_PI);
    out_diff = diff * coat_atten + sheen;
    out_spec = spec * coat_atten + coat;
}

inline float3 eval_bsdf_pbr(Surface sp, float3 wo, float3 wi) {
    float3 d, s;
    eval_bsdf_pbr_split(sp, wo, wi, d, s);
    return d + s;
}

inline float specular_pick_probability(Surface sp) {
    if (sp.coat_w == 0.0f && sp.spec_w == 0.0f && sp.metalness == 0.0f) return 0.0f;
    if (sp.material_flags & (1u << 15)) return sp.metalness;
    return clamp(mix(0.25f, 0.92f, sp.metalness + (1.0f - sp.roughness) * 0.35f), 0.1f, 0.95f);
}

inline float eval_bsdf_pdf_pbr(Surface sp, float3 wo, float3 wi) {
    float ndl = dot(sp.n, wi);
    if (ndl <= 0.0f) return 0.0f;
    float3 h = normalize(wo + wi);
    float ndh = max(dot(sp.n, h), 0.0f);
    float voh = max(dot(wo, h), 1e-4f);
    float a = max(sp.roughness * sp.roughness, 0.004f);
    float a2 = a * a;
    float d_den = ndh * ndh * (a2 - 1.0f) + 1.0f;
    float D = a2 / max(PI * d_den * d_den, 1e-7f);
    float p_trans = sp.trans_w * (1.0f - sp.metalness);
    float p_refl = max(1.0f - p_trans, 1e-4f);
    float p_spec = specular_pick_probability(sp);
    float pdf_diff = ndl * INV_PI;
    float pdf_spec = (D * ndh) / max(4.0f * voh, 1e-5f);
    return p_refl * (p_spec * pdf_spec + (1.0f - p_spec) * pdf_diff);
}

inline float power_heuristic(float a, float b) {
    float a2 = a * a;
    return a2 / max(a2 + b * b, 1e-8f);
}

inline float3 generate_primary_dir(uint2 gid, thread const GpuFrameParams& fp, float2 u_pix, thread float3& out_o) {
    float w = float(fp.dims_spp_bounces.x);
    float h = float(fp.dims_spp_bounces.y);
    float sx = (float(gid.x) + u_pix.x - fp.shift_jit.z) / w;
    float sy = (float(gid.y) + u_pix.y - fp.shift_jit.w) / h;
    float ndc_x = 2.0f * sx - 1.0f + 2.0f * fp.shift_jit.x;
    float ndc_y = 1.0f - 2.0f * sy + 2.0f * fp.shift_jit.y;
    if (fp.opts.z != 0u) {
        float ortho_s = as_type<float>(fp.opts.w);
        float hw = ortho_s * 0.5f;
        float hh = hw * (h / max(w, 1.0f));
        out_o = fp.cam_pos_near.xyz + fp.cam_right_hw.xyz * (ndc_x * hw) + fp.cam_up_hh.xyz * (ndc_y * hh);
        return fp.cam_fwd_far.xyz;
    }
    out_o = fp.cam_pos_near.xyz;
    return normalize(fp.cam_fwd_far.xyz + fp.cam_right_hw.xyz * (ndc_x * fp.cam_right_hw.w) + fp.cam_up_hh.xyz * (ndc_y * fp.cam_up_hh.w));
}

inline float dispersed_ior(float ior, float dispersion, uint channel) {
    return max(1.0f, ior + (float(channel) - 1.0f) * (ior - 1.0f) * 0.025f * dispersion);
}

inline void sample_lens(thread const GpuFrameParams& fp, float2 sample_xy,
                        thread float3& origin, thread float3& dir) {
    float2 disk;
    if (fp.lens.z >= 3.0f) {
        float sector = sample_xy.x * fp.lens.z;
        float step = TAU / fp.lens.z;
        float angle = fp.lens.w + (floor(sector) - 0.5f) * step;
        float2 left = float2(cos(angle), sin(angle));
        float2 right = float2(cos(angle + step), sin(angle + step));
        disk = sqrt(fract(sector)) * mix(left, right, sample_xy.y);
    } else {
        float2 s = 2.0f * sample_xy - 1.0f;
        if (all(s == 0.0f)) return;
        bool horizontal = abs(s.x) > abs(s.y);
        float angle = horizontal ? (PI * 0.25f) * (s.y / s.x)
                                 : PI * 0.5f - (PI * 0.25f) * (s.x / s.y);
        disk = (horizontal ? s.x : s.y) * float2(cos(angle), sin(angle));
    }
    float3 focus = origin + dir * (fp.lens.y / max(dot(dir, fp.cam_fwd_far.xyz), 0.05f));
    origin += fp.lens.x * (fp.cam_right_hw.xyz * disk.x * fp.aperture_scale.x + fp.cam_up_hh.xyz * disk.y);
    dir = normalize(focus - origin);
}

// ── Light Sampling Helper ────────────────────────────────────────────────────
inline float3 area_radiance(GpuLight light, float3 direction,
                            device const GpuTexDesc* descs, device const uchar* pixels) {
    int id = int(light.profile.x);
    if (id < 0) return light.color_sy.xyz;
    float3 n = light.dir_power.xyz;
    float3 axis = abs(n.z) < 0.99f ? float3(0, 0, 1) : float3(1, 0, 0);
    float3 t = normalize(cross(n, axis));
    float u = atan2(dot(direction, cross(n, t)), dot(direction, t)) / TAU;
    float cos_l = saturate(dot(n, direction));
    float half_texel = 0.5f / float(descs[id].height);
    float v = clamp(1.0f - cos_l * cos_l, half_texel, 1.0f - half_texel);
    return sample_tex_bilinear(id, float2(u, v), descs, pixels).xyz * light.profile.y;
}

// BSDF rays can reach a native area light even when it has no mesh in the BVH.
inline bool intersect_area_lights(device const GpuLight* lights, uint count, float3 o, float3 d,
                                  float t_min, float t_max, thread float3& radiance, thread float& pdf,
                                  device const GpuTexDesc* descs, device const uchar* pixels, bool primary) {
    bool found = false;
    for (uint i = 0; i < count; ++i) {
        GpuLight l = lights[i];
        if ((primary && !bool(l.profile.z)) || (l.pos_kind.w != 3.0f && l.pos_kind.w != 4.0f)) continue;
        float cos_l = -dot(d, l.dir_power.xyz);
        if (cos_l <= 1e-5f) continue;
        float t = dot(o - l.pos_kind.xyz, l.dir_power.xyz) / cos_l;
        if (t <= t_min || t >= t_max) continue;
        float3 v = o + t * d - l.pos_kind.xyz;
        float2 uv = float2(dot(v, l.up_sx.xyz), dot(v, l.extra.xyz));
        float area;
        if (l.pos_kind.w == 3.0f) {
            if (any(abs(uv) > 0.5f * float2(l.up_sx.w, l.color_sy.w))) continue;
            area = l.up_sx.w * l.color_sy.w;
        } else {
            if (dot(uv, uv) > l.up_sx.w * l.up_sx.w) continue;
            area = l.color_sy.w;
        }
        t_max = t;
        radiance = area_radiance(l, -d, descs, pixels);
        pdf = (t * t * l.cdf_info.x) / max(area * cos_l, 1e-6f);
        found = true;
    }
    return found;
}

inline uint pick_light_cdf(device const GpuLight* lights, uint n_lights, float u) {
    if (n_lights <= 1u) return 0u;
    uint lo = 0u, hi = n_lights - 1u;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        if (lights[mid].cdf_info.y < u) lo = mid + 1u; else hi = mid;
    }
    return lo;
}

inline float light_proxy_weight(GpuLight l, float3 pos, float3 n) {
    int kind = int(l.pos_kind.w + 0.5f);
    float pick_p = max(l.cdf_info.x, 1e-6f);
    float col_l = max(luma(l.color_sy.xyz), 1e-5f);
    if (kind == 0) {
        float ndl = max(dot(n, normalize(-l.dir_power.xyz)), 0.02f);
        return (col_l * ndl) / pick_p;
    }
    float3 to_l = l.pos_kind.xyz - pos;
    float d2 = max(dot(to_l, to_l), 1e-4f);
    float inv_d = rsqrt(d2);
    float3 dir = to_l * inv_d;
    if (kind <= 2) {
        float ndl = max(dot(n, dir), 0.02f);
        return (col_l * ndl) / ((d2 + l.profile.w) * pick_p);
    }
    float area = (kind == 4) ? max(l.color_sy.w, 1e-4f) : max(l.up_sx.w * l.color_sy.w, 1e-4f);
    float ndl = max(dot(n, dir), 0.08f);
    float cos_l = max(dot(-dir, l.dir_power.xyz), 0.05f);
    return (col_l * area * ndl * cos_l) / ((d2 + area) * pick_p);
}

inline float3 shadow_transmittance(instance_acceleration_structure accel, uint flags,
                                   device const GpuVertex* verts, device const uint* tri_indices,
                                   device const uint* tri_mats, device const GpuInstance* instances,
                                   device const GpuMaterial* mats,
                                   device const GpuTexDesc* descs, device const uchar* pixels,
                                   float3 o, float3 d, float max_t) {
    bool masked = (flags & 2u) != 0u;
    if ((flags & 1u) == 0u) {
        return hw_occluded(accel, masked, verts, tri_indices, tri_mats, instances, mats, descs, pixels, o, d, 1e-4f, max_t, MASK_ALL_SHADOW) ? 0.0f : 1.0f;
    }
    // Stage 1: Fast any-hit reject against pure opaque blockers (skips closest-hit traversal on 80-95% of shadow rays).
    if (hw_occluded(accel, false, verts, tri_indices, tri_mats, instances, mats, descs, pixels, o, d, 1e-4f, max_t, MASK_OPAQUE_SHADOW)) {
        return float3(0.0f);
    }
    // Stage 2: Only traverse transmissive (and alpha-masked) instances if no opaque blocker hit.
    uint rem_mask = MASK_TRANS_SHADOW | (masked ? MASK_ALPHA_SHADOW : 0u);
    float3 transmission = 1.0f;
    float min_t = 1e-4f;
    for (uint step = 0u; step < 8u; ++step) {
        HitInfo hit;
        if (!hw_closest(accel, masked, verts, tri_indices, tri_mats, instances, mats, descs, pixels, o, d, min_t, max_t, hit, true, rem_mask)) return transmission;
        GpuInstance inst = instances[hit.inst_id];
        if ((inst.meta.y & 8u) == 0u) return float3(0.0f);
        GpuMaterial m = mats[resolve_mat_idx(inst, hit.prim_id, tri_mats)];
        if (m.trans_col_w.w <= 0.3f) return float3(0.0f);
        transmission *= m.trans_col_w.xyz * (0.88f * m.trans_col_w.w);
        if (all(transmission < 0.02f)) return float3(0.0f);
        min_t = hit.t + 2e-4f;
        if (min_t >= max_t) return transmission;
    }
    return float3(0.0f);
}

inline bool sample_gpu_light(
    GpuLight l,
    float3 pos,
    float2 u,
    thread float3& wi,
    thread float& dist,
    thread float3& rad,
    thread float& pdf,
    thread bool& is_delta, device const GpuTexDesc* descs, device const uchar* pixels
) {
    int kind = int(l.pos_kind.w + 0.5f);
    if (kind == 0) { // Sun
        float3 to_sun = normalize(-l.dir_power.xyz);
        float ang = l.extra.x * 0.5f;
        float3 t, b;
        make_onb(to_sun, t, b);
        float r = sqrt(u.x) * sin(ang);
        float phi = u.y * TAU;
        wi = normalize(to_sun + t * (r * cos(phi)) + b * (r * sin(phi)));
        dist = 1e6f;
        rad = l.color_sy.xyz;
        pdf = 1.0f;
        is_delta = true;
        return true;
    } else if (kind == 1) { // Point
        float z = 1.0f - 2.0f*u.x;
        float r = sqrt(max(0.0f, 1.0f-z*z));
        float3 offset = l.up_sx.w * float3(r*cos(TAU*u.y), r*sin(TAU*u.y), z);
        float3 to_l = l.pos_kind.xyz + offset - pos;
        float d2 = max(dot(to_l, to_l), 1e-6f);
        dist = sqrt(d2);
        wi = to_l / dist;
        rad = l.color_sy.xyz / (d2 + l.profile.w);
        pdf = 1.0f;
        is_delta = true;
        return true;
    } else if (kind == 2) { // Spot
        float z = 1.0f - 2.0f*u.x;
        float r = sqrt(max(0.0f, 1.0f-z*z));
        float3 offset = l.up_sx.w * float3(r*cos(TAU*u.y), r*sin(TAU*u.y), z);
        float3 to_l = l.pos_kind.xyz + offset - pos;
        float d2 = max(dot(to_l, to_l), 1e-6f);
        dist = sqrt(d2);
        wi = to_l / dist;
        float cs = dot(-wi, normalize(l.dir_power.xyz));
        float co = cos(l.color_sy.w * 0.5f);
        float ci = cos(l.color_sy.w * 0.5f * (1.0f - clamp(l.extra.x, 0.0f, 0.99f)));
        float att = clamp((cs - co) / max(ci - co, 1e-4f), 0.0f, 1.0f);
        if (att <= 0.0f) return false;
        rad = (l.color_sy.xyz / (d2 + l.profile.w)) * (att * att);
        pdf = 1.0f;
        is_delta = true;
        return true;
    } else if (kind == 3 || kind == 5) { // AreaRect or emissive quad
        float3 lr = l.up_sx.xyz;
        float3 lu = l.extra.xyz;
        float3 ln = l.dir_power.xyz;
        float sx = l.up_sx.w, sy = l.color_sy.w;
        float3 lp = l.pos_kind.xyz + lr * ((u.x - 0.5f) * sx) + lu * ((u.y - 0.5f) * sy);
        float3 to_l = lp - pos;
        float d2 = max(dot(to_l, to_l), 1e-6f);
        dist = sqrt(d2);
        wi = to_l / dist;
        float cos_l = dot(-wi, ln);
        if (cos_l <= 1e-5f) return false;
        float area = max(sx * sy, 1e-6f);
        pdf = max(d2 / (area * cos_l), 1e-6f);
        rad = area_radiance(l, -wi, descs, pixels) * (d2 / (d2 + l.profile.w));
        is_delta = false;
        return true;
    } else { // AreaDisk
        float3 lr = l.up_sx.xyz;
        float3 lu = l.extra.xyz;
        float3 ln = l.dir_power.xyz;
        float rad_d = l.up_sx.w;
        float r = sqrt(u.x) * rad_d;
        float phi = u.y * TAU;
        float3 lp = l.pos_kind.xyz + lr * (r * cos(phi)) + lu * (r * sin(phi));
        float3 to_l = lp - pos;
        float d2 = max(dot(to_l, to_l), 1e-6f);
        dist = sqrt(d2);
        wi = to_l / dist;
        float cos_l = dot(-wi, ln);
        if (cos_l <= 1e-5f) return false;
        float area = max(l.color_sy.w, 1e-6f);
        pdf = max(d2 / (area * cos_l), 1e-6f);
        rad = l.color_sy.xyz * (d2 / (d2 + l.profile.w));
        is_delta = false;
        return true;
    }
}

// ── KERNEL 1: GPU Real-Time Mode (Metal 3 Hardware BVH + Soft Shadows + RTAO + MS-IBL + Exact MVs) ──
inline float2 project_prev_mv(float3 pos, uint2 gid, thread const GpuFrameParams& fp) {
    float w = float(fp.dims_spp_bounces.x);
    float h = float(fp.dims_spp_bounces.y);
    float2 curr_uv = (float2(gid) + 0.5f) / float2(w, h);
    float3 rel = pos - fp.prev_pos_taa.xyz;
    float pz = dot(rel, fp.prev_fwd_still.xyz);
    if (pz <= 1e-4f) return float2(0.0f);
    float ndc_x = dot(rel, fp.prev_right_hw.xyz) / (pz * max(fp.prev_right_hw.w, 1e-5f));
    float ndc_y = dot(rel, fp.prev_up_hh.xyz) / (pz * max(fp.prev_up_hh.w, 1e-5f));
    float2 prev_uv = float2(0.5f * (ndc_x + 1.0f), 0.5f * (1.0f - ndc_y));
    return (prev_uv - curr_uv) * float2(w, h);
}

kernel void kernel_realtime(
    instance_acceleration_structure accel [[buffer(0)]],
    device const GpuVertex* verts [[buffer(1)]],
    device const uint* tri_indices [[buffer(2)]],
    device const uint* tri_mats [[buffer(3)]],
    device const GpuInstance* instances [[buffer(4)]],
    device const GpuMaterial* mats [[buffer(5)]],
    device const GpuTexDesc* tex_descs [[buffer(6)]],
    device const uchar* tex_pixels [[buffer(7)]],
    device const GpuLight* lights [[buffer(8)]],
    device const GpuEnvHeader* env_hdr [[buffer(9)]],
    device const float4* env_pix [[buffer(10)]],
    device const GpuFrameParams* fp_ptr [[buffer(11)]],
    device GpuPixelOut* out_buf [[buffer(12)]],
    device float4* history_hdr [[buffer(13)]],
    device float2* mv_buf [[buffer(14)]],
    device const uint4* shader_ops [[buffer(15)]],
    uint2 gid [[thread_position_in_grid]]
) {
    GpuFrameParams fp = *fp_ptr;
    uint w = fp.dims_spp_bounces.x, h = fp.dims_spp_bounces.y;
    if (gid.x >= w || gid.y >= h) return;
    uint idx = gid.y * w + gid.x;

    uint rng = (gid.x * 1973u ^ gid.y * 9277u ^ (fp.flags_seed.w * 26699u + fp.flags_seed.z * 911u)) | 1u;
    float3 ray_o;
    float3 ray_d = generate_primary_dir(gid, fp, float2(0.5f, 0.5f), ray_o);

    HitInfo hit;
    GpuPixelOut po;
    bool has_mask = (fp.opts.x & 2u) != 0u;
    if (!hw_closest(accel, has_mask, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, ray_o, ray_d, fp.cam_pos_near.w, fp.cam_fwd_far.w, hit)) {
        float3 bg = eval_env_dir(ray_d, *env_hdr, env_pix);
        po.beauty_alpha = float4(bg, fp.opts.y != 0u ? 0.0f : 1.0f);
        po.albedo_rough = float4(1.0f);
        po.normal_depth = float4(0.0f, 0.0f, 0.0f, 1e30f);
        po.meta = float4(0.0f);
        out_buf[idx] = po;
        history_hdr[idx] = float4(bg, 1e30f);
        mv_buf[idx] = project_prev_mv(ray_o + ray_d * 1000.0f, gid, fp);
        return;
    }

    Surface sp = resolve_surface(hit, ray_o, ray_d, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, shader_ops);
    float3 wo = normalize(-ray_d);
    float3 sh_o = sp.pos + sp.geom_n * 2e-4f;

    // Direct lights with hardware ray-traced soft shadows (exact when <= 16 lights; 4-tap Power-CDF when > 16)
    float3 direct = sp.emission;
    uint n_lights = fp.flags_seed.y;
    float sh_occ_sum = 0.0f;
    float sh_den = 0.0f;
    uint loop_n = (n_lights <= 16u) ? n_lights : 4u;
    for (uint ti = 0u; ti < loop_n; ++ti) {
        uint li = (n_lights <= 16u) ? ti : pick_light_cdf(lights, n_lights, rng_f32(rng));
        float weight_mul = (n_lights <= 16u) ? 1.0f : (0.25f / max(lights[li].cdf_info.x, 1e-6f));
        float3 wi, lrad;
        float ldist, lpdf;
        bool is_d;
        float2 u = float2(rng_f32(rng), rng_f32(rng));
        if (sample_gpu_light(lights[li], sp.pos, u, wi, ldist, lrad, lpdf, is_d, tex_descs, tex_pixels)) {
            float ndl = dot(sp.n, wi);
            if (ndl > 1e-4f && max(max(lrad.x, lrad.y), lrad.z) * ndl > 1e-3f) {
                sh_den += 1.0f;
                bool occ = hw_occluded(accel, has_mask, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, sh_o, wi, 1e-4f, ldist - 1e-4f);
                if (!occ) {
                    float3 f = eval_bsdf_pbr(sp, wo, wi);
                    direct += f * lrad * ((ndl * weight_mul) / max(lpdf, 1e-5f));
                } else {
                    sh_occ_sum += 1.0f;
                }
            }
        }
    }

    // 2-tap hardware-rate Ray-Traced AO (IGN-rotated golden spiral) + Jimenez multi-bounce AO + Lagarde Specular AO
    float3 t_b, b_b;
    make_onb(sp.n, t_b, b_b);
    float ign = fract(52.9829189f * fract(0.06711056f * float(gid.x) + 0.00583715f * float(gid.y) + 0.137f * float(fp.flags_seed.w & 15u)));
    float ao_vis = 0.0f;
    for (uint a = 0u; a < 2u; ++a) {
        float r1 = clamp((float(a) + 0.5f) * 0.45f, 0.05f, 0.92f);
        float sr = sqrt(r1);
        float phi = (ign + float(a) * 0.5f) * TAU;
        float3 ad = normalize(t_b * (sr * cos(phi)) + b_b * (sr * sin(phi)) + sp.n * sqrt(max(1.0f - r1, 0.0f)));
        if (!hw_occluded(accel, has_mask, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, sh_o, ad, 1e-4f, 1.8f)) {
            ao_vis += 0.5f;
        }
    }
    float ao = mix(0.32f, 1.0f, ao_vis) * sp.baked_ao;
    // Jimenez multi-bounce AO
    float3 a_j = 2.0404f * sp.base_color - 0.3324f;
    float3 b_j = -4.7951f * sp.base_color + 0.6417f;
    float3 c_j = 2.7552f * sp.base_color + 0.6903f;
    float3 mb_ao = clamp(ao * (c_j + ao * (b_j + ao * a_j)), float3(0.25f), float3(1.0f));

    // Split-Sum MS-IBL + Charlie Sheen + Snell Glass
    float nov = clamp(dot(sp.n, wo), 0.01f, 1.0f);
    float3 r_dir = normalize(reflect(-wo, sp.n));
    float f0_d = pow((sp.ior - 1.0f) / (sp.ior + 1.0f), 2.0f) * sp.spec_w;
    float3 f0 = mix(float3(f0_d), sp.base_color, sp.metalness);
    float3 f_spec = f0 + (1.0f - f0) * pow(1.0f - nov, 5.0f);
    float3 env_spec = mix(eval_env_dir(r_dir, *env_hdr, env_pix), eval_env_sh(r_dir, *env_hdr) * INV_PI, sp.roughness * sp.roughness);
    float spec_ao = clamp(pow(nov + ao, exp2(-16.0f * sp.roughness - 1.0f)) - 1.0f + ao, 0.25f, 1.0f);
    float3 spec_ibl = env_spec * f_spec * spec_ao;
    float3 diff_ibl = eval_env_sh(sp.n, *env_hdr) * sp.base_color * ((1.0f - f_spec) * (1.0f - sp.metalness) * (1.0f - sp.trans_w) * INV_PI) * mb_ao;
    float3 sheen_ibl = (sp.fuzz_w > 1e-3f)
        ? eval_env_sh(sp.n, *env_hdr) * sp.fuzz_col * (sp.fuzz_w * (0.28f + 0.72f * pow(1.0f - nov, 3.0f)) * INV_PI) * mb_ao
        : float3(0.0f);
    float3 trans_ibl = float3(0.0f);
    if (sp.trans_w > 1e-3f) {
        float eta = 1.0f / max(sp.ior, 1.01f);
        float k = max(1.0f - eta * eta * (1.0f - nov * nov), 0.0f);
        float3 refr_d = normalize(ray_d * eta + sp.n * (eta * nov - sqrt(k)));
        float3 transmitted = eval_env_dir(refr_d, *env_hdr, env_pix);
        if (sp.dispersion > 0.0f) {
            for (uint ch = 0u; ch < 3u; ch += 2u) {
                float ratio = 1.0f / dispersed_ior(sp.ior, sp.dispersion, ch);
                float root = sqrt(max(1.0f - ratio * ratio * (1.0f - nov * nov), 0.0f));
                float3 dir = normalize(ray_d * ratio + sp.n * (ratio * nov - root));
                transmitted[ch] = eval_env_dir(dir, *env_hdr, env_pix)[ch];
            }
        }
        trans_ibl = transmitted * sp.trans_col * (sp.trans_w * (1.0f - fresnel_schlick_s(nov, f0_d)) * (1.0f - sp.metalness));
    }

    float3 col = direct + diff_ibl + spec_ibl + sheen_ibl + trans_ibl;

    // Stationary/running-average GPU TAA blend when taa_alpha > 0
    float taa_a = fp.prev_pos_taa.w;
    if (taa_a > 0.0f && fp.prev_fwd_still.w > 0.5f) {
        float4 prev = history_hdr[idx];
        float w_c = taa_a / (1.0f + luma(col));
        float w_h = (1.0f - taa_a) / (1.0f + luma(prev.xyz));
        col = (col * w_c + prev.xyz * w_h) / max(w_c + w_h, 1e-6f);
    }
    history_hdr[idx] = float4(col, hit.t);

    po.beauty_alpha = float4(col, 1.0f);
    po.albedo_rough = float4(sp.base_color, sp.roughness);
    po.normal_depth = float4(sp.n, hit.t);
    po.meta = float4(0.0f, as_type<float>(sp.obj_id), 0.0f, sh_den > 0.0f ? (sh_occ_sum / sh_den) : 0.0f);
    out_buf[idx] = po;
    mv_buf[idx] = project_prev_mv(sp.pos, gid, fp);
}

// ── KERNEL 2: GPU Cycles-Lite Unbiased Path Tracer (2-Level HW-BVH + ZSobol + Power-CDF/RIS + Adaptive + Hero Dispersion) ──
kernel void kernel_pathtrace(
    instance_acceleration_structure accel [[buffer(0)]],
    device const GpuVertex* verts [[buffer(1)]],
    device const uint* tri_indices [[buffer(2)]],
    device const uint* tri_mats [[buffer(3)]],
    device const GpuInstance* instances [[buffer(4)]],
    device const GpuMaterial* mats [[buffer(5)]],
    device const GpuTexDesc* tex_descs [[buffer(6)]],
    device const uchar* tex_pixels [[buffer(7)]],
    device const GpuLight* lights [[buffer(8)]],
    device const GpuEnvHeader* env_hdr [[buffer(9)]],
    device const float4* env_pix [[buffer(10)]],
    device const float* env_row_cdf [[buffer(11)]],
    device const float* env_cond_cdf [[buffer(12)]],
    device const GpuFrameParams* fp_ptr [[buffer(13)]],
    device GpuPixelOut* out_buf [[buffer(14)]],
    device half4* rr_diff_out [[buffer(15)]],   // rgb = diff_irrad, a = spp
    device half4* rr_spec_out [[buffer(16)]],   // rgb = spec_irrad, a = hit_dist
    device half4* rr_diff_alb [[buffer(17)]],   // rgb = diff_albedo, a = valid (1/0)
    device half4* rr_spec_alb [[buffer(18)]],   // rgb = spec_albedo, a = bypass (1/0)
    device float4* rr_wpos [[buffer(19)]],      // xyz = world hit pos, w = emit_luma_flag
    device half4* rr_emit_out [[buffer(20)]],   // rgb = primary emission, a = 0
    device const uint4* shader_ops [[buffer(21)]],
    uint2 gid [[thread_position_in_grid]]
) {
    GpuFrameParams fp = *fp_ptr;
    uint w = fp.dims_spp_bounces.x, h = fp.dims_spp_bounces.y;
    gid.y += fp.flags_seed.w; // first scanline of this path-tracing dispatch
    if (gid.x >= w || gid.y >= h) return;
    uint idx = gid.y * w + gid.x;

    uint spp = max(fp.dims_spp_bounces.z, 1u);
    uint max_b = fp.dims_spp_bounces.w;
    uint n_lights = fp.flags_seed.y;
    bool has_mask = (fp.opts.x & 2u) != 0u;
    bool has_area_lights = (fp.opts.x & 4u) != 0u;
    float adaptive_thr = fp.path_clamp.w;
    uint log2_spp = 0u;
    {
        uint t_spp = 1u;
        while (t_spp < spp && log2_spp < 12u) {
            t_spp <<= 1u;
            log2_spp += 1u;
        }
    }
    uint rng = (gid.x * 1973u ^ gid.y * 9277u ^ (fp.flags_seed.z * 26699u + 911u)) | 1u;
    uint pix_hash = hash_u32(gid.x ^ (gid.y << 16u) ^ fp.flags_seed.z);

    float3 sum_rad = float3(0.0f);
    float3 sum_diff = float3(0.0f);
    float3 sum_spec = float3(0.0f);
    float alpha_acc = 0.0f;
    float w_mean = 0.0f, w_m2 = 0.0f;
    bool saw_surface = false;
    uint samples_taken = 0u;

    float3 prim_alb = float3(1.0f);
    float3 prim_diff_a = float3(1.0f);
    float3 prim_spec_a = float3(0.04f);
    float3 prim_emit = float3(0.0f);
    float3 prim_pos = float3(0.0f);
    float3 prim_n = float3(0.0f);
    float prim_z = 1e30f;
    float prim_r = 1.0f;
    float prim_valid = 0.0f;
    float refl_dist_acc = 0.0f;
    float refl_dist_cnt = 0.0f;
    uint prim_oid = 0u;
    uint prim_bypass = 0u;
    float sh_hits_f = 0.0f, sh_tests_f = 0.0f;

    uint n_bands = sizeof(path_spectrum) / sizeof(path_spectrum[0]);
    bool use_hero_cv = (spp >= 4u);

    for (uint s = 0u; s < spp; ++s) {
        float2 u_pix = float2(0.5f);
        float2 u_lens = float2(0.0f);
        {
            // Owen-scrambled ZSobol for blue-noise pixel AA + lens bokeh (zero live registers inside bounce loop).
            ZSobolState zs = zsobol_init(gid.x, gid.y, s, log2_spp, fp.flags_seed.z);
            if (spp > 1u) u_pix = zsobol_next_2d(zs);
            u_lens = zsobol_lens_sample(zs, fp.lens.x > 0.0f);
        }
        float3 ray_o;
        float3 ray_d = generate_primary_dir(gid, fp, u_pix, ray_o);
        if (fp.lens.x > 0.0f) {
            sample_lens(fp, u_lens, ray_o, ray_d);
        }
        float3 camera_origin = ray_o, camera_dir = ray_d;
        uint path_seed = rng, next_seed = rng;
        uint pass_limit = 1u;
        uint hero_band = 1u + ((s + pix_hash) % (n_bands - 1u));
        float3 sample_rad = 0.0f, sample_diff = 0.0f, sample_spec = 0.0f;
        float sample_alpha = 1.0f;
        bool sample_hit_surf = false;
        float3 middle_rad = 0, middle_diff = 0, middle_spec = 0;

        // Control-variate hero-wavelength spectral dispersion (unbiased 2-pass for spp>=4, exact for dispersion=0/1e-8).
        for (uint pass = 0u; pass < pass_limit; ++pass) {
            uint band = (pass == 0u) ? 0u : (use_hero_cv ? hero_band : pass);
            rng = path_seed;
            ray_o = camera_origin;
            ray_d = camera_dir;
            float t_min = fp.cam_pos_near.w;
            float t_max = fp.cam_fwd_far.w;

            float3 rad = float3(0.0f);
            float3 s_diff = float3(0.0f);
            float3 s_spec = float3(0.0f);
            float3 thru = float3(1.0f);
            float last_pdf = 1.0f;
            bool last_delta = true;
            bool first_is_spec = false;
            float min_r = 0.0f;
            float s_alpha = 1.0f;

            for (uint bounce = 0u; bounce <= max_b; ++bounce) {
                HitInfo hit;
                bool mesh_hit = hw_closest(accel, has_mask, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, ray_o, ray_d, t_min, t_max, hit);
                if (has_area_lights) {
                    float3 emission;
                    float light_pdf;
                    if (intersect_area_lights(lights, n_lights, ray_o, ray_d, t_min,
                                              mesh_hit ? hit.t : t_max, emission, light_pdf, tex_descs, tex_pixels, bounce == 0u)) {
                        float weight = last_delta ? 1.0f : power_heuristic(last_pdf, light_pdf);
                        float3 c = clamp_path(thru * emission * weight, bounce, fp.path_clamp);
                        rad += c;
                        if (first_is_spec) s_spec += c; else s_diff += c;
                        break;
                    }
                }
                if (!mesh_hit) {
                    float3 er = eval_env_dir(ray_d, *env_hdr, env_pix);
                    float env_tw = as_type<float>(env_hdr->dims.z);
                    float3 c = (bounce == 0u || last_delta || env_tw <= 1e-6f)
                        ? (thru * er)
                        : (thru * er * power_heuristic(last_pdf, env_pdf_dir(ray_d, *env_hdr, env_pix)));
                    c = clamp_path(c, bounce, fp.path_clamp);
                    rad += c;
                    if (bounce > 0u) {
                        if (first_is_spec) s_spec += c; else s_diff += c;
                    }
                    if (bounce == 0u && fp.opts.y != 0u) s_alpha = 0.0f;
                    break;
                }

                if (pass == 0u && bounce == 0u) sample_hit_surf = true;
                Surface sp = resolve_surface(hit, ray_o, ray_d, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, shader_ops, bounce);
                if (!sp.front && sp.transmission_depth > 1e-4f && sp.trans_w > 0.01f) {
                    thru *= pow(clamp(sp.trans_col, 0.01f, 1.0f), float3(hit.t / sp.transmission_depth));
                }
                if (sp.dispersion > 0.0f && sp.trans_w > 0.0f) {
                    pass_limit = use_hero_cv ? 2u : n_bands;
                    float offset = path_spectrum[band].x;
                    sp.ior = max(1.0f, sp.ior + (sp.ior - 1.0f) * sp.dispersion * offset);
                }
                if (bounce > 0u && min_r > sp.roughness) sp.roughness = min_r;
                float3 wo = normalize(-ray_d);

                if (bounce == 1u && first_is_spec) {
                    refl_dist_acc += min(hit.t, 12.0f);
                    refl_dist_cnt += 1.0f;
                }

                if (pass == 0u && bounce == 0u && s == 0u) {
                    prim_alb = sp.base_color;
                    prim_n = sp.n;
                    prim_z = hit.t;
                    prim_r = sp.roughness;
                    prim_pos = sp.pos;
                    prim_emit = sp.emission;
                    prim_valid = 1.0f;
                    prim_oid = sp.obj_id;
                    float f0_d = pow((sp.ior - 1.0f) / (sp.ior + 1.0f), 2.0f) * sp.spec_w;
                    prim_diff_a = max(sp.base_color * ((1.0f - sp.metalness) * (1.0f - sp.trans_w)), float3(0.04f));
                    prim_spec_a = max(mix(float3(f0_d), sp.base_color, sp.metalness), float3(0.04f));
                    prim_bypass = (sp.roughness < 0.05f || sp.trans_w > 0.5f || max(max(sp.emission.x, sp.emission.y), sp.emission.z) > 1e-4f) ? 1u : 0u;
                }

                if (max(max(sp.emission.x, sp.emission.y), sp.emission.z) > 0.0f) {
                    float3 em = thru * sp.emission;
                    if (bounce > 0u && !last_delta && has_area_lights) {
                        for (uint i = 0u; i < n_lights; ++i) {
                            GpuLight l = lights[i];
                            if (l.pos_kind.w != 5.0f) continue;
                            float3 offset = sp.pos - l.pos_kind.xyz;
                            float cosine = dot(-ray_d, l.dir_power.xyz);
                            if (cosine <= 0.0f || abs(dot(offset, l.dir_power.xyz)) > 0.0002f ||
                                abs(dot(offset, l.up_sx.xyz)) > 0.5f * l.up_sx.w ||
                                abs(dot(offset, l.extra.xyz)) > 0.5f * l.color_sy.w) continue;
                            float pdf = (hit.t * hit.t * l.cdf_info.x) / max(cosine * l.up_sx.w * l.color_sy.w, 1e-6f);
                            em *= power_heuristic(last_pdf, pdf);
                            break;
                        }
                    }
                    em = clamp_path(em, bounce, fp.path_clamp);
                    rad += em;
                    if (bounce > 0u) {
                        if (first_is_spec) s_spec += em; else s_diff += em;
                    }
                }
                if (bounce == max_b && fp.path_clamp.z == 0.0f) break;

                float3 sh_o = sp.pos + sp.geom_n * 2e-4f;
                uint shadow_flags = (bounce >= 2u) ? (fp.opts.x & ~1u) : fp.opts.x;

                // Direct Analytical Light NEE: Zero-register 4-candidate light-index RIS at bounce 0 (>2 lights), Power-CDF otherwise
                if (n_lights > 0u) {
                    uint li = pick_light_cdf(lights, n_lights, rng_f32(rng));
                    float ris_mul = 1.0f;
                    if (bounce == 0u && n_lights > 2u) {
                        uint ris_m = min(n_lights, 4u);
                        float win_w = light_proxy_weight(lights[li], sh_o, sp.n);
                        float w_sum = win_w;
                        for (uint c_i = 1u; c_i < ris_m; ++c_i) {
                            uint cand = pick_light_cdf(lights, n_lights, rng_f32(rng));
                            float cw = light_proxy_weight(lights[cand], sh_o, sp.n);
                            w_sum += cw;
                            if (rng_f32(rng) * w_sum <= cw) {
                                li = cand;
                                win_w = cw;
                            }
                        }
                        if (win_w > 1e-9f) {
                            ris_mul = (w_sum / float(ris_m)) / win_w;
                        }
                    }
                    float l_pick_pdf = lights[li].cdf_info.x;
                    float3 wi, lrad;
                    float ldist, lpdf;
                    bool is_d;
                    if (sample_gpu_light(lights[li], sh_o, float2(rng_f32(rng), rng_f32(rng)), wi, ldist, lrad, lpdf, is_d, tex_descs, tex_pixels)) {
                        float ndl = dot(sp.n, wi);
                        if (ndl > 1e-5f) {
                            float3 fd, fs;
                            eval_bsdf_pbr_split(sp, wo, wi, fd, fs);
                            float3 f = fd + fs;
                            float p_src = max(lpdf * l_pick_pdf, 1e-6f);
                            float3 scale_l = thru * lrad * ((ndl * ris_mul) / p_src);
                            float3 unocc = f * scale_l;
                            if (max(max(unocc.x, unocc.y), unocc.z) > 1e-4f) {
                                sh_tests_f += 1.0f;
                                float3 tr = shadow_transmittance(accel, shadow_flags, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, sh_o, wi, ldist - 1e-4f);
                                if (any(tr > 0.0f)) {
                                    scale_l *= tr;
                                    float w_mis = is_d ? 1.0f : power_heuristic(p_src, eval_bsdf_pdf_pbr(sp, wo, wi));
                                    float3 c = unocc * tr * w_mis;
                                    c = clamp_path(c, bounce, fp.path_clamp);
                                    rad += c;
                                    if (bounce == 0u) {
                                        s_diff += fd * scale_l * w_mis;
                                        s_spec += fs * scale_l * w_mis;
                                    } else if (first_is_spec) {
                                        s_spec += c;
                                    } else {
                                        s_diff += c;
                                    }
                                } else {
                                    sh_hits_f += 1.0f;
                                }
                            }
                        }
                    }
                }

                // Environment 2D CDF NEE (MIS)
                if (as_type<float>(env_hdr->dims.z) > 1e-6f) {
                    float3 wi_e, erad;
                    float epdf;
                    sample_env(float2(rng_f32(rng), rng_f32(rng)), *env_hdr, env_pix, env_row_cdf, env_cond_cdf, wi_e, erad, epdf);
                    float ndl = dot(sp.n, wi_e);
                    if (ndl > 1e-5f) {
                        float3 fd, fs;
                        eval_bsdf_pbr_split(sp, wo, wi_e, fd, fs);
                        float3 f = fd + fs;
                        float3 scale_e = thru * erad * (ndl / epdf);
                        float3 unocc = f * scale_e;
                        if (max(max(unocc.x, unocc.y), unocc.z) > 1e-4f) {
                            float3 tr = shadow_transmittance(accel, shadow_flags, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, sh_o, wi_e, 1e6f);
                            if (any(tr > 0.0f)) {
                                scale_e *= tr;
                                float w_mis = power_heuristic(epdf, eval_bsdf_pdf_pbr(sp, wo, wi_e));
                                float3 c = unocc * tr * w_mis;
                                c = clamp_path(c, bounce, fp.path_clamp);
                                rad += c;
                                if (bounce == 0u) {
                                    s_diff += fd * scale_e * w_mis;
                                    s_spec += fs * scale_e * w_mis;
                                } else if (first_is_spec) {
                                    s_spec += c;
                                } else {
                                    s_diff += c;
                                }
                            }
                        }
                    }
                }

                if (bounce == max_b) break;

                // Sample next BSDF direction (GGX specular vs cosine diffuse vs glass transmission)
                float3 t_b, b_b;
                make_onb(sp.n, t_b, b_b);
                float u_lobe = rng_f32(rng);
                float2 u_b = float2(rng_f32(rng), rng_f32(rng));
                float p_trans = sp.trans_w * (1.0f - sp.metalness);
                float p_spec = (1.0f - p_trans) * specular_pick_probability(sp);

                float3 wi;
                if (u_lobe < p_trans) {
                    if (bounce == 0u) first_is_spec = true;
                    float eta = sp.front ? (1.0f / max(sp.ior, 1.01f)) : max(sp.ior, 1.01f);
                    float3 h = sp.n;
                    if (sp.roughness >= 0.04f) {
                        // Sample the same visible GGX normal distribution as the CPU dielectric.
                        float a = sp.roughness * sp.roughness;
                        float3 v = normalize(float3(dot(wo, t_b) * a, dot(wo, b_b) * a, max(dot(wo, sp.n), 1e-5f)));
                        float z = (1.0f - u_b.y) * (1.0f + v.z) - v.z;
                        float r = sqrt(max(0.0f, 1.0f - z * z));
                        float3 cap = v + float3(r * cos(TAU * u_b.x), r * sin(TAU * u_b.x), z);
                        h = normalize(t_b * (a * cap.x) + b_b * (a * cap.y) + sp.n * max(cap.z, 1e-5f));
                    }
                    float cosi = clamp(dot(wo, h), 0.0f, 1.0f);
                    float k = 1.0f - eta * eta * (1.0f - cosi * cosi);
                    float f0_d = pow((sp.ior - 1.0f) / (sp.ior + 1.0f), 2.0f);
                    float fr = fresnel_schlick_s(cosi, f0_d);
                    if (k < 0.0f || rng_f32(rng) < fr) {
                        wi = normalize(reflect(-wo, h));
                        ray_o = sp.pos + sp.geom_n * 2e-4f;
                    } else {
                        wi = normalize(-wo * eta + h * (eta * cosi - sqrt(k)));
                        if (sp.transmission_depth <= 0.0f) thru *= sp.trans_col;
                        ray_o = sp.pos - sp.geom_n * 2e-4f;
                    }
                    thru *= (1.0f / max(p_trans, 1e-4f)) * p_trans;
                    last_delta = true;
                    last_pdf = 1.0f;
                } else if (u_lobe < p_trans + p_spec) {
                    if (bounce == 0u) first_is_spec = true;
                    float a = max(sp.roughness * sp.roughness, 0.004f);
                    float phi = u_b.x * TAU;
                    float cos_t = sqrt((1.0f - u_b.y) / max(1.0f + (a * a - 1.0f) * u_b.y, 1e-6f));
                    float sin_t = sqrt(max(1.0f - cos_t * cos_t, 0.0f));
                    float3 H = normalize(t_b * (sin_t * cos(phi)) + b_b * (sin_t * sin(phi)) + sp.n * cos_t);
                    wi = normalize(reflect(-wo, H));
                    float ndl = dot(sp.n, wi);
                    if (ndl <= 1e-5f) break;
                    float pdf = max(eval_bsdf_pdf_pbr(sp, wo, wi), 1e-5f);
                    float3 f = eval_bsdf_pbr(sp, wo, wi);
                    thru *= f * (ndl / pdf);
                    last_delta = sp.roughness < 0.04f;
                    last_pdf = pdf;
                    min_r = max(min_r, min(sp.roughness, 0.35f));
                    ray_o = sp.pos + sp.geom_n * 2e-4f;
                } else {
                    if (bounce == 0u) first_is_spec = false;
                    float r = sqrt(u_b.x);
                    float phi = u_b.y * TAU;
                    wi = normalize(t_b * (r * cos(phi)) + b_b * (r * sin(phi)) + sp.n * sqrt(max(1.0f - u_b.x, 0.0f)));
                    float ndl = dot(sp.n, wi);
                    if (ndl <= 1e-5f) break;
                    float pdf = max(eval_bsdf_pdf_pbr(sp, wo, wi), 1e-5f);
                    float3 f = eval_bsdf_pbr(sp, wo, wi);
                    thru *= f * (ndl / pdf);
                    if (bounce == 0u) thru *= sp.baked_ao;
                    last_delta = false;
                    last_pdf = pdf;
                    min_r = max(min_r, min(sp.roughness, 0.35f));
                    ray_o = sp.pos + sp.geom_n * 2e-4f;
                }

                // Unbiased Russian Roulette at bounce >= 1 when throughput drops below 0.95 (keeps mirrors/glass intact)
                if (bounce >= 1u) {
                    float max_thru = max(max(thru.x, thru.y), thru.z);
                    if (bounce >= 2u || max_thru < 0.95f) {
                        float p_surv = clamp(max_thru, 0.05f, 0.95f);
                        if (rng_f32(rng) > p_surv) break;
                        thru *= (1.0f / p_surv);
                    }
                }
                ray_d = wi;
                t_min = 1e-4f;
                t_max = 1e6f;
            }

            rad = select(float3(0.0f), max(rad, float3(0.0f)), isfinite(rad));
            s_diff = select(float3(0.0f), max(s_diff, float3(0.0f)), isfinite(s_diff));
            s_spec = select(float3(0.0f), max(s_spec, float3(0.0f)), isfinite(s_spec));
            if (pass == 0u) {
                middle_rad = sample_rad = rad;
                middle_diff = sample_diff = s_diff;
                middle_spec = sample_spec = s_spec;
                sample_alpha = s_alpha;
                next_seed = rng;
            } else {
                float3 response = path_spectrum[band].yzw * (use_hero_cv ? float(n_bands - 1u) : 1.0f);
                sample_rad += response * (rad - middle_rad);
                sample_diff += response * (s_diff - middle_diff);
                sample_spec += response * (s_spec - middle_spec);
            }
        }
        rng = next_seed;
        sum_rad += sample_rad;
        sum_diff += sample_diff;
        sum_spec += sample_spec;
        alpha_acc += sample_alpha;
        saw_surface = saw_surface || sample_hit_surf;
        samples_taken += 1u;

        float lum = luma(sample_rad);
        float delta = lum - w_mean;
        w_mean += delta / float(samples_taken);
        w_m2 += delta * (lum - w_mean);

        // Zero-extra-register adaptive stopping every 8 samples using Welford luminance SE.
        if (adaptive_thr > 0.0f && samples_taken >= 8u && (samples_taken & 7u) == 0u && samples_taken < spp) {
            if (!(saw_surface && w_mean <= 1e-6f)) {
                float se = sqrt(max(w_m2, 0.0f) / float(samples_taken * (samples_taken - 1u)));
                float limit = (samples_taken == 8u && saw_surface) ? (adaptive_thr * 0.25f) : adaptive_thr;
                bool ok = !(samples_taken == 8u && saw_surface && w_m2 <= 0.0f);
                if (ok && (se / max(w_mean, 1e-5f)) < limit) {
                    break;
                }
            }
        }
    }

    float inv_n = 1.0f / float(max(samples_taken, 1u));
    GpuPixelOut po;
    po.beauty_alpha = float4(max(sum_rad * inv_n, float3(0.0f)), clamp(alpha_acc * inv_n, 0.0f, 1.0f));
    po.albedo_rough = float4(prim_alb, prim_r);
    po.normal_depth = float4(prim_n, prim_z);
    float var = (samples_taken > 1u) ? (w_m2 / float(samples_taken * (samples_taken - 1u))) : 0.0f;
    po.meta = float4(var, as_type<float>(prim_oid), as_type<float>(prim_bypass), sh_tests_f > 0.0f ? (sh_hits_f / sh_tests_f) : 0.0f);
    out_buf[idx] = po;

    float3 d_irr = (prim_valid > 0.5f) ? clamp((sum_diff * inv_n) / prim_diff_a, 0.0f, 24.0f) : float3(0.0f);
    float3 s_irr = (prim_valid > 0.5f) ? clamp((sum_spec * inv_n) / prim_spec_a, 0.0f, 24.0f) : float3(0.0f);
    float avg_rdist = (refl_dist_cnt > 0.5f) ? (refl_dist_acc / refl_dist_cnt) : 2.0f;
    rr_diff_out[idx] = half4(half3(d_irr), half(min(float(samples_taken), 24.0f)));
    rr_spec_out[idx] = half4(half3(s_irr), half(avg_rdist));
    rr_diff_alb[idx] = half4(half3(prim_diff_a), half(prim_valid));
    rr_spec_alb[idx] = half4(half3(prim_spec_a), half(prim_bypass != 0u ? 1.0f : 0.0f));
    rr_wpos[idx] = float4(prim_pos, prim_valid);
    rr_emit_out[idx] = half4(half3(clamp(prim_emit, 0.0f, 32.0f)), half(0.0h));
}

// ── KERNEL 3: GPU-Native AgX / PBR Neutral / ACES Tonemap + Bilinear Upscale + CAS ──
struct GpuPostParams {
    uint4 dims;       // src_w, src_h, dst_w, dst_h
    float4 tone_opts; // exposure_scale, sharpen, transparent_bg (0/1), tonemap_mode (0=Agx,1=AgxPunchy,2=AgxHC,3=PbrNeutral,4=Aces,5=Std)
};

inline float agx_sig(float val) {
    float x = clamp((log2(max(val, 2e-10f)) + 12.4739312f) / 16.5f, 0.0f, 1.0f);
    const float XP = 0.60606061f;
    const float YP = 0.48943709f;
    float a = (x < XP) ? -1.144175f : 0.904968f;
    float b = (x < XP) ? 35.355953f : -27.964273f;
    float cc = (x < XP) ? -58.337322f : 46.141050f;
    float denom = pow(max(abs(1.0f + a * (x - XP) * sqrt(abs(b + cc * x))), 1e-6f), 1.0f / 1.5f);
    float y = clamp(YP + (-1.45454545f + 2.4f * x) / denom, 0.0f, 1.0f);
    return pow(y, 2.4f);
}

inline float3 filmic_tonemap(float3 c, device const uint* filmic_table) {
    float3 x = clamp((log2(max(c, 1e-10f)) + 12.473931f) * (32.0f / 25.0f), 0.0f, 32.0f);
    float peak = max(max(x.x, x.y), x.z);
    uint row = min(uint(peak), 31u);
    float fy = peak - row;
    for (uint k=0; k<3; ++k) {
        uint col = min(uint(x[k]), 31u);
        float fx = x[k] - col;
        uint i = row * 33 + col;
        float level = fy >= fx
            ? (1-fy)*filmic_table[i] + (fy-fx)*filmic_table[i+33] + fx*filmic_table[i+34]
            : (1-fx)*filmic_table[i] + (fx-fy)*filmic_table[i+1] + fy*filmic_table[i+34];
        float t = clamp(level * (512.0f / (65535.0f * 0.66f)), 0.0f, 512.0f);
        uint j = min(uint(t), 511u);
        float s = mix(float(filmic_table[1089+j]), float(filmic_table[1090+j]), t-j) / 65535.0f;
        c[k] = s <= 0.04045f ? s / 12.92f : pow((s+0.055f) / 1.055f, 2.4f);
    }
    return c;
}

inline float3 gpu_tonemap(float3 c, int mode, device const uint* filmic_table) {
    c = max(c, float3(0.0f));
    if (mode == 6) return filmic_tonemap(c, filmic_table);
    if (mode == 3) { // Khronos PBR Neutral
        float x = min(min(c.x, c.y), c.z);
        float off = (x < 0.08f) ? (x - 6.25f * x * x) : 0.04f;
        c -= off;
        float peak = max(max(c.x, c.y), c.z);
        if (peak < 0.76f) return clamp(c, 0.0f, 1.0f);
        float d = 0.24f;
        float np = 1.0f - (d * d) / (peak + d - 0.76f);
        float g = 1.0f - 1.0f / (0.15f * (peak - np) + 1.0f);
        return clamp(c * ((np / peak) * (1.0f - g)) + np * g, 0.0f, 1.0f);
    }
    if (mode == 4) { // ACESFitted
        float3 a = c * (c + 0.0245786f) - 0.000090537f;
        float3 b = c * (0.983729f * c + 0.4329510f) + 0.238081f;
        return clamp(a / max(b, float3(1e-6f)), 0.0f, 1.0f);
    }
    if (mode == 5) { // Standard
        return clamp(c, 0.0f, 1.0f);
    }
    // EaryChow Blender AgX
    float v0 = 0.544814746f * c.x + 0.373787398f * c.y + 0.081397855f * c.z;
    float v1 = 0.140416948f * c.x + 0.754137555f * c.y + 0.105445497f * c.z;
    float v2 = 0.088810420f * c.x + 0.178871756f * c.y + 0.732317824f * c.z;
    float3 s = float3(agx_sig(v0), agx_sig(v1), agx_sig(v2));
    float3 mapped = clamp(float3(
        1.964887412f * s.x - 0.855988496f * s.y - 0.108898916f * s.z,
       -0.299313365f * s.x + 1.326397965f * s.y - 0.027084600f * s.z,
       -0.164352743f * s.x - 0.238183969f * s.y + 1.402536712f * s.z
    ), 0.0f, 1.0f);
    if (mode == 1) {
        mapped = pow(mapped, float3(1.22f));
        float l2 = luma(mapped);
        mapped = clamp(mix(float3(l2), mapped, 1.25f), 0.0f, 1.0f);
    } else if (mode == 2) {
        mapped = pow(mapped, float3(1.38f));
        float l2 = luma(mapped);
        mapped = clamp(mix(float3(l2), mapped, 1.35f), 0.0f, 1.0f);
    }
    return mapped;
}

inline float3 lin_to_srgb3(float3 c) {
    float3 lo = c * 12.92f;
    float3 hi = 1.055f * pow(max(c, float3(1e-6f)), float3(1.0f / 2.4f)) - 0.055f;
    return select(hi, lo, c <= 0.0031308f);
}

inline float4 fetch_rt_hdr(device const GpuPixelOut* src, uint sw, uint sh, int x, int y) {
    uint cx = uint(clamp(x, 0, int(sw) - 1));
    uint cy = uint(clamp(y, 0, int(sh) - 1));
    return src[cy * sw + cx].beauty_alpha;
}

kernel void kernel_tonemap_cas(
    device const GpuPixelOut* src [[buffer(0)]],
    device const GpuPostParams* pp_ptr [[buffer(1)]],
    device uchar4* dst_rgba [[buffer(2)]],
    device const uint* filmic_table [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    GpuPostParams pp = *pp_ptr;
    uint sw = pp.dims.x, sh = pp.dims.y, dw = pp.dims.z, dh = pp.dims.w;
    if (gid.x >= dw || gid.y >= dh) return;
    float exp_s = pp.tone_opts.x;
    float sharp = pp.tone_opts.y;
    int mode = int(pp.tone_opts.w + 0.5f);

    // Map dst pixel -> src coordinate (bilinear if scaled, exact if 1:1)
    float u = (float(gid.x) + 0.5f) * (float(sw) / float(dw)) - 0.5f;
    float v = (float(gid.y) + 0.5f) * (float(sh) / float(dh)) - 0.5f;
    int sx = int(round(u));
    int sy = int(round(v));

    float4 c4;
    if (sw == dw && sh == dh) {
        c4 = src[gid.y * sw + gid.x].beauty_alpha;
    } else {
        int x0 = int(floor(u)), y0 = int(floor(v));
        float tx = clamp(u - float(x0), 0.0f, 1.0f);
        float ty = clamp(v - float(y0), 0.0f, 1.0f);
        float4 a = mix(fetch_rt_hdr(src, sw, sh, x0, y0), fetch_rt_hdr(src, sw, sh, x0 + 1, y0), tx);
        float4 b = mix(fetch_rt_hdr(src, sw, sh, x0, y0 + 1), fetch_rt_hdr(src, sw, sh, x0 + 1, y0 + 1), tx);
        c4 = mix(a, b, ty);
    }

    float3 col = lin_to_srgb3(gpu_tonemap(c4.xyz * exp_s, mode, filmic_table));

    // Optional Contrast-Adaptive Sharpening (AMD FidelityFX CAS 5-tap in sRGB space)
    if (sharp > 1e-3f) {
        float3 n_c = lin_to_srgb3(gpu_tonemap(fetch_rt_hdr(src, sw, sh, sx, sy - 1).xyz * exp_s, mode, filmic_table));
        float3 s_c = lin_to_srgb3(gpu_tonemap(fetch_rt_hdr(src, sw, sh, sx, sy + 1).xyz * exp_s, mode, filmic_table));
        float3 w_c = lin_to_srgb3(gpu_tonemap(fetch_rt_hdr(src, sw, sh, sx - 1, sy).xyz * exp_s, mode, filmic_table));
        float3 e_c = lin_to_srgb3(gpu_tonemap(fetch_rt_hdr(src, sw, sh, sx + 1, sy).xyz * exp_s, mode, filmic_table));
        float3 mn = min(col, min(min(n_c, s_c), min(w_c, e_c)));
        float3 mx = max(col, max(max(n_c, s_c), max(w_c, e_c)));
        float3 amp = clamp(min(mn, 1.0f - mx) / max(mx, float3(1e-4f)), 0.0f, 1.0f);
        float3 w_cas = sqrt(amp) * (-mix(0.125f, 0.20f, clamp(sharp, 0.0f, 1.0f)));
        col = clamp((col + (n_c + s_c + w_c + e_c) * w_cas) / max(1.0f + 4.0f * w_cas, float3(1e-4f)), 0.0f, 1.0f);
    }

    float a_out = (pp.tone_opts.z > 0.5f) ? clamp(c4.w, 0.0f, 1.0f) : 1.0f;
    float ign = fract(52.9829189f * fract(0.06711056f * float(gid.x) + 0.00583715f * float(gid.y))) - 0.5f;
    float4 q = clamp(float4(col, a_out) * 255.0f + float4(ign, ign, ign, 0.5f), 0.0f, 255.0f);
    dst_rgba[gid.y * dw + gid.x] = uchar4(uchar(q.x), uchar(q.y), uchar(q.z), uchar(q.w));
}

// ── KERNEL 4 & 5: MetalSR v6 Neural Super Resolution (`552 B` trained half4 MLP + Wronski + Jimenez + Hasinoff + Edge Lock) ──
inline half4 sr_silu4(half4 x) {
    return x / (half4(1.0h) + exp(-clamp(x, half4(-8.0h), half4(8.0h))));
}

inline float3 rgb_to_ycocg(float3 c) {
    return float3(
         0.25f * c.r + 0.5f * c.g + 0.25f * c.b,
         0.5f  * c.r              - 0.5f * c.b,
        -0.25f * c.r + 0.5f * c.g - 0.25f * c.b
    );
}

inline float3 ycocg_to_rgb(float3 ycc) {
    float t = ycc.x - ycc.z;
    return float3(t + ycc.y, ycc.x + ycc.z, t - ycc.y);
}

inline float3 karis_fwd(float3 c) { return c / (1.0f + max(luma(c), 0.0f)); }
inline float3 karis_inv(float3 c) { return c / max(1.0f - max(luma(c), 0.0f), 1e-4f); }
inline float3 safe_log_hdr(float3 x) { return log2(1.0f + clamp(x, float3(0.0f), float3(1024.0f))); }

inline float4 sample_h4_bilinear(device const half4* buf, uint w, uint h, float2 uv) {
    float2 p = uv * float2(w, h) - 0.5f;
    int2 i0 = clamp(int2(floor(p)), int2(0), int2(w - 1u, h - 1u));
    int2 i1 = min(i0 + int2(1), int2(w - 1u, h - 1u));
    float2 fr = clamp(p - float2(i0), 0.0f, 1.0f);
    float4 c00 = float4(buf[uint(i0.y) * w + uint(i0.x)]);
    float4 c10 = float4(buf[uint(i0.y) * w + uint(i1.x)]);
    float4 c01 = float4(buf[uint(i1.y) * w + uint(i0.x)]);
    float4 c11 = float4(buf[uint(i1.y) * w + uint(i1.x)]);
    return mix(mix(c00, c10, fr.x), mix(c01, c11, fr.x), fr.y);
}

inline float4 sample_h4_catmull_rom(device const half4* buf, uint w, uint h, float2 uv) {
    float2 sz = float2(w, h);
    float2 sp = uv * sz;
    float2 tc1 = floor(sp - 0.5f) + 0.5f;
    float2 f = sp - tc1;
    float2 f2 = f * f, f3 = f2 * f;
    float2 w0 = f2 - 0.5f * (f3 + f);
    float2 w1 = 1.5f * f3 - 2.5f * f2 + 1.0f;
    float2 w3 = 0.5f * (f3 - f2);
    float2 w2 = 1.0f - w0 - w1 - w3;
    float2 w12 = w1 + w2;
    float2 tc0 = (tc1 - 1.0f) / sz;
    float2 tc3 = (tc1 + 2.0f) / sz;
    float2 tc12 = (tc1 + w2 / max(w12, float2(1e-5f))) / sz;
    float4 r = sample_h4_bilinear(buf, w, h, float2(tc12.x, tc0.y))  * (w12.x * w0.y)
             + sample_h4_bilinear(buf, w, h, float2(tc0.x,  tc12.y)) * (w0.x  * w12.y)
             + sample_h4_bilinear(buf, w, h, float2(tc12.x, tc12.y)) * (w12.x * w12.y)
             + sample_h4_bilinear(buf, w, h, float2(tc3.x,  tc12.y)) * (w3.x  * w12.y)
             + sample_h4_bilinear(buf, w, h, float2(tc12.x, tc3.y))  * (w12.x * w3.y);
    float ws = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    return max(r / max(ws, 1e-5f), float4(0.0f));
}

inline float3 sample_po_karis_bilinear(device const GpuPixelOut* buf, uint w, uint h, float2 pos_px) {
    float2 p = pos_px - 0.5f;
    int2 i0 = clamp(int2(floor(p)), int2(0), int2(w - 1u, h - 1u));
    int2 i1 = min(i0 + int2(1), int2(w - 1u, h - 1u));
    float2 fr = clamp(p - float2(i0), 0.0f, 1.0f);
    float3 c00 = karis_fwd(buf[uint(i0.y) * w + uint(i0.x)].beauty_alpha.xyz);
    float3 c10 = karis_fwd(buf[uint(i0.y) * w + uint(i1.x)].beauty_alpha.xyz);
    float3 c01 = karis_fwd(buf[uint(i1.y) * w + uint(i0.x)].beauty_alpha.xyz);
    float3 c11 = karis_fwd(buf[uint(i1.y) * w + uint(i1.x)].beauty_alpha.xyz);
    return mix(mix(c00, c10, fr.x), mix(c01, c11, fr.x), fr.y);
}

kernel void kernel_sr_analysis(
    constant GpuNeuralParams& u [[buffer(0)]],
    constant SRControllerWeights& W [[buffer(1)]],
    device const GpuPixelOut* curr_po [[buffer(2)]],
    device const float2* curr_mv [[buffer(3)]],
    device const half4* prev_hist [[buffer(4)]],
    device const float4* prev_nd [[buffer(5)]],
    device half4* out_ctrl0 [[buffer(6)]],
    device half4* out_ctrl1 [[buffer(7)]],
    device half4* out_ycc_m1 [[buffer(8)]],
    device half4* out_ycc_sig [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint iw = u.dims.x, ih = u.dims.y, ow = u.dims.z, oh = u.dims.w;
    if (gid.x >= iw || gid.y >= ih) return;
    uint idx = gid.y * iw + gid.x;
    int2 mx = int2(int(iw) - 1, int(ih) - 1);
    int2 base = int2(gid);
    float2 inSize = float2(iw, ih);
    float2 uv = (float2(gid) + 0.5f) / inSize;

    float tapL[9];
    float3 centerHDR = curr_po[idx].beauty_alpha.xyz;
    float3 centerK = karis_fwd(centerHDR);
    float bestD = 1e30f, worstD = 0.0f;
    int2 bestC = base;
    float3 yccM1 = float3(0.0f), yccM2 = float3(0.0f);
    float yMin = 1e9f, yMax = -1e9f;

    int k = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 p = clamp(base + int2(dx, dy), int2(0), mx);
            GpuPixelOut po = curr_po[uint(p.y) * iw + uint(p.x)];
            float d = min(po.normal_depth.w, 1e6f);
            if (d < bestD) { bestD = d; bestC = p; }
            worstD = max(worstD, d);
            float3 ck = karis_fwd(po.beauty_alpha.xyz);
            tapL[k] = luma(ck);
            float3 yc = rgb_to_ycocg(ck);
            yccM1 += yc; yccM2 += yc * yc;
            yMin = min(yMin, yc.x);
            yMax = max(yMax, yc.x);
            k++;
        }
    }
    yccM1 /= 9.0f;
    float3 yccSig = sqrt(max(yccM2 / 9.0f - yccM1 * yccM1, float3(0.0f)));

    // Wronski 2x2 Luminance Structure Tensor J
    float gx0 = (tapL[2] + 2.0f * tapL[5] + tapL[8]) - (tapL[0] + 2.0f * tapL[3] + tapL[6]);
    float gy0 = (tapL[6] + 2.0f * tapL[7] + tapL[8]) - (tapL[0] + 2.0f * tapL[1] + tapL[2]);
    float gxL = tapL[4] - tapL[3], gxR = tapL[5] - tapL[4];
    float gyT = tapL[4] - tapL[1], gyB = tapL[7] - tapL[4];
    float Jxx = 0.25f * gx0 * gx0 + 0.5f * (gxL * gxL + gxR * gxR);
    float Jyy = 0.25f * gy0 * gy0 + 0.5f * (gyT * gyT + gyB * gyB);
    float Jxy = 0.25f * gx0 * gy0 + 0.25f * ((gxL + gxR) * (gyT + gyB));

    float tr = Jxx + Jyy;
    float disc = sqrt(max((Jxx - Jyy) * (Jxx - Jyy) + 4.0f * Jxy * Jxy, 0.0f));
    float lam1 = 0.5f * (tr + disc);
    float lam2 = max(0.5f * (tr - disc), 0.0f);
    float aniso = clamp((lam1 - lam2) / (lam1 + lam2 + 1e-4f), 0.0f, 1.0f);
    float anisoEff = aniso * smoothstep(0.0015f, 0.035f, lam1);
    float2 eigDir = (disc > 1e-6f)
        ? normalize(float2(2.0f * Jxy, (lam1 - Jxx) * 2.0f + select(1e-7f, -1e-7f, lam1 < Jxx)))
        : float2(1.0f, 0.0f);
    if (abs(Jxy) < 1e-6f) eigDir = (Jxx >= Jyy) ? float2(1.0f, 0.0f) : float2(0.0f, 1.0f);
    if (eigDir.x < 0.0f || (abs(eigDir.x) < 1e-4f && eigDir.y < 0.0f)) eigDir = -eigDir;

    bool isEdge = (worstD - bestD) > max(0.14f * bestD, 0.08f);
    uint bestIdx = uint(bestC.y) * iw + uint(bestC.x);
    float2 mvPx = curr_mv[isEdge ? bestIdx : idx];
    float2 prevUV = uv + mvPx / inSize;
    float dCenter = isEdge ? bestD : min(curr_po[idx].normal_depth.w, 1e6f);
    float3 nCenter = normalize(curr_po[isEdge ? bestIdx : idx].normal_depth.xyz + float3(1e-5f));

    bool valid = (u.jit_flags.z < 0.5f) && all(prevUV >= 0.0f) && all(prevUV <= 1.0f);
    float3 histHDR = centerHDR;
    float histConf = 0.0f, depthDisocc = 2.0f, normDisocc = 1.0f;
    if (valid) {
        float4 h4 = sample_h4_bilinear(prev_hist, ow, oh, prevUV);
        histHDR = h4.rgb;
        histConf = clamp(h4.a, 0.0f, 16.0f);
        int2 pi = clamp(int2(floor(prevUV * inSize)), int2(0), mx);
        float4 pnd = prev_nd[uint(pi.y) * iw + uint(pi.x)];
        float pd = min(pnd.w, 1e6f);
        float3 pn = normalize(pnd.xyz + float3(1e-5f));
        depthDisocc = clamp((abs(dCenter - pd) / max(0.12f * dCenter, 0.05f)) - 0.50f, 0.0f, 4.0f);
        normDisocc = clamp((1.0f - dot(nCenter, pn)) - 0.06f, 0.0f, 2.0f);
    }

    // Exact trained 12 -> 16 -> 4 half4 Neural TSR Controller (`metal_sr_kpcn.bin`, 552 B)
    float3 currLog = safe_log_hdr(centerHDR);
    float3 histLog = safe_log_hdr(histHDR);
    float3 diffLog = abs(currLog - histLog);
    float mvMag = clamp(length(mvPx) / 8.0f, 0.0f, 4.0f);

    half4 x0 = half4(half(luma(currLog)), half(luma(histLog)), half(luma(diffLog)), half(luma(yccSig)));
    half4 x1 = half4(0.55h, 0.50h, half(histConf / 16.0f), half(anisoEff));
    half4 x2 = half4(half(depthDisocc), half(normDisocc), half(mvMag), half(diffLog.r + diffLog.g + diffLog.b));

    half4 h[4];
    for (int g = 0; g < 4; ++g) {
        int r = g * 4;
        half4 acc;
        acc.x = dot(W.W1[r + 0][0], x0) + dot(W.W1[r + 0][1], x1) + dot(W.W1[r + 0][2], x2);
        acc.y = dot(W.W1[r + 1][0], x0) + dot(W.W1[r + 1][1], x1) + dot(W.W1[r + 1][2], x2);
        acc.z = dot(W.W1[r + 2][0], x0) + dot(W.W1[r + 2][1], x1) + dot(W.W1[r + 2][2], x2);
        acc.w = dot(W.W1[r + 3][0], x0) + dot(W.W1[r + 3][1], x1) + dot(W.W1[r + 3][2], x2);
        h[g] = sr_silu4(acc + W.B1[g]);
    }
    half4 out4;
    out4.x = dot(W.W2[0][0], h[0]) + dot(W.W2[0][1], h[1]) + dot(W.W2[0][2], h[2]) + dot(W.W2[0][3], h[3]);
    out4.y = dot(W.W2[1][0], h[0]) + dot(W.W2[1][1], h[1]) + dot(W.W2[1][2], h[2]) + dot(W.W2[1][3], h[3]);
    out4.z = dot(W.W2[2][0], h[0]) + dot(W.W2[2][1], h[1]) + dot(W.W2[2][2], h[2]) + dot(W.W2[2][3], h[3]);
    out4.w = dot(W.W2[3][0], h[0]) + dot(W.W2[3][1], h[1]) + dot(W.W2[3][2], h[2]) + dot(W.W2[3][3], h[3]);
    out4 += W.B2;

    float alphaScale = mix(0.65f, 1.35f, 1.0f / (1.0f + exp(-float(out4.x))));
    float clampGamma = mix(1.20f, 2.40f, 1.0f / (1.0f + exp(-float(out4.y))));
    float hfWienerK = mix(0.35f, 1.25f, 1.0f / (1.0f + exp(-float(out4.z))));

    float disocc = clamp(depthDisocc * 0.65f + normDisocc * 0.90f, 0.0f, 1.0f);
    float lCurr = max(luma(centerK), 0.04f);
    float lHist = max(luma(karis_fwd(histHDR)), 0.04f);
    float relL = abs(lCurr - lHist) / max(lCurr, lHist);
    float reactiveReset = clamp(max(disocc, smoothstep(0.20f, 0.55f, relL) * 0.85f), 0.0f, 1.0f);

    // MetalSR v6 Sub-Pixel Thin-Edge Lock cue
    float2 mvL = curr_mv[uint(base.y) * iw + uint(max(base.x - 1, 0))];
    float2 mvR = curr_mv[uint(base.y) * iw + uint(min(base.x + 1, mx.x))];
    float2 mvT = curr_mv[uint(max(base.y - 1, 0)) * iw + uint(base.x)];
    float2 mvB = curr_mv[uint(min(base.y + 1, mx.y)) * iw + uint(base.x)];
    float mvVar = length(mvL - mvPx) + length(mvR - mvPx) + length(mvT - mvPx) + length(mvB - mvPx);
    float edgeCue = max(smoothstep(0.0020f, 0.028f, lam1), smoothstep(0.032f, 0.13f, yccSig.x));
    float geoSum = depthDisocc + normDisocc;
    float geoLock = (valid && geoSum < 0.25f) ? (1.0f - smoothstep(0.04f, 0.25f, geoSum)) : 0.0f;
    float meanRelL = abs(max(yccM1.x, 0.04f) - lHist) / max(max(yccM1.x, 0.04f), lHist);
    float edgeLock = clamp(edgeCue * geoLock * (1.0f - smoothstep(0.55f, 2.60f, mvVar)) * (1.0f - smoothstep(0.18f, 0.42f, meanRelL)), 0.0f, 1.0f);

    out_ctrl0[idx] = half4(half(eigDir.x), half(eigDir.y), half(anisoEff), half(alphaScale));
    out_ctrl1[idx] = half4(half(clampGamma), half(hfWienerK), half(reactiveReset), half(edgeLock));
    out_ycc_m1[idx] = half4(half(yccM1.x), half(yccM1.y), half(yccM1.z), half(yMin));
    out_ycc_sig[idx] = half4(half(yccSig.x), half(yccSig.y), half(yccSig.z), half(yMax));
}

kernel void kernel_sr_resolve(
    constant GpuNeuralParams& u [[buffer(0)]],
    device const GpuPixelOut* curr_po [[buffer(1)]],
    device const float2* curr_mv [[buffer(2)]],
    device const half4* ctrl0_buf [[buffer(3)]],
    device const half4* ctrl1_buf [[buffer(4)]],
    device const half4* ycc_m1_buf [[buffer(5)]],
    device const half4* ycc_sig_buf [[buffer(6)]],
    device const half4* prev_hist [[buffer(7)]],
    device const float4* prev_nd [[buffer(8)]],
    device half4* out_hist [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint iw = u.dims.x, ih = u.dims.y, ow = u.dims.z, oh = u.dims.w;
    if (gid.x >= ow || gid.y >= oh) return;

    float2 outSize = float2(ow, oh);
    float2 inSize = float2(iw, ih);
    float2 scale = outSize / inSize;
    int2 mx = int2(int(iw) - 1, int(ih) - 1);

    float2 uv = (float2(gid) + 0.5f) / outSize;
    float2 unjitPos = uv * inSize - u.jit_flags.xy;
    float2 unjitUV = unjitPos / inSize;
    int2 base = clamp(int2(floor(unjitPos)), int2(0), mx);

    float4 ctrl0 = sample_h4_bilinear(ctrl0_buf, iw, ih, unjitUV);
    float4 ctrl1 = sample_h4_bilinear(ctrl1_buf, iw, ih, unjitUV);
    float4 yccM1Min = sample_h4_bilinear(ycc_m1_buf, iw, ih, unjitUV);
    float4 yccSigMax = sample_h4_bilinear(ycc_sig_buf, iw, ih, unjitUV);

    float2 edgeNormal = ctrl0.xy;
    float enLen = length(edgeNormal);
    edgeNormal = (enLen > 1e-4f) ? (edgeNormal / enLen) : float2(1.0f, 0.0f);
    float2 edgeTangent = float2(-edgeNormal.y, edgeNormal.x);
    float anisoEff = clamp(ctrl0.z, 0.0f, 1.0f);
    float alphaScale = clamp(ctrl0.w, 0.50f, 1.55f);
    float clampGamma = clamp(ctrl1.x, 1.10f, 2.50f);
    float hfWienerK = clamp(ctrl1.y, 0.30f, 1.35f);
    float ctrlReset = clamp(ctrl1.z, 0.0f, 1.0f);
    float edgeLock = clamp(ctrl1.w, 0.0f, 1.0f);

    float3 yccM1 = yccM1Min.xyz;
    float yMin = min(yccM1Min.w, yccM1.x);
    float3 yccSig = max(yccSigMax.xyz, float3(0.0f));
    float yMax = max(yccSigMax.w, yccM1.x);

    // Jimenez 5-Tap Catmull-Rom in Karis-weighted HDR space
    float2 tc1 = floor(unjitPos - 0.5f) + 0.5f;
    float2 f = unjitPos - tc1;
    float2 f2 = f * f, f3 = f2 * f;
    float2 w0 = f2 - 0.5f * (f3 + f);
    float2 w1 = 1.5f * f3 - 2.5f * f2 + 1.0f;
    float2 w3 = 0.5f * (f3 - f2);
    float2 w2 = 1.0f - w0 - w1 - w3;
    float2 w12 = w1 + w2;
    float2 tc0Px = tc1 - 1.0f, tc3Px = tc1 + 2.0f;
    float2 tc12Px = tc1 + w2 / max(w12, float2(1e-5f));

    float3 cN = sample_po_karis_bilinear(curr_po, iw, ih, float2(tc12Px.x, tc0Px.y));
    float3 cW = sample_po_karis_bilinear(curr_po, iw, ih, float2(tc0Px.x,  tc12Px.y));
    float3 cC = sample_po_karis_bilinear(curr_po, iw, ih, float2(tc12Px.x, tc12Px.y));
    float3 cE = sample_po_karis_bilinear(curr_po, iw, ih, float2(tc3Px.x,  tc12Px.y));
    float3 cS = sample_po_karis_bilinear(curr_po, iw, ih, float2(tc12Px.x, tc3Px.y));
    float wN = w12.x * w0.y, wW = w0.x * w12.y, wC = w12.x * w12.y, wE = w3.x * w12.y, wS = w12.x * w3.y;
    float3 crK = (cN * wN + cW * wW + cC * wC + cE * wE + cS * wS) / max(wN + wW + wC + wE + wS, 1e-5f);

    float3 crMin = float3(yMin, yccM1.y - 1.8f * yccSig.y, yccM1.z - 1.8f * yccSig.z);
    float3 crMax = float3(yMax, yccM1.y + 1.8f * yccSig.y, yccM1.z + 1.8f * yccSig.z);
    float3 polyK = max(ycocg_to_rgb(clamp(rgb_to_ycocg(max(crK, float3(0.0f))), crMin, crMax)), float3(0.0f));

    // 3-Tap Wronski Directional Edge-Tangent Refinement
    float2 tangStepPx = edgeTangent * 0.52f;
    float3 cT1 = sample_po_karis_bilinear(curr_po, iw, ih, unjitPos + tangStepPx);
    float3 cT2 = sample_po_karis_bilinear(curr_po, iw, ih, unjitPos - tangStepPx);
    float3 tangK = 0.50f * cC + 0.25f * (cT1 + cT2);
    float tangMix = 0.42f * anisoEff * clamp((scale.x - 0.65f) / 0.85f, 0.38f, 1.0f);
    float3 currSpatialK = mix(polyK, tangK, tangMix);
    float3 currSpatial = karis_inv(currSpatialK);

    // Anisotropic Lorentzian sub-pixel proximity weight
    float2 phaseOff = (unjitPos - (floor(unjitPos) + 0.5f)) * scale;
    float dPerp = dot(phaseOff, edgeNormal);
    float dTang = dot(phaseOff, edgeTangent);
    float anisoDist2 = dPerp * dPerp * 1.45f + dTang * dTang * (1.45f / (1.0f + 0.70f * anisoEff));
    float outHitWeight = 1.0f / (1.0f + 1.85f * anisoDist2);

    // 5-tap foreground depth dilation for crisp silhouette MVs
    float bestD = min(curr_po[uint(base.y) * iw + uint(base.x)].normal_depth.w, 1e6f);
    float worstD = bestD;
    int2 bestC = base;
    const int2 offs[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
    for (int i = 0; i < 4; ++i) {
        int2 p = clamp(base + offs[i], int2(0), mx);
        float d = min(curr_po[uint(p.y) * iw + uint(p.x)].normal_depth.w, 1e6f);
        if (d < bestD) { bestD = d; bestC = p; }
        worstD = max(worstD, d);
    }
    bool isEdge = (worstD - bestD) > max(0.14f * bestD, 0.08f);
    float2 mvPx = curr_mv[uint(bestC.y) * iw + uint(bestC.x)];
    float2 prevUV = uv + mvPx / inSize;
    float dCenter = isEdge ? bestD : min(curr_po[uint(base.y) * iw + uint(base.x)].normal_depth.w, 1e6f);

    bool valid = (u.jit_flags.z < 0.5f) && all(prevUV >= 0.0f) && all(prevUV <= 1.0f);
    float3 finalHDR = currSpatial;
    float newConf = max(outHitWeight, 0.25f);

    if (valid) {
        float4 h4 = sample_h4_catmull_rom(prev_hist, ow, oh, prevUV);
        float3 histHDR = h4.rgb;
        float histConf = clamp(h4.a, 0.0f, 16.0f);

        int2 pi = clamp(int2(floor(prevUV * inSize)), int2(0), mx);
        float pd = min(prev_nd[uint(pi.y) * iw + uint(pi.x)].w, 1e6f);
        float depthDisocc = clamp((abs(dCenter - pd) / max(0.12f * dCenter, 0.05f)) - 0.50f, 0.0f, 1.0f);

        float3 cYcc = rgb_to_ycocg(currSpatialK);
        float3 hYccRaw = rgb_to_ycocg(karis_fwd(histHDR));
        float lumaCurr = max(cYcc.x, 0.04f), lumaHist = max(hYccRaw.x, 0.04f), lumaMean = max(yccM1.x, 0.04f);
        float relDiff = abs(lumaCurr - lumaHist) / max(lumaCurr, lumaHist);
        float meanRelDiff = abs(lumaMean - lumaHist) / max(lumaMean, lumaHist);

        float preDisocc = max(depthDisocc, ctrlReset * 0.85f);
        float lockW = 0.0f;
        if (edgeLock > 0.15f && preDisocc < 0.25f) {
            float confGain = mix(0.45f, 1.0f, clamp((histConf - 0.5f) / 6.0f, 0.0f, 1.0f));
            lockW = smoothstep(0.15f, 0.65f, edgeLock) * (1.0f - smoothstep(0.05f, 0.25f, preDisocc))
                  * (1.0f - smoothstep(0.15f, 0.32f, meanRelDiff)) * confGain;
        }

        // Livingstone asymmetric Y/CoCg clamp + Hasinoff 2-band Wiener temporal merge
        float effGamma = clampGamma + 0.35f * lockW;
        float3 gammaVec = float3(effGamma, effGamma * 1.25f, effGamma * 1.25f);
        float3 vMin = yccM1 - gammaVec * yccSig;
        float3 vMax = yccM1 + gammaVec * yccSig;
        vMin.x = min(max(vMin.x, yMin), yccM1.x);
        vMax.x = max(min(vMax.x, yMax), yccM1.x);
        float3 hYccClamped = clamp(hYccRaw, vMin, vMax);

        float clampDist = length(hYccRaw - hYccClamped);
        float effRelDiff = mix(relDiff, meanRelDiff, 0.72f * lockW);
        float reactive = clamp(smoothstep(0.16f, 0.50f, effRelDiff) + smoothstep(0.05f, 0.22f, clampDist), 0.0f, 1.0f);
        float resetW = clamp(max(preDisocc, reactive * 0.88f), 0.0f, 1.0f);
        float effConf = histConf * (1.0f - resetW);

        float wSample = max(outHitWeight, max(0.07f, resetW * 0.92f)) * alphaScale;
        newConf = min(effConf + wSample, 14.0f);
        float alphaLow = clamp(wSample / max(newConf, 1e-4f), 0.035f, 0.96f);

        float3 currHF = cYcc - yccM1;
        float3 histHF = hYccClamped - yccM1;
        float hfDiff2 = dot(currHF - histHF, currHF - histHF);
        float wienerHF = clamp(hfDiff2 / (hfDiff2 + max(dot(yccSig, yccSig), 1e-4f) * hfWienerK), 0.0f, 0.75f);
        float alphaHigh = clamp(max(alphaLow, wienerHF * max(outHitWeight, 0.25f)), 0.04f, 0.96f);

        float activeLock = (edgeLock > 0.15f && resetW < 0.25f) ? (lockW * (1.0f - resetW * 4.0f)) : 0.0f;
        float lumaSpike = abs(cYcc.x - yccM1.x) / max(yccSig.x + 0.035f, 0.035f);
        float antiFlick = 1.0f - 0.26f * smoothstep(1.10f, 2.35f, lumaSpike) * (1.0f - resetW);
        alphaLow  = clamp(alphaLow  * (1.0f - 0.45f * activeLock) * antiFlick, 0.022f, 0.96f);
        alphaHigh = clamp(alphaHigh * (1.0f - 0.55f * activeLock) * antiFlick, 0.025f, 0.96f);

        float3 mergedLow = mix(hYccClamped, cYcc, alphaLow);
        float3 mergedHigh = mix(histHF, currHF, alphaHigh);
        float3 mergedYcc = clamp(yccM1 + mix(mergedLow - yccM1, mergedHigh, 0.55f), min(cYcc, hYccClamped), max(cYcc, hYccClamped));
        finalHDR = karis_inv(max(ycocg_to_rgb(mergedYcc), float3(0.0f)));
    }

    out_hist[gid.y * ow + gid.x] = half4(half3(clamp(finalHDR, 0.0f, 32.0f)), half(newConf));
}

kernel void kernel_copy_prev_nd(
    constant GpuNeuralParams& u [[buffer(0)]],
    device const GpuPixelOut* curr_po [[buffer(1)]],
    device float4* prev_nd [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint iw = u.dims.x, ih = u.dims.y;
    if (gid.x >= iw || gid.y >= ih) return;
    uint idx = gid.y * iw + gid.x;
    prev_nd[idx] = curr_po[idx].normal_depth;
}

kernel void kernel_tonemap_cas_sr(
    device const half4* src_sr [[buffer(0)]],
    device const GpuPostParams* pp_ptr [[buffer(1)]],
    device uchar4* dst_rgba [[buffer(2)]],
    device const uint* filmic_table [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    GpuPostParams pp = *pp_ptr;
    uint dw = pp.dims.z, dh = pp.dims.w;
    if (gid.x >= dw || gid.y >= dh) return;
    float exp_s = pp.tone_opts.x;
    float sharp = pp.tone_opts.y;
    int mode = int(pp.tone_opts.w + 0.5f);
    int ix = int(gid.x), iy = int(gid.y);
    int mw = int(dw) - 1, mh = int(dh) - 1;

    float3 col = lin_to_srgb3(gpu_tonemap(float3(src_sr[gid.y * dw + gid.x].rgb) * exp_s, mode, filmic_table));
    if (sharp > 1e-3f) {
        float3 n_c = lin_to_srgb3(gpu_tonemap(float3(src_sr[uint(max(iy - 1, 0)) * dw + gid.x].rgb) * exp_s, mode, filmic_table));
        float3 s_c = lin_to_srgb3(gpu_tonemap(float3(src_sr[uint(min(iy + 1, mh)) * dw + gid.x].rgb) * exp_s, mode, filmic_table));
        float3 w_c = lin_to_srgb3(gpu_tonemap(float3(src_sr[gid.y * dw + uint(max(ix - 1, 0))].rgb) * exp_s, mode, filmic_table));
        float3 e_c = lin_to_srgb3(gpu_tonemap(float3(src_sr[gid.y * dw + uint(min(ix + 1, mw))].rgb) * exp_s, mode, filmic_table));
        float3 mn = min(col, min(min(n_c, s_c), min(w_c, e_c)));
        float3 mx = max(col, max(max(n_c, s_c), max(w_c, e_c)));
        float3 amp = clamp(min(mn, 1.0f - mx) / max(mx, float3(1e-4f)), 0.0f, 1.0f);
        float3 w_cas = sqrt(amp) * (-mix(0.125f, 0.20f, clamp(sharp, 0.0f, 1.0f)));
        col = clamp((col + (n_c + s_c + w_c + e_c) * w_cas) / max(1.0f + 4.0f * w_cas, float3(1e-4f)), 0.0f, 1.0f);
    }
    float ign = fract(52.9829189f * fract(0.06711056f * float(gid.x) + 0.00583715f * float(gid.y))) - 0.5f;
    float3 q = clamp(col * 255.0f + ign, 0.0f, 255.0f);
    dst_rgba[gid.y * dw + gid.x] = uchar4(uchar(q.x), uchar(q.y), uchar(q.z), 255u);
}

// ── KERNELS 6–9: MetalRR v7 Ray Reconstruction (`7,080 B` 5-Bank Multi-Scale Diffuse + Specular KPCN + `65,536`-slot SHaRC) ──
inline void eval_kpcn_mlp(
    constant KPCNWeights& W,
    half4 x0, half4 x1, half4 x2, half4 x3,
    thread float outF[12]
) {
    half4 h[6];
    for (int g = 0; g < 6; ++g) {
        int r = g * 4;
        half4 acc;
        acc.x = dot(W.W1[r+0][0], x0) + dot(W.W1[r+0][1], x1) + dot(W.W1[r+0][2], x2) + dot(W.W1[r+0][3], x3);
        acc.y = dot(W.W1[r+1][0], x0) + dot(W.W1[r+1][1], x1) + dot(W.W1[r+1][2], x2) + dot(W.W1[r+1][3], x3);
        acc.z = dot(W.W1[r+2][0], x0) + dot(W.W1[r+2][1], x1) + dot(W.W1[r+2][2], x2) + dot(W.W1[r+2][3], x3);
        acc.w = dot(W.W1[r+3][0], x0) + dot(W.W1[r+3][1], x1) + dot(W.W1[r+3][2], x2) + dot(W.W1[r+3][3], x3);
        h[g] = sr_silu4(acc + W.B1[g]);
    }
    for (int g = 0; g < 3; ++g) {
        int r = g * 4;
        half4 acc;
        acc.x = dot(W.W2[r+0][0], h[0]) + dot(W.W2[r+0][1], h[1]) + dot(W.W2[r+0][2], h[2]) + dot(W.W2[r+0][3], h[3]) + dot(W.W2[r+0][4], h[4]) + dot(W.W2[r+0][5], h[5]);
        acc.y = dot(W.W2[r+1][0], h[0]) + dot(W.W2[r+1][1], h[1]) + dot(W.W2[r+1][2], h[2]) + dot(W.W2[r+1][3], h[3]) + dot(W.W2[r+1][4], h[4]) + dot(W.W2[r+1][5], h[5]);
        acc.z = dot(W.W2[r+2][0], h[0]) + dot(W.W2[r+2][1], h[1]) + dot(W.W2[r+2][2], h[2]) + dot(W.W2[r+2][3], h[3]) + dot(W.W2[r+2][4], h[4]) + dot(W.W2[r+2][5], h[5]);
        acc.w = dot(W.W2[r+3][0], h[0]) + dot(W.W2[r+3][1], h[1]) + dot(W.W2[r+3][2], h[2]) + dot(W.W2[r+3][3], h[3]) + dot(W.W2[r+3][4], h[4]) + dot(W.W2[r+3][5], h[5]);
        acc += W.B2[g];
        outF[r+0] = float(acc.x); outF[r+1] = float(acc.y);
        outF[r+2] = float(acc.z); outF[r+3] = float(acc.w);
    }
}

kernel void kernel_rr_sharc_pre(
    constant GpuNeuralParams& u [[buffer(0)]],
    device half4* world_hash [[buffer(1)]],
    device const GpuPixelOut* curr_po [[buffer(2)]],
    device const half4* in_diff [[buffer(3)]],
    device const half4* in_spec [[buffer(4)]],
    device const float4* wpos [[buffer(5)]],
    device half4* out_diff [[buffer(6)]],
    device half4* out_spec [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = u.dims.x, h = u.dims.y;
    if (gid.x >= w || gid.y >= h) return;
    uint idx = gid.y * w + gid.x;
    int2 mx = int2(int(w) - 1, int(h) - 1);
    int2 base = int2(gid);

    float4 d0f = float4(in_diff[idx]);
    float4 s0f = float4(in_spec[idx]);
    float3 diffIrr = d0f.rgb;
    float3 specIrr = s0f.rgb;
    float rough = clamp(curr_po[idx].albedo_rough.w, 0.0f, 1.0f);

    float3 dm1 = float3(0.0f), dm2 = float3(0.0f);
    float3 sm1 = float3(0.0f), sm2 = float3(0.0f);
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 p = clamp(base + int2(dx, dy), int2(0), mx);
            uint pi = uint(p.y) * w + uint(p.x);
            float3 dv = float3(in_diff[pi].rgb);
            float3 sv = float3(in_spec[pi].rgb);
            dm1 += dv; dm2 += dv * dv;
            sm1 += sv; sm2 += sv * sv;
        }
    }
    dm1 /= 9.0f; sm1 /= 9.0f;
    float3 dsd = sqrt(max(dm2 / 9.0f - dm1 * dm1, float3(0.0f)));
    float3 ssd = sqrt(max(sm2 / 9.0f - sm1 * sm1, float3(0.0f)));

    // 3x3 firefly clamp before KPCN & specular filter
    diffIrr = min(diffIrr, dm1 + 3.2f * dsd + 0.30f);
    float sk = mix(3.2f, 2.0f, smoothstep(0.08f, 0.35f, rough));
    specIrr = min(specIrr, sm1 + sk * ssd + 0.22f);

    // 65,536-slot World-Space 3D Hash Irradiance Cache (`SHaRC`-lite, active in multi-frame temporal mode only)
    float4 wp = wpos[idx];
    if (u.jit_flags.z < 0.5f && wp.w > 0.5f) {
        float3 n0 = normalize(curr_po[idx].normal_depth.xyz + float3(1e-5f));
        uint hIdx = world_hash_key(wp.xyz, n0);
        float4 cached = float4(world_hash[hIdx]);
        float spp = max(d0f.a, 1.0f);
        if (cached.a > 1.5f && spp <= 8.0f) {
            float cw = clamp((cached.a / 12.0f) * (1.0f - spp / 12.0f), 0.0f, 0.45f);
            diffIrr = mix(diffIrr, cached.rgb, cw);
        }
        float nw = min(cached.a + 1.0f, 16.0f);
        float upd = (cached.a < 0.5f) ? 1.0f : (1.0f / nw);
        world_hash[hIdx] = half4(half3(clamp(mix(cached.rgb, diffIrr, upd), 0.0f, 24.0f)), half(nw));
    }

    out_diff[idx] = half4(half3(clamp(diffIrr, 0.0f, 24.0f)), half(d0f.a));
    out_spec[idx] = half4(half3(clamp(specIrr, 0.0f, 24.0f)), half(s0f.a));
}

kernel void kernel_rr_kpcn_diffuse(
    constant GpuNeuralParams& u [[buffer(0)]],
    constant KPCNWeights* W [[buffer(1)]],
    device const GpuPixelOut* curr_po [[buffer(2)]],
    device const half4* in_irrad [[buffer(3)]],
    device half4* out_irrad [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = u.dims.x, h = u.dims.y;
    if (gid.x >= w || gid.y >= h) return;
    uint idx = gid.y * w + gid.x;

    int stepSize = max(int(u.jit_flags.w + 0.5f), 1);
    int passIdx = (stepSize <= 1) ? 0 : ((stepSize <= 2) ? 1 : 2);
    float4 c0Full = float4(in_irrad[idx]);
    float3 c0 = c0Full.rgb;
    float histN = c0Full.a;
    GpuPixelOut po0 = curr_po[idx];
    float d0 = min(po0.normal_depth.w, 1e6f);
    if (d0 >= 1e5f) {
        out_irrad[idx] = half4(half3(c0), half(histN));
        return;
    }
    float3 n0 = normalize(po0.normal_depth.xyz + float3(1e-5f));
    float rough = clamp(po0.albedo_rough.w, 0.0f, 1.0f);
    float var0 = max(po0.meta.x, 0.0025f);
    uint oid0 = as_type<uint>(po0.meta.y);

    int2 base = int2(gid);
    int2 mx = int2(int(w) - 1, int(h) - 1);
    float3 tapYcc[9];
    float tapGeo[9], tapDLum[9];
    float3 m1Log = float3(0.0f), m2Log = float3(0.0f);

    float3 c0Ycc = rgb_to_ycocg(c0);
    float l0 = c0Ycc.x;

    int k = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 p = clamp(base + int2(dx, dy) * stepSize, int2(0), mx);
            uint pi = uint(p.y) * w + uint(p.x);
            float3 c1 = float3(in_irrad[pi].rgb);
            GpuPixelOut po1 = curr_po[pi];
            float d1 = min(po1.normal_depth.w, 1e6f);
            float3 n1 = normalize(po1.normal_depth.xyz + float3(1e-5f));
            uint oid1 = as_type<uint>(po1.meta.y);

            float3 ycc1 = rgb_to_ycocg(c1);
            float wD = exp(-abs(d0 - d1) / max(0.06f * d0 * float(stepSize), 0.015f));
            float wN = pow(max(dot(n0, n1), 0.0f), 32.0f);
            float wId = (oid0 == oid1) ? 1.0f : 0.15f;

            tapYcc[k] = ycc1;
            tapGeo[k] = (dx == 0 && dy == 0) ? 1.0f : max(wD * wN * wId, 1e-4f);
            tapDLum[k] = (dx == 0 && dy == 0) ? 0.0f : abs(l0 - ycc1.x);
            float3 lv = safe_log_hdr(c1);
            m1Log += lv; m2Log += lv * lv;
            k++;
        }
    }
    m1Log /= 9.0f;
    float3 sdLog = sqrt(max(m2Log / 9.0f - m1Log * m1Log, float3(0.0f)));

    // Per-scale trained 16 -> 24 -> 12 half4 KPCN (banks 0, 1, 2 for step 1, 2, 4)
    float3 lCurr = safe_log_hdr(c0);
    half4 x0 = half4(half(lCurr.r), half(lCurr.g), half(lCurr.b), half(sqrt(var0)));
    half4 x1 = half4(half(min(histN / 24.0f, 16.0f)), half(float(passIdx) * 0.5f), half(m1Log.r), half(m1Log.g));
    half4 x2 = half4(half(m1Log.b), half(sdLog.r), half(sdLog.g), half(sdLog.b));
    half4 x3 = half4(half(rough), 1.0h, half(min(d0 * 0.1f, 100.0f)), half(min(l0, 24.0f)));

    float outF[12];
    eval_kpcn_mlp(W[passIdx], x0, x1, x2, x3, outF);

    float sigmaLum = max(1.85f * sqrt(var0), 0.09f) * exp(clamp(outF[9], -2.0f, 2.5f));
    float sigmaChr = sigmaLum * 2.3f * exp(clamp(outF[10], -1.5f, 2.0f));
    float geoPow = exp(clamp(outF[11], -1.5f, 1.5f));

    float maxLogit = outF[0];
    for (int i = 1; i < 9; ++i) maxLogit = max(maxLogit, outF[i]);

    float lumOut = 0.0f, lumWSum = 0.0f, chrWSum = 0.0f;
    float2 chrOut = float2(0.0f);
    for (int i = 0; i < 9; ++i) {
        float kPred = exp(clamp(outF[i] - maxLogit, -10.0f, 0.0f));
        float wG = (i == 4) ? 1.0f : pow(tapGeo[i], geoPow);
        float wL = (i == 4) ? 1.0f : exp(-tapDLum[i] / sigmaLum);
        float wC = (i == 4) ? 1.0f : exp(-tapDLum[i] / sigmaChr);
        float wl = kPred * wG * wL;
        float wc = kPred * wG * wC;
        lumOut += tapYcc[i].x * wl;  lumWSum += wl;
        chrOut += tapYcc[i].yz * wc; chrWSum += wc;
    }

    float3 filtered = max(ycocg_to_rgb(float3(lumOut / max(lumWSum, 1e-5f), chrOut / max(chrWSum, 1e-5f))), float3(0.0f));
    out_irrad[idx] = half4(half3(clamp(filtered, 0.0f, 24.0f)), half(histN));
}

kernel void kernel_rr_spec_filter(
    constant GpuNeuralParams& u [[buffer(0)]],
    constant KPCNWeights* W [[buffer(1)]],
    device const GpuPixelOut* curr_po [[buffer(2)]],
    device const half4* in_spec [[buffer(3)]],
    device half4* out_spec [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = u.dims.x, h = u.dims.y;
    if (gid.x >= w || gid.y >= h) return;
    uint idx = gid.y * w + gid.x;

    float4 c0Full = float4(in_spec[idx]);
    float3 c0 = c0Full.rgb;
    float hitDist = c0Full.a;
    GpuPixelOut po0 = curr_po[idx];
    float d0 = min(po0.normal_depth.w, 1e6f);
    float rough = clamp(po0.albedo_rough.w, 0.0f, 1.0f);
    int stepSize = max(int(u.jit_flags.w + 0.5f), 1);
    int passIdx = (stepSize <= 1) ? 3 : 4;

    // Keep mirrors razor-sharp!
    if (d0 >= 1e5f || rough < 0.08f) {
        out_spec[idx] = half4(c0Full);
        return;
    }

    float3 n0 = normalize(po0.normal_depth.xyz + float3(1e-5f));
    float var0 = max(po0.meta.x, 0.002f);
    float physFoot = clamp(rough * rough * (0.45f + 0.55f * min(hitDist, 4.0f)), 0.05f, 1.0f);
    float baseSigmaL = max(1.5f * sqrt(var0) * (0.6f + 1.2f * physFoot), 0.08f);
    float nPow = mix(96.0f, 20.0f, rough);
    float l0 = luma(c0);

    int2 base = int2(gid);
    int2 mx = int2(int(w) - 1, int(h) - 1);
    float3 tapYcc[9];
    float tapGeo[9], tapDLum[9];
    float3 m1Log = float3(0.0f), m2Log = float3(0.0f);

    int k = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 p = clamp(base + int2(dx, dy) * stepSize, int2(0), mx);
            uint pi = uint(p.y) * w + uint(p.x);
            float3 s1 = float3(in_spec[pi].rgb);
            GpuPixelOut po1 = curr_po[pi];
            float d1 = min(po1.normal_depth.w, 1e6f);
            float3 n1 = normalize(po1.normal_depth.xyz + float3(1e-5f));
            float r1 = clamp(po1.albedo_rough.w, 0.0f, 1.0f);
            float wD = exp(-abs(d0 - d1) / max(0.05f * d0 * float(stepSize), 0.015f));
            float wN = pow(max(dot(n0, n1), 0.0f), nPow);
            float wR = exp(-abs(rough - r1) / 0.12f);
            tapYcc[k] = rgb_to_ycocg(s1);
            tapGeo[k] = (dx == 0 && dy == 0) ? 1.0f : max(wD * wN * wR, 1e-4f);
            tapDLum[k] = (dx == 0 && dy == 0) ? 0.0f : abs(l0 - luma(s1));
            float3 lv = safe_log_hdr(s1);
            m1Log += lv; m2Log += lv * lv;
            k++;
        }
    }
    m1Log /= 9.0f;
    float3 sdLog = sqrt(max(m2Log / 9.0f - m1Log * m1Log, float3(0.0f)));

    // Per-scale trained 16 -> 24 -> 12 half4 Specular KPCN (banks 3, 4 for step 1, 2)
    float3 lCurr = safe_log_hdr(c0);
    half4 x0 = half4(half(lCurr.r), half(lCurr.g), half(lCurr.b), half(sqrt(var0)));
    half4 x1 = half4(half(min(hitDist, 8.0f) * 0.125f), half(physFoot), half(m1Log.r), half(m1Log.g));
    half4 x2 = half4(half(m1Log.b), half(sdLog.r), half(sdLog.g), half(sdLog.b));
    half4 x3 = half4(half(rough), half(float(stepSize) * 0.5f), half(min(d0 * 0.1f, 100.0f)), half(min(l0, 24.0f)));

    float outF[12];
    eval_kpcn_mlp(W[passIdx], x0, x1, x2, x3, outF);

    float sigmaL = baseSigmaL * exp(clamp(outF[9], -2.0f, 2.5f));
    float geoPow = exp(clamp(outF[10], -1.5f, 1.5f));
    float sigmaC = sigmaL * exp(clamp(outF[11], -1.5f, 2.5f));

    float maxLogit = outF[0];
    for (int i = 1; i < 9; ++i) maxLogit = max(maxLogit, outF[i]);

    float lumOut = 0.0f, lumWSum = 0.0f, chrWSum = 0.0f;
    float2 chrOut = float2(0.0f);
    for (int i = 0; i < 9; ++i) {
        float kPred = exp(clamp(outF[i] - maxLogit, -10.0f, 0.0f));
        float wG = (i == 4) ? 1.0f : pow(tapGeo[i], geoPow);
        float wL = (i == 4) ? 1.0f : exp(-tapDLum[i] / sigmaL);
        float wC = (i == 4) ? 1.0f : exp(-tapDLum[i] / sigmaC);
        float wl = kPred * wG * wL;
        float wc = kPred * wG * wC;
        lumOut += tapYcc[i].x * wl;  lumWSum += wl;
        chrOut += tapYcc[i].yz * wc; chrWSum += wc;
    }

    float3 filtered = max(ycocg_to_rgb(float3(lumOut / max(lumWSum, 1e-5f), chrOut / max(chrWSum, 1e-5f))), float3(0.0f));
    out_spec[idx] = half4(half3(clamp(filtered, 0.0f, 24.0f)), half(hitDist));
}

kernel void kernel_rr_remod(
    constant GpuNeuralParams& u [[buffer(0)]],
    device const half4* diff_irrad [[buffer(1)]],
    device const half4* spec_irrad [[buffer(2)]],
    device const half4* diff_alb [[buffer(3)]],
    device const half4* spec_alb [[buffer(4)]],
    device const half4* emit_buf [[buffer(5)]],
    device GpuPixelOut* out_buf [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = u.dims.x, h = u.dims.y;
    if (gid.x >= w || gid.y >= h) return;
    uint idx = gid.y * w + gid.x;

    float4 da = float4(diff_alb[idx]);
    float4 sa = float4(spec_alb[idx]);
    // Sky/background or delta-lobe (pure mirror/glass/emissive) bypasses denoising verbatim!
    if (da.a < 0.5f || sa.a > 0.5f) return;

    float3 dIrr = float3(diff_irrad[idx].rgb);
    float3 sIrr = float3(spec_irrad[idx].rgb);
    float3 em = float3(emit_buf[idx].rgb);
    float3 beauty = max(dIrr * da.rgb + sIrr * sa.rgb + em, float3(0.0f));
    out_buf[idx].beauty_alpha.xyz = beauty;
}
