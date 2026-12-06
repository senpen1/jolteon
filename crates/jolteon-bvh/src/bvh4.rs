//! 16-bin Centroid SAH BVH2 + Karras-Aila pre-splits -> uncompressed 128-byte `BVH4` + WiVe
//! octant traversal permutations (`Fuetterling et al. 2017`).

use crate::{F32x4, Tri4SoA, TriHit, WoopRay};
use jolteon_ir::{Aabb, Mat4, Ray, Scene, Vec2, Vec3};

const NUM_BINS: usize = 16;
const LEAF_BIT: u32 = 1 << 31;
const EMPTY_CHILD: u32 = u32::MAX;
/// Conservative slab tmax inflation `1 + 3 * gamma(3)` for watertight AABB traversal (Woop 2013).
const SLAB_PAD: f32 = 1.000_000_6;

#[inline(always)]
fn oct_encode_normal(n: Vec3) -> [i16; 2] {
    let l1 = n.x.abs() + n.y.abs() + n.z.abs();
    let inv = if l1 > 1e-12 { 1.0 / l1 } else { 0.0 };
    let mut x = n.x * inv;
    let mut y = n.y * inv;
    if n.z < 0.0 {
        let ox = (1.0 - y.abs()).copysign(x);
        let oy = (1.0 - x.abs()).copysign(y);
        x = ox;
        y = oy;
    }
    [
        (x.clamp(-1.0, 1.0) * 32767.0).round() as i16,
        (y.clamp(-1.0, 1.0) * 32767.0).round() as i16,
    ]
}

#[inline(always)]
fn oct_decode_normal(o: [i16; 2]) -> Vec3 {
    let x = o[0] as f32 * (1.0 / 32767.0);
    let y = o[1] as f32 * (1.0 / 32767.0);
    let z = 1.0 - x.abs() - y.abs();
    let (rx, ry) = if z < 0.0 {
        ((1.0 - y.abs()).copysign(x), (1.0 - x.abs()).copysign(y))
    } else {
        (x, y)
    };
    Vec3::new(rx, ry, z).normalize()
}

/// Ultra-compact 16-byte indexed triangle reference (10.5× smaller than the legacy 168 B struct!).
/// Stores octahedral-encoded geometric normal `[i16; 2]`; vertex positions/normals/UVs/tangents
/// are fetched on demand from `Scene::meshes` ONLY on ray hits.
#[derive(Clone, Copy, Debug)]
pub struct WorldTri {
    pub obj_idx: u32,
    pub local_tri_idx: u32,
    pub mat_idx: u32,
    pub geom_n_oct: [i16; 2],
}

const _: () = assert!(std::mem::size_of::<WorldTri>() == 16);

impl WorldTri {
    #[inline(always)]
    pub fn geom_normal(&self) -> Vec3 {
        oct_decode_normal(self.geom_n_oct)
    }

    #[inline(always)]
    pub fn is_shadow_catcher(&self, scene: &Scene) -> bool {
        scene.objects[self.obj_idx as usize].is_shadow_catcher
    }
    #[inline(always)]
    pub fn positions(&self, scene: &Scene) -> (Vec3, Vec3, Vec3) {
        let obj = &scene.objects[self.obj_idx as usize];
        let mesh = &scene.meshes[obj.mesh_idx];
        let [i0, i1, i2] = mesh.indices[self.local_tri_idx as usize];
        let m = obj.transform;
        (
            m.transform_point(mesh.positions[i0 as usize]),
            m.transform_point(mesh.positions[i1 as usize]),
            m.transform_point(mesh.positions[i2 as usize]),
        )
    }

    #[inline(always)]
    pub fn interp_uv(&self, scene: &Scene, u: f32, v: f32) -> Vec2 {
        let obj = &scene.objects[self.obj_idx as usize];
        let mesh = &scene.meshes[obj.mesh_idx];
        let [i0, i1, i2] = mesh.indices[self.local_tri_idx as usize];
        let wb = (1.0 - u - v).max(0.0);
        let uv0 = mesh.uvs.get(i0 as usize).copied().unwrap_or(Vec2::ZERO);
        let uv1 = mesh.uvs.get(i1 as usize).copied().unwrap_or(Vec2::ZERO);
        let uv2 = mesh.uvs.get(i2 as usize).copied().unwrap_or(Vec2::ZERO);
        Vec2::new(
            uv0.x * wb + uv1.x * u + uv2.x * v,
            uv0.y * wb + uv1.y * u + uv2.y * v,
        )
    }

    /// Fast world-space shading normal + UV fetch (skips tangent fetch/transform when no normal map is used).
    #[inline]
    pub fn interp_normal_uv(&self, scene: &Scene, u: f32, v: f32) -> (Vec3, Vec2) {
        let obj = &scene.objects[self.obj_idx as usize];
        let mesh = &scene.meshes[obj.mesh_idx];
        let [i0, i1, i2] = mesh.indices[self.local_tri_idx as usize];
        let (i0, i1, i2) = (i0 as usize, i1 as usize, i2 as usize);
        let wb = (1.0 - u - v).max(0.0);
        let interp_n = match (mesh.normals.get(i0), mesh.normals.get(i1), mesh.normals.get(i2)) {
            (Some(&n0), Some(&n1), Some(&n2)) => {
                Mat4::transform_normal_with_inv(obj.inv_transform, n0 * wb + n1 * u + n2 * v)
            }
            _ => self.geom_normal(),
        };
        let uv = if mesh.uvs.is_empty() {
            Vec2::ZERO
        } else {
            let uv0 = mesh.uvs.get(i0).copied().unwrap_or(Vec2::ZERO);
            let uv1 = mesh.uvs.get(i1).copied().unwrap_or(Vec2::ZERO);
            let uv2 = mesh.uvs.get(i2).copied().unwrap_or(Vec2::ZERO);
            Vec2::new(uv0.x * wb + uv1.x * u + uv2.x * v, uv0.y * wb + uv1.y * u + uv2.y * v)
        };
        (interp_n, uv)
    }

    /// Fetch and interpolate world-space shading normal, UV, and tangent on demand for a hit triangle.
    #[inline]
    pub fn interp_shading(&self, scene: &Scene, u: f32, v: f32) -> (Vec3, Vec2, [f32; 4]) {
        let obj = &scene.objects[self.obj_idx as usize];
        let mesh = &scene.meshes[obj.mesh_idx];
        let [i0, i1, i2] = mesh.indices[self.local_tri_idx as usize];
        let (i0, i1, i2) = (i0 as usize, i1 as usize, i2 as usize);
        let wb = (1.0 - u - v).max(0.0);

        let inv_m = obj.inv_transform;
        let local_n = match (mesh.normals.get(i0), mesh.normals.get(i1), mesh.normals.get(i2)) {
            (Some(&n0), Some(&n1), Some(&n2)) => n0 * wb + n1 * u + n2 * v,
            _ => return (self.geom_normal(), self.interp_uv(scene, u, v), [1.0, 0.0, 0.0, 1.0]),
        };
        let interp_n = Mat4::transform_normal_with_inv(inv_m, local_n);

        let uv0 = mesh.uvs.get(i0).copied().unwrap_or(Vec2::ZERO);
        let uv1 = mesh.uvs.get(i1).copied().unwrap_or(Vec2::ZERO);
        let uv2 = mesh.uvs.get(i2).copied().unwrap_or(Vec2::ZERO);
        let uv = Vec2::new(
            uv0.x * wb + uv1.x * u + uv2.x * v,
            uv0.y * wb + uv1.y * u + uv2.y * v,
        );

        let tan = match (mesh.tangents.get(i0), mesh.tangents.get(i1), mesh.tangents.get(i2)) {
            (Some(&t0), Some(&t1), Some(&t2)) => {
                let lt = Vec3::new(
                    t0[0] * wb + t1[0] * u + t2[0] * v,
                    t0[1] * wb + t1[1] * u + t2[1] * v,
                    t0[2] * wb + t1[2] * u + t2[2] * v,
                );
                let wt = obj.transform.transform_vector(lt).normalize();
                [wt.x, wt.y, wt.z, t0[3]]
            }
            _ => [1.0, 0.0, 0.0, 1.0],
        };
        (interp_n, uv, tan)
    }

    /// Fetch per-vertex world normals, UVs, and world tangents (used by GPU upload).
    #[inline]
    pub fn vertex_attrs(&self, scene: &Scene) -> ([Vec3; 3], [Vec2; 3], [[f32; 4]; 3]) {
        let obj = &scene.objects[self.obj_idx as usize];
        let mesh = &scene.meshes[obj.mesh_idx];
        let [i0, i1, i2] = mesh.indices[self.local_tri_idx as usize];
        let m = obj.transform;
        let inv_m = obj.inv_transform;
        let n = |idx: u32| {
            mesh.normals
                .get(idx as usize)
                .map(|&v| Mat4::transform_normal_with_inv(inv_m, v))
                .unwrap_or_else(|| self.geom_normal())
        };
        let uv = |idx: u32| mesh.uvs.get(idx as usize).copied().unwrap_or(Vec2::ZERO);
        let t = |idx: u32| {
            mesh.tangents
                .get(idx as usize)
                .map(|&tv| {
                    let wv = m.transform_vector(Vec3::new(tv[0], tv[1], tv[2])).normalize();
                    [wv.x, wv.y, wv.z, tv[3]]
                })
                .unwrap_or([1.0, 0.0, 0.0, 1.0])
        };
        ([n(i0), n(i1), n(i2)], [uv(i0), uv(i1), uv(i2)], [t(i0), t(i1), t(i2)])
    }
}

/// Cache-line aligned 128-byte `BVH4` node with 8-byte WiVe octant permutation table.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(64))]
pub struct Bvh4Node {
    pub min_x: [f32; 4], pub max_x: [f32; 4],
    pub min_y: [f32; 4], pub max_y: [f32; 4],
    pub min_z: [f32; 4], pub max_z: [f32; 4], // 96 B
    /// Bit 31 set => leaf: `offset = (child & 0x7FFF_FFFF) >> 8`, `count = child & 0xFF` (Tri4 blocks).
    /// `u32::MAX` => empty slot.
    pub child: [u32; 4],                     // 16 B
    /// WiVe 8 octants: each byte packs 4 child indices (2 bits each, LSB = nearest).
    pub octant_perm: [u8; 8],                // 8 B
    pub _pad: [u8; 8],                       // 8 B -> 128 B exact
}

const _: () = assert!(std::mem::size_of::<Bvh4Node>() == 128);

impl Default for Bvh4Node {
    fn default() -> Self {
        Self {
            min_x: [f32::INFINITY; 4], max_x: [f32::NEG_INFINITY; 4],
            min_y: [f32::INFINITY; 4], max_y: [f32::NEG_INFINITY; 4],
            min_z: [f32::INFINITY; 4], max_z: [f32::NEG_INFINITY; 4],
            child: [EMPTY_CHILD; 4],
            octant_perm: [0b11_10_01_00; 8],
            _pad: [0; 8],
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SceneHit {
    pub t: f32,
    pub u: f32,
    pub v: f32,
    pub tri_idx: u32,
}

/// Complete scene acceleration structure (`BVH4` + `Tri4SoA` + world-space triangle data).
#[derive(Clone, Debug)]
pub struct SceneBvh {
    pub nodes: Vec<Bvh4Node>,
    pub tri4s: Vec<Tri4SoA>,
    pub tris: Vec<WorldTri>,
    pub root: u32,
    pub bounds: Aabb,
    pub pre_split_added: usize,
}

#[derive(Clone, Copy)]
struct PrimRef {
    bounds: Aabb,
    prim_id: u32,
}

impl PrimRef {
    #[inline(always)]
    fn centroid(&self) -> Vec3 {
        self.bounds.center()
    }
}

/// Compact 32-byte temporary BVH2 node (bit 31 of `right_or_count` marks a leaf).
struct Bvh2Node {
    bounds: Aabb,
    left_or_offset: u32,
    right_or_count: u32,
}

impl Bvh2Node {
    #[inline(always)]
    fn new_leaf(bounds: Aabb, offset: u32, count: u32) -> Self {
        Self { bounds, left_or_offset: offset, right_or_count: LEAF_BIT | count }
    }
    #[inline(always)]
    fn new_internal(bounds: Aabb, left: u32, right: u32) -> Self {
        Self { bounds, left_or_offset: left, right_or_count: right }
    }
    #[inline(always)]
    fn is_leaf(&self) -> bool { (self.right_or_count & LEAF_BIT) != 0 }
    #[inline(always)]
    fn prim_offset(&self) -> u32 { self.left_or_offset }
    #[inline(always)]
    fn prim_count(&self) -> u32 { self.right_or_count & !LEAF_BIT }
    #[inline(always)]
    fn left(&self) -> u32 { self.left_or_offset }
    #[inline(always)]
    fn right(&self) -> u32 { self.right_or_count }
}

impl SceneBvh {
    /// Build `BVH4` + `Tri4SoA` from all visible scene objects (respecting collision-hull and LOD filters).
    pub fn build(scene: &Scene, include_hulls: bool, lod_level: u8) -> Self {
        let mut est_tris = 0usize;
        for obj in &scene.objects {
            if !obj.visible || (obj.is_collision_hull && !include_hulls) || obj.lod_level != lod_level {
                continue;
            }
            if let Some(m) = scene.meshes.get(obj.mesh_idx) {
                est_tris += m.indices.len();
            }
        }
        let large_scene = est_tris > 500_000;
        let mut tris = Vec::with_capacity(est_tris);
        let mut refs: Vec<PrimRef> = if large_scene {
            Vec::new()
        } else {
            Vec::with_capacity(if est_tris > 200_000 { est_tris } else { est_tris + est_tris / 8 })
        };
        let mut large_bounds: Vec<Aabb> = if large_scene {
            Vec::with_capacity(est_tris)
        } else {
            Vec::new()
        };
        let mut scene_bounds = Aabb::EMPTY;

        for (obj_idx, obj) in scene.objects.iter().enumerate() {
            if !obj.visible { continue; }
            if obj.is_collision_hull && !include_hulls { continue; }
            if obj.lod_level != lod_level { continue; }
            let Some(mesh) = scene.meshes.get(obj.mesh_idx) else { continue };
            let m = obj.transform;
            let mat_cap = scene.materials.len().saturating_sub(1) as u32;
            for (ti, &[i0, i1, i2]) in mesh.indices.iter().enumerate() {
                let (i0, i1, i2) = (i0 as usize, i1 as usize, i2 as usize);
                if i0 >= mesh.positions.len() || i1 >= mesh.positions.len() || i2 >= mesh.positions.len() {
                    continue;
                }
                let p0 = m.transform_point(mesh.positions[i0]);
                let p1 = m.transform_point(mesh.positions[i1]);
                let p2 = m.transform_point(mesh.positions[i2]);
                let cross = (p1 - p0).cross(p2 - p0);
                let area2 = cross.len();
                if area2 < 1e-12 { continue; }
                let geom_normal = cross * (1.0 / area2);

                let mat_idx = obj.material_override
                    .or_else(|| mesh.tri_materials.get(ti).copied())
                    .unwrap_or(0)
                    .min(mat_cap);

                let prim_id = tris.len() as u32;
                tris.push(WorldTri {
                    obj_idx: obj_idx as u32,
                    local_tri_idx: ti as u32,
                    mat_idx,
                    geom_n_oct: oct_encode_normal(geom_normal),
                });
                let mut b = Aabb::EMPTY;
                b.grow_point(p0); b.grow_point(p1); b.grow_point(p2);
                scene_bounds.grow_aabb(b);
                if large_scene {
                    large_bounds.push(b);
                } else {
                    refs.push(PrimRef { bounds: b, prim_id });
                }
            }
        }

        if tris.is_empty() {
            return Self {
                nodes: Vec::new(),
                tri4s: Vec::new(),
                tris,
                root: EMPTY_CHILD,
                bounds: Aabb::EMPTY,
                pre_split_added: 0,
            };
        }

        let (pre_split_added, root2, bvh2_nodes, leaf_prims) = if large_scene {
            // Parallel in-place >500K-tri builder: partitions `prim_ids` directly with precomputed
            // triangle AABBs (zero redundant per-level vertex transforms and zero `leaf_prims` copy).
            let mut prim_ids: Vec<u32> = (0..tris.len() as u32).collect();
            let (r, bvh2_nodes) = build_bvh2_indexed_par(&mut prim_ids, 0, &large_bounds, 0, 16);
            drop(large_bounds);
            (0usize, r, bvh2_nodes, prim_ids)
        } else {
            let ps = if tris.len() <= 200_000 {
                karras_aila_presplit(scene, &tris, &mut refs, scene_bounds)
            } else {
                0
            };
            let leaf_max = if refs.len() > 200_000 { 8 } else { 4 };
            let (r, bn, lp) = build_bvh2_par(&mut refs, 0, leaf_max);
            drop(refs);
            (ps, r, bn, lp)
        };

        // Collapse BVH2 -> uncompressed 128 B BVH4 + WiVe octant permutations + Tri4SoA leaves
        // Pre-compute exact Tri4SoA & tight BVH4 node counts so neither Vec ever doubles!
        let mut exact_tri4_cap = 0usize;
        let mut internal_bvh2 = 0usize;
        for n in &bvh2_nodes {
            if n.is_leaf() {
                exact_tri4_cap += (n.prim_count() as usize + 3) / 4;
            } else {
                internal_bvh2 += 1;
            }
        }
        let mut nodes = Vec::with_capacity(((internal_bvh2 * 3) / 5).max(16));
        let mut tri4s = Vec::with_capacity(exact_tri4_cap);
        let root = collapse_to_bvh4(root2, &bvh2_nodes, &leaf_prims, scene, &tris, &mut nodes, &mut tri4s);
        drop(bvh2_nodes);
        drop(leaf_prims);

        Self {
            nodes,
            tri4s,
            tris,
            root,
            bounds: scene_bounds,
            pre_split_added,
        }
    }

    #[inline]
    pub fn intersect_closest(&self, ray: &Ray) -> Option<SceneHit> {
        if self.root == EMPTY_CHILD { return None; }
        let wr = WoopRay::from_ray(ray);
        let mut t_max = ray.t_max;
        let mut best: Option<TriHit> = None;

        if (self.root & LEAF_BIT) != 0 {
            self.intersect_leaf(self.root, &wr, &mut t_max, &mut best);
            return best.map(|h| SceneHit { t: h.t, u: h.u, v: h.v, tri_idx: h.prim_id });
        }

        let idx = F32x4::splat(wr.inv_dir.x);
        let idy = F32x4::splat(wr.inv_dir.y);
        let idz = F32x4::splat(wr.inv_dir.z);
        let nox = F32x4::splat(-wr.origin.x * wr.inv_dir.x);
        let noy = F32x4::splat(-wr.origin.y * wr.inv_dir.y);
        let noz = F32x4::splat(-wr.origin.z * wr.inv_dir.z);
        let tmin_v = F32x4::splat(wr.t_min);
        let pad_v = F32x4::splat(SLAB_PAD);

        let mut stack = [(0u32, 0.0f32); 64];
        let mut sp = 1usize;
        stack[0] = (self.root, wr.t_min);

        while sp > 0 {
            sp -= 1;
            let (node_ref, node_t) = stack[sp];
            if node_t > t_max { continue; }

            if (node_ref & LEAF_BIT) != 0 {
                self.intersect_leaf(node_ref, &wr, &mut t_max, &mut best);
                continue;
            }

            let node = &self.nodes[node_ref as usize];
            let tmax_v = F32x4::splat(t_max);

            let tx1 = F32x4::from_array(node.min_x).fma(idx, nox);
            let tx2 = F32x4::from_array(node.max_x).fma(idx, nox);
            let ty1 = F32x4::from_array(node.min_y).fma(idy, noy);
            let ty2 = F32x4::from_array(node.max_y).fma(idy, noy);
            let tz1 = F32x4::from_array(node.min_z).fma(idz, noz);
            let tz2 = F32x4::from_array(node.max_z).fma(idz, noz);

            let tenter = tx1.min(tx2).max(ty1.min(ty2)).max(tz1.min(tz2)).max(tmin_v);
            let texit = tx1.max(tx2).min(ty1.max(ty2)).min(tz1.max(tz2)).mul(pad_v).min(tmax_v);
            let mask = tenter.le_mask(texit);
            if mask == 0 { continue; }

            let tenter_arr = tenter.to_array();
            // Push farthest-to-nearest according to WiVe octant permutation so nearest pops first!
            let perm = node.octant_perm[wr.octant];
            for k in (0..4).rev() {
                let slot = ((perm >> (k * 2)) & 3) as usize;
                if (mask & (1 << slot)) != 0 {
                    let ch = node.child[slot];
                    if ch != EMPTY_CHILD && sp < 64 {
                        stack[sp] = (ch, tenter_arr[slot]);
                        sp += 1;
                    }
                }
            }
        }

        best.map(|h| SceneHit { t: h.t, u: h.u, v: h.v, tri_idx: h.prim_id })
    }

    /// Fast early-exit shadow / occlusion query (FMA slabs + nearest-first octant traversal).
    #[inline]
    pub fn intersect_occluded(&self, ray: &Ray) -> bool {
        if self.root == EMPTY_CHILD { return false; }
        let wr = WoopRay::from_ray(ray);
        let t_max = ray.t_max;

        if (self.root & LEAF_BIT) != 0 {
            return self.occluded_leaf(self.root, &wr, t_max);
        }

        let idx = F32x4::splat(wr.inv_dir.x);
        let idy = F32x4::splat(wr.inv_dir.y);
        let idz = F32x4::splat(wr.inv_dir.z);
        let nox = F32x4::splat(-wr.origin.x * wr.inv_dir.x);
        let noy = F32x4::splat(-wr.origin.y * wr.inv_dir.y);
        let noz = F32x4::splat(-wr.origin.z * wr.inv_dir.z);
        let tmin_v = F32x4::splat(wr.t_min);
        let tmax_v = F32x4::splat(t_max);
        let pad_v = F32x4::splat(SLAB_PAD);

        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        stack[0] = self.root;

        while sp > 0 {
            sp -= 1;
            let node_ref = stack[sp];
            if (node_ref & LEAF_BIT) != 0 {
                if self.occluded_leaf(node_ref, &wr, t_max) { return true; }
                continue;
            }
            let node = &self.nodes[node_ref as usize];
            let tx1 = F32x4::from_array(node.min_x).fma(idx, nox);
            let tx2 = F32x4::from_array(node.max_x).fma(idx, nox);
            let ty1 = F32x4::from_array(node.min_y).fma(idy, noy);
            let ty2 = F32x4::from_array(node.max_y).fma(idy, noy);
            let tz1 = F32x4::from_array(node.min_z).fma(idz, noz);
            let tz2 = F32x4::from_array(node.max_z).fma(idz, noz);
            let tenter = tx1.min(tx2).max(ty1.min(ty2)).max(tz1.min(tz2)).max(tmin_v);
            let texit = tx1.max(tx2).min(ty1.max(ty2)).min(tz1.max(tz2)).mul(pad_v).min(tmax_v);
            let mask = tenter.le_mask(texit);
            if mask == 0 { continue; }
            let perm = node.octant_perm[wr.octant];
            for k in (0..4).rev() {
                let slot = ((perm >> (k * 2)) & 3) as usize;
                if (mask & (1 << slot)) != 0 {
                    let ch = node.child[slot];
                    if ch != EMPTY_CHILD {
                        if (ch & LEAF_BIT) != 0 {
                            if self.occluded_leaf(ch, &wr, t_max) { return true; }
                        } else if sp < 64 {
                            stack[sp] = ch;
                            sp += 1;
                        }
                    }
                }
            }
        }
        false
    }

    #[inline(always)]
    fn intersect_leaf(&self, leaf_ref: u32, wr: &WoopRay, t_max: &mut f32, best: &mut Option<TriHit>) {
        let payload = leaf_ref & !LEAF_BIT;
        let offset = (payload >> 8) as usize;
        let count = (payload & 0xFF) as usize;
        for i in 0..count {
            self.tri4s[offset + i].intersect(wr, t_max, best);
        }
    }

    #[inline(always)]
    fn occluded_leaf(&self, leaf_ref: u32, wr: &WoopRay, t_max: f32) -> bool {
        let payload = leaf_ref & !LEAF_BIT;
        let offset = (payload >> 8) as usize;
        let count = (payload & 0xFF) as usize;
        for i in 0..count {
            if self.tri4s[offset + i].occluded(wr, t_max) {
                return true;
            }
        }
        false
    }
}

/// Karras & Aila (2013) selective triangle pre-splitting (split oversized diagonal triangles
/// whose AABB area vastly exceeds triangle area, capped at +25% total refs).
fn karras_aila_presplit(scene: &Scene, tris: &[WorldTri], refs: &mut Vec<PrimRef>, scene_bounds: Aabb) -> usize {
    let max_extra = tris.len() / 4;
    if max_extra == 0 { return 0; }
    let scene_extent = scene_bounds.extent().max_elem().max(1e-4);
    let mut added = 0usize;
    let initial_len = refs.len();
    for i in 0..initial_len {
        if added >= max_extra { break; }
        let r = refs[i];
        let ext = r.bounds.extent();
        let max_axis = if ext.x >= ext.y && ext.x >= ext.z { 0 } else if ext.y >= ext.z { 1 } else { 2 };
        let max_len = ext.axis(max_axis);
        if max_len < scene_extent * 0.12 { continue; }
        let (p0, p1, p2) = tris[r.prim_id as usize].positions(scene);
        let tri_area = 0.5 * (p1 - p0).cross(p2 - p0).len();
        let box_area = r.bounds.surface_area();
        // Only split if triangle is a long diagonal occupying <25% of its AABB surface area
        if box_area > tri_area * 6.0 {
            let mid = 0.5 * (r.bounds.min.axis(max_axis) + r.bounds.max.axis(max_axis));
            let mut left = r.bounds;
            let mut right = r.bounds;
            match max_axis {
                0 => { left.max.x = mid; right.min.x = mid; }
                1 => { left.max.y = mid; right.min.y = mid; }
                _ => { left.max.z = mid; right.min.z = mid; }
            }
            refs[i] = PrimRef { bounds: left, prim_id: r.prim_id };
            refs.push(PrimRef { bounds: right, prim_id: r.prim_id });
            added += 1;
        }
    }
    added
}

fn build_bvh2_par(refs: &mut [PrimRef], depth: u32, leaf_max: usize) -> (u32, Vec<Bvh2Node>, Vec<u32>) {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = depth;
        let mut nodes = Vec::with_capacity(refs.len() / (leaf_max / 2).max(1) + 16);
        let mut leaf_prims = Vec::with_capacity(refs.len());
        let root = build_bvh2(refs, &mut nodes, &mut leaf_prims, leaf_max);
        return (root, nodes, leaf_prims);
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        if depth >= 3 || refs.len() < 32_768 {
            let mut nodes = Vec::with_capacity(refs.len() / (leaf_max / 2).max(1) + 16);
            let mut leaf_prims = Vec::with_capacity(refs.len());
            let root = build_bvh2(refs, &mut nodes, &mut leaf_prims, leaf_max);
            return (root, nodes, leaf_prims);
        }
        let mut bounds = Aabb::EMPTY;
        let mut cbounds = Aabb::EMPTY;
        for r in refs.iter() {
            bounds.grow_aabb(r.bounds);
            cbounds.grow_point(r.centroid());
        }
        let parent_area = bounds.half_area().max(1e-12);
        let mut best_cost = refs.len() as f32;
        let mut best_axis = 0usize;
        let mut best_split = 0usize;
        for axis in 0..3 {
            let cmin = cbounds.min.axis(axis);
            let span = cbounds.max.axis(axis) - cmin;
            if span < 1e-7 { continue; }
            let scale = NUM_BINS as f32 / span;
            let mut bin_bounds = [Aabb::EMPTY; NUM_BINS];
            let mut bin_counts = [0u32; NUM_BINS];
            for r in refs.iter() {
                let b = (((r.centroid().axis(axis) - cmin) * scale) as usize).min(NUM_BINS - 1);
                bin_bounds[b].grow_aabb(r.bounds);
                bin_counts[b] += 1;
            }
            let mut left_area = [0.0f32; NUM_BINS - 1];
            let mut left_count = [0u32; NUM_BINS - 1];
            let mut acc_b = Aabb::EMPTY;
            let mut acc_c = 0u32;
            for i in 0..(NUM_BINS - 1) {
                acc_b.grow_aabb(bin_bounds[i]);
                acc_c += bin_counts[i];
                left_area[i] = acc_b.half_area();
                left_count[i] = acc_c;
            }
            let mut acc_rb = Aabb::EMPTY;
            let mut acc_rc = 0u32;
            for i in (1..NUM_BINS).rev() {
                acc_rb.grow_aabb(bin_bounds[i]);
                acc_rc += bin_counts[i];
                let lc = left_count[i - 1];
                if lc == 0 || acc_rc == 0 { continue; }
                let cost = 0.5 + (lc as f32 * left_area[i - 1] + acc_rc as f32 * acc_rb.half_area()) / parent_area;
                if cost < best_cost {
                    best_cost = cost;
                    best_axis = axis;
                    best_split = i;
                }
            }
        }
        let mut mid = if best_split > 0 {
            let cmin = cbounds.min.axis(best_axis);
            let span = (cbounds.max.axis(best_axis) - cmin).max(1e-7);
            let scale = NUM_BINS as f32 / span;
            let mut i = 0usize;
            let mut j = refs.len();
            while i < j {
                let b = (((refs[i].centroid().axis(best_axis) - cmin) * scale) as usize).min(NUM_BINS - 1);
                if b < best_split { i += 1; } else { j -= 1; refs.swap(i, j); }
            }
            i
        } else { 0 };
        if mid == 0 || mid == refs.len() { mid = refs.len() / 2; }

        let (left_slice, right_slice) = refs.split_at_mut(mid);
        let ((l_root, mut l_nodes, mut l_prims), (r_root, r_nodes, r_prims)) = std::thread::scope(|s| {
            let h_r = s.spawn(|| build_bvh2_par(right_slice, depth + 1, leaf_max));
            let l_res = build_bvh2_par(left_slice, depth + 1, leaf_max);
            (l_res, h_r.join().unwrap())
        });

        // Merge right subtree directly into left buffers (no extra full-size allocation!)
        let r_node_off = l_nodes.len() as u32;
        let r_prim_off = l_prims.len() as u32;
        l_nodes.reserve(r_nodes.len() + 1);
        for mut n in r_nodes {
            if n.is_leaf() {
                n.left_or_offset += r_prim_off;
            } else {
                n.left_or_offset += r_node_off;
                n.right_or_count += r_node_off;
            }
            l_nodes.push(n);
        }
        l_prims.extend_from_slice(&r_prims);
        drop(r_prims);

        let root_idx = l_nodes.len() as u32;
        l_nodes.push(Bvh2Node::new_internal(bounds, l_root, r_root + r_node_off));
        (root_idx, l_nodes, l_prims)
    }
}

/// Parallel in-place BVH2 builder for >500K-tri scenes using precomputed triangle AABBs.
fn build_bvh2_indexed_par(
    prim_ids: &mut [u32],
    base_off: u32,
    prim_bounds: &[Aabb],
    depth: u32,
    leaf_max: usize,
) -> (u32, Vec<Bvh2Node>) {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = depth;
        let mut nodes = Vec::with_capacity(prim_ids.len() / (leaf_max / 2).max(1) + 16);
        let r = build_bvh2_indexed(prim_ids, base_off, prim_bounds, &mut nodes, leaf_max);
        return (r, nodes);
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        if depth >= 3 || prim_ids.len() < 32_768 {
            let mut nodes = Vec::with_capacity(prim_ids.len() / (leaf_max / 2).max(1) + 16);
            let r = build_bvh2_indexed(prim_ids, base_off, prim_bounds, &mut nodes, leaf_max);
            return (r, nodes);
        }

        let (bounds, mid) = partition_indexed_sah(prim_ids, prim_bounds);
        let (left_slice, right_slice) = prim_ids.split_at_mut(mid);
        let ((l_root, mut l_nodes), (r_root, r_nodes)) = std::thread::scope(|s| {
            let h_r = s.spawn(|| {
                build_bvh2_indexed_par(right_slice, base_off + mid as u32, prim_bounds, depth + 1, leaf_max)
            });
            let l_res = build_bvh2_indexed_par(left_slice, base_off, prim_bounds, depth + 1, leaf_max);
            (l_res, h_r.join().expect("indexed BVH worker panicked"))
        });

        let r_node_off = l_nodes.len() as u32;
        l_nodes.reserve(r_nodes.len() + 1);
        for mut n in r_nodes {
            if !n.is_leaf() {
                n.left_or_offset += r_node_off;
                n.right_or_count += r_node_off;
            }
            l_nodes.push(n);
        }
        let root_idx = l_nodes.len() as u32;
        l_nodes.push(Bvh2Node::new_internal(bounds, l_root, r_root + r_node_off));
        (root_idx, l_nodes)
    }
}

fn partition_indexed_sah(prim_ids: &mut [u32], prim_bounds: &[Aabb]) -> (Aabb, usize) {
    let mut bounds = Aabb::EMPTY;
    let mut cbounds = Aabb::EMPTY;
    for &pid in prim_ids.iter() {
        let b = prim_bounds[pid as usize];
        bounds.grow_aabb(b);
        cbounds.grow_point(b.center());
    }

    let ext = cbounds.extent();
    let axis = if ext.x >= ext.y && ext.x >= ext.z { 0 } else if ext.y >= ext.z { 1 } else { 2 };
    let cmin = cbounds.min.axis(axis);
    let span = ext.axis(axis);
    let mut mid = if span > 1e-7 {
        let scale = NUM_BINS as f32 / span;
        let mut bin_bounds = [Aabb::EMPTY; NUM_BINS];
        let mut bin_counts = [0u32; NUM_BINS];
        for &pid in prim_ids.iter() {
            let b = prim_bounds[pid as usize];
            let c = 0.5 * (b.min.axis(axis) + b.max.axis(axis));
            let bi = (((c - cmin) * scale) as usize).min(NUM_BINS - 1);
            bin_bounds[bi].grow_aabb(b);
            bin_counts[bi] += 1;
        }
        let parent_area = bounds.half_area().max(1e-12);
        let mut left_area = [0.0f32; NUM_BINS - 1];
        let mut left_count = [0u32; NUM_BINS - 1];
        let mut acc_b = Aabb::EMPTY;
        let mut acc_c = 0u32;
        for i in 0..(NUM_BINS - 1) {
            acc_b.grow_aabb(bin_bounds[i]);
            acc_c += bin_counts[i];
            left_area[i] = acc_b.half_area();
            left_count[i] = acc_c;
        }
        let mut best_cost = prim_ids.len() as f32;
        let mut best_split = 0usize;
        let mut acc_rb = Aabb::EMPTY;
        let mut acc_rc = 0u32;
        for i in (1..NUM_BINS).rev() {
            acc_rb.grow_aabb(bin_bounds[i]);
            acc_rc += bin_counts[i];
            let lc = left_count[i - 1];
            if lc == 0 || acc_rc == 0 { continue; }
            let cost = 0.5 + (lc as f32 * left_area[i - 1] + acc_rc as f32 * acc_rb.half_area()) / parent_area;
            if cost < best_cost {
                best_cost = cost;
                best_split = i;
            }
        }
        if best_split > 0 {
            let mut i = 0usize;
            let mut j = prim_ids.len();
            while i < j {
                let b = prim_bounds[prim_ids[i] as usize];
                let c = 0.5 * (b.min.axis(axis) + b.max.axis(axis));
                let bi = (((c - cmin) * scale) as usize).min(NUM_BINS - 1);
                if bi < best_split { i += 1; } else { j -= 1; prim_ids.swap(i, j); }
            }
            i
        } else { 0 }
    } else { 0 };
    if mid == 0 || mid == prim_ids.len() { mid = prim_ids.len() / 2; }
    (bounds, mid)
}

fn build_bvh2_indexed(
    prim_ids: &mut [u32],
    base_off: u32,
    prim_bounds: &[Aabb],
    nodes: &mut Vec<Bvh2Node>,
    leaf_max: usize,
) -> u32 {
    let node_idx = nodes.len() as u32;
    if prim_ids.len() <= leaf_max {
        let mut bounds = Aabb::EMPTY;
        for &pid in prim_ids.iter() {
            bounds.grow_aabb(prim_bounds[pid as usize]);
        }
        nodes.push(Bvh2Node::new_leaf(bounds, base_off, prim_ids.len() as u32));
        return node_idx;
    }

    let (bounds, mid) = partition_indexed_sah(prim_ids, prim_bounds);
    nodes.push(Bvh2Node::new_internal(bounds, 0, 0));
    let (left_slice, right_slice) = prim_ids.split_at_mut(mid);
    let l = build_bvh2_indexed(left_slice, base_off, prim_bounds, nodes, leaf_max);
    let r = build_bvh2_indexed(right_slice, base_off + mid as u32, prim_bounds, nodes, leaf_max);
    nodes[node_idx as usize].left_or_offset = l;
    nodes[node_idx as usize].right_or_count = r;
    node_idx
}

fn build_bvh2(refs: &mut [PrimRef], nodes: &mut Vec<Bvh2Node>, leaf_prims: &mut Vec<u32>, leaf_max: usize) -> u32 {
    let mut bounds = Aabb::EMPTY;
    let mut cbounds = Aabb::EMPTY;
    for r in refs.iter() {
        bounds.grow_aabb(r.bounds);
        cbounds.grow_point(r.centroid());
    }

    let node_idx = nodes.len() as u32;
    if refs.len() <= leaf_max {
        let offset = leaf_prims.len() as u32;
        for r in refs.iter() { leaf_prims.push(r.prim_id); }
        nodes.push(Bvh2Node::new_leaf(bounds, offset, refs.len() as u32));
        return node_idx;
    }

    // 16-bin SAH sweep across all 3 axes
    let parent_area = bounds.half_area().max(1e-12);
    let mut best_cost = refs.len() as f32; // leaf cost = N
    let mut best_axis = 0usize;
    let mut best_split = 0usize;

    for axis in 0..3 {
        let cmin = cbounds.min.axis(axis);
        let cmax = cbounds.max.axis(axis);
        let span = cmax - cmin;
        if span < 1e-7 { continue; }
        let scale = NUM_BINS as f32 / span;

        let mut bin_bounds = [Aabb::EMPTY; NUM_BINS];
        let mut bin_counts = [0u32; NUM_BINS];
        for r in refs.iter() {
            let b = (((r.centroid().axis(axis) - cmin) * scale) as usize).min(NUM_BINS - 1);
            bin_bounds[b].grow_aabb(r.bounds);
            bin_counts[b] += 1;
        }

        let mut left_area = [0.0f32; NUM_BINS - 1];
        let mut left_count = [0u32; NUM_BINS - 1];
        let mut acc_b = Aabb::EMPTY;
        let mut acc_c = 0u32;
        for i in 0..(NUM_BINS - 1) {
            acc_b.grow_aabb(bin_bounds[i]);
            acc_c += bin_counts[i];
            left_area[i] = acc_b.half_area();
            left_count[i] = acc_c;
        }

        let mut acc_rb = Aabb::EMPTY;
        let mut acc_rc = 0u32;
        for i in (1..NUM_BINS).rev() {
            acc_rb.grow_aabb(bin_bounds[i]);
            acc_rc += bin_counts[i];
            let lc = left_count[i - 1];
            if lc == 0 || acc_rc == 0 { continue; }
            let cost = 0.5 + (lc as f32 * left_area[i - 1] + acc_rc as f32 * acc_rb.half_area()) / parent_area;
            if cost < best_cost {
                best_cost = cost;
                best_axis = axis;
                best_split = i;
            }
        }
    }

    let mid = if best_split > 0 {
        let cmin = cbounds.min.axis(best_axis);
        let span = (cbounds.max.axis(best_axis) - cmin).max(1e-7);
        let scale = NUM_BINS as f32 / span;
        let mut i = 0usize;
        let mut j = refs.len();
        while i < j {
            let b = (((refs[i].centroid().axis(best_axis) - cmin) * scale) as usize).min(NUM_BINS - 1);
            if b < best_split {
                i += 1;
            } else {
                j -= 1;
                refs.swap(i, j);
            }
        }
        i
    } else {
        0
    };

    let mid = if mid == 0 || mid == refs.len() {
        if refs.len() <= 8 {
            let offset = leaf_prims.len() as u32;
            for r in refs.iter() { leaf_prims.push(r.prim_id); }
            nodes.push(Bvh2Node::new_leaf(bounds, offset, refs.len() as u32));
            return node_idx;
        }
        refs.len() / 2
    } else {
        mid
    };

    nodes.push(Bvh2Node::new_internal(bounds, 0, 0));
    let (left_slice, right_slice) = refs.split_at_mut(mid);
    let l = build_bvh2(left_slice, nodes, leaf_prims, leaf_max);
    let r = build_bvh2(right_slice, nodes, leaf_prims, leaf_max);
    nodes[node_idx as usize].left_or_offset = l;
    nodes[node_idx as usize].right_or_count = r;
    node_idx
}

fn pack_leaf(prims: &[u32], scene: &Scene, tris: &[WorldTri], tri4s: &mut Vec<Tri4SoA>) -> u32 {
    // Zero-allocation stack dedup for common leaves (<=16 prims); fallback to Vec for huge degenerate leaves
    let mut stack_buf = [0u32; 16];
    let mut heap_buf = Vec::new();
    let unique: &[u32] = if prims.len() <= 16 {
        let n = prims.len();
        stack_buf[..n].copy_from_slice(prims);
        let slice = &mut stack_buf[..n];
        slice.sort_unstable();
        let mut w = 0usize;
        for r in 0..n {
            if w == 0 || slice[r] != slice[w - 1] {
                slice[w] = slice[r];
                w += 1;
            }
        }
        &stack_buf[..w]
    } else {
        heap_buf.extend_from_slice(prims);
        heap_buf.sort_unstable();
        heap_buf.dedup();
        &heap_buf
    };
    let offset = tri4s.len() as u32;
    let mut count = 0u32;
    for chunk in unique.chunks(4) {
        let mut t4 = Tri4SoA::empty();
        for (lane, &pid) in chunk.iter().enumerate() {
            let (p0, p1, p2) = tris[pid as usize].positions(scene);
            t4.set_lane(lane, p0, p1, p2, pid);
        }
        tri4s.push(t4);
        count += 1;
        if count == 255 { break; }
    }
    LEAF_BIT | (offset << 8) | (count & 0xFF)
}

fn collapse_to_bvh4(
    idx2: u32,
    bvh2: &[Bvh2Node],
    leaf_prims: &[u32],
    scene: &Scene,
    tris: &[WorldTri],
    nodes: &mut Vec<Bvh4Node>,
    tri4s: &mut Vec<Tri4SoA>,
) -> u32 {
    let n = &bvh2[idx2 as usize];
    if n.is_leaf() {
        let off = n.prim_offset() as usize;
        return pack_leaf(&leaf_prims[off..off + n.prim_count() as usize], scene, tris, tri4s);
    }

    // Greedily expand largest-area internal child up to 4 children (zero heap allocation!)
    let mut children = [n.left(), n.right(), 0, 0];
    let mut n_ch = 2usize;
    while n_ch < 4 {
        let mut expand_pos = None;
        let mut best_area = -1.0f32;
        for pos in 0..n_ch {
            let cn = &bvh2[children[pos] as usize];
            if !cn.is_leaf() {
                let a = cn.bounds.half_area();
                if a > best_area {
                    best_area = a;
                    expand_pos = Some(pos);
                }
            }
        }
        let Some(pos) = expand_pos else { break };
        let ci = children[pos];
        let cn = &bvh2[ci as usize];
        children[pos] = cn.left();
        children[n_ch] = cn.right();
        n_ch += 1;
    }

    let out_idx = nodes.len() as u32;
    nodes.push(Bvh4Node::default());

    let mut centers = [Vec3::ZERO; 4];
    for slot in 0..n_ch {
        let ci = children[slot];
        let cb = bvh2[ci as usize].bounds;
        centers[slot] = cb.center();
        let child_ref = collapse_to_bvh4(ci, bvh2, leaf_prims, scene, tris, nodes, tri4s);
        let out = &mut nodes[out_idx as usize];
        out.min_x[slot] = cb.min.x; out.max_x[slot] = cb.max.x;
        out.min_y[slot] = cb.min.y; out.max_y[slot] = cb.max.y;
        out.min_z[slot] = cb.min.z; out.max_z[slot] = cb.max.z;
        out.child[slot] = child_ref;
    }

    // Compute WiVe 8-octant front-to-back ordering table
    let mut octant_perm = [0u8; 8];
    for oct in 0..8usize {
        let dir = Vec3::new(
            if (oct & 4) != 0 { -1.0 } else { 1.0 },
            if (oct & 2) != 0 { -1.0 } else { 1.0 },
            if (oct & 1) != 0 { -1.0 } else { 1.0 },
        );
        let mut order = [0usize, 1, 2, 3];
        order[..n_ch].sort_by(|&a, &b| {
            let da = centers[a].dot(dir);
            let db = centers[b].dot(dir);
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        });
        let packed = (order[0] as u8)
            | ((order[1] as u8) << 2)
            | ((order[2] as u8) << 4)
            | ((order[3] as u8) << 6);
        octant_perm[oct] = packed;
    }
    nodes[out_idx as usize].octant_perm = octant_perm;
    out_idx
}
