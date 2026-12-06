//! Layer 1 — Native Pure-Rust `.blend` SDNA Reader (Blender 2.x–4.x 12 B & 5.0+ 17 B `LargeBHead8`)
//! with mandatory `--strict` Honesty Preflight (detects unapplied Modifiers / GeoNodes / Armatures
//! and directs the user to `--eval-blender` rather than silently rendering broken geometry).

use crate::encode::inflate_raw;
use jolteon_ir::{Mat4, Mesh, Scene, SceneObject, Vec3};
use std::collections::HashMap;

struct BBlock<'a> {
    code: [u8; 4],
    sdna_nr: u32,
    old_ptr: u64,
    nr: u32,
    data: &'a [u8],
}

struct SdnaField {
    name: String,
    _type_name: String,
    offset: usize,
    size: usize,
}

struct SdnaStruct {
    name: String,
    fields: Vec<SdnaField>,
}

struct SdnaCatalog {
    structs: Vec<SdnaStruct>,
}

impl SdnaCatalog {
    fn field_offset(&self, sdna_nr: u32, field_name: &str) -> Option<(usize, usize)> {
        let st = self.structs.get(sdna_nr as usize)?;
        for f in &st.fields {
            let clean = f.name.trim_start_matches('*').split('[').next().unwrap_or(&f.name);
            if clean == field_name {
                return Some((f.offset, f.size));
            }
        }
        None
    }
}

/// Decompress gzip `.blend` if needed; detect zstd `.blend` cleanly.
fn unwrap_blend_container(bytes: &[u8]) -> Result<Vec<u8>, String> {
    if bytes.starts_with(b"BLENDER") {
        return Ok(bytes.to_vec());
    }
    // Gzip magic 0x1F 0x8B
    if bytes.len() > 18 && bytes[0] == 0x1F && bytes[1] == 0x8B && bytes[2] == 8 {
        let flg = bytes[3];
        let mut pos = 10usize;
        if (flg & 0x04) != 0 && pos + 2 <= bytes.len() {
            let xlen = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]) as usize;
            pos += 2 + xlen;
        }
        if (flg & 0x08) != 0 { while pos < bytes.len() && bytes[pos] != 0 { pos += 1; } pos += 1; }
        if (flg & 0x10) != 0 { while pos < bytes.len() && bytes[pos] != 0 { pos += 1; } pos += 1; }
        if (flg & 0x02) != 0 { pos += 2; }
        if pos + 8 > bytes.len() { return Err("blend(gzip): truncated header".into()); }
        return inflate_raw(&bytes[pos..bytes.len() - 8]);
    }
    // Zstd magic 0x28 0xB5 0x2F 0xFD (Blender 3.0+ compressed .blend)
    if bytes.len() >= 4 && bytes[0..4] == [0x28, 0xB5, 0x2F, 0xFD] {
        return Err("blend(zstd): compressed .blend detected — re-run with `--eval-blender` (auto-cached) or save uncompressed in Blender".into());
    }
    Err("blend: invalid magic header (expected BLENDER, gzip, or zstd)".into())
}

pub fn load_blend_sdna(scene: &mut Scene, raw_bytes: &[u8], alias: &str) -> Result<Vec<usize>, String> {
    let owned = unwrap_blend_container(raw_bytes)?;
    let data = owned.as_slice();
    if data.len() < 12 || &data[0..7] != b"BLENDER" {
        return Err("blend: missing BLENDER header".into());
    }

    // Detect Blender 5.0+ 17-byte LargeBHead8 header vs classic 12-byte header (2.x–4.x)
    let is_v5_large = data.len() >= 17 && data[7].is_ascii_digit() && data[8].is_ascii_digit();
    let (ptr_size, big_endian, mut pos) = if is_v5_large {
        // Blender 5.0+ header: "BLENDER17-01v0500" (17 bytes, 8-byte pointers, 32-byte LargeBHead8)
        let be = data[12] == b'V';
        (8usize, be, 17usize)
    } else {
        let ps = if data[7] == b'-' { 8 } else { 4 };
        let be = data[8] == b'V';
        (ps, be, 12usize)
    };

    if big_endian {
        return Err("blend: big-endian .blend files are not supported".into());
    }

    let mut blocks: Vec<BBlock> = Vec::new();
    let mut dna_bytes: Option<&[u8]> = None;

    while pos + 16 <= data.len() {
        let (code, len, old_ptr, sdna_nr, nr, hdr_len) = if is_v5_large {
            if pos + 32 > data.len() { break; }
            let code = [data[pos], data[pos + 1], data[pos + 2], data[pos + 3]];
            let sdna_nr = u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]]);
            let old_ptr = u64::from_le_bytes(data[pos + 8..pos + 16].try_into().unwrap());
            let len = u64::from_le_bytes(data[pos + 16..pos + 24].try_into().unwrap()) as usize;
            let nr = u64::from_le_bytes(data[pos + 24..pos + 32].try_into().unwrap()) as u32;
            (code, len, old_ptr, sdna_nr, nr, 32usize)
        } else {
            let code = [data[pos], data[pos + 1], data[pos + 2], data[pos + 3]];
            let len = u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]]) as usize;
            let (old_ptr, sdna_nr, nr, hl) = if ptr_size == 8 {
                if pos + 24 > data.len() { break; }
                let old = u64::from_le_bytes(data[pos + 8..pos + 16].try_into().unwrap());
                let sd = u32::from_le_bytes(data[pos + 16..pos + 20].try_into().unwrap());
                let n = u32::from_le_bytes(data[pos + 20..pos + 24].try_into().unwrap());
                (old, sd, n, 24usize)
            } else {
                if pos + 20 > data.len() { break; }
                let old = u32::from_le_bytes(data[pos + 8..pos + 12].try_into().unwrap()) as u64;
                let sd = u32::from_le_bytes(data[pos + 12..pos + 16].try_into().unwrap());
                let n = u32::from_le_bytes(data[pos + 16..pos + 20].try_into().unwrap());
                (old, sd, n, 20usize)
            };
            (code, len, old_ptr, sdna_nr, nr, hl)
        };
        pos += hdr_len;
        if pos + len > data.len() { break; }
        let payload = &data[pos..pos + len];
        pos += len;
        if &code == b"ENDB" { break; }
        if &code == b"DNA1" { dna_bytes = Some(payload); }
        blocks.push(BBlock { code, sdna_nr, old_ptr, nr, data: payload });
    }

    if blocks.iter().any(|b| matches!(&b.code, b"MA\0\0" | b"CA\0\0")) {
        return Err("blend: material or camera datablocks require Blender evaluation. Open the .blend by path with Blender installed, or load its evaluated GLB in WASM".into());
    }
    let dna = parse_sdna(dna_bytes.ok_or("blend: missing DNA1 schema block")?, ptr_size)?;
    let ptr_map: HashMap<u64, usize> = blocks.iter().enumerate().map(|(i, b)| (b.old_ptr, i)).collect();

    let read_ptr = |buf: &[u8], off: usize| -> u64 {
        if ptr_size == 8 && off + 8 <= buf.len() {
            u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
        } else if ptr_size == 4 && off + 4 <= buf.len() {
            u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as u64
        } else { 0 }
    };
    let read_i32 = |buf: &[u8], off: usize| -> i32 {
        if off + 4 <= buf.len() { i32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) } else { 0 }
    };
    let read_f32 = |buf: &[u8], off: usize| -> f32 {
        if off + 4 <= buf.len() { f32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) } else { 0.0 }
    };
    let read_id_name = |buf: &[u8]| -> String {
        // ID.name starts after 2 pointers (next, prev) + optional lib/asset pointers; scan for "OB"/"ME" prefix
        let search_max = buf.len().min(64);
        for off in 0..search_max.saturating_sub(3) {
            let pfx = &buf[off..off + 2];
            if matches!(pfx, b"OB" | b"ME" | b"CA" | b"LA" | b"MA") && buf[off + 2].is_ascii_graphic() {
                let end = buf[off + 2..].iter().position(|&c| c == 0).unwrap_or(0).min(256);
                return String::from_utf8_lossy(&buf[off + 2..off + 2 + end]).to_string();
            }
        }
        String::new()
    };

    // Inspect Objects (`OB\0\0`) for Preflight Honesty Check + direct mesh extraction
    let mut created_objs = Vec::new();
    for blk in &blocks {
        if &blk.code != b"OB\0\0" { continue; }
        let ob_name = {
            let s = read_id_name(blk.data);
            if s.is_empty() { format!("{alias}_ob_{}", created_objs.len()) } else { s }
        };

        // Preflight check: detect unapplied modifiers (`ListBase modifiers` -> first pointer != 0)
        if let Some((mod_off, _)) = dna.field_offset(blk.sdna_nr, "modifiers") {
            let first_mod = read_ptr(blk.data, mod_off);
            if first_mod != 0 {
                scene.preflight_errors.push(format!(
                    "blend-preflight: object '{ob_name}' has unapplied modifiers/GeoNodes — re-run with `--eval-blender` (auto-cached)"
                ));
            }
        }

        // Read `Object.data` pointer -> Mesh block (`ME\0\0`)
        let Some((data_off, _)) = dna.field_offset(blk.sdna_nr, "data") else { continue };
        let data_ptr = read_ptr(blk.data, data_off);
        let Some(&me_idx) = ptr_map.get(&data_ptr) else { continue };
        let me_blk = &blocks[me_idx];
        if &me_blk.code != b"ME\0\0" { continue; }

        // Read object world transform (`obmat[4][4]`)
        let obmat = if let Some((mat_off, _)) = dna.field_offset(blk.sdna_nr, "object_to_world")
            .or_else(|| dna.field_offset(blk.sdna_nr, "obmat"))
        {
            if mat_off + 64 <= blk.data.len() {
                let mut cols = [[0.0f32; 4]; 4];
                for c in 0..4 {
                    for r in 0..4 {
                        cols[c][r] = read_f32(blk.data, mat_off + (c * 4 + r) * 4);
                    }
                }
                Mat4 { cols }
            } else { Mat4::IDENTITY }
        } else { Mat4::IDENTITY };

        // Extract vertices (classic `mvert` or Blender 4.x/5.x `vdata` CustomData `position` layer)
        let mut positions = Vec::new();
        let mut indices = Vec::new();

        if let (Some((mv_off, _)), Some((tv_off, _))) = (
            dna.field_offset(me_blk.sdna_nr, "mvert"),
            dna.field_offset(me_blk.sdna_nr, "totvert"),
        ) {
            let mv_ptr = read_ptr(me_blk.data, mv_off);
            let totvert = read_i32(me_blk.data, tv_off).max(0) as usize;
            if let Some(&v_bi) = ptr_map.get(&mv_ptr) {
                let vb = &blocks[v_bi];
                let stride = if vb.nr > 0 { vb.data.len() / vb.nr as usize } else { 20 };
                for vi in 0..totvert.min(vb.nr as usize) {
                    let o = vi * stride;
                    if o + 12 <= vb.data.len() {
                        positions.push(Vec3::new(
                            read_f32(vb.data, o),
                            read_f32(vb.data, o + 4),
                            read_f32(vb.data, o + 8),
                        ));
                    }
                }
            }
        }

        // Classic `mpoly` + `mloop` triangulation (Blender 2.8–3.6)
        if let (Some((mp_off, _)), Some((ml_off, _)), Some((tp_off, _))) = (
            dna.field_offset(me_blk.sdna_nr, "mpoly"),
            dna.field_offset(me_blk.sdna_nr, "mloop"),
            dna.field_offset(me_blk.sdna_nr, "totpoly"),
        ) {
            let mp_ptr = read_ptr(me_blk.data, mp_off);
            let ml_ptr = read_ptr(me_blk.data, ml_off);
            let totpoly = read_i32(me_blk.data, tp_off).max(0) as usize;
            if let (Some(&p_bi), Some(&l_bi)) = (ptr_map.get(&mp_ptr), ptr_map.get(&ml_ptr)) {
                let pb = &blocks[p_bi];
                let lb = &blocks[l_bi];
                let p_stride = if pb.nr > 0 { pb.data.len() / pb.nr as usize } else { 12 };
                let l_stride = if lb.nr > 0 { lb.data.len() / lb.nr as usize } else { 8 };
                for pi in 0..totpoly.min(pb.nr as usize) {
                    let po = pi * p_stride;
                    let loopstart = read_i32(pb.data, po).max(0) as usize;
                    let totloop = read_i32(pb.data, po + 4).max(0) as usize;
                    if totloop >= 3 && (loopstart + totloop) * l_stride <= lb.data.len() {
                        let v0 = read_i32(lb.data, loopstart * l_stride) as u32;
                        for k in 1..(totloop - 1) {
                            let v1 = read_i32(lb.data, (loopstart + k) * l_stride) as u32;
                            let v2 = read_i32(lb.data, (loopstart + k + 1) * l_stride) as u32;
                            indices.push([v0, v1, v2]);
                        }
                    }
                }
            }
        }

        // Blender 4.x / 5.x CustomData attribute fallback (`position`, `.corner_vert`, `face_offset_indices`)
        if positions.is_empty() {
            if let Some((fo_off, _)) = dna.field_offset(me_blk.sdna_nr, "face_offset_indices") {
                let fo_ptr = read_ptr(me_blk.data, fo_off);
                let mut face_offsets: Vec<usize> = Vec::new();
                if let Some(&fo_bi) = ptr_map.get(&fo_ptr) {
                    let fb = &blocks[fo_bi];
                    for k in 0..(fb.data.len() / 4) {
                        face_offsets.push(read_i32(fb.data, k * 4).max(0) as usize);
                    }
                }
                // Scan CustomDataLayer blocks attached to this mesh's vdata/ldata for "position" & ".corner_vert"
                let mut corner_verts: Vec<u32> = Vec::new();
                for sub in &blocks {
                    if sub.data.len() >= 120 {
                        if let Some(st) = dna.structs.get(sub.sdna_nr as usize) {
                            if st.name == "CustomDataLayer" {
                                let l_stride = if sub.nr > 0 { sub.data.len() / sub.nr as usize } else { sub.data.len() };
                                let Some((name_off, _)) = dna.field_offset(sub.sdna_nr, "name") else { continue };
                                let Some((dptr_off, _)) = dna.field_offset(sub.sdna_nr, "data") else { continue };
                                for li in 0..sub.nr as usize {
                                    let lo = li * l_stride;
                                    if lo + name_off + 16 > sub.data.len() { break; }
                                    let nslice = &sub.data[lo + name_off..];
                                    let nend = nslice.iter().position(|&c| c == 0).unwrap_or(0).min(64);
                                    let lname = String::from_utf8_lossy(&nslice[..nend]);
                                    let dp = read_ptr(sub.data, lo + dptr_off);
                                    if lname == "position" && positions.is_empty() {
                                        if let Some(&pbi) = ptr_map.get(&dp) {
                                            let pb = &blocks[pbi];
                                            for k in 0..(pb.data.len() / 12) {
                                                positions.push(Vec3::new(
                                                    read_f32(pb.data, k * 12),
                                                    read_f32(pb.data, k * 12 + 4),
                                                    read_f32(pb.data, k * 12 + 8),
                                                ));
                                            }
                                        }
                                    } else if lname == ".corner_vert" && corner_verts.is_empty() {
                                        if let Some(&cbi) = ptr_map.get(&dp) {
                                            let cb = &blocks[cbi];
                                            for k in 0..(cb.data.len() / 4) {
                                                corner_verts.push(read_i32(cb.data, k * 4).max(0) as u32);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if !positions.is_empty() && !corner_verts.is_empty() && face_offsets.len() >= 2 {
                    for fi in 0..(face_offsets.len() - 1) {
                        let s = face_offsets[fi];
                        let e = face_offsets[fi + 1].min(corner_verts.len());
                        if e >= s + 3 {
                            let v0 = corner_verts[s];
                            for k in (s + 1)..(e - 1) {
                                indices.push([v0, corner_verts[k], corner_verts[k + 1]]);
                            }
                        }
                    }
                }
            }
        }

        if !positions.is_empty() && !indices.is_empty() {
            let tri_materials = vec![0; indices.len()];
            let mesh = Mesh { name: ob_name.clone(), positions, indices, tri_materials, ..Mesh::default() };
            let m_idx = scene.add_mesh(mesh);
            let mut obj = SceneObject::new(0, ob_name, m_idx);
            obj.set_transform(obmat);
            created_objs.push(scene.add_object(obj));
        }
    }

    if created_objs.is_empty() && scene.preflight_errors.is_empty() {
        scene.warnings.push("blend: no static mesh blocks extracted — try `--eval-blender`".into());
    }
    Ok(created_objs)
}

fn parse_sdna(data: &[u8], ptr_size: usize) -> Result<SdnaCatalog, String> {
    if data.len() < 16 || &data[0..4] != b"SDNA" {
        return Err("blend: invalid SDNA header".into());
    }
    let mut pos = 4usize;
    let align4 = |p: &mut usize| { *p = (*p + 3) & !3; };
    let read_u32 = |d: &[u8], p: &mut usize| -> Result<u32, String> {
        if *p + 4 > d.len() { return Err("sdna: EOF".into()); }
        let v = u32::from_le_bytes(d[*p..*p + 4].try_into().unwrap());
        *p += 4;
        Ok(v)
    };
    let read_u16 = |d: &[u8], p: &mut usize| -> Result<u16, String> {
        if *p + 2 > d.len() { return Err("sdna: EOF".into()); }
        let v = u16::from_le_bytes(d[*p..*p + 2].try_into().unwrap());
        *p += 2;
        Ok(v)
    };
    let read_cstr = |d: &[u8], p: &mut usize| -> Result<String, String> {
        let start = *p;
        while *p < d.len() && d[*p] != 0 { *p += 1; }
        let s = String::from_utf8_lossy(&d[start..*p]).to_string();
        if *p < d.len() { *p += 1; }
        Ok(s)
    };

    // NAME
    if &data[pos..pos + 4] != b"NAME" { return Err("sdna: missing NAME".into()); }
    pos += 4;
    let n_names = read_u32(data, &mut pos)? as usize;
    let mut names = Vec::with_capacity(n_names);
    for _ in 0..n_names { names.push(read_cstr(data, &mut pos)?); }
    align4(&mut pos);

    // TYPE
    if pos + 4 > data.len() || &data[pos..pos + 4] != b"TYPE" { return Err("sdna: missing TYPE".into()); }
    pos += 4;
    let n_types = read_u32(data, &mut pos)? as usize;
    let mut types = Vec::with_capacity(n_types);
    for _ in 0..n_types { types.push(read_cstr(data, &mut pos)?); }
    align4(&mut pos);

    // TLEN
    if pos + 4 > data.len() || &data[pos..pos + 4] != b"TLEN" { return Err("sdna: missing TLEN".into()); }
    pos += 4;
    let mut tlens = Vec::with_capacity(n_types);
    for _ in 0..n_types { tlens.push(read_u16(data, &mut pos)? as usize); }
    align4(&mut pos);

    // STRC
    if pos + 4 > data.len() || &data[pos..pos + 4] != b"STRC" { return Err("sdna: missing STRC".into()); }
    pos += 4;
    let n_structs = read_u32(data, &mut pos)? as usize;
    let mut structs = Vec::with_capacity(n_structs);
    for _ in 0..n_structs {
        let type_idx = read_u16(data, &mut pos)? as usize;
        let n_fields = read_u16(data, &mut pos)? as usize;
        let mut fields = Vec::with_capacity(n_fields);
        let mut off = 0usize;
        for _ in 0..n_fields {
            let f_type = read_u16(data, &mut pos)? as usize;
            let f_name = read_u16(data, &mut pos)? as usize;
            let fname = names.get(f_name).cloned().unwrap_or_default();
            let tname = types.get(f_type).cloned().unwrap_or_default();
            let base_sz = if fname.starts_with('*') || fname.starts_with("(*") {
                ptr_size
            } else {
                tlens.get(f_type).copied().unwrap_or(0)
            };
            // Parse fixed array dimensions e.g. `obmat[4][4]`
            let mut arr_mult = 1usize;
            let mut rest = fname.as_str();
            while let Some(o) = rest.find('[') {
                if let Some(c) = rest[o + 1..].find(']') {
                    if let Ok(k) = rest[o + 1..o + 1 + c].parse::<usize>() {
                        arr_mult *= k;
                    }
                    rest = &rest[o + 1 + c + 1..];
                } else { break; }
            }
            let fsize = base_sz * arr_mult;
            fields.push(SdnaField { name: fname, _type_name: tname, offset: off, size: fsize });
            off += fsize;
        }
        structs.push(SdnaStruct { name: types.get(type_idx).cloned().unwrap_or_default(), fields });
    }
    Ok(SdnaCatalog { structs })
}
