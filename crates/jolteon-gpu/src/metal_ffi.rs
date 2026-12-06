//! Zero-dependency native Apple Metal Compute FFI bridge via the macOS Objective-C runtime.
//! Uses Apple Silicon Unified Memory (`MTLResourceStorageModeShared`) for zero-copy BVH4/texture uploads.

#![cfg(target_os = "macos")]

use crate::upload::{BlasMeshDesc, TlasInstanceDesc};
use std::cell::Cell;
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr;

pub type Id = *mut c_void;
pub type Sel = *const c_void;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MTLSize {
    pub width: usize,
    pub height: usize,
    pub depth: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MTLAccelerationStructureSizes {
    pub acceleration_structure_size: usize,
    pub build_scratch_buffer_size: usize,
    pub refit_scratch_buffer_size: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MetalInstanceDescriptor {
    columns: [[f32; 3]; 4],
    options: u32,
    mask: u32,
    intersection_function_table_offset: u32,
    acceleration_structure_index: u32,
}
const _: () = assert!(std::mem::size_of::<MetalInstanceDescriptor>() == 64);

/// Bindable compute kernel argument (`MTLBuffer` or `MTLAccelerationStructure`).
#[derive(Clone, Copy)]
pub enum MetalArg<'a> {
    Buffer(&'a MetalBuffer),
    Accel(&'a MetalAccelerationStructure),
}

#[link(name = "Metal", kind = "framework")]
extern "C" {
    fn MTLCreateSystemDefaultDevice() -> Id;
}

#[link(name = "Foundation", kind = "framework")]
extern "C" {}

#[link(name = "objc")]
extern "C" {
    fn objc_getClass(name: *const c_char) -> Id;
    fn sel_registerName(name: *const c_char) -> Sel;
    fn objc_msgSend();
    fn objc_autoreleasePoolPush() -> *mut c_void;
    fn objc_autoreleasePoolPop(pool: *mut c_void);
}

#[inline]
fn sel(name: &str) -> Sel {
    let cs = CString::new(name).unwrap();
    unsafe { sel_registerName(cs.as_ptr()) }
}

#[inline]
unsafe fn msg0_id(obj: Id, s: Sel) -> Id {
    let f: extern "C" fn(Id, Sel) -> Id = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s)
}

#[inline]
unsafe fn msg0_void(obj: Id, s: Sel) {
    let f: extern "C" fn(Id, Sel) = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s)
}

#[inline]
unsafe fn msg0_usize(obj: Id, s: Sel) -> usize {
    let f: extern "C" fn(Id, Sel) -> usize = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s)
}

#[inline]
unsafe fn msg0_ptr(obj: Id, s: Sel) -> *mut c_void {
    let f: extern "C" fn(Id, Sel) -> *mut c_void = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s)
}

#[inline]
unsafe fn msg1_id(obj: Id, s: Sel, a1: Id) -> Id {
    let f: extern "C" fn(Id, Sel, Id) -> Id = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s, a1)
}

#[inline]
unsafe fn msg1_void(obj: Id, s: Sel, a1: Id) {
    let f: extern "C" fn(Id, Sel, Id) = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s, a1)
}

unsafe fn nsstring(s: &str) -> Id {
    let cls = objc_getClass(c"NSString".as_ptr());
    let cs = CString::new(s).unwrap();
    let f: extern "C" fn(Id, Sel, *const c_char) -> Id = std::mem::transmute(objc_msgSend as *const c_void);
    f(cls, sel("stringWithUTF8String:"), cs.as_ptr())
}

unsafe fn nsstring_to_rust(ns: Id) -> String {
    if ns.is_null() { return String::new(); }
    let f: extern "C" fn(Id, Sel) -> *const c_char = std::mem::transmute(objc_msgSend as *const c_void);
    let cptr = f(ns, sel("UTF8String"));
    if cptr.is_null() { return String::new(); }
    CStr::from_ptr(cptr).to_string_lossy().into_owned()
}

unsafe fn nserror_to_string(err: Id) -> String {
    if err.is_null() { return "unknown Metal error".into(); }
    let desc = msg0_id(err, sel("localizedDescription"));
    nsstring_to_rust(desc)
}

unsafe fn nsurl_file_path(path: &Path) -> Option<Id> {
    let s = path.to_str()?;
    let cls = objc_getClass(c"NSURL".as_ptr());
    if cls.is_null() {
        return None;
    }
    let url = msg1_id(cls, sel("fileURLWithPath:"), nsstring(s));
    (!url.is_null()).then_some(url)
}

fn shader_cache_path(device_name: &str, msl_src: &str) -> Option<PathBuf> {
    let base = if let Some(dir) = std::env::var_os("JOLTEON_SHADER_CACHE_DIR").filter(|s| !s.is_empty()) {
        PathBuf::from(dir)
    } else if let Some(home) = std::env::var_os("HOME").filter(|s| !s.is_empty()) {
        PathBuf::from(home).join("Library/Caches/jolteon")
    } else {
        std::env::temp_dir().join("jolteon")
    };
    let mut key = Vec::with_capacity(device_name.len() + 1 + msl_src.len());
    key.extend_from_slice(device_name.as_bytes());
    key.push(0);
    key.extend_from_slice(msl_src.as_bytes());
    let h = jolteon_ir::fnv1a_64(&key);
    Some(base.join(format!("metal_v1_{h:016x}.mtlarc")))
}

struct MetalBinaryArchive {
    raw: Id,
    path: PathBuf,
    dirty: Cell<bool>,
}

impl MetalBinaryArchive {
    fn open(device: Id, path: PathBuf) -> Option<Self> {
        let _pool = AutoreleasePool::new();
        // SAFETY: Valid Obj-C classes and selectors on macOS 11+ Metal runtime.
        unsafe {
            let desc_cls = objc_getClass(c"MTLBinaryArchiveDescriptor".as_ptr());
            if desc_cls.is_null() {
                return None;
            }
            let new_arch: extern "C" fn(Id, Sel, Id, *mut Id) -> Id =
                std::mem::transmute(objc_msgSend as *const c_void);

            // First try loading an existing on-disk archive if present.
            if path.is_file() {
                if let Some(url) = nsurl_file_path(&path) {
                    let desc = msg0_id(msg0_id(desc_cls, sel("alloc")), sel("init"));
                    if !desc.is_null() {
                        msg1_void(desc, sel("setUrl:"), url);
                        let mut err: Id = ptr::null_mut();
                        let raw = new_arch(device, sel("newBinaryArchiveWithDescriptor:error:"), desc, &mut err);
                        msg0_void(desc, sel("release"));
                        if !raw.is_null() {
                            return Some(Self { raw, path, dirty: Cell::new(false) });
                        }
                    }
                }
            }

            // Create a fresh empty binary archive for populating newly compiled PSOs.
            let desc = msg0_id(msg0_id(desc_cls, sel("alloc")), sel("init"));
            if desc.is_null() {
                return None;
            }
            let mut err: Id = ptr::null_mut();
            let raw = new_arch(device, sel("newBinaryArchiveWithDescriptor:error:"), desc, &mut err);
            msg0_void(desc, sel("release"));
            if raw.is_null() {
                return None;
            }
            Some(Self { raw, path, dirty: Cell::new(false) })
        }
    }

    fn flush(&self) {
        if !self.dirty.replace(false) {
            return;
        }
        let Some(parent) = self.path.parent() else {
            return;
        };
        if std::fs::create_dir_all(parent).is_err() {
            return;
        }
        let tmp = self.path.with_extension(format!("mtlarc.tmp.{}", std::process::id()));
        let _pool = AutoreleasePool::new();
        // SAFETY: Valid MTLBinaryArchive object and file NSURL.
        let ok = unsafe {
            let Some(url) = nsurl_file_path(&tmp) else {
                return;
            };
            let mut err: Id = ptr::null_mut();
            let ser: extern "C" fn(Id, Sel, Id, *mut Id) -> u8 =
                std::mem::transmute(objc_msgSend as *const c_void);
            ser(self.raw, sel("serializeToURL:error:"), url, &mut err) != 0
        };
        if ok {
            let _ = std::fs::rename(&tmp, &self.path);
        } else {
            let _ = std::fs::remove_file(&tmp);
        }
    }
}

impl Drop for MetalBinaryArchive {
    fn drop(&mut self) {
        self.flush();
        // SAFETY: Owned Metal object created via `newBinaryArchiveWithDescriptor:error:`.
        unsafe { msg0_void(self.raw, sel("release")); }
    }
}

pub struct AutoreleasePool(*mut c_void);

impl AutoreleasePool {
    pub fn new() -> Self { Self(unsafe { objc_autoreleasePoolPush() }) }
}

impl Drop for AutoreleasePool {
    fn drop(&mut self) { unsafe { objc_autoreleasePoolPop(self.0); } }
}

pub struct MetalDevice {
    raw: Id,
}

impl MetalDevice {
    pub fn system_default() -> Result<Self, String> {
        let raw = unsafe { MTLCreateSystemDefaultDevice() };
        if raw.is_null() {
            return Err("Metal unavailable: MTLCreateSystemDefaultDevice returned nil (no GPU access in environment)".into());
        }
        Ok(Self { raw })
    }

    pub fn name(&self) -> String {
        let _pool = AutoreleasePool::new();
        unsafe { nsstring_to_rust(msg0_id(self.raw, sel("name"))) }
    }

    pub fn supports_raytracing(&self) -> bool {
        let f: extern "C" fn(Id, Sel) -> u8 = unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        f(self.raw, sel("supportsRaytracing")) != 0
    }

    /// Build a 2-level Metal 3 Hardware BLAS/TLAS (`MTLInstanceAccelerationStructure`) in one
    /// unified command buffer, running `on_gpu_busy` on the CPU while the GPU builds the BVH.
    #[allow(clippy::too_many_arguments)]
    pub fn build_instanced_acceleration_structure_with_overlap<T, F>(
        &self,
        queue: &MetalCommandQueue,
        vbuf: &MetalBuffer,
        ibuf: &MetalBuffer,
        meshes: &[BlasMeshDesc],
        instances: &[TlasInstanceDesc],
        on_gpu_busy: F,
    ) -> Result<(MetalAccelerationStructure, T), String>
    where
        F: FnOnce() -> Result<T, String>,
    {
        let _pool = AutoreleasePool::new();
        if meshes.is_empty() || instances.is_empty() {
            return Err("Metal HW-BVH: empty mesh or instance list".into());
        }
        unsafe {
            let tri_cls = objc_getClass(c"MTLAccelerationStructureTriangleGeometryDescriptor".as_ptr());
            let prim_cls = objc_getClass(c"MTLPrimitiveAccelerationStructureDescriptor".as_ptr());
            let inst_cls = objc_getClass(c"MTLInstanceAccelerationStructureDescriptor".as_ptr());
            let nsarray_cls = objc_getClass(c"NSArray".as_ptr());
            if tri_cls.is_null() || prim_cls.is_null() || inst_cls.is_null() || nsarray_cls.is_null() {
                return Err("Metal HW-BVH: acceleration structure classes unavailable".into());
            }

            let set_usize: extern "C" fn(Id, Sel, usize) = std::mem::transmute(objc_msgSend as *const c_void);
            let set_bool: extern "C" fn(Id, Sel, u8) = std::mem::transmute(objc_msgSend as *const c_void);
            let get_sizes: extern "C" fn(Id, Sel, Id) -> MTLAccelerationStructureSizes =
                std::mem::transmute(objc_msgSend as *const c_void);
            let new_accel: extern "C" fn(Id, Sel, usize) -> Id =
                std::mem::transmute(objc_msgSend as *const c_void);
            let new_buf: extern "C" fn(Id, Sel, usize, usize) -> Id =
                std::mem::transmute(objc_msgSend as *const c_void);
            let build_fn: extern "C" fn(Id, Sel, Id, Id, Id, usize) =
                std::mem::transmute(objc_msgSend as *const c_void);

            // 1. Allocate one BLAS per unique mesh and compute parallel scratch offsets.
            let mut blases: Vec<Id> = Vec::with_capacity(meshes.len());
            let mut blas_descs: Vec<(Id, usize)> = Vec::with_capacity(meshes.len());
            let mut max_single_scratch = 256usize;

            for m in meshes {
                let geom_desc = msg0_id(tri_cls, sel("descriptor"));
                msg1_void(geom_desc, sel("setVertexBuffer:"), vbuf.raw);
                set_usize(geom_desc, sel("setVertexBufferOffset:"), m.vert_offset * 32);
                set_usize(geom_desc, sel("setVertexFormat:"), 30); // MTLAttributeFormatFloat3 = 30
                set_usize(geom_desc, sel("setVertexStride:"), 32); // sizeof(GpuVertex)
                msg1_void(geom_desc, sel("setIndexBuffer:"), ibuf.raw);
                set_usize(geom_desc, sel("setIndexBufferOffset:"), m.tri_offset * 12);
                set_usize(geom_desc, sel("setIndexType:"), 1); // MTLIndexTypeUInt32 = 1
                set_usize(geom_desc, sel("setTriangleCount:"), m.tri_count);
                set_bool(geom_desc, sel("setOpaque:"), u8::from(m.opaque));

                let geom_arr = msg1_id(nsarray_cls, sel("arrayWithObject:"), geom_desc);
                let accel_desc = msg0_id(prim_cls, sel("descriptor"));
                msg1_void(accel_desc, sel("setGeometryDescriptors:"), geom_arr);
                if m.tri_count >= 100_000 {
                    // MTLAccelerationStructureUsagePreferFastBuild = (1 << 1)
                    set_usize(accel_desc, sel("setUsage:"), 1 << 1);
                }

                let sizes = get_sizes(self.raw, sel("accelerationStructureSizesWithDescriptor:"), accel_desc);
                let blas = new_accel(
                    self.raw,
                    sel("newAccelerationStructureWithSize:"),
                    sizes.acceleration_structure_size.max(256),
                );
                if blas.is_null() {
                    for b in blases {
                        msg0_void(b, sel("release"));
                    }
                    return Err("Metal HW-BVH: BLAS allocation failed".into());
                }
                let scratch_aligned = (sizes.build_scratch_buffer_size.max(256) + 255) & !255;
                max_single_scratch = max_single_scratch.max(scratch_aligned);
                blases.push(blas);
                blas_descs.push((accel_desc, scratch_aligned));
            }

            // 2. Prepare TLAS descriptor & buffers before committing a single unified command buffer.
            let metal_insts: Vec<MetalInstanceDescriptor> = instances
                .iter()
                .map(|inst| {
                    let c = inst.transform.cols;
                    // MTLAccelerationStructureInstanceOptionDisableTriangleCulling = 1,
                    // Opaque = 4, NonOpaque = 8
                    let opts = 1u32 | if inst.opaque { 4u32 } else { 8u32 };
                    MetalInstanceDescriptor {
                        columns: [
                            [c[0][0], c[0][1], c[0][2]],
                            [c[1][0], c[1][1], c[1][2]],
                            [c[2][0], c[2][1], c[2][2]],
                            [c[3][0], c[3][1], c[3][2]],
                        ],
                        options: opts,
                        mask: inst.mask,
                        intersection_function_table_offset: 0,
                        acceleration_structure_index: inst.blas_index,
                    }
                })
                .collect();
            let inst_buf = self.new_buffer_from_slice(&metal_insts)?;
            let array_with_objs: extern "C" fn(Id, Sel, *const Id, usize) -> Id =
                std::mem::transmute(objc_msgSend as *const c_void);
            let blas_array = array_with_objs(
                nsarray_cls,
                sel("arrayWithObjects:count:"),
                blases.as_ptr(),
                blases.len(),
            );

            let tlas_desc = msg0_id(inst_cls, sel("descriptor"));
            msg1_void(tlas_desc, sel("setInstanceDescriptorBuffer:"), inst_buf.raw);
            set_usize(tlas_desc, sel("setInstanceDescriptorBufferOffset:"), 0);
            set_usize(tlas_desc, sel("setInstanceDescriptorStride:"), 64);
            set_usize(tlas_desc, sel("setInstanceCount:"), metal_insts.len());
            msg1_void(tlas_desc, sel("setInstancedAccelerationStructures:"), blas_array);

            let tlas_sizes = get_sizes(self.raw, sel("accelerationStructureSizesWithDescriptor:"), tlas_desc);
            let tlas = new_accel(
                self.raw,
                sel("newAccelerationStructureWithSize:"),
                tlas_sizes.acceleration_structure_size.max(256),
            );
            if tlas.is_null() {
                for b in blases {
                    msg0_void(b, sel("release"));
                }
                return Err("Metal HW-BVH: TLAS allocation failed".into());
            }
            let tlas_scratch_aligned = (tlas_sizes.build_scratch_buffer_size.max(256) + 255) & !255;

            const SCRATCH_BUDGET: usize = 64 * 1024 * 1024;
            let total_scratch: usize = blas_descs.iter().map(|&(_, s)| s).sum();
            let scratch_cap = total_scratch
                .min(SCRATCH_BUDGET.max(max_single_scratch))
                .max(tlas_scratch_aligned);
            let scratch_raw = new_buf(self.raw, sel("newBufferWithLength:options:"), scratch_cap, 32);
            if scratch_raw.is_null() {
                msg0_void(tlas, sel("release"));
                for b in blases {
                    msg0_void(b, sel("release"));
                }
                return Err("Metal HW-BVH: BLAS/TLAS scratch allocation failed".into());
            }
            let scratch = MetalBuffer { raw: scratch_raw, len: scratch_cap };

            // 3. Encode all BLAS batches + TLAS into ONE command buffer and overlap CPU upload while GPU builds!
            let cmd = msg0_id(queue.raw, sel("commandBuffer"));
            let mut cursor = 0usize;
            while cursor < blases.len() {
                let enc = msg0_id(cmd, sel("accelerationStructureCommandEncoder"));
                let mut offset = 0usize;
                while cursor < blases.len() {
                    let (desc, sz) = blas_descs[cursor];
                    if offset > 0 && offset + sz > scratch_cap {
                        break;
                    }
                    build_fn(
                        enc,
                        sel("buildAccelerationStructure:descriptor:scratchBuffer:scratchBufferOffset:"),
                        blases[cursor],
                        desc,
                        scratch.raw,
                        offset,
                    );
                    offset += sz;
                    cursor += 1;
                }
                msg0_void(enc, sel("endEncoding"));
            }

            let tlas_enc = msg0_id(cmd, sel("accelerationStructureCommandEncoder"));
            build_fn(
                tlas_enc,
                sel("buildAccelerationStructure:descriptor:scratchBuffer:scratchBufferOffset:"),
                tlas,
                tlas_desc,
                scratch.raw,
                0,
            );
            msg0_void(tlas_enc, sel("endEncoding"));
            msg0_void(cmd, sel("commit"));

            // Overlap zero-copy texture + material/light/env upload while the GPU builds BLASes + TLAS!
            let overlapped = on_gpu_busy();

            msg0_void(cmd, sel("waitUntilCompleted"));
            let err = msg0_id(cmd, sel("error"));
            if !err.is_null() {
                let msg = nserror_to_string(err);
                msg0_void(tlas, sel("release"));
                for b in blases {
                    msg0_void(b, sel("release"));
                }
                return Err(format!("Metal HW-BVH BLAS/TLAS build failed: {msg}"));
            }
            let extra = match overlapped {
                Ok(v) => v,
                Err(e) => {
                    msg0_void(tlas, sel("release"));
                    for b in blases {
                        msg0_void(b, sel("release"));
                    }
                    return Err(e);
                }
            };
            Ok((MetalAccelerationStructure { raw: tlas, blases }, extra))
        }
    }

    pub fn new_command_queue(&self) -> Result<MetalCommandQueue, String> {
        let q = unsafe { msg0_id(self.raw, sel("newCommandQueue")) };
        if q.is_null() { return Err("Metal: newCommandQueue failed".into()); }
        Ok(MetalCommandQueue { raw: q })
    }

    /// Allocate Unified Memory shared buffer (`MTLResourceStorageModeShared = 0`).
    pub fn new_buffer_empty(&self, len_bytes: usize) -> Result<MetalBuffer, String> {
        let len = len_bytes.max(16);
        let f: extern "C" fn(Id, Sel, usize, usize) -> Id = unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        let raw = f(self.raw, sel("newBufferWithLength:options:"), len, 0);
        if raw.is_null() { return Err(format!("Metal: failed to allocate {len} B buffer")); }
        Ok(MetalBuffer { raw, len })
    }

    pub(crate) fn new_readback_buffer(&self, len: usize) -> Result<MetalBuffer, String> {
        self.new_buffer_empty(len)
    }

    /// Create Unified Memory shared buffer initialized from a Rust slice.
    pub fn new_buffer_from_slice<T: Copy>(&self, slice: &[T]) -> Result<MetalBuffer, String> {
        let bytes = std::mem::size_of_val(slice);
        if bytes == 0 {
            return self.new_buffer_empty(16);
        }
        let f: extern "C" fn(Id, Sel, *const c_void, usize, usize) -> Id =
            unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        let raw = f(
            self.raw,
            sel("newBufferWithBytes:length:options:"),
            slice.as_ptr() as *const c_void,
            bytes,
            0, // MTLResourceStorageModeShared
        );
        if raw.is_null() {
            return Err(format!("Metal: failed to create {bytes} B buffer"));
        }
        Ok(MetalBuffer { raw, len: bytes })
    }

    pub fn new_library_with_source(&self, msl_src: &str) -> Result<MetalLibrary, String> {
        let _pool = AutoreleasePool::new();
        let dev_name = self.name();
        let archive = shader_cache_path(&dev_name, msl_src)
            .and_then(|p| MetalBinaryArchive::open(self.raw, p));
        // SAFETY: Valid Metal device and UTF-8 MSL source string.
        unsafe {
            let src_ns = nsstring(msl_src);
            let mut err: Id = ptr::null_mut();
            let f: extern "C" fn(Id, Sel, Id, Id, *mut Id) -> Id =
                std::mem::transmute(objc_msgSend as *const c_void);
            let lib = f(
                self.raw,
                sel("newLibraryWithSource:options:error:"),
                src_ns,
                ptr::null_mut(),
                &mut err,
            );
            if lib.is_null() {
                return Err(format!("Metal shader compile failed: {}", nserror_to_string(err)));
            }
            Ok(MetalLibrary { raw: lib, archive })
        }
    }

    pub fn new_compute_pipeline(&self, lib: &MetalLibrary, fn_name: &str) -> Result<MetalComputePipeline, String> {
        let _pool = AutoreleasePool::new();
        // SAFETY: Valid Metal device, library, and Obj-C selectors.
        unsafe {
            let name_ns = nsstring(fn_name);
            let func = msg1_id(lib.raw, sel("newFunctionWithName:"), name_ns);
            if func.is_null() {
                return Err(format!("Metal: shader function '{fn_name}' not found"));
            }

            let mut pso: Id = ptr::null_mut();
            let mut err: Id = ptr::null_mut();

            if let Some(ref arch) = lib.archive {
                let pdesc_cls = objc_getClass(c"MTLComputePipelineDescriptor".as_ptr());
                let nsarray_cls = objc_getClass(c"NSArray".as_ptr());
                if !pdesc_cls.is_null() && !nsarray_cls.is_null() {
                    let pdesc = msg0_id(msg0_id(pdesc_cls, sel("alloc")), sel("init"));
                    if !pdesc.is_null() {
                        msg1_void(pdesc, sel("setComputeFunction:"), func);
                        let arr = msg1_id(nsarray_cls, sel("arrayWithObject:"), arch.raw);
                        msg1_void(pdesc, sel("setBinaryArchives:"), arr);

                        let new_pso_desc: extern "C" fn(Id, Sel, Id, usize, *mut Id, *mut Id) -> Id =
                            std::mem::transmute(objc_msgSend as *const c_void);
                        // First probe binary archive with MTLPipelineOptionFailOnBinaryArchiveMiss (1 << 2).
                        let mut miss_err: Id = ptr::null_mut();
                        pso = new_pso_desc(
                            self.raw,
                            sel("newComputePipelineStateWithDescriptor:options:reflection:error:"),
                            pdesc,
                            1 << 2,
                            ptr::null_mut(),
                            &mut miss_err,
                        );
                        if pso.is_null() {
                            // Cache miss: compile normally, then record into the binary archive for future runs.
                            pso = new_pso_desc(
                                self.raw,
                                sel("newComputePipelineStateWithDescriptor:options:reflection:error:"),
                                pdesc,
                                0,
                                ptr::null_mut(),
                                &mut err,
                            );
                            if !pso.is_null() {
                                let add_fn: extern "C" fn(Id, Sel, Id, *mut Id) -> u8 =
                                    std::mem::transmute(objc_msgSend as *const c_void);
                                let mut add_err: Id = ptr::null_mut();
                                if add_fn(
                                    arch.raw,
                                    sel("addComputePipelineFunctionsWithDescriptor:error:"),
                                    pdesc,
                                    &mut add_err,
                                ) != 0
                                {
                                    arch.dirty.set(true);
                                }
                            }
                        }
                        msg0_void(pdesc, sel("release"));
                    }
                }
            }

            if pso.is_null() && err.is_null() {
                let f: extern "C" fn(Id, Sel, Id, *mut Id) -> Id =
                    std::mem::transmute(objc_msgSend as *const c_void);
                pso = f(
                    self.raw,
                    sel("newComputePipelineStateWithFunction:error:"),
                    func,
                    &mut err,
                );
            }
            msg0_void(func, sel("release"));
            if pso.is_null() {
                return Err(format!("Metal pipeline '{fn_name}' failed: {}", nserror_to_string(err)));
            }
            let max_threads = msg0_usize(pso, sel("maxTotalThreadsPerThreadgroup"));
            let simd_width = msg0_usize(pso, sel("threadExecutionWidth"));
            Ok(MetalComputePipeline { raw: pso, max_threads, simd_width })
        }
    }
}

impl Drop for MetalDevice {
    fn drop(&mut self) { unsafe { msg0_void(self.raw, sel("release")); } }
}

pub struct MetalLibrary {
    raw: Id,
    archive: Option<MetalBinaryArchive>,
}

impl Drop for MetalLibrary {
    fn drop(&mut self) { unsafe { msg0_void(self.raw, sel("release")); } }
}

pub struct MetalComputePipeline {
    raw: Id,
    pub max_threads: usize,
    #[allow(dead_code)]
    pub simd_width: usize,
}

impl Drop for MetalComputePipeline {
    fn drop(&mut self) { unsafe { msg0_void(self.raw, sel("release")); } }
}

pub struct MetalBuffer {
    raw: Id,
    len: usize,
}

impl MetalBuffer {
    pub fn len_bytes(&self) -> usize { self.len }

    pub fn as_slice<T: Copy>(&self, count: usize) -> &[T] {
        assert!(count * std::mem::size_of::<T>() <= self.len);
        let ptr = unsafe { msg0_ptr(self.raw, sel("contents")) } as *const T;
        unsafe { std::slice::from_raw_parts(ptr, count) }
    }

    pub fn as_mut_slice<T: Copy>(&mut self, count: usize) -> &mut [T] {
        assert!(count * std::mem::size_of::<T>() <= self.len);
        let ptr = unsafe { msg0_ptr(self.raw, sel("contents")) } as *mut T;
        unsafe { std::slice::from_raw_parts_mut(ptr, count) }
    }
}

impl Drop for MetalBuffer {
    fn drop(&mut self) { unsafe { msg0_void(self.raw, sel("release")); } }
}

pub struct MetalAccelerationStructure {
    raw: Id,
    blases: Vec<Id>,
}

impl Drop for MetalAccelerationStructure {
    fn drop(&mut self) {
        unsafe {
            msg0_void(self.raw, sel("release"));
            for &b in &self.blases {
                msg0_void(b, sel("release"));
            }
        }
    }
}

pub struct MetalCommandQueue {
    raw: Id,
}

unsafe fn bind_metal_args(enc: Id, args: &[MetalArg<'_>]) {
    let set_buf: extern "C" fn(Id, Sel, Id, usize, usize) =
        std::mem::transmute(objc_msgSend as *const c_void);
    let set_accel: extern "C" fn(Id, Sel, Id, usize) =
        std::mem::transmute(objc_msgSend as *const c_void);
    let use_resources: extern "C" fn(Id, Sel, *const Id, usize, usize) =
        std::mem::transmute(objc_msgSend as *const c_void);
    for (idx, arg) in args.iter().enumerate() {
        match *arg {
            MetalArg::Buffer(b) => set_buf(enc, sel("setBuffer:offset:atIndex:"), b.raw, 0, idx),
            MetalArg::Accel(a) => {
                set_accel(enc, sel("setAccelerationStructure:atBufferIndex:"), a.raw, idx);
                if !a.blases.is_empty() {
                    // Metal requires explicit residency tracking for BLASes referenced by a TLAS.
                    use_resources(enc, sel("useResources:count:usage:"), a.blases.as_ptr(), a.blases.len(), 1);
                }
            }
        }
    }
}

impl MetalCommandQueue {
    /// Dispatch a 2D compute kernel with bound buffers/acceleration structures and block until completion.
    pub fn dispatch_2d_args_sync(
        &self,
        pso: &MetalComputePipeline,
        args: &[MetalArg<'_>],
        width: usize,
        height: usize,
    ) -> Result<(), String> {
        let _pool = AutoreleasePool::new();
        unsafe {
            let cmd = msg0_id(self.raw, sel("commandBuffer"));
            if cmd.is_null() { return Err("Metal: commandBuffer returned nil".into()); }
            let enc = msg0_id(cmd, sel("computeCommandEncoder"));
            if enc.is_null() { return Err("Metal: computeCommandEncoder returned nil".into()); }

            msg1_void(enc, sel("setComputePipelineState:"), pso.raw);
            bind_metal_args(enc, args);

            // 8x8 spatial threadgroup = 2x32 SIMD groups with tight 8x4 tile ray coherence on Apple GPUs
            let tg_w = 8usize.min(pso.max_threads.max(1));
            let tg_h = 8usize.min((pso.max_threads / tg_w).max(1));
            let grid = MTLSize { width, height, depth: 1 };
            let tg = MTLSize { width: tg_w, height: tg_h, depth: 1 };
            let dispatch: extern "C" fn(Id, Sel, MTLSize, MTLSize) =
                std::mem::transmute(objc_msgSend as *const c_void);
            dispatch(enc, sel("dispatchThreads:threadsPerThreadgroup:"), grid, tg);

            msg0_void(enc, sel("endEncoding"));
            msg0_void(cmd, sel("commit"));
            msg0_void(cmd, sel("waitUntilCompleted"));
            let error = msg0_id(cmd, sel("error"));
            if !error.is_null() {
                return Err(format!("Metal compute failed: {}", nserror_to_string(error)));
            }
            Ok(())
        }
    }

    /// Dispatch a sequence of dependent 2D compute passes in ONE Metal command buffer (zero CPU sync stalls).
    pub fn dispatch_2d_chain_sync(
        &self,
        passes: &[(&MetalComputePipeline, &[MetalArg<'_>], usize, usize)],
    ) -> Result<(), String> {
        let _pool = AutoreleasePool::new();
        unsafe {
            let cmd = msg0_id(self.raw, sel("commandBuffer"));
            if cmd.is_null() { return Err("Metal: commandBuffer returned nil".into()); }
            let enc = msg0_id(cmd, sel("computeCommandEncoder"));
            if enc.is_null() { return Err("Metal: computeCommandEncoder returned nil".into()); }

            let dispatch: extern "C" fn(Id, Sel, MTLSize, MTLSize) =
                std::mem::transmute(objc_msgSend as *const c_void);

            for &(pso, args, w, h) in passes {
                msg1_void(enc, sel("setComputePipelineState:"), pso.raw);
                bind_metal_args(enc, args);
                let tg_w = 8usize.min(pso.max_threads.max(1));
                let tg_h = 8usize.min((pso.max_threads / tg_w).max(1));
                dispatch(
                    enc,
                    sel("dispatchThreads:threadsPerThreadgroup:"),
                    MTLSize { width: w, height: h, depth: 1 },
                    MTLSize { width: tg_w, height: tg_h, depth: 1 },
                );
            }

            msg0_void(enc, sel("endEncoding"));
            msg0_void(cmd, sel("commit"));
            msg0_void(cmd, sel("waitUntilCompleted"));
            let error = msg0_id(cmd, sel("error"));
            if !error.is_null() {
                return Err(format!("Metal compute failed: {}", nserror_to_string(error)));
            }
            Ok(())
        }
    }
}

impl Drop for MetalCommandQueue {
    fn drop(&mut self) { unsafe { msg0_void(self.raw, sel("release")); } }
}
