//! Zero-import WebAssembly C-ABI bridge for `jolteon` (Node, Deno, Bun, Workers, browsers).

use jolteon_dsl::{gbnf_grammar, spec_text, Session};
use std::cell::RefCell;
use std::collections::BTreeMap;

struct WasmState {
    next_id: u32,
    sessions: BTreeMap<u32, Session>,
    result_buf: Vec<u8>,
    result_is_err: u32,
}

impl WasmState {
    fn new() -> Self {
        Self { next_id: 1, sessions: BTreeMap::new(), result_buf: Vec::new(), result_is_err: 0 }
    }
    fn set_ok_bytes(&mut self, b: Vec<u8>) -> u32 {
        self.result_buf = b;
        self.result_is_err = 0;
        self.result_buf.len() as u32
    }
    fn set_ok_str(&mut self, s: impl Into<String>) -> u32 {
        self.set_ok_bytes(s.into().into_bytes())
    }
    fn set_err(&mut self, m: impl Into<String>) -> u32 {
        self.result_buf = m.into().into_bytes();
        self.result_is_err = 1;
        self.result_buf.len() as u32
    }
}

thread_local! { static STATE: RefCell<WasmState> = RefCell::new(WasmState::new()); }

unsafe fn read_utf8(ptr: *const u8, len: usize) -> Result<String, String> {
    if len == 0 { return Ok(String::new()); }
    std::str::from_utf8(std::slice::from_raw_parts(ptr, len))
        .map(|s| s.to_string())
        .map_err(|e| format!("utf8: {e}"))
}

#[no_mangle]
pub extern "C" fn jolteon_alloc(len: usize) -> *mut u8 {
    let mut b = Vec::<u8>::with_capacity(len.max(1));
    let p = b.as_mut_ptr();
    std::mem::forget(b);
    p
}

#[no_mangle]
pub extern "C" fn jolteon_dealloc(ptr: *mut u8, len: usize) {
    if !ptr.is_null() {
        unsafe { let _ = Vec::from_raw_parts(ptr, 0, len.max(1)); }
    }
}

#[no_mangle]
pub extern "C" fn jolteon_result_ptr() -> *const u8 {
    STATE.with(|s| s.borrow().result_buf.as_ptr())
}

#[no_mangle]
pub extern "C" fn jolteon_result_len() -> u32 {
    STATE.with(|s| s.borrow().result_buf.len() as u32)
}

#[no_mangle]
pub extern "C" fn jolteon_result_is_err() -> u32 {
    STATE.with(|s| s.borrow().result_is_err)
}

#[no_mangle]
pub extern "C" fn jolteon_spec(gbnf: u32) -> u32 {
    STATE.with(|s| s.borrow_mut().set_ok_str(if gbnf != 0 { gbnf_grammar() } else { spec_text() }))
}

#[no_mangle]
pub extern "C" fn jolteon_session_new() -> u32 {
    STATE.with(|st| {
        let mut s = st.borrow_mut();
        let id = s.next_id;
        s.next_id = s.next_id.wrapping_add(1).max(1);
        s.sessions.insert(id, Session::new());
        id
    })
}

#[no_mangle]
pub extern "C" fn jolteon_session_free(id: u32) {
    STATE.with(|st| { st.borrow_mut().sessions.remove(&id); });
}

#[no_mangle]
pub extern "C" fn jolteon_session_load(
    id: u32,
    name_ptr: *const u8, name_len: usize,
    ext_ptr: *const u8, ext_len: usize,
    data_ptr: *const u8, data_len: usize,
) -> u32 {
    let name = match unsafe { read_utf8(name_ptr, name_len) } { Ok(v) => v, Err(e) => return STATE.with(|s| s.borrow_mut().set_err(e)) };
    let ext = match unsafe { read_utf8(ext_ptr, ext_len) } { Ok(v) => v, Err(e) => return STATE.with(|s| s.borrow_mut().set_err(e)) };
    let data = if data_len == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(data_ptr, data_len) } };
    STATE.with(|st| {
        let mut s = st.borrow_mut();
        let Some(sess) = s.sessions.get_mut(&id) else { return s.set_err(format!("invalid session {id}")); };
        match sess.load_bytes(&name, &ext, data) {
            Ok(txt) => s.set_ok_str(txt),
            Err(e) => s.set_err(e),
        }
    })
}

#[no_mangle]
pub extern "C" fn jolteon_session_eval(id: u32, ptr: *const u8, len: usize, strict: u32) -> u32 {
    let code = match unsafe { read_utf8(ptr, len) } { Ok(v) => v, Err(e) => return STATE.with(|s| s.borrow_mut().set_err(e)) };
    STATE.with(|st| {
        let mut s = st.borrow_mut();
        let Some(sess) = s.sessions.get_mut(&id) else { return s.set_err(format!("invalid session {id}")); };
        let out = sess.eval(&code, strict != 0);
        if out.rendered && (out.ok || strict == 0) { s.set_ok_str(out.summary) } else { s.set_err(out.summary) }
    })
}

#[no_mangle]
pub extern "C" fn jolteon_session_inspect(id: u32) -> u32 {
    STATE.with(|st| {
        let mut s = st.borrow_mut();
        let Some(sess) = s.sessions.get_mut(&id) else { return s.set_err(format!("invalid session {id}")); };
        let txt = sess.inspect(None);
        s.set_ok_str(txt)
    })
}

#[no_mangle]
pub extern "C" fn jolteon_session_tx(
    id: u32,
    action_ptr: *const u8, action_len: usize,
    tag_ptr: *const u8, tag_len: usize,
) -> u32 {
    let action = match unsafe { read_utf8(action_ptr, action_len) } { Ok(v) => v, Err(e) => return STATE.with(|s| s.borrow_mut().set_err(e)) };
    let tag = match unsafe { read_utf8(tag_ptr, tag_len) } { Ok(v) => v, Err(e) => return STATE.with(|s| s.borrow_mut().set_err(e)) };
    STATE.with(|st| {
        let mut s = st.borrow_mut();
        let Some(sess) = s.sessions.get_mut(&id) else { return s.set_err(format!("invalid session {id}")); };
        match action.as_str() {
            "checkpoint" => { sess.checkpoint(&tag); s.set_ok_str(format!("checkpoint '{tag}' saved")) }
            "rollback" => match sess.rollback(&tag) { Ok(()) => s.set_ok_str(format!("rolled back to '{tag}'")), Err(e) => s.set_err(e) },
            "undo" => match sess.undo() { Ok(()) => s.set_ok_str("undid last op"), Err(e) => s.set_err(e) },
            "reset" => { sess.reset(); s.set_ok_str("scene reset") }
            _ => s.set_err(format!("unknown tx action '{action}'")),
        }
    })
}

#[no_mangle]
pub extern "C" fn jolteon_session_export(id: u32, fmt_ptr: *const u8, fmt_len: usize) -> u32 {
    let fmt = match unsafe { read_utf8(fmt_ptr, fmt_len) } { Ok(v) => v, Err(e) => return STATE.with(|s| s.borrow_mut().set_err(e)) };
    STATE.with(|st| {
        let mut s = st.borrow_mut();
        let Some(sess) = s.sessions.get_mut(&id) else { return s.set_err(format!("invalid session {id}")); };
        match fmt.as_str() {
            "png" => { let b = sess.export_png(); s.set_ok_bytes(b) }
            "exr" => { let b = sess.export_exr(); s.set_ok_bytes(b) }
            "turn6" | "4view" => match sess.export_contact_sheet(&fmt) {
                Ok(b) => s.set_ok_bytes(b),
                Err(e) => s.set_err(e),
            },
            _ => s.set_err(format!("unsupported export format '{fmt}'")),
        }
    })
}
