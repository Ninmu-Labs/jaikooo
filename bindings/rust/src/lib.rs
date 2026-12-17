//! Safe Rust bindings for Ninmu Labs `libjaikooo` (AMD Strix Halo bare-metal LLM engine).

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};
use std::ptr;

pub const ABI_VERSION: u32 = 1;

#[repr(C)]
pub struct JkoCtx {
    _private: [u8; 0],
}

#[repr(C)]
pub struct JkoConfig {
    pub abi_version: u32,
    pub model_path: *const c_char,
    pub draft_path: *const c_char,
}

#[repr(C)]
pub struct JkoGenParams {
    pub max_tokens: i32,
    pub use_chat_template: bool,
    pub enable_thinking: bool,
    pub stop_seqs: *const *const c_char,
    pub n_stop_seqs: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GenStats {
    pub prompt_tokens: i32,
    pub generated_tokens: i32,
    pub context_pos: u32,
    pub prefix_cached_toks: u32,
    pub prefill_ms: f64,
    pub ttft_ms: f64,
    pub decode_s: f64,
    pub decode_tps: f64,
    pub gpu_ms_per_tok: f64,
    pub eff_gbs: f64,
    pub spec_accept_len: f64,
    pub spec_verify_steps: u64,
    pub spec_accepted_toks: u64,
    pub dflash_draft_ms: f64,
    pub dflash_inject_ms: f64,
    pub load_s: f64,
    pub vram_gib: f64,
    pub rss_mib: f64,
    pub watts: f64,
    pub is_jko: bool,
    pub dflash2_active: bool,
    pub model_name: [c_char; 128],
}

type StreamCb = extern "C" fn(*const c_char, u32, *mut c_void) -> bool;

extern "C" {
    fn jko_version() -> *const c_char;
    fn jko_abi_version() -> u32;
    fn jko_open(cfg: *const JkoConfig) -> *mut JkoCtx;
    fn jko_close(ctx: *mut JkoCtx);
    fn jko_reset(ctx: *mut JkoCtx);
    fn jko_get_stats(ctx: *const JkoCtx, out: *mut GenStats);
    fn jko_generate(
        ctx: *mut JkoCtx,
        prompt: *const c_char,
        params: *const JkoGenParams,
        cb: Option<StreamCb>,
        user_data: *mut c_void,
        out_stats: *mut GenStats,
    ) -> i32;
}

pub struct Engine {
    ctx: *mut JkoCtx,
}

unsafe impl Send for Engine {}

impl Engine {
    pub fn open(model_path: &str, draft_path: Option<&str>) -> Result<Self, String> {
        let abi = unsafe { jko_abi_version() };
        if abi != ABI_VERSION {
            return Err(format!("libjaikooo ABI mismatch: expected {ABI_VERSION}, got {abi}"));
        }
        let c_model = CString::new(model_path).map_err(|e| e.to_string())?;
        let c_draft = match draft_path {
            Some(p) => Some(CString::new(p).map_err(|e| e.to_string())?),
            None => None,
        };
        let cfg = JkoConfig {
            abi_version: ABI_VERSION,
            model_path: c_model.as_ptr(),
            draft_path: c_draft.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
        };
        let ctx = unsafe { jko_open(&cfg) };
        if ctx.is_null() {
            return Err(format!("jko_open failed for {model_path}"));
        }
        Ok(Self { ctx })
    }

    pub fn version() -> &'static str {
        unsafe { CStr::from_ptr(jko_version()).to_str().unwrap_or("unknown") }
    }

    pub fn reset(&mut self) {
        unsafe { jko_reset(self.ctx) };
    }

    pub fn stats(&self) -> GenStats {
        let mut st = unsafe { std::mem::zeroed::<GenStats>() };
        unsafe { jko_get_stats(self.ctx, &mut st) };
        st
    }

    pub fn generate_stream<F>(
        &mut self,
        prompt: &str,
        max_tokens: i32,
        chat_template: bool,
        thinking: bool,
        mut on_token: F,
    ) -> Result<GenStats, String>
    where
        F: FnMut(&str) -> bool,
    {
        extern "C" fn trampoline<F: FnMut(&str) -> bool>(
            piece: *const c_char,
            _tok_id: u32,
            ud: *mut c_void,
        ) -> bool {
            let cb = unsafe { &mut *(ud as *mut F) };
            let s = unsafe { CStr::from_ptr(piece) }.to_string_lossy();
            cb(&s)
        }
        let c_prompt = CString::new(prompt).map_err(|e| e.to_string())?;
        let params = JkoGenParams {
            max_tokens,
            use_chat_template: chat_template,
            enable_thinking: thinking,
            stop_seqs: ptr::null(),
            n_stop_seqs: 0,
        };
        let mut st = unsafe { std::mem::zeroed::<GenStats>() };
        let rc = unsafe {
            jko_generate(
                self.ctx,
                c_prompt.as_ptr(),
                &params,
                Some(trampoline::<F>),
                (&mut on_token as *mut F).cast::<c_void>(),
                &mut st,
            )
        };
        if rc < 0 {
            return Err(format!("jko_generate failed with code {rc}"));
        }
        Ok(st)
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe { jko_close(self.ctx) };
            self.ctx = ptr::null_mut();
        }
    }
}
