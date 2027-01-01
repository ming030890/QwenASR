// Vendored from https://github.com/ming030890/anotheropencc (MIT License)
#![allow(dead_code)]
//! anotheropencc: Ultra-lightweight, zero-dependency, mmap-friendly bidirectional
//! Simplified <-> Hong Kong Traditional Chinese (Cantonese) converter.
//!
//! - Zero external crates (no tflite, no onnxruntime, no torch).
//! - Supports unified bidirectional `AOCC04` (shared embeddings + `s2hk` + `hk2s`).
//! - Zero-copy borrowed slices directly over an `mmap`'d `.aocc` file.
//! - O(1) flat LUT for 1:1 CJK chars; NEON INT8 2-layer ReLU MLP + hashed n-gram residual on ambiguous chars.

use std::fs::File;
use std::io;
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::slice;


const CJK_START: u32 = 0x4E00;
const CJK_END: u32 = 0x9FFF;
const CJK_LEN: usize = (CJK_END - CJK_START + 1) as usize;

const PAD_ID: u16 = 0;
const BOS_ID: u16 = 1;
const EOS_ID: u16 = 2;
const UNK_ID: u16 = 3;
const ENG_ID: u16 = 4;
const NUM_ID: u16 = 5;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Direction {
    S2Hk = 0,
    Hk2S = 1,
}

/// Minimal zero-dependency read-only memory-mapped file wrapper (POSIX `mmap` on Unix,
/// aligned heap buffer fallback on non-Unix platforms such as Windows).
#[cfg(unix)]
pub struct MmapFile {
    ptr: *mut u8,
    len: usize,
}

#[cfg(unix)]
unsafe impl Send for MmapFile {}
#[cfg(unix)]
unsafe impl Sync for MmapFile {}

#[cfg(unix)]
extern "C" {
    fn mmap(
        addr: *mut std::ffi::c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut std::ffi::c_void;
    fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
}

#[cfg(unix)]
const PROT_READ: i32 = 1;
#[cfg(unix)]
const MAP_PRIVATE: i32 = 2;
#[cfg(unix)]
const MAP_FAILED: *mut std::ffi::c_void = !0usize as *mut std::ffi::c_void;

#[cfg(unix)]
impl MmapFile {
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len() as usize;
        if len < 256 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "file too small"));
        }
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { ptr: ptr as *mut u8, len })
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        unsafe { slice::from_raw_parts(self.ptr, self.len) }
    }
}

#[cfg(unix)]
impl Drop for MmapFile {
    fn drop(&mut self) {
        unsafe {
            let _ = munmap(self.ptr as *mut std::ffi::c_void, self.len);
        }
    }
}

#[cfg(not(unix))]
pub struct MmapFile {
    // 8-byte aligned heap storage so cast_slice::<u16|u32|f32> is always properly aligned,
    // and moving MmapFile keeps the buffer pointer stable (for FFI AoccHandle).
    buf: Box<[u64]>,
    len: usize,
}

#[cfg(not(unix))]
impl MmapFile {
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        use std::io::Read;
        let mut file = File::open(path)?;
        let len = file.metadata()?.len() as usize;
        if len < 256 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "file too small"));
        }
        let words = (len + 7) / 8;
        let mut buf = vec![0u64; words].into_boxed_slice();
        let byte_slice = unsafe { slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut u8, len) };
        file.read_exact(byte_slice)?;
        Ok(Self { buf, len })
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        unsafe { slice::from_raw_parts(self.buf.as_ptr() as *const u8, self.len) }
    }
}

struct DirHead<'a> {
    prepass_1to1: bool,
    early_exit_i32: i32,
    h1: usize,
    h2: usize,
    ngram_buckets: usize,
    ngram_arity: usize,
    ngram_scale: f32,

    cjk_conv_lut: &'a [u32],
    extra_conv: &'a [[u32; 2]],
    amb_meta: &'a [[u16; 2]],
    amb_def_emb: &'a [u16],
    cand_chars: &'a [u32],

    fc1_q: &'a [i8],
    fc1_s: &'a [f32],
    fc1_b: &'a [f32],
    fc2_q: &'a [i8],
    fc2_s: &'a [f32],
    fc2_b: &'a [f32],
    out_q: &'a [i8],
    out_s: &'a [f32],
    out_b: &'a [f32],
    ngram_q: &'a [i8],
}

/// Zero-copy borrowed converter view over an `AOCC04` (or legacy `AOCC03`) byte buffer.
pub struct Converter<'a> {
    vocab_size: usize,
    embed_dim: usize,
    window: usize,

    cjk_emb_lut: &'a [u16],
    extra_emb: &'a [[u32; 2]],
    ascii_emb_lut: [u16; 128],
    embed_q: &'a [i8],
    embed_s: &'a [f32],

    s2hk: DirHead<'a>,
    hk2s: Option<DirHead<'a>>,
}

#[inline]
fn read_u32(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn read_f32(bytes: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn cast_slice<'a, T>(bytes: &'a [u8], offset: usize, count: usize) -> Result<&'a [T], &'static str> {
    let byte_len = count
        .checked_mul(std::mem::size_of::<T>())
        .ok_or("size overflow")?;
    let end = offset.checked_add(byte_len).ok_or("offset overflow")?;
    if end > bytes.len() {
        return Err("truncated AOCC file");
    }
    let ptr = unsafe { bytes.as_ptr().add(offset) };
    if (ptr as usize) % std::mem::align_of::<T>() != 0 {
        return Err("unaligned slice in AOCC file");
    }
    Ok(unsafe { slice::from_raw_parts(ptr as *const T, count) })
}

#[inline(always)]
fn mix_hash(mut x: u64, mask: u64) -> usize {
    const M2: u64 = 0xBF58_476D_1CE4_E5B9;
    x ^= x >> 30;
    x = x.wrapping_mul(M2);
    x ^= x >> 27;
    (x & mask) as usize
}

#[inline(always)]
fn compute_ngram_hashes(amb_idx: usize, win: &[u16; 8], mask: u64) -> [usize; 7] {
    const M1: u64 = 0x9E37_79B9_7F4A_7C15;
    const M2: u64 = 0xBF58_476D_1CE4_E5B9;
    const M3: u64 = 0x94D0_49BB_1331_11EB;
    const M4: u64 = 0x517C_C1B7_2722_0A95;
    let a = amb_idx as u64;
    let l3 = win[1] as u64;
    let l2 = win[2] as u64;
    let l1 = win[3] as u64;
    let r1 = win[4] as u64;
    let r2 = win[5] as u64;
    let r3 = win[6] as u64;
    let am1 = a.wrapping_mul(M1);
    [
        mix_hash(am1 ^ l1.wrapping_mul(M2) ^ 1, mask),
        mix_hash(am1 ^ r1.wrapping_mul(M3) ^ 2, mask),
        mix_hash(am1 ^ l1.wrapping_mul(M2) ^ r1.wrapping_mul(M3) ^ 3, mask),
        mix_hash(am1 ^ l2.wrapping_mul(M4) ^ l1.wrapping_mul(M2) ^ 4, mask),
        mix_hash(am1 ^ r1.wrapping_mul(M3) ^ r2.wrapping_mul(M4) ^ 5, mask),
        mix_hash(am1 ^ l3.wrapping_mul(M3) ^ l2.wrapping_mul(M4) ^ l1.wrapping_mul(M2) ^ 6, mask),
        mix_hash(am1 ^ r1.wrapping_mul(M2) ^ r2.wrapping_mul(M4) ^ r3.wrapping_mul(M3) ^ 7, mask),
    ]
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn quantize_f32_to_i8(x: &[f32], q: &mut [i8]) -> f32 {
    use std::arch::aarch64::*;
    let n = x.len();
    unsafe {
        let xp = x.as_ptr();
        let qp = q.as_mut_ptr();
        let mut vmax0 = vdupq_n_f32(0.0);
        let mut vmax1 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 8 <= n {
            vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(xp.add(i))));
            vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(xp.add(i + 4))));
            i += 8;
        }
        let mut max_abs = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
        while i < n {
            let a = (*xp.add(i)).abs();
            if a > max_abs {
                max_abs = a;
            }
            i += 1;
        }
        if max_abs < 1e-8 {
            std::ptr::write_bytes(qp, 0, n);
            return 0.0;
        }
        let inv = 127.0 / max_abs;
        let vinv = vdupq_n_f32(inv);
        let mut j = 0usize;
        while j + 16 <= n {
            let s0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp.add(j)), vinv));
            let s1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp.add(j + 4)), vinv));
            let s2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp.add(j + 8)), vinv));
            let s3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp.add(j + 12)), vinv));
            let p01 = vcombine_s16(vqmovn_s32(s0), vqmovn_s32(s1));
            let p23 = vcombine_s16(vqmovn_s32(s2), vqmovn_s32(s3));
            let bytes = vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23));
            vst1q_s8(qp.add(j), bytes);
            j += 16;
        }
        while j < n {
            *qp.add(j) = (*xp.add(j) * inv).round() as i8;
            j += 1;
        }
        max_abs / 127.0
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn quantize_f32_to_i8(x: &[f32], q: &mut [i8]) -> f32 {
    let mut max_abs = 0.0f32;
    for &v in x {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs < 1e-8 {
        for v in q.iter_mut() {
            *v = 0;
        }
        return 0.0;
    }
    let inv = 127.0 / max_abs;
    for (dst, &src) in q.iter_mut().zip(x.iter()) {
        *dst = (src * inv).round() as i8;
    }
    max_abs / 127.0
}

/// Rescale already-quantized INT8 embeddings directly into `x_q` without an intermediate `f32` buffer!
/// Since each embedding row is already `row_i8 * embed_s[tid]`, the max abs of `x` is simply
/// `max_s (127 * embed_s[tid_s])` (or exact max over row), so each slot `s` only needs a single
/// integer-to-integer rescale `round(row[j] * (embed_s[tid_s] / x_scale))` in NEON!
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn pack_window_embeds_i8(
    win_ids: &[u16; 8],
    vocab_size: usize,
    d: usize,
    embed_q: &[i8],
    embed_s: &[f32],
    x_q: &mut [i8],
) -> f32 {
    use std::arch::aarch64::*;
    // 1. Find max_scale across the 8 slots (each embedding row has max |row_i8| <= 127,
    //    so max_abs <= 127 * max_scale — using exact max_scale is exact when rows are full-range!).
    let mut max_s = 0.0f32;
    let mut scales = [0.0f32; 8];
    for s_i in 0..8 {
        let tid = win_ids[s_i] as usize;
        if tid != PAD_ID as usize && tid < vocab_size {
            let sc = unsafe { *embed_s.get_unchecked(tid) };
            scales[s_i] = sc;
            if sc > max_s {
                max_s = sc;
            }
        }
    }
    if max_s < 1e-8 {
        unsafe { std::ptr::write_bytes(x_q.as_mut_ptr(), 0, 8 * d) };
        return 0.0;
    }
    let inv_max_s = 1.0 / max_s;
    unsafe {
        let eq_base = embed_q.as_ptr();
        let xq_base = x_q.as_mut_ptr();
        for s_i in 0..8 {
            let dst = xq_base.add(s_i * d);
            let sc = scales[s_i];
            if sc == 0.0 {
                std::ptr::write_bytes(dst, 0, d);
                continue;
            }
            let tid = win_ids[s_i] as usize;
            let src = eq_base.add(tid * d);
            let ratio = sc * inv_max_s;
            if ratio > 0.999 {
                // Exact copy for the dominant-scale slot (zero math!)
                std::ptr::copy_nonoverlapping(src, dst, d);
            } else {
                let vr = vdupq_n_f32(ratio);
                let mut j = 0usize;
                while j + 16 <= d {
                    let v8 = vld1q_s8(src.add(j));
                    let lo16 = vmovl_s8(vget_low_s8(v8));
                    let hi16 = vmovl_s8(vget_high_s8(v8));
                    let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
                    let f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
                    let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
                    let f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));
                    let q0 = vcvtnq_s32_f32(vmulq_f32(f0, vr));
                    let q1 = vcvtnq_s32_f32(vmulq_f32(f1, vr));
                    let q2 = vcvtnq_s32_f32(vmulq_f32(f2, vr));
                    let q3 = vcvtnq_s32_f32(vmulq_f32(f3, vr));
                    let p01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
                    let p23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
                    vst1q_s8(dst.add(j), vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23)));
                    j += 16;
                }
                while j < d {
                    *dst.add(j) = ((*src.add(j) as f32) * ratio).round() as i8;
                    j += 1;
                }
            }
        }
    }
    max_s
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn pack_window_embeds_i8(
    win_ids: &[u16; 8],
    vocab_size: usize,
    d: usize,
    embed_q: &[i8],
    embed_s: &[f32],
    x_q: &mut [i8],
) -> f32 {
    let mut max_s = 0.0f32;
    let mut scales = [0.0f32; 8];
    for s_i in 0..8 {
        let tid = win_ids[s_i] as usize;
        if tid != PAD_ID as usize && tid < vocab_size {
            let sc = embed_s[tid];
            scales[s_i] = sc;
            if sc > max_s {
                max_s = sc;
            }
        }
    }
    if max_s < 1e-8 {
        for v in x_q[..8 * d].iter_mut() { *v = 0; }
        return 0.0;
    }
    let inv_max_s = 1.0 / max_s;
    for s_i in 0..8 {
        let dst = &mut x_q[s_i * d..(s_i + 1) * d];
        let sc = scales[s_i];
        if sc == 0.0 {
            for v in dst.iter_mut() { *v = 0; }
            continue;
        }
        let tid = win_ids[s_i] as usize;
        let src = &embed_q[tid * d..(tid + 1) * d];
        let ratio = sc * inv_max_s;
        for j in 0..d {
            dst[j] = ((src[j] as f32) * ratio).round() as i8;
        }
    }
    max_s
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_dot_s8(
    acc: std::arch::aarch64::int32x4_t,
    a: std::arch::aarch64::int8x16_t,
    b: std::arch::aarch64::int8x16_t,
) -> std::arch::aarch64::int32x4_t {
    use std::arch::aarch64::*;
    let prod_lo = vmull_s8(vget_low_s8(a), vget_low_s8(b));
    let prod_hi = vmull_high_s8(a, b);
    vpadalq_s16(vpadalq_s16(acc, prod_lo), prod_hi)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn dot_i8_i8(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::aarch64::*;
    let n = a.len();
    let mut i = 0usize;
    unsafe {
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);
        let mut acc2 = vdupq_n_s32(0);
        let mut acc3 = vdupq_n_s32(0);
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        while i + 64 <= n {
            acc0 = neon_dot_s8(acc0, vld1q_s8(ap.add(i)), vld1q_s8(bp.add(i)));
            acc1 = neon_dot_s8(acc1, vld1q_s8(ap.add(i + 16)), vld1q_s8(bp.add(i + 16)));
            acc2 = neon_dot_s8(acc2, vld1q_s8(ap.add(i + 32)), vld1q_s8(bp.add(i + 32)));
            acc3 = neon_dot_s8(acc3, vld1q_s8(ap.add(i + 48)), vld1q_s8(bp.add(i + 48)));
            i += 64;
        }
        while i + 16 <= n {
            acc0 = neon_dot_s8(acc0, vld1q_s8(ap.add(i)), vld1q_s8(bp.add(i)));
            i += 16;
        }
        let sum_vec = vaddq_s32(vaddq_s32(acc0, acc1), vaddq_s32(acc2, acc3));
        let mut sum = vaddvq_s32(sum_vec);
        while i < n {
            sum += (*ap.add(i) as i32) * (*bp.add(i) as i32);
            i += 1;
        }
        sum
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn dot_i8_i8(a: &[i8], b: &[i8]) -> i32 {
    let mut sum = 0i32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += (x as i32) * (y as i32);
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn dot4_i8_i8(a: &[i8], b0: &[i8], b1: &[i8], b2: &[i8], b3: &[i8]) -> [i32; 4] {
    use std::arch::aarch64::*;
    let n = a.len();
    let mut i = 0usize;
    unsafe {
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);
        let mut acc2 = vdupq_n_s32(0);
        let mut acc3 = vdupq_n_s32(0);
        let ap = a.as_ptr();
        let p0 = b0.as_ptr();
        let p1 = b1.as_ptr();
        let p2 = b2.as_ptr();
        let p3 = b3.as_ptr();
        while i + 16 <= n {
            let va = vld1q_s8(ap.add(i));
            acc0 = neon_dot_s8(acc0, va, vld1q_s8(p0.add(i)));
            acc1 = neon_dot_s8(acc1, va, vld1q_s8(p1.add(i)));
            acc2 = neon_dot_s8(acc2, va, vld1q_s8(p2.add(i)));
            acc3 = neon_dot_s8(acc3, va, vld1q_s8(p3.add(i)));
            i += 16;
        }
        let mut s0 = vaddvq_s32(acc0);
        let mut s1 = vaddvq_s32(acc1);
        let mut s2 = vaddvq_s32(acc2);
        let mut s3 = vaddvq_s32(acc3);
        while i < n {
            let x = *ap.add(i) as i32;
            s0 += x * (*p0.add(i) as i32);
            s1 += x * (*p1.add(i) as i32);
            s2 += x * (*p2.add(i) as i32);
            s3 += x * (*p3.add(i) as i32);
            i += 1;
        }
        [s0, s1, s2, s3]
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn dot4_i8_i8(a: &[i8], b0: &[i8], b1: &[i8], b2: &[i8], b3: &[i8]) -> [i32; 4] {
    [dot_i8_i8(a, b0), dot_i8_i8(a, b1), dot_i8_i8(a, b2), dot_i8_i8(a, b3)]
}

/// Reusable scratch buffers to avoid per-sentence heap allocations.
#[derive(Default)]
pub struct Scratch {
    tok_ids: Vec<u16>,
    amb_positions: Vec<(usize, u8, usize, usize)>, // (byte_off, orig_utf8_len, tok_idx, amb_idx)
}

fn parse_dir_head<'a>(bytes: &'a [u8], hdr_off: usize, in_dim: usize) -> Result<DirHead<'a>, &'static str> {
    let h = |idx: usize| read_u32(bytes, hdr_off + idx * 4) as usize;
    let flags = h(0);
    let prepass_1to1 = (flags & 1) != 0;
    let early_exit_i32 = (flags >> 16) as i32;
    let h1 = h(1);
    let h2 = h(2);
    let num_amb = h(3);
    let total_slots = h(4);
    let num_extra_conv = h(5);
    let ngram_buckets = h(6);
    let ngram_arity = h(7);
    let ngram_scale = read_f32(bytes, hdr_off + 23 * 4);

    Ok(DirHead {
        prepass_1to1,
        early_exit_i32,
        h1,
        h2,
        ngram_buckets,
        ngram_arity,
        ngram_scale,
        cjk_conv_lut: cast_slice(bytes, h(8), CJK_LEN)?,
        extra_conv: cast_slice(bytes, h(9), num_extra_conv)?,
        amb_meta: cast_slice(bytes, h(10), num_amb)?,
        amb_def_emb: cast_slice(bytes, h(11), num_amb)?,
        cand_chars: cast_slice(bytes, h(12), total_slots)?,
        fc1_q: cast_slice(bytes, h(13), h1 * in_dim)?,
        fc1_s: cast_slice(bytes, h(14), h1)?,
        fc1_b: cast_slice(bytes, h(15), h1)?,
        fc2_q: cast_slice(bytes, h(16), h2 * h1)?,
        fc2_s: cast_slice(bytes, h(17), h2)?,
        fc2_b: cast_slice(bytes, h(18), h2)?,
        out_q: cast_slice(bytes, h(19), total_slots * h2)?,
        out_s: cast_slice(bytes, h(20), total_slots)?,
        out_b: cast_slice(bytes, h(21), total_slots)?,
        ngram_q: cast_slice(bytes, h(22), ngram_buckets * ngram_arity)?,
    })
}

impl<'a> Converter<'a> {
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, &'static str> {
        if bytes.len() < 256 || &bytes[0..8] != b"AOCC04\0\0" {
            return Err("invalid AOCC04 magic");
        }
        let h = |idx: usize| read_u32(bytes, 8 + idx * 4) as usize;
        let vocab_size = h(0);
        let embed_dim = h(1);
        let window = h(2);
        let num_dirs = h(3);
        let num_extra_emb = h(4);
        let in_dim = 2 * window * embed_dim;

        let s2hk = parse_dir_head(bytes, 64, in_dim)?;
        let hk2s = if num_dirs >= 2 {
            Some(parse_dir_head(bytes, 160, in_dim)?)
        } else {
            None
        };

        let extra_emb: &'a [[u32; 2]] = cast_slice(bytes, h(6), num_extra_emb)?;
        let mut ascii_emb_lut = [UNK_ID; 128];
        for pair in extra_emb {
            if pair[0] < 128 {
                ascii_emb_lut[pair[0] as usize] = pair[1] as u16;
            }
        }

        Ok(Self {
            vocab_size,
            embed_dim,
            window,
            cjk_emb_lut: cast_slice(bytes, h(5), CJK_LEN)?,
            extra_emb,
            ascii_emb_lut,
            embed_q: cast_slice(bytes, h(7), vocab_size * embed_dim)?,
            embed_s: cast_slice(bytes, h(8), vocab_size)?,
            s2hk,
            hk2s,
        })
    }

    #[inline(always)]
    fn lookup_conv(dir: &DirHead<'a>, cp: u32) -> u32 {
        if cp >= CJK_START && cp <= CJK_END {
            unsafe { *dir.cjk_conv_lut.get_unchecked((cp - CJK_START) as usize) }
        } else if cp < 0x3400 || (cp > 0x9FFF && cp < 0xF900) {
            0
        } else if !dir.extra_conv.is_empty() {
            match dir.extra_conv.binary_search_by_key(&cp, |pair| pair[0]) {
                Ok(idx) => dir.extra_conv[idx][1],
                Err(_) => 0,
            }
        } else {
            0
        }
    }

    #[inline(always)]
    fn lookup_emb(&self, cp: u32) -> u16 {
        if cp >= CJK_START && cp <= CJK_END {
            unsafe { *self.cjk_emb_lut.get_unchecked((cp - CJK_START) as usize) }
        } else if !self.extra_emb.is_empty() {
            match self.extra_emb.binary_search_by_key(&cp, |pair| pair[0]) {
                Ok(idx) => self.extra_emb[idx][1] as u16,
                Err(_) => UNK_ID,
            }
        } else {
            UNK_ID
        }
    }

    #[inline]
    fn disambiguate(&self, dir: &DirHead<'a>, tok_ids: &[u16], tok_pos: usize, amb_idx: usize) -> char {
        let w = self.window;
        let l = tok_ids.len();
        let mut win_ids = [0u16; 8];

        // 1. Gather ±window token IDs only (8 loads)
        let mut slot = 0usize;
        for off in -(w as isize)..=(w as isize) {
            if off == 0 {
                continue;
            }
            let pos = tok_pos as isize + off;
            win_ids[slot] = if pos < 0 {
                if pos == -1 { BOS_ID } else { PAD_ID }
            } else if (pos as usize) >= l {
                if (pos as usize) == l { EOS_ID } else { PAD_ID }
            } else {
                unsafe { *tok_ids.get_unchecked(pos as usize) }
            };
            slot += 1;
        }

        let [cand_off, cand_cnt] = dir.amb_meta[amb_idx];
        let cand_off = cand_off as usize;
        let cand_cnt = cand_cnt as usize;

        // 2. Stage 1 Fast-Path: Pure-integer Hashed N-gram Cascade (~15 ns!)
        let mut ng_i32 = [0i32; 8];
        if dir.ngram_buckets > 0 {
            let hashes = compute_ngram_hashes(amb_idx, &win_ids, (dir.ngram_buckets - 1) as u64);
            let na = dir.ngram_arity;
            for &h_idx in &hashes {
                let base = h_idx * na;
                for k in 0..cand_cnt {
                    ng_i32[k] += unsafe { *dir.ngram_q.get_unchecked(base + k) } as i32;
                }
            }
            if dir.early_exit_i32 > 0 {
                let mut best_k = 0usize;
                let mut best_v = i32::MIN;
                let mut second_v = i32::MIN;
                for k in 0..cand_cnt {
                    let v = ng_i32[k];
                    if v > best_v {
                        second_v = best_v;
                        best_v = v;
                        best_k = k;
                    } else if v > second_v {
                        second_v = v;
                    }
                }
                if best_v - second_v >= dir.early_exit_i32 {
                    return unsafe { char::from_u32_unchecked(*dir.cand_chars.get_unchecked(cand_off + best_k)) };
                }
            }
        }

        // 3. Stage 2 Slow-Path (only ~8-15% uncertain ambiguous chars): NEON INT8 MLP
        let d = self.embed_dim;
        let in_dim = 2 * w * d;
        let mut x_q = [0i8; 512];
        let mut h1_buf = [0.0f32; 256];
        let mut h1_q = [0i8; 256];
        let mut h2_buf = [0.0f32; 128];
        let mut h2_q = [0i8; 128];

        let x_scale = pack_window_embeds_i8(
            &win_ids,
            self.vocab_size,
            d,
            self.embed_q,
            self.embed_s,
            &mut x_q[..in_dim],
        );
        // Skip leading/trailing PAD_ID slots (zero rows in x_q) to save FC1 memory bandwidth!
        let mut s_lo = 0usize;
        while s_lo < 2 * w && win_ids[s_lo] == PAD_ID {
            s_lo += 1;
        }
        let mut s_hi = 2 * w;
        while s_hi > s_lo && win_ids[s_hi - 1] == PAD_ID {
            s_hi -= 1;
        }
        let c_lo = s_lo * d;
        let c_hi = s_hi * d;
        let xq_slice = &x_q[c_lo..c_hi];
        let mut r = 0usize;
        while r + 4 <= dir.h1 {
            let d4 = dot4_i8_i8(
                xq_slice,
                &dir.fc1_q[r * in_dim + c_lo..r * in_dim + c_hi],
                &dir.fc1_q[(r + 1) * in_dim + c_lo..(r + 1) * in_dim + c_hi],
                &dir.fc1_q[(r + 2) * in_dim + c_lo..(r + 2) * in_dim + c_hi],
                &dir.fc1_q[(r + 3) * in_dim + c_lo..(r + 3) * in_dim + c_hi],
            );
            for k in 0..4 {
                let acc = (d4[k] as f32) * (x_scale * dir.fc1_s[r + k]) + dir.fc1_b[r + k];
                h1_buf[r + k] = if acc > 0.0 { acc } else { 0.0 };
            }
            r += 4;
        }
        while r < dir.h1 {
            let row = &dir.fc1_q[r * in_dim + c_lo..r * in_dim + c_hi];
            let acc = (dot_i8_i8(xq_slice, row) as f32) * (x_scale * dir.fc1_s[r]) + dir.fc1_b[r];
            h1_buf[r] = if acc > 0.0 { acc } else { 0.0 };
            r += 1;
        }

        let h1_scale = quantize_f32_to_i8(&h1_buf[..dir.h1], &mut h1_q[..dir.h1]);
        let h1q_slice = &h1_q[..dir.h1];
        let mut r = 0usize;
        while r + 4 <= dir.h2 {
            let d4 = dot4_i8_i8(
                h1q_slice,
                &dir.fc2_q[r * dir.h1..(r + 1) * dir.h1],
                &dir.fc2_q[(r + 1) * dir.h1..(r + 2) * dir.h1],
                &dir.fc2_q[(r + 2) * dir.h1..(r + 3) * dir.h1],
                &dir.fc2_q[(r + 3) * dir.h1..(r + 4) * dir.h1],
            );
            for k in 0..4 {
                let acc = (d4[k] as f32) * (h1_scale * dir.fc2_s[r + k]) + dir.fc2_b[r + k];
                h2_buf[r + k] = if acc > 0.0 { acc } else { 0.0 };
            }
            r += 4;
        }
        while r < dir.h2 {
            let row = &dir.fc2_q[r * dir.h1..(r + 1) * dir.h1];
            let acc = (dot_i8_i8(h1q_slice, row) as f32) * (h1_scale * dir.fc2_s[r]) + dir.fc2_b[r];
            h2_buf[r] = if acc > 0.0 { acc } else { 0.0 };
            r += 1;
        }

        let h2_scale = quantize_f32_to_i8(&h2_buf[..dir.h2], &mut h2_q[..dir.h2]);
        let h2q_slice = &h2_q[..dir.h2];

        let mut best_k = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for k in 0..cand_cnt {
            let s_idx = cand_off + k;
            let row = &dir.out_q[s_idx * dir.h2..(s_idx + 1) * dir.h2];
            let score = (dot_i8_i8(h2q_slice, row) as f32) * (h2_scale * dir.out_s[s_idx])
                + dir.out_b[s_idx]
                + (ng_i32[k] as f32) * dir.ngram_scale;
            if score > best_score {
                best_score = score;
                best_k = k;
            }
        }

        unsafe { char::from_u32_unchecked(*dir.cand_chars.get_unchecked(cand_off + best_k)) }
    }

    /// Convert `input` in the chosen direction into `out` using reusable `scratch` (zero per-call heap allocs).
    pub fn convert_into(&self, input: &str, direction: Direction, scratch: &mut Scratch, out: &mut String) {
        let dir = match direction {
            Direction::S2Hk => &self.s2hk,
            Direction::Hk2S => self.hk2s.as_ref().expect("model does not contain hk2s head"),
        };

        out.clear();
        out.reserve(input.len() + 16);
        scratch.tok_ids.clear();
        scratch.amb_positions.clear();

        // Single-pass UTF-8 decode + 1:1 LUT + direct UTF-8 output (zero intermediate Vec<char>!)
        let out_bytes = unsafe { out.as_mut_vec() };
        let bytes = input.as_bytes();
        let mut i = 0;
        let n = bytes.len();
        while i < n {
            let b = unsafe { *bytes.get_unchecked(i) };
            if b < 0x80 {
                if b.is_ascii_alphabetic() {
                    scratch.tok_ids.push(ENG_ID);
                    let start = i;
                    while i < n && unsafe { *bytes.get_unchecked(i) }.is_ascii_alphabetic() {
                        i += 1;
                    }
                    out_bytes.extend_from_slice(unsafe { bytes.get_unchecked(start..i) });
                } else if b.is_ascii_digit() {
                    scratch.tok_ids.push(NUM_ID);
                    let start = i;
                    while i < n && unsafe { *bytes.get_unchecked(i) }.is_ascii_digit() {
                        i += 1;
                    }
                    out_bytes.extend_from_slice(unsafe { bytes.get_unchecked(start..i) });
                } else {
                    scratch.tok_ids.push(unsafe { *self.ascii_emb_lut.get_unchecked(b as usize) });
                    out_bytes.push(b);
                    i += 1;
                }
            } else if b >= 0xE0 && b < 0xF0 && i + 2 < n {
                // Fast 3-byte UTF-8 path (covers all BMP CJK U+4E00..U+9FFF and CJK punctuation)
                let b1 = unsafe { *bytes.get_unchecked(i + 1) };
                let b2 = unsafe { *bytes.get_unchecked(i + 2) };
                let cp = (((b & 0x0F) as u32) << 12) | (((b1 & 0x3F) as u32) << 6) | ((b2 & 0x3F) as u32);
                let v = Self::lookup_conv(dir, cp);
                let tok_idx = scratch.tok_ids.len();
                if v == 0 {
                    scratch.tok_ids.push(self.lookup_emb(cp));
                    out_bytes.extend_from_slice(&[b, b1, b2]);
                } else if (v & 0x8000_0000) != 0 {
                    let amb_idx = (v & 0x7FFF_FFFF) as usize;
                    scratch.tok_ids.push(unsafe { *dir.amb_def_emb.get_unchecked(amb_idx) });
                    scratch.amb_positions.push((out_bytes.len(), 3, tok_idx, amb_idx));
                    out_bytes.extend_from_slice(&[b, b1, b2]);
                } else {
                    let emb_cp = if dir.prepass_1to1 { v } else { cp };
                    let tid = self.lookup_emb(emb_cp);
                    scratch.tok_ids.push(if tid != UNK_ID { tid } else { self.lookup_emb(cp) });
                    if v < 0x10000 {
                        out_bytes.extend_from_slice(&[
                            (0xE0 | (v >> 12)) as u8,
                            (0x80 | ((v >> 6) & 0x3F)) as u8,
                            (0x80 | (v & 0x3F)) as u8,
                        ]);
                    } else {
                        let mut buf = [0u8; 4];
                        let s = unsafe { char::from_u32_unchecked(v) }.encode_utf8(&mut buf);
                        out_bytes.extend_from_slice(s.as_bytes());
                    }
                }
                i += 3;
            } else {
                let ch = unsafe { input.get_unchecked(i..).chars().next().unwrap_unchecked() };
                let clen = ch.len_utf8();
                let cp = ch as u32;
                let v = Self::lookup_conv(dir, cp);
                let tok_idx = scratch.tok_ids.len();
                if v == 0 {
                    scratch.tok_ids.push(self.lookup_emb(cp));
                    out_bytes.extend_from_slice(unsafe { bytes.get_unchecked(i..i + clen) });
                } else if (v & 0x8000_0000) != 0 {
                    let amb_idx = (v & 0x7FFF_FFFF) as usize;
                    scratch.tok_ids.push(unsafe { *dir.amb_def_emb.get_unchecked(amb_idx) });
                    scratch.amb_positions.push((out_bytes.len(), clen as u8, tok_idx, amb_idx));
                    out_bytes.extend_from_slice(unsafe { bytes.get_unchecked(i..i + clen) });
                } else {
                    let emb_cp = if dir.prepass_1to1 { v } else { cp };
                    let tid = self.lookup_emb(emb_cp);
                    scratch.tok_ids.push(if tid != UNK_ID { tid } else { self.lookup_emb(cp) });
                    let mut buf = [0u8; 4];
                    let s = unsafe { char::from_u32_unchecked(v) }.encode_utf8(&mut buf);
                    out_bytes.extend_from_slice(s.as_bytes());
                }
                i += clen;
            }
        }

        // Patch ambiguous chars in-place (reverse order so rare byte-length changes never shift earlier offsets)
        let mut buf = [0u8; 4];
        for &(byte_off, orig_len, tok_idx, amb_idx) in scratch.amb_positions.iter().rev() {
            let resolved = self.disambiguate(dir, &scratch.tok_ids, tok_idx, amb_idx);
            let encoded = resolved.encode_utf8(&mut buf).as_bytes();
            let olen = orig_len as usize;
            if encoded.len() == olen {
                out_bytes[byte_off..byte_off + olen].copy_from_slice(encoded);
            } else {
                out_bytes.splice(byte_off..byte_off + olen, encoded.iter().copied());
            }
        }
    }

    pub fn s2hk(&self, input: &str) -> String {
        let mut scratch = Scratch::default();
        let mut out = String::with_capacity(input.len());
        self.convert_into(input, Direction::S2Hk, &mut scratch, &mut out);
        out
    }

    pub fn hk2s(&self, input: &str) -> String {
        let mut scratch = Scratch::default();
        let mut out = String::with_capacity(input.len());
        self.convert_into(input, Direction::Hk2S, &mut scratch, &mut out);
        out
    }

    pub fn convert(&self, input: &str) -> String {
        self.s2hk(input)
    }
}
