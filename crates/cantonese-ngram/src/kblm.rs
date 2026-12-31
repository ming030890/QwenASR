//! Compact Shared Hybrid Gated-Conv + Sliding-Window RoPE GQA LM (`KBLM03\0\0`).
//! Shares immutable per-row INT8 / FP16 weights across Quick, Preview, English, and Swipe workers,
//! with a 0.00ms precomputed `[BOS]` fast path for zero-context (`left == ""`) inference.

use crate::cnn::{
    bytes_fingerprint, EnglishCandidatePool, EnglishSuggestions, LexicalTables, SharedCausalLm,
};
use serde::Deserialize;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, OnceLock, Weak};

const MAGIC: &[u8; 8] = b"KBLM03\x00\x00";
const PREFIX_CHECKPOINTS: usize = 8;

#[derive(Deserialize)]
struct TensorDesc {
    dtype: String,
    shape: Vec<usize>,
    offset: usize,
    bytes: usize,
    #[serde(default)]
    scale_offset: usize,
    #[serde(default)]
    scale_bytes: usize,
}

#[derive(Deserialize)]
struct HeaderMeta {
    format: String,
    tokenizer: String,
    vocab_size: usize,
    head_vocab_size: usize,
    d_embed_head: usize,
    d_embed_tail: usize,
    d_model: usize,
    d_ff: usize,
    n_blocks: usize,
    block_types: Vec<String>,
    conv_kernel: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    d_head: usize,
    window_size: usize,
    rope_theta: f32,
    rms_eps: f32,
    vocab_offset: usize,
    vocab_bytes: usize,
    payload_offset: usize,
    tensors: HashMap<String, TensorDesc>,
}

struct Int8RowMatrix {
    rows: usize,
    cols: usize,
    q: Vec<i8>,
    scales: Vec<f32>,
}

impl Int8RowMatrix {
    #[inline]
    fn dequant_row(&self, row: usize, out: &mut [f32]) {
        let s = self.scales[row];
        let src = &self.q[row * self.cols..(row + 1) * self.cols];
        for (dst, &v) in out.iter_mut().zip(src) {
            *dst = v as f32 * s;
        }
    }

    #[inline]
    fn dot_single_row_quant(&self, row: usize, qx: &[i8], sx: f32) -> f32 {
        let sum = dot_i8(&self.q[row * self.cols..(row + 1) * self.cols], qx);
        (sum as f32) * (sx * self.scales[row])
    }

    fn matvec(&self, x: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.cols);
        let (qx, sx) = quantize_dynamic_act(x);
        matvec_i8_scaled(&self.q, &self.scales, &qx, sx, self.rows, self.cols)
    }
}

#[inline]
fn f16_to_f32(bits: u16) -> Result<f32, String> {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;
    let f_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal f16 -> normalized f32
            let mut m = mant;
            let mut e = 127u32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        return Err("Nonfinite FP16 weight in KBLM03".into());
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    Ok(f32::from_bits(f_bits))
}

fn decode_fp16_slice(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if bytes.len() % 2 != 0 {
        return Err("Unaligned FP16 slice".into());
    }
    bytes
        .chunks_exact(2)
        .map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
        .collect()
}

#[inline]
fn quantize_dynamic_act(x: &[f32]) -> (Vec<i8>, f32) {
    let mut max_abs = 0.0f32;
    for &v in x {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs < 1e-8 {
        return (vec![0i8; x.len()], 1.0);
    }
    let scale = max_abs / 127.0;
    let inv = 1.0 / scale;
    let q = x
        .iter()
        .map(|&v| (v * inv).round_ties_even().clamp(-127.0, 127.0) as i8)
        .collect();
    (q, scale)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn sdot_i8(
    mut acc: std::arch::aarch64::int32x4_t,
    a: std::arch::aarch64::int8x16_t,
    b: std::arch::aarch64::int8x16_t,
) -> std::arch::aarch64::int32x4_t {
    core::arch::asm!(
        "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
        acc = inout(vreg) acc,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack),
    );
    acc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_i8_sdot(qw: &[i8], qx: &[i8]) -> i32 {
    use std::arch::aarch64::*;
    let len = qw.len();
    let wp = qw.as_ptr();
    let xp = qx.as_ptr();
    let mut acc0 = vdupq_n_s32(0);
    let mut acc1 = vdupq_n_s32(0);
    let mut i = 0;
    while i + 32 <= len {
        acc0 = sdot_i8(acc0, vld1q_s8(wp.add(i)), vld1q_s8(xp.add(i)));
        acc1 = sdot_i8(acc1, vld1q_s8(wp.add(i + 16)), vld1q_s8(xp.add(i + 16)));
        i += 32;
    }
    while i + 16 <= len {
        acc0 = sdot_i8(acc0, vld1q_s8(wp.add(i)), vld1q_s8(xp.add(i)));
        i += 16;
    }
    let mut sum = vaddvq_s32(vaddq_s32(acc0, acc1));
    while i < len {
        sum += *wp.add(i) as i32 * *xp.add(i) as i32;
        i += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn matvec_i8_scaled_sdot(
    qw: &[i8],
    scales: &[f32],
    qx: &[i8],
    sx: f32,
    rows: usize,
    cols: usize,
    out: &mut [f32],
) {
    use std::arch::aarch64::*;
    let n16 = cols / 16 * 16;
    let xp = qx.as_ptr();
    let mut r = 0;
    while r + 4 <= rows {
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);
        let mut acc2 = vdupq_n_s32(0);
        let mut acc3 = vdupq_n_s32(0);
        let p0 = qw.as_ptr().add(r * cols);
        let p1 = qw.as_ptr().add((r + 1) * cols);
        let p2 = qw.as_ptr().add((r + 2) * cols);
        let p3 = qw.as_ptr().add((r + 3) * cols);
        let mut i = 0;
        while i < n16 {
            let x = vld1q_s8(xp.add(i));
            acc0 = sdot_i8(acc0, vld1q_s8(p0.add(i)), x);
            acc1 = sdot_i8(acc1, vld1q_s8(p1.add(i)), x);
            acc2 = sdot_i8(acc2, vld1q_s8(p2.add(i)), x);
            acc3 = sdot_i8(acc3, vld1q_s8(p3.add(i)), x);
            i += 16;
        }
        let mut s0 = vaddvq_s32(acc0);
        let mut s1 = vaddvq_s32(acc1);
        let mut s2 = vaddvq_s32(acc2);
        let mut s3 = vaddvq_s32(acc3);
        for k in n16..cols {
            let xv = *xp.add(k) as i32;
            s0 += *p0.add(k) as i32 * xv;
            s1 += *p1.add(k) as i32 * xv;
            s2 += *p2.add(k) as i32 * xv;
            s3 += *p3.add(k) as i32 * xv;
        }
        out[r] = (s0 as f32) * (sx * scales[r]);
        out[r + 1] = (s1 as f32) * (sx * scales[r + 1]);
        out[r + 2] = (s2 as f32) * (sx * scales[r + 2]);
        out[r + 3] = (s3 as f32) * (sx * scales[r + 3]);
        r += 4;
    }
    while r < rows {
        let s = dot_i8_sdot(&qw[r * cols..(r + 1) * cols], qx);
        out[r] = (s as f32) * (sx * scales[r]);
        r += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn matvec_i8_scaled_batch4_sdot(
    mat: &Int8RowMatrix,
    qxs: &[(Vec<i8>, f32); 4],
) -> [Vec<f32>; 4] {
    use std::arch::aarch64::*;
    let rows = mat.rows;
    let cols = mat.cols;
    let mut out = [
        vec![0.0f32; rows],
        vec![0.0f32; rows],
        vec![0.0f32; rows],
        vec![0.0f32; rows],
    ];
    let n16 = cols / 16 * 16;
    let x0p = qxs[0].0.as_ptr();
    let x1p = qxs[1].0.as_ptr();
    let x2p = qxs[2].0.as_ptr();
    let x3p = qxs[3].0.as_ptr();
    let sx0 = qxs[0].1;
    let sx1 = qxs[1].1;
    let sx2 = qxs[2].1;
    let sx3 = qxs[3].1;

    // 2x4 register blocking: 2 weight rows x 4 input vectors = 8 sdot accumulators
    let mut r = 0;
    while r + 2 <= rows {
        let mut a00 = vdupq_n_s32(0);
        let mut a01 = vdupq_n_s32(0);
        let mut a02 = vdupq_n_s32(0);
        let mut a03 = vdupq_n_s32(0);
        let mut a10 = vdupq_n_s32(0);
        let mut a11 = vdupq_n_s32(0);
        let mut a12 = vdupq_n_s32(0);
        let mut a13 = vdupq_n_s32(0);
        let wp0 = mat.q.as_ptr().add(r * cols);
        let wp1 = mat.q.as_ptr().add((r + 1) * cols);
        let mut i = 0;
        while i < n16 {
            let w0 = vld1q_s8(wp0.add(i));
            let w1 = vld1q_s8(wp1.add(i));
            let x0 = vld1q_s8(x0p.add(i));
            let x1 = vld1q_s8(x1p.add(i));
            let x2 = vld1q_s8(x2p.add(i));
            let x3 = vld1q_s8(x3p.add(i));
            a00 = sdot_i8(a00, w0, x0);
            a01 = sdot_i8(a01, w0, x1);
            a02 = sdot_i8(a02, w0, x2);
            a03 = sdot_i8(a03, w0, x3);
            a10 = sdot_i8(a10, w1, x0);
            a11 = sdot_i8(a11, w1, x1);
            a12 = sdot_i8(a12, w1, x2);
            a13 = sdot_i8(a13, w1, x3);
            i += 16;
        }
        let mut s0 = [vaddvq_s32(a00), vaddvq_s32(a01), vaddvq_s32(a02), vaddvq_s32(a03)];
        let mut s1 = [vaddvq_s32(a10), vaddvq_s32(a11), vaddvq_s32(a12), vaddvq_s32(a13)];
        for k in n16..cols {
            let w0v = *wp0.add(k) as i32;
            let w1v = *wp1.add(k) as i32;
            for c in 0..4 {
                let xv = qxs[c].0[k] as i32;
                s0[c] += w0v * xv;
                s1[c] += w1v * xv;
            }
        }
        let sr0 = mat.scales[r];
        let sr1 = mat.scales[r + 1];
        out[0][r] = (s0[0] as f32) * (sx0 * sr0);
        out[1][r] = (s0[1] as f32) * (sx1 * sr0);
        out[2][r] = (s0[2] as f32) * (sx2 * sr0);
        out[3][r] = (s0[3] as f32) * (sx3 * sr0);
        out[0][r + 1] = (s1[0] as f32) * (sx0 * sr1);
        out[1][r + 1] = (s1[1] as f32) * (sx1 * sr1);
        out[2][r + 1] = (s1[2] as f32) * (sx2 * sr1);
        out[3][r + 1] = (s1[3] as f32) * (sx3 * sr1);
        r += 2;
    }
    while r < rows {
        let row_slice = &mat.q[r * cols..(r + 1) * cols];
        let sr = mat.scales[r];
        for c in 0..4 {
            out[c][r] = (dot_i8_sdot(row_slice, &qxs[c].0) as f32) * (qxs[c].1 * sr);
        }
        r += 1;
    }
    out
}

#[inline]
fn dot_i8(qw: &[i8], qx: &[i8]) -> i32 {
    debug_assert_eq!(qw.len(), qx.len());
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { dot_i8_sdot(qw, qx) };
        }
        unsafe {
            use std::arch::aarch64::*;
            let n16 = qw.len() / 16 * 16;
            let mut acc = vdupq_n_s32(0);
            let mut i = 0;
            while i < n16 {
                let w = vld1q_s8(qw.as_ptr().add(i));
                let x = vld1q_s8(qx.as_ptr().add(i));
                let p0 = vmull_s8(vget_low_s8(w), vget_low_s8(x));
                let p1 = vmull_high_s8(w, x);
                acc = vpadalq_s16(acc, vpaddq_s16(p0, p1));
                i += 16;
            }
            let mut sum = vaddvq_s32(acc);
            for k in n16..qw.len() {
                sum += qw[k] as i32 * qx[k] as i32;
            }
            return sum;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        qw.iter().zip(qx).map(|(&a, &b)| a as i32 * b as i32).sum()
    }
}

fn matvec_i8_scaled(
    qw: &[i8],
    scales: &[f32],
    qx: &[i8],
    sx: f32,
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows];
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            unsafe {
                matvec_i8_scaled_sdot(qw, scales, qx, sx, rows, cols, &mut out);
            }
            return out;
        }
    }
    let mut r = 0;
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let n16 = cols / 16 * 16;
        while r + 4 <= rows {
            let mut acc0 = vdupq_n_s32(0);
            let mut acc1 = vdupq_n_s32(0);
            let mut acc2 = vdupq_n_s32(0);
            let mut acc3 = vdupq_n_s32(0);
            let p0_base = qw.as_ptr().add(r * cols);
            let p1_base = qw.as_ptr().add((r + 1) * cols);
            let p2_base = qw.as_ptr().add((r + 2) * cols);
            let p3_base = qw.as_ptr().add((r + 3) * cols);
            let mut i = 0;
            while i < n16 {
                let x = vld1q_s8(qx.as_ptr().add(i));
                let xl = vget_low_s8(x);
                macro_rules! step_row {
                    ($base:ident, $acc:ident) => {{
                        let w = vld1q_s8($base.add(i));
                        let lo = vmull_s8(vget_low_s8(w), xl);
                        let hi = vmull_high_s8(w, x);
                        $acc = vpadalq_s16($acc, vpaddq_s16(lo, hi));
                    }};
                }
                step_row!(p0_base, acc0);
                step_row!(p1_base, acc1);
                step_row!(p2_base, acc2);
                step_row!(p3_base, acc3);
                i += 16;
            }
            let mut s0 = vaddvq_s32(acc0);
            let mut s1 = vaddvq_s32(acc1);
            let mut s2 = vaddvq_s32(acc2);
            let mut s3 = vaddvq_s32(acc3);
            for k in n16..cols {
                let xv = qx[k] as i32;
                s0 += qw[r * cols + k] as i32 * xv;
                s1 += qw[(r + 1) * cols + k] as i32 * xv;
                s2 += qw[(r + 2) * cols + k] as i32 * xv;
                s3 += qw[(r + 3) * cols + k] as i32 * xv;
            }
            out[r] = (s0 as f32) * (sx * scales[r]);
            out[r + 1] = (s1 as f32) * (sx * scales[r + 1]);
            out[r + 2] = (s2 as f32) * (sx * scales[r + 2]);
            out[r + 3] = (s3 as f32) * (sx * scales[r + 3]);
            r += 4;
        }
    }
    while r < rows {
        let s = dot_i8(&qw[r * cols..(r + 1) * cols], qx);
        out[r] = (s as f32) * (sx * scales[r]);
        r += 1;
    }
    out
}

fn matvec_i8_scaled_batch4(
    mat: &Int8RowMatrix,
    xs: &[&[f32]; 4],
) -> [Vec<f32>; 4] {
    let qxs = [
        quantize_dynamic_act(xs[0]),
        quantize_dynamic_act(xs[1]),
        quantize_dynamic_act(xs[2]),
        quantize_dynamic_act(xs[3]),
    ];
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { matvec_i8_scaled_batch4_sdot(mat, &qxs) };
        }
    }
    let rows = mat.rows;
    let cols = mat.cols;
    #[cfg(not(target_arch = "aarch64"))]
    {
        [
            matvec_i8_scaled(&mat.q, &mat.scales, &qxs[0].0, qxs[0].1, rows, cols),
            matvec_i8_scaled(&mat.q, &mat.scales, &qxs[1].0, qxs[1].1, rows, cols),
            matvec_i8_scaled(&mat.q, &mat.scales, &qxs[2].0, qxs[2].1, rows, cols),
            matvec_i8_scaled(&mat.q, &mat.scales, &qxs[3].0, qxs[3].1, rows, cols),
        ]
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mut out = [
            vec![0.0f32; rows],
            vec![0.0f32; rows],
            vec![0.0f32; rows],
            vec![0.0f32; rows],
        ];
        let n16 = cols / 16 * 16;
        let x0p = qxs[0].0.as_ptr();
        let x1p = qxs[1].0.as_ptr();
        let x2p = qxs[2].0.as_ptr();
        let x3p = qxs[3].0.as_ptr();
        for r in 0..rows {
            let mut a0 = vdupq_n_s32(0);
            let mut a1 = vdupq_n_s32(0);
            let mut a2 = vdupq_n_s32(0);
            let mut a3 = vdupq_n_s32(0);
            let wp = mat.q.as_ptr().add(r * cols);
            let mut i = 0;
            while i < n16 {
                let w = vld1q_s8(wp.add(i));
                let wl = vget_low_s8(w);
                macro_rules! acc_ctx {
                    ($xp:ident, $acc:ident) => {{
                        let x = vld1q_s8($xp.add(i));
                        let lo = vmull_s8(wl, vget_low_s8(x));
                        let hi = vmull_high_s8(w, x);
                        $acc = vpadalq_s16($acc, vpaddq_s16(lo, hi));
                    }};
                }
                acc_ctx!(x0p, a0);
                acc_ctx!(x1p, a1);
                acc_ctx!(x2p, a2);
                acc_ctx!(x3p, a3);
                i += 16;
            }
            let mut sums = [
                vaddvq_s32(a0),
                vaddvq_s32(a1),
                vaddvq_s32(a2),
                vaddvq_s32(a3),
            ];
            for k in n16..cols {
                let wv = mat.q[r * cols + k] as i32;
                for c in 0..4 {
                    sums[c] += wv * (qxs[c].0[k] as i32);
                }
            }
            let sr = mat.scales[r];
            for c in 0..4 {
                out[c][r] = (sums[c] as f32) * (qxs[c].1 * sr);
            }
        }
        out
    }
}

#[inline]
fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv_rms = (mean_sq + eps).sqrt().recip();
    x.iter()
        .zip(weight)
        .map(|(&v, &w)| (v * inv_rms) * w)
        .collect()
}

#[inline]
fn silu(v: f32) -> f32 {
    let c = v.clamp(-40.0, 40.0);
    v / (1.0 + (-c).exp())
}

fn apply_rope_in_place(vec: &mut [f32], step_pos: usize, inv_freq: &[f32]) {
    let half = inv_freq.len();
    debug_assert_eq!(vec.len() % (2 * half), 0);
    let mut cos = [0.0f32; 64];
    let mut sin = [0.0f32; 64];
    for i in 0..half {
        let angle = (step_pos as f32) * inv_freq[i];
        cos[i] = angle.cos();
        sin[i] = angle.sin();
    }
    for head_slice in vec.chunks_exact_mut(2 * half) {
        for i in 0..half {
            let x0 = head_slice[2 * i];
            let x1 = head_slice[2 * i + 1];
            head_slice[2 * i] = x0 * cos[i] - x1 * sin[i];
            head_slice[2 * i + 1] = x0 * sin[i] + x1 * cos[i];
        }
    }
}

enum MixerWeights {
    Conv {
        in_proj: Int8RowMatrix,
        dw_weight: Vec<f32>, // [d_model * 4]
        dw_bias: Vec<f32>,   // [d_model]
        out_proj: Int8RowMatrix,
    },
    Attn {
        qkv_proj: Int8RowMatrix,
        out_proj: Int8RowMatrix,
    },
}

struct BlockWeights {
    mixer_norm: Vec<f32>,
    mixer: MixerWeights,
    ffn_norm: Vec<f32>,
    gate_up: Int8RowMatrix,
    down: Int8RowMatrix,
}

struct KblmWeights {
    fingerprint: (usize, u64, u64),
    lex: Arc<LexicalTables>,
    vocab_size: usize,
    head_vocab_size: usize,
    d_embed_head: usize,
    d_embed_tail: usize,
    d_model: usize,
    d_ff: usize,
    n_q_heads: usize,
    d_head: usize,
    window_size: usize,
    rms_eps: f32,
    inv_freq: Vec<f32>,
    embed_head: Int8RowMatrix,
    embed_tail: Int8RowMatrix,
    tail_proj: Vec<f32>, // [160 * 64] row-major
    output_bias: Vec<f32>,
    bos_logp: Vec<f32>,
    in_proj: Int8RowMatrix,
    blocks: Vec<BlockWeights>,
    final_norm: Vec<f32>,
    out_proj: Int8RowMatrix,
    bos_checkpoint: OnceLock<PrefixCheckpoint>,
}

static SHARED_KBLM: OnceLock<Mutex<Weak<KblmWeights>>> = OnceLock::new();

#[derive(Clone)]
enum BlockState {
    Conv { ring: Vec<f32> }, // [3 * d_model] holding [t-1, t-2, t-3]
    Attn { k_cache: Vec<f32>, v_cache: Vec<f32> }, // up to window_size * d_head
}

#[derive(Clone)]
struct PrefixCheckpoint {
    prefix: Vec<usize>,
    step_pos: usize,
    blocks: Vec<BlockState>,
    projected_combined: Vec<f32>, // [160 (h_out) + 64 (h_tail_64)] = 224 floats!
}

pub struct KblmLanguageModel {
    weights: Arc<KblmWeights>,
    step_pos: usize,
    blocks: Vec<BlockState>,
    prefix: Vec<usize>,
    projected_combined: Vec<f32>, // [160 + 64]
    include_bos: bool,
    checkpoints: VecDeque<PrefixCheckpoint>,
    normalized_projections: VecDeque<(Vec<usize>, Vec<f32>, f32)>,
}

impl KblmLanguageModel {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let fp = bytes_fingerprint(bytes);
        let mut cache = SHARED_KBLM
            .get_or_init(|| Mutex::new(Weak::new()))
            .lock()
            .map_err(|_| "KBLM cache poisoned")?;
        let weights = match cache.upgrade().filter(|w| w.fingerprint == fp) {
            Some(w) => w,
            None => {
                let w = Arc::new(Self::parse(bytes)?);
                *cache = Arc::downgrade(&w);
                w
            }
        };
        drop(cache);
        let blocks = Self::fresh_block_states(&weights);
        let model = Self {
            weights: Arc::clone(&weights),
            step_pos: 0,
            blocks,
            prefix: Vec::new(),
            projected_combined: Vec::new(),
            include_bos: true,
            checkpoints: VecDeque::new(),
            normalized_projections: VecDeque::new(),
        };
        weights.bos_checkpoint.get_or_init(|| {
            let mut tmp = Self {
                weights: Arc::clone(&weights),
                step_pos: 0,
                blocks: Self::fresh_block_states(&weights),
                prefix: Vec::new(),
                projected_combined: Vec::new(),
                include_bos: true,
                checkpoints: VecDeque::new(),
                normalized_projections: VecDeque::new(),
            };
            tmp.step(1);
            PrefixCheckpoint {
                prefix: vec![1],
                step_pos: tmp.step_pos,
                blocks: tmp.blocks,
                projected_combined: tmp.projected_combined,
            }
        });
        Ok(model)
    }

    fn fresh_block_states(w: &KblmWeights) -> Vec<BlockState> {
        w.blocks
            .iter()
            .map(|b| match &b.mixer {
                MixerWeights::Conv { .. } => BlockState::Conv {
                    ring: vec![0.0f32; 3 * w.d_model],
                },
                MixerWeights::Attn { .. } => BlockState::Attn {
                    k_cache: Vec::with_capacity(w.window_size * w.d_head),
                    v_cache: Vec::with_capacity(w.window_size * w.d_head),
                },
            })
            .collect()
    }

    fn reset_state(&mut self) {
        self.step_pos = 0;
        for b in &mut self.blocks {
            match b {
                BlockState::Conv { ring } => ring.fill(0.0),
                BlockState::Attn { k_cache, v_cache } => {
                    k_cache.clear();
                    v_cache.clear();
                }
            }
        }
    }

    fn parse(bytes: &[u8]) -> Result<KblmWeights, String> {
        if bytes.get(..8) != Some(MAGIC) || bytes.len() < 12 {
            return Err("Invalid KBLM03 header".into());
        }
        let meta_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let meta_end = 12usize
            .checked_add(meta_len)
            .filter(|&n| n <= bytes.len())
            .ok_or("Truncated KBLM03 metadata")?;
        let meta: HeaderMeta =
            serde_json::from_slice(&bytes[12..meta_end]).map_err(|e| e.to_string())?;

        if meta.format != "KBLM_INT8_V3"
            || meta.tokenizer != "hybrid-word-first-utf8-v3"
            || !(264..=65536).contains(&meta.vocab_size)
            || meta.head_vocab_size >= meta.vocab_size
            || meta.conv_kernel != 4
            || meta.n_kv_heads != 1
            || meta.n_q_heads * meta.d_head != meta.d_model
            || meta.d_head % 2 != 0
            || meta.d_head > 128
            || meta.window_size != 32
            || meta.n_blocks != meta.block_types.len()
        {
            return Err("Unsupported KBLM03 configuration".into());
        }

        // Parse binary vocabulary table
        let v_end = meta
            .vocab_offset
            .checked_add(meta.vocab_bytes)
            .filter(|&n| n <= bytes.len())
            .ok_or("Truncated KBLM03 vocabulary")?;
        let mut v_pos = meta.vocab_offset;
        let mut tokens = Vec::with_capacity(meta.vocab_size);
        let mut english_word_ids = Vec::new();
        for idx in 0..meta.vocab_size {
            if v_pos + 2 > v_end {
                return Err("Truncated KBLM03 token entry".into());
            }
            let blen = bytes[v_pos] as usize;
            let flags = bytes[v_pos + 1];
            v_pos += 2;
            if v_pos + blen > v_end {
                return Err("Truncated KBLM03 token UTF-8".into());
            }
            let tok = std::str::from_utf8(&bytes[v_pos..v_pos + blen])
                .map_err(|e| e.to_string())?
                .to_owned();
            v_pos += blen;
            if flags & 1 != 0 {
                english_word_ids.push(idx);
            }
            tokens.push(tok);
        }
        if v_pos != v_end
            || tokens[..8]
                != [
                    "[PAD]",
                    "[BOS]",
                    "[EOS]",
                    "[UNK]",
                    "[SEP]",
                    "[SUGGESTION]",
                    "[HOLE]",
                    "[INFILL]",
                ]
        {
            return Err("Invalid KBLM03 special tokens or vocab boundary".into());
        }

        let base = meta.payload_offset;
        let get_i8_row = |name: &str, r: usize, c: usize| -> Result<Int8RowMatrix, String> {
            let d = meta.tensors.get(name).ok_or_else(|| format!("Missing {name}"))?;
            if d.dtype != "int8_row" || d.shape != [r, c] || d.bytes != r * c || d.scale_bytes != 2 * r {
                return Err(format!("Invalid KBLM03 int8_row tensor {name}"));
            }
            let q_slice = bytes
                .get(base + d.offset..base + d.offset + d.bytes)
                .ok_or_else(|| format!("Truncated {name}"))?;
            let s_slice = bytes
                .get(base + d.scale_offset..base + d.scale_offset + d.scale_bytes)
                .ok_or_else(|| format!("Truncated {name} scales"))?;
            let scales = decode_fp16_slice(s_slice)?;
            if scales.iter().any(|&s| !s.is_finite() || s <= 0.0) {
                return Err(format!("Invalid row scales in {name}"));
            }
            Ok(Int8RowMatrix {
                rows: r,
                cols: c,
                q: q_slice.iter().map(|&b| b as i8).collect(),
                scales,
            })
        };

        let get_f16 = |name: &str, shape: &[usize]| -> Result<Vec<f32>, String> {
            let d = meta.tensors.get(name).ok_or_else(|| format!("Missing {name}"))?;
            let elems: usize = shape.iter().product();
            if d.dtype != "float16" || d.shape != shape || d.bytes != 2 * elems {
                return Err(format!("Invalid KBLM03 float16 tensor {name}"));
            }
            let raw = bytes
                .get(base + d.offset..base + d.offset + d.bytes)
                .ok_or_else(|| format!("Truncated {name}"))?;
            decode_fp16_slice(raw)
        };

        let get_f32 = |name: &str, shape: &[usize]| -> Result<Vec<f32>, String> {
            let d = meta.tensors.get(name).ok_or_else(|| format!("Missing {name}"))?;
            let elems: usize = shape.iter().product();
            if d.dtype != "float32" || d.shape != shape || d.bytes != 4 * elems {
                return Err(format!("Invalid KBLM03 float32 tensor {name}"));
            }
            let raw = bytes
                .get(base + d.offset..base + d.offset + d.bytes)
                .ok_or_else(|| format!("Truncated {name}"))?;
            crate::floats(raw)
        };

        let tail_vocab = meta.vocab_size - meta.head_vocab_size;
        let embed_head = get_i8_row("embed_head", meta.head_vocab_size, meta.d_embed_head)?;
        let embed_tail = get_i8_row("embed_tail", tail_vocab, meta.d_embed_tail)?;
        let tail_proj = get_f16("tail_proj.weight", &[meta.d_embed_head, meta.d_embed_tail])?;
        let output_bias = get_f16("output_bias", &[meta.vocab_size])?;
        let bos_logp = get_f16("bos_logp", &[meta.vocab_size])?;
        let in_proj = get_i8_row("in_proj.weight", meta.d_model, meta.d_embed_head)?;
        let final_norm = get_f32("final_norm.weight", &[meta.d_model])?;
        let out_proj = get_i8_row("out_proj.weight", meta.d_embed_head, meta.d_model)?;

        let mut blocks = Vec::with_capacity(meta.n_blocks);
        for (i, kind) in meta.block_types.iter().enumerate() {
            let p = format!("blocks.{i}");
            let mixer_norm = get_f32(&format!("{p}.mixer_norm.weight"), &[meta.d_model])?;
            let mixer = match kind.as_str() {
                "conv" => MixerWeights::Conv {
                    in_proj: get_i8_row(&format!("{p}.mixer.in_proj.weight"), 2 * meta.d_model, meta.d_model)?,
                    dw_weight: get_f32(&format!("{p}.mixer.dw_weight"), &[meta.d_model, 4])?,
                    dw_bias: get_f32(&format!("{p}.mixer.dw_bias"), &[meta.d_model])?,
                    out_proj: get_i8_row(&format!("{p}.mixer.out_proj.weight"), meta.d_model, meta.d_model)?,
                },
                "attn" => {
                    let qkv_dim = (meta.n_q_heads + 2 * meta.n_kv_heads) * meta.d_head;
                    MixerWeights::Attn {
                        qkv_proj: get_i8_row(&format!("{p}.mixer.qkv_proj.weight"), qkv_dim, meta.d_model)?,
                        out_proj: get_i8_row(&format!("{p}.mixer.out_proj.weight"), meta.d_model, meta.d_model)?,
                    }
                }
                other => return Err(format!("Unsupported KBLM03 block type: {other}")),
            };
            let ffn_norm = get_f32(&format!("{p}.ffn_norm.weight"), &[meta.d_model])?;
            let gate_up = get_i8_row(&format!("{p}.ffn.gate_up.weight"), 2 * meta.d_ff, meta.d_model)?;
            let down = get_i8_row(&format!("{p}.ffn.down.weight"), meta.d_model, meta.d_ff)?;
            blocks.push(BlockWeights {
                mixer_norm,
                mixer,
                ffn_norm,
                gate_up,
                down,
            });
        }

        let inv_freq: Vec<f32> = (0..meta.d_head / 2)
            .map(|i| 1.0f32 / meta.rope_theta.powf((2 * i) as f32 / meta.d_head as f32))
            .collect();
        let lex = Arc::new(LexicalTables::build(
            tokens,
            english_word_ids,
            Some(&output_bias),
            Some(&bos_logp),
        )?);

        Ok(KblmWeights {
            fingerprint: bytes_fingerprint(bytes),
            lex,
            vocab_size: meta.vocab_size,
            head_vocab_size: meta.head_vocab_size,
            d_embed_head: meta.d_embed_head,
            d_embed_tail: meta.d_embed_tail,
            d_model: meta.d_model,
            d_ff: meta.d_ff,
            n_q_heads: meta.n_q_heads,
            d_head: meta.d_head,
            window_size: meta.window_size,
            rms_eps: meta.rms_eps,
            inv_freq,
            embed_head,
            embed_tail,
            tail_proj,
            output_bias,
            bos_logp,
            in_proj,
            blocks,
            final_norm,
            out_proj,
            bos_checkpoint: OnceLock::new(),
        })
    }

    pub fn token(&self, id: usize) -> Option<&str> {
        self.weights.lex.tokens.get(id).map(String::as_str)
    }
    pub fn token_id(&self, text: &str) -> Option<usize> {
        self.weights.lex.ids.get(text).copied()
    }
    pub fn vocabulary_size(&self) -> usize {
        self.weights.vocab_size
    }
    pub fn tokenize_with_units(&self, text: &str) -> (Vec<usize>, usize) {
        self.weights.lex.tokenize_with_units(text)
    }
    pub fn context(&self, left: &str) -> Vec<usize> {
        self.weights.lex.context(left)
    }
    pub fn set_include_bos(&mut self, include: bool) {
        if self.include_bos != include {
            self.include_bos = include;
            self.prefix.clear();
            self.projected_combined.clear();
            self.checkpoints.clear();
            self.normalized_projections.clear();
            self.reset_state();
        }
    }

    #[inline]
    fn is_empty_bos_context(&self, ids: &[usize]) -> bool {
        self.include_bos && ids.len() <= 33 && ids.iter().all(|&i| i == 0 || i == 1)
    }

    fn compute_tail_64(w: &KblmWeights, h_out: &[f32]) -> Vec<f32> {
        // h_out (160) @ tail_proj (160, 64) -> (64)
        let mut h64 = vec![0.0f32; w.d_embed_tail];
        for (i, &hv) in h_out.iter().enumerate() {
            let row = &w.tail_proj[i * w.d_embed_tail..(i + 1) * w.d_embed_tail];
            for (dst, &tp) in h64.iter_mut().zip(row) {
                *dst += hv * tp;
            }
        }
        h64
    }

    fn step(&mut self, id: usize) {
        let w = &self.weights;
        let mut emb = vec![0.0f32; w.d_embed_head];
        if id < w.head_vocab_size {
            w.embed_head.dequant_row(id, &mut emb);
        } else {
            let mut v64 = [0.0f32; 64];
            w.embed_tail.dequant_row(id - w.head_vocab_size, &mut v64[..w.d_embed_tail]);
            for i in 0..w.d_embed_head {
                let row = &w.tail_proj[i * w.d_embed_tail..(i + 1) * w.d_embed_tail];
                let mut sum = 0.0f32;
                for k in 0..w.d_embed_tail {
                    sum += row[k] * v64[k];
                }
                emb[i] = sum;
            }
        }

        let mut x = w.in_proj.matvec(&emb);
        let step_pos = self.step_pos;
        let scale_attn = (w.d_head as f32).sqrt().recip();

        for (blk_w, blk_s) in w.blocks.iter().zip(&mut self.blocks) {
            let h = rms_norm(&x, &blk_w.mixer_norm, w.rms_eps);
            match (&blk_w.mixer, blk_s) {
                (
                    MixerWeights::Conv {
                        in_proj,
                        dw_weight,
                        dw_bias,
                        out_proj,
                    },
                    BlockState::Conv { ring },
                ) => {
                    let uv = in_proj.matvec(&h);
                    let (u, v) = uv.split_at(w.d_model);
                    let mut gated = vec![0.0f32; w.d_model];
                    let r0 = &ring[0..w.d_model];
                    let r1 = &ring[w.d_model..2 * w.d_model];
                    let r2 = &ring[2 * w.d_model..3 * w.d_model];
                    for c in 0..w.d_model {
                        let dw = &dw_weight[c * 4..c * 4 + 4];
                        let acc = u[c] * dw[0] + dw_bias[c] + r0[c] * dw[1] + r1[c] * dw[2] + r2[c] * dw[3];
                        gated[c] = silu(acc) * v[c];
                    }
                    // Shift ring: [t-1, t-2, t-3] <= [u, r0, r1]
                    ring.copy_within(0..2 * w.d_model, w.d_model);
                    ring[0..w.d_model].copy_from_slice(u);
                    let dx = out_proj.matvec(&gated);
                    for (xv, &dv) in x.iter_mut().zip(&dx) {
                        *xv += dv;
                    }
                }
                (
                    MixerWeights::Attn { qkv_proj, out_proj },
                    BlockState::Attn { k_cache, v_cache },
                ) => {
                    let mut qkv = qkv_proj.matvec(&h);
                    let q_dim = w.n_q_heads * w.d_head;
                    let (q_slice, kv_slice) = qkv.split_at_mut(q_dim);
                    let (k_new, v_new) = kv_slice.split_at_mut(w.d_head);

                    apply_rope_in_place(q_slice, step_pos, &w.inv_freq);
                    apply_rope_in_place(k_new, step_pos, &w.inv_freq);

                    if k_cache.len() == w.window_size * w.d_head {
                        k_cache.copy_within(w.d_head.., 0);
                        v_cache.copy_within(w.d_head.., 0);
                        let tail_start = (w.window_size - 1) * w.d_head;
                        k_cache[tail_start..].copy_from_slice(k_new);
                        v_cache[tail_start..].copy_from_slice(v_new);
                    } else {
                        k_cache.extend_from_slice(k_new);
                        v_cache.extend_from_slice(v_new);
                    }

                    let win_len = k_cache.len() / w.d_head;
                    let mut ctx = vec![0.0f32; q_dim];
                    let mut scores = [0.0f32; 32];
                    for qh in 0..w.n_q_heads {
                        let q_vec = &q_slice[qh * w.d_head..(qh + 1) * w.d_head];
                        let mut max_s = f32::NEG_INFINITY;
                        for t in 0..win_len {
                            let k_vec = &k_cache[t * w.d_head..(t + 1) * w.d_head];
                            let mut dot = 0.0f32;
                            for d in 0..w.d_head {
                                dot += q_vec[d] * k_vec[d];
                            }
                            let s = dot * scale_attn;
                            scores[t] = s;
                            if s > max_s {
                                max_s = s;
                            }
                        }
                        let mut sum_p = 0.0f32;
                        for t in 0..win_len {
                            let p = (scores[t] - max_s).exp();
                            scores[t] = p;
                            sum_p += p;
                        }
                        let inv_sum = sum_p.recip();
                        let out_h = &mut ctx[qh * w.d_head..(qh + 1) * w.d_head];
                        for t in 0..win_len {
                            let p = scores[t] * inv_sum;
                            let v_vec = &v_cache[t * w.d_head..(t + 1) * w.d_head];
                            for d in 0..w.d_head {
                                out_h[d] += p * v_vec[d];
                            }
                        }
                    }
                    let dx = out_proj.matvec(&ctx);
                    for (xv, &dv) in x.iter_mut().zip(&dx) {
                        *xv += dv;
                    }
                }
                _ => unreachable!(),
            }

            let h_ffn = rms_norm(&x, &blk_w.ffn_norm, w.rms_eps);
            let gu = blk_w.gate_up.matvec(&h_ffn);
            let (gate, up) = gu.split_at(w.d_ff);
            let mut ffn_act = vec![0.0f32; w.d_ff];
            for i in 0..w.d_ff {
                ffn_act[i] = gate[i].max(0.0) * up[i];
            }
            let dx_ffn = blk_w.down.matvec(&ffn_act);
            for (xv, &dv) in x.iter_mut().zip(&dx_ffn) {
                *xv += dv;
            }
        }

        self.step_pos += 1;
        let xf = rms_norm(&x, &w.final_norm, w.rms_eps);
        let h_out = w.out_proj.matvec(&xf);
        let h_tail = Self::compute_tail_64(w, &h_out);
        self.projected_combined.clear();
        self.projected_combined.extend_from_slice(&h_out);
        self.projected_combined.extend_from_slice(&h_tail);
    }

    fn project(&mut self, ids: &[usize]) -> Result<(), String> {
        let w = &self.weights;
        if ids.len() > 33 || ids.iter().any(|&i| i >= w.vocab_size) {
            return Err("Invalid KBLM03 context".into());
        }
        let mut sequence = if self.include_bos { vec![1] } else { vec![] };
        sequence.extend(ids.iter().copied().filter(|&i| i != 0 && i != 1));
        if sequence.len() > 33 {
            return Err("KBLM03 context exceeds 32 tokens".into());
        }
        let combined_dim = w.d_embed_head + w.d_embed_tail;
        if self.prefix == sequence && self.projected_combined.len() == combined_dim {
            return Ok(());
        }
        if sequence.is_empty() {
            self.reset_state();
            self.prefix.clear();
            self.projected_combined = vec![0.0; combined_dim];
            return Ok(());
        }

        let current = if sequence.starts_with(&self.prefix) {
            self.prefix.len()
        } else {
            0
        };
        let saved = self
            .checkpoints
            .iter()
            .enumerate()
            .filter(|(_, st)| st.prefix.len() > current && sequence.starts_with(&st.prefix))
            .max_by_key(|(_, st)| st.prefix.len())
            .map(|(i, _)| i);

        let from = if let Some(idx) = saved {
            let st = self.checkpoints.remove(idx).unwrap();
            self.step_pos = st.step_pos;
            self.blocks.clone_from(&st.blocks);
            self.projected_combined.clone_from(&st.projected_combined);
            let from = st.prefix.len();
            self.checkpoints.push_back(st);
            from
        } else if current > 0 {
            current
        } else if sequence.first() == Some(&1) && self.weights.bos_checkpoint.get().is_some() {
            let bos = self.weights.bos_checkpoint.get().unwrap();
            self.step_pos = bos.step_pos;
            self.blocks.clone_from(&bos.blocks);
            self.projected_combined.clone_from(&bos.projected_combined);
            1
        } else {
            self.reset_state();
            0
        };

        for &id in &sequence[from..] {
            if let Err(err) = crate::suggestion_request::check() {
                self.prefix.clear();
                self.projected_combined.clear();
                self.reset_state();
                return Err(err);
            }
            self.step(id);
        }
        self.prefix = sequence;
        if self.projected_combined.iter().any(|v| !v.is_finite()) {
            return Err("Nonfinite KBLM03 projection".into());
        }
        if !self.checkpoints.iter().any(|st| st.prefix == self.prefix) {
            if self.checkpoints.len() == PREFIX_CHECKPOINTS {
                self.checkpoints.pop_front();
            }
            self.checkpoints.push_back(PrefixCheckpoint {
                prefix: self.prefix.clone(),
                step_pos: self.step_pos,
                blocks: self.blocks.clone(),
                projected_combined: self.projected_combined.clone(),
            });
        }
        Ok(())
    }

    fn full_logits_from_combined(&self, combined: &[f32]) -> Vec<f32> {
        let w = &self.weights;
        let (h_out, h_tail) = combined.split_at(w.d_embed_head);
        let mut logits = Vec::with_capacity(w.vocab_size);
        let head_scores = w.embed_head.matvec(h_out);
        let tail_scores = w.embed_tail.matvec(h_tail);
        logits.extend_from_slice(&head_scores);
        logits.extend_from_slice(&tail_scores);
        for (l, &b) in logits.iter_mut().zip(&w.output_bias) {
            *l += b;
        }
        logits
    }

    fn sparse_scores_from_combined(&self, combined: &[f32], targets: &[usize], z: f32) -> Vec<f32> {
        let w = &self.weights;
        let (h_out, h_tail) = combined.split_at(w.d_embed_head);
        let (qh, sh) = quantize_dynamic_act(h_out);
        let (qt, st) = quantize_dynamic_act(h_tail);
        targets
            .iter()
            .map(|&id| {
                let raw = if id < w.head_vocab_size {
                    w.embed_head.dot_single_row_quant(id, &qh, sh)
                } else {
                    w.embed_tail.dot_single_row_quant(id - w.head_vocab_size, &qt, st)
                };
                raw + w.output_bias[id] - z
            })
            .collect()
    }

    pub fn scores(&mut self, ids: &[usize], targets: &[usize]) -> Result<Vec<f32>, String> {
        if targets.iter().any(|&id| id >= self.weights.vocab_size) {
            return Err("Invalid KBLM03 candidate".into());
        }
        if self.is_empty_bos_context(ids) {
            return Ok(targets.iter().map(|&id| self.weights.bos_logp[id]).collect());
        }
        self.project(ids)?;
        let combined = self.projected_combined.clone();
        Ok(self.sparse_scores_from_combined(&combined, targets, 0.0))
    }

    fn cached_target_scores(&mut self, ids: &[usize], targets: &[usize]) -> Option<Vec<f32>> {
        if self.is_empty_bos_context(ids) {
            return Some(targets.iter().map(|&id| self.weights.bos_logp[id]).collect());
        }
        if let Some(values) = crate::suggestion_request::cached_targets(ids, targets) {
            return Some(values);
        }
        let reusable = crate::suggestion_request::projection(ids).or_else(|| {
            let idx = self.normalized_projections.iter().position(|(k, _, _)| k == ids)?;
            let row = self.normalized_projections.remove(idx).unwrap();
            let res = (row.1.clone(), row.2);
            self.normalized_projections.push_back(row);
            Some(res)
        });
        reusable.map(|(combined, z)| self.sparse_scores_from_combined(&combined, targets, z))
    }

    pub fn log_probabilities_for(&mut self, ids: &[usize], targets: &[usize]) -> Result<Vec<f32>, String> {
        crate::suggestion_request::check()?;
        if targets.iter().any(|&id| id >= self.weights.vocab_size) {
            return Err("Invalid KBLM03 candidate".into());
        }
        if let Some(values) = self.cached_target_scores(ids, targets) {
            return Ok(values);
        }
        let values = self.log_probabilities(ids)?;
        Ok(targets.iter().map(|&id| values[id]).collect())
    }

    pub fn log_probabilities_for_many(&mut self, requests: &[(Vec<usize>, Vec<usize>)]) -> Result<Vec<Vec<f32>>, String> {
        let mut result = vec![vec![]; requests.len()];
        let w = Arc::clone(&self.weights);
        for (block, chunk) in requests.chunks(16).enumerate() {
            let mut missing = Vec::new();
            for (idx, (ids, targets)) in chunk.iter().enumerate() {
                crate::suggestion_request::check()?;
                if targets.iter().any(|&id| id >= w.vocab_size) {
                    return Err("Invalid KBLM03 candidate".into());
                }
                if let Some(values) = self.cached_target_scores(ids, targets) {
                    result[block * 16 + idx] = values;
                } else {
                    self.project(ids)?;
                    missing.push((idx, self.projected_combined.clone()));
                }
            }
            for batch in missing.chunks(4) {
                crate::suggestion_request::check()?;
                let mut batch_logits: Vec<Vec<f32>> = if batch.len() == 4 {
                    let h0 = &batch[0].1[..w.d_embed_head];
                    let h1 = &batch[1].1[..w.d_embed_head];
                    let h2 = &batch[2].1[..w.d_embed_head];
                    let h3 = &batch[3].1[..w.d_embed_head];
                    let t0 = &batch[0].1[w.d_embed_head..];
                    let t1 = &batch[1].1[w.d_embed_head..];
                    let t2 = &batch[2].1[w.d_embed_head..];
                    let t3 = &batch[3].1[w.d_embed_head..];
                    let heads = matvec_i8_scaled_batch4(&w.embed_head, &[h0, h1, h2, h3]);
                    let tails = matvec_i8_scaled_batch4(&w.embed_tail, &[t0, t1, t2, t3]);
                    crate::suggestion_request::record_output_batch(4);
                    heads
                        .into_iter()
                        .zip(tails)
                        .map(|(mut hv, tv)| {
                            hv.extend_from_slice(&tv);
                            for (l, &b) in hv.iter_mut().zip(&w.output_bias) {
                                *l += b;
                            }
                            hv
                        })
                        .collect()
                } else {
                    batch
                        .iter()
                        .map(|(_, comb)| self.full_logits_from_combined(comb))
                        .collect()
                };

                for ((idx, comb), logits) in batch.iter().zip(batch_logits.drain(..)) {
                    let (ids, targets) = &chunk[*idx];
                    let values = self.normalize_output(ids, comb, logits)?;
                    result[block * 16 + idx] = targets.iter().map(|&id| values[id]).collect();
                }
            }
        }
        Ok(result)
    }

    pub fn log_probabilities(&mut self, ids: &[usize]) -> Result<Vec<f32>, String> {
        crate::suggestion_request::check()?;
        if ids.len() > 33 || ids.iter().any(|&i| i >= self.weights.vocab_size) {
            return Err("Invalid KBLM03 context".into());
        }
        if self.is_empty_bos_context(ids) {
            return Ok(self.weights.bos_logp.clone());
        }
        if let Some(values) = crate::suggestion_request::cached(ids) {
            return Ok(values);
        }
        self.project(ids)?;
        let combined = self.projected_combined.clone();
        let logits = self.full_logits_from_combined(&combined);
        self.normalize_output(ids, &combined, logits)
    }

    fn normalize_output(&mut self, ids: &[usize], combined: &[f32], mut values: Vec<f32>) -> Result<Vec<f32>, String> {
        let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum_exp: f64 = values.iter().map(|&v| ((v - max) as f64).exp()).sum();
        let z = max + (sum_exp.ln() as f32);
        crate::suggestion_request::remember_projection(ids, combined, z);
        if let Some(idx) = self.normalized_projections.iter().position(|(k, _, _)| k == ids) {
            self.normalized_projections.remove(idx);
        }
        if self.normalized_projections.len() == 128 {
            self.normalized_projections.pop_front();
        }
        self.normalized_projections.push_back((ids.to_vec(), combined.to_vec(), z));
        for v in &mut values {
            *v -= z;
        }
        crate::suggestion_request::check()?;
        crate::suggestion_request::remember(ids, &values);
        Ok(values)
    }

    pub fn rank(&mut self, left: &str, candidates: &[String]) -> Result<Vec<usize>, String> {
        SharedCausalLm::shared_rank(self, left, candidates)
    }
    pub fn predict(&mut self, left: &str, prefix: &str, limit: usize) -> Result<Vec<crate::TokenPrediction>, String> {
        SharedCausalLm::shared_suggest(self, left, prefix, limit, false)
    }
    pub fn completions(&mut self, left: &str, prefix: &str, limit: usize) -> Result<Vec<crate::TokenPrediction>, String> {
        SharedCausalLm::shared_suggest(self, left, prefix, limit, true)
    }
    pub fn english_suggestions(&mut self, left: &str, typed: &str, limit: usize) -> Result<EnglishSuggestions, String> {
        self.english_suggestions_with_coords(left, typed, limit, &[], &[], None)
    }
    pub fn english_suggestions_with_touch(
        &mut self,
        left: &str,
        typed: &str,
        limit: usize,
        touch: Option<&crate::touch::TouchScorer>,
    ) -> Result<EnglishSuggestions, String> {
        self.english_suggestions_with_coords(left, typed, limit, &[], &[], touch)
    }
    pub fn english_suggestions_with_coords(
        &mut self,
        left: &str,
        typed: &str,
        limit: usize,
        geometry: &[f32],
        points: &[f32],
        touch: Option<&crate::touch::TouchScorer>,
    ) -> Result<EnglishSuggestions, String> {
        let pool = self.generate_english_candidates_with_touch(typed, geometry, points)?;
        self.rank_english_candidates(left, pool, limit, touch)
    }
    pub fn reconsider_english_with_coords(
        &mut self,
        left: &str,
        typed: &str,
        right: &str,
        limit: usize,
        geometry: &[f32],
        points: &[f32],
        touch: Option<&crate::touch::TouchScorer>,
    ) -> Result<EnglishSuggestions, String> {
        let pool = self.generate_english_candidates_with_touch(typed, geometry, points)?;
        SharedCausalLm::shared_rank_english_candidates_with_right(self, left, Some(right), pool, limit, touch)
    }
    pub fn generate_english_candidates(&self, typed: &str) -> Result<Option<EnglishCandidatePool>, String> {
        SharedCausalLm::shared_generate_english_candidates(self, typed)
    }
    pub fn generate_english_candidates_with_touch(
        &self,
        typed: &str,
        geometry: &[f32],
        points: &[f32],
    ) -> Result<Option<EnglishCandidatePool>, String> {
        SharedCausalLm::shared_generate_english_candidates_with_touch(self, typed, geometry, points)
    }
    pub fn rank_english_candidates(
        &mut self,
        left: &str,
        pool: Option<EnglishCandidatePool>,
        limit: usize,
        touch: Option<&crate::touch::TouchScorer>,
    ) -> Result<EnglishSuggestions, String> {
        SharedCausalLm::shared_rank_english_candidates(self, left, pool, limit, touch)
    }
    pub fn swipe_suggestions(
        &mut self,
        encoder: &crate::swipe::SwipeEncoder,
        left: &str,
        points_xyt: &[f32],
        centers_xy: &[f32],
        force_cap: bool,
        caps_lock: bool,
        auto_cap: bool,
        cfg: &crate::swipe::SwipeDecodeConfig,
        limit: usize,
    ) -> Result<Vec<crate::swipe::SwipeCandidate>, String> {
        SharedCausalLm::shared_swipe_suggestions(
            self, encoder, left, points_xyt, centers_xy, force_cap, caps_lock, auto_cap, cfg, limit,
        )
    }
    pub fn swipe_suggestions_from_posteriors(
        &mut self,
        left: &str,
        ctc_logp: &[f32; crate::swipe::NUM_FRAMES * crate::swipe::NUM_CTC_CLASSES],
        start_logp: &[f32; 26],
        end_logp: &[f32; 26],
        force_cap: bool,
        caps_lock: bool,
        auto_cap: bool,
        cfg: &crate::swipe::SwipeDecodeConfig,
        limit: usize,
    ) -> Result<Vec<crate::swipe::SwipeCandidate>, String> {
        SharedCausalLm::shared_swipe_suggestions_from_posteriors(
            self, left, None, ctc_logp, start_logp, end_logp, force_cap, caps_lock, auto_cap, cfg, limit,
        )
    }
    pub fn swipe_suggestions_from_cached_logp(
        &mut self,
        left: &str,
        cached_logp: Option<&[f32]>,
        ctc_logp: &[f32; crate::swipe::NUM_FRAMES * crate::swipe::NUM_CTC_CLASSES],
        start_logp: &[f32; 26],
        end_logp: &[f32; 26],
        force_cap: bool,
        caps_lock: bool,
        auto_cap: bool,
        cfg: &crate::swipe::SwipeDecodeConfig,
        limit: usize,
    ) -> Result<Vec<crate::swipe::SwipeCandidate>, String> {
        SharedCausalLm::shared_swipe_suggestions_from_posteriors(
            self, left, cached_logp, ctc_logp, start_logp, end_logp, force_cap, caps_lock, auto_cap, cfg, limit,
        )
    }
    pub fn shares_weights(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.weights, &other.weights)
    }
    pub fn english_log_mass(&self, logp: &[f32]) -> f64 {
        self.weights.lex.channel.english_log_mass(logp)
    }
}

impl SharedCausalLm for KblmLanguageModel {
    fn lex_arc(&self) -> Arc<LexicalTables> {
        Arc::clone(&self.weights.lex)
    }
    fn lex_ref(&self) -> &LexicalTables {
        &self.weights.lex
    }
    fn eval_scores(&mut self, ids: &[usize], targets: &[usize]) -> Result<Vec<f32>, String> {
        self.scores(ids, targets)
    }
    fn eval_log_probabilities(&mut self, ids: &[usize]) -> Result<Vec<f32>, String> {
        self.log_probabilities(ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_decoding_and_neon_dot_i8_are_exact() {
        assert_eq!(f16_to_f32(0x0000).unwrap(), 0.0);
        assert_eq!(f16_to_f32(0x3c00).unwrap(), 1.0);
        assert_eq!(f16_to_f32(0xc000).unwrap(), -2.0);
        assert!(f16_to_f32(0x7c00).is_err());

        let qw: Vec<i8> = (0..224).map(|i| ((i * 7) % 255 - 127) as i8).collect();
        let qx: Vec<i8> = (0..224).map(|i| ((i * 13 + 5) % 255 - 127) as i8).collect();
        let expected: i32 = qw.iter().zip(&qx).map(|(&a, &b)| a as i32 * b as i32).sum();
        assert_eq!(dot_i8(&qw, &qx), expected);
    }

    #[test]
    fn rejects_invalid_headers() {
        for bad in [b"".as_slice(), b"KBLM03\0\0".as_slice(), b"KBLM03\0\0\xff\xff\xff\xff".as_slice()] {
            assert!(KblmLanguageModel::from_bytes(bad).is_err());
        }
    }

    #[test]
    #[ignore = "Set CANTONESE_KBLM_TEST_MODEL to the packaged KBLM03 model"]
    fn prefix_checkpoints_match_cold_inference_bit_for_bit() {
        let bytes = std::fs::read(std::env::var("CANTONESE_KBLM_TEST_MODEL").expect("Model fixture path")).unwrap();
        let mut cached = KblmLanguageModel::from_bytes(&bytes).unwrap();
        let mut cold = KblmLanguageModel::from_bytes(&bytes).unwrap();
        let mut contexts = vec![
            "", "我想", "我想去", "我想食", "我想去食", "我想去飲", "I have a ", "I have a problem ",
        ]
        .into_iter()
        .map(String::from)
        .collect::<Vec<_>>();
        for i in 1..=12 {
            contexts.push("我".repeat(i));
        }
        contexts.extend(["我想去", "I have a ", "", "我們"].into_iter().map(String::from));
        contexts.extend(["我".repeat(32), "我".repeat(31) + "們", "我".repeat(32) + "們"]);
        for include_bos in [true, false, true] {
            cached.set_include_bos(include_bos);
            cold.set_include_bos(include_bos);
            for left in &contexts {
                let ids = cached.context(left);
                cold.prefix.clear();
                cold.projected_combined.clear();
                cold.checkpoints.clear();
                cold.normalized_projections.clear();
                cold.reset_state();
                let actual = cached.log_probabilities(&ids).unwrap();
                let expected = cold.log_probabilities(&ids).unwrap();
                assert_eq!(
                    actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "BOS={include_bos} context={left}"
                );
                assert!(cached.checkpoints.len() <= PREFIX_CHECKPOINTS);
                assert!(cached.normalized_projections.len() <= 128);
            }
        }
        let token = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let ids = cached.context("取消之後仍然正確");
        assert!(crate::suggestion_request::run(token.clone(), || {
            token.store(true, std::sync::atomic::Ordering::Release);
            cached.scores(&ids, &[8])
        })
        .is_err());
        cold.prefix.clear();
        cold.projected_combined.clear();
        cold.checkpoints.clear();
        cold.normalized_projections.clear();
        cold.reset_state();
        assert_eq!(
            cached.log_probabilities(&ids).unwrap(),
            cold.log_probabilities(&ids).unwrap()
        );
    }

    #[test]
    #[ignore = "Set CANTONESE_KBLM_TEST_MODEL to the packaged KBLM03 model"]
    fn compact_projection_scores_survive_distribution_eviction_exactly() {
        let bytes = std::fs::read(std::env::var("CANTONESE_KBLM_TEST_MODEL").expect("Model fixture path")).unwrap();
        let mut model = KblmLanguageModel::from_bytes(&bytes).unwrap();
        let ids = model.context("我想去食飯");
        let expected = model.log_probabilities(&ids).unwrap();
        let targets = [8, 12, 256, model.vocabulary_size() - 1, 8];
        crate::suggestion_request::run(Arc::new(std::sync::atomic::AtomicBool::new(false)), || {
            let filler = vec![0.; model.vocabulary_size()];
            crate::suggestion_request::remember(&[usize::MAX], &filler);
            model.log_probabilities(&ids)?;
            let want = targets.iter().map(|&id| expected[id]).collect::<Vec<_>>();
            assert_eq!(model.log_probabilities_for(&ids, &targets)?, want);
            for i in 0..256 {
                crate::suggestion_request::remember(&[usize::MAX, i], &filler);
            }
            assert!(crate::suggestion_request::cached_targets(&ids, &targets).is_none());
            assert_eq!(model.log_probabilities_for(&ids, &targets)?, want);
            assert_eq!(crate::suggestion_request::stats().projection_hits, 1);
            for i in 0..1025 {
                crate::suggestion_request::remember_projection(&[usize::MAX, i], &[0.; 192], 0.);
            }
            assert!(crate::suggestion_request::projection(&ids).is_none());
            model.normalized_projections.clear();
            assert_eq!(model.log_probabilities_for(&ids, &targets)?, want);
            assert!(model.log_probabilities_for(&ids, &[model.vocabulary_size()]).is_err());
            Ok(())
        })
        .unwrap();
        assert!(crate::suggestion_request::projection(&ids).is_none());
        crate::suggestion_request::run(Arc::new(std::sync::atomic::AtomicBool::new(false)), || {
            assert_eq!(
                model.log_probabilities_for(&ids, &targets)?,
                targets.iter().map(|&id| expected[id]).collect::<Vec<_>>()
            );
            assert_eq!(crate::suggestion_request::stats().forwards, 0);
            Ok(())
        })
        .unwrap();
        model.set_include_bos(false);
        assert!(model.normalized_projections.is_empty());
        assert!(model.checkpoints.is_empty());
    }

    #[test]
    #[ignore = "Set CANTONESE_KBLM_TEST_MODEL to the packaged KBLM03 model"]
    fn candidate_enumeration_runs_no_inference_and_batch_ranking_is_exact() {
        let bytes = std::fs::read(std::env::var("CANTONESE_KBLM_TEST_MODEL").unwrap()).unwrap();
        let mut model = KblmLanguageModel::from_bytes(&bytes).unwrap();
        crate::suggestion_request::run(Arc::new(std::sync::atomic::AtomicBool::new(false)), || {
            for typed in ["teh", "continue", "youbsupport", "dont", "problem"] {
                model.generate_english_candidates(typed)?;
                let radius = if typed.len() >= 6 {
                    3
                } else if typed.len() >= 4 {
                    2
                } else {
                    1
                };
                for (distance, completions) in [(radius, true), (1, false)] {
                    let expected: Vec<_> = model
                        .weights
                        .lex
                        .spellings
                        .iter()
                        .enumerate()
                        .filter_map(|(id, (word, _))| {
                            if completions && word.starts_with(typed) {
                                Some((id, 0))
                            } else {
                                crate::cnn_spelling::distance(typed.as_bytes(), word.as_bytes(), distance)
                                    .map(|d| (id, d))
                            }
                        })
                        .collect();
                    assert_eq!(
                        model.weights.lex.spelling_index.matches(typed, distance, completions)?,
                        expected
                    );
                }
            }
            assert_eq!(crate::suggestion_request::stats().forwards, 0);
            assert!(model.prefix.is_empty());
            Ok(())
        })
        .unwrap();
        let contexts = ["", "我", "我想", "我想去", "我想食", "I have a ", "I have a problem "];
        let requests = (0..23)
            .map(|i| {
                (
                    model.context(contexts[i % contexts.len()]),
                    vec![8, 12, 256, 5000, model.vocabulary_size() - 1],
                )
            })
            .collect::<Vec<_>>();
        let mut scalar = KblmLanguageModel::from_bytes(&bytes).unwrap();
        let expected = requests
            .iter()
            .map(|(ids, targets)| scalar.log_probabilities_for(ids, targets).unwrap())
            .collect::<Vec<_>>();
        crate::suggestion_request::run(Arc::new(std::sync::atomic::AtomicBool::new(false)), || {
            let actual = model.log_probabilities_for_many(&requests)?;
            for (row_idx, (a, e)) in actual.iter().zip(&expected).enumerate() {
                for (&av, &ev) in a.iter().zip(e) {
                    assert!((av - ev).abs() < 1e-5, "row {row_idx}: {av} vs {ev}");
                }
            }
            assert!(crate::suggestion_request::stats().output_batches > 0);
            Ok(())
        })
        .unwrap();
        let token = Arc::new(std::sync::atomic::AtomicBool::new(false));
        assert!(crate::suggestion_request::run(token.clone(), || {
            token.store(true, std::sync::atomic::Ordering::Release);
            model.log_probabilities_for_many(&requests)
        })
        .is_err());
    }
}
