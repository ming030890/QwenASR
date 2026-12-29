//! English gesture/swipe typing encoder (KBSWP01 INT8 L=32 Conv-Transformer)
//! + 169k-word prefix-trie CTC beam search + shared CnnLanguageModel contextual fusion.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, OnceLock};

pub const NUM_STEPS: usize = 64;
pub const NUM_FRAMES: usize = 32;
pub const FEATURE_DIM: usize = 60;
pub const NUM_CTC_CLASSES: usize = 27;
pub const BLANK_IDX: usize = 26;

fn default_ctx_gain_min() -> f32 {
    -6.0
}
fn default_ctx_gain_max() -> f32 {
    8.0
}

fn default_beam_length_bonus() -> f32 {
    3.50
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SwipeDecodeConfig {
    pub beam_size: usize,
    pub start_weight: f32,
    pub end_weight: f32,
    pub lookahead_weight: f32,
    pub unigram_weight: f32,
    pub context_weight: f32,
    pub length_bonus: f32,
    #[serde(default = "default_beam_length_bonus")]
    pub beam_length_bonus: f32,
    #[serde(default = "default_ctx_gain_min")]
    pub ctx_gain_min: f32,
    #[serde(default = "default_ctx_gain_max")]
    pub ctx_gain_max: f32,
}

impl Default for SwipeDecodeConfig {
    fn default() -> Self {
        Self {
            beam_size: 128,
            start_weight: 0.5500,
            end_weight: 0.1000,
            lookahead_weight: 0.2000,
            unigram_weight: 0.6000,
            context_weight: 0.9800,
            length_bonus: 3.2000,
            beam_length_bonus: 3.5000,
            ctx_gain_min: -6.00,
            ctx_gain_max: 8.00,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SwipeCandidate {
    pub word: String,
    pub score: f32,
    pub acoustic_score: f32,
    pub lm_score: f32,
}

#[derive(Deserialize)]
struct TensorMeta {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    offset: usize,
    bytes: usize,
}

#[derive(Deserialize)]
struct SwipeModelMetadata {
    format: String,
    num_steps: usize,
    num_frames: usize,
    in_features: usize,
    d_model: usize,
    n_layers: usize,
    n_heads: usize,
    ffn_dim: usize,
    num_ctc_classes: usize,
    blank_idx: usize,
    tensors: Vec<TensorMeta>,
}

struct RowI8Matrix {
    rows: usize,
    cols: usize,
    q: Vec<i8>,
    scale: Vec<f32>,
}

impl RowI8Matrix {
    #[inline]
    fn matvec(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(out.len(), self.rows);
        let cols = self.cols;
        let rows = self.rows;
        let mut r = 0usize;
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let end = cols / 8 * 8;
            while r + 4 <= rows {
                let mut a0 = vdupq_n_f32(0.0);
                let mut b0 = vdupq_n_f32(0.0);
                let mut a1 = vdupq_n_f32(0.0);
                let mut b1 = vdupq_n_f32(0.0);
                let mut a2 = vdupq_n_f32(0.0);
                let mut b2 = vdupq_n_f32(0.0);
                let mut a3 = vdupq_n_f32(0.0);
                let mut b3 = vdupq_n_f32(0.0);
                for i in (0..end).step_by(8) {
                    let low = vld1q_f32(x.as_ptr().add(i));
                    let high = vld1q_f32(x.as_ptr().add(i + 4));
                    macro_rules! acc_row {
                        ($off:expr, $a:ident, $b:ident) => {{
                            let w = vmovl_s8(vld1_s8(self.q.as_ptr().add((r + $off) * cols + i)));
                            $a = vfmaq_f32($a, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w))), low);
                            $b = vfmaq_f32($b, vcvtq_f32_s32(vmovl_s16(vget_high_s16(w))), high);
                        }};
                    }
                    acc_row!(0, a0, b0);
                    acc_row!(1, a1, b1);
                    acc_row!(2, a2, b2);
                    acc_row!(3, a3, b3);
                }
                let sums = [
                    vaddvq_f32(vaddq_f32(a0, b0)),
                    vaddvq_f32(vaddq_f32(a1, b1)),
                    vaddvq_f32(vaddq_f32(a2, b2)),
                    vaddvq_f32(vaddq_f32(a3, b3)),
                ];
                for off in 0..4 {
                    let tail: f32 = self.q[(r + off) * cols + end..(r + off + 1) * cols]
                        .iter()
                        .zip(&x[end..])
                        .map(|(&w, &v)| w as f32 * v)
                        .sum();
                    out[r + off] = (sums[off] + tail) * self.scale[r + off];
                }
                r += 4;
            }
        }
        while r < rows {
            let row = &self.q[r * cols..(r + 1) * cols];
            out[r] = crate::dot(row, x) * self.scale[r];
            r += 1;
        }
    }
}

struct BlockWeights {
    attn_norm: Vec<f32>,
    qkv: RowI8Matrix,
    out_proj: RowI8Matrix,
    ffn_norm: Vec<f32>,
    ffn_up: RowI8Matrix,
    dw_conv_w: Vec<f32>,
    dw_conv_b: Vec<f32>,
    ffn_down: RowI8Matrix,
}

pub struct SwipeEncoder {
    d_model: usize,
    n_heads: usize,
    ffn_dim: usize,
    stem_w: Vec<f32>,
    stem_b: Vec<f32>,
    pos_emb: Vec<f32>,
    blocks: Vec<BlockWeights>,
    final_norm: Vec<f32>,
    ctc_w: Vec<f32>,
    ctc_b: Vec<f32>,
    start_w: Vec<f32>,
    start_b: Vec<f32>,
    end_w: Vec<f32>,
    end_b: Vec<f32>,
}

static EMBEDDED_SWIPE: OnceLock<Result<Arc<SwipeEncoder>, String>> = OnceLock::new();

// Embedded INT8 model weights; populated once training exports english_swipe.bin.
const EMBEDDED_BYTES: &[u8] = include_bytes!("english_swipe.bin");

impl SwipeEncoder {
    pub fn embedded() -> Result<Arc<Self>, String> {
        EMBEDDED_SWIPE
            .get_or_init(|| Self::from_bytes(EMBEDDED_BYTES).map(Arc::new))
            .clone()
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 12 || &bytes[..8] != b"KBSWP01\0" {
            return Err("Invalid swipe model header (expected KBSWP01)".into());
        }
        let meta_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let meta_end = 12usize
            .checked_add(meta_len)
            .filter(|&e| e <= bytes.len())
            .ok_or("Truncated swipe metadata")?;
        let meta: SwipeModelMetadata =
            serde_json::from_slice(&bytes[12..meta_end]).map_err(|e| e.to_string())?;
        if meta.format != "KBSWP_INT8_V1"
            || meta.num_steps != NUM_STEPS
            || meta.num_frames != NUM_FRAMES
            || meta.in_features != FEATURE_DIM
            || meta.num_ctc_classes != NUM_CTC_CLASSES
            || meta.blank_idx != BLANK_IDX
            || meta.d_model == 0
            || meta.n_heads == 0
            || meta.d_model % meta.n_heads != 0
        {
            return Err("Unsupported swipe encoder configuration".into());
        }
        let base = ((meta_end + 63) / 64) * 64;
        let mut f32_map: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
        let mut i8_map: HashMap<String, (Vec<usize>, Vec<i8>)> = HashMap::new();

        for t in meta.tensors {
            let start = base.checked_add(t.offset).ok_or("Swipe tensor offset overflow")?;
            let stop = start.checked_add(t.bytes).ok_or("Swipe tensor size overflow")?;
            let raw = bytes.get(start..stop).ok_or("Truncated swipe tensor payload")?;
            let elems: usize = t.shape.iter().product();
            match t.dtype.as_str() {
                "f32" => {
                    if t.bytes != elems * 4 {
                        return Err(format!("Bad f32 byte size for {}", t.name));
                    }
                    f32_map.insert(t.name, (t.shape, crate::floats(raw)?));
                }
                "i8" => {
                    if t.bytes != elems {
                        return Err(format!("Bad i8 byte size for {}", t.name));
                    }
                    i8_map.insert(t.name, (t.shape, raw.iter().map(|&b| b as i8).collect()));
                }
                other => return Err(format!("Unknown swipe dtype: {other}")),
            }
        }

        let take_f32 = |map: &mut HashMap<String, (Vec<usize>, Vec<f32>)>,
                        name: &str,
                        expected: &[usize]|
         -> Result<Vec<f32>, String> {
            let (shape, vals) = map
                .remove(name)
                .ok_or_else(|| format!("Missing f32 tensor {name}"))?;
            if shape != expected {
                return Err(format!("Shape mismatch on {name}: got {shape:?}, expected {expected:?}"));
            }
            Ok(vals)
        };

        let take_i8 = |imap: &mut HashMap<String, (Vec<usize>, Vec<i8>)>,
                       fmap: &mut HashMap<String, (Vec<usize>, Vec<f32>)>,
                       name: &str,
                       rows: usize,
                       cols: usize|
         -> Result<RowI8Matrix, String> {
            let (shape, q) = imap
                .remove(name)
                .ok_or_else(|| format!("Missing i8 tensor {name}"))?;
            if shape != [rows, cols] {
                return Err(format!("Shape mismatch on {name}: got {shape:?}"));
            }
            let scale = take_f32(fmap, &format!("{name}.scale"), &[rows])?;
            Ok(RowI8Matrix { rows, cols, q, scale })
        };

        let d = meta.d_model;
        let ffn = meta.ffn_dim;
        let stem_w = take_f32(&mut f32_map, "stem.weight", &[d, 3 * FEATURE_DIM])?;
        let stem_b = take_f32(&mut f32_map, "stem.bias", &[d])?;
        let pos_emb = take_f32(&mut f32_map, "pos_emb", &[NUM_FRAMES, d])?;

        let mut blocks = Vec::with_capacity(meta.n_layers);
        for i in 0..meta.n_layers {
            let p = format!("blocks.{i}");
            blocks.push(BlockWeights {
                attn_norm: take_f32(&mut f32_map, &format!("{p}.attn_norm.weight"), &[d])?,
                qkv: take_i8(&mut i8_map, &mut f32_map, &format!("{p}.qkv.weight"), 3 * d, d)?,
                out_proj: take_i8(&mut i8_map, &mut f32_map, &format!("{p}.out_proj.weight"), d, d)?,
                ffn_norm: take_f32(&mut f32_map, &format!("{p}.ffn_norm.weight"), &[d])?,
                ffn_up: take_i8(&mut i8_map, &mut f32_map, &format!("{p}.ffn_up.weight"), ffn, d)?,
                dw_conv_w: take_f32(&mut f32_map, &format!("{p}.dw_conv.weight"), &[ffn, 5])?,
                dw_conv_b: take_f32(&mut f32_map, &format!("{p}.dw_conv.bias"), &[ffn])?,
                ffn_down: take_i8(&mut i8_map, &mut f32_map, &format!("{p}.ffn_down.weight"), d, ffn)?,
            });
        }

        let final_norm = take_f32(&mut f32_map, "final_norm.weight", &[d])?;
        let ctc_w = take_f32(&mut f32_map, "ctc_head.weight", &[NUM_CTC_CLASSES, d])?;
        let ctc_b = take_f32(&mut f32_map, "ctc_head.bias", &[NUM_CTC_CLASSES])?;
        let start_w = take_f32(&mut f32_map, "start_head.weight", &[26, d])?;
        let start_b = take_f32(&mut f32_map, "start_head.bias", &[26])?;
        let end_w = take_f32(&mut f32_map, "end_head.weight", &[26, d])?;
        let end_b = take_f32(&mut f32_map, "end_head.bias", &[26])?;

        Ok(Self {
            d_model: d,
            n_heads: meta.n_heads,
            ffn_dim: ffn,
            stem_w,
            stem_b,
            pos_emb,
            blocks,
            final_norm,
            ctc_w,
            ctc_b,
            start_w,
            start_b,
            end_w,
            end_b,
        })
    }

    /// Normalize raw isotropic-pixel points `[x0, y0, t0_ms, ...]` and 26 key centers
    /// `[cx_a, cy_a, ..., cx_z, cy_z]` into `[64 * 60]` screen-size-invariant features.
    pub fn featurize(points_xyt: &[f32], centers_xy: &[f32]) -> Result<Vec<f32>, String> {
        if centers_xy.len() != 52 || centers_xy.iter().any(|v| !v.is_finite()) {
            return Err("Expected 26 finite (cx, cy) key centers".into());
        }
        if points_xyt.len() < 6 || points_xyt.len() % 3 != 0 || points_xyt.iter().any(|v| !v.is_finite()) {
            return Err("Expected >= 2 finite (x, y, t_ms) swipe points".into());
        }

        let mut x_min = f32::INFINITY;
        let mut x_max = f32::NEG_INFINITY;
        let mut y_min = f32::INFINITY;
        let mut y_max = f32::NEG_INFINITY;
        for pair in centers_xy.chunks_exact(2) {
            x_min = x_min.min(pair[0]);
            x_max = x_max.max(pair[0]);
            y_min = y_min.min(pair[1]);
            y_max = y_max.max(pair[1]);
        }
        let pitch_x = ((x_max - x_min) as f64 / 9.0).max(1e-4);
        let pitch_y = ((y_max - y_min) as f64 / 2.0).max(1e-4);
        let log_aspect = ((pitch_y / pitch_x).ln() as f32).clamp(-1.5, 1.5);

        let mut u_k = [0f32; 26];
        let mut v_k = [0f32; 26];
        for (k, pair) in centers_xy.chunks_exact(2).enumerate() {
            u_k[k] = ((pair[0] as f64 - x_min as f64) / pitch_x) as f32;
            v_k[k] = ((pair[1] as f64 - y_min as f64) / pitch_y) as f32;
        }

        let t0 = points_xyt[2] as f64;
        let mut kept: Vec<(f64, f64, f64)> = Vec::with_capacity(points_xyt.len() / 3);
        let mut max_tau = 0.0f64;
        for tri in points_xyt.chunks_exact(3) {
            let u = ((tri[0] as f64 - x_min as f64) / pitch_x).clamp(-2.0, 11.0);
            let v = ((tri[1] as f64 - y_min as f64) / pitch_y).clamp(-2.0, 4.0);
            let raw_tau = ((tri[2] as f64 - t0) * 1e-3).max(0.0);
            max_tau = max_tau.max(raw_tau);
            if let Some(&(pu, pv, _)) = kept.last() {
                if (u - pu).hypot(v - pv) <= 1e-5 {
                    continue;
                }
            }
            kept.push((u, v, max_tau));
        }

        let mut u_res = [0f32; NUM_STEPS];
        let mut v_res = [0f32; NUM_STEPS];
        let mut tau_res = [0f32; NUM_STEPS];

        if kept.len() < 2 {
            let (u0, v0, _) = kept[0];
            for m in 0..NUM_STEPS {
                u_res[m] = u0 as f32;
                v_res[m] = v0 as f32;
                tau_res[m] = (max_tau * (m as f64) / ((NUM_STEPS - 1) as f64)) as f32;
            }
        } else {
            let mut cum_s = Vec::with_capacity(kept.len());
            cum_s.push(0.0f64);
            for w in kept.windows(2) {
                let seg = (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1);
                cum_s.push(cum_s.last().unwrap() + seg);
            }
            let total_arc = *cum_s.last().unwrap();
            let mut idx = 0usize;
            for m in 0..NUM_STEPS {
                let target = total_arc * (m as f64) / ((NUM_STEPS - 1) as f64);
                while idx + 2 < cum_s.len() && cum_s[idx + 1] < target {
                    idx += 1;
                }
                let s0 = cum_s[idx];
                let s1 = cum_s[idx + 1];
                let alpha = if s1 > s0 + 1e-12 {
                    ((target - s0) / (s1 - s0)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                u_res[m] = (kept[idx].0 * (1.0 - alpha) + kept[idx + 1].0 * alpha) as f32;
                v_res[m] = (kept[idx].1 * (1.0 - alpha) + kept[idx + 1].1 * alpha) as f32;
                tau_res[m] = (kept[idx].2 * (1.0 - alpha) + kept[idx + 1].2 * alpha) as f32;
            }
        }

        Ok(Self::featurize_from_resampled(&u_res, &v_res, &tau_res, &u_k, &v_k, log_aspect))
    }

    pub fn featurize_from_resampled(
        u: &[f32; NUM_STEPS],
        v: &[f32; NUM_STEPS],
        tau: &[f32; NUM_STEPS],
        u_k: &[f32; 26],
        v_k: &[f32; 26],
        log_aspect: f32,
    ) -> Vec<f32> {
        let mut feats = vec![0f32; NUM_STEPS * FEATURE_DIM];
        let mut log_speeds = [0f32; NUM_STEPS];
        for m in 0..NUM_STEPS {
            let prev = m.saturating_sub(1);
            let du = u[m] - u[prev];
            let dv = v[m] - v[prev];
            let ds = (du * du + dv * dv + 1e-8).sqrt();
            let dt = (tau[m] - tau[prev]).max(1e-3);
            log_speeds[m] = ((ds / dt + 1.0).ln() * 0.25).clamp(0.0, 2.5);
        }
        log_speeds[0] = log_speeds[1];

        for m in 0..NUM_STEPS {
            let prev = m.saturating_sub(1);
            let next = (m + 1).min(NUM_STEPS - 1);
            let du = u[m] - u[prev];
            let dv = v[m] - v[prev];
            let d2u = u[next] - 2.0 * u[m] + u[prev];
            let d2v = v[next] - 2.0 * v[m] + v[prev];

            let row = &mut feats[m * FEATURE_DIM..(m + 1) * FEATURE_DIM];
            row[0] = u[m] / 9.0;
            row[1] = v[m] / 2.0;
            row[2] = du;
            row[3] = dv;
            row[4] = d2u;
            row[5] = d2v;
            row[6] = log_speeds[m];
            row[7] = log_aspect;
            for k in 0..26 {
                row[8 + 2 * k] = (u[m] - u_k[k]) * 0.25;
                row[8 + 2 * k + 1] = (v[m] - v_k[k]) * 0.25;
            }
        }
        feats
    }

    pub fn forward(&self, feats: &[f32]) -> Result<([f32; NUM_FRAMES * NUM_CTC_CLASSES], [f32; 26], [f32; 26]), String> {
        if feats.len() != NUM_STEPS * FEATURE_DIM {
            return Err("Invalid swipe feature buffer size".into());
        }
        let d = self.d_model;
        let ffn = self.ffn_dim;
        let n_heads = self.n_heads;
        let hd = d / n_heads;
        let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();

        // 1. Stride-2 Conv1d(60 -> D, k=3, pad=1) + SiLU + pos_emb
        let mut x = vec![0f32; NUM_FRAMES * d];
        let mut patch = [0f32; 3 * FEATURE_DIM];
        for m in 0..NUM_FRAMES {
            patch.fill(0.0);
            let in_center = 2 * m;
            if in_center >= 1 {
                patch[..FEATURE_DIM]
                    .copy_from_slice(&feats[(in_center - 1) * FEATURE_DIM..in_center * FEATURE_DIM]);
            }
            patch[FEATURE_DIM..2 * FEATURE_DIM]
                .copy_from_slice(&feats[in_center * FEATURE_DIM..(in_center + 1) * FEATURE_DIM]);
            if in_center + 1 < NUM_STEPS {
                patch[2 * FEATURE_DIM..3 * FEATURE_DIM]
                    .copy_from_slice(&feats[(in_center + 1) * FEATURE_DIM..(in_center + 2) * FEATURE_DIM]);
            }
            let out_row = &mut x[m * d..(m + 1) * d];
            let pos_row = &self.pos_emb[m * d..(m + 1) * d];
            for r in 0..d {
                let w = &self.stem_w[r * 3 * FEATURE_DIM..(r + 1) * 3 * FEATURE_DIM];
                let sum: f32 = w.iter().zip(&patch).map(|(&a, &b)| a * b).sum::<f32>() + self.stem_b[r];
                out_row[r] = silu(sum) + pos_row[r];
            }
        }

        let mut normed = vec![0f32; NUM_FRAMES * d];
        let mut qkv = vec![0f32; NUM_FRAMES * 3 * d];
        let mut attn_cat = vec![0f32; NUM_FRAMES * d];
        let mut proj_buf = vec![0f32; d];
        let mut ffn_buf = vec![0f32; NUM_FRAMES * ffn];
        let mut dw_buf = vec![0f32; NUM_FRAMES * ffn];

        for blk in &self.blocks {
            // RMSNorm + QKV
            for m in 0..NUM_FRAMES {
                rms_norm(&x[m * d..(m + 1) * d], &blk.attn_norm, &mut normed[m * d..(m + 1) * d]);
                blk.qkv.matvec(
                    &normed[m * d..(m + 1) * d],
                    &mut qkv[m * 3 * d..(m + 1) * 3 * d],
                );
            }

            // Multi-head self-attention (32x32 per head)
            attn_cat.fill(0.0);
            for h in 0..n_heads {
                let h_off = h * hd;
                for qi in 0..NUM_FRAMES {
                    let q_slice = &qkv[qi * 3 * d + h_off..qi * 3 * d + h_off + hd];
                    let mut scores = [0f32; NUM_FRAMES];
                    let mut max_s = f32::NEG_INFINITY;
                    for ki in 0..NUM_FRAMES {
                        let k_slice = &qkv[ki * 3 * d + d + h_off..ki * 3 * d + d + h_off + hd];
                        let s = q_slice.iter().zip(k_slice).map(|(&a, &b)| a * b).sum::<f32>() * inv_sqrt_hd;
                        scores[ki] = s;
                        max_s = max_s.max(s);
                    }
                    let mut denom = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        denom += *s;
                    }
                    let inv_denom = 1.0 / denom;
                    let dst = &mut attn_cat[qi * d + h_off..qi * d + h_off + hd];
                    for (vi, &prob_unnorm) in scores.iter().enumerate() {
                        let w = prob_unnorm * inv_denom;
                        let v_slice = &qkv[vi * 3 * d + 2 * d + h_off..vi * 3 * d + 2 * d + h_off + hd];
                        for c in 0..hd {
                            dst[c] += w * v_slice[c];
                        }
                    }
                }
            }

            for m in 0..NUM_FRAMES {
                blk.out_proj.matvec(&attn_cat[m * d..(m + 1) * d], &mut proj_buf);
                for c in 0..d {
                    x[m * d + c] += proj_buf[c];
                }
            }

            // Conv-FFN
            for m in 0..NUM_FRAMES {
                rms_norm(&x[m * d..(m + 1) * d], &blk.ffn_norm, &mut normed[m * d..(m + 1) * d]);
                let up_row = &mut ffn_buf[m * ffn..(m + 1) * ffn];
                blk.ffn_up.matvec(&normed[m * d..(m + 1) * d], up_row);
                for v in up_row.iter_mut() {
                    *v = silu(*v);
                }
            }

            for m in 0..NUM_FRAMES {
                let dst = &mut dw_buf[m * ffn..(m + 1) * ffn];
                dst.copy_from_slice(&blk.dw_conv_b);
                for k_i in 0..5isize {
                    let src_m = m as isize + k_i - 2;
                    if (0..NUM_FRAMES as isize).contains(&src_m) {
                        let src = &ffn_buf[src_m as usize * ffn..(src_m as usize + 1) * ffn];
                        for c in 0..ffn {
                            dst[c] += src[c] * blk.dw_conv_w[c * 5 + k_i as usize];
                        }
                    }
                }
                for v in dst.iter_mut() {
                    *v = silu(*v);
                }
                blk.ffn_down.matvec(dst, &mut proj_buf);
                for c in 0..d {
                    x[m * d + c] += proj_buf[c];
                }
            }
        }

        // Final norm + CTC / Start / End heads
        let mut ctc_logp = [0f32; NUM_FRAMES * NUM_CTC_CLASSES];
        for m in 0..NUM_FRAMES {
            rms_norm(&x[m * d..(m + 1) * d], &self.final_norm, &mut normed[m * d..(m + 1) * d]);
            let h = &normed[m * d..(m + 1) * d];
            let dst = &mut ctc_logp[m * NUM_CTC_CLASSES..(m + 1) * NUM_CTC_CLASSES];
            for c in 0..NUM_CTC_CLASSES {
                let w = &self.ctc_w[c * d..(c + 1) * d];
                dst[c] = w.iter().zip(h).map(|(&a, &b)| a * b).sum::<f32>() + self.ctc_b[c];
            }
            log_softmax_in_place(dst);
        }

        let mut start_logp = [0f32; 26];
        let h0 = &normed[..d];
        for c in 0..26 {
            let w = &self.start_w[c * d..(c + 1) * d];
            start_logp[c] = w.iter().zip(h0).map(|(&a, &b)| a * b).sum::<f32>() + self.start_b[c];
        }
        log_softmax_in_place(&mut start_logp);

        let mut end_logp = [0f32; 26];
        let h_last = &normed[(NUM_FRAMES - 1) * d..NUM_FRAMES * d];
        for c in 0..26 {
            let w = &self.end_w[c * d..(c + 1) * d];
            end_logp[c] = w.iter().zip(h_last).map(|(&a, &b)| a * b).sum::<f32>() + self.end_b[c];
        }
        log_softmax_in_place(&mut end_logp);

        Ok((ctc_logp, start_logp, end_logp))
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn rms_norm(x: &[f32], w: &[f32], out: &mut [f32]) {
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv = 1.0 / (mean_sq + 1e-5).sqrt();
    for ((dst, &val), &weight) in out.iter_mut().zip(x).zip(w) {
        *dst = val * inv * weight;
    }
}

#[inline]
fn log_softmax_in_place(vals: &mut [f32]) {
    let max = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f32 = vals.iter().map(|&v| (v - max).exp()).sum();
    let log_z = max + sum_exp.ln();
    for v in vals.iter_mut() {
        *v -= log_z;
    }
}

#[inline]
fn logaddexp(a: f32, b: f32) -> f32 {
    if a == f32::NEG_INFINITY {
        return b;
    }
    if b == f32::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

pub(crate) struct SwipeWordEntry {
    pub text: String,
    pub log_unigram: f32,
    pub cnn_ids: Vec<usize>,
}

struct TrieNode {
    first_edge: u32,
    edge_count: u8,
    letter: u8,
    depth: u8,
    max_subtree_logp: f32,
    first_word: u32,
    word_count: u16,
}

struct TrieEdge {
    letter: u8,
    child: u32,
}

#[derive(Deserialize)]
struct ChannelMeta {
    english_log_mass: f64,
    total_frequency: f64,
}

pub(crate) struct SwipeLexicon {
    nodes: Vec<TrieNode>,
    edges: Vec<TrieEdge>,
    words: Vec<SwipeWordEntry>,
    english_ids: Vec<usize>,
}

impl SwipeLexicon {
    pub fn new(spellings: &[(String, Vec<usize>)], english_ids: &[usize]) -> Self {
        let meta: ChannelMeta =
            serde_json::from_str(include_str!("english_channel_data/metadata.json")).unwrap();
        let log_total = meta.total_frequency.ln();

        let bin = crate::ENGLISH_UNIFIED_BIN;
        let total_words = u32::from_le_bytes([bin[0], bin[1], bin[2], bin[3]]) as usize;
        let num_blocks = u32::from_le_bytes([bin[4], bin[5], bin[6], bin[7]]) as usize;
        let data = &bin[8 + num_blocks * 4..];

        let spelling_map: HashMap<&str, &[usize]> =
            spellings.iter().map(|(w, ids)| (w.as_str(), ids.as_slice())).collect();

        let mut by_key_seq: BTreeMap<Vec<u8>, Vec<SwipeWordEntry>> = BTreeMap::new();
        let mut seen_surfaces: HashMap<String, ()> = HashMap::with_capacity(180_000);

        {
            let mut pos = 0usize;
            let mut buf = Vec::with_capacity(64);
            for _ in 0..total_words {
                let flags = data[pos];
                let common = data[pos + 1] as usize;
                let suffix_len = data[pos + 2] as usize;
                pos += 3;
                buf.truncate(common);
                buf.extend_from_slice(&data[pos..pos + suffix_len]);
                pos += suffix_len;

                let freq = if (flags & 0x02) != 0 {
                    if (flags & 0x04) != 0 {
                        Some(1.0f64)
                    } else {
                        let v = f64::from_le_bytes(data[pos..pos + 8].try_into().unwrap());
                        pos += 8;
                        Some(v)
                    }
                } else {
                    None
                };
                let prior = if (flags & 0x08) != 0 {
                    let p = f64::from_le_bytes(data[pos..pos + 8].try_into().unwrap());
                    pos += 8;
                    Some(p as f32)
                } else {
                    None
                };

                let is_verified = (flags & 0x01) != 0 || (flags & 0x08) != 0;
                if !is_verified || (freq.is_none() && prior.is_none()) {
                    continue;
                }
                let Ok(word) = std::str::from_utf8(&buf) else {
                    continue;
                };
                if !word.bytes().all(|b| b.is_ascii_lowercase() || b == b'\'') {
                    continue;
                }
                let key_seq: Vec<u8> = word
                    .bytes()
                    .filter(|b| b.is_ascii_lowercase())
                    .map(|b| b - b'a')
                    .collect();
                if !(1..=28).contains(&key_seq.len()) {
                    continue;
                }
                let log_uni = if let Some(f) = freq {
                    (f.ln() - log_total) as f32
                } else if let Some(p) = prior {
                    p - meta.english_log_mass as f32
                } else {
                    -18.0
                };
                let cnn_ids = spelling_map
                    .get(word)
                    .map(|s| s.to_vec())
                    .unwrap_or_default();

                seen_surfaces.insert(word.to_owned(), ());
                by_key_seq.entry(key_seq).or_default().push(SwipeWordEntry {
                    text: word.to_owned(),
                    log_unigram: log_uni,
                    cnn_ids,
                });
            }
        }

        // Ensure every shared-CNN English spelling is also reachable by swipe
        for (word, ids) in spellings {
            if seen_surfaces.contains_key(word) {
                continue;
            }
            if !word.bytes().all(|b| b.is_ascii_lowercase() || b == b'\'') {
                continue;
            }
            let key_seq: Vec<u8> = word
                .bytes()
                .filter(|b| b.is_ascii_lowercase())
                .map(|b| b - b'a')
                .collect();
            if !(1..=28).contains(&key_seq.len()) {
                continue;
            }
            by_key_seq.entry(key_seq).or_default().push(SwipeWordEntry {
                text: word.clone(),
                log_unigram: -15.5,
                cnn_ids: ids.clone(),
            });
        }

        #[derive(Default)]
        struct TempNode {
            children: BTreeMap<u8, usize>,
            letter: u8,
            depth: u8,
            words: Vec<SwipeWordEntry>,
        }

        let mut temp = vec![TempNode::default()];
        for (seq, mut entries) in by_key_seq {
            entries.sort_by(|a, b| b.log_unigram.total_cmp(&a.log_unigram));
            // Keep at most 4 surface variants per exact letter path (e.g. its / it's)
            entries.truncate(4);
            let mut cur = 0usize;
            for (d_idx, &ch) in seq.iter().enumerate() {
                let next = if let Some(&c) = temp[cur].children.get(&ch) {
                    c
                } else {
                    let id = temp.len();
                    temp.push(TempNode {
                        children: BTreeMap::new(),
                        letter: ch,
                        depth: (d_idx + 1) as u8,
                        words: Vec::new(),
                    });
                    temp[cur].children.insert(ch, id);
                    id
                };
                cur = next;
            }
            temp[cur].words = entries;
        }

        let mut nodes = Vec::with_capacity(temp.len());
        let mut edges = Vec::new();
        let mut words = Vec::new();
        for t in temp {
            let first_edge = edges.len() as u32;
            let edge_count = t.children.len() as u8;
            for (letter, child) in t.children {
                edges.push(TrieEdge {
                    letter,
                    child: child as u32,
                });
            }
            let first_word = words.len() as u32;
            let word_count = t.words.len() as u16;
            let own_max = t
                .words
                .iter()
                .map(|w| w.log_unigram)
                .fold(f32::NEG_INFINITY, f32::max);
            words.extend(t.words);
            nodes.push(TrieNode {
                first_edge,
                edge_count,
                letter: t.letter,
                depth: t.depth,
                max_subtree_logp: own_max,
                first_word,
                word_count,
            });
        }

        // Bottom-up propagation: parent indices are strictly < child indices
        for idx in (0..nodes.len()).rev() {
            let first = nodes[idx].first_edge as usize;
            let count = nodes[idx].edge_count as usize;
            let mut best = nodes[idx].max_subtree_logp;
            for e_idx in first..first + count {
                let child = edges[e_idx].child as usize;
                best = best.max(nodes[child].max_subtree_logp);
            }
            nodes[idx].max_subtree_logp = best;
        }

        Self {
            nodes,
            edges,
            words,
            english_ids: english_ids.to_vec(),
        }
    }

    #[inline]
    fn children(&self, node: usize) -> &[TrieEdge] {
        let n = &self.nodes[node];
        &self.edges[n.first_edge as usize..(n.first_edge as usize + n.edge_count as usize)]
    }

    #[inline]
    fn node_words(&self, node: usize) -> &[SwipeWordEntry] {
        let n = &self.nodes[node];
        &self.words[n.first_word as usize..(n.first_word as usize + n.word_count as usize)]
    }

    pub fn decode(
        &self,
        ctc_logp: &[f32; NUM_FRAMES * NUM_CTC_CLASSES],
        start_logp: &[f32; 26],
        end_logp: &[f32; 26],
        cfg: &SwipeDecodeConfig,
        cnn_logp: &[f32],
        tokens: &[String],
        mid_sentence_case_ok: &[bool],
        sentence_start: bool,
        force_cap: bool,
        caps_lock: bool,
        limit: usize,
    ) -> Vec<SwipeCandidate> {
        #[derive(Clone, Copy)]
        struct BeamState {
            node: u32,
            pb: f32,
            pnb: f32,
        }

        let mut beam = vec![BeamState {
            node: 0,
            pb: 0.0,
            pnb: f32::NEG_INFINITY,
        }];
        let mut next_map: HashMap<u32, (f32, f32)> = HashMap::with_capacity(cfg.beam_size * 8);

        for t in 0..NUM_FRAMES {
            let lp = &ctc_logp[t * NUM_CTC_CLASSES..(t + 1) * NUM_CTC_CLASSES];
            let lp_blank = lp[BLANK_IDX];
            next_map.clear();

            for st in &beam {
                let u = st.node as usize;
                let p_tot = logaddexp(st.pb, st.pnb);

                // 1. Stay at u (blank or same-letter continuation)
                let stay_pb = p_tot + lp_blank;
                let stay_pnb = if u == 0 {
                    f32::NEG_INFINITY
                } else {
                    st.pnb + lp[self.nodes[u].letter as usize]
                };
                let entry = next_map.entry(st.node).or_insert((f32::NEG_INFINITY, f32::NEG_INFINITY));
                entry.0 = logaddexp(entry.0, stay_pb);
                entry.1 = logaddexp(entry.1, stay_pnb);

                // 2. Transition along outgoing trie edges
                for edge in self.children(u) {
                    let c = edge.letter as usize;
                    let mut trans = if u != 0 && edge.letter == self.nodes[u].letter {
                        // Standard CTC requires blank between identical adjacent characters
                        st.pb + lp[c]
                    } else {
                        p_tot + lp[c]
                    };
                    if u == 0 {
                        trans += cfg.start_weight * start_logp[c];
                    }
                    let child_entry = next_map
                        .entry(edge.child)
                        .or_insert((f32::NEG_INFINITY, f32::NEG_INFINITY));
                    child_entry.1 = logaddexp(child_entry.1, trans);
                }
            }

            beam.clear();
            beam.extend(next_map.iter().map(|(&node, &(pb, pnb))| BeamState { node, pb, pnb }));
            if t + 1 < NUM_FRAMES && beam.len() > cfg.beam_size {
                beam.select_nth_unstable_by(cfg.beam_size, |a, b| {
                    let na = &self.nodes[a.node as usize];
                    let nb = &self.nodes[b.node as usize];
                    let sa = logaddexp(a.pb, a.pnb)
                        + cfg.lookahead_weight * na.max_subtree_logp
                        + cfg.beam_length_bonus * (na.depth as f32);
                    let sb = logaddexp(b.pb, b.pnb)
                        + cfg.lookahead_weight * nb.max_subtree_logp
                        + cfg.beam_length_bonus * (nb.depth as f32);
                    sb.total_cmp(&sa)
                });
                beam.truncate(cfg.beam_size);
            }
        }

        // Compute English probability mass from CNN logp once for contextual PMI gain
        let eng_mass = if !cnn_logp.is_empty() && !self.english_ids.is_empty() {
            let max_v = self
                .english_ids
                .iter()
                .map(|&i| cnn_logp[i])
                .fold(f32::NEG_INFINITY, f32::max);
            max_v
                + self
                    .english_ids
                    .iter()
                    .map(|&i| (cnn_logp[i] - max_v).exp())
                    .sum::<f32>()
                    .ln()
        } else {
            0.0
        };

        let mut scored: Vec<SwipeCandidate> = Vec::with_capacity(64);
        for st in &beam {
            let u = st.node as usize;
            let node_info = &self.nodes[u];
            if node_info.word_count == 0 {
                continue;
            }
            let acoustic = logaddexp(st.pb, st.pnb)
                + cfg.end_weight * end_logp[node_info.letter as usize]
                + cfg.length_bonus * (node_info.depth as f32);

            for w in self.node_words(u) {
                // Proper normalized mixture distribution over all verified words:
                //   P_LM(w | left, EN) = (1 - alpha) * P_uni(w) + alpha * P_cnn(w | left, EN)
                // For OOV words (cnn_ids empty), P_cnn = 0 so P_LM = (1 - alpha) * P_uni(w),
                // preventing rare/junk OOV words from ever getting a free bonus over real KBLM03 words.
                let lm_score = if !cnn_logp.is_empty() && cfg.context_weight > 0.0 {
                    let alpha = cfg.context_weight.clamp(0.0, 0.995);
                    let log_uni_term = (1.0 - alpha).ln() + w.log_unigram;
                    let log_mix = if !w.cnn_ids.is_empty() {
                        let max_w = w
                            .cnn_ids
                            .iter()
                            .map(|&i| cnn_logp[i])
                            .fold(f32::NEG_INFINITY, f32::max);
                        let log_pw = max_w
                            + w.cnn_ids
                                .iter()
                                .map(|&i| (cnn_logp[i] - max_w).exp())
                                .sum::<f32>()
                                .ln();
                        let log_pw_en = log_pw - eng_mass;
                        logaddexp(log_uni_term, alpha.ln() + log_pw_en)
                    } else {
                        log_uni_term
                    };
                    cfg.unigram_weight * log_mix
                } else {
                    cfg.unigram_weight * w.log_unigram
                };
                let surface = format_swipe_surface(
                    &w.text,
                    &w.cnn_ids,
                    cnn_logp,
                    tokens,
                    mid_sentence_case_ok,
                    sentence_start,
                    force_cap,
                    caps_lock,
                );
                scored.push(SwipeCandidate {
                    word: surface,
                    score: acoustic + lm_score,
                    acoustic_score: acoustic,
                    lm_score,
                });
            }
        }

        scored.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.word.cmp(&b.word)));
        let mut deduped: Vec<SwipeCandidate> = Vec::with_capacity(limit);
        for cand in scored {
            if !deduped.iter().any(|existing| existing.word == cand.word) {
                deduped.push(cand);
                if deduped.len() >= limit {
                    break;
                }
            }
        }
        deduped
    }
}

pub(crate) fn format_swipe_surface(
    raw_word: &str,
    cnn_ids: &[usize],
    cnn_logp: &[f32],
    tokens: &[String],
    mid_sentence_case_ok: &[bool],
    sentence_start: bool,
    force_cap: bool,
    caps_lock: bool,
) -> String {
    if caps_lock {
        return raw_word.to_ascii_uppercase();
    }
    if raw_word == "i" {
        return "I".to_owned();
    }
    if let Some(rest) = raw_word.strip_prefix("i'") {
        return format!("I'{rest}");
    }

    let mut base = if !cnn_ids.is_empty() && !cnn_logp.is_empty() && !tokens.is_empty() {
        let lower_id = cnn_ids
            .iter()
            .copied()
            .find(|&id| tokens[id].bytes().all(|b| !b.is_ascii_uppercase()));
        let best_id = cnn_ids
            .iter()
            .copied()
            .filter(|&id| {
                if force_cap || sentence_start {
                    return true;
                }
                if let Some(&ok) = mid_sentence_case_ok.get(id) {
                    return ok;
                }
                let Some(lid) = lower_id else {
                    return true;
                };
                id <= lid || tokens[id] == "I"
            })
            .max_by(|&a, &b| cnn_logp[a].total_cmp(&cnn_logp[b]).then(b.cmp(&a)));

        if let Some(id) = best_id {
            let tok = &tokens[id];
            tok.strip_prefix("[byte:")
                .and_then(|s| s.strip_suffix(']'))
                .and_then(|s| u8::from_str_radix(s, 16).ok())
                .filter(u8::is_ascii_alphabetic)
                .map(|b| char::from(b).to_string())
                .unwrap_or_else(|| tok.clone())
        } else {
            raw_word.to_owned()
        }
    } else {
        raw_word.to_owned()
    };

    let internal_caps = base.chars().skip(1).any(|c| c.is_ascii_uppercase());
    if (force_cap || (sentence_start && !internal_caps))
        && base.as_bytes().first().is_some_and(u8::is_ascii_lowercase)
    {
        base[..1].make_ascii_uppercase();
    }
    base
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn featurization_is_invariant_to_screen_dpi_translation_and_aspect_scaling() {
        // Build two keyboards: 360x180 portrait vs 1440x420 landscape shifted by (+200, +500)
        let row0 = b"qwertyuiop";
        let row1 = b"asdfghjkl";
        let row2 = b"zxcvbnm";

        let make_centers = |ox: f32, oy: f32, sx: f32, sy: f32| -> Vec<f32> {
            let mut c = vec![0f32; 52];
            for (i, &ch) in row0.iter().enumerate() {
                let idx = (ch - b'a') as usize * 2;
                c[idx] = ox + (i as f32 + 0.5) * sx;
                c[idx + 1] = oy + 0.5 * sy;
            }
            for (i, &ch) in row1.iter().enumerate() {
                let idx = (ch - b'a') as usize * 2;
                c[idx] = ox + (i as f32 + 1.0) * sx;
                c[idx + 1] = oy + 1.5 * sy;
            }
            for (i, &ch) in row2.iter().enumerate() {
                let idx = (ch - b'a') as usize * 2;
                c[idx] = ox + (i as f32 + 2.0) * sx;
                c[idx + 1] = oy + 2.5 * sy;
            }
            c
        };

        let c1 = make_centers(0.0, 0.0, 40.0, 60.0);
        // Pure isotropic 3x DPI + offset (+120, +300): ALL 60 features (including log_aspect) must match!
        let c2 = make_centers(120.0, 300.0, 120.0, 180.0);

        let pts1 = vec![
            100.0, 30.0, 1000.0, // e
            180.0, 90.0, 1080.0, // g
            340.0, 30.0, 1180.0, // o
        ];
        let pts2: Vec<f32> = pts1
            .chunks_exact(3)
            .flat_map(|p| [p[0] * 3.0 + 120.0, p[1] * 3.0 + 300.0, p[2] + 5000.0])
            .collect();

        let f1 = SwipeEncoder::featurize(&pts1, &c1).unwrap();
        let f2 = SwipeEncoder::featurize(&pts2, &c2).unwrap();
        assert_eq!(f1.len(), NUM_STEPS * FEATURE_DIM);
        for (a, b) in f1.iter().zip(&f2) {
            assert!((a - b).abs() < 1e-5, "{a} != {b}");
        }

        // Anisotropic stretch (landscape: sx=120, sy=90): all spatial features except log_aspect (idx 7) match!
        let c3 = make_centers(50.0, 80.0, 120.0, 90.0);
        let pts3: Vec<f32> = pts1
            .chunks_exact(3)
            .flat_map(|p| [p[0] * 3.0 + 50.0, p[1] * 1.5 + 80.0, p[2]])
            .collect();
        let f3 = SwipeEncoder::featurize(&pts3, &c3).unwrap();
        for m in 0..NUM_STEPS {
            for col in 0..FEATURE_DIM {
                if col == 7 {
                    assert!(f3[m * FEATURE_DIM + col] < f1[m * FEATURE_DIM + col]);
                } else {
                    assert!(
                        (f1[m * FEATURE_DIM + col] - f3[m * FEATURE_DIM + col]).abs() < 1e-5,
                        "frame {m} col {col}"
                    );
                }
            }
        }
    }

    #[test]
    fn verified_lexicon_and_normalized_mixture_prevent_oov_inversion() {
        let spellings = vec![
            ("android".to_owned(), vec![0usize]),
            ("noodle".to_owned(), vec![1usize]),
            ("spain".to_owned(), vec![2usize]),
        ];
        let english_ids = vec![0usize, 1, 2];
        let lex = SwipeLexicon::new(&spellings, &english_ids);

        // Verified words must be present; unverified web-crawl noise must be excluded.
        let has_word = |target: &str| lex.words.iter().any(|w| w.text == target);
        assert!(has_word("android"));
        assert!(has_word("noodle"));
        assert!(has_word("spain"));
        assert!(has_word("swipe"));
        assert!(!has_word("abdie"));
        assert!(!has_word("localist"));

        // Construct a CTC posterior that strongly emits "noodle" vs rare OOV "noddle" with equal
        // acoustic support, and a CNN context that gives "noodle" non-zero mass while "noddle" is OOV.
        // Even if the context assigns "noodle" a small probability (e.g., 1e-4), the normalized
        // mixture must never give rare OOV "noddle" a higher LM score than "noodle".
        let mut ctc_logp = [-20.0f32; NUM_FRAMES * NUM_CTC_CLASSES];
        for t in 0..NUM_FRAMES {
            ctc_logp[t * NUM_CTC_CLASSES + BLANK_IDX] = -0.05;
        }
        // Emit n (0), o (4), o/d (8), d (12), l (16), e (20) with ties on frame 8
        let set_frame = |buf: &mut [f32; NUM_FRAMES * NUM_CTC_CLASSES], t: usize, chars: &[u8]| {
            buf[t * NUM_CTC_CLASSES + BLANK_IDX] = -3.0;
            for &ch in chars {
                buf[t * NUM_CTC_CLASSES + (ch - b'a') as usize] = -0.7;
            }
        };
        set_frame(&mut ctc_logp, 1, &[b'n']);
        set_frame(&mut ctc_logp, 5, &[b'o']);
        set_frame(&mut ctc_logp, 9, &[b'o', b'd']);
        set_frame(&mut ctc_logp, 13, &[b'd']);
        set_frame(&mut ctc_logp, 17, &[b'l']);
        set_frame(&mut ctc_logp, 21, &[b'e']);

        let mut start_logp = [-10.0f32; 26];
        // Give 'n' a shifted start_logp of -10.0 vs best -0.1 (would be pruned by old -8.5 cutoff!)
        start_logp[(b'm' - b'a') as usize] = -0.1;
        start_logp[(b'n' - b'a') as usize] = -10.0;
        let mut end_logp = [-10.0f32; 26];
        end_logp[(b'e' - b'a') as usize] = -0.1;

        let cnn_logp = vec![-0.1f32, -9.2, -2.5]; // android=0.90, noodle=1e-4, spain=0.08
        let tokens = vec!["android".to_owned(), "noodle".to_owned(), "spain".to_owned()];
        let mid_ok = vec![true, true, true];
        let cfg = SwipeDecodeConfig::default();

        let cands = lex.decode(
            &ctc_logp,
            &start_logp,
            &end_logp,
            &cfg,
            &cnn_logp,
            &tokens,
            &mid_ok,
            false,
            false,
            false,
            10,
        );
        let noodle = cands.iter().find(|c| c.word == "noodle").expect("noodle must survive shifted start");
        if let Some(noddle) = cands.iter().find(|c| c.word == "noddle") {
            assert!(
                noodle.lm_score > noddle.lm_score,
                "KBLM03 'noodle' ({}) must have higher LM score than rare OOV 'noddle' ({})",
                noodle.lm_score,
                noddle.lm_score
            );
        }
    }
}
