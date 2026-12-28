//! Audio encoder: Conv2D stem + windowed transformer + projection cascade.

use crate::config::*;
use crate::decoder::{Int8Buf, PackedInt8Buf};
use crate::kernels;
use crate::safetensors::{Dtype, MultiSafetensors};

pub struct EncLayer {
    pub wq_weight_bf16: *const u16,
    pub wq_weight_int8: Option<Int8Buf>,
    pub(crate) wq_weight_i8mm: Option<PackedInt8Buf>,
    pub wq_weight_int8_scales: Vec<f32>,
    pub wq_bias: Vec<f32>,
    pub wk_weight_bf16: *const u16,
    pub wk_weight_int8: Option<Int8Buf>,
    pub(crate) wk_weight_i8mm: Option<PackedInt8Buf>,
    pub wk_weight_int8_scales: Vec<f32>,
    pub wk_bias: Vec<f32>,
    pub wv_weight_bf16: *const u16,
    pub wv_weight_int8: Option<Int8Buf>,
    pub(crate) wv_weight_i8mm: Option<PackedInt8Buf>,
    pub wv_weight_int8_scales: Vec<f32>,
    pub wv_bias: Vec<f32>,
    pub wo_weight_bf16: *const u16,
    pub wo_weight_int8: Option<Int8Buf>,
    pub(crate) wo_weight_i8mm: Option<PackedInt8Buf>,
    pub wo_weight_int8_scales: Vec<f32>,
    pub wo_bias: Vec<f32>,
    pub attn_norm_weight: Vec<f32>,
    pub attn_norm_bias: Vec<f32>,
    pub fc1_weight_bf16: *const u16,
    pub fc1_weight_int8: Option<Int8Buf>,
    pub(crate) fc1_weight_i8mm: Option<PackedInt8Buf>,
    pub fc1_weight_int8_scales: Vec<f32>,
    pub fc1_weight_int8_group_size: usize,
    pub fc1_bias: Vec<f32>,
    pub fc2_weight_bf16: *const u16,
    pub fc2_weight_int8: Option<Int8Buf>,
    pub(crate) fc2_weight_i8mm: Option<PackedInt8Buf>,
    pub fc2_weight_int8_scales: Vec<f32>,
    pub fc2_weight_int8_group_size: usize,
    pub fc2_bias: Vec<f32>,
    pub ffn_norm_weight: Vec<f32>,
    pub ffn_norm_bias: Vec<f32>,
}

pub struct EncoderBuffers {
    pub x: Vec<f32>,
    pub x_norm: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub proj_out: Vec<f32>,
    pub ffn_mid: Vec<f32>,
    pub ffn_out: Vec<f32>,
    pub chunk_mel: Vec<f32>,
    pub c1: Vec<f32>,
    pub c2: Vec<f32>,
    pub c3: Vec<f32>,
    pub reshaped: Vec<f32>,
    pub pe: Vec<f32>,
    pub conv_cols: Vec<f32>,
    pub bf16_scratch: Vec<f32>,
    pub window_starts: Vec<i32>,
    pub cap_tokens: usize,
}

impl Default for EncoderBuffers {
    fn default() -> Self {
        Self::new()
    }
}

impl EncoderBuffers {
    pub fn new() -> Self {
        EncoderBuffers {
            x: Vec::new(),
            x_norm: Vec::new(),
            q: Vec::new(),
            k: Vec::new(),
            v: Vec::new(),
            attn_out: Vec::new(),
            proj_out: Vec::new(),
            ffn_mid: Vec::new(),
            ffn_out: Vec::new(),
            chunk_mel: Vec::new(),
            c1: Vec::new(),
            c2: Vec::new(),
            c3: Vec::new(),
            reshaped: Vec::new(),
            pe: Vec::new(),
            conv_cols: Vec::new(),
            bf16_scratch: Vec::new(),
            window_starts: Vec::new(),
            cap_tokens: 0,
        }
    }

    pub fn ensure(&mut self, total_tokens: usize, d_model: usize, ffn_dim: usize) {
        if total_tokens <= self.cap_tokens {
            return;
        }
        let mut new_cap = if self.cap_tokens > 0 {
            self.cap_tokens
        } else {
            256
        };
        while new_cap < total_tokens {
            new_cap *= 2;
        }
        self.x.resize(new_cap * d_model, 0.0);
        self.x_norm.resize(new_cap * d_model, 0.0);
        self.q.resize(new_cap * d_model, 0.0);
        self.k.resize(new_cap * d_model, 0.0);
        self.v.resize(new_cap * d_model, 0.0);
        self.attn_out.resize(new_cap * d_model, 0.0);
        self.proj_out.resize(new_cap * d_model, 0.0);
        self.ffn_mid.resize(new_cap * ffn_dim, 0.0);
        self.ffn_out.resize(new_cap * d_model, 0.0);
        let max_weight = (ffn_dim * d_model).max(d_model * d_model);
        self.bf16_scratch.resize(max_weight, 0.0);
        self.cap_tokens = new_cap;
    }

    pub fn ensure_stem(&mut self, chunk_w: usize, d_model: usize) {
        let h1 = (128 + 2 - 3) / 2 + 1;
        let w1 = (chunk_w + 2 - 3) / 2 + 1;
        let h2 = (h1 + 2 - 3) / 2 + 1;
        let w2 = (w1 + 2 - 3) / 2 + 1;
        let h3 = (h2 + 2 - 3) / 2 + 1;
        let w3 = (w2 + 2 - 3) / 2 + 1;
        let conv_proj_dim = CONV_HIDDEN * h3;

        self.chunk_mel.resize(128 * chunk_w, 0.0);
        self.c1.resize(CONV_HIDDEN * h1 * w1, 0.0);
        self.c2.resize(CONV_HIDDEN * h2 * w2, 0.0);
        self.c3.resize(CONV_HIDDEN * h3 * w3, 0.0);
        self.reshaped.resize(w3 * conv_proj_dim, 0.0);
        self.pe.resize(w3 * d_model, 0.0);
        self.bf16_scratch
            .resize(self.bf16_scratch.len().max(conv_proj_dim * d_model), 0.0);
    }
}

pub struct Encoder {
    pub conv1_weight: Vec<f32>,
    pub conv1_bias: Vec<f32>,
    pub conv2_weight: Vec<f32>,
    pub conv2_bias: Vec<f32>,
    pub conv3_weight: Vec<f32>,
    pub conv3_bias: Vec<f32>,
    pub conv_out_weight_bf16: *const u16,
    pub(crate) conv_out_weight_i8mm: Option<PackedInt8Buf>,
    pub layers: Vec<EncLayer>,
    pub ln_post_weight: Vec<f32>,
    pub ln_post_bias: Vec<f32>,
    pub proj1_weight_bf16: *const u16,
    pub(crate) proj1_weight_i8mm: Option<PackedInt8Buf>,
    pub proj1_bias: Vec<f32>,
    pub proj2_weight_bf16: *const u16,
    pub(crate) proj2_weight_i8mm: Option<PackedInt8Buf>,
    pub proj2_bias: Vec<f32>,
}

const ENC_PREFIX: &str = "thinker.audio_tower.";

fn load_f32(ms: &MultiSafetensors, name: &str) -> Option<Vec<f32>> {
    let result = ms.get_f32(name);
    if result.is_none() {
        eprintln!("encoder: weight not found: {}", name);
    }
    result
}

fn load_bf16_direct(ms: &MultiSafetensors, name: &str) -> Option<*const u16> {
    let (si, t) = ms.find(name).or_else(|| {
        eprintln!("encoder: weight not found: {}", name);
        None
    })?;
    ms.shards[si].get_bf16_direct(t)
}

type LoadedEncoderWeight = (
    *const u16,
    Option<Int8Buf>,
    Option<PackedInt8Buf>,
    Vec<f32>,
    usize,
);

fn load_bf16_or_int8(
    ms: &MultiSafetensors,
    name: &str,
    out_dim: usize,
    in_dim: usize,
) -> Option<LoadedEncoderWeight> {
    match ms.get_dtype(name) {
        Some(Dtype::BF16) => Some((load_bf16_direct(ms, name)?, None, None, Vec::new(), 0)),
        Some(Dtype::I8) => {
            let (ptr, len) = ms.get_i8_ptr(name)?;
            if len != out_dim * in_dim {
                eprintln!(
                    "encoder: invalid INT8 weight length for {}: got {}, expected {}",
                    name,
                    len,
                    out_dim * in_dim
                );
                return None;
            }
            let scales = load_f32(ms, &format!("{}_int8_scale", name))?;
            if scales.len() % out_dim != 0 {
                eprintln!(
                    "encoder: invalid INT8 scale length for {}: got {}, expected a multiple of {}",
                    name,
                    scales.len(),
                    out_dim
                );
                return None;
            }
            let groups_per_row = scales.len() / out_dim;
            if groups_per_row == 0 || !in_dim.is_multiple_of(groups_per_row) {
                eprintln!(
                    "encoder: invalid INT8 group count for {}: {} groups for input dim {}",
                    name, groups_per_row, in_dim
                );
                return None;
            }
            Some((
                std::ptr::null(),
                Some(Int8Buf::from_mmap(ptr, len)),
                None,
                scales,
                in_dim / groups_per_row,
            ))
        }
        Some(dtype) => {
            eprintln!(
                "encoder: unsupported weight dtype for {}: {:?}",
                name, dtype
            );
            None
        }
        None => {
            #[cfg(feature = "kleidiai")]
            {
                const FORMATS: [kernels::KleidiAiFormat; 7] = [
                    kernels::KleidiAiFormat::Int4Cx,
                    kernels::KleidiAiFormat::Int4C32Bl128Nr4,
                    kernels::KleidiAiFormat::Int4C32Bl64Nr4,
                    kernels::KleidiAiFormat::Int4C32Bl128,
                    kernels::KleidiAiFormat::Int4C32Bl64,
                    kernels::KleidiAiFormat::Int4C32Bl32,
                    kernels::KleidiAiFormat::Int8I8mm,
                ];
                for fmt in FORMATS {
                    let packed_name = format!("{name}{}", fmt.suffix());
                    if let Some((ptr, len)) = ms.get_i8_ptr(&packed_name) {
                        let expected = kernels::kleidiai_packed_rhs_size_for(fmt, in_dim, out_dim);
                        if len != expected {
                            eprintln!(
                                "encoder: invalid packed matrix {packed_name}: got {len}, expected {expected}"
                            );
                            return None;
                        }
                        return Some((
                            std::ptr::null(),
                            None,
                            Some(PackedInt8Buf::from_mmap_with_format(ptr, len, fmt)),
                            Vec::new(),
                            0,
                        ));
                    }
                }
            }
            eprintln!("encoder: weight not found: {name}");
            None
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn linear_int8_f32_scratch(
    y: &mut [f32],
    x: &[f32],
    weights: &[i8],
    scales: &[f32],
    bias: &[f32],
    seq_len: usize,
    in_dim: usize,
    out_dim: usize,
    scratch: &mut [f32],
    tile_rows: usize,
    group_size: usize,
    accumulate: bool,
) {
    if accumulate {
        for row in y.chunks_exact_mut(out_dim).take(seq_len) {
            for (value, bias) in row.iter_mut().zip(bias) {
                *value += bias;
            }
        }
    }

    let tile_rows = tile_rows.max(1).min(out_dim);
    for out_start in (0..out_dim).step_by(tile_rows) {
        let rows = tile_rows.min(out_dim - out_start);
        let n = rows * in_dim;
        let weight_start = out_start * in_dim;
        let dequantized = &mut scratch[..n];
        for row in 0..rows {
            let source_start = weight_start + row * in_dim;
            let target_start = row * in_dim;
            let groups_per_row = in_dim / group_size;
            let scale_start = (out_start + row) * groups_per_row;
            for group in 0..groups_per_row {
                let scale = scales[scale_start + group];
                let group_start = group * group_size;
                for offset in 0..group_size {
                    let col = group_start + offset;
                    dequantized[target_start + col] = (weights[source_start + col] as f32) * scale;
                }
            }
        }
        if accumulate {
            kernels::linear_accumulate_output_tile(
                y,
                x,
                dequantized,
                seq_len,
                in_dim,
                out_dim,
                out_start,
                rows,
            );
        } else {
            kernels::linear_nobias_output_tile(
                y,
                x,
                dequantized,
                seq_len,
                in_dim,
                out_dim,
                out_start,
                rows,
            );
        }
    }

    if !accumulate {
        for row in y.chunks_exact_mut(out_dim).take(seq_len) {
            for (value, bias) in row.iter_mut().zip(bias) {
                *value += bias;
            }
        }
    }
}

fn linear_i8mm(
    y: &mut [f32],
    x: &[f32],
    packed: &Option<PackedInt8Buf>,
    seq_len: usize,
    in_dim: usize,
    out_dim: usize,
) -> bool {
    #[cfg(feature = "kleidiai")]
    if let Some(packed) = packed {
        kernels::linear_nobias_kleidiai_packed(
            packed.format,
            y,
            x,
            packed.as_ref(),
            seq_len,
            in_dim,
            out_dim,
        );
        return true;
    }
    #[cfg(not(feature = "kleidiai"))]
    let _ = (y, x, packed, seq_len, in_dim, out_dim);
    false
}

impl Encoder {
    pub fn load(ms: &MultiSafetensors, cfg: &QwenConfig) -> Option<Self> {
        let p = ENC_PREFIX;

        let conv1_weight = load_f32(ms, &format!("{}conv2d1.weight", p))?;
        let conv1_bias = load_f32(ms, &format!("{}conv2d1.bias", p))?;
        let conv2_weight = load_f32(ms, &format!("{}conv2d2.weight", p))?;
        let conv2_bias = load_f32(ms, &format!("{}conv2d2.bias", p))?;
        let conv3_weight = load_f32(ms, &format!("{}conv2d3.weight", p))?;
        let conv3_bias = load_f32(ms, &format!("{}conv2d3.bias", p))?;
        let (conv_out_weight_bf16, _, conv_out_weight_i8mm, _, _) =
            load_bf16_or_int8(ms, &format!("{}conv_out.weight", p), cfg.enc_d_model, 7680)?;

        let mut layers = Vec::new();
        for i in 0..cfg.enc_layers {
            let lp = format!("{}layers.{}", p, i);
            let wq_name = format!("{}.self_attn.q_proj.weight", lp);
            let (wq_weight_bf16, wq_weight_int8, wq_weight_i8mm, wq_weight_int8_scales, _) =
                load_bf16_or_int8(ms, &wq_name, cfg.enc_d_model, cfg.enc_d_model)?;
            let wk_name = format!("{}.self_attn.k_proj.weight", lp);
            let (wk_weight_bf16, wk_weight_int8, wk_weight_i8mm, wk_weight_int8_scales, _) =
                load_bf16_or_int8(ms, &wk_name, cfg.enc_d_model, cfg.enc_d_model)?;
            let wv_name = format!("{}.self_attn.v_proj.weight", lp);
            let (wv_weight_bf16, wv_weight_int8, wv_weight_i8mm, wv_weight_int8_scales, _) =
                load_bf16_or_int8(ms, &wv_name, cfg.enc_d_model, cfg.enc_d_model)?;
            let wo_name = format!("{}.self_attn.out_proj.weight", lp);
            let (wo_weight_bf16, wo_weight_int8, wo_weight_i8mm, wo_weight_int8_scales, _) =
                load_bf16_or_int8(ms, &wo_name, cfg.enc_d_model, cfg.enc_d_model)?;
            let fc1_name = format!("{}.fc1.weight", lp);
            let (
                fc1_weight_bf16,
                fc1_weight_int8,
                fc1_weight_i8mm,
                fc1_weight_int8_scales,
                fc1_weight_int8_group_size,
            ) = load_bf16_or_int8(ms, &fc1_name, cfg.enc_ffn_dim, cfg.enc_d_model)?;
            let fc2_name = format!("{}.fc2.weight", lp);
            let (
                fc2_weight_bf16,
                fc2_weight_int8,
                fc2_weight_i8mm,
                fc2_weight_int8_scales,
                fc2_weight_int8_group_size,
            ) = load_bf16_or_int8(ms, &fc2_name, cfg.enc_d_model, cfg.enc_ffn_dim)?;

            let layer = EncLayer {
                wq_weight_bf16,
                wq_weight_int8,
                wq_weight_i8mm,
                wq_weight_int8_scales,
                wq_bias: load_f32(ms, &format!("{}.self_attn.q_proj.bias", lp))?,
                wk_weight_bf16,
                wk_weight_int8,
                wk_weight_i8mm,
                wk_weight_int8_scales,
                wk_bias: load_f32(ms, &format!("{}.self_attn.k_proj.bias", lp))?,
                wv_weight_bf16,
                wv_weight_int8,
                wv_weight_i8mm,
                wv_weight_int8_scales,
                wv_bias: load_f32(ms, &format!("{}.self_attn.v_proj.bias", lp))?,
                wo_weight_bf16,
                wo_weight_int8,
                wo_weight_i8mm,
                wo_weight_int8_scales,
                wo_bias: load_f32(ms, &format!("{}.self_attn.out_proj.bias", lp))?,
                attn_norm_weight: load_f32(ms, &format!("{}.self_attn_layer_norm.weight", lp))?,
                attn_norm_bias: load_f32(ms, &format!("{}.self_attn_layer_norm.bias", lp))?,
                fc1_weight_bf16,
                fc1_weight_int8,
                fc1_weight_i8mm,
                fc1_weight_int8_scales,
                fc1_weight_int8_group_size,
                fc1_bias: load_f32(ms, &format!("{}.fc1.bias", lp))?,
                fc2_weight_bf16,
                fc2_weight_int8,
                fc2_weight_i8mm,
                fc2_weight_int8_scales,
                fc2_weight_int8_group_size,
                fc2_bias: load_f32(ms, &format!("{}.fc2.bias", lp))?,
                ffn_norm_weight: load_f32(ms, &format!("{}.final_layer_norm.weight", lp))?,
                ffn_norm_bias: load_f32(ms, &format!("{}.final_layer_norm.bias", lp))?,
            };
            layers.push(layer);
        }

        let ln_post_weight = load_f32(ms, &format!("{}ln_post.weight", p))?;
        let ln_post_bias = load_f32(ms, &format!("{}ln_post.bias", p))?;
        let (proj1_weight_bf16, _, proj1_weight_i8mm, _, _) = load_bf16_or_int8(
            ms,
            &format!("{}proj1.weight", p),
            cfg.enc_d_model,
            cfg.enc_d_model,
        )?;
        let proj1_bias = load_f32(ms, &format!("{}proj1.bias", p))?;
        let (proj2_weight_bf16, _, proj2_weight_i8mm, _, _) = load_bf16_or_int8(
            ms,
            &format!("{}proj2.weight", p),
            cfg.enc_output_dim,
            cfg.enc_d_model,
        )?;
        let proj2_bias = load_f32(ms, &format!("{}proj2.bias", p))?;

        Some(Encoder {
            conv1_weight,
            conv1_bias,
            conv2_weight,
            conv2_bias,
            conv3_weight,
            conv3_bias,
            conv_out_weight_bf16,
            conv_out_weight_i8mm,
            layers,
            ln_post_weight,
            ln_post_bias,
            proj1_weight_bf16,
            proj1_weight_i8mm,
            proj1_bias,
            proj2_weight_bf16,
            proj2_weight_i8mm,
            proj2_bias,
        })
    }

    /// Run encoder forward pass on mel spectrogram.
    /// mel: [128, mel_frames], returns [total_tokens, output_dim].
    pub fn forward(
        &self,
        cfg: &QwenConfig,
        mel: &[f32],
        mel_frames: usize,
        enc_bufs: Option<&mut EncoderBuffers>,
    ) -> Option<(Vec<f32>, usize)> {
        let d_model = cfg.enc_d_model;
        let n_heads = cfg.enc_heads;
        let head_dim = cfg.enc_head_dim;
        let ffn_dim = cfg.enc_ffn_dim;
        let output_dim = cfg.enc_output_dim;
        let chunk_size = cfg.enc_chunk_size;
        let n_window_infer = cfg.enc_n_window_infer;
        let int8_tile_rows = std::env::var("QWEN_ENCODER_INT8_TILE_ROWS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|&value| value > 0)
            .unwrap_or(256);

        // Determine tokens per full chunk
        let tokens_per_chunk = {
            let w = chunk_size;
            let w1 = (w + 2 - 3) / 2 + 1;
            let w2 = (w1 + 2 - 3) / 2 + 1;
            (w2 + 2 - 3) / 2 + 1
        };

        let n_chunks = mel_frames.div_ceil(chunk_size);

        // Pre-calculate total tokens
        let mut total_tokens = 0;
        let mut chunk_sizes = Vec::new();
        for c in 0..n_chunks {
            let start = c * chunk_size;
            let end = (start + chunk_size).min(mel_frames);
            let chunk_w = end - start;
            let w1 = (chunk_w + 2 - 3) / 2 + 1;
            let w2 = (w1 + 2 - 3) / 2 + 1;
            let w3 = (w2 + 2 - 3) / 2 + 1;
            total_tokens += w3;
            chunk_sizes.push((start, end, w3));
        }

        // Transformer + stem scratch buffers (reusable or fresh)
        let mut _owned_bufs;
        let bufs: &mut EncoderBuffers = match enc_bufs {
            Some(b) => {
                b.ensure(total_tokens, d_model, ffn_dim);
                b
            }
            None => {
                _owned_bufs = EncoderBuffers::new();
                _owned_bufs.ensure(total_tokens, d_model, ffn_dim);
                &mut _owned_bufs
            }
        };

        // Main sequence buffer: [total_tokens, d_model]
        let td = total_tokens * d_model;
        let mut token_offset = 0;

        // E2: stem operations do not use bf16_scratch. Keep the conversion
        // there across chunks; later transformer operations may overwrite it.
        let reuse_conv_projection = self.conv_out_weight_i8mm.is_none()
            && std::env::var("QWEN_EXPERIMENT_CONV_REUSE").as_deref() != Ok("0");
        if reuse_conv_projection && !chunk_sizes.is_empty() {
            bufs.ensure_stem(chunk_size.min(mel_frames), d_model);
            let n = 7680 * d_model;
            let weights = unsafe { std::slice::from_raw_parts(self.conv_out_weight_bf16, n) };
            kernels::bf16_to_f32_buf(&mut bufs.bf16_scratch[..n], weights);
        }

        // Process each chunk through Conv2D + reshape + project + sinusoidal PE
        for &(start, end, w3) in &chunk_sizes {
            let chunk_w = end - start;
            bufs.ensure_stem(chunk_w, d_model);

            // Extract chunk mel: [128, chunk_w]
            let chunk_mel = &mut bufs.chunk_mel[..128 * chunk_w];
            for m in 0..128 {
                chunk_mel[m * chunk_w..(m + 1) * chunk_w]
                    .copy_from_slice(&mel[m * mel_frames + start..m * mel_frames + end]);
            }

            // Conv2D layer 1: [1, 128, chunk_w] -> [480, h1, w1]
            let h1 = (128 + 2 - 3) / 2 + 1; // 64
            let w1 = (chunk_w + 2 - 3) / 2 + 1;
            let c1 = &mut bufs.c1[..CONV_HIDDEN * h1 * w1];
            kernels::conv2d_with_cols(
                c1,
                chunk_mel,
                &self.conv1_weight,
                Some(&self.conv1_bias),
                &mut bufs.conv_cols,
                1,
                CONV_HIDDEN,
                128,
                chunk_w,
                3,
                3,
                2,
                1,
            );
            kernels::gelu(c1, CONV_HIDDEN * h1 * w1);

            // Conv2D layer 2: [480, h1, w1] -> [480, h2, w2]
            let h2 = (h1 + 2 - 3) / 2 + 1; // 32
            let w2 = (w1 + 2 - 3) / 2 + 1;
            let c2 = &mut bufs.c2[..CONV_HIDDEN * h2 * w2];
            kernels::conv2d_with_cols(
                c2,
                c1,
                &self.conv2_weight,
                Some(&self.conv2_bias),
                &mut bufs.conv_cols,
                CONV_HIDDEN,
                CONV_HIDDEN,
                h1,
                w1,
                3,
                3,
                2,
                1,
            );
            kernels::gelu(c2, CONV_HIDDEN * h2 * w2);

            // Conv2D layer 3: [480, h2, w2] -> [480, h3, w3]
            let h3 = (h2 + 2 - 3) / 2 + 1; // 16
            let _w3_calc = (w2 + 2 - 3) / 2 + 1;
            debug_assert_eq!(_w3_calc, w3);
            let c3 = &mut bufs.c3[..CONV_HIDDEN * h3 * w3];
            kernels::conv2d_with_cols(
                c3,
                c2,
                &self.conv3_weight,
                Some(&self.conv3_bias),
                &mut bufs.conv_cols,
                CONV_HIDDEN,
                CONV_HIDDEN,
                h2,
                w2,
                3,
                3,
                2,
                1,
            );
            kernels::gelu(c3, CONV_HIDDEN * h3 * w3);

            // Reshape [480, h3, w3] -> [w3, 480*h3]
            // Loop order: ch → f → t for sequential reads from c3
            let conv_proj_dim = CONV_HIDDEN * h3;
            let reshaped = &mut bufs.reshaped[..w3 * conv_proj_dim];
            for ch in 0..CONV_HIDDEN {
                for f in 0..h3 {
                    let src_off = ch * h3 * w3 + f * w3;
                    let dst_col = ch * h3 + f;
                    for t in 0..w3 {
                        reshaped[t * conv_proj_dim + dst_col] = c3[src_off + t];
                    }
                }
            }

            // Project: [w3, 7680] -> [w3, d_model]
            let projected = &mut bufs.x[token_offset * d_model..(token_offset + w3) * d_model];
            if linear_i8mm(
                projected,
                reshaped,
                &self.conv_out_weight_i8mm,
                w3,
                conv_proj_dim,
                d_model,
            ) {
            } else if reuse_conv_projection && w3 > 1 {
                kernels::linear_nobias(
                    projected,
                    reshaped,
                    &bufs.bf16_scratch[..conv_proj_dim * d_model],
                    w3,
                    conv_proj_dim,
                    d_model,
                );
            } else {
                unsafe {
                    kernels::linear_nobias_bf16_scratch(
                        projected,
                        reshaped,
                        self.conv_out_weight_bf16,
                        w3,
                        conv_proj_dim,
                        d_model,
                        &mut bufs.bf16_scratch,
                    );
                }
            }

            // Add per-chunk sinusoidal PE
            let pe = &mut bufs.pe[..w3 * d_model];
            kernels::sinusoidal_pe(pe, w3, d_model);
            kernels::add_inplace(projected, pe, w3 * d_model);

            token_offset += w3;
        }

        // Build attention window boundaries
        let window_token_size = tokens_per_chunk * (n_window_infer / chunk_size);
        let n_windows = total_tokens.div_ceil(window_token_size);
        bufs.window_starts.resize(n_windows + 1, 0);
        let window_starts = &mut bufs.window_starts[..n_windows + 1];
        for (w, ws) in window_starts.iter_mut().enumerate().take(n_windows) {
            *ws = (w * window_token_size) as i32;
        }
        window_starts[n_windows] = total_tokens as i32;

        let scale = 1.0 / (head_dim as f32).sqrt();
        let tf = total_tokens * ffn_dim;

        let skip_mask = {
            static MASK: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
            *MASK.get_or_init(|| {
                let mut m = 0u64;
                if let Ok(val) = std::env::var("QWEN_SKIP_ENC_LAYERS") {
                    for part in val.split(',') {
                        if let Ok(idx) = part.trim().parse::<u32>() {
                            if idx < 64 {
                                m |= 1u64 << idx;
                            }
                        }
                    }
                }
                m
            })
        };
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if (skip_mask & (1u64 << layer_idx)) != 0 {
                continue;
            }
            // Self-attention
            kernels::layer_norm(
                &mut bufs.x_norm[..td],
                &bufs.x[..td],
                &layer.attn_norm_weight,
                &layer.attn_norm_bias,
                total_tokens,
                d_model,
                1e-5,
            );

            if linear_i8mm(
                &mut bufs.q[..td],
                &bufs.x_norm[..td],
                &layer.wq_weight_i8mm,
                total_tokens,
                d_model,
                d_model,
            ) {
            } else if let Some(ref weights) = layer.wq_weight_int8 {
                linear_int8_f32_scratch(
                    &mut bufs.q[..td],
                    &bufs.x_norm[..td],
                    weights,
                    &layer.wq_weight_int8_scales,
                    &layer.wq_bias,
                    total_tokens,
                    d_model,
                    d_model,
                    &mut bufs.bf16_scratch,
                    int8_tile_rows,
                    d_model,
                    false,
                );
            } else {
                unsafe {
                    kernels::linear_bf16_scratch(
                        &mut bufs.q[..td],
                        &bufs.x_norm[..td],
                        layer.wq_weight_bf16,
                        Some(&layer.wq_bias),
                        total_tokens,
                        d_model,
                        d_model,
                        &mut bufs.bf16_scratch,
                    );
                }
            }
            if linear_i8mm(
                &mut bufs.k[..td],
                &bufs.x_norm[..td],
                &layer.wk_weight_i8mm,
                total_tokens,
                d_model,
                d_model,
            ) {
            } else if let Some(ref weights) = layer.wk_weight_int8 {
                linear_int8_f32_scratch(
                    &mut bufs.k[..td],
                    &bufs.x_norm[..td],
                    weights,
                    &layer.wk_weight_int8_scales,
                    &layer.wk_bias,
                    total_tokens,
                    d_model,
                    d_model,
                    &mut bufs.bf16_scratch,
                    int8_tile_rows,
                    d_model,
                    false,
                );
            } else {
                unsafe {
                    kernels::linear_bf16_scratch(
                        &mut bufs.k[..td],
                        &bufs.x_norm[..td],
                        layer.wk_weight_bf16,
                        Some(&layer.wk_bias),
                        total_tokens,
                        d_model,
                        d_model,
                        &mut bufs.bf16_scratch,
                    );
                }
            }
            if linear_i8mm(
                &mut bufs.v[..td],
                &bufs.x_norm[..td],
                &layer.wv_weight_i8mm,
                total_tokens,
                d_model,
                d_model,
            ) {
            } else if let Some(ref weights) = layer.wv_weight_int8 {
                linear_int8_f32_scratch(
                    &mut bufs.v[..td],
                    &bufs.x_norm[..td],
                    weights,
                    &layer.wv_weight_int8_scales,
                    &layer.wv_bias,
                    total_tokens,
                    d_model,
                    d_model,
                    &mut bufs.bf16_scratch,
                    int8_tile_rows,
                    d_model,
                    false,
                );
            } else {
                unsafe {
                    kernels::linear_bf16_scratch(
                        &mut bufs.v[..td],
                        &bufs.x_norm[..td],
                        layer.wv_weight_bf16,
                        Some(&layer.wv_bias),
                        total_tokens,
                        d_model,
                        d_model,
                        &mut bufs.bf16_scratch,
                    );
                }
            }

            kernels::bidirectional_attention(
                &mut bufs.attn_out[..td],
                &bufs.q[..td],
                &bufs.k[..td],
                &bufs.v[..td],
                total_tokens,
                n_heads,
                head_dim,
                scale,
                window_starts,
                n_windows,
            );

            // Fused: x += wo_bias + attn_out @ wo_weight.T
            if linear_i8mm(
                &mut bufs.proj_out[..td],
                &bufs.attn_out[..td],
                &layer.wo_weight_i8mm,
                total_tokens,
                d_model,
                d_model,
            ) {
                kernels::add_inplace(&mut bufs.x[..td], &bufs.proj_out[..td], td);
            } else if let Some(ref weights) = layer.wo_weight_int8 {
                linear_int8_f32_scratch(
                    &mut bufs.x[..td],
                    &bufs.attn_out[..td],
                    weights,
                    &layer.wo_weight_int8_scales,
                    &layer.wo_bias,
                    total_tokens,
                    d_model,
                    d_model,
                    &mut bufs.bf16_scratch,
                    int8_tile_rows,
                    d_model,
                    true,
                );
            } else {
                unsafe {
                    kernels::linear_accumulate_bf16_scratch(
                        &mut bufs.x[..td],
                        &bufs.attn_out[..td],
                        layer.wo_weight_bf16,
                        Some(&layer.wo_bias),
                        total_tokens,
                        d_model,
                        d_model,
                        &mut bufs.bf16_scratch,
                    );
                }
            }

            // FFN
            kernels::layer_norm(
                &mut bufs.x_norm[..td],
                &bufs.x[..td],
                &layer.ffn_norm_weight,
                &layer.ffn_norm_bias,
                total_tokens,
                d_model,
                1e-5,
            );

            if linear_i8mm(
                &mut bufs.ffn_mid[..tf],
                &bufs.x_norm[..td],
                &layer.fc1_weight_i8mm,
                total_tokens,
                d_model,
                ffn_dim,
            ) {
            } else if let Some(ref weights) = layer.fc1_weight_int8 {
                linear_int8_f32_scratch(
                    &mut bufs.ffn_mid[..tf],
                    &bufs.x_norm[..td],
                    weights,
                    &layer.fc1_weight_int8_scales,
                    &layer.fc1_bias,
                    total_tokens,
                    d_model,
                    ffn_dim,
                    &mut bufs.bf16_scratch,
                    int8_tile_rows,
                    layer.fc1_weight_int8_group_size,
                    false,
                );
            } else {
                unsafe {
                    kernels::linear_bf16_scratch(
                        &mut bufs.ffn_mid[..tf],
                        &bufs.x_norm[..td],
                        layer.fc1_weight_bf16,
                        Some(&layer.fc1_bias),
                        total_tokens,
                        d_model,
                        ffn_dim,
                        &mut bufs.bf16_scratch,
                    );
                }
            }
            kernels::gelu(&mut bufs.ffn_mid[..tf], tf);
            // Fused: x += fc2_bias + ffn_mid @ fc2_weight.T
            if linear_i8mm(
                &mut bufs.ffn_out[..td],
                &bufs.ffn_mid[..tf],
                &layer.fc2_weight_i8mm,
                total_tokens,
                ffn_dim,
                d_model,
            ) {
                kernels::add_inplace(&mut bufs.x[..td], &bufs.ffn_out[..td], td);
            } else if let Some(ref weights) = layer.fc2_weight_int8 {
                linear_int8_f32_scratch(
                    &mut bufs.x[..td],
                    &bufs.ffn_mid[..tf],
                    weights,
                    &layer.fc2_weight_int8_scales,
                    &layer.fc2_bias,
                    total_tokens,
                    ffn_dim,
                    d_model,
                    &mut bufs.bf16_scratch,
                    int8_tile_rows,
                    layer.fc2_weight_int8_group_size,
                    true,
                );
            } else {
                unsafe {
                    kernels::linear_accumulate_bf16_scratch(
                        &mut bufs.x[..td],
                        &bufs.ffn_mid[..tf],
                        layer.fc2_weight_bf16,
                        Some(&layer.fc2_bias),
                        total_tokens,
                        ffn_dim,
                        d_model,
                        &mut bufs.bf16_scratch,
                    );
                }
            }
        }

        // Final LayerNorm: use x_norm as temp, then swap into x
        kernels::layer_norm(
            &mut bufs.x_norm[..td],
            &bufs.x[..td],
            &self.ln_post_weight,
            &self.ln_post_bias,
            total_tokens,
            d_model,
            1e-5,
        );
        bufs.x[..td].copy_from_slice(&bufs.x_norm[..td]);

        // Projection: proj1 (GELU) -> proj2 (reuse scratch buffers)
        if linear_i8mm(
            &mut bufs.q[..td],
            &bufs.x[..td],
            &self.proj1_weight_i8mm,
            total_tokens,
            d_model,
            d_model,
        ) {
        } else {
            unsafe {
                kernels::linear_bf16_scratch(
                    &mut bufs.q[..td],
                    &bufs.x[..td],
                    self.proj1_weight_bf16,
                    Some(&self.proj1_bias),
                    total_tokens,
                    d_model,
                    d_model,
                    &mut bufs.bf16_scratch,
                );
            }
        }
        kernels::gelu(&mut bufs.q[..td], td);

        let mut enc_output = vec![0.0f32; total_tokens * output_dim];
        if linear_i8mm(
            &mut enc_output,
            &bufs.q[..td],
            &self.proj2_weight_i8mm,
            total_tokens,
            d_model,
            output_dim,
        ) {
        } else {
            unsafe {
                kernels::linear_bf16_scratch(
                    &mut enc_output,
                    &bufs.q[..td],
                    self.proj2_weight_bf16,
                    Some(&self.proj2_bias),
                    total_tokens,
                    d_model,
                    output_dim,
                    &mut bufs.bf16_scratch,
                );
            }
        }

        Some((enc_output, total_tokens))
    }
}
