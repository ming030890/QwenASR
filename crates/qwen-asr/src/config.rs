//! Model configuration and automatic variant detection.

pub const SAMPLE_RATE: i32 = 16000;
pub const MEL_BINS: usize = 128;
pub const HOP_LENGTH: usize = 160;
pub const WINDOW_SIZE: usize = 400;
pub const VOCAB_SIZE: usize = 151936;

pub const MAX_ENC_LAYERS: usize = 24;
pub const MAX_DEC_LAYERS: usize = 28;

// Special token IDs
pub const TOKEN_IM_START: i32 = 151644;
pub const TOKEN_IM_END: i32 = 151645;
pub const TOKEN_ENDOFTEXT: i32 = 151643;
pub const TOKEN_AUDIO_START: i32 = 151669;
pub const TOKEN_AUDIO_END: i32 = 151670;
pub const TOKEN_AUDIO_PAD: i32 = 151676;
pub const TOKEN_ASR_TEXT: i32 = 151704;
pub const TOKEN_TIMESTAMP: i32 = 151705;
pub const TOKEN_PIPE: i32 = 91; // Confucius4-R2T2 chunk boundary delimiter '|'

// Conv2D stem constants
pub const CONV_HIDDEN: usize = 480;
pub const CONV_KERNEL: usize = 3;

#[derive(Clone)]
pub struct QwenConfig {
    // Audio encoder
    pub enc_d_model: usize,
    pub enc_layers: usize,
    pub enc_heads: usize,
    pub enc_head_dim: usize,
    pub enc_ffn_dim: usize,
    pub enc_output_dim: usize,
    pub enc_n_window: usize,
    pub enc_n_window_infer: usize,
    pub enc_chunk_size: usize,
    pub enc_conv_proj_dim: usize,

    // LLM decoder
    pub dec_hidden: usize,
    pub dec_layers: usize,
    pub dec_heads: usize,
    pub dec_kv_heads: usize,
    pub dec_head_dim: usize,
    pub dec_intermediate: usize,
    pub vocab_size: usize,
    pub dec_rms_norm_eps: f32,
    pub dec_rope_theta: f32,

    // Forced aligner fields (0 = normal ASR model)
    pub classify_num: usize,
    pub timestamp_segment_time: f32,
}

impl Default for QwenConfig {
    fn default() -> Self {
        Self {
            enc_d_model: 0,
            enc_layers: 0,
            enc_heads: 0,
            enc_head_dim: 0,
            enc_ffn_dim: 0,
            enc_output_dim: 0,
            enc_n_window: 50,
            enc_n_window_infer: 800,
            enc_chunk_size: 100,
            enc_conv_proj_dim: CONV_HIDDEN * 16,
            dec_hidden: 0,
            dec_layers: 28,
            dec_heads: 16,
            dec_kv_heads: 8,
            dec_head_dim: 128,
            dec_intermediate: 0,
            vocab_size: VOCAB_SIZE,
            dec_rms_norm_eps: 1e-6,
            dec_rope_theta: 1e6,
            classify_num: 0,
            timestamp_segment_time: 0.0,
        }
    }
}

impl QwenConfig {
    /// Returns the effective lm_head output dimension.
    pub fn lm_head_dim(&self) -> usize {
        if self.classify_num > 0 {
            self.classify_num
        } else {
            self.vocab_size
        }
    }

    /// Whether this config is for a forced aligner model.
    pub fn is_aligner(&self) -> bool {
        self.classify_num > 0
    }
}

/// Tensor shape info passed from safetensors for model detection.
pub struct DetectInfo<'a> {
    pub has_enc_layer_18: bool,
    /// Optional explicit encoder layer count detected from safetensors
    pub enc_layers_detected: Option<usize>,
    /// Optional explicit decoder layer count detected from safetensors
    pub dec_layers_detected: Option<usize>,
    /// Optional encoder d_model detected from proj1.bias shape
    pub enc_d_model_detected: Option<usize>,
    /// Optional explicit decoder FFN intermediate width (for pruned-width packed models)
    pub dec_intermediate_detected: Option<usize>,
    /// Shape of thinker.lm_head.weight (if present)
    pub lm_head_shape: Option<&'a [i64]>,
    /// Shape of thinker.model.embed_tokens.weight
    pub embed_tokens_shape: Option<&'a [i64]>,
    /// Shape of thinker.model.layers.0.mlp.gate_proj.weight
    pub gate_proj_shape: Option<&'a [i64]>,
}

impl QwenConfig {
    /// Detect model variant from safetensors tensor shapes.
    /// Handles ASR 0.6B, ASR 1.7B, pruned-depth models, and ForcedAligner 0.6B.
    pub fn detect(info: &DetectInfo) -> Self {
        let mut cfg = Self::default();

        // Determine decoder hidden size from embed_tokens shape [vocab_size, hidden_dim]
        let dec_hidden = info
            .embed_tokens_shape
            .and_then(|s| {
                if s.len() == 2 {
                    Some(s[1] as usize)
                } else {
                    None
                }
            })
            .unwrap_or(if info.has_enc_layer_18 { 2048 } else { 1024 });

        // Determine decoder intermediate from explicit metadata or gate_proj shape [intermediate, hidden]
        let dec_intermediate = info
            .dec_intermediate_detected
            .or_else(|| {
                info.gate_proj_shape.and_then(|s| {
                    if s.len() == 2 {
                        Some(s[0] as usize)
                    } else {
                        None
                    }
                })
            })
            .unwrap_or(if dec_hidden >= 2048 { 6144 } else { 3072 });

        // Encoder architecture: prefer explicit enc_d_model (handles pruned 1.7B encoders <=18L)
        let is_large_enc = info
            .enc_d_model_detected
            .map_or(info.has_enc_layer_18, |d| d >= 1024);
        if is_large_enc {
            // Large encoder (used by both 1.7B ASR and aligner 0.6B)
            cfg.enc_d_model = 1024;
            cfg.enc_layers = info.enc_layers_detected.unwrap_or(24);
            cfg.enc_heads = 16;
            cfg.enc_head_dim = 64;
            cfg.enc_ffn_dim = 4096;
        } else {
            // Small encoder (0.6B ASR)
            cfg.enc_d_model = 896;
            cfg.enc_layers = info.enc_layers_detected.unwrap_or(18);
            cfg.enc_heads = 14;
            cfg.enc_head_dim = 64;
            cfg.enc_ffn_dim = 3584;
        }
        if let Some(n_dec) = info.dec_layers_detected {
            cfg.dec_layers = n_dec;
        }

        // enc_output_dim always matches dec_hidden (proj projects encoder output to decoder space)
        cfg.enc_output_dim = dec_hidden;
        cfg.dec_hidden = dec_hidden;
        cfg.dec_intermediate = dec_intermediate;

        // Detect forced aligner: lm_head has shape [classify_num, hidden_dim]
        // where classify_num != vocab_size (typically 5000)
        if let Some(shape) = info.lm_head_shape {
            if shape.len() == 2 && (shape[0] as usize) != VOCAB_SIZE {
                cfg.classify_num = shape[0] as usize;
                cfg.timestamp_segment_time = 80.0; // 80ms per time bin
            }
        }

        cfg.enc_chunk_size = cfg.enc_n_window * 2;
        cfg
    }
}

pub const SUPPORTED_LANGUAGES: &[&str] = &[
    "Chinese",
    "English",
    "Cantonese",
    "Arabic",
    "German",
    "French",
    "Spanish",
    "Portuguese",
    "Indonesian",
    "Italian",
    "Korean",
    "Russian",
    "Thai",
    "Vietnamese",
    "Japanese",
    "Turkish",
    "Hindi",
    "Malay",
    "Dutch",
    "Swedish",
    "Danish",
    "Finnish",
    "Polish",
    "Czech",
    "Filipino",
    "Persian",
    "Greek",
    "Romanian",
    "Hungarian",
    "Macedonian",
];

pub fn normalize_language(language: &str) -> Option<String> {
    let trimmed = language.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "yue" | "cantonese" => return Some("Cantonese".to_string()),
        "zh" | "cmn" | "chinese" | "mandarin" => return Some("Chinese".to_string()),
        "en" | "english" => return Some("English".to_string()),
        "ja" | "japanese" => return Some("Japanese".to_string()),
        "ko" | "korean" => return Some("Korean".to_string()),
        _ => {}
    }
    let mut chars = trimmed.chars();
    let first = chars.next()?.to_uppercase().to_string();
    let rest: String = chars
        .map(|c| c.to_lowercase().next().unwrap_or(c))
        .collect();
    let normalized = format!("{}{}", first, rest);

    if SUPPORTED_LANGUAGES.contains(&normalized.as_str()) {
        Some(normalized)
    } else {
        None
    }
}
