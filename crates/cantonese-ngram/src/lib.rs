//! Unified Cantonese handwriting, Quick input, swipe, and KBLM03 ranking engine.
pub mod anotheropencc;
pub mod code_table;
pub mod counts;
pub mod opencc;
pub mod cnn;
pub mod kblm;
mod cnn_spelling;
mod spelling_index;
mod english_channel;
pub mod touch;
pub mod swipe;
pub mod hwr;
pub mod hybrid;
#[cfg(feature = "android")]
pub mod jni_api;
#[used]
pub static DATA_PROVENANCE: [u8; 125] = *include_bytes!(concat!(env!("OUT_DIR"), "/provenance.txt"));
pub(crate) static ENGLISH_UNIFIED_BIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/english_unified.bin"));
pub mod neural;
pub mod phrases;
pub use neural::NeuralLanguageModel;
pub mod quick;
pub mod suggestion_request;
pub mod suggestions;
pub mod tokenizer;

pub(crate) fn dot(q: &[i8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mut a = vdupq_n_f32(0.);
        let mut b = vdupq_n_f32(0.);
        let n = q.len() / 8 * 8;
        for i in (0..n).step_by(8) {
            let w = vmovl_s8(vld1_s8(q.as_ptr().add(i)));
            a = vfmaq_f32(
                a,
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(w))),
                vld1q_f32(x.as_ptr().add(i)),
            );
            b = vfmaq_f32(
                b,
                vcvtq_f32_s32(vmovl_s16(vget_high_s16(w))),
                vld1q_f32(x.as_ptr().add(i + 4)),
            );
        }
        return vaddvq_f32(vaddq_f32(a, b))
            + q[n..]
                .iter()
                .zip(&x[n..])
                .map(|(&w, &v)| w as f32 * v)
                .sum::<f32>();
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        q.iter().zip(x).map(|(&w, &v)| w as f32 * v).sum()
    }
}

pub(crate) fn floats(bytes: &[u8]) -> Result<Vec<f32>, String> {
    let v: Vec<_> = bytes
        .chunks_exact(4)
        .map(|s| f32::from_le_bytes(s.try_into().unwrap()))
        .collect();
    if v.iter().any(|x| !x.is_finite()) {
        return Err("Nonfinite weights".into());
    }
    Ok(v)
}

/// Ranked token and its model score (logit or count score, not probability).
#[derive(Debug, Clone, serde::Serialize)]
pub struct TokenPrediction {
    pub token: String,
    pub token_id: Option<usize>,
    pub score: f32,
}

pub(crate) fn displayable(token: &str) -> bool {
    !token.is_empty()
        && token != "<blank>"
        && !matches!(token, "[PAD]" | "[BOS]" | "[UNK]")
        && !token.contains("##")
        && !token.starts_with("[byte:")
        && !token.chars().any(|c| c.is_control() || c.is_whitespace())
}

pub(crate) fn top_predictions(
    mut values: Vec<TokenPrediction>,
    limit: usize,
) -> Result<Vec<TokenPrediction>, String> {
    if values.iter().any(|v| !v.score.is_finite()) {
        return Err("Nonfinite prediction".into());
    }
    let compare = |a: &TokenPrediction, b: &TokenPrediction| {
        b.score.total_cmp(&a.score).then(a.token.cmp(&b.token))
    };
    let limit = limit.min(100).min(values.len());
    if limit < values.len() {
        values.select_nth_unstable_by(limit, compare);
        values.truncate(limit);
    }
    values.sort_by(compare);
    Ok(values)
}

#[cfg(test)]
mod prediction_tests {
    use super::*;

    #[test]
    fn top_k_is_sorted_bounded_and_keeps_punctuation() {
        let rows = || {
            ["b", "a", "c"]
                .into_iter()
                .map(|token| TokenPrediction {
                    token: token.into(),
                    token_id: None,
                    score: 1.,
                })
                .collect()
        };
        assert_eq!(
            top_predictions(rows(), 2)
                .unwrap()
                .iter()
                .map(|p| p.token.as_str())
                .collect::<Vec<_>>(),
            ["a", "b"]
        );
        assert!(top_predictions(rows(), 0).unwrap().is_empty());
        assert_eq!(top_predictions(rows(), 99).unwrap().len(), 3);
        for t in ["[", "<", "。", "didn't"] {
            assert!(displayable(t));
        }
        for t in ["", "<blank>", "[PAD]", "[UNK]", "[BOS]", "\n"] {
            assert!(!displayable(t));
        }
    }
}
