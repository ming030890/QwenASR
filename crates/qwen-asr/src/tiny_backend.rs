//! ARM64-optimized TinyASR (Zapformer v10 INT4) backend for Android JNI.
//!
//! Leverages tinyasr's hand-tuned ARM64 `smmla` (i8mm) + `sdot` (dotprod) + NEON kernels
//! combined with Android big.LITTLE performance-core affinity pinning so `tinyasr::par`
//! runs on a single high-clock cluster (`one_clock()`), cutting live streaming latency.

use std::path::Path;
#[cfg(feature = "kblm")]
use std::collections::HashMap;
#[cfg(feature = "kblm")]
use std::sync::{Arc, Mutex};
use tinyasr::{Event, Models, Options, Session, Transcription, Word, DEFAULT_BEAM};

#[cfg(feature = "kblm")]
use cantonese_engine::neural::NeuralLanguageModel;

/// 5-fold OOF CV calibrated rescoring weights for KBLM05-16K (225M) on eval_359
/// (median across folds: alpha=0.32, delta_asr=0.60, beta_lm=0.30).
/// Including `delta_asr * asr_tokens` balances multi-piece English words (3-5 ASR pieces,
/// 1 LM token) against 2-char Cantonese homophones, cutting zero-shot cs100 MER by -1.34%.
#[cfg(feature = "kblm")]
const KBLM_RESCORE_ALPHA: f32 = 0.32;
#[cfg(feature = "kblm")]
const KBLM_RESCORE_DELTA_ASR: f32 = 0.60;
#[cfg(feature = "kblm")]
const KBLM_RESCORE_BETA: f32 = 0.30;
#[cfg(feature = "kblm")]
const KBLM_RESCORE_BEAM: usize = 8;

pub struct TinyAsrAndroidEngine {
    pub models: Models,
    pub lang: String,
    pub n_threads: usize,
    #[cfg(feature = "kblm")]
    lm: Option<Arc<Mutex<NeuralLanguageModel>>>,
}

impl TinyAsrAndroidEngine {
    /// Load `model.tzf` and `silero_vad.onnx` from `model_dir`.
    pub fn load(model_dir: &str, n_threads: i32) -> Option<Self> {
        let dir = Path::new(model_dir);
        let tzf_path = dir.join("model.tzf");
        let vad_path = dir.join("silero_vad.onnx");
        if !tzf_path.is_file() || !vad_path.is_file() {
            return None;
        }

        // Size the thread pool to a single highest-frequency cpufreq cluster (2..4 cores).
        // `tinyasr::par::Pool` spawns its workers lazily on first use inside the dedicated
        // ASR worker thread (which pins itself to this cluster), so we avoid pinning the
        // caller's shared Kotlin coroutine thread here.
        let cluster_cores = crate::affinity::get_single_fastest_cluster();
        let threads = if n_threads <= 1 {
            cluster_cores.len().clamp(2, 4)
        } else {
            (n_threads as usize).min(cluster_cores.len().max(1)).clamp(1, 4)
        };

        // Stream `.tzf` tensors directly from disk so the raw 44 MB file is never held
        // in RAM alongside the unpacked model.
        let mut models = Models::load_file(&tzf_path, &vad_path).ok()?;
        models.set_threads(threads);

        let lang = models
            .langs()
            .first()
            .map(|s| (*s).to_string())
            .unwrap_or_else(|| "yue".to_string());

        Some(Self {
            models,
            lang,
            n_threads: threads,
            #[cfg(feature = "kblm")]
            lm: None,
        })
    }

    /// Attach the shared keyboard neural LM (`model.cng` bytes) for final-pass N-best rescoring.
    pub fn set_language_model_bytes(&mut self, bytes: &[u8]) -> bool {
        #[cfg(feature = "kblm")]
        {
            match NeuralLanguageModel::from_bytes(bytes) {
                Ok(lm) => {
                    self.lm = Some(Arc::new(Mutex::new(lm)));
                    true
                }
                Err(_) => false,
            }
        }
        #[cfg(not(feature = "kblm"))]
        {
            let _ = bytes;
            false
        }
    }

    pub fn set_language(&mut self, language: &str) -> bool {
        let lower = language.trim().to_ascii_lowercase();
        let mapped = match lower.as_str() {
            "cantonese" | "yue" | "yue-hk" | "zh-hk" | "chinese" | "" => "yue",
            other => other,
        };
        if self.models.langs().iter().any(|&c| c.eq_ignore_ascii_case(mapped)) {
            self.lang = mapped.to_string();
        }
        true
    }

    pub fn transcribe_pcm(&self, samples: &[f32]) -> String {
        crate::affinity::pin_current_thread_to_fastest_cluster();
        #[cfg(feature = "kblm")]
        if self.lm.is_some() {
            if let Some(mut session) = self.new_session() {
                let mut committed = Vec::new();
                let mut partial = Vec::new();
                let evs = session.push(samples);
                let _ = apply_session_events(evs, &mut committed, &mut partial);
                let fin_evs = session.finish();
                return apply_session_events(fin_evs, &mut committed, &mut partial);
            }
        }
        let Ok(mut tr) = Transcription::new(&self.models, &self.lang, DEFAULT_BEAM) else {
            return String::new();
        };
        tr.push(samples);
        tr.finish();
        let mut all_words: Vec<Word> = Vec::new();
        for words in tr {
            all_words.extend(words);
        }
        join_words(&all_words)
    }

    pub fn new_session(&self) -> Option<Session<'_>> {
        crate::affinity::pin_current_thread_to_fastest_cluster();
        let mut opt = Options::default();
        opt.beam = DEFAULT_BEAM;
        let mut session = Session::new(&self.models, &self.lang, opt).ok()?;
        #[cfg(feature = "kblm")]
        if let Some(lm_arc) = &self.lm {
            let lm_clone = Arc::clone(lm_arc);
            session.set_rescorer(
                Some(Box::new(move |left_ctx: &str, cands: &[(f32, usize, String)]| {
                    rescore_nbest_with_kblm(&lm_clone, left_ctx, cands)
                })),
                KBLM_RESCORE_BEAM,
            );
        }
        Some(session)
    }
}

#[cfg(feature = "kblm")]
fn rescore_nbest_with_kblm(
    lm_arc: &Arc<Mutex<NeuralLanguageModel>>,
    left_ctx: &str,
    cands: &[(f32, usize, String)],
) -> usize {
    if cands.len() < 2 {
        return 0;
    }
    let Ok(mut lm) = lm_arc.lock() else {
        return 0;
    };
    let (nleft, _nright) = lm.context_lengths();
    let initial = lm.context(left_ctx, "");
    let mut indices: HashMap<Vec<usize>, usize> = HashMap::new();
    let mut groups: Vec<(Vec<usize>, Vec<(usize, usize, usize)>)> = Vec::new();
    let mut paths: Vec<Vec<f32>> = Vec::with_capacity(cands.len());
    let mut tok_counts: Vec<usize> = Vec::with_capacity(cands.len());

    for (ci, (_, _, text)) in cands.iter().enumerate() {
        let (tokens, _units) = lm.tokenize_with_units(text);
        let mut context = initial.clone();
        paths.push(vec![0.0; tokens.len()]);
        tok_counts.push(tokens.len());
        for (pos, &tok) in tokens.iter().enumerate() {
            if tok < 3 || !lm.supports_candidate(&context, tok) {
                if nleft > 0 {
                    context[..nleft].rotate_left(1);
                    context[nleft - 1] = tok.min(lm.vocabulary_size() - 1);
                }
                continue;
            }
            let next_idx = groups.len();
            let g = *indices.entry(context.clone()).or_insert_with(|| {
                groups.push((context.clone(), Vec::new()));
                next_idx
            });
            groups[g].1.push((ci, pos, tok));
            if nleft > 0 {
                context[..nleft].rotate_left(1);
                context[nleft - 1] = tok;
            }
        }
    }

    let mut requests = Vec::with_capacity(groups.len());
    let mut mappings = Vec::with_capacity(groups.len());
    for (ctx, targets) in groups {
        let toks: Vec<usize> = targets.iter().map(|&(_, _, t)| t).collect();
        requests.push((ctx, toks));
        mappings.push(targets);
    }
    if !requests.is_empty() {
        if let Ok(all_scores) = lm.log_probabilities_for_many(&requests) {
            for (targets, scores) in mappings.into_iter().zip(all_scores) {
                for ((ci, pos, _), s) in targets.into_iter().zip(scores) {
                    paths[ci][pos] = s;
                }
            }
        } else {
            return 0;
        }
    }

    let mut best_idx = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    for (ci, (asr_lp, asr_toks, _)) in cands.iter().enumerate() {
        let lm_lp: f32 = paths[ci].iter().sum();
        let score = *asr_lp
            + KBLM_RESCORE_ALPHA * lm_lp
            + KBLM_RESCORE_DELTA_ASR * (*asr_toks as f32)
            + KBLM_RESCORE_BETA * (tok_counts[ci] as f32);
        if score > best_score {
            best_score = score;
            best_idx = ci;
        }
    }
    best_idx
}

fn is_cjk_or_cjk_punct(c: char) -> bool {
    matches!(
        c,
        '\u{3000}'..='\u{303F}' // CJK Symbols and Punctuation (。、「」『』etc.)
        | '\u{3400}'..='\u{4DBF}' // CJK Extension A
        | '\u{4E00}'..='\u{9FFF}' // CJK Unified Ideographs
        | '\u{F900}'..='\u{FAFF}' // CJK Compatibility Ideographs
        | '\u{FF00}'..='\u{FFEF}' // Fullwidth Forms (，！？：；（）etc.)
    )
}

pub fn join_words(words: &[Word]) -> String {
    let mut out = String::new();
    for w in words {
        if !out.is_empty() && !w.join {
            let prev_cjk = out.chars().next_back().is_some_and(is_cjk_or_cjk_punct);
            let next_cjk = w.text.chars().next().is_some_and(is_cjk_or_cjk_punct);
            if !(prev_cjk && next_cjk) {
                out.push(' ');
            }
        }
        out.push_str(&w.text);
    }
    out
}

pub fn apply_session_events(
    events: Vec<Event>,
    committed: &mut Vec<Word>,
    partial: &mut Vec<Word>,
) -> String {
    for ev in events {
        match ev {
            Event::Partial { open, tail } => {
                partial.clear();
                partial.extend(open);
                partial.extend(tail);
            }
            Event::Commit(words) => {
                committed.extend(words);
                partial.clear();
            }
            Event::Replace(words) => {
                *committed = words;
                partial.clear();
            }
            Event::Eou { .. } => {}
        }
    }
    if partial.is_empty() {
        return join_words(committed);
    }
    let mut combined = Vec::with_capacity(committed.len() + partial.len());
    combined.extend_from_slice(committed);
    combined.extend_from_slice(partial);
    join_words(&combined)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(text: &str, join: bool) -> Word {
        Word {
            text: text.to_string(),
            start: 0.0,
            end: 0.1,
            join,
        }
    }

    #[test]
    fn join_words_handles_cjk_commits_and_code_switching() {
        // Two committed CJK sentences (each starts with join=false): no ASCII space between them
        let words = vec![w("好開心。", false), w("多謝你。", false)];
        assert_eq!(join_words(&words), "好開心。多謝你。");

        // Code-switching preserves spaces around English tokens
        let cs = vec![
            w("我個", false),
            w("BB", false),
            w("差唔多", false),
            w("very", false),
            w("good", false),
        ];
        assert_eq!(join_words(&cs), "我個 BB 差唔多 very good");

        // Char-unit CJK words with join=true stay joined
        let chars = vec![w("你", false), w("好", true), w("呀。", true)];
        assert_eq!(join_words(&chars), "你好呀。");
    }

    #[test]
    fn apply_session_events_preserves_partial_join_across_empty_pushes() {
        let mut committed = vec![w("佢話。", false)];
        let mut partial = Vec::new();

        let h1 = apply_session_events(
            vec![Event::Partial {
                open: vec![w("你好", false)],
                tail: vec![w("呀", true)],
            }],
            &mut committed,
            &mut partial,
        );
        assert_eq!(h1, "佢話。你好呀");

        // Empty push should keep exact same hypothesis
        let h2 = apply_session_events(vec![], &mut committed, &mut partial);
        assert_eq!(h2, "佢話。你好呀");

        // Commit clears partial and joins cleanly
        let h3 = apply_session_events(
            vec![Event::Commit(vec![w("你好呀。", false)])],
            &mut committed,
            &mut partial,
        );
        assert_eq!(h3, "佢話。你好呀。");
        assert!(partial.is_empty());
    }
}
