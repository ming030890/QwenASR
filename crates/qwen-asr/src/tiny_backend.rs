//! ARM64-optimized TinyASR (Zapformer v10 INT4) backend for Android JNI.
//!
//! Leverages tinyasr's hand-tuned ARM64 `smmla` (i8mm) + `sdot` (dotprod) + NEON kernels
//! combined with Android big.LITTLE performance-core affinity pinning so `tinyasr::par`
//! runs on a single high-clock cluster (`one_clock()`), cutting live streaming latency.

use std::path::Path;
use tinyasr::{Event, Models, Options, Session, Transcription, Word, DEFAULT_BEAM};

pub struct TinyAsrAndroidEngine {
    pub models: Models,
    pub lang: String,
    pub n_threads: usize,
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

        // Pin calling thread to a single highest-frequency cpufreq cluster BEFORE tinyasr's
        // thread pool starts, so worker threads inherit single-cluster affinity and activate
        // cpufreq-aware `one_clock()` adaptive spinning (14-17% fewer cycles on Android ARM64).
        crate::affinity::pin_current_thread_to_fastest_cluster();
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
        })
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
        Session::new(&self.models, &self.lang, opt).ok()
    }
}

pub fn join_words(words: &[Word]) -> String {
    let mut out = String::new();
    for w in words {
        if !out.is_empty() && !w.join {
            out.push(' ');
        }
        out.push_str(&w.text);
    }
    out
}

pub fn apply_session_events(
    events: Vec<Event>,
    committed: &mut Vec<Word>,
    partial: &mut String,
) -> String {
    let mut partial_words: Vec<Word> = Vec::new();
    let mut has_partial_update = false;
    for ev in events {
        match ev {
            Event::Partial { open, tail } => {
                partial_words.clear();
                partial_words.extend(open);
                partial_words.extend(tail);
                has_partial_update = true;
            }
            Event::Commit(words) => {
                committed.extend(words);
                partial_words.clear();
                partial.clear();
                has_partial_update = false;
            }
            Event::Replace(words) => {
                *committed = words;
                partial_words.clear();
                partial.clear();
                has_partial_update = false;
            }
            Event::Eou { .. } => {}
        }
    }
    if has_partial_update {
        *partial = join_words(&partial_words);
    }
    let mut full = join_words(committed);
    let p = partial.trim();
    if !p.is_empty() {
        let needs_space = !full.is_empty()
            && !full.ends_with(' ')
            && !partial_words.first().is_some_and(|w| w.join)
            && p.as_bytes()[0].is_ascii_alphanumeric();
        if needs_space {
            full.push(' ');
        }
        full.push_str(p);
    }
    full
}
