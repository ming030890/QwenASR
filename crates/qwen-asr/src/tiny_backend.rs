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
