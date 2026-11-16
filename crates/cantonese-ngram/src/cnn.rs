//! Shared lexical tables, English spelling/channel cascade, and swipe fusion trait for KBLM03.
use regex::Regex;
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EnglishSuggestion {
    pub word: String, pub score: f32, pub edits: u8, pub completed_chars: usize,
}
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ApostropheEvidence {
    pub word: String, pub features: [f64; 3], pub score: f32,
}
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EnglishSuggestions {
    pub candidates: Vec<EnglishSuggestion>, pub correction: Option<String>, pub known: bool,
    pub literal_score: Option<f32>,
    pub apostrophe_evidence: Vec<ApostropheEvidence>,
}
/// Eligible spellings and split forms, enumerated without inference.
pub struct EnglishCandidatePool {
    input: String,
    original: String,
    pool: Vec<(String, Vec<usize>, u8, usize)>,
    known: bool,
    literal_ids: Vec<usize>,
    merge_splits: Vec<(usize,usize)>,
    apostrophes: Vec<&'static crate::cnn_spelling::ApostropheForm>,
}

pub(crate) struct LexicalTables {
    pub(crate) tokens: Vec<String>,
    pub(crate) ids: HashMap<String, usize>,
    pub(crate) english: Regex,
    pub(crate) spellings: Vec<(String, Vec<usize>)>,
    pub(crate) spelling_index: crate::spelling_index::SpellingIndex,
    pub(crate) words: HashSet<usize>,
    pub(crate) mid_sentence_case_ok: Vec<bool>,
    pub(crate) channel: crate::english_channel::Decoder,
    pub(crate) swipe_lexicon: crate::swipe::SwipeLexicon,
}
impl LexicalTables {
    pub(crate) fn build(
        tokens: Vec<String>,
        english_word_ids: Vec<usize>,
        unigram_logp: Option<&[f32]>,
        bos_logp: Option<&[f32]>,
    ) -> Result<Self, String> {
        let vocab_size = tokens.len();
        let ids: HashMap<_, _> = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i)).collect();
        if ids.len() != vocab_size || (0..256).any(|b| !ids.contains_key(&format!("[byte:{b:02x}]"))) {
            return Err("Invalid shared LM vocabulary".into());
        }
        if english_word_ids.iter().any(|&id| id >= vocab_size) {
            return Err("Invalid English word IDs".into());
        }
        let mut spellings: std::collections::BTreeMap<String, Vec<usize>> = std::collections::BTreeMap::new();
        for &id in &english_word_ids {
            if let Some(word) = crate::cnn_spelling::canonical(&tokens[id]) {
                spellings.entry(word).or_default().push(id);
            }
        }
        if let Some(&id) = ids.get("[byte:61]") { spellings.entry("a".into()).or_default().push(id); }
        if let Some(&id) = ids.get("[byte:41]") { spellings.entry("a".into()).or_default().push(id); }
        if let Some(&id) = ids.get("[byte:69]") { spellings.entry("i".into()).or_default().push(id); }
        if let Some(&id) = ids.get("[byte:49]") { spellings.entry("i".into()).or_default().push(id); }
        let spellings: Vec<_> = spellings.into_iter().collect();
        let mut mid_sentence_case_ok = vec![true; vocab_size];
        for (_, spell_ids) in &spellings {
            let lower_id = spell_ids
                .iter()
                .copied()
                .find(|&id| tokens[id].bytes().all(|b| !b.is_ascii_uppercase()));
            if let Some(lid) = lower_id {
                for &id in spell_ids {
                    mid_sentence_case_ok[id] = match (unigram_logp, bos_logp) {
                        (Some(uni), Some(bos)) => {
                            let tok = &tokens[id];
                            if id == lid || tok == "I" || tok.starts_with("I'") {
                                true
                            } else {
                                let internal_caps = tok.chars().skip(1).any(|c| c.is_ascii_uppercase());
                                uni[id] >= uni[lid] && (internal_caps || bos[id] <= -7.8)
                            }
                        }
                        _ => id <= lid || tokens[id] == "I",
                    };
                }
            }
        }
        let spelling_index = crate::spelling_index::SpellingIndex::new(spellings.iter().map(|(w, _)| w.as_str()));
        let channel = crate::english_channel::Decoder::new(&spellings, &english_word_ids);
        let swipe_lexicon = crate::swipe::SwipeLexicon::new(&spellings, &english_word_ids);
        Ok(Self {
            tokens,
            ids,
            english: Regex::new(r"^[A-Za-z0-9]+(?:['’\-][A-Za-z0-9]+)*").unwrap(),
            spellings,
            spelling_index,
            words: english_word_ids.into_iter().collect(),
            mid_sentence_case_ok,
            channel,
            swipe_lexicon,
        })
    }
    pub(crate) fn tokenize_with_units(&self, text: &str) -> (Vec<usize>, usize) {
        let mut output = Vec::new();
        let mut units = 0;
        let mut offset = 0;
        while offset < text.len() {
            let c = text[offset..].chars().next().unwrap();
            if c.is_whitespace() {
                offset += c.len_utf8();
                continue;
            }
            let end = self.english.find(&text[offset..]).map(|m| offset + m.end()).unwrap_or(offset + c.len_utf8());
            let unit = &text[offset..end];
            units += 1;
            if let Some(&id) = self.ids.get(unit) {
                output.push(id);
            } else {
                output.extend(unit.as_bytes().iter().map(|b| self.ids[&format!("[byte:{b:02x}]")]));
            }
            offset = end;
        }
        (output, units)
    }
    pub(crate) fn context(&self, left: &str) -> Vec<usize> {
        let current_line = left.rsplit(['\n', '\r']).next().unwrap_or(left);
        let ids = self.tokenize_with_units(current_line).0;
        let n = ids.len().min(32);
        let mut result = vec![0; 32 - n];
        result.extend_from_slice(&ids[ids.len() - n..]);
        result
    }
}

pub(crate) fn bytes_fingerprint(bytes: &[u8]) -> (usize, u64, u64) {
    let mut h1 = 0xcbf29ce484222325u64;
    let mut h2 = 0x84222325cbf29ce4u64;
    for chunk in bytes.chunks(8) {
        let mut word = [0u8; 8];
        word[..chunk.len()].copy_from_slice(chunk);
        let v = u64::from_le_bytes(word);
        h1 = (h1 ^ v).wrapping_mul(0x100000001b3);
        h2 = (h2.wrapping_add(v)).wrapping_mul(0x9e3779b97f4a7c15);
    }
    (bytes.len(), h1, h2)
}

pub(crate) trait SharedCausalLm {
    fn lex_arc(&self) -> Arc<LexicalTables>;
    fn lex_ref(&self) -> &LexicalTables;
    fn eval_scores(&mut self, ids: &[usize], targets: &[usize]) -> Result<Vec<f32>, String>;
    fn eval_log_probabilities(&mut self, ids: &[usize]) -> Result<Vec<f32>, String>;

    fn shared_rank(&mut self, left: &str, candidates: &[String]) -> Result<Vec<usize>, String> {
        let lex = self.lex_arc();
        let mut scores = Vec::new();
        for text in candidates {
            let mut context = lex.context(left);
            let ids = lex.tokenize_with_units(text).0;
            if ids.is_empty() || ids.len() > 64 {
                scores.push(f32::NEG_INFINITY);
                continue;
            }
            let mut score = 0.;
            for id in ids {
                score += self.eval_log_probabilities(&context)?[id];
                context.rotate_left(1);
                context[31] = id;
            }
            scores.push(score);
        }
        let mut order: Vec<_> = (0..candidates.len()).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        Ok(order)
    }

    fn shared_generate_english_candidates(&self, typed: &str) -> Result<Option<EnglishCandidatePool>, String> {
        let lex = self.lex_ref();
        let Some(input) = crate::cnn_spelling::canonical(typed) else {
            return Ok(None);
        };
        let radius = if input.len() >= 6 { 3 } else if input.len() >= 4 { 2 } else { 1 };
        let mut pool = Vec::new();
        let mut known = false;
        let mut literal_ids = Vec::new();
        for (index, edits) in lex.spelling_index.matches(&input, radius, true)? {
            crate::suggestion_request::check()?;
            let (word, ids) = &lex.spellings[index];
            if word == &input {
                known = true;
                literal_ids = ids.clone();
                let has_initial_case_variant = ids.iter().any(|&id| {
                    let t = &lex.tokens[id];
                    t != &input && (t.chars().next().is_some_and(|c| c.is_ascii_uppercase()) || t == "I")
                });
                if !has_initial_case_variant {
                    continue;
                }
            }
            let completion = word.starts_with(&input);
            pool.push((word.clone(), ids.clone(), edits, if completion { word.len() - input.len() } else { 0 }));
        }
        let mut merge_splits = Vec::new();
        if !known && input.len() >= 3 {
            let is_short_word = |w: &str| matches!(w, "a" | "i" | "am" | "an" | "as" | "at" | "be" | "by" | "do" | "go" | "he" | "if" | "in" | "is" | "it" | "me" | "my" | "no" | "of" | "on" | "or" | "so" | "to" | "up" | "us" | "we");
            let is_word = |w: &str| -> Option<usize> {
                lex.spellings.binary_search_by(|(cand, _)| cand.as_str().cmp(w)).ok()
            };
            let is_head_word = |w: &str| matches!(w,
                "a" | "i" | "am" | "an" | "as" | "at" | "be" | "by" | "do" | "go" |
                "he" | "if" | "in" | "is" | "it" | "me" | "my" | "no" | "of" | "on" |
                "or" | "so" | "to" | "up" | "us" | "we" | "the" | "you" | "and" |
                "for" | "how" | "now" | "not" | "all" | "are" | "can" | "see" |
                "had" | "has" | "was" | "one" | "who" | "did" | "with" | "this" | "that"
            );
            for k in 1..input.len() {
                let w1 = &input[..k];
                let w2 = &input[k..];
                let cap2 = typed.chars().nth(k).is_some_and(|c| c.is_ascii_uppercase());
                let eligible = cap2 || (w1.len() >= 3 && w2.len() >= 3) || is_head_word(w1);
                let valid_w1 = w1.len() >= 3 || is_short_word(w1);
                let valid_w2 = w2.len() >= 3 || (w2.len() == 2 && is_short_word(w2));
                if eligible && valid_w1 && valid_w2 {
                    if let (Some(idx1), Some(idx2)) = (is_word(w1), is_word(w2)) {
                        merge_splits.push((idx1, idx2));
                    }
                }
            }
            if input.len() >= 5 {
                for k in 1..input.len() - 1 {
                    let ch = input.as_bytes()[k];
                    if matches!(ch, b'b' | b'n' | b'v' | b'c' | b'm') {
                        let w1 = &input[..k];
                        let w2 = &input[k + 1..];
                        let cap2 = typed.chars().nth(k + 1).is_some_and(|c| c.is_ascii_uppercase());
                        let eligible = cap2 || (w1.len() >= 3 && w2.len() >= 3) || is_head_word(w1);
                        let valid_w1 = w1.len() >= 3 || is_short_word(w1);
                        let valid_w2 = w2.len() >= 3 || (w2.len() == 2 && is_short_word(w2));
                        if eligible && valid_w1 && valid_w2 {
                            if let (Some(idx1), Some(idx2)) = (is_word(w1), is_word(w2)) {
                                merge_splits.push((idx1, idx2));
                            }
                        }
                    }
                }
            }
            merge_splits.sort_unstable();
            merge_splits.dedup();
        }
        let apostrophes = crate::cnn_spelling::apostrophe_forms(&input).collect();
        Ok(Some(EnglishCandidatePool { input, original: typed.to_owned(), pool, known, literal_ids, merge_splits, apostrophes }))
    }

    fn shared_rank_english_candidates(&mut self, left: &str, pool: Option<EnglishCandidatePool>, limit: usize,
        touch: Option<&crate::touch::TouchScorer>) -> Result<EnglishSuggestions, String> {
        let Some(EnglishCandidatePool { input, original, pool, known, literal_ids, merge_splits, apostrophes }) = pool else {
            return Ok(EnglishSuggestions { candidates: vec![], correction: None, known: false, literal_score: None, apostrophe_evidence: vec![] });
        };
        let lex = self.lex_arc();
        let context = lex.context(left);
        let logp = self.eval_log_probabilities(&context)?;
        let literal_score = literal_ids.into_iter().map(|id| logp[id]).max_by(f32::total_cmp);
        let input_is_lower = input.bytes().all(|b| b.is_ascii_lowercase());
        let cap1 = original.chars().next().is_some_and(|c| c.is_ascii_uppercase());
        let is_sentence_start = {
            let t = left.trim_end();
            t.ends_with('.') || t.ends_with('?') || t.ends_with('!') || t.ends_with('\n')
        };
        let should_cap = cap1 || (is_sentence_start && !input.is_empty());
        let mut ranked: Vec<_> = pool.into_iter().map(|(word, ids, edits, completed_chars)| {
            let has_lower_token = ids.iter().any(|&i| {
                lex.tokens[i].chars().next().is_some_and(|c| c.is_ascii_lowercase())
            });
            let id = ids.into_iter().max_by(|&a, &b| logp[a].total_cmp(&logp[b]).then(b.cmp(&a))).unwrap();
            let penalty = if completed_chars > 0 {
                0.0
            } else {
                crate::cnn_spelling::edit_penalty(input.as_bytes(), word.as_bytes(), edits)
            };
            let token_str = &lex.tokens[id];
            let word_str = if should_cap {
                let mut s = token_str.clone();
                if let Some(first) = s.chars().next() {
                    if first.is_ascii_lowercase() {
                        s[..1].make_ascii_uppercase();
                    }
                }
                s
            } else if (token_str.len() > 1 && token_str[1..].chars().any(|c| c.is_ascii_uppercase())) || token_str == "I" {
                token_str.clone()
            } else if !has_lower_token && token_str.chars().next().is_some_and(|c| c.is_ascii_uppercase()) && !token_str.starts_with('[') && token_str.is_ascii() {
                token_str.clone()
            } else if input_is_lower {
                word
            } else {
                token_str.clone()
            };
            EnglishSuggestion { word: word_str, score: logp[id] - penalty, edits, completed_chars }
        }).collect();
        for (idx1, idx2) in merge_splits {
            let (w1, ids1) = &lex.spellings[idx1];
            let (w2, ids2) = &lex.spellings[idx2];
            let id1 = ids1.iter().copied().max_by(|&a, &b| logp[a].total_cmp(&logp[b]).then(b.cmp(&a))).unwrap();
            let id2 = ids2.iter().copied().max_by(|&a, &b| logp[a].total_cmp(&logp[b]).then(b.cmp(&a))).unwrap();
            let cap2 = original.chars().nth(w1.len()).is_some_and(|c| c.is_ascii_uppercase());
            let format_tok = |w: &str, token: &str, cap: bool| -> String {
                if w == "i" {
                    "I".to_string()
                } else if !cap {
                    w.to_string()
                } else if token.starts_with('[') || !token.is_ascii() {
                    let mut s = w.to_string();
                    s[..1].make_ascii_uppercase();
                    s
                } else if token.chars().next().is_some_and(|c| c.is_ascii_lowercase()) {
                    let mut s = token.to_string();
                    s[..1].make_ascii_uppercase();
                    s
                } else {
                    token.to_string()
                }
            };
            let combined_word = format!("{} {}", format_tok(w1, &lex.tokens[id1], cap1), format_tok(w2, &lex.tokens[id2], cap2));
            let is_exact = (w1.len() + w2.len() == input.len()) && input.starts_with(w1) && input.ends_with(w2);
            let combined_raw = format!("{w1} {w2}");
            let edits = if is_exact { 1 } else { crate::cnn_spelling::distance(input.as_bytes(), combined_raw.as_bytes(), 3).unwrap_or(2) };
            let score = if is_exact {
                logp[id1] + logp[id2] * 0.5 - 1.5
            } else {
                let pen = crate::cnn_spelling::edit_penalty(input.as_bytes(), combined_raw.as_bytes(), edits);
                logp[id1] + logp[id2] * 0.5 - pen
            };
            ranked.push(EnglishSuggestion {
                word: combined_word,
                score,
                edits,
                completed_chars: 0,
            });
        }
        if apostrophes.is_empty() {
            if let Some(touch) = touch {
                for row in &mut ranked {
                    row.score += touch.adjustment(&row.word, row.edits, row.completed_chars);
                }
            }
        }
        let original_best = ranked.iter().map(|r| r.score).max_by(f32::total_cmp);
        let mut apostrophe_evidence = Vec::new();
        let mut restored = None;
        for form in apostrophes {
            let ids = lex.tokenize_with_units(&form.word).0;
            let mut context = context.clone();
            let mut score = 0.;
            for &id in &ids {
                score += self.eval_log_probabilities(&context)?[id];
                context.rotate_left(1);
                context[31] = id;
            }
            let features = [(score - literal_score.unwrap_or(score)) as f64,
                (score - original_best.unwrap_or(score)) as f64,
                (form.count as f64).ln_1p() - (form.bare_count as f64).ln_1p()];
            if crate::cnn_spelling::accept_apostrophe(features) { restored = Some(form.word.clone()); }
            apostrophe_evidence.push(ApostropheEvidence { word: form.word.clone(), features, score });
        }
        ranked.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.word.cmp(&b.word)));
        let correction = ranked.first().filter(|best| {
            if cap1 && best.edits >= 2 && !known {
                return false;
            }
            let runner = ranked.iter().find(|r| !r.word.eq_ignore_ascii_case(&best.word))
                .map(|r| (r.score, r.edits, r.completed_chars, r.word.as_str()));
            crate::cnn_spelling::accept(&input, known, &best.word, best.completed_chars,
                best.score, best.edits, runner, literal_score)
        }).map(|best| best.word.clone());
        for evidence in &apostrophe_evidence {
            ranked.insert(0, EnglishSuggestion { word: evidence.word.clone(),
                score: evidence.score, edits: 1, completed_chars: 0 });
        }
        ranked.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.word.cmp(&b.word)));
        if let Some(word) = &restored {
            if let Some(index) = ranked.iter().position(|r| &r.word == word) { ranked[..=index].rotate_right(1); }
        }
        let case_restoration = correction.as_ref().is_some_and(|w| w.eq_ignore_ascii_case(&original));
        let channel = if restored.is_none() && !case_restoration && original.replace('’', "'").eq_ignore_ascii_case(&input) {
            lex.channel.correction(left, &input, &logp)?
        } else { None };
        let channel = channel.map(|mut w| {
            if should_cap {
                if let Some(first) = w.chars().next() {
                    if first.is_ascii_lowercase() {
                        w[..1].make_ascii_uppercase();
                    }
                }
            }
            w
        });
        if let Some(word) = &channel {
            let score = ranked.first().map(|r| r.score).unwrap_or(0.);
            if let Some(index) = ranked.iter().position(|r| &r.word == word) { ranked[..=index].rotate_right(1); } else {
                ranked.insert(0, EnglishSuggestion { word: word.clone(), score,
                    edits: crate::cnn_spelling::distance(input.as_bytes(), word.as_bytes(), 4).unwrap_or(4), completed_chars: 0 });
            }
        }
        let sentence_start = left.trim().is_empty() || is_sentence_start ||
            left.trim_end_matches([' ', '\t']).ends_with('\n');
        let surface = |word: &str| {
            let mut result = crate::cnn_spelling::canonical(word)
                .and_then(|key| lex.spellings.binary_search_by(|(w, _)| w.cmp(&key)).ok())
                .and_then(|index| {
                    let ids = &lex.spellings[index].1;
                    let has_upper_id = ids.iter().any(|&id| lex.tokens[id].bytes().any(|b| b.is_ascii_uppercase()));
                    ids.iter().copied()
                        .filter(|&id| {
                            if cap1 && !sentence_start && has_upper_id {
                                return lex.tokens[id].bytes().any(|b| b.is_ascii_uppercase());
                            }
                            if cap1 || sentence_start { return true; }
                            lex.mid_sentence_case_ok[id]
                        })
                        .max_by(|&a, &b| logp[a].total_cmp(&logp[b]).then(b.cmp(&a)))
                })
                .map(|id| {
                    let token = &lex.tokens[id];
                    token.strip_prefix("[byte:").and_then(|s| s.strip_suffix(']'))
                        .and_then(|s| u8::from_str_radix(s, 16).ok())
                        .filter(u8::is_ascii_alphabetic)
                        .map(|byte| char::from(byte).to_string())
                        .unwrap_or_else(|| token.clone())
                })
                .unwrap_or_else(|| word.to_owned());
            let internal_capitals = result.chars().skip(1).any(|c| c.is_ascii_uppercase());
            if ((cap1 || sentence_start) && !internal_capitals) &&
                result.as_bytes().first().is_some_and(u8::is_ascii_lowercase) {
                result[..1].make_ascii_uppercase();
            }
            result
        };
        let mut correction = restored.or(channel).or(correction).map(|word| surface(&word));
        let literal_is_competitive = literal_score.is_some_and(|score|
            ranked.first().is_none_or(|best| score >= best.score));
        if correction.is_none() && known && (cap1 || sentence_start || literal_is_competitive) {
            let cased = surface(&input);
            if cased != original && cased.eq_ignore_ascii_case(&original) {
                correction = Some(cased);
            }
        }
        ranked.truncate(limit);
        for row in &mut ranked { row.word = surface(&row.word); }
        if let Some(word) = &correction {
            if !ranked.iter().any(|r| &r.word == word) {
                ranked.insert(0, EnglishSuggestion { word: word.clone(),
                    score: literal_score.unwrap_or(0.), edits: 0, completed_chars: 0 });
                ranked.truncate(limit);
            }
        }
        Ok(EnglishSuggestions { candidates: ranked, correction, known, literal_score, apostrophe_evidence })
    }

    fn shared_swipe_suggestions(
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
        let feats = crate::swipe::SwipeEncoder::featurize(points_xyt, centers_xy)?;
        let (ctc_logp, start_logp, end_logp) = encoder.forward(&feats)?;
        self.shared_swipe_suggestions_from_posteriors(
            left, None, &ctc_logp, &start_logp, &end_logp, force_cap, caps_lock, auto_cap, cfg, limit,
        )
    }

    fn shared_swipe_suggestions_from_posteriors(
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
        let lex = self.lex_arc();
        let trimmed = left.trim_end();
        let sentence_start = auto_cap
            && (trimmed.is_empty()
                || trimmed.ends_with('.')
                || trimmed.ends_with('?')
                || trimmed.ends_with('!')
                || left.trim_end_matches([' ', '\t']).ends_with('\n'));

        let owned_logp;
        let (context, logp_slice): (Option<Vec<usize>>, &[f32]) = if cfg.context_weight > 0.0 {
            let ctx = lex.context(left);
            if let Some(cached) = cached_logp {
                (Some(ctx), cached)
            } else {
                owned_logp = self.eval_log_probabilities(&ctx)?;
                (Some(ctx), &owned_logp)
            }
        } else {
            (None, &[])
        };

        let mut candidates = lex.swipe_lexicon.decode(
            ctc_logp, start_logp, end_logp, cfg, logp_slice, &lex.tokens, &lex.mid_sentence_case_ok,
            sentence_start, force_cap, caps_lock, limit.max(8),
        );

        if let (Some(base_ctx), Some(top)) = (context, candidates.first().cloned()) {
            let bare: String = top.word.bytes().filter(|b| b.is_ascii_alphabetic()).map(|b| b.to_ascii_lowercase() as char).collect();
            let literal_score = lex.spellings.binary_search_by(|(w, _)| w.as_str().cmp(&bare)).ok()
                .and_then(|idx| lex.spellings[idx].1.iter().map(|&id| logp_slice[id]).max_by(f32::total_cmp));
            let forms: Vec<_> = crate::cnn_spelling::apostrophe_forms(&bare).filter(|f| f.bare_count > 0).collect();
            for form in forms {
                let ids = lex.tokenize_with_units(&form.word).0;
                let mut step_ctx = base_ctx.clone();
                let mut seq_score = 0.0f32;
                for &id in &ids {
                    seq_score += self.eval_log_probabilities(&step_ctx)?[id];
                    step_ctx.rotate_left(1);
                    step_ctx[31] = id;
                }
                let lit = literal_score.unwrap_or(seq_score);
                let features = [
                    (seq_score - lit) as f64,
                    (seq_score - lit) as f64,
                    (form.count as f64).ln_1p() - (form.bare_count as f64).ln_1p(),
                ];
                if crate::cnn_spelling::accept_apostrophe(features) {
                    let formatted = crate::swipe::format_swipe_surface(
                        &form.word, &[], logp_slice, &lex.tokens, &lex.mid_sentence_case_ok, sentence_start, force_cap, caps_lock,
                    );
                    if let Some(pos) = candidates.iter().position(|c| c.word.eq_ignore_ascii_case(&formatted)) {
                        if pos > 0 {
                            let mut promoted = candidates.remove(pos);
                            promoted.score = candidates[0].score + 0.05;
                            candidates.insert(0, promoted);
                        }
                    } else {
                        candidates.insert(0, crate::swipe::SwipeCandidate {
                            word: formatted,
                            score: top.score + 0.05,
                            acoustic_score: top.acoustic_score,
                            lm_score: top.lm_score + 0.05,
                        });
                    }
                    break;
                }
            }
        }
        candidates.truncate(limit);
        Ok(candidates)
    }

    fn shared_suggest(&mut self, left: &str, prefix: &str, limit: usize, english_only: bool) -> Result<Vec<crate::TokenPrediction>, String> {
        let lex = self.lex_arc();
        let ids = lex.context(left);
        let targets: Vec<_> = (8..lex.tokens.len()).filter(|&id| {
            let text = &lex.tokens[id];
            if text.starts_with('[') || !crate::displayable(text) { return false; }
            if prefix.is_empty() { return lex.words.contains(&id) || (!english_only && !text.is_ascii()); }
            lex.words.contains(&id) && text.to_lowercase().starts_with(&prefix.to_lowercase())
        }).collect();
        let scores = self.eval_scores(&ids, &targets)?;
        crate::top_predictions(targets.into_iter().zip(scores).map(|(id, score)| crate::TokenPrediction {
            token: lex.tokens[id].clone(), token_id: Some(id), score
        }).collect(), limit)
    }
}

