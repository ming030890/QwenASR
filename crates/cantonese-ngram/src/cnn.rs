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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revision_features: Option<[f64; 9]>,
}
/// Eligible spellings, enumerated without inference.
pub struct EnglishCandidatePool {
    input: String,
    original: String,
    pool: Vec<(String, Vec<usize>, u8, usize)>,
    known: bool,
    literal_ids: Vec<usize>,
    apostrophes: Vec<&'static crate::cnn_spelling::ApostropheForm>,
    sub_table: Vec<[f32; 29]>,
    has_touch: bool,
}

pub(crate) struct LexicalTables {
    pub(crate) tokens: Vec<String>,
    pub(crate) ids: HashMap<String, usize>,
    pub(crate) lower_words: HashMap<String, usize>,
    pub(crate) prefix_subwords: HashMap<String, usize>,
    pub(crate) cont_subwords: HashMap<String, usize>,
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
        let mut lower_words = HashMap::new();
        let mut prefix_subwords = HashMap::new();
        let mut cont_subwords = HashMap::new();
        for (id, tok) in tokens.iter().enumerate() {
            if id < 264 {
                continue;
            }
            if let Some(s) = tok.strip_prefix("##") {
                cont_subwords.insert(s.to_string(), id);
            } else if let Some(s) = tok.strip_suffix("##") {
                prefix_subwords.insert(s.to_string(), id);
            } else if !tok.is_empty()
                && tok
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'\'' || b == b'-')
            {
                let lower = tok.to_ascii_lowercase();
                if *tok == lower {
                    lower_words.insert(lower, id);
                } else {
                    lower_words.entry(lower).or_insert(id);
                }
            }
        }
        let spelling_index = crate::spelling_index::SpellingIndex::new(spellings.iter().map(|(w, _)| w.as_str()));
        let channel = crate::english_channel::Decoder::new(&spellings, &english_word_ids);
        let swipe_lexicon = crate::swipe::SwipeLexicon::new(&spellings, &english_word_ids);
        Ok(Self {
            tokens,
            ids,
            lower_words,
            prefix_subwords,
            cont_subwords,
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
            } else if !self.cont_subwords.is_empty()
                && unit.len() >= 2
                && unit
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'\'' || b == b'-')
            {
                let lower = unit.to_ascii_lowercase();
                if let Some(&id) = self.lower_words.get(&lower) {
                    output.push(id);
                } else {
                    let bytes = lower.as_bytes();
                    let n = bytes.len();
                    let mut start = 0usize;
                    while start < n {
                        let mut found = None;
                        let max_end = n.min(start + 24);
                        for sub_end in (start + 1..=max_end).rev() {
                            let sub = &lower[start..sub_end];
                            if start == 0 {
                                if let Some(&id) = self.prefix_subwords.get(sub) {
                                    found = Some((id, sub_end));
                                    break;
                                }
                                if sub_end < n {
                                    if let Some(&id) = self.lower_words.get(sub) {
                                        found = Some((id, sub_end));
                                        break;
                                    }
                                }
                            } else if let Some(&id) = self.cont_subwords.get(sub) {
                                found = Some((id, sub_end));
                                break;
                            }
                        }
                        if let Some((id, sub_end)) = found {
                            output.push(id);
                            start = sub_end;
                        } else {
                            output.push(self.ids[&format!("[byte:{:02x}]", bytes[start])]);
                            start += 1;
                        }
                    }
                }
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
        self.shared_generate_english_candidates_with_touch(typed, &[], &[])
    }

    fn shared_generate_english_candidates_with_touch(
        &self,
        typed: &str,
        geometry: &[f32],
        points: &[f32],
    ) -> Result<Option<EnglishCandidatePool>, String> {
        let lex = self.lex_ref();
        let Some(input) = crate::cnn_spelling::canonical(typed) else {
            return Ok(None);
        };
        let (sub_table, has_touch) = lex.channel.prepare_sub_table(&input, geometry, points);
        let mut pool = Vec::new();
        let mut known = false;
        let mut literal_ids = Vec::new();
        for (index, edits) in lex.channel.weighted_matches(&lex.spelling_index, &input, &sub_table, has_touch, true)? {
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
        let apostrophes = crate::cnn_spelling::apostrophe_forms(&input).collect();
        Ok(Some(EnglishCandidatePool {
            input,
            original: typed.to_owned(),
            pool,
            known,
            literal_ids,
            apostrophes,
            sub_table,
            has_touch,
        }))
    }

    fn shared_rank_english_candidates(&mut self, left: &str, pool: Option<EnglishCandidatePool>, limit: usize,
        touch: Option<&crate::touch::TouchScorer>) -> Result<EnglishSuggestions, String> {
        self.shared_rank_english_candidates_with_right(left, None, pool, limit, touch)
    }

    fn shared_rank_english_candidates_with_right(&mut self, left: &str, right: Option<&str>, pool: Option<EnglishCandidatePool>, limit: usize,
        touch: Option<&crate::touch::TouchScorer>) -> Result<EnglishSuggestions, String> {
        let Some(EnglishCandidatePool { input, original, pool, known, literal_ids, apostrophes, sub_table, has_touch }) = pool else {
            return Ok(EnglishSuggestions { candidates: vec![], correction: None, known: false, literal_score: None, apostrophe_evidence: vec![], revision_features: None });
        };
        let lex = self.lex_arc();
        let context = lex.context(left);
        let logp = self.eval_log_probabilities(&context)?;
        // Condition on w ∈ English vocabulary: log P(w | left, EN) = log P(w | left) - log P(EN | left).
        // This removes the cross-script probability drop at BOS and after Cantonese tokens without any rules.
        let eng_log_mass = lex.channel.english_log_mass(&logp) as f32;
        let literal_score = literal_ids.into_iter().map(|id| logp[id] - eng_log_mass).max_by(f32::total_cmp);
        let input_is_lower = input.bytes().all(|b| b.is_ascii_lowercase());
        let cap1 = original.chars().next().is_some_and(|c| c.is_ascii_uppercase());
        let is_sentence_start = {
            let t = left.trim_end();
            t.ends_with('.') || t.ends_with('?') || t.ends_with('!') || t.ends_with('\n')
        };
        let should_cap = cap1 || (is_sentence_start && !input.is_empty());
        struct ScoredCand {
            sug: EnglishSuggestion,
            bayes_score: f32,
            ch_cost: f64,
        }
        let mut scored: Vec<ScoredCand> = pool.into_iter().map(|(word, ids, edits, completed_chars)| {
            let has_lower_token = ids.iter().any(|&i| {
                lex.tokens[i].chars().next().is_some_and(|c| c.is_ascii_lowercase())
            });
            let id = ids.into_iter().max_by(|&a, &b| logp[a].total_cmp(&logp[b]).then(b.cmp(&a))).unwrap();
            let ch_cost = if edits == 0 && completed_chars == 0 {
                0.0
            } else {
                lex.channel.edit_cost_with_sub(&input, &word, &sub_table)
            };
            let raw_lm = logp[id] - eng_log_mass;
            let bayes_score = raw_lm - (ch_cost as f32);
            let display_score = if completed_chars > 0 { raw_lm } else { bayes_score };
            let decoded_byte;
            let token_str = {
                let raw = &lex.tokens[id];
                if let Some(byte) = raw
                    .strip_prefix("[byte:")
                    .and_then(|s| s.strip_suffix(']'))
                    .and_then(|s| u8::from_str_radix(s, 16).ok())
                    .filter(u8::is_ascii_alphabetic)
                {
                    decoded_byte = char::from(byte).to_string();
                    decoded_byte.as_str()
                } else {
                    raw.as_str()
                }
            };
            let word_str = if should_cap {
                let mut s = token_str.to_owned();
                if let Some(first) = s.chars().next() {
                    if first.is_ascii_lowercase() {
                        s[..1].make_ascii_uppercase();
                    }
                }
                s
            } else if (token_str.len() > 1 && token_str[1..].chars().any(|c| c.is_ascii_uppercase())) || token_str == "I" {
                token_str.to_owned()
            } else if !has_lower_token && token_str.chars().next().is_some_and(|c| c.is_ascii_uppercase()) && !token_str.starts_with('[') && token_str.is_ascii() {
                token_str.to_owned()
            } else if input_is_lower {
                word
            } else {
                token_str.to_owned()
            };
            ScoredCand {
                sug: EnglishSuggestion { word: word_str, score: display_score, edits, completed_chars },
                bayes_score,
                ch_cost,
            }
        }).collect();
        // Apply touch geometry adjustments to single-word candidates before computing
        // exact branch-and-bound bounds (touch.adjustment is always 0.0 for multi-word splits and completions).
        if apostrophes.is_empty() {
            if let Some(touch) = touch {
                for row in &mut scored {
                    let adj = touch.adjustment(&row.sug.word, row.sug.edits, row.sug.completed_chars);
                    row.bayes_score += adj;
                    row.sug.score += adj;
                }
            }
        }
        // Pure-ML beam split decoder for merged words (missing space OR space mistapped as any letter)
        // (no hardcoded word lists or key lists; uses KBLM03 + learned channel.json).
        if !known && input.len() >= 3 && input.len() <= 32 {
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
            let sp_del = lex.channel.space_deletion_cost();
            let r1 = if input.len() >= 4 { 1 } else { 0 };
            let prefixes = lex.spelling_index.prefix_matches(&input, r1)?;
            // (beam_score, idx1, id1, j_end, j2_start, ch_so_far, edits1)
            let mut beams1: Vec<(f64, usize, usize, usize, usize, f64, u8)> = Vec::new();
            for (idx1, j, edits1) in prefixes {
                let (w1, ids1) = &lex.spellings[idx1];
                if (edits1 as usize) >= j.min(w1.len()) {
                    continue;
                }
                let id1 = ids1.iter().copied().max_by(|&a, &b| logp[a].total_cmp(&logp[b]).then(b.cmp(&a))).unwrap();
                let ch1 = lex.channel.edit_cost_with_sub(&input[..j], w1, &sub_table[..j]);
                let lp1 = (logp[id1] - eng_log_mass) as f64;
                // Transition A: missing space (deletion)
                let c_del = ch1 + sp_del;
                beams1.push((lp1 - c_del, idx1, id1, j, j, c_del, edits1));
                // Transition B: space mistapped as observed letter at input[j]
                if j + 1 < input.len() {
                    let sp_sub = lex.channel.space_substitution_cost(input.as_bytes()[j]);
                    let c_sub = ch1 + sp_sub;
                    beams1.push((lp1 - c_sub, idx1, id1, j, j + 1, c_sub, edits1));
                }
            }
            beams1.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            // Deduplicate by (idx1, j2_start), keeping best beam score
            let mut top_beams1: Vec<(f64, usize, usize, usize, usize, f64, u8)> = Vec::with_capacity(12);
            for b in beams1 {
                if !top_beams1.iter().any(|x| x.1 == b.1 && x.4 == b.4) {
                    top_beams1.push(b);
                    if top_beams1.len() >= 12 {
                        break;
                    }
                }
            }

            // Exact branch-and-bound lower floor for top-2 ranking & acceptance:
            // Because log P(w2 | left, w1) <= 0 and channel_cost(rem, w2) >= 0,
            // every beam's prefix score is a strict upper bound on any completion.
            let (mut top1_sc, mut top2_sc) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
            for r in &scored {
                let s = r.bayes_score as f64;
                if s > top1_sc {
                    top2_sc = top1_sc;
                    top1_sc = s;
                } else if s > top2_sc {
                    top2_sc = s;
                }
            }
            let margin_cap = crate::cnn_spelling::margin_cap();

            let mut logp2_cache: Vec<(usize, Vec<f32>)> = Vec::new();
            let mut split_cands: HashMap<String, (f32, u8, f64)> = HashMap::new();
            // (beam2_score, idx1, id1, idx2, id2, j2_start, j3_start, ch_so_far, edits_so_far)
            let mut beams2: Vec<(f64, usize, usize, usize, usize, usize, usize, f64, u8)> = Vec::new();

            for &(beam_ub, idx1, id1, _j1, j2, ch_prefix, edits1) in &top_beams1 {
                let prune_floor = top2_sc.max(top1_sc - margin_cap);
                if beam_ub <= prune_floor {
                    break;
                }
                let rem = &input[j2..];
                if rem.is_empty() {
                    continue;
                }
                // Compute exact channel-cost lower bounds on `rem` BEFORE running KBLM03:
                // since log P(w2 | left, w1) <= 0 and log P(w3 | ...) <= 0, if no 2-word
                // or 3-word completion can exceed `prune_floor`, skip the NN forward pass.
                let r2 = if rem.len() >= 3 { 1 } else { 0 };
                let mut w2_cands: Vec<(usize, u8, f64)> = Vec::new();
                let mut min_ch2 = f64::INFINITY;
                for (idx2, edits2) in lex.spelling_index.matches(rem, r2, false)? {
                    let (w2, _) = &lex.spellings[idx2];
                    if (edits2 as usize) >= rem.len().min(w2.len()) {
                        continue;
                    }
                    let ch2 = lex.channel.edit_cost_with_sub(rem, w2, &sub_table[j2..]);
                    if ch2 < min_ch2 {
                        min_ch2 = ch2;
                    }
                    w2_cands.push((idx2, edits2, ch2));
                }
                let mut w2p_cands: Vec<(usize, usize, u8, f64)> = Vec::new();
                let mut min_inc3 = f64::INFINITY;
                if rem.len() >= 6 {
                    let r2p = if rem.len() >= 7 { 1 } else { 0 };
                    for (idx2, k, edits2) in lex.spelling_index.prefix_matches(rem, r2p)? {
                        let (w2, _) = &lex.spellings[idx2];
                        if (edits2 as usize) >= k.min(w2.len()) {
                            continue;
                        }
                        let ch2 = lex.channel.edit_cost_with_sub(&rem[..k], w2, &sub_table[j2..j2 + k]);
                        let inc_del = ch2 + sp_del;
                        if inc_del < min_inc3 {
                            min_inc3 = inc_del;
                        }
                        if k + 1 < rem.len() {
                            let inc_sub = ch2 + lex.channel.space_substitution_cost(rem.as_bytes()[k]);
                            if inc_sub < min_inc3 {
                                min_inc3 = inc_sub;
                            }
                        }
                        w2p_cands.push((idx2, k, edits2, ch2));
                    }
                }
                let can_beat_2 = min_ch2.is_finite() && (beam_ub - min_ch2 > prune_floor);
                let can_beat_3 = min_inc3.is_finite() && (beam_ub - min_inc3 > prune_floor);
                if !can_beat_2 && !can_beat_3 {
                    continue;
                }
                let cache_pos = if let Some(p) = logp2_cache.iter().position(|(k, _)| *k == id1) {
                    p
                } else {
                    let mut ctx1 = context.clone();
                    ctx1.rotate_left(1);
                    ctx1[31] = id1;
                    let lp2 = self.eval_log_probabilities(&ctx1)?;
                    logp2_cache.push((id1, lp2));
                    logp2_cache.len() - 1
                };
                let logp2 = &logp2_cache[cache_pos].1;
                let (w1, _) = &lex.spellings[idx1];
                let cap2 = original.chars().nth(j2).is_some_and(|c| c.is_ascii_uppercase());

                // 2-word completion for `rem`
                if can_beat_2 {
                    let mut best_w2: Vec<(f64, usize, usize, f64, u8)> = Vec::new();
                    for (idx2, edits2, ch2) in w2_cands {
                        let (_, ids2) = &lex.spellings[idx2];
                        let id2 = ids2.iter().copied().max_by(|&a, &b| logp2[a].total_cmp(&logp2[b]).then(b.cmp(&a))).unwrap();
                        let total_ch = ch_prefix + ch2;
                        // Exact Bayes joint log-probability conditioned on English: log P(w1 | left, EN) + log P(w2 | left, w1) - channel_cost
                        let score = ((logp[id1] - eng_log_mass) as f64) + (logp2[id2] as f64) - total_ch;
                        best_w2.push((score, idx2, id2, total_ch, edits2));
                    }
                    best_w2.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
                    for (score, idx2, id2, total_ch, edits2) in best_w2.into_iter().take(2) {
                        if score > top1_sc {
                            top2_sc = top1_sc;
                            top1_sc = score;
                        } else if score > top2_sc {
                            top2_sc = score;
                        }
                        let (w2, _) = &lex.spellings[idx2];
                        let combined_word = format!("{} {}", format_tok(w1, &lex.tokens[id1], should_cap), format_tok(w2, &lex.tokens[id2], cap2));
                        let combined_raw = format!("{w1} {w2}");
                        let fallback_edits = (edits1 + 1 + edits2).min(4);
                        let edits = crate::cnn_spelling::distance(input.as_bytes(), combined_raw.as_bytes(), 4).unwrap_or(fallback_edits);
                        let sc = score as f32;
                        split_cands.entry(combined_word)
                            .and_modify(|e| { if sc > e.0 { *e = (sc, edits, total_ch); } })
                            .or_insert((sc, edits, total_ch));
                    }
                }

                // 3-word beam extension for longer merged bursts (e.g. "tovtouvtomorrow")
                if can_beat_3 {
                    for (idx2, k, edits2, ch2) in w2p_cands {
                        let (_, ids2) = &lex.spellings[idx2];
                        let id2 = ids2.iter().copied().max_by(|&a, &b| logp2[a].total_cmp(&logp2[b]).then(b.cmp(&a))).unwrap();
                        let base_lp = ((logp[id1] - eng_log_mass) as f64) + (logp2[id2] as f64);
                        let c_del = ch_prefix + ch2 + sp_del;
                        beams2.push((base_lp - c_del, idx1, id1, idx2, id2, j2, j2 + k, c_del, edits1 + 1 + edits2));
                        if k + 1 < rem.len() {
                            let sp2 = lex.channel.space_substitution_cost(rem.as_bytes()[k]);
                            let c_sub = ch_prefix + ch2 + sp2;
                            beams2.push((base_lp - c_sub, idx1, id1, idx2, id2, j2, j2 + k + 1, c_sub, edits1 + 1 + edits2));
                        }
                    }
                }
            }

            // Expand top-4 3-word beams if present (with exact branch-and-bound pruning)
            if !beams2.is_empty() {
                beams2.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
                let mut top_beams2 = Vec::with_capacity(4);
                for b in beams2 {
                    if !top_beams2.iter().any(|x: &(f64, usize, usize, usize, usize, usize, usize, f64, u8)| x.1 == b.1 && x.3 == b.3 && x.6 == b.6) {
                        top_beams2.push(b);
                        if top_beams2.len() >= 4 {
                            break;
                        }
                    }
                }
                for (beam2_ub, idx1, id1, idx2, id2, j2, j3, ch_prefix2, edits_so_far) in top_beams2 {
                    let prune_floor = top2_sc.max(top1_sc - margin_cap);
                    if beam2_ub <= prune_floor {
                        break;
                    }
                    let rem3 = &input[j3..];
                    if rem3.is_empty() {
                        continue;
                    }
                    let r3 = if rem3.len() >= 3 { 1 } else { 0 };
                    let mut w3_cands: Vec<(usize, u8, f64)> = Vec::new();
                    let mut min_ch3 = f64::INFINITY;
                    for (idx3, edits3) in lex.spelling_index.matches(rem3, r3, false)? {
                        let (w3, _) = &lex.spellings[idx3];
                        if (edits3 as usize) >= rem3.len().min(w3.len()) {
                            continue;
                        }
                        let ch3 = lex.channel.edit_cost_with_sub(rem3, w3, &sub_table[j3..]);
                        if ch3 < min_ch3 {
                            min_ch3 = ch3;
                        }
                        w3_cands.push((idx3, edits3, ch3));
                    }
                    if !min_ch3.is_finite() || (beam2_ub - min_ch3 <= prune_floor) {
                        continue;
                    }
                    let mut ctx2 = context.clone();
                    ctx2.rotate_left(2);
                    ctx2[30] = id1;
                    ctx2[31] = id2;
                    let logp3 = self.eval_log_probabilities(&ctx2)?;
                    let lp2_id2 = logp2_cache.iter().find(|(k, _)| *k == id1).unwrap().1[id2] as f64;
                    let mut best_w3: Option<(f64, usize, usize, u8, f64)> = None;
                    for (idx3, edits3, ch3) in w3_cands {
                        let (_, ids3) = &lex.spellings[idx3];
                        let id3 = ids3.iter().copied().max_by(|&a, &b| logp3[a].total_cmp(&logp3[b]).then(b.cmp(&a))).unwrap();
                        let total_ch3 = ch_prefix2 + ch3;
                        let score = ((logp[id1] - eng_log_mass) as f64) + lp2_id2 + (logp3[id3] as f64) - total_ch3;
                        if best_w3.as_ref().is_none_or(|b| score > b.0) {
                            best_w3 = Some((score, idx3, id3, edits3, total_ch3));
                        }
                    }
                    if let Some((score, idx3, id3, edits3, total_ch3)) = best_w3 {
                        if score > top1_sc {
                            top2_sc = top1_sc;
                            top1_sc = score;
                        } else if score > top2_sc {
                            top2_sc = score;
                        }
                        let (w1, _) = &lex.spellings[idx1];
                        let (w2, _) = &lex.spellings[idx2];
                        let (w3, _) = &lex.spellings[idx3];
                        let cap2 = original.chars().nth(j2).is_some_and(|c| c.is_ascii_uppercase());
                        let cap3 = original.chars().nth(j3).is_some_and(|c| c.is_ascii_uppercase());
                        let combined_word = format!(
                            "{} {} {}",
                            format_tok(w1, &lex.tokens[id1], should_cap),
                            format_tok(w2, &lex.tokens[id2], cap2),
                            format_tok(w3, &lex.tokens[id3], cap3),
                        );
                        let combined_raw = format!("{w1} {w2} {w3}");
                        let fallback_edits = (edits_so_far + 1 + edits3).min(4);
                        let edits = crate::cnn_spelling::distance(input.as_bytes(), combined_raw.as_bytes(), 4).unwrap_or(fallback_edits);
                        let sc = score as f32;
                        split_cands.entry(combined_word)
                            .and_modify(|e| { if sc > e.0 { *e = (sc, edits, total_ch3); } })
                            .or_insert((sc, edits, total_ch3));
                    }
                }
            }

            for (combined_word, (score, edits, total_ch)) in split_cands {
                scored.push(ScoredCand {
                    sug: EnglishSuggestion {
                        word: combined_word,
                        score,
                        edits,
                        completed_chars: 0,
                    },
                    bayes_score: score,
                    ch_cost: total_ch,
                });
            }
        }
        let original_best = scored.iter().map(|r| r.sug.score).max_by(f32::total_cmp);
        let mut apostrophe_evidence = Vec::new();
        let mut restored = None;
        for form in apostrophes {
            let ids = lex.tokenize_with_units(&form.word).0;
            let mut context = context.clone();
            let mut score = 0.;
            for (step_idx, &id) in ids.iter().enumerate() {
                let lp = self.eval_log_probabilities(&context)?[id];
                score += if step_idx == 0 { lp - eng_log_mass } else { lp };
                context.rotate_left(1);
                context[31] = id;
            }
            let features = [(score - literal_score.unwrap_or(score)) as f64,
                (score - original_best.unwrap_or(score)) as f64,
                (form.count as f64).ln_1p() - (form.bare_count as f64).ln_1p()];
            if crate::cnn_spelling::accept_apostrophe(features) { restored = Some(form.word.clone()); }
            apostrophe_evidence.push(ApostropheEvidence { word: form.word.clone(), features, score });
        }
        let sentence_start = left.trim().is_empty() || is_sentence_start ||
            left.trim_end_matches([' ', '\t']).ends_with('\n');
        let mid_sentence_cap = cap1 && !sentence_start;
        // Sort by exact Bayes score (log P(w | left) - channel_cost + touch_adj) for autocorrection.
        scored.sort_by(|a, b| b.bayes_score.total_cmp(&a.bayes_score).then(a.sug.word.cmp(&b.sug.word)));
        let top_bayes_score = scored.first().map(|r| r.bayes_score);
        let min_cand_len = crate::cnn_spelling::minimum_candidate_length();
        let compute_bayes_log_odds = |rows: &[ScoredCand]| -> Option<f64> {
            let best = rows.first()?;
            let r_score = rows.iter().find(|r| {
                r.sug.word.len() >= min_cand_len && !r.sug.word.eq_ignore_ascii_case(&best.sug.word)
            })?.bayes_score;
            let mut seen_other: Vec<&str> = Vec::new();
            let max_other = r_score as f64;
            let mut sum_exp = 0.0f64;
            for r in &rows[1..] {
                if r.sug.word.len() < min_cand_len
                    || r.sug.word.eq_ignore_ascii_case(&best.sug.word)
                    || r.sug.word.eq_ignore_ascii_case(&input)
                {
                    continue;
                }
                if seen_other.iter().any(|w| w.eq_ignore_ascii_case(&r.sug.word)) {
                    continue;
                }
                seen_other.push(&r.sug.word);
                sum_exp += ((r.bayes_score as f64) - max_other).exp();
                if seen_other.len() >= 64 {
                    break;
                }
            }
            let lse = if sum_exp > 0.0 { max_other + sum_exp.ln() } else { max_other };
            Some((best.bayes_score as f64) - lse)
        };
        let mut revision_features: Option<[f64; 9]> = None;
        let correction = if let Some(right_str) = right {
            let mut right_words: Vec<String> = Vec::with_capacity(2);
            for raw_tok in right_str.split_whitespace().take(2) {
                let cleaned: String = raw_tok
                    .chars()
                    .take_while(|c| c.is_ascii_alphabetic() || *c == '\'' || *c == '’')
                    .collect();
                if cleaned.is_empty() {
                    break;
                }
                right_words.push(cleaned);
                if raw_tok.ends_with(['.', '?', '!', ',', ';', ':']) {
                    break;
                }
            }
            let mut right_ids: Vec<usize> = Vec::new();
            let mut valid_right = !right_words.is_empty();
            for rw in &right_words {
                let ids = lex.tokenize_with_units(rw).0;
                if ids.is_empty() || ids.iter().any(|&id| id == 0) {
                    valid_right = false;
                    break;
                }
                right_ids.extend(ids);
            }
            if !valid_right {
                return Ok(EnglishSuggestions { candidates: vec![], correction: None, known, literal_score, apostrophe_evidence: vec![], revision_features: None });
            }
            let score_right_from = |model: &mut Self, mut ctx: Vec<usize>| -> Result<f32, String> {
                let mut lp = 0.0f32;
                for &rid in &right_ids {
                    lp += model.eval_log_probabilities(&ctx)?[rid];
                    ctx.rotate_left(1);
                    ctx[31] = rid;
                }
                Ok(lp)
            };
            let base_right_lp = score_right_from(self, context.clone())?;
            let mut lit_pmi = 0.0f64;
            if literal_score.is_some() {
                let mut ctx = context.clone();
                for &cid in &lex.tokenize_with_units(&original).0 {
                    ctx.rotate_left(1);
                    ctx[31] = cid;
                }
                lit_pmi = (score_right_from(self, ctx)? - base_right_lp) as f64;
            }
            let mut rescored: Vec<(ScoredCand, f64, f32)> = Vec::with_capacity(8);
            for row in scored.iter() {
                if row.sug.completed_chars > 0 || row.sug.word.contains(' ') {
                    continue;
                }
                if rescored.iter().any(|(x, _, _)| x.sug.word.eq_ignore_ascii_case(&row.sug.word)) {
                    continue;
                }
                let mut ctx = context.clone();
                for &cid in &lex.tokenize_with_units(&row.sug.word).0 {
                    ctx.rotate_left(1);
                    ctx[31] = cid;
                }
                let pmi = (score_right_from(self, ctx)? - base_right_lp) as f64;
                let left_bayes = row.bayes_score;
                let mut updated = ScoredCand {
                    sug: row.sug.clone(),
                    bayes_score: row.bayes_score + pmi as f32,
                    ch_cost: row.ch_cost,
                };
                updated.sug.score = updated.bayes_score;
                rescored.push((updated, pmi, left_bayes));
                if rescored.len() >= 8 {
                    break;
                }
            }
            rescored.sort_by(|a, b| b.0.bayes_score.total_cmp(&a.0.bayes_score).then(a.0.sug.word.cmp(&b.0.sug.word)));
            if let Some((best, best_pmi, best_left_bayes)) = rescored.first() {
                let runner_left = scored.iter().find(|r| !r.sug.word.eq_ignore_ascii_case(&best.sug.word))
                    .map(|r| (r.bayes_score, r.sug.edits, r.sug.completed_chars, r.sug.word.as_str(), r.ch_cost));
                let left_blo = compute_bayes_log_odds(&scored);
                let left_ch_margin = runner_left.map(|(_, _, _, _, rch)| rch - best.ch_cost).unwrap_or(20.0);
                let left_logit = crate::cnn_spelling::accept_logit(
                    &input, known, &best.sug.word, best.sug.completed_chars,
                    *best_left_bayes, best.sug.edits, runner_left, literal_score,
                    mid_sentence_cap, best.ch_cost, left_ch_margin, left_blo, has_touch,
                ).unwrap_or(-10.0);
                let pmi_over_lit = if known { *best_pmi - lit_pmi } else { 0.0 };
                let pmi_margin = rescored.get(1).map(|(_, rpmi, _)| *best_pmi - *rpmi).unwrap_or(*best_pmi);
                let joint_rows: Vec<ScoredCand> = rescored.iter().map(|(r, _, _)| ScoredCand {
                    sug: r.sug.clone(), bayes_score: r.bayes_score, ch_cost: r.ch_cost,
                }).collect();
                let joint_blo = compute_bayes_log_odds(&joint_rows).unwrap_or(20.0).clamp(-20.0, 20.0);
                let joint_sol = literal_score
                    .map(|ls| ((*best_left_bayes as f64) + best.ch_cost - (ls as f64)) + pmi_over_lit)
                    .unwrap_or(0.0);
                let typed_scowl = if crate::cnn_spelling::dictionary_contains(&input) { 1.0 } else { 0.0 };
                let feats = [
                    left_logit.clamp(-20.0, 20.0),
                    if known { 1.0 } else { 0.0 },
                    typed_scowl,
                    right_words.len() as f64,
                    best_pmi.clamp(-20.0, 20.0),
                    pmi_over_lit.clamp(-20.0, 20.0),
                    pmi_margin.clamp(-20.0, 20.0),
                    joint_blo,
                    joint_sol.clamp(-20.0, 20.0),
                ];
                revision_features = Some(feats);
                let best_word = best.sug.word.clone();
                let accepted = !(cap1 && best.sug.edits >= 2 && !known) && crate::cnn_spelling::accept_revision(feats);
                scored = joint_rows;
                if accepted { Some(best_word) } else { None }
            } else {
                None
            }
        } else {
            scored.first().filter(|best| {
                if cap1 && best.sug.edits >= 2 && !known {
                    return false;
                }
                let runner = scored.iter().find(|r| {
                    r.sug.word.len() >= min_cand_len && !r.sug.word.eq_ignore_ascii_case(&best.sug.word)
                })
                    .map(|r| (r.bayes_score, r.sug.edits, r.sug.completed_chars, r.sug.word.as_str(), r.ch_cost));
                let bayes_log_odds = compute_bayes_log_odds(&scored);
                let best_ch = best.ch_cost;
                let ch_margin = runner
                    .map(|(_, _, _, _, rch)| rch - best_ch)
                    .unwrap_or(20.0);
                crate::cnn_spelling::accept(&input, known, &best.sug.word, best.sug.completed_chars,
                    best.bayes_score, best.sug.edits, runner, literal_score, mid_sentence_cap, best_ch, ch_margin, bayes_log_odds, has_touch)
            }).map(|best| best.sug.word.clone())
        };
        // Preserve top prefix completions by LM probability alongside exact-Bayes ranking
        // so tap-to-complete stays accessible without letting completions crowd out typo repairs.
        let mut top_completions: Vec<(f32, EnglishSuggestion)> = scored
            .iter()
            .filter(|s| s.sug.completed_chars > 0)
            .map(|s| {
                let mut sug = s.sug.clone();
                sug.score = s.bayes_score;
                (s.sug.score, sug)
            })
            .collect();
        top_completions.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.word.cmp(&b.1.word)));
        let top_completions: Vec<EnglishSuggestion> = top_completions.into_iter().take(3).map(|(_, s)| s).collect();

        let mut ranked: Vec<EnglishSuggestion> = scored
            .into_iter()
            .map(|mut s| {
                s.sug.score = s.bayes_score;
                s.sug
            })
            .collect();
        for evidence in &apostrophe_evidence {
            ranked.insert(0, EnglishSuggestion { word: evidence.word.clone(),
                score: evidence.score, edits: 1, completed_chars: 0 });
        }
        ranked.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.word.cmp(&b.word)));
        if let Some(word) = &restored {
            if let Some(index) = ranked.iter().position(|r| &r.word == word) { ranked[..=index].rotate_right(1); }
        }
        let case_restoration = correction.as_ref().is_some_and(|w| w.eq_ignore_ascii_case(&original));
        let channel = if right.is_none() && restored.is_none() && !case_restoration && original.replace('’', "'").eq_ignore_ascii_case(&input) {
            lex.channel.correction_with_sub(left, &input, &logp, &sub_table, has_touch)?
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
        let mut correction = if right.is_some() {
            correction.map(|word| surface(&word))
        } else {
            restored.or(channel).or(correction).map(|word| surface(&word))
        };
        // Exact disjoint open-vocabulary Bayes fallback for verified SCOWL OOV words
        // (e.g. emulator, decoder, hallucination, negligible, sucks) when KBLM03 has no
        // accepted repair and the typed token is not itself a verified dictionary word.
        if right.is_none()
            && correction.is_none()
            && !known
            && !crate::cnn_spelling::dictionary_contains(&input)
            && !lex.channel.contains(&input)
            && !(cap1 && !sentence_start)
        {
            let log_in_vocab_scale = lex.channel.log_in_vocab_scale();
            let mut oov_rows: Vec<(ScoredCand, bool)> = Vec::new();
            for (word, ids, log_uni, edits) in lex.channel.unified_weighted_matches(&input, &sub_table, has_touch)? {
                if word == input.as_str() {
                    continue;
                }
                let completion = word.starts_with(&input);
                let completed_chars = if completion { word.len() - input.len() } else { 0 };
                let eff_edits = if completion { 0 } else { edits };
                let ch_cost = lex.channel.edit_cost_with_sub(&input, word, &sub_table);
                let (raw_lm, is_oov) = if !ids.is_empty() {
                    let id = ids.iter().copied().max_by(|&a, &b| logp[a].total_cmp(&logp[b]).then(b.cmp(&a))).unwrap();
                    (log_in_vocab_scale + logp[id] - eng_log_mass, false)
                } else {
                    (log_uni, true)
                };
                let bayes_score = raw_lm - (ch_cost as f32);
                let mut w_str = word.to_owned();
                if should_cap {
                    if let Some(first) = w_str.chars().next() {
                        if first.is_ascii_lowercase() {
                            w_str[..1].make_ascii_uppercase();
                        }
                    }
                }
                oov_rows.push((
                    ScoredCand {
                        sug: EnglishSuggestion {
                            word: w_str,
                            score: bayes_score,
                            edits: eff_edits,
                            completed_chars,
                        },
                        bayes_score,
                        ch_cost,
                    },
                    is_oov,
                ));
            }
            oov_rows.sort_by(|a, b| b.0.bayes_score.total_cmp(&a.0.bayes_score).then(a.0.sug.word.cmp(&b.0.sug.word)));
            if let Some((best, is_oov)) = oov_rows.first() {
                // Exact Bayes argmax over single words ∪ Tier-1 multi-word splits:
                // an OOV word can only win if it beats the best Tier-1 hypothesis (including splits).
                if *is_oov && top_bayes_score.is_none_or(|t1| best.bayes_score > t1 + log_in_vocab_scale) {
                    let only_rows: Vec<ScoredCand> = oov_rows.iter().map(|(r, _)| ScoredCand {
                        sug: r.sug.clone(),
                        bayes_score: r.bayes_score,
                        ch_cost: r.ch_cost,
                    }).collect();
                    let runner = only_rows.iter().find(|r| {
                        r.sug.word.len() >= min_cand_len && !r.sug.word.eq_ignore_ascii_case(&best.sug.word)
                    }).map(|r| (r.bayes_score, r.sug.edits, r.sug.completed_chars, r.sug.word.as_str(), r.ch_cost));
                    let blo = compute_bayes_log_odds(&only_rows);
                    let ch_margin = runner.map(|(_, _, _, _, rch)| rch - best.ch_cost).unwrap_or(20.0);
                    let oov_thr = lex.channel.oov_threshold();
                    let accepted = !(cap1 && best.sug.edits >= 2)
                        && crate::cnn_spelling::accept_logit(
                            &input, false, &best.sug.word, best.sug.completed_chars,
                            best.bayes_score, best.sug.edits, runner, None,
                            mid_sentence_cap, best.ch_cost, ch_margin, blo, has_touch,
                        ).is_some_and(|logit| 1.0 / (1.0 + (-logit).exp()) >= oov_thr);
                    if !ranked.iter().any(|r| r.word.eq_ignore_ascii_case(&best.sug.word)) {
                        ranked.insert(0, best.sug.clone());
                    }
                    if accepted {
                        correction = Some(best.sug.word.clone());
                    }
                }
            }
        }
        let literal_is_competitive = literal_score.is_some_and(|score|
            top_bayes_score.is_none_or(|best| score >= best));
        if right.is_none() && correction.is_none() && known && (cap1 || sentence_start || literal_is_competitive) {
            let cased = surface(&input);
            if cased != original && cased.eq_ignore_ascii_case(&original) {
                correction = Some(cased);
            }
        }
        ranked.truncate(limit);
        if limit > 3 {
            let missing_comps: Vec<EnglishSuggestion> = top_completions
                .into_iter()
                .filter(|comp| !ranked.iter().any(|r| r.word.eq_ignore_ascii_case(&comp.word)))
                .take(limit - 3)
                .collect();
            if !missing_comps.is_empty() {
                let keep = limit.saturating_sub(missing_comps.len());
                ranked.truncate(keep);
                ranked.extend(missing_comps);
            }
        }
        for row in &mut ranked { row.word = surface(&row.word); }
        if let Some(word) = &correction {
            if let Some(index) = ranked.iter().position(|r| &r.word == word) {
                ranked[..=index].rotate_right(1);
            } else {
                ranked.insert(0, EnglishSuggestion { word: word.clone(),
                    score: literal_score.unwrap_or(0.), edits: 0, completed_chars: 0 });
                ranked.truncate(limit);
            }
        }
        Ok(EnglishSuggestions { candidates: ranked, correction, known, literal_score, apostrophe_evidence, revision_features })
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

