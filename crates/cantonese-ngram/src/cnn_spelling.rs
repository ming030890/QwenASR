//! Bounded spelling candidates from the shared LM vocabulary, without another word list.

#[derive(serde::Deserialize)]
struct AcceptancePolicy {
    means: Vec<f64>,
    scales: Vec<f64>,
    w1: Vec<Vec<f64>>,
    b1: [f64; 24],
    w2: [f64; 24],
    b2: f64,
    threshold: f64,
    margin_cap: f64,
    minimum_observed_length: usize,
    minimum_candidate_length: usize,
    preserve_known_words: bool,
}

fn policy() -> &'static AcceptancePolicy {
    static POLICY: std::sync::OnceLock<AcceptancePolicy> = std::sync::OnceLock::new();
    POLICY.get_or_init(|| {
        let policy: AcceptancePolicy = serde_json::from_str(include_str!("english_acceptance.json"))
            .expect("Invalid compiled English acceptance policy");
        let inputs = policy.means.len();
        assert!(matches!(inputs, 20 | 22 | 24 | 25 | 26 | 27) && policy.scales.len() == inputs &&
            policy.w1.len() == 24 && policy.w1.iter().all(|row| row.len() == inputs) &&
            policy.scales.iter().all(|v| v.is_finite() && *v > 0.0),
            "Invalid compiled acceptance feature dimensions");
        policy
    })
}

/// Fitted margin cap from the compiled acceptance policy.
pub fn margin_cap() -> f64 {
    policy().margin_cap
}

/// Minimum candidate length eligible for autocorrection from the compiled policy.
pub fn minimum_candidate_length() -> usize {
    policy().minimum_candidate_length
}

/// 2-layer FFN acceptance policy trained on real and synthetic typo data with
/// learned edit costs, length interactions, dictionary evidence, mid-sentence
/// capitalization, and character-channel edit cost.
pub fn accept(
    typed: &str,
    known: bool,
    word: &str,
    completed: usize,
    score: f32,
    edits: u8,
    runner: Option<(f32, u8, usize, &str, f64)>,
    literal: Option<f32>,
    mid_sentence_cap: bool,
    channel_cost: f64,
    channel_cost_margin: f64,
    bayes_log_odds: Option<f64>,
    has_touch: bool,
) -> bool {
    if word.eq_ignore_ascii_case(typed) && word != typed {
        return true;
    }
    let Some(logit) = accept_logit(
        typed, known, word, completed, score, edits, runner, literal,
        mid_sentence_cap, channel_cost, channel_cost_margin, bayes_log_odds, has_touch,
    ) else {
        return false;
    };
    1.0 / (1.0 + (-logit).exp()) >= policy().threshold
}

pub fn accept_logit(
    typed: &str,
    known: bool,
    word: &str,
    completed: usize,
    score: f32,
    edits: u8,
    runner: Option<(f32, u8, usize, &str, f64)>,
    literal: Option<f32>,
    mid_sentence_cap: bool,
    channel_cost: f64,
    channel_cost_margin: f64,
    bayes_log_odds: Option<f64>,
    has_touch: bool,
) -> Option<f64> {
    let policy = policy();
    if (known && (policy.preserve_known_words || literal.is_none())) ||
        typed.len() < policy.minimum_observed_length || word.len() < policy.minimum_candidate_length {
        return None;
    }

    let is_split = word.contains(' ');
    // Exact Bayes score = raw_lm - channel_cost (+ touch_adj), so raw_lm = score + channel_cost.
    let raw_score = (score as f64) + channel_cost;

    let (raw_margin, pen_margin, edit_margin) = match runner {
        Some((r_score, r_edits, r_completed, _r_word, r_channel_cost)) => {
            let r_raw = (r_score as f64) + r_channel_cost;
            let best_eff = if completed > 0 { completed } else { edits as usize } as i32;
            let runner_eff = if r_completed > 0 { r_completed } else { r_edits as usize } as i32;
            let pm = bayes_log_odds
                .unwrap_or(score as f64 - r_score as f64)
                .clamp(-policy.margin_cap, policy.margin_cap);
            (
                (raw_score - r_raw).min(policy.margin_cap),
                pm,
                (runner_eff - best_eff).clamp(-4, 4) as f64,
            )
        }
        None => (policy.margin_cap, policy.margin_cap, 4.0),
    };

    let lit_score = literal.unwrap_or(0.0) as f64;
    let score_over_lit = literal.map(|s| raw_score - s as f64).unwrap_or(0.0);
    let len_typed = typed.len() as f64;
    let len_word = word.len() as f64;
    let len_diff = (typed.len().abs_diff(word.len())) as f64;
    let edit_ratio = (edits as f64) / len_typed.max(1.0);

    let mut adj = 0.0;
    let mut non_adj = 0.0;
    let mut swap = 0.0;
    let mut extra = 0.0;
    let mut missing = 0.0;

    let typed_b = typed.as_bytes();
    let word_b = word.as_bytes();
    if typed_b.len() == word_b.len() {
        let mut diff_count = 0;
        let mut a_adj = 0.0;
        let mut a_non_adj = 0.0;
        for (&a, &b) in typed_b.iter().zip(word_b.iter()) {
            let al = a.to_ascii_lowercase();
            let bl = b.to_ascii_lowercase();
            if al != bl {
                diff_count += 1;
                if qwerty_adjacent(al, bl) {
                    a_adj += 1.0;
                } else {
                    a_non_adj += 1.0;
                }
            }
        }
        if diff_count == edits as usize {
            adj = a_adj;
            non_adj = a_non_adj;
        } else {
            swap = edits as f64;
            non_adj = word_b.iter().filter(|b| !typed_b.contains(b)).count() as f64;
        }
    } else {
        if typed_b.len() > word_b.len() {
            extra = 1.0;
        } else {
            missing = 1.0;
        }
    }

    let first_diff = if !typed_b.is_empty() && !word_b.is_empty() && typed_b[0].to_ascii_lowercase() != word_b[0].to_ascii_lowercase() { 1.0 } else { 0.0 };
    let is_space_split = if is_split { 1.0 } else { 0.0 };
    let apostrophe_feat = if typed.contains('\'') || typed.contains('’') { 1.0 } else { 0.0 };
    let completed_feat = completed as f64;

    let values = [
        raw_score,
        lit_score,
        score_over_lit,
        raw_margin,
        pen_margin,
        if known { 1.0 } else { 0.0 },
        len_typed,
        len_word,
        len_diff,
        edits as f64,
        edit_ratio,
        adj,
        non_adj,
        swap,
        extra,
        missing,
        first_diff,
        is_space_split,
        apostrophe_feat,
        completed_feat,
        if policy.means.len() >= 22 && dictionary_contains(&typed.replace('’', "'").to_ascii_lowercase()) { 1.0 } else { 0.0 },
        if policy.means.len() >= 22 && {
            let lower = word.to_ascii_lowercase();
            if is_split { lower.split(' ').all(dictionary_contains) } else { dictionary_contains(&lower) }
        } { 1.0 } else { 0.0 },
        if mid_sentence_cap { 1.0 } else { 0.0 },
        channel_cost.clamp(0.0, policy.margin_cap),
        channel_cost_margin.clamp(-policy.margin_cap, policy.margin_cap),
        edit_margin,
        if has_touch { 1.0 } else { 0.0 },
    ];

    let mut hidden = policy.b1;
    for i in 0..24 {
        for j in 0..policy.means.len() {
            hidden[i] += policy.w1[i][j] * (values[j] - policy.means[j]) / policy.scales[j];
        }
        if hidden[i] < 0.0 {
            hidden[i] = 0.0;
        }
    }
    let logit = policy.b2 + (0..24).map(|i| hidden[i] * policy.w2[i]).sum::<f64>();
    Some(logit)
}

/// Calibrated 9-feature right-context revision acceptance (fitted on quarantined full sentences).
pub fn accept_revision(features: [f64; 9]) -> bool {
    #[derive(serde::Deserialize)]
    struct RevPolicy { means: [f64; 9], scales: [f64; 9], weights: [f64; 10], threshold: f64 }
    static REV_POLICY: std::sync::OnceLock<RevPolicy> = std::sync::OnceLock::new();
    let p = REV_POLICY.get_or_init(|| serde_json::from_str(include_str!("english_revision_acceptance.json"))
        .expect("Invalid English revision acceptance policy"));
    let z = p.weights[0] + (0..9).map(|i| p.weights[i + 1] * (features[i] - p.means[i]) / p.scales[i]).sum::<f64>();
    1.0 / (1.0 + (-z).exp()) >= p.threshold
}

/// A spelling feature, never a blanket veto or an automatic replacement rule.
/// Pinned SCOWL-derived forms and their notices are bundled with the policy.
pub fn dictionary_contains(word: &str) -> bool {
    let bin = crate::ENGLISH_UNIFIED_BIN;
    let target = word.as_bytes();
    if target.is_empty() || target.len() > 64 {
        return false;
    }
    let total_words = u32::from_le_bytes([bin[0], bin[1], bin[2], bin[3]]) as usize;
    let num_blocks = u32::from_le_bytes([bin[4], bin[5], bin[6], bin[7]]) as usize;
    let data_base = 8 + num_blocks * 4;
    let data = &bin[data_base..];
    let block_offset = |b: usize| -> usize {
        let idx = 8 + b * 4;
        u32::from_le_bytes([bin[idx], bin[idx + 1], bin[idx + 2], bin[idx + 3]]) as usize
    };
    let first_word = |b: usize| -> &[u8] {
        let off = block_offset(b);
        let len = data[off + 2] as usize;
        &data[off + 3..off + 3 + len]
    };
    let mut lo = 0usize;
    let mut hi = num_blocks;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if first_word(mid) <= target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo == 0 {
        return false;
    }
    let b = lo - 1;
    let count = (total_words - b * 32).min(32);
    let mut pos = block_offset(b);
    let mut buf = [0u8; 64];
    for _ in 0..count {
        let flags = data[pos];
        let common = data[pos + 1] as usize;
        let suffix_len = data[pos + 2] as usize;
        pos += 3;
        let len = common + suffix_len;
        buf[common..len].copy_from_slice(&data[pos..pos + suffix_len]);
        pos += suffix_len;
        if (flags & 0x02) != 0 && (flags & 0x04) == 0 {
            pos += 8;
        }
        if (flags & 0x08) != 0 {
            pos += 8;
        }
        match buf[..len].cmp(target) {
            std::cmp::Ordering::Equal => return (flags & 0x11) != 0,
            std::cmp::Ordering::Greater => return false,
            std::cmp::Ordering::Less => {}
        }
    }
    false
}

pub fn canonical(word: &str) -> Option<String> {
    let word = word.replace('’', "'").to_ascii_lowercase();
    (!word.is_empty() && word.len() <= 32 && word.bytes().all(|c| c.is_ascii_lowercase() || c == b'\''))
        .then_some(word)
}

#[derive(serde::Deserialize)]
pub struct ApostropheForm { pub word: String, pub count: usize, pub bare_count: usize }

/// Forms and ambiguity evidence attested only on TRAIN prompts.
pub fn apostrophe_forms(input: &str) -> impl Iterator<Item = &'static ApostropheForm> + '_ {
    static FORMS: std::sync::OnceLock<Vec<ApostropheForm>> = std::sync::OnceLock::new();
    FORMS.get_or_init(|| serde_json::from_str(include_str!("english_apostrophe_forms.json"))
        .expect("Invalid apostrophe surface forms")).iter()
        .filter(move |form| form.word.bytes().filter(|&b| b != b'\'').eq(input.bytes()))
}

pub fn accept_apostrophe(features: [f64; 3]) -> bool {
    #[derive(serde::Deserialize)]
    struct Policy { means: [f64; 3], scales: [f64; 3], weights: [f64; 4], threshold: f64 }
    static POLICY: std::sync::OnceLock<Policy> = std::sync::OnceLock::new();
    let p = POLICY.get_or_init(|| serde_json::from_str(include_str!("english_apostrophe_acceptance.json"))
        .expect("Invalid apostrophe acceptance policy"));
    let z = p.weights[0] + (0..3).map(|i| p.weights[i+1]*(features[i]-p.means[i])/p.scales[i]).sum::<f64>();
    1. / (1. + (-z).exp()) >= p.threshold
}

/// Optimal string alignment: insertion, deletion, substitution, adjacent swap.
pub fn distance(input: &[u8], word: &[u8], radius: usize) -> Option<u8> {
    let len_diff = input.len().abs_diff(word.len());
    if input.is_empty() || input.len() > 32 || word.len() > 32 || len_diff > radius {
        return None;
    }
    let mut previous = [0u8; 33];
    let mut before_previous = [0u8; 33];
    for j in 0..=input.len() { previous[j] = j as u8; }
    for (i, &letter) in word.iter().enumerate() {
        let mut current = [0u8; 33];
        current[0] = (i + 1) as u8;
        for j in 1..=input.len() {
            current[j] = (previous[j] + 1).min(current[j - 1] + 1)
                .min(previous[j - 1] + u8::from(letter != input[j - 1]));
            if i > 0 && j > 1 && letter == input[j - 2] && word[i - 1] == input[j - 1] {
                current[j] = current[j].min(before_previous[j - 2] + 1);
            }
        }
        if *current[..=input.len()].iter().min().unwrap() as usize > radius { return None; }
        before_previous = previous;
        previous = current;
    }
    (previous[input.len()] as usize <= radius).then_some(previous[input.len()])
}

pub fn qwerty_adjacent(a: u8, b: u8) -> bool {
    let a = a.to_ascii_lowercase();
    let b = b.to_ascii_lowercase();
    if a == b { return false; }
    if a == b' ' { return matches!(b, b'c' | b'v' | b'b' | b'n' | b'm'); }
    if b == b' ' { return matches!(a, b'c' | b'v' | b'b' | b'n' | b'm'); }
    const ROWS: [&[u8]; 3] = [b"qwertyuiop", b"asdfghjkl", b"zxcvbnm"];
    let pos = |c: u8| -> Option<(usize, usize)> {
        for (r, row) in ROWS.iter().enumerate() {
            if let Some(col) = row.iter().position(|&k| k == c) {
                return Some((r, col));
            }
        }
        None
    };
    match (pos(a), pos(b)) {
        (Some((r1, c1)), Some((r2, c2))) => a != b && r1.abs_diff(r2) <= 1 && c1.abs_diff(c2) <= 1,
        _ => false,
    }
}

#[allow(dead_code)]
pub fn edit_penalty(input: &[u8], word: &[u8], edits: u8) -> f32 {
    if edits == 0 {
        return 0.0;
    }
    // Five existing operation costs fitted on recorded TRAIN typos; fixed on
    // selection before evaluation. See keyboard EDIT_POSITION_COSTS.md.
    const NEIGHBOR: f32 = 0.574436466482213;
    const OTHER: f32 = 3.7162379435897606;
    const SWAP: f32 = 0.9146548439690982;
    const EXTRA: f32 = 4.541078382355206;
    const MISSING: f32 = 1.9126156502899054;
    let len_diff = input.len().abs_diff(word.len());
    let mut cost;
    if len_diff == 0 {
        let mut adj = 0;
        let mut non_adj = 0;
        for (&a, &b) in input.iter().zip(word.iter()) {
            if a != b {
                if qwerty_adjacent(a, b) {
                    adj += 1;
                } else {
                    non_adj += 1;
                }
            }
        }
        if (adj + non_adj) as u8 == edits {
            cost = adj as f32 * NEIGHBOR + non_adj as f32 * OTHER;
        } else {
            // Transposition or alternation error (e.g. teh -> the, thses -> these)
            let foreign_count = word.iter().filter(|b| !input.contains(b)).count();
            cost = edits as f32 * SWAP + foreign_count as f32 * OTHER;
        }
    } else {
        // Candidate generation bounds length difference to one. Keep the
        // original 4.5 surcharge for each further edit in this branch.
        let base = if input.len() > word.len() { EXTRA } else { MISSING };
        return base + edits.saturating_sub(1) as f32 * 4.5;
    }
    if edits >= 2 {
        cost += (edits - 1) as f32 * 3.0;
    }
    cost
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dictionary_feature_is_sorted_and_supports_affixed_spelling_evidence() {
        let words: Vec<_> = include_str!("english_valid_words.txt").lines().collect();
        assert!(words.len() > 100_000);
        assert!(words.windows(2).all(|pair| pair[0] < pair[1]));
        for word in ["keyboard", "keyboards", "is", "typo"] {
            assert!(dictionary_contains(word), "{word}");
        }
        for input in ["", "keyboarrdds", "report_v2.csv", "name@example.com"] {
            assert!(!dictionary_contains(input), "{input}");
        }
    }

    #[test]
    fn restores_only_attested_missing_apostrophes_with_calibrated_evidence() {
        let input = canonical("DONT").unwrap();
        let forms: Vec<_> = apostrophe_forms(&input).collect();
        assert_eq!(forms.len(), 1);
        assert_eq!(forms[0].word, "don't");
        assert!(forms[0].count > 0);
        assert!(apostrophe_forms("don't").next().is_none());
        assert!(apostrophe_forms("dnot").next().is_none());
        assert!(accept_apostrophe([1., 3., 2.]));
        assert!(!accept_apostrophe([-12., -10., -2.]));
    }

    #[test]
    fn learned_acceptance_compares_the_literal_and_never_automatically_completes() {
        assert!(accept("teh", false, "the", 0, -5., 1, Some((-15., 1, 0, "tea", 3.5)), None, false, 1.5, 2.0, Some(10.0), false));
        assert!(!accept("name", true, "word", 0, -5., 1, Some((-15., 1, 0, "ward", 4.5)), Some(-1.), false, 4.0, 0.5, Some(10.0), false));
        assert!(accept("hou", true, "you", 0, -3., 1, Some((-15., 1, 0, "how", 3.5)), Some(-15.), false, 2.0, 1.5, Some(12.0), false));
        assert!(!accept("hou", true, "you", 0, -3., 1, Some((-15., 1, 0, "how", 3.5)), None, false, 2.0, 1.5, Some(12.0), false));
        assert!(!accept("hel", false, "hello", 2, -11., 2, Some((-21., 0, 0, "help", 6.5)), None, false, 6.0, 0.5, Some(10.0), false));
        assert!(!accept("name", false, "word", 0, -20., 1, Some((-20.1, 1, 0, "ward", 4.5)), None, false, 4.0, 0.5, Some(0.1), false));
        assert!(!accept("a", false, "and", 0, -1., 0, Some((-20., 0, 0, "any", 8.0)), None, false, 8.0, 0.0, Some(19.0), false));
    }
    #[test]
    fn fitted_costs_preserve_operation_order_without_a_position_prior() {
        assert_eq!(edit_penalty(b"game", b"game", 0), 0.);
        let neighbor = edit_penalty(b"gwme", b"game", 1);
        assert_eq!(neighbor, edit_penalty(b"fame", b"game", 1));
        assert!(neighbor < edit_penalty(b"gpme", b"game", 1));
        assert!(edit_penalty(b"keybord", b"keyboard", 1) <
            edit_penalty(b"keyboarrd", b"keyboard", 1));
        assert!(edit_penalty(b"wroldd", b"world", 2) >
            edit_penalty(b"worldd", b"world", 1));
    }

    #[test]
    fn generates_real_typo_operations_with_a_bounded_radius() {
        for (typed, word, edits) in [("yiu", "you", 1), ("teh", "the", 1),
            ("helllo", "hello", 1), ("keybord", "keyboard", 1), ("briken", "broken", 1),
            ("recieve", "receive", 1), ("wroldd", "world", 2)] {
            assert_eq!(distance(typed.as_bytes(), word.as_bytes(), 2), Some(edits), "{typed}");
        }
        assert_eq!(distance(b"yiu", b"keyboard", 2), None);
        assert_eq!(distance(b"wroldd", b"world", 1), None);
        assert_eq!(canonical("DON’T"), Some("don't".into()));
        assert_eq!(canonical("name@example.com"), None);
        assert_eq!(canonical("中文"), None);
    }
}
