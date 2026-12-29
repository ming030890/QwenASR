//! KBLM03 neural language model wrapper and batched sequence scorer.
use crate::TokenPrediction;

pub enum NeuralLanguageModel {
    Kblm(crate::kblm::KblmLanguageModel),
}

impl NeuralLanguageModel {
    pub fn has_byte_fallback(&self) -> bool {
        true
    }
    pub fn tokenize(&self, text: &str) -> Vec<usize> {
        let Self::Kblm(m) = self;
        m.tokenize_with_units(text).0
    }
    pub fn tokenize_with_units(&self, text: &str) -> (Vec<usize>, usize) {
        let Self::Kblm(m) = self;
        m.tokenize_with_units(text)
    }
    pub fn token(&self, id: usize) -> Option<&str> {
        let Self::Kblm(m) = self;
        m.token(id)
    }
    pub fn vocabulary_size(&self) -> usize {
        let Self::Kblm(m) = self;
        m.vocabulary_size()
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        crate::kblm::KblmLanguageModel::from_bytes(bytes).map(Self::Kblm)
    }
    pub fn set_include_bos(&mut self, include: bool) {
        let Self::Kblm(m) = self;
        m.set_include_bos(include);
    }
    pub fn shares_weights(&self, other: &Self) -> bool {
        let (Self::Kblm(a), Self::Kblm(b)) = (self, other);
        a.shares_weights(b)
    }
    pub fn english_log_mass(&self, logp: &[f32]) -> f64 {
        let Self::Kblm(m) = self;
        m.english_log_mass(logp)
    }
    pub fn minimum_context_tokens(&self) -> usize {
        0
    }
    pub fn supports_context(&self, ids: &[usize]) -> bool {
        let Self::Kblm(m) = self;
        ids.len() <= 33 && ids.iter().all(|&id| id < m.vocabulary_size())
    }
    pub fn token_id(&self, token: &str) -> Option<usize> {
        let Self::Kblm(m) = self;
        m.token_id(token)
    }
    pub fn supports_candidate(&self, _ids: &[usize], id: usize) -> bool {
        let Self::Kblm(m) = self;
        id >= 8 && id < m.vocabulary_size()
    }
    pub fn context(&self, left: &str, _right: &str) -> Vec<usize> {
        let Self::Kblm(m) = self;
        m.context(left)
    }
    pub fn context_lengths(&self) -> (usize, usize) {
        (32, 0)
    }
    pub fn scores(&mut self, ids: &[usize], candidates: &[usize]) -> Result<Vec<f32>, String> {
        let Self::Kblm(m) = self;
        m.scores(ids, candidates)
    }
    pub fn predict(
        &mut self,
        left: &str,
        _right: &str,
        limit: usize,
    ) -> Result<Vec<TokenPrediction>, String> {
        let Self::Kblm(m) = self;
        m.predict(left, "", limit)
    }
    pub fn rank(
        &mut self,
        left: &str,
        right: &str,
        candidates: &[String],
    ) -> Result<Vec<usize>, String> {
        let scores = score_sequences(self, left, right, candidates)?;
        let mut order: Vec<_> = (0..candidates.len()).collect();
        order.sort_by(|&a, &b| scores[b].log_probability.total_cmp(&scores[a].log_probability).then(a.cmp(&b)));
        Ok(order)
    }
    pub fn completions(&mut self, left: &str, prefix: &str, limit: usize) -> Result<Vec<TokenPrediction>, String> {
        let Self::Kblm(m) = self;
        m.completions(left, prefix, limit)
    }
    pub fn generate_english_candidates(&self, typed: &str) -> Result<Option<crate::cnn::EnglishCandidatePool>, String> {
        let Self::Kblm(m) = self;
        m.generate_english_candidates(typed)
    }
    pub fn generate_english_candidates_with_touch(
        &self,
        typed: &str,
        geometry: &[f32],
        points: &[f32],
    ) -> Result<Option<crate::cnn::EnglishCandidatePool>, String> {
        let Self::Kblm(m) = self;
        m.generate_english_candidates_with_touch(typed, geometry, points)
    }
    pub fn rank_english_candidates(
        &mut self,
        left: &str,
        pool: Option<crate::cnn::EnglishCandidatePool>,
        limit: usize,
    ) -> Result<crate::cnn::EnglishSuggestions, String> {
        let Self::Kblm(m) = self;
        m.rank_english_candidates(left, pool, limit, None)
    }
    pub fn english_suggestions(&mut self, left: &str, typed: &str, limit: usize) -> Result<crate::cnn::EnglishSuggestions, String> {
        let Self::Kblm(m) = self;
        m.english_suggestions(left, typed, limit)
    }
    pub fn english_suggestions_with_touch(
        &mut self,
        left: &str,
        typed: &str,
        limit: usize,
        touch: Option<&crate::touch::TouchScorer>,
    ) -> Result<crate::cnn::EnglishSuggestions, String> {
        let Self::Kblm(m) = self;
        m.english_suggestions_with_touch(left, typed, limit, touch)
    }
    pub fn english_suggestions_with_coords(
        &mut self,
        left: &str,
        typed: &str,
        limit: usize,
        geometry: &[f32],
        points: &[f32],
        touch: Option<&crate::touch::TouchScorer>,
    ) -> Result<crate::cnn::EnglishSuggestions, String> {
        let Self::Kblm(m) = self;
        m.english_suggestions_with_coords(left, typed, limit, geometry, points, touch)
    }
    pub fn reconsider_english_with_coords(
        &mut self,
        left: &str,
        typed: &str,
        right: &str,
        limit: usize,
        geometry: &[f32],
        points: &[f32],
        touch: Option<&crate::touch::TouchScorer>,
    ) -> Result<crate::cnn::EnglishSuggestions, String> {
        let Self::Kblm(m) = self;
        m.reconsider_english_with_coords(left, typed, right, limit, geometry, points, touch)
    }
    pub fn swipe_suggestions(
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
        let Self::Kblm(m) = self;
        m.swipe_suggestions(encoder, left, points_xyt, centers_xy, force_cap, caps_lock, auto_cap, cfg, limit)
    }
    pub fn swipe_suggestions_from_posteriors(
        &mut self,
        left: &str,
        ctc_logp: &[f32; crate::swipe::NUM_FRAMES * crate::swipe::NUM_CTC_CLASSES],
        start_logp: &[f32; 26],
        end_logp: &[f32; 26],
        force_cap: bool,
        caps_lock: bool,
        auto_cap: bool,
        cfg: &crate::swipe::SwipeDecodeConfig,
        limit: usize,
    ) -> Result<Vec<crate::swipe::SwipeCandidate>, String> {
        let Self::Kblm(m) = self;
        m.swipe_suggestions_from_posteriors(left, ctc_logp, start_logp, end_logp, force_cap, caps_lock, auto_cap, cfg, limit)
    }
    pub fn swipe_suggestions_from_cached_logp(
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
        let Self::Kblm(m) = self;
        m.swipe_suggestions_from_cached_logp(left, cached_logp, ctc_logp, start_logp, end_logp, force_cap, caps_lock, auto_cap, cfg, limit)
    }
    pub fn log_probabilities_for_many(&mut self, requests: &[(Vec<usize>, Vec<usize>)]) -> Result<Vec<Vec<f32>>, String> {
        let Self::Kblm(m) = self;
        m.log_probabilities_for_many(requests)
    }
    pub fn log_probabilities_for(&mut self, ids: &[usize], targets: &[usize]) -> Result<Vec<f32>, String> {
        let Self::Kblm(m) = self;
        m.log_probabilities_for(ids, targets)
    }
    pub fn log_probabilities(&mut self, ids: &[usize]) -> Result<Vec<f32>, String> {
        let Self::Kblm(m) = self;
        m.log_probabilities(ids)
    }
}

#[derive(serde::Serialize, Debug)]
#[serde(rename_all = "camelCase")]
pub struct SequenceEvidence {
    pub log_probability: f32,
    pub mean_log_probability: f32,
    pub unit_log_probability: f32,
    pub logical_units: usize,
    pub cohesion_log_probability: f32,
    pub tokens: usize,
    pub supported: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spelling_log_probability: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spelling_characters: Option<usize>,
}

pub fn score_sequences(
    model: &mut NeuralLanguageModel,
    left: &str,
    right: &str,
    candidates: &[String],
) -> Result<Vec<SequenceEvidence>, String> {
    if candidates.len() > 128 {
        let mut results = Vec::with_capacity(candidates.len());
        for chunk in candidates.chunks(128) {
            results.extend(score_sequences(model, left, right, chunk)?);
        }
        return Ok(results);
    }
    let (nleft, nright) = model.context_lengths();
    let initial = model.context(left, right);
    let mut indices = std::collections::HashMap::<Vec<usize>, usize>::new();
    let mut groups: Vec<(Vec<usize>, Vec<(usize, usize, usize)>)> = Vec::new();
    let mut paths: Vec<Vec<f32>> = Vec::with_capacity(candidates.len());
    let mut result = Vec::with_capacity(candidates.len());
    for (candidate, text) in candidates.iter().enumerate() {
        let (tokens, logical_units) = model.tokenize_with_units(text);
        let mut context = initial.clone();
        let mut supported = !tokens.is_empty() && tokens.len() <= 64;
        paths.push(vec![0.; tokens.len().min(64)]);
        if supported {
            for (position, &token) in tokens.iter().enumerate() {
                if token < 3 || !model.supports_candidate(&context, token) {
                    supported = false;
                    break;
                }
                let next = groups.len();
                let group = *indices.entry(context.clone()).or_insert_with(|| {
                    groups.push((context.clone(), Vec::new()));
                    next
                });
                groups[group].1.push((candidate, position, token));
                if nleft > 0 {
                    context[..nleft].rotate_left(1);
                    context[nleft - 1] = token;
                }
                debug_assert_eq!(context.len(), nleft + nright);
            }
        }
        result.push(SequenceEvidence {
            log_probability: -1e4,
            mean_log_probability: -1e4,
            unit_log_probability: -1e4,
            logical_units,
            cohesion_log_probability: 0.,
            tokens: tokens.len(),
            supported,
            spelling_log_probability: None,
            spelling_characters: None,
        });
    }
    let mut independent_distribution = None;
    let mut requests = vec![];
    let mut mappings = vec![];
    for (context, targets) in groups {
        if context == initial {
            let scores = model.log_probabilities(&context)?;
            for (candidate, position, token) in targets {
                paths[candidate][position] = scores[token];
            }
            independent_distribution = Some(scores);
        } else {
            let tokens = targets.iter().map(|&(_, _, token)| token).collect();
            requests.push((context, tokens));
            mappings.push(targets);
        }
    }
    for (targets, scores) in mappings.into_iter().zip(model.log_probabilities_for_many(&requests)?) {
        for ((candidate, position, _), score) in targets.into_iter().zip(scores) {
            paths[candidate][position] = score;
        }
    }
    for ((row, path), text) in result.iter_mut().zip(paths).zip(candidates) {
        if row.supported {
            let total = path.into_iter().fold(0., |sum, value| sum + value);
            row.log_probability = total;
            row.mean_log_probability = total / row.tokens as f32;
            row.unit_log_probability = total / row.logical_units.max(1) as f32;
            if text.chars().all(crate::tokenizer::is_han) && row.tokens == row.logical_units {
                if let Some(independent) = &independent_distribution {
                    let tokens = model.tokenize_with_units(text).0;
                    row.cohesion_log_probability = total - tokens.iter().map(|&id| independent[id]).sum::<f32>();
                }
            }
        }
    }
    Ok(result)
}
