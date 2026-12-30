//! A conservative learned typing channel, complementing the shared CNN.
//! Parameters and threshold use TRAIN only. Runtime reuses the current CNN pass.
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use serde::Deserialize;

#[derive(Deserialize)]
struct Channel {
    substitution: Vec<Vec<f64>>, deletion: Vec<Vec<f64>>,
    insertion: Vec<Vec<f64>>, transposition: Vec<Vec<f64>>,
}
#[derive(Deserialize)]
struct Metadata {
    english_log_mass: f64,
    total_frequency: f64,
}
#[derive(Deserialize)]
struct OovPolicy {
    oov_threshold: f64,
}
#[derive(Deserialize)]
struct Policy { beta:f64, tau:f64, unknown_floor:f64, cutoff:f64 }
struct Word { text:String, log_frequency:f64, log_unigram:f32, ids:Vec<usize>, prior:Option<f64>, verified:bool }
type Proposals = Arc<Vec<(usize,f64)>>;
pub(crate) struct Decoder {
    words:Vec<Word>, index:crate::spelling_index::SpellingIndex,
    neural:HashMap<String,(Vec<usize>,f64)>, english_ids:Vec<usize>,
    channel:Channel, metadata:Metadata, policy:Policy,
    log_in_vocab_scale: f32,
    char_probs: [[f64; 26]; 26],
    ins_f32: [[f32; 29]; 29],
    min_del_f32: [f32; 29],
    trans_f32: [[f32; 29]; 29],
    cache:Mutex<VecDeque<(String,Proposals)>>,
}

fn char_id(c:u8)->usize { match c { b'a'..=b'z'=>(c-b'a'+1) as usize,b'\''=>27,b' '=>28,_=>0 } }
impl Channel {
    fn cost(&self, observed:&[u8], intended:&[u8])->f64 {
        let mut x=[[0.;33];33];
        for i in 0..=observed.len() { for j in 0..=intended.len() {
            if i==0 && j==0 {continue;}
            let mut v=f64::INFINITY;
            if i>0 {let p=if i>1 {char_id(observed[i-2])}else{0};
                v=v.min(x[i-1][j]+self.insertion[p][char_id(observed[i-1])]);}
            if j>0 {let c=char_id(intended[j-1]);
                let repeat=(j>1 && intended[j-2]==intended[j-1]) || (j<intended.len() && intended[j]==intended[j-1]);
                v=v.min(x[i][j-1]+self.deletion[c][usize::from(repeat)]);}
            if i>0 && j>0 {v=v.min(x[i-1][j-1]+self.substitution[char_id(intended[j-1])][char_id(observed[i-1])]);}
            if i>1 && j>1 && observed[i-1]==intended[j-2] && observed[i-2]==intended[j-1] {
                v=v.min(x[i-2][j-2]+self.transposition[char_id(intended[j-2])][char_id(intended[j-1])]);}
            x[i][j]=v;
        }}
        // The fitted feature cache uses float32 edit costs.
        x[observed.len()][intended.len()] as f32 as f64
    }
    fn cost_with_sub(&self, observed: &[u8], intended: &[u8], sub_table: &[[f32; 29]]) -> f64 {
        if sub_table.len() != observed.len() {
            return self.cost(observed, intended);
        }
        let mut x = [[0.0f64; 33]; 33];
        for i in 0..=observed.len() {
            for j in 0..=intended.len() {
                if i == 0 && j == 0 {
                    continue;
                }
                let mut v = f64::INFINITY;
                if i > 0 {
                    let p = if i > 1 { char_id(observed[i - 2]) } else { 0 };
                    v = v.min(x[i - 1][j] + self.insertion[p][char_id(observed[i - 1])]);
                }
                if j > 0 {
                    let c = char_id(intended[j - 1]);
                    let repeat = (j > 1 && intended[j - 2] == intended[j - 1])
                        || (j < intended.len() && intended[j] == intended[j - 1]);
                    v = v.min(x[i][j - 1] + self.deletion[c][usize::from(repeat)]);
                }
                if i > 0 && j > 0 {
                    v = v.min(x[i - 1][j - 1] + sub_table[i - 1][char_id(intended[j - 1])] as f64);
                }
                if i > 1 && j > 1 && observed[i - 1] == intended[j - 2] && observed[i - 2] == intended[j - 1] {
                    v = v.min(x[i - 2][j - 2] + self.transposition[char_id(intended[j - 2])][char_id(intended[j - 1])]);
                }
                x[i][j] = v;
            }
        }
        x[observed.len()][intended.len()] as f32 as f64
    }
}
fn logsum(values:impl Iterator<Item=f64>)->f64 {
    let values:Vec<_>=values.collect();
    let max=values.iter().copied().fold(f64::NEG_INFINITY,f64::max);
    max+values.into_iter().map(|x|(x-max).exp()).sum::<f64>().ln()
}
impl Decoder {
    pub fn new(spellings:&[(String,Vec<usize>)], english_ids:&[usize])->Self {
        let metadata: Metadata = serde_json::from_str(include_str!("english_channel_data/metadata.json")).unwrap();
        let log_total = metadata.total_frequency.ln();
        let bin = crate::ENGLISH_UNIFIED_BIN;
        let total_words = u32::from_le_bytes([bin[0], bin[1], bin[2], bin[3]]) as usize;
        let num_blocks = u32::from_le_bytes([bin[4], bin[5], bin[6], bin[7]]) as usize;
        let data = &bin[8 + num_blocks * 4..];
        let mut priors = HashMap::with_capacity(35_000);
        let mut raw_lexicon = Vec::with_capacity(170_000);
        {
            let mut pos = 0usize;
            let mut buf = Vec::with_capacity(64);
            for _ in 0..total_words {
                let flags = data[pos];
                let common = data[pos + 1] as usize;
                let suffix_len = data[pos + 2] as usize;
                pos += 3;
                buf.truncate(common);
                buf.extend_from_slice(&data[pos..pos + suffix_len]);
                pos += suffix_len;
                let freq = if (flags & 0x02) != 0 {
                    if (flags & 0x04) != 0 {
                        Some(1.0f64)
                    } else {
                        let v = f64::from_le_bytes(data[pos..pos + 8].try_into().unwrap());
                        pos += 8;
                        Some(v)
                    }
                } else {
                    None
                };
                let prior = if (flags & 0x08) != 0 {
                    let p = f64::from_le_bytes(data[pos..pos + 8].try_into().unwrap());
                    pos += 8;
                    Some(p)
                } else {
                    None
                };
                let is_verified = (flags & 0x01) != 0 || (flags & 0x08) != 0;
                if freq.is_some() || prior.is_some() {
                    let word = String::from_utf8(buf.clone()).unwrap();
                    if let Some(p) = prior {
                        priors.insert(word.clone(), p);
                    }
                    if let Some(f) = freq {
                        raw_lexicon.push((word, f, prior, is_verified));
                    }
                }
            }
        }
        let neural:HashMap<_,_>=spellings.iter().filter_map(|(w,ids)|priors.get(w).map(|p|(w.clone(),(ids.clone(),*p)))).collect();
        let all_spellings: HashMap<&str, &[usize]> = spellings.iter().map(|(w, ids)| (w.as_str(), ids.as_slice())).collect();
        let mut seen = std::collections::HashSet::with_capacity(raw_lexicon.len() + 256);
        let mut oov_freq_sum = 0.0f64;
        let mut words:Vec<_>=raw_lexicon.into_iter().map(|(text, f, prior, is_verified)| {
            let ids = all_spellings.get(text.as_str()).map(|s| s.to_vec()).unwrap_or_default();
            let verified = is_verified || !ids.is_empty();
            if verified && ids.is_empty() {
                oov_freq_sum += f;
            }
            let log_frequency = f.ln();
            let log_unigram = (log_frequency - log_total) as f32;
            seen.insert(text.clone());
            Word { text, log_frequency, log_unigram, ids, prior, verified }
        }).collect();
        let z_oov = (oov_freq_sum / metadata.total_frequency).clamp(0.0, 0.5);
        let log_in_vocab_scale = (1.0 - z_oov).ln() as f32;
        let mut added_extra = false;
        for (word, ids) in spellings {
            if !seen.contains(word.as_str()) {
                let prior = priors.get(word).copied();
                let log_unigram = prior.map(|p| (p - metadata.english_log_mass) as f32).unwrap_or(-15.5);
                words.push(Word {
                    text: word.clone(),
                    log_frequency: 0.0,
                    log_unigram,
                    ids: ids.clone(),
                    prior,
                    verified: true,
                });
                added_extra = true;
            }
        }
        if added_extra {
            words.sort_by(|a, b| a.text.cmp(&b.text));
        }
        let index=crate::spelling_index::SpellingIndex::new(words.iter().map(|w|w.text.as_str()));
        let channel: Channel = serde_json::from_str(include_str!("english_channel_data/channel.json")).unwrap();
        let mut char_probs = [[0.0f64; 26]; 26];
        for c in 0..26 {
            let mut z = 0.0;
            for o in 0..26 {
                let p = (-channel.substitution[c + 1][o + 1]).exp();
                char_probs[c][o] = p;
                z += p;
            }
            if z > 0.0 {
                for o in 0..26 {
                    char_probs[c][o] /= z;
                }
            }
        }
        let mut ins_f32 = [[0.0f32; 29]; 29];
        let mut min_del_f32 = [0.0f32; 29];
        let mut trans_f32 = [[0.0f32; 29]; 29];
        for i in 0..29 {
            min_del_f32[i] = channel.deletion[i][0].min(channel.deletion[i][1]) as f32;
            for j in 0..29 {
                ins_f32[i][j] = channel.insertion[i][j] as f32;
                trans_f32[i][j] = channel.transposition[i][j] as f32;
            }
        }
        Self {words,index,neural,english_ids:english_ids.to_vec(),
            channel,
            metadata,
            policy:serde_json::from_str(include_str!("english_channel_data/policy.json")).unwrap(),
            log_in_vocab_scale,
            char_probs, ins_f32, min_del_f32, trans_f32,
            cache:Mutex::new(VecDeque::new())}
    }
    fn proposals(&self,input:&str)->Result<Proposals,String> {
        if let Some(hit)=self.cache.lock().map_err(|_|"Channel cache poisoned")?.iter().find(|(k,_)|k==input) {return Ok(hit.1.clone());}
        let radius=match input.len() {0..=2=>1,3=>2,4..=5=>3,_=>4};
        let mut pairs=Vec::new();
        for (id,_) in self.index.matches(input,radius,false)? {
            crate::suggestion_request::check()?;
            let word=&self.words[id];
            if word.text!=input {pairs.push((id,self.channel.cost(input.as_bytes(),word.text.as_bytes())));}
        }
        let mut selected=Vec::new();
        for tau in [0.25,0.5,1.,2.] {
            let mut order:Vec<_>=(0..pairs.len()).collect();
            order.sort_unstable_by(|&a,&b| {
                let score=|j:usize|self.words[pairs[j].0].log_frequency-tau*pairs[j].1;
                score(b).total_cmp(&score(a)).then(pairs[a].0.cmp(&pairs[b].0))
            });
            selected.extend(order.into_iter().take(64));
        }
        selected.sort_unstable();selected.dedup();
        let result=Arc::new(selected.into_iter().map(|i|pairs[i]).collect());
        let mut cache=self.cache.lock().map_err(|_|"Channel cache poisoned")?;
        cache.push_back((input.to_owned(),Arc::clone(&result)));
        while cache.len()>256 {cache.pop_front();}
        Ok(result)
    }
    pub fn english_log_mass(&self, logp: &[f32]) -> f64 {
        logsum(self.english_ids.iter().map(|&i| logp[i] as f64))
    }
    pub fn prepare_sub_table(&self, input: &str, geometry: &[f32], points: &[f32]) -> (Vec<[f32; 29]>, bool) {
        crate::touch::SpatialTouchModel::embedded().sub_table(
            input.as_bytes(),
            geometry,
            points,
            &self.channel.substitution,
            &self.char_probs,
        )
    }
    #[allow(dead_code)]
    pub fn edit_cost(&self, observed: &str, intended: &str) -> f64 {
        let obs = observed.as_bytes();
        let int = intended.as_bytes();
        if obs.len() > 32 || int.len() > 32 {
            return 20.0;
        }
        self.channel.cost(obs, int)
    }
    pub fn edit_cost_with_sub(&self, observed: &str, intended: &str, sub_table: &[[f32; 29]]) -> f64 {
        let obs = observed.as_bytes();
        let int = intended.as_bytes();
        if obs.len() > 32 || int.len() > 32 {
            return 20.0;
        }
        self.channel.cost_with_sub(obs, int, sub_table)
    }
    pub fn weighted_matches(
        &self,
        index: &crate::spelling_index::SpellingIndex,
        input: &str,
        sub_table: &[[f32; 29]],
        has_touch: bool,
        completions: bool,
    ) -> Result<Vec<(usize, u8)>, String> {
        let base_radius: u8 = if input.len() >= 6 { 3 } else if input.len() >= 4 { 2 } else { 1 };
        let max_edits: u8 = match input.len() {
            0..=2 => 1,
            3 => 2,
            4..=5 => 3,
            _ => 4,
        };
        let max_cost = crate::touch::SpatialTouchModel::embedded().cost_budget(input.len(), has_touch);
        index.matches_weighted(
            input,
            sub_table,
            &self.ins_f32,
            &self.min_del_f32,
            &self.trans_f32,
            max_cost,
            base_radius,
            max_edits,
            completions,
        )
    }
    /// Returns true if `word` appears in the 169k corpus lexicon (verified or attested frequency).
    pub fn contains(&self, word: &str) -> bool {
        self.words.binary_search_by(|w| w.text.as_str().cmp(word)).is_ok()
    }
    /// Exact log(1 - Z_OOV) normalization factor for in-vocabulary KBLM03 words,
    /// where Z_OOV = sum_{w in SCOWL \ KBLM03} P_uni(w) is computed directly from corpus frequencies.
    pub fn log_in_vocab_scale(&self) -> f32 {
        self.log_in_vocab_scale
    }
    /// Fitted probability threshold on `accept_logit` for Tier-2 verified SCOWL OOV repairs.
    pub fn oov_threshold(&self) -> f64 {
        static POLICY_THR: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
        *POLICY_THR.get_or_init(|| {
            if let Some(env) = std::env::var("KBLM_OOV_THR")
                .ok()
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|&t| (0.0..=1.0).contains(&t))
            {
                return env;
            }
            let p: OovPolicy = serde_json::from_str(include_str!("english_oov_policy.json"))
                .expect("Invalid embedded english_oov_policy.json");
            p.oov_threshold
        })
    }
    /// Unified verified spelling candidates from the 121k SCOWL + KBLM03 trie.
    pub fn unified_weighted_matches(
        &self,
        input: &str,
        sub_table: &[[f32; 29]],
        has_touch: bool,
    ) -> Result<Vec<(&str, &[usize], f32, u8)>, String> {
        let mut out = Vec::new();
        for (idx, edits) in self.weighted_matches(&self.index, input, sub_table, has_touch, false)? {
            let w = &self.words[idx];
            if w.verified {
                out.push((w.text.as_str(), w.ids.as_slice(), w.log_unigram, edits));
            }
        }
        Ok(out)
    }
    pub fn space_deletion_cost(&self) -> f64 {
        self.channel.deletion[28][0]
    }
    pub fn space_substitution_cost(&self, observed: u8) -> f64 {
        self.channel.substitution[28][char_id(observed.to_ascii_lowercase())]
    }
    #[allow(dead_code)]
    pub fn correction(&self, left: &str, input: &str, logp: &[f32]) -> Result<Option<String>, String> {
        self.correction_with_sub(left, input, logp, &[], false)
    }
    pub fn correction_with_sub(
        &self,
        left: &str,
        input: &str,
        logp: &[f32],
        sub_table: &[[f32; 29]],
        has_touch: bool,
    ) -> Result<Option<String>, String> {
        // Mixed-language CJK contexts retain their separately calibrated decoder.
        // At BOS (empty left), allow the 169k channel only when touch evidence is present
        // or the input is unknown in the dictionary, so BOS clean-text preservation stays intact.
        let is_bos = left.trim().is_empty();
        if left.chars().any(|c|matches!(c,'\u{3400}'..='\u{9fff}'|'\u{20000}'..='\u{323af}')) ||
            !(2..=32).contains(&input.len()) || input.split('\'').any(|s|s.is_empty() || !s.bytes().all(|c|c.is_ascii_lowercase())) {return Ok(None);}
        let literal_entry = self.words.binary_search_by(|w|w.text.as_str().cmp(input)).ok();
        if is_bos && literal_entry.is_some() && !has_touch {
            return Ok(None);
        }
        let pairs: Vec<(usize, f64)> = if has_touch && sub_table.len() == input.len() {
            let max_edits: u8 = match input.len() { 0..=2 => 1, 3 => 2, 4..=5 => 3, _ => 4 };
            let base_radius: u8 = match input.len() { 0..=2 => 1, 3 => 2, 4..=5 => 2, _ => 3 };
            let max_cost = crate::touch::SpatialTouchModel::embedded().cost_budget(input.len(), true);
            let mut raw_pairs = Vec::new();
            for (id, _) in self.index.matches_weighted(
                input, sub_table, &self.ins_f32, &self.min_del_f32, &self.trans_f32,
                max_cost, base_radius, max_edits, false,
            )? {
                crate::suggestion_request::check()?;
                let word = &self.words[id];
                if word.text != input {
                    raw_pairs.push((id, self.channel.cost_with_sub(input.as_bytes(), word.text.as_bytes(), sub_table)));
                }
            }
            let mut selected = Vec::new();
            for tau in [0.25, 0.5, 1.0, 2.0] {
                let mut order: Vec<_> = (0..raw_pairs.len()).collect();
                order.sort_unstable_by(|&a, &b| {
                    let score = |j: usize| self.words[raw_pairs[j].0].log_frequency - tau * raw_pairs[j].1;
                    score(b).total_cmp(&score(a)).then(raw_pairs[a].0.cmp(&raw_pairs[b].0))
                });
                selected.extend(order.into_iter().take(64));
            }
            selected.sort_unstable();
            selected.dedup();
            selected.into_iter().map(|i| raw_pairs[i]).collect()
        } else {
            self.proposals(input)?.as_ref().clone()
        };
        if pairs.is_empty() {return Ok(None);}
        let mass=logsum(self.english_ids.iter().map(|&i|logp[i] as f64));
        let gain=|ids:&[usize],prior:f64| ((logsum(ids.iter().map(|&i|logp[i] as f64))-mass-prior+self.metadata.english_log_mass) as f32) as f64;
        let mut literal_frequency=literal_entry.map(|i|self.words[i].log_frequency.exp());
        let literal_gain=if let Some((ids,prior))=self.neural.get(input) {
            if literal_frequency.is_none() {literal_frequency=Some((prior-self.metadata.english_log_mass).exp()*self.metadata.total_frequency);}
            gain(ids,*prior)
        } else {0.};
        let keep=literal_frequency.unwrap_or(self.policy.unknown_floor).ln()+self.policy.beta*literal_gain;
        let mut scores=Vec::with_capacity(pairs.len());
        for &(id,cost) in pairs.iter() {
            let w=&self.words[id];let g=w.prior.filter(|_|!w.ids.is_empty()).map(|p|gain(&w.ids,p)).unwrap_or(0.);
            scores.push((id,(w.log_frequency as f32) as f64+self.policy.beta*g-self.policy.tau*cost));
        }
        let &(id,best)=scores.iter().max_by(|a,b|a.1.total_cmp(&b.1).then(b.0.cmp(&a.0))).unwrap();
        let other=logsum(std::iter::once(keep).chain(scores.iter().filter(|v|v.0!=id).map(|v|v.1)));
        Ok((best-other>=self.policy.cutoff).then(||self.words[id].text.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn learned_channel_distinguishes_actual_letters_and_repetition() {
        let c:Channel=serde_json::from_str(include_str!("english_channel_data/channel.json")).unwrap();
        assert_eq!(c.cost(b"game",b"game"),0.);
        assert!((c.cost(b"gwme",b"game")-c.substitution[1][23]).abs()<1e-5);
        assert!(c.cost(b"aoife",b"alice")>c.cost(b"gwme",b"game"));
        assert!(c.cost(b"tommorow",b"tomorrow").is_finite());
    }
}
