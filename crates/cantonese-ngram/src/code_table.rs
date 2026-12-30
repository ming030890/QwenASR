//! Generic code-table abstraction for pluggable table-based input methods
//! (Quick 3/5, Cangjie 3/5, Stroke 筆畫, Jyutping, Pinyin, etc.).

use crate::quick::QuickDictionary;
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

const CTBL_MAGIC: &[u8; 4] = b"CTBL";
const CTBL_VERSION: u32 = 1;

fn default_max_code_len() -> usize {
    5
}
fn default_true() -> bool {
    true
}
fn default_allowed_chars() -> String {
    "abcdefghijklmnopqrstuvwxyz".into()
}
fn default_max_prefix_candidates() -> usize {
    256
}

/// Declarative matching policy for a registered code table.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CodeTableMeta {
    #[serde(default = "default_max_code_len")]
    pub max_code_len: usize,
    /// If set (e.g. `Some(2)` for Quick), codes of this exact length are treated as
    /// complete single-character codes that keep Chinese matches ahead of English.
    #[serde(default)]
    pub complete_code_len: Option<usize>,
    /// When true, codes return exact matches followed by prefix matches (e.g. Cangjie, Stroke).
    #[serde(default = "default_true")]
    pub prefix_match: bool,
    /// Optional single-byte wildcard character (e.g. `'*'` for Stroke input).
    #[serde(default)]
    pub wildcard_char: Option<char>,
    #[serde(default = "default_true")]
    pub case_fold_ascii: bool,
    #[serde(default = "default_allowed_chars")]
    pub allowed_chars: String,
    #[serde(default = "default_max_prefix_candidates")]
    pub max_prefix_candidates: usize,
}

impl Default for CodeTableMeta {
    fn default() -> Self {
        Self {
            max_code_len: default_max_code_len(),
            complete_code_len: None,
            prefix_match: true,
            wildcard_char: None,
            case_fold_ascii: true,
            allowed_chars: default_allowed_chars(),
            max_prefix_candidates: default_max_prefix_candidates(),
        }
    }
}

impl CodeTableMeta {
    pub fn quick() -> Self {
        Self {
            max_code_len: 2,
            complete_code_len: Some(2),
            prefix_match: false,
            wildcard_char: None,
            case_fold_ascii: true,
            allowed_chars: "abcdefghijklmnopqrstuvwxyz".into(),
            max_prefix_candidates: 256,
        }
    }

    pub fn cangjie() -> Self {
        Self {
            max_code_len: 5,
            complete_code_len: None,
            prefix_match: true,
            wildcard_char: None,
            case_fold_ascii: true,
            allowed_chars: "abcdefghijklmnopqrstuvwxyz".into(),
            max_prefix_candidates: 256,
        }
    }

    pub fn stroke() -> Self {
        Self {
            max_code_len: 32,
            complete_code_len: None,
            prefix_match: true,
            wildcard_char: Some('*'),
            case_fold_ascii: false,
            allowed_chars: "12345*".into(),
            max_prefix_candidates: 256,
        }
    }

    fn allowed_ascii_mask(&self) -> [u64; 2] {
        let mut mask = [0u64; 2];
        for b in self.allowed_chars.bytes() {
            if b < 128 {
                let byte = if self.case_fold_ascii {
                    b.to_ascii_lowercase()
                } else {
                    b
                };
                mask[(byte / 64) as usize] |= 1u64 << (byte % 64);
            }
        }
        if let Some(wc) = self.wildcard_char {
            if wc.is_ascii() {
                let byte = wc as u8;
                mask[(byte / 64) as usize] |= 1u64 << (byte % 64);
            }
        }
        mask
    }

    fn wildcard_byte(&self) -> Option<u8> {
        self.wildcard_char.filter(|c| c.is_ascii()).map(|c| c as u8)
    }
}

#[derive(Debug, Clone)]
struct TableEntry {
    code: String,
    candidates: Vec<String>,
}

/// Sorted prefix-searchable code table supporting arbitrary ASCII alphabets,
/// multi-character candidates, prefix matching, and single-key wildcards.
#[derive(Debug, Clone)]
pub struct GenericCodeTable {
    pub meta: CodeTableMeta,
    allowed_mask: [u64; 2],
    wildcard: Option<u8>,
    entries: Arc<Vec<TableEntry>>,
}

impl GenericCodeTable {
    /// Parse either the compact `CTBL` v1 binary format or a UTF-8 TSV table.
    pub fn from_bytes(bytes: &[u8], meta: CodeTableMeta) -> Result<Self, String> {
        if bytes.starts_with(CTBL_MAGIC) {
            Self::from_ctbl_bytes(bytes, meta)
        } else {
            let text = std::str::from_utf8(bytes)
                .map_err(|e| format!("Code table is neither CTBL binary nor valid UTF-8 TSV: {e}"))?;
            Self::from_tsv(text, meta)
        }
    }

    /// Parse UTF-8 TSV lines of `code\tcandidate` (or `code\tcand1 cand2 ...`).
    /// Duplicate codes are merged in appearance order; lines starting with `#` are ignored.
    pub fn from_tsv(text: &str, meta: CodeTableMeta) -> Result<Self, String> {
        let mut map: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((raw_code, raw_vals)) = line.split_once('\t') else {
                continue;
            };
            let code = if meta.case_fold_ascii {
                raw_code.trim().to_ascii_lowercase()
            } else {
                raw_code.trim().to_owned()
            };
            if code.is_empty() {
                continue;
            }
            let list = map.entry(code).or_default();
            for token in raw_vals.split_whitespace() {
                if !token.is_empty() && !list.iter().any(|existing| existing == token) {
                    list.push(token.to_owned());
                }
            }
        }
        let entries: Vec<TableEntry> = map
            .into_iter()
            .filter(|(_, v)| !v.is_empty())
            .map(|(code, candidates)| TableEntry { code, candidates })
            .collect();
        Ok(Self::from_entries(entries, meta))
    }

    /// Parse compact `CTBL` v1 binary format.
    pub fn from_ctbl_bytes(bytes: &[u8], meta: CodeTableMeta) -> Result<Self, String> {
        if bytes.len() < 12 || &bytes[0..4] != CTBL_MAGIC {
            return Err("Invalid CTBL header".into());
        }
        let version = u32::from_be_bytes(bytes[4..8].try_into().unwrap());
        if version != CTBL_VERSION {
            return Err(format!("Unsupported CTBL version: {version}"));
        }
        let count = u32::from_be_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let mut pos = 12usize;
        let mut entries = Vec::with_capacity(count);
        for _ in 0..count {
            if pos + 2 > bytes.len() {
                return Err("Truncated CTBL code length".into());
            }
            let code_len = u16::from_be_bytes(bytes[pos..pos + 2].try_into().unwrap()) as usize;
            pos += 2;
            if pos + code_len + 4 > bytes.len() {
                return Err("Truncated CTBL entry".into());
            }
            let raw_code = std::str::from_utf8(&bytes[pos..pos + code_len])
                .map_err(|e| format!("Invalid UTF-8 code in CTBL: {e}"))?;
            let code = if meta.case_fold_ascii {
                raw_code.to_ascii_lowercase()
            } else {
                raw_code.to_owned()
            };
            pos += code_len;
            let val_len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            if pos + val_len > bytes.len() {
                return Err("Truncated CTBL values".into());
            }
            let val_str = std::str::from_utf8(&bytes[pos..pos + val_len])
                .map_err(|e| format!("Invalid UTF-8 values in CTBL: {e}"))?;
            pos += val_len;
            let candidates: Vec<String> = val_str
                .split('\0')
                .filter(|s| !s.is_empty())
                .map(|s| s.to_owned())
                .collect();
            if !code.is_empty() && !candidates.is_empty() {
                entries.push(TableEntry { code, candidates });
            }
        }
        entries.sort_by(|a, b| a.code.cmp(&b.code));
        Ok(Self::from_entries(entries, meta))
    }

    /// Serialize this table into the compact `CTBL` v1 binary format.
    pub fn to_ctbl_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(CTBL_MAGIC);
        out.extend_from_slice(&CTBL_VERSION.to_be_bytes());
        out.extend_from_slice(&(self.entries.len() as u32).to_be_bytes());
        for entry in self.entries.iter() {
            let code_bytes = entry.code.as_bytes();
            let joined = entry.candidates.join("\0");
            let val_bytes = joined.as_bytes();
            out.extend_from_slice(&(code_bytes.len() as u16).to_be_bytes());
            out.extend_from_slice(code_bytes);
            out.extend_from_slice(&(val_bytes.len() as u32).to_be_bytes());
            out.extend_from_slice(val_bytes);
        }
        out
    }

    fn from_entries(entries: Vec<TableEntry>, meta: CodeTableMeta) -> Self {
        let allowed_mask = meta.allowed_ascii_mask();
        let wildcard = meta.wildcard_byte();
        Self {
            meta,
            allowed_mask,
            wildcard,
            entries: Arc::new(entries),
        }
    }

    pub fn normalize(&self, raw: &str) -> Option<String> {
        if raw.is_empty() || raw.len() > self.meta.max_code_len {
            return None;
        }
        let mut out = String::with_capacity(raw.len());
        for b in raw.bytes() {
            if b >= 128 {
                return None;
            }
            let norm = if self.meta.case_fold_ascii {
                b.to_ascii_lowercase()
            } else {
                b
            };
            if (self.allowed_mask[(norm / 64) as usize] & (1u64 << (norm % 64))) == 0 {
                return None;
            }
            out.push(norm as char);
        }
        Some(out)
    }

    pub fn exact(&self, code: &str) -> &[String] {
        match self.entries.binary_search_by(|e| e.code.as_str().cmp(code)) {
            Ok(idx) => self.entries[idx].candidates.as_slice(),
            Err(_) => &[],
        }
    }

    /// Lookup candidates for `raw_code`, returning exact matches first followed by
    /// optional prefix/wildcard matches up to `meta.max_prefix_candidates`.
    pub fn lookup(&self, raw_code: &str) -> Vec<String> {
        let Some(code) = self.normalize(raw_code) else {
            return Vec::new();
        };
        let limit = self.meta.max_prefix_candidates.max(1);
        if let Some(wc) = self.wildcard {
            if code.as_bytes().contains(&wc) {
                return self.lookup_wildcard(&code, wc, limit);
            }
        }
        let mut results = Vec::new();
        let mut seen = HashSet::new();
        for cand in self.exact(&code) {
            if seen.insert(cand.clone()) {
                results.push(cand.clone());
            }
        }
        if !self.meta.prefix_match || results.len() >= limit {
            return results;
        }
        let start = self.entries.partition_point(|e| e.code.as_str() < code.as_str());
        for entry in &self.entries[start..] {
            if !entry.code.starts_with(code.as_str()) {
                break;
            }
            if entry.code == code {
                continue;
            }
            for cand in &entry.candidates {
                if seen.insert(cand.clone()) {
                    results.push(cand.clone());
                    if results.len() >= limit {
                        return results;
                    }
                }
            }
        }
        results
    }

    fn lookup_wildcard(&self, pattern: &str, wildcard: u8, limit: usize) -> Vec<String> {
        let pat = pattern.as_bytes();
        // Narrow search range using any non-wildcard prefix before the first wildcard.
        let fixed_prefix_len = pat.iter().take_while(|&&b| b != wildcard).count();
        let fixed_prefix = &pattern[..fixed_prefix_len];
        let start = if fixed_prefix.is_empty() {
            0
        } else {
            self.entries.partition_point(|e| e.code.as_str() < fixed_prefix)
        };
        let mut exact_len = Vec::new();
        let mut longer = Vec::new();
        let mut seen_exact = HashSet::new();
        let mut seen_longer = HashSet::new();
        for entry in &self.entries[start..] {
            if !fixed_prefix.is_empty() && !entry.code.starts_with(fixed_prefix) {
                break;
            }
            let eb = entry.code.as_bytes();
            if eb.len() < pat.len() || (!self.meta.prefix_match && eb.len() != pat.len()) {
                continue;
            }
            if pat.iter().zip(eb.iter()).all(|(&p, &c)| p == wildcard || p == c) {
                if eb.len() == pat.len() {
                    for cand in &entry.candidates {
                        if seen_exact.insert(cand.clone()) {
                            exact_len.push(cand.clone());
                            if exact_len.len() >= limit {
                                return exact_len;
                            }
                        }
                    }
                } else if longer.len() < limit {
                    for cand in &entry.candidates {
                        if !seen_exact.contains(cand) && seen_longer.insert(cand.clone()) {
                            longer.push(cand.clone());
                            if longer.len() >= limit {
                                break;
                            }
                        }
                    }
                }
            }
        }
        for cand in longer {
            if exact_len.len() >= limit {
                break;
            }
            if !seen_exact.contains(&cand) {
                exact_len.push(cand);
            }
        }
        exact_len
    }
}

/// Unified table handle stored inside `QuickEngine`'s table registry.
#[derive(Clone)]
pub enum CodeTable {
    QuickFixed(QuickDictionary),
    Generic(GenericCodeTable),
}

impl CodeTable {
    pub fn meta(&self) -> CodeTableMeta {
        match self {
            CodeTable::QuickFixed(_) => CodeTableMeta::quick(),
            CodeTable::Generic(t) => t.meta.clone(),
        }
    }

    pub fn complete_code_len(&self) -> Option<usize> {
        match self {
            CodeTable::QuickFixed(_) => Some(2),
            CodeTable::Generic(t) => t.meta.complete_code_len,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cangjie_tsv_and_ctbl_roundtrip_and_prefix_matching() {
        let tsv = "\
# Cangjie sample
a\t日
aa\t昌
aaa\t晶
ab\t明
o\t人
oi\t代 付
";
        let table = GenericCodeTable::from_tsv(tsv, CodeTableMeta::cangjie()).unwrap();
        let bytes = table.to_ctbl_bytes();
        let reloaded = GenericCodeTable::from_bytes(&bytes, CodeTableMeta::cangjie()).unwrap();

        assert_eq!(reloaded.exact("a"), &["日"]);
        assert_eq!(reloaded.exact("oi"), &["代", "付"]);
        // Exact match first, then prefix matches in sorted code order
        assert_eq!(reloaded.lookup("a"), vec!["日", "昌", "晶", "明"]);
        assert_eq!(reloaded.lookup("AA"), vec!["昌", "晶"]);
        assert_eq!(reloaded.lookup("aaa"), vec!["晶"]);
        assert!(reloaded.lookup("123").is_empty());
    }

    #[test]
    fn stroke_digits_and_wildcard_matching() {
        let tsv = "\
1\t一
12\t十 干
121\t王 土
13\t大 厂
134\t太
";
        let table = GenericCodeTable::from_tsv(tsv, CodeTableMeta::stroke()).unwrap();
        assert_eq!(table.lookup("12"), vec!["十", "干", "王", "土"]);
        // Wildcard matches any stroke in position 2: exact length 2 first, then longer prefixes
        assert_eq!(table.lookup("1*"), vec!["十", "干", "大", "厂", "王", "土", "太"]);
        assert_eq!(table.lookup("1*1"), vec!["王", "土"]);
        assert!(table.lookup("abc").is_empty());

        // Regression: longer prefixes before exact-length codes must not crowd out exact matches.
        let mut crowded = String::new();
        for i in 0..20 {
            crowded.push_str(&format!("11{:02}\t長{i}\n", i));
        }
        crowded.push_str("12\t十\n");
        let mut meta = CodeTableMeta::stroke();
        meta.max_prefix_candidates = 5;
        let crowded_table = GenericCodeTable::from_tsv(&crowded, meta).unwrap();
        let found = crowded_table.lookup("1*");
        assert_eq!(found.first().map(String::as_str), Some("十"));
    }

    #[test]
    fn quick_engine_serves_registered_cangjie_and_stroke_tables() {
        use crate::hybrid::HybridLanguageModel;
        use crate::quick::{QuickDictionary, QuickEngine};

        let empty_quick = vec![0u8; 703 * 4];
        let lm = HybridLanguageModel::with_neural(None, None, &[]).unwrap();
        let mut engine = QuickEngine::new(
            QuickDictionary::from_bytes(&empty_quick, 3).unwrap(),
            QuickDictionary::from_bytes(&empty_quick, 5).unwrap(),
            lm,
        );

        let cangjie = GenericCodeTable::from_tsv(
            "a\t日\naa\t昌\naaa\t晶\no\t人\n",
            CodeTableMeta::cangjie(),
        )
        .unwrap();
        let stroke = GenericCodeTable::from_tsv(
            "1\t一\n12\t十 干\n121\t王\n",
            CodeTableMeta::stroke(),
        )
        .unwrap();

        engine.register_table(10, CodeTable::Generic(cangjie));
        engine.register_table(20, CodeTable::Generic(stroke));

        assert!(engine.has_table(3));
        assert!(engine.has_table(5));
        assert!(engine.has_table(10));
        assert!(engine.has_table(20));
        assert_eq!(engine.table_complete_code_len(3), Some(2));
        assert_eq!(engine.table_complete_code_len(10), None);

        let cj_cands = engine.candidates(10, "a", "", "").unwrap();
        assert_eq!(cj_cands, vec!["日", "昌", "晶"]);
        let cj_preview = engine.preview_candidates(10, "aa", "", "").unwrap();
        assert_eq!(cj_preview, vec!["昌", "晶"]);

        let stroke_cands = engine.candidates(20, "12", "", "").unwrap();
        assert_eq!(stroke_cands, vec!["十", "干", "王"]);
        let stroke_wild = engine.candidates(20, "1*", "", "").unwrap();
        assert_eq!(stroke_wild, vec!["十", "干", "王"]);

        let joined = crate::suggestions::compose(&mut engine, 20, "12", "", "", false).unwrap();
        assert_eq!(joined.chinese, vec!["十", "干", "王"]);
        assert_eq!(joined.display, vec!["十", "干", "王"]);
        assert_eq!(joined.code_length, 2);
    }
}
