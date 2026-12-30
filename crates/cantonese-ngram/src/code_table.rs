//! Generic code-table abstraction for pluggable table-based input methods
//! (Quick 3/5, Cangjie 3/5, Stroke 筆畫, Jyutping, Pinyin, etc.).
//!
//! Supports zero-copy `CTBL` v2 (fixed-width sorted offset index + UTF-8 pool, directly
//! `mmap`-able from uncompressed Android APK assets via `AssetManager.openFd`) as well as
//! legacy `CTBL` v1 and UTF-8 TSV for authoring/tests.

use crate::quick::QuickDictionary;
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

const CTBL_MAGIC: &[u8; 4] = b"CTBL";
const CTBL_VERSION_V1: u32 = 1;
const CTBL_VERSION_V2: u32 = 2;
const V2_HEADER_SIZE: usize = 16;
const V2_INDEX_ENTRY_SIZE: usize = 16;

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
    /// When true, continuous multi-segment inputs (e.g. Jyutping "neihou" -> "nei"+"hou")
    /// are segmented via a lattice and scored with the shared LM.
    #[serde(default)]
    pub segment_lattice: bool,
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
            segment_lattice: false,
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
            segment_lattice: false,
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
            segment_lattice: false,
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
            segment_lattice: false,
        }
    }

    pub fn jyutping() -> Self {
        Self {
            max_code_len: 6,
            complete_code_len: None,
            prefix_match: true,
            wildcard_char: None,
            case_fold_ascii: true,
            allowed_chars: "abcdefghijklmnopqrstuvwxyz".into(),
            max_prefix_candidates: 64,
            segment_lattice: true,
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

#[cfg(unix)]
mod unix_mmap {
    use std::ffi::c_void;

    const PROT_READ: i32 = 1;
    const MAP_PRIVATE: i32 = 2;

    #[cfg(target_os = "macos")]
    const SC_PAGESIZE: i32 = 29;
    #[cfg(not(target_os = "macos"))]
    const SC_PAGESIZE: i32 = 30;

    extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
        fn sysconf(name: i32) -> isize;
    }

    pub struct MmapSlice {
        base: *mut c_void,
        map_len: usize,
        delta: usize,
        len: usize,
    }

    // Read-only MAP_PRIVATE mapping is immutable and safe to share across threads.
    unsafe impl Send for MmapSlice {}
    unsafe impl Sync for MmapSlice {}

    impl std::fmt::Debug for MmapSlice {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("MmapSlice")
                .field("len", &self.len)
                .field("map_len", &self.map_len)
                .finish()
        }
    }

    impl MmapSlice {
        pub fn map_fd(fd: i32, offset: u64, len: usize) -> Result<Self, String> {
            if len == 0 {
                return Err("Cannot mmap empty code table".into());
            }
            let page_size = unsafe { sysconf(SC_PAGESIZE) };
            let page = if page_size > 0 { page_size as u64 } else { 4096 };
            let aligned_offset = offset & !(page - 1);
            let delta = (offset - aligned_offset) as usize;
            let map_len = len
                .checked_add(delta)
                .ok_or_else(|| "mmap length overflow".to_owned())?;
            let aligned_i64 = i64::try_from(aligned_offset)
                .map_err(|_| "mmap offset exceeds i64".to_owned())?;
            let base = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    map_len,
                    PROT_READ,
                    MAP_PRIVATE,
                    fd,
                    aligned_i64,
                )
            };
            if base == (!0usize as *mut c_void) {
                return Err(format!(
                    "mmap failed for fd={fd} offset={offset} len={len}: {}",
                    std::io::Error::last_os_error()
                ));
            }
            Ok(Self {
                base,
                map_len,
                delta,
                len,
            })
        }

        pub fn as_slice(&self) -> &[u8] {
            unsafe {
                let ptr = (self.base as *const u8).add(self.delta);
                std::slice::from_raw_parts(ptr, self.len)
            }
        }
    }

    impl Drop for MmapSlice {
        fn drop(&mut self) {
            unsafe {
                let _ = munmap(self.base, self.map_len);
            }
        }
    }
}

#[derive(Debug, Clone)]
enum TableStorage {
    Owned(Arc<[u8]>),
    #[cfg(unix)]
    Mmap(Arc<unix_mmap::MmapSlice>),
}

impl TableStorage {
    fn as_slice(&self) -> &[u8] {
        match self {
            TableStorage::Owned(b) => b.as_ref(),
            #[cfg(unix)]
            TableStorage::Mmap(m) => m.as_slice(),
        }
    }
}

/// Zero-copy `CTBL` v2 reader operating directly on an `mmap`'d or owned byte slice.
#[derive(Debug, Clone)]
struct MappedCtblV2 {
    storage: TableStorage,
    entry_count: usize,
    pool_offset: usize,
}

impl MappedCtblV2 {
    fn from_storage(storage: TableStorage) -> Result<Self, String> {
        let bytes = storage.as_slice();
        if bytes.len() < V2_HEADER_SIZE || &bytes[0..4] != CTBL_MAGIC {
            return Err("Invalid CTBL v2 header".into());
        }
        let version = u32::from_be_bytes(bytes[4..8].try_into().unwrap());
        if version != CTBL_VERSION_V2 {
            return Err(format!("Expected CTBL v2, got v{version}"));
        }
        let entry_count = u32::from_be_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let pool_offset = u32::from_be_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let expected_pool = V2_HEADER_SIZE
            .checked_add(
                entry_count
                    .checked_mul(V2_INDEX_ENTRY_SIZE)
                    .ok_or_else(|| "CTBL v2 index size overflow".to_owned())?,
            )
            .ok_or_else(|| "CTBL v2 header overflow".to_owned())?;
        if pool_offset != expected_pool || pool_offset > bytes.len() {
            return Err("Invalid CTBL v2 pool offset".into());
        }
        Ok(Self {
            storage,
            entry_count,
            pool_offset,
        })
    }

    #[inline]
    fn entry_offsets(&self, idx: usize) -> (usize, usize, usize, usize) {
        let bytes = self.storage.as_slice();
        let off = V2_HEADER_SIZE + idx * V2_INDEX_ENTRY_SIZE;
        let code_off = u32::from_be_bytes(bytes[off..off + 4].try_into().unwrap()) as usize;
        let code_len = u32::from_be_bytes(bytes[off + 4..off + 8].try_into().unwrap()) as usize;
        let val_off = u32::from_be_bytes(bytes[off + 8..off + 12].try_into().unwrap()) as usize;
        let val_len = u32::from_be_bytes(bytes[off + 12..off + 16].try_into().unwrap()) as usize;
        (code_off, code_len, val_off, val_len)
    }

    #[inline]
    fn code_at(&self, idx: usize) -> &str {
        let bytes = self.storage.as_slice();
        let (code_off, code_len, _, _) = self.entry_offsets(idx);
        let start = self.pool_offset.saturating_add(code_off);
        let end = start.saturating_add(code_len).min(bytes.len());
        if start >= end {
            return "";
        }
        std::str::from_utf8(&bytes[start..end]).unwrap_or("")
    }

    #[inline]
    fn values_str_at(&self, idx: usize) -> &str {
        let bytes = self.storage.as_slice();
        let (_, _, val_off, val_len) = self.entry_offsets(idx);
        let start = self.pool_offset.saturating_add(val_off);
        let end = start.saturating_add(val_len).min(bytes.len());
        if start >= end {
            return "";
        }
        std::str::from_utf8(&bytes[start..end]).unwrap_or("")
    }

    fn partition_point(&self, code: &str) -> usize {
        let mut lo = 0usize;
        let mut hi = self.entry_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.code_at(mid) < code {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    fn binary_search(&self, code: &str) -> Option<usize> {
        let idx = self.partition_point(code);
        if idx < self.entry_count && self.code_at(idx) == code {
            Some(idx)
        } else {
            None
        }
    }
}

#[derive(Debug, Clone)]
struct TableEntry {
    code: String,
    candidates: Vec<String>,
}

#[derive(Debug, Clone)]
enum TableData {
    Heap(Arc<Vec<TableEntry>>),
    Mapped(MappedCtblV2),
}

/// Sorted prefix-searchable code table supporting arbitrary ASCII alphabets,
/// multi-character candidates, prefix matching, single-key wildcards, and zero-copy `mmap`.
#[derive(Debug, Clone)]
pub struct GenericCodeTable {
    pub meta: CodeTableMeta,
    allowed_mask: [u64; 2],
    wildcard: Option<u8>,
    data: TableData,
}

impl GenericCodeTable {
    /// Parse `CTBL` v2 (zero-copy), `CTBL` v1, or a UTF-8 TSV table.
    pub fn from_bytes(bytes: &[u8], meta: CodeTableMeta) -> Result<Self, String> {
        if bytes.starts_with(CTBL_MAGIC) && bytes.len() >= 8 {
            let version = u32::from_be_bytes(bytes[4..8].try_into().unwrap());
            return match version {
                CTBL_VERSION_V2 => {
                    let mapped = MappedCtblV2::from_storage(TableStorage::Owned(bytes.into()))?;
                    Ok(Self::from_data(TableData::Mapped(mapped), meta))
                }
                CTBL_VERSION_V1 => Self::from_ctbl_v1_bytes(bytes, meta),
                _ => Err(format!("Unsupported CTBL version: {version}")),
            };
        }
        let text = std::str::from_utf8(bytes)
            .map_err(|e| format!("Code table is neither CTBL binary nor valid UTF-8 TSV: {e}"))?;
        Self::from_tsv(text, meta)
    }

    /// Zero-copy `mmap` a `CTBL` v2 file range directly from an open Unix/Android file descriptor.
    /// Does not fault in unused pages; the mapping remains valid after the caller closes `fd`.
    #[cfg(unix)]
    pub fn from_fd(fd: i32, offset: u64, len: usize, meta: CodeTableMeta) -> Result<Self, String> {
        let mmap = unix_mmap::MmapSlice::map_fd(fd, offset, len)?;
        let mapped = MappedCtblV2::from_storage(TableStorage::Mmap(Arc::new(mmap)))?;
        Ok(Self::from_data(TableData::Mapped(mapped), meta))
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
        Ok(Self::from_data(TableData::Heap(Arc::new(entries)), meta))
    }

    /// Parse legacy `CTBL` v1 binary format.
    fn from_ctbl_v1_bytes(bytes: &[u8], meta: CodeTableMeta) -> Result<Self, String> {
        if bytes.len() < 12 || &bytes[0..4] != CTBL_MAGIC {
            return Err("Invalid CTBL header".into());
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
        Ok(Self::from_data(TableData::Heap(Arc::new(entries)), meta))
    }

    /// Serialize this table into the zero-copy `CTBL` v2 binary format.
    pub fn to_ctbl_bytes(&self) -> Vec<u8> {
        let mut index = Vec::new();
        let mut pool = Vec::new();
        let count: usize = match &self.data {
            TableData::Heap(entries) => {
                for entry in entries.iter() {
                    let code_off = pool.len() as u32;
                    let code_bytes = entry.code.as_bytes();
                    pool.extend_from_slice(code_bytes);
                    let val_off = pool.len() as u32;
                    let joined = entry.candidates.join("\0");
                    let val_bytes = joined.as_bytes();
                    pool.extend_from_slice(val_bytes);
                    index.extend_from_slice(&code_off.to_be_bytes());
                    index.extend_from_slice(&(code_bytes.len() as u32).to_be_bytes());
                    index.extend_from_slice(&val_off.to_be_bytes());
                    index.extend_from_slice(&(val_bytes.len() as u32).to_be_bytes());
                }
                entries.len()
            }
            TableData::Mapped(m) => {
                return m.storage.as_slice().to_vec();
            }
        };
        let pool_offset = (V2_HEADER_SIZE + index.len()) as u32;
        let mut out = Vec::with_capacity(V2_HEADER_SIZE + index.len() + pool.len());
        out.extend_from_slice(CTBL_MAGIC);
        out.extend_from_slice(&CTBL_VERSION_V2.to_be_bytes());
        out.extend_from_slice(&(count as u32).to_be_bytes());
        out.extend_from_slice(&pool_offset.to_be_bytes());
        out.extend_from_slice(&index);
        out.extend_from_slice(&pool);
        out
    }

    fn from_data(data: TableData, meta: CodeTableMeta) -> Self {
        let allowed_mask = meta.allowed_ascii_mask();
        let wildcard = meta.wildcard_byte();
        Self {
            meta,
            allowed_mask,
            wildcard,
            data,
        }
    }

    pub fn normalize(&self, raw: &str) -> Option<String> {
        if raw.is_empty() || raw.len() > self.meta.max_code_len {
            return None;
        }
        self.normalize_sequence(raw)
    }

    /// Normalize an arbitrary-length sequence of allowed keys (used by segmented phonetic lattices).
    pub fn normalize_sequence(&self, raw: &str) -> Option<String> {
        if raw.is_empty() || raw.len() > 128 {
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

    pub fn exact_vec(&self, code: &str) -> Vec<String> {
        match &self.data {
            TableData::Heap(entries) => {
                match entries.binary_search_by(|e| e.code.as_str().cmp(code)) {
                    Ok(idx) => entries[idx].candidates.clone(),
                    Err(_) => Vec::new(),
                }
            }
            TableData::Mapped(m) => match m.binary_search(code) {
                Some(idx) => m
                    .values_str_at(idx)
                    .split('\0')
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .collect(),
                None => Vec::new(),
            },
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
        for cand in self.exact_vec(&code) {
            if seen.insert(cand.clone()) {
                results.push(cand);
            }
        }
        if !self.meta.prefix_match || results.len() >= limit {
            return results;
        }
        match &self.data {
            TableData::Heap(entries) => {
                let start = entries.partition_point(|e| e.code.as_str() < code.as_str());
                for entry in &entries[start..] {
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
            }
            TableData::Mapped(m) => {
                let start = m.partition_point(code.as_str());
                for idx in start..m.entry_count {
                    let entry_code = m.code_at(idx);
                    if !entry_code.starts_with(code.as_str()) {
                        break;
                    }
                    if entry_code == code {
                        continue;
                    }
                    for cand in m.values_str_at(idx).split('\0').filter(|s| !s.is_empty()) {
                        if seen.insert(cand.to_owned()) {
                            results.push(cand.to_owned());
                            if results.len() >= limit {
                                return results;
                            }
                        }
                    }
                }
            }
        }
        results
    }

    fn lookup_wildcard(&self, pattern: &str, wildcard: u8, limit: usize) -> Vec<String> {
        let pat = pattern.as_bytes();
        let fixed_prefix_len = pat.iter().take_while(|&&b| b != wildcard).count();
        let fixed_prefix = &pattern[..fixed_prefix_len];
        let mut exact_len = Vec::new();
        let mut longer = Vec::new();
        let mut seen_exact = HashSet::new();
        let mut seen_longer = HashSet::new();

        let mut visit = |entry_code: &str, candidates: &mut dyn Iterator<Item = &str>| -> bool {
            let eb = entry_code.as_bytes();
            if eb.len() < pat.len() || (!self.meta.prefix_match && eb.len() != pat.len()) {
                return false;
            }
            if pat
                .iter()
                .zip(eb.iter())
                .all(|(&p, &c)| p == wildcard || p == c)
            {
                if eb.len() == pat.len() {
                    for cand in candidates {
                        if seen_exact.insert(cand.to_owned()) {
                            exact_len.push(cand.to_owned());
                            if exact_len.len() >= limit {
                                return true;
                            }
                        }
                    }
                } else if longer.len() < limit {
                    for cand in candidates {
                        if !seen_exact.contains(cand) && seen_longer.insert(cand.to_owned()) {
                            longer.push(cand.to_owned());
                            if longer.len() >= limit {
                                break;
                            }
                        }
                    }
                }
            }
            false
        };

        match &self.data {
            TableData::Heap(entries) => {
                let start = if fixed_prefix.is_empty() {
                    0
                } else {
                    entries.partition_point(|e| e.code.as_str() < fixed_prefix)
                };
                for entry in &entries[start..] {
                    if !fixed_prefix.is_empty() && !entry.code.starts_with(fixed_prefix) {
                        break;
                    }
                    let mut iter = entry.candidates.iter().map(String::as_str);
                    if visit(entry.code.as_str(), &mut iter) {
                        return exact_len;
                    }
                }
            }
            TableData::Mapped(m) => {
                let start = if fixed_prefix.is_empty() {
                    0
                } else {
                    m.partition_point(fixed_prefix)
                };
                for idx in start..m.entry_count {
                    let entry_code = m.code_at(idx);
                    if !fixed_prefix.is_empty() && !entry_code.starts_with(fixed_prefix) {
                        break;
                    }
                    let mut iter = m.values_str_at(idx).split('\0').filter(|s| !s.is_empty());
                    if visit(entry_code, &mut iter) {
                        return exact_len;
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
    fn cangjie_tsv_and_ctbl_v2_roundtrip_and_prefix_matching() {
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
        assert_eq!(&bytes[0..4], b"CTBL");
        assert_eq!(u32::from_be_bytes(bytes[4..8].try_into().unwrap()), 2);
        let reloaded = GenericCodeTable::from_bytes(&bytes, CodeTableMeta::cangjie()).unwrap();

        assert_eq!(reloaded.exact_vec("a"), vec!["日"]);
        assert_eq!(reloaded.exact_vec("oi"), vec!["代", "付"]);
        assert_eq!(reloaded.lookup("a"), vec!["日", "昌", "晶", "明"]);
        assert_eq!(reloaded.lookup("AA"), vec!["昌", "晶"]);
        assert_eq!(reloaded.lookup("aaa"), vec!["晶"]);
        assert!(reloaded.lookup("123").is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn mmap_from_fd_handles_non_page_aligned_apk_asset_offset() {
        use std::io::Write;
        use std::os::unix::io::AsRawFd;

        let tsv = "1\t一\n12\t十 干\n121\t王 土\n13\t大\n";
        let ctbl = GenericCodeTable::from_tsv(tsv, CodeTableMeta::stroke())
            .unwrap()
            .to_ctbl_bytes();

        let path = std::env::temp_dir().join(format!(
            "ctbl_v2_mmap_test_{}.bin",
            std::process::id()
        ));
        let leading_pad = 137usize; // Intentionally non-page-aligned like an APK entry
        {
            let mut file = std::fs::File::create(&path).unwrap();
            file.write_all(&vec![0xAAu8; leading_pad]).unwrap();
            file.write_all(&ctbl).unwrap();
            file.write_all(&[0xBBu8; 31]).unwrap();
        }
        let table = {
            let file = std::fs::File::open(&path).unwrap();
            GenericCodeTable::from_fd(
                file.as_raw_fd(),
                leading_pad as u64,
                ctbl.len(),
                CodeTableMeta::stroke(),
            )
            .unwrap()
            // `file` closes here; mmap must remain valid!
        };
        let _ = std::fs::remove_file(&path);

        assert_eq!(table.exact_vec("12"), vec!["十", "干"]);
        assert_eq!(table.lookup("12"), vec!["十", "干", "王", "土"]);
        assert_eq!(table.lookup("1*"), vec!["十", "干", "大", "王", "土"]);
        assert_eq!(table.lookup("1*1"), vec!["王", "土"]);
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
        let crowded_table = GenericCodeTable::from_tsv(&crowded, meta.clone()).unwrap();
        let found = crowded_table.lookup("1*");
        assert_eq!(found.first().map(String::as_str), Some("十"));

        // Same check on zero-copy CTBL v2
        let v2_bytes = crowded_table.to_ctbl_bytes();
        let crowded_v2 = GenericCodeTable::from_bytes(&v2_bytes, meta).unwrap();
        assert_eq!(crowded_v2.lookup("1*").first().map(String::as_str), Some("十"));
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

    #[test]
    fn segmented_lattice_decodes_multi_syllable_jyutping_and_partial_tail() {
        use crate::hybrid::HybridLanguageModel;
        use crate::quick::{QuickDictionary, QuickEngine};

        let empty_quick = vec![0u8; 703 * 4];
        let lm = HybridLanguageModel::with_neural(None, None, &[]).unwrap();
        let mut engine = QuickEngine::new(
            QuickDictionary::from_bytes(&empty_quick, 3).unwrap(),
            QuickDictionary::from_bytes(&empty_quick, 5).unwrap(),
            lm,
        );

        let jyutping = GenericCodeTable::from_tsv(
            "nei\t你 呢\nhou\t好 號\ngwong\t廣\ndung\t東\nwaa\t話\n",
            CodeTableMeta::jyutping(),
        )
        .unwrap();
        let v2 = GenericCodeTable::from_bytes(&jyutping.to_ctbl_bytes(), CodeTableMeta::jyutping()).unwrap();
        engine.register_table(30, CodeTable::Generic(v2));

        assert_eq!(engine.candidates(30, "nei", "", "").unwrap(), vec!["你", "呢"]);
        let neihou = engine.candidates(30, "neihou", "", "").unwrap();
        assert!(neihou.contains(&"你好".to_string()), "got {neihou:?}");
        let gdw = engine.candidates(30, "gwongdungwaa", "", "").unwrap();
        assert!(gdw.contains(&"廣東話".to_string()), "got {gdw:?}");
        // Trailing partial syllable ("neih" -> "nei" + prefix("h"))
        let partial = engine.candidates(30, "neih", "", "").unwrap();
        assert!(partial.contains(&"你好".to_string()), "got {partial:?}");
    }
}
