use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::Path;

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[derive(Default)]
struct Entry {
    valid: bool,
    gb_valid: bool,
    freq: Option<f64>,
    prior: Option<f64>,
}

fn main() {
    println!("cargo:rerun-if-changed=src/english_valid_words.txt");
    println!("cargo:rerun-if-changed=src/english_gb_words.txt");
    println!("cargo:rerun-if-changed=src/english_channel_data/lexicon.tsv");
    println!("cargo:rerun-if-changed=src/english_channel_data/priors.tsv");
    println!("cargo:rerun-if-changed=src/english_swipe.bin");

    let out_dir = env::var("OUT_DIR").unwrap();
    let out = Path::new(&out_dir);

    let valid_raw = fs::read_to_string("src/english_valid_words.txt").expect("read english_valid_words.txt");
    let gb_raw = fs::read_to_string("src/english_gb_words.txt").expect("read english_gb_words.txt");
    let lex_raw = fs::read_to_string("src/english_channel_data/lexicon.tsv").expect("read lexicon.tsv");
    let pr_raw = fs::read_to_string("src/english_channel_data/priors.tsv").expect("read priors.tsv");

    let mut table: BTreeMap<&[u8], Entry> = BTreeMap::new();
    for line in valid_raw.lines() {
        table.entry(line.as_bytes()).or_default().valid = true;
    }
    for line in gb_raw.lines() {
        if !line.is_empty() {
            table.entry(line.as_bytes()).or_default().gb_valid = true;
        }
    }
    for line in lex_raw.lines() {
        let (w, f_str) = line.split_once('\t').unwrap();
        table.entry(w.as_bytes()).or_default().freq = Some(f_str.parse().unwrap());
    }
    for line in pr_raw.lines() {
        let (w, p_str) = line.split_once('\t').unwrap();
        table.entry(w.as_bytes()).or_default().prior = Some(p_str.parse().unwrap());
    }

    let entries: Vec<(&[u8], &Entry)> = table.iter().map(|(&k, v)| (k, v)).collect();
    const BLOCK_SIZE: usize = 32;
    let num_blocks = (entries.len() + BLOCK_SIZE - 1) / BLOCK_SIZE;
    let mut block_offsets = Vec::with_capacity(num_blocks);
    let mut data = Vec::with_capacity(1_200_000);

    for chunk in entries.chunks(BLOCK_SIZE) {
        block_offsets.push(data.len() as u32);
        let mut prev: &[u8] = b"";
        for (i, &(w, entry)) in chunk.iter().enumerate() {
            let common = if i == 0 {
                0
            } else {
                prev.iter().zip(w.iter()).take(255).take_while(|(a, b)| a == b).count()
            };
            let suffix = &w[common..];
            assert!(suffix.len() <= 255);
            let mut flags = 0u8;
            if entry.valid {
                flags |= 0x01;
            }
            if entry.gb_valid {
                flags |= 0x10;
            }
            let mut write_freq = None;
            if let Some(f) = entry.freq {
                flags |= 0x02;
                if f.to_bits() == 1.0f64.to_bits() {
                    flags |= 0x04;
                } else {
                    write_freq = Some(f);
                }
            }
            if entry.prior.is_some() {
                flags |= 0x08;
            }
            data.push(flags);
            data.push(common as u8);
            data.push(suffix.len() as u8);
            data.extend_from_slice(suffix);
            if let Some(f) = write_freq {
                data.extend_from_slice(&f.to_le_bytes());
            }
            if let Some(p) = entry.prior {
                data.extend_from_slice(&p.to_le_bytes());
            }
            prev = w;
        }
    }

    let mut unified = Vec::with_capacity(8 + block_offsets.len() * 4 + data.len());
    unified.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    unified.extend_from_slice(&(num_blocks as u32).to_le_bytes());
    for &off in &block_offsets {
        unified.extend_from_slice(&off.to_le_bytes());
    }
    unified.extend_from_slice(&data);
    fs::write(out.join("english_unified.bin"), &unified).unwrap();

    let provenance = format!(
        "CANTONESE_ENGINE_DATA_FNV1A:english_valid_words.txt={:016x}:lexicon.tsv={:016x}:priors.tsv={:016x}",
        fnv1a_64(valid_raw.as_bytes()),
        fnv1a_64(lex_raw.as_bytes()),
        fnv1a_64(pr_raw.as_bytes()),
    );
    fs::write(out.join("provenance.txt"), provenance).unwrap();
}
