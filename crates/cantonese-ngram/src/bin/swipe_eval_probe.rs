//! End-to-end evaluation, dev hyperparameter calibration, and latency benchmark
//! for English swipe typing (`SwipeEncoder` + `SwipeLexicon` + `NeuralLanguageModel`).

use cantonese_engine::NeuralLanguageModel;
use cantonese_engine::swipe::{
    SwipeDecodeConfig, SwipeEncoder, NUM_CTC_CLASSES, NUM_FRAMES,
};
use serde::Deserialize;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Deserialize)]
struct FutoKey {
    letter: String,
    cx: f32,
    cy: f32,
}

#[derive(Deserialize)]
struct FutoLayout {
    keys: Vec<FutoKey>,
}

#[derive(Deserialize)]
struct RawPoint {
    x: f32,
    y: f32,
    t: f32,
}

#[derive(Deserialize)]
struct RawSwipeRow {
    word: Option<String>,
    sentence: Option<String>,
    word_idx: Option<usize>,
    canvas_width: Option<f32>,
    canvas_height: Option<f32>,
    data: Option<Vec<RawPoint>>,
}

fn load_unit_centers(path: &PathBuf) -> [f32; 52] {
    let raw = std::fs::read_to_string(path).expect("read qwerty.json");
    let layout: FutoLayout = serde_json::from_str(&raw).expect("parse qwerty.json");
    let mut centers = [0f32; 52];
    let mut count = 0usize;
    for k in layout.keys {
        if k.letter.len() == 1 {
            let b = k.letter.as_bytes()[0];
            if b.is_ascii_lowercase() {
                let idx = (b - b'a') as usize * 2;
                centers[idx] = k.cx;
                centers[idx + 1] = k.cy;
                count += 1;
            }
        }
    }
    assert_eq!(count, 26, "Expected 26 letters in qwerty.json");
    centers
}

fn clean_surface(raw_word: &str) -> Option<String> {
    let normalized = raw_word.replace('’', "'");
    let trimmed = normalized
        .trim()
        .trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '\'');
    if trimmed.is_empty() || trimmed.bytes().any(|b| b.is_ascii_digit()) {
        return None;
    }
    let letter_count = trimmed
        .bytes()
        .filter(|b| b.is_ascii_alphabetic())
        .count();
    if !(1..=28).contains(&letter_count) {
        return None;
    }
    if !trimmed
        .bytes()
        .all(|b| b.is_ascii_alphabetic() || b == b'\'')
    {
        return None;
    }
    Some(trimmed.to_owned())
}

struct EvalSample {
    surface: String,
    lower: String,
    left: String,
    centers_xy: [f32; 52],
    points_xyt: Vec<f32>,
}

fn load_samples(jsonl_path: &PathBuf, unit_centers: &[f32; 52], max_samples: usize) -> Vec<EvalSample> {
    let file = File::open(jsonl_path).expect("open jsonl");
    let reader = BufReader::new(file);
    let mut out = Vec::new();

    for line in reader.lines() {
        let Ok(line) = line else { continue };
        if line.trim().is_empty() {
            continue;
        }
        let Ok(row) = serde_json::from_str::<RawSwipeRow>(&line) else {
            continue;
        };
        let Some(raw_word) = row.word.as_deref() else {
            continue;
        };
        let Some(surface) = clean_surface(raw_word) else {
            continue;
        };
        let Some(pts) = row.data else { continue };
        if pts.len() < 2 {
            continue;
        }
        let mut cw = row.canvas_width.unwrap_or(400.0);
        let mut ch = row.canvas_height.unwrap_or(170.0);
        if cw <= 10.0 || ch <= 10.0 {
            cw = 400.0;
            ch = 170.0;
        }

        let mut centers_xy = [0f32; 52];
        let mut x_min = f32::INFINITY;
        let mut x_max = f32::NEG_INFINITY;
        let mut y_min = f32::INFINITY;
        let mut y_max = f32::NEG_INFINITY;
        for k in 0..26 {
            let cx = unit_centers[2 * k] * cw;
            let cy = unit_centers[2 * k + 1] * ch;
            centers_xy[2 * k] = cx;
            centers_xy[2 * k + 1] = cy;
            x_min = x_min.min(cx);
            x_max = x_max.max(cx);
            y_min = y_min.min(cy);
            y_max = y_max.max(cy);
        }
        let pitch_x = ((x_max - x_min) / 9.0).max(1e-4);
        let pitch_y = ((y_max - y_min) / 2.0).max(1e-4);

        let mut points_xyt = Vec::with_capacity(pts.len() * 3);
        let mut total_arc = 0.0f32;
        let mut prev_u = 0.0f32;
        let mut prev_v = 0.0f32;
        for (i, p) in pts.iter().enumerate() {
            let px = p.x * cw;
            let py = p.y * ch;
            let u = ((px - x_min) / pitch_x).clamp(-2.0, 11.0);
            let v = ((py - y_min) / pitch_y).clamp(-2.0, 4.0);
            if i > 0 {
                total_arc += (u - prev_u).hypot(v - prev_v);
            }
            prev_u = u;
            prev_v = v;
            points_xyt.push(px);
            points_xyt.push(py);
            points_xyt.push(p.t);
        }

        let letter_len = surface.bytes().filter(|b| b.is_ascii_alphabetic()).count();
        if letter_len >= 2 && total_arc < 0.15 {
            continue;
        }

        let sent = row.sentence.unwrap_or_default();
        let w_idx = row.word_idx.unwrap_or(0);
        let toks: Vec<&str> = sent.split_whitespace().collect();
        let left = if w_idx > 0 && w_idx <= toks.len() {
            format!("{} ", toks[..w_idx].join(" "))
        } else {
            String::new()
        };
        let lower = surface.to_ascii_lowercase();
        out.push(EvalSample {
            surface,
            lower,
            left,
            centers_xy,
            points_xyt,
        });
        if max_samples > 0 && out.len() >= max_samples {
            break;
        }
    }
    out
}

fn our_alphanum_centers(
    available_width_dp: f32,
    row_height_dp: f32,
    dpi_scale: f32,
    offset_x: f32,
    offset_y: f32,
) -> [f32; 52] {
    let mut c = [0f32; 52];
    let std_w = available_width_dp / 10.0;
    for (i, &ch) in b"qwertyuiop".iter().enumerate() {
        let idx = (ch - b'a') as usize * 2;
        c[idx] = ((i as f32 + 0.5) * std_w) * dpi_scale + offset_x;
        c[idx + 1] = (0.5 * row_height_dp) * dpi_scale + offset_y;
    }
    for (i, &ch) in b"asdfghjkl".iter().enumerate() {
        let idx = (ch - b'a') as usize * 2;
        c[idx] = ((i as f32 + 1.0) * std_w) * dpi_scale + offset_x;
        c[idx + 1] = (1.5 * row_height_dp) * dpi_scale + offset_y;
    }
    let total_gaps = 8.0 * 5.0;
    let usable = (available_width_dp - total_gaps).max(10.0);
    let total_weights = 2.0 * 1.56 + 7.0;
    let unit_w = usable / total_weights;
    let shift_w = 1.56 * unit_w;
    let mut x_cursor = shift_w + 5.0;
    for &ch in b"zxcvbnm" {
        let idx = (ch - b'a') as usize * 2;
        c[idx] = (x_cursor + 0.5 * unit_w) * dpi_scale + offset_x;
        c[idx + 1] = (2.5 * row_height_dp) * dpi_scale + offset_y;
        x_cursor += unit_w + 5.0;
    }
    c
}

fn eval_split(
    name: &str,
    samples: &[EvalSample],
    encoder: &SwipeEncoder,
    lm: &mut NeuralLanguageModel,
    cfg: &SwipeDecodeConfig,
) {
    let mut iso_cfg = *cfg;
    iso_cfg.context_weight = 0.0;

    let mut top1_iso = 0usize;
    let mut top3_iso = 0usize;
    let mut top1_ctx = 0usize;
    let mut top3_ctx = 0usize;
    let mut top1_cased = 0usize;
    let mut apos_total = 0usize;
    let mut apos_top1_ctx = 0usize;
    let mut has_ctx_total = 0usize;
    let mut has_ctx_top1_iso = 0usize;
    let mut has_ctx_top1_ctx = 0usize;
    let mut len_tot = [0usize; 4]; // 1-2, 3-4, 5-6, 7+
    let mut len_hit = [0usize; 4];

    let mut latencies_us = Vec::with_capacity(samples.len());
    let t_start = Instant::now();

    for s in samples {
        let t0 = Instant::now();
        let feats = SwipeEncoder::featurize(&s.points_xyt, &s.centers_xy).unwrap();
        let (ctc_logp, start_logp, end_logp) = encoder.forward(&feats).unwrap();
        let ctx_cands = lm
            .swipe_suggestions_from_posteriors(
                &s.left,
                &ctc_logp,
                &start_logp,
                &end_logp,
                false,
                false,
                true,
                cfg,
                5,
            )
            .unwrap();
        latencies_us.push(t0.elapsed().as_secs_f64() * 1e6);

        let iso_cands = lm
            .swipe_suggestions_from_posteriors(
                "",
                &ctc_logp,
                &start_logp,
                &end_logp,
                false,
                false,
                true,
                &iso_cfg,
                5,
            )
            .unwrap();

        let iso_hit1 = iso_cands
            .first()
            .is_some_and(|c| c.word.eq_ignore_ascii_case(&s.lower));
        let iso_hit3 = iso_cands
            .iter()
            .take(3)
            .any(|c| c.word.eq_ignore_ascii_case(&s.lower));
        let ctx_hit1 = ctx_cands
            .first()
            .is_some_and(|c| c.word.eq_ignore_ascii_case(&s.lower));
        let ctx_hit3 = ctx_cands
            .iter()
            .take(3)
            .any(|c| c.word.eq_ignore_ascii_case(&s.lower));
        let exact_hit1 = ctx_cands.first().is_some_and(|c| c.word == s.surface);

        if iso_hit1 {
            top1_iso += 1;
        }
        if iso_hit3 {
            top3_iso += 1;
        }
        if ctx_hit1 {
            top1_ctx += 1;
        }
        let n_alpha = s.lower.bytes().filter(|b| b.is_ascii_alphabetic()).count();
        let lb = match n_alpha {
            0..=2 => 0,
            3..=4 => 1,
            5..=6 => 2,
            _ => 3,
        };
        len_tot[lb] += 1;
        if ctx_hit1 {
            len_hit[lb] += 1;
        }
        if ctx_hit3 {
            top3_ctx += 1;
        }
        if exact_hit1 {
            top1_cased += 1;
        }
        if s.lower.contains('\'') {
            apos_total += 1;
            if ctx_hit1 {
                apos_top1_ctx += 1;
            }
        }
        if !s.left.is_empty() {
            has_ctx_total += 1;
            if iso_hit1 {
                has_ctx_top1_iso += 1;
            }
            if ctx_hit1 {
                has_ctx_top1_ctx += 1;
            }
        }
    }

    latencies_us.sort_by(|a, b| a.total_cmp(b));
    let n = samples.len().max(1) as f64;
    let p50_ms = latencies_us[latencies_us.len() / 2] / 1000.0;
    let p95_ms = latencies_us[(latencies_us.len() * 95) / 100] / 1000.0;
    let p99_ms = latencies_us[(latencies_us.len() * 99) / 100] / 1000.0;
    let mean_ms = latencies_us.iter().sum::<f64>() / n / 1000.0;

    println!("=== Split: {name} (N={}) in {:.1}s ===", samples.len(), t_start.elapsed().as_secs_f64());
    println!(
        "  Isolated (Unigram only): Top-1 = {:.2}% ({}/{}) | Top-3 = {:.2}%",
        100.0 * top1_iso as f64 / n,
        top1_iso,
        samples.len(),
        100.0 * top3_iso as f64 / n
    );
    println!(
        "  Contextual (+ Shared CNN): Top-1 = {:.2}% ({}/{}) | Top-3 = {:.2}% | Exact-Case Top-1 = {:.2}%",
        100.0 * top1_ctx as f64 / n,
        top1_ctx,
        samples.len(),
        100.0 * top3_ctx as f64 / n,
        100.0 * top1_cased as f64 / n
    );
    if has_ctx_total > 0 {
        println!(
            "  Non-empty Context Subset (N={}): Isolated Top-1 = {:.2}% -> Contextual Top-1 = {:.2}% ({:+.2}%)",
            has_ctx_total,
            100.0 * has_ctx_top1_iso as f64 / has_ctx_total as f64,
            100.0 * has_ctx_top1_ctx as f64 / has_ctx_total as f64,
            100.0 * (has_ctx_top1_ctx as f64 - has_ctx_top1_iso as f64) / has_ctx_total as f64
        );
    }
    if apos_total > 0 {
        println!(
            "  Contractions/Apostrophes (N={}): Contextual Top-1 = {:.2}%",
            apos_total,
            100.0 * apos_top1_ctx as f64 / apos_total as f64
        );
    }
    println!(
        "  By Length (Top-1): 1-2={:.2}% ({}/{}) | 3-4={:.2}% ({}/{}) | 5-6={:.2}% ({}/{}) | 7+={:.2}% ({}/{})",
        100.0 * len_hit[0] as f64 / len_tot[0].max(1) as f64, len_hit[0], len_tot[0],
        100.0 * len_hit[1] as f64 / len_tot[1].max(1) as f64, len_hit[1], len_tot[1],
        100.0 * len_hit[2] as f64 / len_tot[2].max(1) as f64, len_hit[2], len_tot[2],
        100.0 * len_hit[3] as f64 / len_tot[3].max(1) as f64, len_hit[3], len_tot[3],
    );
    println!(
        "  End-to-End CPU Latency (featurize + INT8 Conformer + 169k-trie + CNN LM): mean={:.3}ms | p50={:.3}ms | p95={:.3}ms | p99={:.3}ms",
        mean_ms, p50_ms, p95_ms, p99_ms
    );
}

fn tune_on_dev(
    samples: &[EvalSample],
    encoder: &SwipeEncoder,
    lm: &mut NeuralLanguageModel,
) -> SwipeDecodeConfig {
    println!("Precomputing encoder posteriors + LM logp on {} dev samples for calibration...", samples.len());
    struct Cached {
        ctc: [f32; NUM_FRAMES * NUM_CTC_CLASSES],
        start: [f32; 26],
        end: [f32; 26],
        left: String,
        lower: String,
        surface: String,
        logp: std::sync::Arc<Vec<f32>>,
    }
    let mut ctx_cache: std::collections::HashMap<String, std::sync::Arc<Vec<f32>>> =
        std::collections::HashMap::new();
    let mut cached = Vec::with_capacity(samples.len());
    for s in samples {
        let feats = SwipeEncoder::featurize(&s.points_xyt, &s.centers_xy).unwrap();
        let (ctc, start, end) = encoder.forward(&feats).unwrap();
        let logp = if let Some(existing) = ctx_cache.get(&s.left) {
            std::sync::Arc::clone(existing)
        } else {
            let ctx = lm.context(&s.left, "");
            let lp = std::sync::Arc::new(lm.log_probabilities(&ctx).unwrap());
            ctx_cache.insert(s.left.clone(), std::sync::Arc::clone(&lp));
            lp
        };
        cached.push(Cached {
            ctc,
            start,
            end,
            left: s.left.clone(),
            lower: s.lower.clone(),
            surface: s.surface.clone(),
            logp,
        });
    }
    println!("Cached {} samples ({} unique left contexts).", cached.len(), ctx_cache.len());

    let eval_cfg = |cfg: &SwipeDecodeConfig, lm_ref: &mut NeuralLanguageModel| -> (usize, usize, usize) {
        let mut ctx_hits = 0usize;
        let mut exact_hits = 0usize;
        let mut top3_hits = 0usize;
        for c in &cached {
            let cands = lm_ref
                .swipe_suggestions_from_cached_logp(
                    &c.left,
                    Some(&c.logp),
                    &c.ctc,
                    &c.start,
                    &c.end,
                    false,
                    false,
                    true,
                    cfg,
                    3,
                )
                .unwrap();
            if let Some(top) = cands.first() {
                if top.word.eq_ignore_ascii_case(&c.lower) {
                    ctx_hits += 1;
                }
                if top.word == c.surface {
                    exact_hits += 1;
                }
            }
            if cands.iter().take(3).any(|cand| cand.word.eq_ignore_ascii_case(&c.lower)) {
                top3_hits += 1;
            }
        }
        (ctx_hits, exact_hits, top3_hits)
    };

    let mut best_cfg = SwipeDecodeConfig::default();
    let mut best_score = eval_cfg(&best_cfg, lm);
    println!(
        "  [baseline default] uni={:.2} ctx={:.2} len={:.2} st={:.2} en={:.2} lk={:.2} clamp=[{:.1},{:.1}] -> Top-1={:.2}% ({}/{}) Exact={:.2}%",
        best_cfg.unigram_weight,
        best_cfg.context_weight,
        best_cfg.length_bonus,
        best_cfg.start_weight,
        best_cfg.end_weight,
        best_cfg.lookahead_weight,
        best_cfg.ctx_gain_min,
        best_cfg.ctx_gain_max,
        100.0 * best_score.0 as f64 / cached.len() as f64,
        best_score.0,
        cached.len(),
        100.0 * best_score.1 as f64 / cached.len() as f64,
    );

    // Stage 1: Decoupled 2D grid over beam_length_bonus (frontier heuristic) vs final length_bonus
    for &beam_len in &[0.50f32, 1.50, 2.50, 3.50] {
        for &final_len in &[0.30f32, 0.80, 1.40, 2.00, 2.60, 3.20] {
            let cfg = SwipeDecodeConfig {
                beam_length_bonus: beam_len,
                length_bonus: final_len,
                ..best_cfg
            };
            if !passes_multi_device_invariance(encoder, lm, &cfg) {
                continue;
            }
            let sc = eval_cfg(&cfg, lm);
            println!(
                "  [grid] beam_len={:.2} final_len={:.2} -> Top-1={:.2}% ({}/{}) Exact={:.2}% Top-3={:.2}%",
                beam_len,
                final_len,
                100.0 * sc.0 as f64 / cached.len() as f64,
                sc.0,
                cached.len(),
                100.0 * sc.1 as f64 / cached.len() as f64,
                100.0 * sc.2 as f64 / cached.len() as f64,
            );
            if sc > best_score {
                best_score = sc;
                best_cfg = cfg;
            }
        }
    }

    // Stage 2: Coordinate refinement over beta_LM, alpha, start_weight, end_weight, lookahead_weight
    for &uni_w in &[0.40f32, 0.50, 0.60, 0.70] {
        for &ctx_w in &[0.90f32, 0.94, 0.96, 0.98] {
            let cfg = SwipeDecodeConfig {
                unigram_weight: uni_w,
                context_weight: ctx_w,
                ..best_cfg
            };
            if !passes_multi_device_invariance(encoder, lm, &cfg) {
                continue;
            }
            let sc = eval_cfg(&cfg, lm);
            if sc > best_score {
                best_score = sc;
                best_cfg = cfg;
                println!(
                    "  [stage2 lm] beta={:.2} alpha={:.3} -> Top-1={:.2}% ({}/{}) Top-3={:.2}%",
                    uni_w,
                    ctx_w,
                    100.0 * sc.0 as f64 / cached.len() as f64,
                    sc.0,
                    cached.len(),
                    100.0 * sc.2 as f64 / cached.len() as f64,
                );
            }
        }
    }

    for &st_w in &[0.25f32, 0.40, 0.55, 0.70] {
        for &en_w in &[0.10f32, 0.25, 0.40, 0.55] {
            let cfg = SwipeDecodeConfig {
                start_weight: st_w,
                end_weight: en_w,
                ..best_cfg
            };
            if !passes_multi_device_invariance(encoder, lm, &cfg) {
                continue;
            }
            let sc = eval_cfg(&cfg, lm);
            if sc > best_score {
                best_score = sc;
                best_cfg = cfg;
                println!("  [stage2 start/end] st={:.2} en={:.2} -> Top-1={:.2}% ({}/{})", st_w, en_w, 100.0 * sc.0 as f64 / cached.len() as f64, sc.0, cached.len());
            }
        }
    }

    for &lk_w in &[0.20f32, 0.30, 0.40, 0.50] {
        let cfg = SwipeDecodeConfig {
            lookahead_weight: lk_w,
            ..best_cfg
        };
        if !passes_multi_device_invariance(encoder, lm, &cfg) {
            continue;
        }
        let sc = eval_cfg(&cfg, lm);
        if sc > best_score {
            best_score = sc;
            best_cfg = cfg;
            println!("  [stage2 lookahead] lk={:.2} -> Top-1={:.2}% ({}/{})", lk_w, 100.0 * sc.0 as f64 / cached.len() as f64, sc.0, cached.len());
        }
    }

    // Stage 3: Fine local neighborhood around best (beam_len, final_len, beta)
    let base_bl = best_cfg.beam_length_bonus;
    let base_fl = best_cfg.length_bonus;
    let base_u = best_cfg.unigram_weight;
    for dbl in [-0.40f32, 0.0, 0.40] {
        for dfl in [-0.25f32, 0.0, 0.25] {
            for du in [-0.05f32, 0.0, 0.05] {
                let cfg = SwipeDecodeConfig {
                    beam_length_bonus: (base_bl + dbl).max(0.0),
                    length_bonus: (base_fl + dfl).max(0.0),
                    unigram_weight: (base_u + du).max(0.05),
                    ..best_cfg
                };
                if !passes_multi_device_invariance(encoder, lm, &cfg) {
                    continue;
                }
                let sc = eval_cfg(&cfg, lm);
                if sc > best_score {
                    best_score = sc;
                    best_cfg = cfg;
                    println!(
                        "  [stage3 fine] beam_len={:.2} final_len={:.2} beta={:.2} -> Top-1={:.2}% ({}/{}) Exact={:.2}%",
                        cfg.beam_length_bonus,
                        cfg.length_bonus,
                        cfg.unigram_weight,
                        100.0 * sc.0 as f64 / cached.len() as f64,
                        sc.0,
                        cached.len(),
                        100.0 * sc.1 as f64 / cached.len() as f64,
                    );
                }
            }
        }
    }

    println!("Selected best dev config: {best_cfg:?}");
    best_cfg
}

fn passes_multi_device_invariance(encoder: &SwipeEncoder, lm: &mut NeuralLanguageModel, cfg: &SwipeDecodeConfig) -> bool {
    let devices = [
        (320.0f32, 50.0f32, 2.0f32, 16.0f32, 80.0f32),
        (404.0f32, 57.0f32, 2.75f32, 22.0f32, 140.0f32),
        (680.0f32, 62.0f32, 3.0f32, 48.0f32, 180.0f32),
        (880.0f32, 52.0f32, 2.5f32, 100.0f32, 60.0f32),
    ];
    let test_phrases = [
        ("", "Hello"),
        ("Hello ", "world"),
        ("I ", "don't"),
        ("I think ", "it's"),
        ("The company increased ", "its"),
        ("Welcome to Hong ", "Kong"),
        ("See you ", "tomorrow"),
        ("Thank ", "you"),
    ];
    for (w_dp, h_dp, dpi, ox, oy) in devices {
        let centers = our_alphanum_centers(w_dp, h_dp, dpi, ox, oy);
        for &(left, target) in &test_phrases {
            let letters: Vec<usize> = target
                .bytes()
                .filter(|b| b.is_ascii_alphabetic())
                .map(|b| (b.to_ascii_lowercase() - b'a') as usize)
                .collect();
            let mut pts = Vec::new();
            let mut t_ms = 1000.0f32;
            for w in letters.windows(2) {
                let (x0, y0) = (centers[2 * w[0]], centers[2 * w[0] + 1]);
                let (x1, y1) = (centers[2 * w[1]], centers[2 * w[1] + 1]);
                for step in 0..10 {
                    let u = step as f32 / 10.0;
                    let a = 0.5 * (1.0 - (std::f32::consts::PI * u).cos());
                    pts.push(x0 * (1.0 - a) + x1 * a);
                    pts.push(y0 * (1.0 - a) + y1 * a);
                    pts.push(t_ms);
                    t_ms += 12.0;
                }
            }
            let last = *letters.last().unwrap();
            pts.push(centers[2 * last]);
            pts.push(centers[2 * last + 1]);
            pts.push(t_ms);

            let cands = lm
                .swipe_suggestions(encoder, left, &pts, &centers, false, false, true, cfg, 5)
                .unwrap();
            if cands.first().map(|c| c.word.as_str()) != Some(target) {
                return false;
            }
        }
    }
    true
}

fn check_multi_device_invariance(encoder: &SwipeEncoder, lm: &mut NeuralLanguageModel, cfg: &SwipeDecodeConfig) {
    let devices = [
        ("Compact Portrait (320dp @ 2.0x)", 320.0f32, 50.0f32, 2.0f32, 16.0f32, 80.0f32),
        ("Standard Portrait (404dp @ 2.75x)", 404.0f32, 57.0f32, 2.75f32, 22.0f32, 140.0f32),
        ("Foldable Inner (680dp @ 3.0x)", 680.0f32, 62.0f32, 3.0f32, 48.0f32, 180.0f32),
        ("Tablet Landscape (880dp @ 2.5x)", 880.0f32, 52.0f32, 2.5f32, 100.0f32, 60.0f32),
    ];
    let test_phrases = [
        ("", "Hello"),
        ("Hello ", "world"),
        ("I ", "don't"),
        ("I think ", "it's"),
        ("The company increased ", "its"),
        ("Welcome to Hong ", "Kong"),
        ("See you ", "tomorrow"),
        ("Thank ", "you"),
    ];
    println!("=== Multi-Device Screen-Size & Aspect-Ratio Check (AlphaNumPanel) ===");
    for (dev_name, w_dp, h_dp, dpi, ox, oy) in devices {
        let centers = our_alphanum_centers(w_dp, h_dp, dpi, ox, oy);
        let mut hits = 0usize;
        for &(left, target) in &test_phrases {
            let letters: Vec<usize> = target
                .bytes()
                .filter(|b| b.is_ascii_alphabetic())
                .map(|b| (b.to_ascii_lowercase() - b'a') as usize)
                .collect();
            let mut pts = Vec::new();
            let mut t_ms = 1000.0f32;
            for w in letters.windows(2) {
                let (x0, y0) = (centers[2 * w[0]], centers[2 * w[0] + 1]);
                let (x1, y1) = (centers[2 * w[1]], centers[2 * w[1] + 1]);
                for step in 0..10 {
                    // Minimum-jerk cosine easing (bell-shaped transit speed, natural pivot slowdown)
                    let u = step as f32 / 10.0;
                    let a = 0.5 * (1.0 - (std::f32::consts::PI * u).cos());
                    pts.push(x0 * (1.0 - a) + x1 * a);
                    pts.push(y0 * (1.0 - a) + y1 * a);
                    pts.push(t_ms);
                    t_ms += 12.0;
                }
            }
            let last = *letters.last().unwrap();
            pts.push(centers[2 * last]);
            pts.push(centers[2 * last + 1]);
            pts.push(t_ms);

            let cands = lm
                .swipe_suggestions(encoder, left, &pts, &centers, false, false, true, cfg, 5)
                .unwrap();
            let top = cands.first().map(|c| c.word.as_str()).unwrap_or("<empty>");
            if top == target {
                hits += 1;
            } else {
                println!("    [{dev_name}] '{left}' + swipe({target}) -> got '{top}' (top3: {:?})",
                    cands.iter().take(3).map(|c| &c.word).collect::<Vec<_>>());
            }
        }
        println!("  {dev_name}: {}/{} exact contextual matches", hits, test_phrases.len());
    }
}

#[derive(Deserialize)]
struct UserSwipeRow {
    left: String,
    target: String,
    signal: String,
    centers: Vec<f32>,
    points: Vec<f32>,
}

fn eval_user_jsonl(
    path: &PathBuf,
    encoder: &SwipeEncoder,
    lm: &mut NeuralLanguageModel,
    cfg: &SwipeDecodeConfig,
    diagnose: bool,
) {
    let raw = std::fs::read_to_string(path).expect("read user swipe jsonl");
    let rows: Vec<UserSwipeRow> = raw
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("parse user swipe row"))
        .collect();
    let mut total = 0usize;
    let mut top1 = 0usize;
    let mut top3 = 0usize;
    let mut top8 = 0usize;
    let mut in_beam = 0usize;
    let mut hard_total = 0usize;
    let mut hard_top1 = 0usize;
    let mut hard_top3 = 0usize;
    let mut hard_top8 = 0usize;
    let mut hard_in_beam = 0usize;
    let mut lats = Vec::with_capacity(rows.len());

    for r in &rows {
        if r.centers.len() != 52 || r.points.len() < 6 || r.points.len() % 3 != 0 {
            continue;
        }
        let t0 = Instant::now();
        let feats = SwipeEncoder::featurize(&r.points, &r.centers).unwrap();
        let (ctc, start, end) = encoder.forward(&feats).unwrap();
        let cands = lm
            .swipe_suggestions_from_posteriors(
                &r.left, &ctc, &start, &end, false, false, true, cfg, 128,
            )
            .unwrap();
        lats.push(t0.elapsed().as_secs_f64() * 1e3);
        let tgt = r.target.to_ascii_lowercase();
        let pos = cands.iter().position(|c| c.word.to_ascii_lowercase() == tgt);
        total += 1;
        let is_hard = r.signal != "swipe_accepted";
        if is_hard {
            hard_total += 1;
        }
        if let Some(p) = pos {
            in_beam += 1;
            if is_hard { hard_in_beam += 1; }
            if p == 0 {
                top1 += 1;
                if is_hard { hard_top1 += 1; }
            }
            if p < 3 {
                top3 += 1;
                if is_hard { hard_top3 += 1; }
            }
            if p < 8 {
                top8 += 1;
                if is_hard { hard_top8 += 1; }
            }
        }
        if diagnose && pos != Some(0) {
            let letters: Vec<usize> = tgt
                .bytes()
                .filter(|b| b.is_ascii_lowercase())
                .map(|b| (b - b'a') as usize)
                .collect();
            let best_s = start.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let best_e = end.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let ds = letters.first().map(|&c| start[c] - best_s).unwrap_or(0.0);
            let de = letters.last().map(|&c| end[c] - best_e).unwrap_or(0.0);
            let top5: Vec<String> = cands
                .iter()
                .take(5)
                .map(|c| format!("{}({:.1}={:.1}+{:.1})", c.word, c.score, c.acoustic_score, c.lm_score))
                .collect();
            let rank_str = match pos {
                Some(p) => {
                    let c = &cands[p];
                    format!("#{} ({:.1}={:.1}+{:.1})", p + 1, c.score, c.acoustic_score, c.lm_score)
                }
                None => "NOT_IN_BEAM".to_string(),
            };
            println!(
                "  [{}] tgt='{}' left='{}' rank={} dStart={:.2} dEnd={:.2} | top5={:?}",
                if is_hard { &r.signal } else { "ACCEPTED_FLIP" },
                r.target,
                r.left.chars().rev().take(24).collect::<String>().chars().rev().collect::<String>(),
                rank_str,
                ds,
                de,
                top5,
            );
        }
    }
    lats.sort_by(f64::total_cmp);
    let med = lats.get(lats.len() / 2).copied().unwrap_or(0.0);
    let p95 = lats.get((lats.len() * 95) / 100).copied().unwrap_or(0.0);
    println!(
        "=== User Clean Swipes ({total} total, {hard_total} hard/missed) ===\n  Overall: Top-1 {top1}/{total} ({:.2}%), Top-3 {top3}/{total} ({:.2}%), Top-8 {top8}/{total} ({:.2}%), InBeam {in_beam}/{total} ({:.2}%)\n  Hard:    Top-1 {hard_top1}/{hard_total} ({:.2}%), Top-3 {hard_top3}/{hard_total} ({:.2}%), Top-8 {hard_top8}/{hard_total} ({:.2}%), InBeam {hard_in_beam}/{hard_total} ({:.2}%)\n  Latency: median={med:.2}ms p95={p95:.2}ms",
        100.0 * top1 as f64 / total.max(1) as f64,
        100.0 * top3 as f64 / total.max(1) as f64,
        100.0 * top8 as f64 / total.max(1) as f64,
        100.0 * in_beam as f64 / total.max(1) as f64,
        100.0 * hard_top1 as f64 / hard_total.max(1) as f64,
        100.0 * hard_top3 as f64 / hard_total.max(1) as f64,
        100.0 * hard_top8 as f64 / hard_total.max(1) as f64,
        100.0 * hard_in_beam as f64 / hard_total.max(1) as f64,
    );
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut cnn_path = PathBuf::from(
        "/Users/tony/Documents/keyboard/cantonese-voice-keyboard/app/src/main/assets/language_model/model.cng",
    );
    let mut swipe_path: Option<PathBuf> = None;
    let mut futo_dir = PathBuf::from("/Volumes/SSD/swipe-typing/futo");
    let mut user_jsonl: Option<PathBuf> = None;
    let mut dev_limit = 5000usize;
    let mut test_limit = 0usize; // 0 = full 49,184 split
    let mut tune = false;
    let mut run_test = false;
    let mut diagnose_user = false;
    let mut tune_json: Option<PathBuf> = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--cnn" => cnn_path = PathBuf::from(args.next().unwrap()),
            "--swipe" => swipe_path = Some(PathBuf::from(args.next().unwrap())),
            "--futo-dir" => futo_dir = PathBuf::from(args.next().unwrap()),
            "--user-jsonl" => user_jsonl = Some(PathBuf::from(args.next().unwrap())),
            "--dev-limit" => dev_limit = args.next().unwrap().parse().unwrap(),
            "--test-limit" => test_limit = args.next().unwrap().parse().unwrap(),
            "--tune" => tune = true,
            "--tune-json" => tune_json = Some(PathBuf::from(args.next().unwrap())),
            "--test" => run_test = true,
            "--diagnose-user" => diagnose_user = true,
            other => panic!("Unknown argument: {other}"),
        }
    }

    let cnn_bytes = std::fs::read(&cnn_path).expect("read model.cng");
    let mut lm = NeuralLanguageModel::from_bytes(&cnn_bytes).expect("parse model.cng");
    let encoder = if let Some(p) = swipe_path {
        let bytes = std::fs::read(p).expect("read english_swipe.bin");
        SwipeEncoder::from_bytes(&bytes).expect("parse english_swipe.bin")
    } else {
        (*SwipeEncoder::embedded().expect("embedded english_swipe.bin")).clone_or_from_embedded()
    };

    let unit_centers = load_unit_centers(&futo_dir.join("swipe-5/layouts/qwerty.json"));
    let dev_samples = if dev_limit > 0 {
        load_samples(&futo_dir.join("dev.jsonl"), &unit_centers, dev_limit)
    } else {
        Vec::new()
    };
    let cfg = if tune {
        let best = tune_on_dev(&dev_samples, &encoder, &mut lm);
        if let Some(ref out_path) = tune_json {
            std::fs::write(out_path, serde_json::to_string_pretty(&best).unwrap() + "\n")
                .expect("write tune_json");
        }
        best
    } else {
        SwipeDecodeConfig::default()
    };

    if !dev_samples.is_empty() {
        eval_split("dev", &dev_samples, &encoder, &mut lm, &cfg);
    }
    if let Some(ref up) = user_jsonl {
        eval_user_jsonl(up, &encoder, &mut lm, &cfg, diagnose_user);
    }
    check_multi_device_invariance(&encoder, &mut lm, &cfg);

    if run_test {
        let test_samples = load_samples(&futo_dir.join("test.jsonl"), &unit_centers, test_limit);
        eval_split("test (HELD-OUT)", &test_samples, &encoder, &mut lm, &cfg);
    }
}

trait AsOwnedEncoder {
    fn clone_or_from_embedded(&self) -> SwipeEncoder;
}

impl AsOwnedEncoder for SwipeEncoder {
    fn clone_or_from_embedded(&self) -> SwipeEncoder {
        SwipeEncoder::from_bytes(include_bytes!("../english_swipe.bin")).unwrap()
    }
}
