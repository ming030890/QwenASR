//! Coordinate channel: embedded generative spatial+character touch model plus legacy
//! `--touch-model` TSI probe support.
use serde::Deserialize;
use std::sync::OnceLock;

const QWERTY_ROWS: [&str; 3] = ["qwertyuiop", "asdfghjkl", "zxcvbnm"];

#[derive(Deserialize)]
pub(crate) struct SpatialTouchModel {
    schema: String,
    degrees_of_freedom: f64,
    sigma_x: f64,
    sigma_y: f64,
    cognitive_lambda: f64,
    text_cost_budgets: [f32; 5],
    touch_cost_budgets: [f32; 5],
}

static EMBEDDED_SPATIAL: OnceLock<SpatialTouchModel> = OnceLock::new();

impl SpatialTouchModel {
    pub(crate) fn embedded() -> &'static Self {
        EMBEDDED_SPATIAL.get_or_init(|| {
            let m: Self = serde_json::from_str(include_str!("english_touch.json"))
                .expect("Invalid embedded english_touch.json");
            assert_eq!(m.schema, "spatial-touch-channel-v1");
            assert!(m.sigma_x > 0.0 && m.sigma_y > 0.0 && m.degrees_of_freedom > 0.0);
            assert!((0.0..1.0).contains(&m.cognitive_lambda));
            m
        })
    }

    pub(crate) fn cost_budget(&self, input_len: usize, has_touch: bool) -> f32 {
        let bucket = match input_len {
            0..=2 => 0,
            3 => 1,
            4 => 2,
            5 => 3,
            _ => 4,
        };
        if has_touch {
            self.touch_cost_budgets[bucket]
        } else {
            self.text_cost_budgets[bucket]
        }
    }

    /// Normalize either 52-float `[cx, cy] * 26` (inferring pitch from QWERTY rows/cols)
    /// or 104-float `[cx, cy, w, h] * 26` into `[[cx, cy, w, h]; 26]`.
    pub(crate) fn normalize_geometry(geometry: &[f32]) -> Option<[[f64; 4]; 26]> {
        if geometry.len() == 104 {
            let mut out = [[0.0f64; 4]; 26];
            for (i, chunk) in geometry.chunks_exact(4).enumerate() {
                if !chunk.iter().all(|v| v.is_finite()) || chunk[2] <= 0.0 || chunk[3] <= 0.0 {
                    return None;
                }
                out[i] = [
                    chunk[0] as f64,
                    chunk[1] as f64,
                    chunk[2] as f64,
                    chunk[3] as f64,
                ];
            }
            return Some(out);
        }
        if geometry.len() == 52 {
            if !geometry.iter().all(|v| v.is_finite()) {
                return None;
            }
            let mut dxs = Vec::with_capacity(23);
            let mut row_ys = [0.0f64; 3];
            for (r, row) in QWERTY_ROWS.iter().enumerate() {
                let bytes = row.as_bytes();
                let mut ys: Vec<f64> = bytes
                    .iter()
                    .map(|&b| geometry[((b - b'a') as usize) * 2 + 1] as f64)
                    .collect();
                ys.sort_by(f64::total_cmp);
                row_ys[r] = ys[ys.len() / 2];
                for pair in bytes.windows(2) {
                    let x0 = geometry[((pair[0] - b'a') as usize) * 2] as f64;
                    let x1 = geometry[((pair[1] - b'a') as usize) * 2] as f64;
                    let d = (x1 - x0).abs();
                    if d > 0.0 {
                        dxs.push(d);
                    }
                }
            }
            if dxs.is_empty() {
                return None;
            }
            dxs.sort_by(f64::total_cmp);
            let kw = dxs[dxs.len() / 2];
            let dy01 = (row_ys[1] - row_ys[0]).abs();
            let dy12 = (row_ys[2] - row_ys[1]).abs();
            let kh = 0.5 * (dy01 + dy12);
            if kw <= 0.0 || kh <= 0.0 {
                return None;
            }
            let mut out = [[0.0f64; 4]; 26];
            for (i, chunk) in geometry.chunks_exact(2).enumerate() {
                out[i] = [chunk[0] as f64, chunk[1] as f64, kw, kh];
            }
            return Some(out);
        }
        None
    }

    /// Build exact per-position substitution cost table `[input.len()][29]` (indexed by `char_id`),
    /// blending bivariate Student-t spatial likelihood with `channel.json` cognitive transitions.
    /// Missing/NaN taps automatically fall back to exact `channel.json` substitution costs.
    pub(crate) fn sub_table(
        &self,
        input: &[u8],
        geometry: &[f32],
        points: &[f32],
        channel_sub: &[Vec<f64>],
        char_probs: &[[f64; 26]; 26],
    ) -> (Vec<[f32; 29]>, bool) {
        let geom = if points.len() == input.len() * 2 && !input.is_empty() && input.len() <= 32 {
            Self::normalize_geometry(geometry)
        } else {
            None
        };
        let nu = self.degrees_of_freedom;
        let half_nu_p2 = 0.5 * (nu + 2.0);
        let inv_sx = 1.0 / self.sigma_x;
        let inv_sy = 1.0 / self.sigma_y;
        let ln_1m_lam = (1.0 - self.cognitive_lambda).ln();
        let ln_lam = self.cognitive_lambda.ln();

        let mut table = vec![[0.0f32; 29]; input.len()];
        let mut any_touch = false;

        for (i, &obs_byte) in input.iter().enumerate() {
            let oid = match obs_byte {
                b'a'..=b'z' => (obs_byte - b'a' + 1) as usize,
                b'\'' => 27,
                b' ' => 28,
                _ => 0,
            };
            for c in 0..29 {
                table[i][c] = channel_sub[c][oid] as f32;
            }
            let Some(g) = geom else { continue };
            if !obs_byte.is_ascii_lowercase() {
                continue;
            }
            let px = points[i * 2] as f64;
            let py = points[i * 2 + 1] as f64;
            if !px.is_finite() || !py.is_finite() {
                continue;
            }
            any_touch = true;
            let oi = (obs_byte - b'a') as usize;
            let mut lpt = [0.0f64; 26];
            for k in 0..26 {
                let dx = ((px - g[k][0]) / g[k][2]) * inv_sx;
                let dy = ((py - g[k][1]) / g[k][3]) * inv_sy;
                let q = dx * dx + dy * dy;
                lpt[k] = -half_nu_p2 * (q / nu).ln_1p();
            }
            let lpt_obs = lpt[oi];
            let obs_t1 = ln_1m_lam + lpt_obs;
            let obs_t2 = ln_lam + char_probs[oi][oi].max(1e-12).ln() + lpt_obs;
            let obs_m = obs_t1.max(obs_t2);
            let ll_obs = obs_m + ((obs_t1 - obs_m).exp() + (obs_t2 - obs_m).exp()).ln();

            for c in 0..26 {
                if c == oi {
                    table[i][c + 1] = 0.0;
                    continue;
                }
                let t1 = ln_1m_lam + lpt[c];
                let t2 = ln_lam + char_probs[c][oi].max(1e-12).ln() + lpt_obs;
                let m = t1.max(t2);
                let ll_c = m + ((t1 - m).exp() + (t2 - m).exp()).ln();
                table[i][c + 1] = (ll_obs - ll_c).max(0.0) as f32;
            }
        }
        (table, any_touch)
    }
}

#[derive(Deserialize)]
struct KeyModel {
    mean: [f64; 2],
    inverse: [f64; 3],
    log_det: f64,
}

#[derive(Deserialize)]
pub struct TouchModel {
    schema: String,
    weight: f64,
    degrees_of_freedom: f64,
    max_log_ratio: f64,
    keys: Vec<KeyModel>,
}

impl TouchModel {
    pub fn from_json(json: &str) -> Result<Self, String> {
        let m: Self = serde_json::from_str(json).map_err(|e| e.to_string())?;
        if m.schema != "tsi-coordinate-v1" || m.keys.len() != 26 ||
            !m.weight.is_finite() || !(0. ..=2.).contains(&m.weight) ||
            m.degrees_of_freedom != 4. || !m.max_log_ratio.is_finite() ||
            !(0. ..=8.).contains(&m.max_log_ratio) || m.keys.iter().any(|k| {
                let [a,b,c] = k.inverse;
                !k.mean.iter().chain(k.inverse.iter()).all(|v|v.is_finite()) ||
                    !k.log_det.is_finite() || a <= 0. || c <= 0. || a*c-b*b <= 0.
            }) {
            return Err("Invalid TSI coordinate model".into());
        }
        Ok(m)
    }

    /// Geometry is [cx, cy, width, height] for a..z. Coordinates can be pixels
    /// or any common units: offsets are divided by each key's own dimensions.
    /// Missing/malformed evidence falls back to the existing text-only scorer.
    pub fn prepare(&self, typed: &str, geometry: &[f32], points: &[f32]) -> Option<TouchScorer> {
        if self.weight == 0. || typed.is_empty() || typed.len() > 32 ||
            !typed.bytes().all(|b| b.is_ascii_lowercase()) || geometry.len() != 104 ||
            points.len() != typed.len()*2 || geometry.chunks_exact(4).any(|g|
                !g.iter().all(|v|v.is_finite()) || g[2] <= 0. || g[3] <= 0.) {
            return None;
        }
        let scores = points.chunks_exact(2).map(|p| {
            if !p.iter().all(|v|v.is_finite()) {return None;}
            let mut row = [0.; 26];
            for (i, (g, k)) in geometry.chunks_exact(4).zip(&self.keys).enumerate() {
                let x = (p[0] as f64-g[0] as f64)/g[2] as f64-k.mean[0];
                let y = (p[1] as f64-g[1] as f64)/g[3] as f64-k.mean[1];
                let [a,b,c] = k.inverse;
                let q = (a*x*x+2.*b*x*y+c*y*y).max(0.);
                row[i] = -0.5*k.log_det-3.*(q/4.).ln_1p();
            }
            Some(row)
        }).collect();
        Some(TouchScorer { typed: typed.as_bytes().to_vec(), scores,
                           weight: self.weight as f32, cap: self.max_log_ratio })
    }
}

pub struct TouchScorer {
    typed: Vec<u8>,
    scores: Vec<Option<[f64; 26]>>,
    weight: f32,
    cap: f64,
}

impl TouchScorer {
    pub fn adjustment(&self, word: &str, edits: u8, completed: usize) -> f32 {
        let word = word.to_ascii_lowercase();
        if completed > 0 || word.len() != self.typed.len() ||
            !word.bytes().all(|b|b.is_ascii_lowercase()) ||
            word.bytes().zip(&self.typed).filter(|(a,b)|a != *b).count() != edits as usize {
            return 0.;
        }
        let mut ratio = 0.;
        for (i, (a,b)) in self.typed.iter().copied().zip(word.bytes()).enumerate() {
            if a == b {continue;}
            // An absent tap contributes no evidence, including at changed letters.
            if let Some(row) = self.scores[i] {
                ratio += row[(b-b'a') as usize]-row[(a-b'a') as usize];
            }
        }
        self.weight * ratio.clamp(-self.cap,self.cap) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn model() -> TouchModel {
        TouchModel::from_json(&serde_json::json!({"schema":"tsi-coordinate-v1", "weight":0.125,
            "degrees_of_freedom":4., "max_log_ratio":8.,
            "keys":(0..26).map(|_|serde_json::json!({"mean":[0.,0.],"inverse":[16.,0.,16.],"log_det":-5.545})).collect::<Vec<_>>()}).to_string()).unwrap()
    }
    fn geometry() -> Vec<f32> {(0..26).flat_map(|i|[i as f32,0.,1.,2.]).collect()}
    #[test] fn invariant_to_translation_and_independent_axis_scaling() {
        let m=model(); let g=geometry(); let p=vec![0.8, 0.2, 1., 0., 2., 0.];
        let a=m.prepare("abc",&g,&p).unwrap().adjustment("bbc",1,0);
        assert!(a>0.);
        let mapped_g:Vec<_>=g.chunks_exact(4).flat_map(|v|[v[0]*3.+10.,v[1]*7.-50.,v[2]*3.,v[3]*7.]).collect();
        let mapped_p:Vec<_>=p.chunks_exact(2).flat_map(|v|[v[0]*3.+10.,v[1]*7.-50.]).collect();
        let b=m.prepare("abc",&mapped_g,&mapped_p).unwrap().adjustment("bbc",1,0);
        assert!((a-b).abs()<1e-6);
    }
    #[test] fn missing_evidence_and_unsupported_edit_paths_add_nothing() {
        let m=model(); let g=geometry();
        assert!(m.prepare("abc",&[],&[]).is_none());
        let scorer=m.prepare("abc",&g,&[f32::NAN;6]).unwrap();
        assert_eq!(scorer.adjustment("bbc",1,0),0.);
        let scorer=m.prepare("abc",&g,&[0.;6]).unwrap();
        for (word,edits,completed) in [("ab",1,0),("bac",1,0),("abcd",0,1),("a'c",1,0)] {
            assert_eq!(scorer.adjustment(word,edits,completed),0.);
        }
        assert_eq!(scorer.adjustment("abc",0,0),0.);
    }
    #[test] fn rejects_invalid_covariance_and_geometry() {
        assert!(TouchModel::from_json("{}").is_err());
        let m=model(); let mut g=geometry();g[2]=0.;
        assert!(m.prepare("abc",&g,&[0.;6]).is_none());
    }
    #[test] fn spatial_channel_invariant_for_52_and_104_geometry() {
        let sm = SpatialTouchModel::embedded();
        let mut c52 = vec![0.0f32; 52];
        for (r, row) in QWERTY_ROWS.iter().enumerate() {
            for (c, b) in row.bytes().enumerate() {
                let idx = (b - b'a') as usize;
                c52[idx * 2] = c as f32 + r as f32 * 0.4;
                c52[idx * 2 + 1] = r as f32 * 1.5;
            }
        }
        let g52 = SpatialTouchModel::normalize_geometry(&c52).unwrap();
        let c104: Vec<f32> = g52.iter().flat_map(|v| [v[0] as f32, v[1] as f32, v[2] as f32, v[3] as f32]).collect();
        let sub = vec![vec![4.0; 29]; 29];
        let mut probs = [[1.0 / 26.0; 26]; 26];
        for i in 0..26 { probs[i][i] = 0.9; }
        // Tap on the border between 'v' and 'b'
        let vi = (b'v' - b'a') as usize;
        let bi = (b'b' - b'a') as usize;
        let pts = vec![0.52 * c52[vi * 2] + 0.48 * c52[bi * 2], c52[vi * 2 + 1]];
        let (t52, h52) = sm.sub_table(b"v", &c52, &pts, &sub, &probs);
        let (t104, h104) = sm.sub_table(b"v", &c104, &pts, &sub, &probs);
        assert!(h52 && h104);
        assert!((t52[0][bi + 1] - t104[0][bi + 1]).abs() < 1e-5);
        // Border tap v->b must be much cheaper than dead-center tap v->b
        let center_pts = vec![c52[vi * 2], c52[vi * 2 + 1]];
        let (t_center, _) = sm.sub_table(b"v", &c52, &center_pts, &sub, &probs);
        assert!(t52[0][bi + 1] < t_center[0][bi + 1] - 2.0);
        // Translation + independent axis scaling invariance
        let scaled_c52: Vec<f32> = c52.chunks_exact(2).flat_map(|p| [p[0] * 3.5 + 12.0, p[1] * 2.2 - 7.0]).collect();
        let scaled_pts = vec![pts[0] * 3.5 + 12.0, pts[1] * 2.2 - 7.0];
        let (t_scaled, _) = sm.sub_table(b"v", &scaled_c52, &scaled_pts, &sub, &probs);
        assert!((t52[0][bi + 1] - t_scaled[0][bi + 1]).abs() < 1e-4);
    }
}
