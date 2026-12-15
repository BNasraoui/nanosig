//! Local inference for NanoSig Tiny. The caller supplies packed weights.
#![forbid(unsafe_code)]

/// A decoded Q8 checkpoint, reusable across comparisons.
pub struct Model(Vec<f32>);

impl Model {
    /// Decode the input-major Tiny format. Only load trusted checkpoints.
    pub fn from_bytes(mut blob: &[u8]) -> Result<Self, &'static str> {
        if blob.len() != 138900 {
            return Err("expected 138900 packed bytes");
        }
        let mut values = Vec::with_capacity(130944);
        let read = |b: &[u8; 4]| f32::from_le_bytes(*b);
        for (i, o) in [
            (257, 16),
            (80, 48),
            (240, 64),
            (192, 128),
            (128, 384),
            (128, 128),
            (128, 128),
        ] {
            let scale = blob
                .split_off(..4 * if i == 257 { i } else { o })
                .unwrap()
                .as_chunks::<4>()
                .0;
            for (j, &b) in blob.split_off(..i * o).unwrap().iter().enumerate() {
                values.push(b as i8 as f32 * read(&scale[if i == 257 { j / o } else { j % o }]));
            }
            if i != 257 {
                values.extend(
                    blob.split_off(..4 * o * if i == 192 { 3 } else { 1 })
                        .unwrap()
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(read),
                );
            }
        }

        if values.iter().any(|x| !x.is_finite()) {
            return Err("non-finite model parameter");
        }
        Ok(Self(values))
    }

    /// Embed one to 100 nonblank posts. Long posts retain the first and last 80 bytes.
    /// Embedded NUL bytes are reserved for padding.
    pub fn embed(&self, texts: &[&str]) -> Result<[f32; 128], &'static str> {
        let n = texts.len();
        if !(1..=100).contains(&n) {
            return Err("expected 1 to 100 posts");
        }
        let mut states = Vec::with_capacity(n);
        for text in texts {
            if text.trim().is_empty() || text.contains('\0') {
                return Err("blank post or embedded NUL");
            }
            let b = text.as_bytes();
            let mut row = [0u8; 160];
            if b.len() <= 160 {
                row[..b.len()].copy_from_slice(b);
            } else {
                row[..80].copy_from_slice(&b[..80]);
                row[80..].copy_from_slice(&b[b.len() - 80..]);
            }
            states.push(post(&row, &self.0));
        }
        let mut max = [f32::NEG_INFINITY; 128];
        let mut sum = [0.; 128];
        let mut sq = [0.; 128];
        let tail = &self.0[130944 - 2 * 129 * 128..];
        for (query, residual) in &states {
            let mut vec = [0.; 128];
            for offset in [0, 32, 64, 96] {
                let mut scores = [0.; 100];
                let mut best = f32::NEG_INFINITY;
                for (s, (row, _)) in scores.iter_mut().zip(&states) {
                    let mut dot = 0.;
                    for j in offset..offset + 32 {
                        dot += query[j] * row[j + 128];
                    }
                    *s = dot / 32f32.sqrt();
                    best = best.max(*s);
                }
                let mut sum = 0.;
                for (&s, (row, _)) in scores.iter().zip(&states) {
                    let w = (s - best).exp();
                    sum += w;
                    for j in offset..offset + 32 {
                        vec[j] += w * row[j + 256];
                    }
                }
                for v in &mut vec[offset..offset + 32] {
                    *v /= sum;
                }
            }
            let h = linear::<128>(&vec, &mut &tail[..]);
            for k in 0..128 {
                let v = h[k] + residual[k];

                sum[k] += v;
                sq[k] += v * v;
                max[k] = max[k].max(v);
            }
        }
        for k in 0..128 {
            let mean = sum[k] / n as f32;
            let sd = ((sq[k] / n as f32 - mean * mean).max(0.) + 1e-6).sqrt();
            max[k] = 0.65 * (mean + sd) + 0.35 * max[k];
        }
        let mut out = linear::<128>(&max, &mut &tail[129 * 128..]);
        let norm = out.iter().map(|x| x * x).sum::<f32>().sqrt();
        if !norm.is_finite() || norm < 1e-12 {
            return Err("degenerate embedding");
        }
        for v in &mut out {
            *v /= norm;
        }
        Ok(out)
    }

    /// Raw cosine between two post collections. This is not a probability.
    pub fn similarity(&self, left: &[&str], right: &[&str]) -> Result<f32, &'static str> {
        let a = self.embed(left)?;
        let b = self.embed(right)?;
        Ok(a.iter()
            .zip(b)
            .map(|(x, y)| x * y)
            .sum::<f32>()
            .clamp(-1., 1.))
    }
}
#[inline]
fn linear<const N: usize>(x: &[f32], w: &mut &[f32]) -> [f32; N] {
    let rows = w.split_off(..N * x.len()).unwrap().as_chunks::<N>().0;
    let mut y = [0.; N];
    y.copy_from_slice(w.split_off(..N).unwrap());
    for (&v, row) in x.iter().zip(rows) {
        for k in 0..N {
            y[k] += v * row[k];
        }
    }
    y
}
fn conv<const I: usize, const O: usize>(x: &[[f32; I]], y: &mut [[f32; O]], m: &mut &[f32]) {
    let w = m.split_off(..(5 * I + 1) * O).unwrap();
    for (i, row) in y.iter_mut().enumerate() {
        *row = linear(x[2 * i..2 * i + 5].as_flattened(), &mut &w[..]);
        for a in row {
            *a = a.max(0.);
        }
    }
}
fn post(bytes: &[u8; 160], mut m: &[f32]) -> ([f32; 384], [f32; 128]) {
    let emb = m.split_off(..257 * 16).unwrap().as_chunks::<16>().0;
    let mut x = [[0.; 16]; 164];
    let n = bytes.iter().rposition(|&v| v != 0).unwrap_or(0) + 1;
    for (i, &b) in bytes[..n].iter().enumerate() {
        if b != 0 {
            x[i + 2] = emb[b as usize + 1];
        }
    }
    let mut h = [[0.; 48]; 84];
    // Keep the convolution halo even where early padding begins.
    let count = n.div_ceil(4);
    conv(&x, &mut h[2..2 + (2 * count + 1).min(80)], &mut m);
    let mut y = [[0.; 64]; 40];
    conv(&h, &mut y[..count], &mut m);
    let mut z = [0.; 192];
    for row in &y[..count] {
        for k in 0..64 {
            let v = row[k];
            z[k] += v;
            z[k + 64] += v * v;
            z[k + 128] = f32::max(z[k + 128], v);
        }
    }
    for k in 0..64 {
        z[k] /= count as f32;
        z[64 + k] = (z[64 + k] / count as f32 - z[k] * z[k]).max(1e-6).sqrt();
    }
    let mut a = linear::<128>(&z, &mut m);
    let mean = a.iter().sum::<f32>() / 128.;
    let sd = (a.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / 128. + 1e-5).sqrt();
    let ln = m.split_off(..256).unwrap();
    for k in 0..128 {
        a[k] = (a[k] - mean) / sd * ln[k] + ln[128 + k];
    }
    (linear(&a, &mut m), a)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> Model {
        // Synthetic head bias only. No trained parameters or text fixtures.
        let mut blob = vec![0u8; 138900];
        blob[138388..138392].copy_from_slice(&1f32.to_le_bytes());
        Model::from_bytes(&blob).unwrap()
    }

    #[test]
    fn rejects_invalid_weights() {
        assert!(Model::from_bytes(&[]).is_err());
        let mut invalid = vec![0u8; 138900];
        invalid[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(Model::from_bytes(&invalid).is_err());
        let empty = Model::from_bytes(&vec![0; 138900]).unwrap();
        assert!(empty.embed(&["Sample"]).is_err());
    }

    #[test]
    fn checks_post_boundaries() {
        let model = fixture();
        assert!(model.embed(&[]).is_err());
        assert!(model.embed(&["x"; 101]).is_err());
        assert!(model.embed(&[" "]).is_err());
        assert!(model.embed(&["a\0b"]).is_err());
    }

    #[test]
    fn runs_full_batch_and_long_unicode_input() {
        let model = fixture();
        let text = "雪".repeat(101);
        let a = model.embed(&[text.as_str(); 100]).unwrap();
        assert_eq!(a[0], 1.);
        assert_eq!(model.similarity(&["Sample"], &["Sample"]).unwrap(), 1.);
    }
}
