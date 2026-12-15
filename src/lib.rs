//! Local inference for NanoSig Tiny. The caller supplies packed weights.
#![forbid(unsafe_code)]

const MAX_POSTS: usize = 100;
const POST_BYTES: usize = 160;
const WIDTH: usize = 128;
const HEADS: usize = 4;
const HEAD_WIDTH: usize = WIDTH / HEADS;
const PACKED_BYTES: usize = 138_900;
const DECODED_VALUES: usize = 130_944;
const PROJECTION_SIZE: usize = (WIDTH + 1) * WIDTH;

type Vector = [f32; WIDTH];
type Head = [f32; HEAD_WIDTH];

/// A decoded Q8 checkpoint, reusable across comparisons.
pub struct Model(Vec<f32>);

impl Model {
    /// Decode the input-major Tiny format. Only load trusted checkpoints.
    pub fn from_bytes(mut blob: &[u8]) -> Result<Self, &'static str> {
        if blob.len() != PACKED_BYTES {
            return Err("expected 138900 packed bytes");
        }
        let mut values = Vec::with_capacity(DECODED_VALUES);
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
        if !(1..=MAX_POSTS).contains(&n) {
            return Err("expected 1 to 100 posts");
        }
        let (encoder, projections) = self.0.split_at(DECODED_VALUES - 2 * PROJECTION_SIZE);
        let (attention, output) = projections.split_at(PROJECTION_SIZE);
        let mut states = Vec::with_capacity(n);
        for text in texts {
            states.push(encode_post(text, encoder)?);
        }

        let mut pool = Pool::default();
        for state in &states {
            let context = state.attend(&states);
            let projected = linear(&context, &mut &attention[..]);
            pool.add(projected, &state.residual);
        }
        let pooled = pool.finish(n);
        normalize(linear(&pooled, &mut &output[..]))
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

fn normalize(mut out: Vector) -> Result<Vector, &'static str> {
    let norm = out.iter().map(|x| x * x).sum::<f32>().sqrt();
    if !norm.is_finite() || norm < 1e-12 {
        return Err("degenerate embedding");
    }
    for v in &mut out {
        *v /= norm;
    }
    Ok(out)
}

struct State {
    queries: [Head; HEADS],
    keys: [Head; HEADS],
    values: [Head; HEADS],
    residual: Vector,
}

impl State {
    fn attend(&self, states: &[Self]) -> Vector {
        let mut context = [0.; WIDTH];
        let (heads, _) = context.as_chunks_mut::<HEAD_WIDTH>();
        for (head, output) in heads.iter_mut().enumerate() {
            self.attend_head(head, states, output);
        }
        context
    }

    fn attend_head(&self, head: usize, states: &[Self], output: &mut Head) {
        let query = &self.queries[head];
        let mut scores = [0.; MAX_POSTS];
        let mut best = f32::NEG_INFINITY;
        for (score, state) in scores.iter_mut().zip(states) {
            let key = &state.keys[head];
            let dot = query.iter().zip(key).map(|(q, k)| q * k).sum::<f32>();
            *score = dot / (HEAD_WIDTH as f32).sqrt();
            best = best.max(*score);
        }
        // Subtract the largest logit before exponentiating to avoid overflow.
        let mut total = 0.;
        for (score, state) in scores.iter().zip(states) {
            let weight = (score - best).exp();
            total += weight;
            let value = &state.values[head];
            for (dst, v) in output.iter_mut().zip(value) {
                *dst += weight * v;
            }
        }
        for v in output {
            *v /= total;
        }
    }
}

struct Pool {
    sum: Vector,
    squares: Vector,
    peak: Vector,
}

impl Default for Pool {
    fn default() -> Self {
        Self {
            sum: [0.; WIDTH],
            squares: [0.; WIDTH],
            peak: [f32::NEG_INFINITY; WIDTH],
        }
    }
}

impl Pool {
    fn add(&mut self, projected: Vector, residual: &Vector) {
        for i in 0..WIDTH {
            let v = projected[i] + residual[i];
            self.sum[i] += v;
            self.squares[i] += v * v;
            self.peak[i] = self.peak[i].max(v);
        }
    }

    fn finish(self, n: usize) -> Vector {
        std::array::from_fn(|i| {
            let mean = self.sum[i] / n as f32;
            let sd = ((self.squares[i] / n as f32 - mean * mean).max(0.) + 1e-6).sqrt();
            0.65 * (mean + sd) + 0.35 * self.peak[i]
        })
    }
}

#[inline]
fn linear<const N: usize>(x: &[f32], w: &mut &[f32]) -> [f32; N] {
    let rows = w.split_off(..N * x.len()).unwrap().as_chunks::<N>().0;
    let mut y = [0.; N];
    y.copy_from_slice(w.split_off(..N).unwrap());
    // All input widths are even. Pair rows to halve output loads and stores
    // while keeping the accumulation order identical for each component.
    assert!(x.len().is_multiple_of(2));
    for (&[a, b], [first, second]) in x.as_chunks::<2>().0.iter().zip(rows.as_chunks::<2>().0) {
        for k in 0..N {
            y[k] += a * first[k];
            y[k] += b * second[k];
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

fn encode_post(text: &str, mut m: &[f32]) -> Result<State, &'static str> {
    if text.trim().is_empty() || text.contains('\0') {
        return Err("blank post or embedded NUL");
    }
    let bytes = text.as_bytes();
    let mut clipped = [0; POST_BYTES];
    let bytes = if bytes.len() > POST_BYTES {
        const HALF: usize = POST_BYTES / 2;
        clipped[..HALF].copy_from_slice(&bytes[..HALF]);
        clipped[HALF..].copy_from_slice(&bytes[bytes.len() - HALF..]);
        &clipped[..]
    } else {
        bytes
    };

    let embeddings = m.split_off(..257 * 16).unwrap().as_chunks::<16>().0;
    let mut x = [[0.; 16]; POST_BYTES + 4];
    for (dst, &b) in x[2..].iter_mut().zip(bytes) {
        *dst = embeddings[b as usize + 1];
    }
    let n = bytes.len();
    let mut h = [[0.; 48]; 84];
    // Keep the convolution halo even where early padding begins.
    let count = n.div_ceil(4);
    conv(&x, &mut h[2..2 + (2 * count + 1).min(80)], &mut m);
    let mut y = [[0.; 64]; 40];
    conv(&h, &mut y[..count], &mut m);
    let stats = post_statistics(&y[..count]);
    let mut a = linear::<WIDTH>(&stats, &mut m);
    layer_norm(&mut a, m.split_off(..2 * WIDTH).unwrap());
    let qkv = linear::<{ 3 * WIDTH }>(&a, &mut m);
    let (heads, _) = qkv.as_chunks::<HEAD_WIDTH>();
    let (groups, _) = heads.as_chunks::<HEADS>();
    Ok(State {
        queries: groups[0],
        keys: groups[1],
        values: groups[2],
        residual: a,
    })
}

// The convolution has already applied ReLU, so zero is a valid initial peak.
fn post_statistics(rows: &[[f32; 64]]) -> [f32; 192] {
    let count = rows.len();
    let mut z = [0.; 192];
    for row in rows {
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
    z
}

fn layer_norm(a: &mut Vector, ln: &[f32]) {
    let mean = a.iter().sum::<f32>() / WIDTH as f32;
    let sd = (a.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / WIDTH as f32 + 1e-5).sqrt();
    for k in 0..WIDTH {
        a[k] = (a[k] - mean) / sd * ln[k] + ln[WIDTH + k];
    }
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
    fn paired_rows_preserve_accumulation_order() {
        // A regrouped sum would lose the small terms after cancellation.
        let weights = [1e8, 2., 0., 3., -1e8, 4., 2., 5., 0., 1.];
        let mut cursor = &weights[..];
        let result = linear::<2>(&[1., 1., 1., 1.], &mut cursor);
        assert_eq!(result, [2., 15.]);
        assert!(cursor.is_empty());
    }

    #[test]
    fn each_attention_head_uses_its_own_values() {
        let state = |offset: f32| State {
            queries: [[0.; HEAD_WIDTH]; HEADS],
            keys: [[0.; HEAD_WIDTH]; HEADS],
            values: std::array::from_fn(|i| [i as f32 + offset; HEAD_WIDTH]),
            residual: [0.; WIDTH],
        };
        let states = [state(0.), state(2.)];
        let context = states[0].attend(&states);
        // Equal logits give the arithmetic mean of the two values.
        for (i, head) in context.as_chunks::<HEAD_WIDTH>().0.iter().enumerate() {
            assert_eq!(*head, [i as f32 + 1.; HEAD_WIDTH]);
        }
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
