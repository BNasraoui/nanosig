//! Local stylometry for collections of short texts.
#![forbid(unsafe_code)]

mod attention;
mod encoder;
mod weights;

use weights::Linear;

const MAX_POSTS: usize = 100;
const WIDTH: usize = 128;
type Vector = [f32; WIDTH];

/// A reusable `NanoSig` Tiny encoder.
pub struct Model {
    embeddings: Box<[[f32; 16]; 257]>,
    first_conv: Linear<80, 48>,
    second_conv: Linear<240, 64>,
    projection: Linear<192, WIDTH>,
    gain: Vector,
    bias: Vector,
    qkv: Linear<WIDTH, { 3 * WIDTH }>,
    attention: Linear<WIDTH, WIDTH>,
    output: Linear<WIDTH, WIDTH>,
}

impl Model {
    /// Embed one to 100 nonblank posts. Long posts retain the first and last 80 bytes.
    /// Embedded NUL bytes are reserved for padding.
    ///
    /// # Errors
    /// Rejects invalid input or an embedding that cannot be normalized.
    pub fn embed(&self, texts: &[&str]) -> Result<Vector, &'static str> {
        if !(1..=MAX_POSTS).contains(&texts.len()) {
            return Err("expected 1 to 100 posts");
        }
        let mut states = Vec::with_capacity(texts.len());
        for text in texts {
            states.push(self.encode_post(text)?);
        }
        let pooled = self.pool(&states);
        normalize(self.output.apply(&pooled))
    }

    /// Raw cosine between two post collections. This is not a probability.
    ///
    /// # Errors
    /// Returns the first error from [`Self::embed`] for either collection.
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

#[cfg(test)]
mod tests;
