//! Local stylometry for collections of texts.
#![forbid(unsafe_code)]

mod attention;
mod bag;
mod encoder;
mod lexicon;
mod stylo;
mod weights;
mod words;

use weights::{BagTable, LayerNorm, Linear};

const MAX_POSTS: usize = 100;
const CHUNK_WIDTH: usize = 128;
const BAG_DIM: usize = 64;
const STYLO_DIM: usize = 64;

/// Dimensionality of a `NanoSig` style embedding.
pub const WIDTH: usize = 256;

/// A unit-normalized `NanoSig` style embedding.
pub type Vector = [f32; WIDTH];

/// A reusable `NanoSig` sub-1 MB style encoder.
pub struct Model {
    stylo_mean: [f32; STYLO_DIM],
    stylo_std: [f32; STYLO_DIM],
    bag: BagTable,
    conv1_lut: Box<[[[f32; 48]; 257]; 5]>,
    conv1_bias: [f32; 48],
    conv1_zero_relu: [f32; 48],
    conv2_local: Linear<240, 32>,
    conv2_wide: Linear<240, 32>,
    chunk_proj: Linear<192, CHUNK_WIDTH>,
    chunk_norm: LayerNorm<CHUNK_WIDTH>,
    qkv: Linear<CHUNK_WIDTH, { 3 * CHUNK_WIDTH }>,
    attention: Linear<CHUNK_WIDTH, CHUNK_WIDTH>,
    stylo_proj: Linear<STYLO_DIM, STYLO_DIM>,
    stylo_norm: LayerNorm<STYLO_DIM>,
    fuse_in: Linear<{ CHUNK_WIDTH + BAG_DIM + STYLO_DIM }, 384>,
    fuse_norm: LayerNorm<384>,
    fuse_out: Linear<384, WIDTH>,
}

/// A growing collection of encoded posts tied to one model.
///
/// Only the running sum of normalized post vectors is retained (1 KiB).
/// The original text is never stored.
pub struct Collection<'model> {
    model: &'model Model,
    sum: Vector,
    count: usize,
}

impl Collection<'_> {
    /// Encode one post and accumulate it into the collection.
    ///
    /// # Errors
    /// Rejects blank posts, embedded NULs, degenerate vectors and additions beyond 100 posts.
    pub fn push(&mut self, text: &str) -> Result<(), &'static str> {
        if self.count == MAX_POSTS {
            return Err("expected 1 to 100 posts");
        }
        let encoded = self.model.encode_post(text)?;
        for (acc, value) in self.sum.iter_mut().zip(encoded) {
            *acc += value;
        }
        self.count += 1;
        Ok(())
    }

    /// Return the normalized collection embedding.
    ///
    /// # Errors
    /// Rejects an empty collection or an embedding that cannot be normalized.
    pub fn embed(&self) -> Result<Vector, &'static str> {
        if self.count == 0 {
            return Err("expected 1 to 100 posts");
        }
        let inv = 1.0 / self.count as f32;
        normalize(self.sum.map(|v| v * inv))
    }
}

impl Model {
    /// Start an empty collection for incremental updates.
    #[must_use]
    pub const fn collection(&self) -> Collection<'_> {
        Collection {
            model: self,
            sum: [0.; WIDTH],
            count: 0,
        }
    }

    /// Embed one to 100 nonblank posts using full-document lexical, byte-CNN and stylometric features.
    /// Embedded NUL bytes are rejected.
    ///
    /// # Errors
    /// Rejects invalid input or an embedding that cannot be normalized.
    pub fn embed(&self, texts: &[&str]) -> Result<Vector, &'static str> {
        if !(1..=MAX_POSTS).contains(&texts.len()) {
            return Err("expected 1 to 100 posts");
        }
        let mut collection = self.collection();
        for text in texts {
            collection.push(text)?;
        }
        collection.embed()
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
