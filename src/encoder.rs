use crate::{
    BAG_DIM, CHUNK_WIDTH, Model, STYLO_DIM, Vector,
    attention::{MAX_CHUNKS, State},
    normalize,
};

const CHUNK_BYTES: usize = 160;

#[inline]
fn gelu(x: f32) -> f32 {
    let z = x * std::f32::consts::FRAC_1_SQRT_2;
    let sign = if z < 0.0 { -1.0 } else { 1.0 };
    let a = z.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * a);
    let erf = 1.0
        - (((((1.061_405_4 * t - 1.453_152) * t) + 1.421_413_7) * t - 0.284_496_74) * t
            + 0.254_829_6)
            * t
            * (-a * a).exp();
    0.5 * x * (1.0 + sign * erf)
}

impl Model {
    /// Return the unit vector added by [`crate::Collection::push`], before
    /// collection-level averaging and normalization.
    ///
    /// # Errors
    /// Rejects blank text, embedded NULs and degenerate embeddings.
    pub fn encode_post(&self, text: &str) -> Result<Vector, &'static str> {
        if text.trim().is_empty() || text.contains('\0') {
            return Err("blank post or embedded NUL");
        }
        let bytes = text.as_bytes();
        let chunk_feat = self.encode_chunks(bytes);
        let bag_feat = self.extract_bag(bytes);
        let stylo_raw = self.extract_stylo(bytes);

        let mut stylo_feat = self.stylo_proj.apply(&stylo_raw);
        self.stylo_norm.apply(&mut stylo_feat);
        for v in &mut stylo_feat {
            *v = gelu(*v);
        }

        let mut fused_in = [0.0_f32; CHUNK_WIDTH + BAG_DIM + STYLO_DIM];
        fused_in[..CHUNK_WIDTH].copy_from_slice(&chunk_feat);
        fused_in[CHUNK_WIDTH..CHUNK_WIDTH + BAG_DIM].copy_from_slice(&bag_feat);
        fused_in[CHUNK_WIDTH + BAG_DIM..].copy_from_slice(&stylo_feat);

        let mut hidden = self.fuse_in.apply(&fused_in);
        self.fuse_norm.apply(&mut hidden);
        for v in &mut hidden {
            *v = gelu(*v);
        }
        normalize(self.fuse_out.apply(&hidden))
    }

    fn encode_chunks(&self, bytes: &[u8]) -> [f32; CHUNK_WIDTH] {
        let count = bytes.len().div_ceil(CHUNK_BYTES);
        let mut states = Vec::with_capacity(count.min(MAX_CHUNKS));
        if count <= MAX_CHUNKS {
            states.extend(
                bytes
                    .chunks(CHUNK_BYTES)
                    .map(|chunk| self.encode_chunk(chunk)),
            );
        } else {
            // Evenly sample the full span, including the first and last windows.
            let span = bytes.len() - CHUNK_BYTES;
            let gaps = MAX_CHUNKS - 1;
            for i in 0..MAX_CHUNKS {
                let start = span / gaps * i + span % gaps * i / gaps;
                states.push(self.encode_chunk(&bytes[start..start + CHUNK_BYTES]));
            }
        }
        self.pool_chunks(&states)
    }

    fn encode_chunk(&self, chunk: &[u8]) -> State {
        let mut bidx = [0usize; CHUNK_BYTES + 4];
        for (dst, &b) in bidx[2..].iter_mut().zip(chunk) {
            *dst = usize::from(b) + 1;
        }

        let count = chunk.len().div_ceil(4);
        let c1_need = (2 * count + 5).min(80);
        let c1_active = (chunk.len().div_ceil(2) + 2).min(c1_need);

        // 6-step halo on each side supports conv2_wide (dilation=3, padding=6).
        #[expect(
            clippy::large_stack_arrays,
            reason = "bounded 17 KiB scratch avoids allocation per chunk"
        )]
        let mut h1 = [[0.0_f32; 48]; 80 + 12];
        for (i, dst) in h1[6..6 + c1_active].iter_mut().enumerate() {
            let mut y = self.conv1_bias;
            let base = 2 * i;
            for (tap, table) in self.conv1_lut.iter().enumerate() {
                let bi = bidx[base + tap];
                if bi != 0 {
                    for (acc, &w) in y.iter_mut().zip(&table[bi]) {
                        *acc += w;
                    }
                }
            }
            *dst = y.map(|v| v.max(0.0));
        }
        for dst in &mut h1[6 + c1_active..6 + c1_need] {
            *dst = self.conv1_zero_relu;
        }

        let mut mean = [0.0_f32; 64];
        let mut sq = [0.0_f32; 64];
        let mut peak = [0.0_f32; 64];

        for i in 0..count {
            let c = 6 + 2 * i;
            let yl = self.conv2_local.apply_taps([
                &h1[c - 2],
                &h1[c - 1],
                &h1[c],
                &h1[c + 1],
                &h1[c + 2],
            ]);
            let yw = self.conv2_wide.apply_taps([
                &h1[c - 6],
                &h1[c - 3],
                &h1[c],
                &h1[c + 3],
                &h1[c + 6],
            ]);
            for k in 0..32 {
                let vl = yl[k].max(0.0);
                let vw = yw[k].max(0.0);
                mean[k] += vl;
                sq[k] += vl * vl;
                peak[k] = peak[k].max(vl);
                mean[32 + k] += vw;
                sq[32 + k] += vw * vw;
                peak[32 + k] = peak[32 + k].max(vw);
            }
        }

        let denom = count as f32;
        let mut stats = [0.0_f32; 192];
        for k in 0..64 {
            let m = mean[k] / denom;
            stats[k] = m;
            stats[64 + k] = (sq[k] / denom - m * m).max(1e-6).sqrt();
            stats[128 + k] = peak[k];
        }
        let mut residual = self.chunk_proj.apply(&stats);
        self.chunk_norm.apply(&mut residual);
        State::new(&residual, &self.qkv.apply(&residual))
    }
}
