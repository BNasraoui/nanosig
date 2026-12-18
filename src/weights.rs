use crate::{BAG_DIM, CHUNK_WIDTH, Model, STYLO_DIM, WIDTH};

pub const BAG_BUCKETS: usize = 8192;

// Group input rows so the compiler can keep each output in registers.
// V8 with SIMD benefits from longer groups than native builds.
const ROWS: usize = if cfg!(all(target_arch = "wasm32", target_feature = "simd128")) {
    8
} else {
    2
};

pub struct Linear<const INPUTS: usize, const OUTPUTS: usize> {
    rows: Box<[[f32; OUTPUTS]; INPUTS]>,
    bias: [f32; OUTPUTS],
}

impl<const INPUTS: usize, const OUTPUTS: usize> Linear<INPUTS, OUTPUTS> {
    #[inline]
    pub fn apply(&self, input: &[f32; INPUTS]) -> [f32; OUTPUTS] {
        const {
            assert!(INPUTS.is_multiple_of(ROWS));
        }
        let mut output = self.bias;
        let (blocks, _) = input.as_chunks::<ROWS>();
        let (weights, _) = self.rows.as_chunks::<ROWS>();
        for (values, rows) in blocks.iter().zip(weights) {
            for i in 0..OUTPUTS {
                output[i] = (0..ROWS).fold(output[i], |sum, j| sum + values[j] * rows[j][i]);
            }
        }
        output
    }

    #[inline]
    pub fn apply_taps<const TAPS: usize, const CHANNELS: usize>(
        &self,
        taps: [&[f32; CHANNELS]; TAPS],
    ) -> [f32; OUTPUTS] {
        const {
            assert!(TAPS * CHANNELS == INPUTS);
            assert!(CHANNELS.is_multiple_of(ROWS));
        }
        let mut output = self.bias;
        for (tap, slice) in taps.iter().enumerate() {
            let (blocks, _) = slice.as_chunks::<ROWS>();
            let base = tap * CHANNELS;
            let (weights, _) = self.rows[base..base + CHANNELS].as_chunks::<ROWS>();
            for (values, rows) in blocks.iter().zip(weights) {
                for i in 0..OUTPUTS {
                    output[i] = (0..ROWS).fold(output[i], |sum, j| sum + values[j] * rows[j][i]);
                }
            }
        }
        output
    }
}

pub struct LayerNorm<const N: usize> {
    gain: [f32; N],
    bias: [f32; N],
}

impl<const N: usize> LayerNorm<N> {
    #[inline]
    pub fn apply(&self, values: &mut [f32; N]) {
        let mean = values.iter().sum::<f32>() / N as f32;
        let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / N as f32;
        let inv = 1.0 / (variance + 1e-5).sqrt();
        for ((v, &g), &b) in values.iter_mut().zip(&self.gain).zip(&self.bias) {
            *v = (*v - mean) * inv * g + b;
        }
    }
}

/// Packed Q8 lexical bag embedding table kept quantized in memory to avoid float expansion.
pub struct BagTable {
    pub scales: Box<[f32; BAG_BUCKETS]>,
    pub rows: Box<[[i8; BAG_DIM]; BAG_BUCKETS]>,
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        return f32::from_bits(sign | (e << 23) | ((m & 0x03FF) << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + (127 - 15)) << 23) | (mant << 13))
}

struct Decoder<'a>(&'a [u8]);

impl Decoder<'_> {
    fn take(&mut self, count: usize) -> Result<&[u8], &'static str> {
        self.0.split_off(..count).ok_or("incomplete checkpoint")
    }

    fn f32s<const N: usize>(&mut self) -> Result<[f32; N], &'static str> {
        let bytes = self.take(N * 4)?.as_chunks::<4>().0;
        let values = std::array::from_fn(|i| f32::from_le_bytes(bytes[i]));
        if values.iter().all(|v| v.is_finite()) {
            Ok(values)
        } else {
            Err("non-finite model parameter")
        }
    }

    fn f16s<const N: usize>(&mut self) -> Result<[f32; N], &'static str> {
        let bytes = self.take(N * 2)?.as_chunks::<2>().0;
        let values = std::array::from_fn(|i| f16_to_f32(u16::from_le_bytes(bytes[i])));
        if values.iter().all(|v| v.is_finite()) {
            Ok(values)
        } else {
            Err("non-finite model parameter")
        }
    }

    fn boxed_f16s<const N: usize>(&mut self) -> Result<Box<[f32; N]>, &'static str> {
        let bytes = self.take(N * 2)?.as_chunks::<2>().0;
        let mut out = Vec::with_capacity(N);
        for pair in bytes {
            let v = f16_to_f32(u16::from_le_bytes(*pair));
            if !v.is_finite() {
                return Err("non-finite model parameter");
            }
            out.push(v);
        }
        out.into_boxed_slice()
            .try_into()
            .map_err(|_| "invalid vector shape")
    }

    fn matrix<const R: usize, const C: usize>(
        &mut self,
        scale: impl Fn(usize, usize) -> f32,
    ) -> Result<Box<[[f32; C]; R]>, &'static str> {
        let mut rows = Vec::with_capacity(R);
        for (i, row) in self.take(R * C)?.as_chunks::<C>().0.iter().enumerate() {
            let decoded: [f32; C] =
                std::array::from_fn(|j| f32::from(row[j].cast_signed()) * scale(i, j));
            if !decoded.iter().all(|v| v.is_finite()) {
                return Err("non-finite model parameter");
            }
            rows.push(decoded);
        }
        rows.into_boxed_slice()
            .try_into()
            .map_err(|_| "invalid matrix shape")
    }

    fn bag_table(&mut self) -> Result<BagTable, &'static str> {
        let scales = self.boxed_f16s::<BAG_BUCKETS>()?;
        let raw = self.take(BAG_BUCKETS * BAG_DIM)?.as_chunks::<BAG_DIM>().0;
        let mut rows = Vec::with_capacity(BAG_BUCKETS);
        for row in raw {
            rows.push(row.map(u8::cast_signed));
        }
        let rows: Box<[[i8; BAG_DIM]; BAG_BUCKETS]> = rows
            .into_boxed_slice()
            .try_into()
            .map_err(|_| "invalid bag shape")?;
        Ok(BagTable { scales, rows })
    }

    fn linear<const I: usize, const O: usize>(&mut self) -> Result<Linear<I, O>, &'static str> {
        let scales = self.f16s::<O>()?;
        Ok(Linear {
            rows: self.matrix(|_, col| scales[col])?,
            bias: self.f16s()?,
        })
    }

    fn layer_norm<const N: usize>(&mut self) -> Result<LayerNorm<N>, &'static str> {
        Ok(LayerNorm {
            gain: self.f16s()?,
            bias: self.f16s()?,
        })
    }
}

/// Pre-multiply `chars[257 x 16]` into each of the 5 `conv1` taps so `conv1` reduces to 5 vector additions.
#[expect(
    clippy::large_stack_arrays,
    reason = "one temporary tap table during model initialization"
)]
fn fuse_conv1_lut(
    chars: &[[f32; 16]; 257],
    conv1_rows: &[[f32; 48]; 80],
) -> Box<[[[f32; 48]; 257]; 5]> {
    let mut lut = vec![[[0.0f32; 48]; 257]; 5];
    for (tap, table) in lut.iter_mut().enumerate() {
        let tap_w = &conv1_rows[tap * 16..(tap + 1) * 16];
        for (b_idx, dst) in table.iter_mut().enumerate().skip(1) {
            for (c, &emb_val) in chars[b_idx].iter().enumerate() {
                if emb_val != 0.0 {
                    for (out, &w) in dst.iter_mut().zip(&tap_w[c]) {
                        *out += emb_val * w;
                    }
                }
            }
        }
    }
    lut.into_boxed_slice()
        .try_into()
        .expect("five convolution tap tables")
}

impl Model {
    /// Size of a packed `NanoSig` sub-1 MB checkpoint in bytes.
    pub const PACKED_BYTES: usize = 863_954;

    /// Decode the packed Q8/FP16-scale weights once for reuse across collections.
    ///
    /// # Errors
    /// Rejects a wrong byte count or non-finite parameters.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        if bytes.len() != Self::PACKED_BYTES {
            return Err("expected 863954 packed bytes");
        }
        let mut d = Decoder(bytes);
        let stylo_mean = d.f32s::<STYLO_DIM>()?;
        let stylo_std = d.f32s::<STYLO_DIM>()?;
        let bag = d.bag_table()?;

        let char_scales = d.f16s::<257>()?;
        let chars = d.matrix::<257, 16>(|row, _| char_scales[row])?;

        let conv1 = d.linear::<80, 48>()?;
        let conv1_lut = fuse_conv1_lut(&chars, &conv1.rows);
        let conv1_zero_relu = conv1.bias.map(|v| v.max(0.0));

        let model = Self {
            stylo_mean,
            stylo_std,
            bag,
            conv1_lut,
            conv1_bias: conv1.bias,
            conv1_zero_relu,
            conv2_local: d.linear::<240, 32>()?,
            conv2_wide: d.linear::<240, 32>()?,
            chunk_proj: d.linear::<192, CHUNK_WIDTH>()?,
            chunk_norm: d.layer_norm::<CHUNK_WIDTH>()?,
            qkv: d.linear::<CHUNK_WIDTH, { 3 * CHUNK_WIDTH }>()?,
            attention: d.linear::<CHUNK_WIDTH, CHUNK_WIDTH>()?,
            stylo_proj: d.linear::<STYLO_DIM, STYLO_DIM>()?,
            stylo_norm: d.layer_norm::<STYLO_DIM>()?,
            fuse_in: d.linear::<{ CHUNK_WIDTH + BAG_DIM + STYLO_DIM }, 384>()?,
            fuse_norm: d.layer_norm::<384>()?,
            fuse_out: d.linear::<384, WIDTH>()?,
        };
        debug_assert!(d.0.is_empty());
        Ok(model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_decodes_zero_normal_and_subnormal() {
        assert_eq!(f16_to_f32(0x0000).to_bits(), 0.0_f32.to_bits());
        assert_eq!(f16_to_f32(0x3C00).to_bits(), 1.0_f32.to_bits());
        assert_eq!(f16_to_f32(0xC000).to_bits(), (-2.0_f32).to_bits());
        assert!((f16_to_f32(0x0001) - 5.960_464_5e-8).abs() < 1e-12);
    }

    #[test]
    fn linear_weights_are_signed_and_scaled_per_output() {
        let mut bytes = Vec::new();
        // Two FP16 scales: 0.5 (0x3800), 2.0 (0x4000)
        bytes.extend(0x3800_u16.to_le_bytes());
        bytes.extend(0x4000_u16.to_le_bytes());
        bytes.extend([0xff, 2, 4, 0x80]);
        bytes.extend([0; (ROWS - 2) * 2]);
        // Two FP16 biases: 1.0 (0x3C00), -3.0 (0xC200)
        bytes.extend(0x3C00_u16.to_le_bytes());
        bytes.extend(0xC200_u16.to_le_bytes());
        let layer = Decoder(&bytes).linear::<ROWS, 2>().unwrap();
        let mut input = [0.; ROWS];
        input[0] = 1.;
        input[1] = -0.5;
        let out = layer.apply(&input);
        assert_eq!(out[0].to_bits(), (-0.5f32).to_bits());
        assert_eq!(out[1].to_bits(), 129.0f32.to_bits());
    }
}
