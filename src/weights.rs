use crate::{Model, WIDTH};

// Group input rows so the compiler can keep each output in a register.
// V8 with SIMD benefits from longer groups than the native builds.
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
    pub(crate) fn apply(&self, input: &[f32; INPUTS]) -> [f32; OUTPUTS] {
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
}

struct Decoder<'a>(&'a [u8]);

impl Decoder<'_> {
    fn take(&mut self, count: usize) -> Result<&[u8], &'static str> {
        self.0.split_off(..count).ok_or("incomplete checkpoint")
    }

    fn floats<const N: usize>(&mut self) -> Result<[f32; N], &'static str> {
        let bytes = self.take(size_of::<[f32; N]>())?.as_chunks::<4>().0;
        let values = std::array::from_fn(|i| f32::from_le_bytes(bytes[i]));
        if values.iter().all(|v| v.is_finite()) {
            Ok(values)
        } else {
            Err("non-finite model parameter")
        }
    }

    // Embeddings have one scale per byte. Linear layers have one per output.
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

    fn linear<const I: usize, const O: usize>(&mut self) -> Result<Linear<I, O>, &'static str> {
        let scales = self.floats::<O>()?;
        Ok(Linear {
            rows: self.matrix(|_, column| scales[column])?,
            bias: self.floats()?,
        })
    }
}

impl Model {
    /// Size of a packed Tiny checkpoint in bytes.
    pub const PACKED_BYTES: usize = 138_900;

    /// Decode the input-major Q8 weights once for reuse across collections.
    ///
    /// # Errors
    /// Rejects a wrong byte count or non-finite parameters.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        if bytes.len() != Self::PACKED_BYTES {
            return Err("expected 138900 packed bytes");
        }
        let mut decoder = Decoder(bytes);
        let scales = decoder.floats::<257>()?;
        let model = Self {
            embeddings: decoder.matrix(|row, _| scales[row])?,
            first_conv: decoder.linear()?,
            second_conv: decoder.linear()?,
            projection: decoder.linear()?,
            gain: decoder.floats::<WIDTH>()?,
            bias: decoder.floats()?,
            qkv: decoder.linear()?,
            attention: decoder.linear()?,
            output: decoder.linear()?,
        };
        debug_assert!(decoder.0.is_empty());
        Ok(model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_weights_are_signed_and_scaled_per_output() {
        let mut bytes = Vec::new();
        bytes.extend(0.5_f32.to_le_bytes());
        bytes.extend(2.0_f32.to_le_bytes());
        bytes.extend([0xff, 2, 4, 0x80]);
        bytes.extend([0; 12]);
        bytes.extend(1.0_f32.to_le_bytes());
        bytes.extend(3.0_f32.to_le_bytes());

        let layer = Decoder(&bytes).linear::<8, 2>().unwrap();
        let output = layer.apply(&[2., 1., 0., 0., 0., 0., 0., 0.]);
        assert_eq!(output.map(f32::to_bits), [2., -245.].map(f32::to_bits));
    }

    #[test]
    fn row_groups_preserve_accumulation_order() {
        let layer = Linear {
            rows: Box::new([
                [1e8, 2.],
                [0., 3.],
                [-1e8, 4.],
                [2., 5.],
                [0.; 2],
                [0.; 2],
                [0.; 2],
                [0.; 2],
            ]),
            bias: [0., 1.],
        };
        assert_eq!(
            layer.apply(&[1.; 8]).map(f32::to_bits),
            [2., 15.].map(f32::to_bits)
        );
    }
}
