use crate::{Model, Vector, WIDTH, attention::State, weights::Linear};

const POST_BYTES: usize = 160;

impl Model {
    pub(crate) fn encode_post(&self, text: &str) -> Result<State, &'static str> {
        let mut buffer = [0; POST_BYTES];
        let bytes = post_bytes(text, &mut buffer)?;
        let mut input = [[0.; 16]; POST_BYTES + 4];
        for (dst, &byte) in input[2..].iter_mut().zip(bytes) {
            *dst = self.embeddings[usize::from(byte) + 1];
        }

        // Each stride-2 convolution halves the length. The second layer
        // needs one additional position from the first layer at the right edge.
        let count = bytes.len().div_ceil(4);
        let mut hidden = [[0.; 48]; 84];
        let end = 2 + (2 * count + 1).min(80);
        convolve(&self.first_conv, &input, &mut hidden[2..end]);
        let mut features = [[0.; 64]; 40];
        convolve(&self.second_conv, &hidden, &mut features[..count]);

        let statistics = post_statistics(&features[..count]);
        let mut residual = self.projection.apply(&statistics);
        self.layer_norm(&mut residual);
        Ok(State::new(&residual, &self.qkv.apply(&residual)))
    }

    fn layer_norm(&self, values: &mut Vector) {
        let mean = values.iter().sum::<f32>() / WIDTH as f32;
        let variance = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / WIDTH as f32;
        let deviation = (variance + 1e-5).sqrt();
        for (i, v) in values.iter_mut().enumerate() {
            *v = (*v - mean) / deviation * self.gain[i] + self.bias[i];
        }
    }
}

fn post_bytes<'a>(
    text: &'a str,
    buffer: &'a mut [u8; POST_BYTES],
) -> Result<&'a [u8], &'static str> {
    const HALF: usize = POST_BYTES / 2;
    if text.trim().is_empty() || text.contains('\0') {
        return Err("blank post or embedded NUL");
    }
    let bytes = text.as_bytes();
    if bytes.len() <= POST_BYTES {
        return Ok(bytes);
    }
    buffer[..HALF].copy_from_slice(&bytes[..HALF]);
    buffer[HALF..].copy_from_slice(&bytes[bytes.len() - HALF..]);
    Ok(buffer)
}

fn convolve<const CHANNELS: usize, const INPUTS: usize, const OUTPUTS: usize>(
    layer: &Linear<INPUTS, OUTPUTS>,
    input: &[[f32; CHANNELS]],
    output: &mut [[f32; OUTPUTS]],
) {
    const {
        assert!(INPUTS == 5 * CHANNELS);
    }
    let windows = input.array_windows::<5>().step_by(2);
    for (row, window) in output.iter_mut().zip(windows) {
        let features = window
            .as_flattened()
            .try_into()
            .expect("five convolution taps");
        *row = layer.apply(features).map(|v| v.max(0.));
    }
}

fn post_statistics(rows: &[[f32; 64]]) -> [f32; 192] {
    let mut stats = [0f32; 192];
    let (means, rest) = stats.split_at_mut(64);
    let (deviations, peaks) = rest.split_at_mut(64);
    for row in rows {
        for (i, &value) in row.iter().enumerate() {
            means[i] += value;
            deviations[i] += value * value;
            peaks[i] = peaks[i].max(value);
        }
    }
    let count = rows.len() as f32;
    for (mean, sd) in means.iter_mut().zip(deviations) {
        *mean /= count;
        let variance = *sd / count - mean.powi(2);
        *sd = variance.max(1e-6).sqrt();
    }
    stats
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clipping_preserves_bytes_even_inside_multibyte_characters() {
        let text = "雪".repeat(54);
        let mut buffer = [0; POST_BYTES];
        let clipped = post_bytes(&text, &mut buffer).unwrap();
        let bytes = text.as_bytes();

        assert_eq!(&clipped[..80], &bytes[..80]);
        assert_eq!(&clipped[80..], &bytes[82..]);
    }
}
