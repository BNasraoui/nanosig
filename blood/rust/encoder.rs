//! Wasm benchmark twin of the Blood encoder. Linked with the very same abi.o.
mod bag;
mod chunks;
mod style;
mod weights;

use std::slice::{from_raw_parts, from_raw_parts_mut};
use weights::{FUSE, FUSE_NORM, OUTPUT, STYLE, STYLE_NORM, init, layer_norm, linear};

fn normalize(x: &mut [f32]) -> bool {
    let norm = x.iter().map(|v| v * v).sum::<f32>().sqrt();
    if !norm.is_finite() || norm < 1e-12 {
        return false;
    }
    for v in x {
        *v /= norm;
    }
    true
}

struct Encoder<'a> {
    model: &'a [u8],
    lex: &'a [u8],
    w: &'a [f32],
    scratch: &'a mut [f32],
    keys: &'a mut [u64],
    order: &'a mut [u16],
}

impl Encoder<'_> {
    fn accumulate(&mut self, post: &str, out: &mut [f32]) -> bool {
        let mut features = [0.; 256];
        let mut raw = [0.; 64];
        if !style::style(post, self.model, self.lex, &mut raw, self.keys) {
            return false;
        }
        let w = self.w;
        let data = post.as_bytes();
        chunks::chunks(data, w, &mut features[..128], self.scratch);
        bag::bag(
            data,
            self.model,
            w,
            &mut features[128..192],
            self.scratch,
            self.order,
        );
        linear(w, STYLE, &raw, &mut features[192..]);
        layer_norm(w, STYLE_NORM, &mut features[192..], true);
        let mut hidden = [0.; 384];
        linear(w, FUSE, &features, &mut hidden);
        layer_norm(w, FUSE_NORM, &mut hidden, true);
        let mut result = [0.; 256];
        linear(w, OUTPUT, &hidden, &mut result);
        if !normalize(&mut result) {
            return false;
        }
        for i in 0..256 {
            out[i] += result[i];
        }
        true
    }
}

/// # Safety
/// Called only by abi.c, which owns disjoint, aligned, initialized buffers
/// of the indicated lengths for the duration of this synchronous call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nano_encode(
    data: *const u8,
    len: usize,
    model: *const u8,
    model_len: usize,
    lex: *const u8,
    lex_len: usize,
    w: *mut f32,
    w_len: usize,
    out: *mut f32,
    width: usize,
    ready: u32,
    scratch: *mut f32,
    scratch_len: usize,
    keys: *mut u64,
    keys_len: usize,
    order: *mut u16,
    order_len: usize,
    post_only: u32,
) -> u32 {
    // The shared shim sets `initialized` after the first call, even if it
    // rejects the input. Decode before any early returns.
    // SAFETY: model and w are the disjoint fixed-size buffers from abi.c.
    let (model, w) = unsafe {
        (
            from_raw_parts(model, model_len),
            from_raw_parts_mut(w, w_len),
        )
    };
    if ready == 0 {
        init(model, w);
    }
    if len > isize::MAX as usize {
        return 0;
    }
    // SAFETY: the shim supplies all pointers and lengths as documented above.
    let (data, lex, out, scratch, keys, order) = unsafe {
        (
            from_raw_parts(data, len),
            from_raw_parts(lex, lex_len),
            from_raw_parts_mut(out, width),
            from_raw_parts_mut(scratch, scratch_len),
            from_raw_parts_mut(keys, keys_len),
            from_raw_parts_mut(order, order_len),
        )
    };
    let Ok(text) = std::str::from_utf8(data) else {
        return 0;
    };
    let mut encoder = Encoder {
        model,
        lex,
        w,
        scratch,
        keys,
        order,
    };
    out.fill(0.);
    let mut count = 0;
    for post in text.split('\0') {
        if count == 100
            || (post_only != 0 && post.len() != len)
            || post.is_empty()
            || !encoder.accumulate(post, out)
        {
            return 0;
        }
        count += 1;
    }
    if post_only != 0 {
        return 1;
    }
    let inv = 1. / count as f32;
    for v in &mut *out {
        *v *= inv;
    }
    u32::from(normalize(out))
}
