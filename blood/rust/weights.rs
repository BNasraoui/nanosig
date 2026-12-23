use std::arch::wasm32::*;

// Float offsets, including the bias vector at the start of each 32-column tile.
const CHARS: usize = 8192;
pub const CONV: usize = CHARS + 257 * 16;
pub const LOCAL: usize = CONV + 81 * 48;
pub const WIDE: usize = LOCAL + 241 * 32;
pub const PROJ: usize = WIDE + 241 * 32;
pub const PROJ_NORM: usize = PROJ + 193 * 128;
pub const QKV: usize = PROJ_NORM + 256;
pub const ATTN: usize = QKV + 129 * 384;
pub const STYLE: usize = ATTN + 129 * 128;
pub const STYLE_NORM: usize = STYLE + 65 * 64;
pub const FUSE: usize = STYLE_NORM + 128;
pub const FUSE_NORM: usize = FUSE + 257 * 384;
pub const OUTPUT: usize = FUSE_NORM + 768;
pub const LUT: usize = OUTPUT + 385 * 256;

pub fn read16(m: &[u8], p: usize) -> u16 {
    u16::from_le_bytes([m[p], m[p + 1]])
}

fn half(m: &[u8], p: usize) -> f32 {
    let bits = u32::from(read16(m, p));
    let mag = bits & 32767;
    let value = if mag < 1024 {
        mag as f32 * 5.9604645e-8
    } else {
        f32::from_bits((mag << 13) + 0x38000000)
    };
    if bits >= 32768 { -value } else { value }
}

fn decode(m: &[u8], p: usize, w: &mut [f32], base: usize, rows: usize, n: usize) -> usize {
    let start = p + n * 2;
    let end = start + rows * n;
    for j in 0..n {
        let scale = half(m, p + j * 2);
        if rows == 0 {
            w[base + j] = scale;
            w[base + n + j] = half(m, end + j * 2);
            continue;
        }
        let tile = if n == 48 { n } else { 32 };
        // Interleave Q and K by head. V remains contiguous per head.
        let col = if base == QKV && j < 256 {
            (j / 128) * 128 + (j % 32) * 4 + (j % 128) / 32
        } else {
            j
        };
        let dst = base + (col / tile) * tile * (rows + 1) + col % tile;
        w[dst] = half(m, end + j * 2);
        for i in 0..rows {
            w[dst + (1 + i) * tile] = scale * (m[start + i * n + j] as i8) as f32;
        }
    }
    end + 2 * n
}

pub fn init(m: &[u8], w: &mut [f32]) {
    for i in 0..8192 {
        w[i] = half(m, 512 + i * 2);
    }
    let chars = 512 + 8192 * 66;
    for i in 0..257 {
        let scale = half(m, chars + i * 2);
        for j in 0..16 {
            let k = i * 16 + j;
            w[CHARS + k] = scale * (m[chars + 514 + k] as i8) as f32;
        }
    }
    let mut p = chars + 257 * 18;
    for (base, rows, n) in [
        (CONV, 80, 48),
        (LOCAL, 240, 32),
        (WIDE, 240, 32),
        (PROJ, 192, 128),
        (PROJ_NORM, 0, 128),
        (QKV, 128, 384),
        (ATTN, 128, 128),
        (STYLE, 64, 64),
        (STYLE_NORM, 0, 64),
        (FUSE, 256, 384),
        (FUSE_NORM, 0, 384),
        (OUTPUT, 384, 256),
    ] {
        p = decode(m, p, w, base, rows, n);
    }
    assert!(p == m.len() && w.len() == LUT + 5 * 257 * 48);
    for tap in 0..5 {
        for b in 1..257 {
            let dst = LUT + (tap * 257 + b) * 48;
            for i in 0..16 {
                let v = w[CHARS + b * 16 + i];
                let row = CONV + (1 + tap * 16 + i) * 48;
                for j in 0..48 {
                    w[dst + j] += v * w[row + j];
                }
            }
        }
    }
}

#[inline(always)]
pub fn load(x: &[f32], i: usize) -> v128 {
    let part = &x[i..][..4];
    // SAFETY: v128_load accepts unaligned addresses; the slice covers 16 bytes.
    unsafe { v128_load(part.as_ptr().cast()) }
}

#[inline(always)]
pub fn store(x: &mut [f32], i: usize, v: v128) {
    let part = &mut x[i..][..4];
    // SAFETY: the exclusive slice covers all 16 bytes of this unaligned store.
    unsafe { v128_store(part.as_mut_ptr().cast(), v) }
}

#[cfg(not(indexed))]
pub fn linear(w: &[f32], base: usize, x: &[f32], y: &mut [f32]) {
    let mut j = 0;
    while j + 32 <= y.len() {
        let pos = base + j * (x.len() + 1);
        let tile = &w[pos..pos + (x.len() + 1) * 32];
        // Match weights.blood explicitly: Os/Oz keep an indexed accumulator
        // array in memory rather than fully unrolling a loop over its lanes.
        let mut a = load(tile, 0);
        let mut b = load(tile, 4);
        let mut c = load(tile, 8);
        let mut d = load(tile, 12);
        let mut e = load(tile, 16);
        let mut f = load(tile, 20);
        let mut g = load(tile, 24);
        let mut h = load(tile, 28);
        for (i, &value) in x.iter().enumerate() {
            let row = &tile[(i + 1) * 32..(i + 2) * 32];
            let v = f32x4_splat(value);
            a = f32x4_add(a, f32x4_mul(v, load(row, 0)));
            b = f32x4_add(b, f32x4_mul(v, load(row, 4)));
            c = f32x4_add(c, f32x4_mul(v, load(row, 8)));
            d = f32x4_add(d, f32x4_mul(v, load(row, 12)));
            e = f32x4_add(e, f32x4_mul(v, load(row, 16)));
            f = f32x4_add(f, f32x4_mul(v, load(row, 20)));
            g = f32x4_add(g, f32x4_mul(v, load(row, 24)));
            h = f32x4_add(h, f32x4_mul(v, load(row, 28)));
        }
        store(y, j, a);
        store(y, j + 4, b);
        store(y, j + 8, c);
        store(y, j + 12, d);
        store(y, j + 16, e);
        store(y, j + 20, f);
        store(y, j + 24, g);
        store(y, j + 28, h);
        j += 32;
    }
}

// Sensitivity check: keep the same eight SIMD accumulators, but let LLVM
// decide whether to unroll the loop over them.
#[cfg(indexed)]
pub fn linear(w: &[f32], base: usize, x: &[f32], y: &mut [f32]) {
    for (j, dst) in y.chunks_exact_mut(32).enumerate() {
        let size = (x.len() + 1) * 32;
        let pos = base + j * size;
        let tile = &w[pos..pos + size];
        let mut sums: [v128; 8] = std::array::from_fn(|k| load(tile, k * 4));
        for (i, &value) in x.iter().enumerate() {
            let row = &tile[(i + 1) * 32..(i + 2) * 32];
            let v = f32x4_splat(value);
            for k in 0..8 {
                sums[k] = f32x4_add(sums[k], f32x4_mul(v, load(row, k * 4)));
            }
        }
        for k in 0..8 {
            store(dst, k * 4, sums[k]);
        }
    }
}

fn gelu(x: f32) -> f32 {
    let a = x.abs() * std::f32::consts::FRAC_1_SQRT_2;
    let t = 1. / (1. + 0.3275911 * a);
    let poly =
        ((((1.0614054 * t - 1.453152) * t + 1.4214137) * t - 0.28449674) * t + 0.2548296) * t;
    let erf = 1. - poly * (-a * a).exp();
    0.5 * x * (1. + if x < 0. { -erf } else { erf })
}

pub fn layer_norm(w: &[f32], base: usize, x: &mut [f32], activate: bool) {
    let mean = x.iter().sum::<f32>() / x.len() as f32;
    let sq = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>();
    let inv = 1. / (sq / x.len() as f32 + 1e-5).sqrt();
    for i in 0..x.len() {
        let v = (x[i] - mean) * inv * w[base + i] + w[base + x.len() + i];
        x[i] = if activate { gelu(v) } else { v };
    }
}
