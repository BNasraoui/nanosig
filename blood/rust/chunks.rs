use crate::weights::{
    ATTN, CONV, LOCAL, LUT, PROJ, PROJ_NORM, QKV, WIDE, layer_norm, linear, load, store,
};
use std::arch::wasm32::*;

// Equivalent to Blood's f32x4.max, including its operand selection on ties.
#[inline(always)]
fn max4(a: v128, b: v128) -> v128 {
    v128_bitselect(a, b, f32x4_gt(a, b))
}

fn chunk(data: &[u8], w: &[f32], single: bool, state: &mut [f32]) {
    let count = data.len().div_ceil(4);
    let mut indices = [0u64; 164];
    for (i, &b) in data.iter().enumerate() {
        indices[i + 2] = u64::from(b) + 1;
    }
    let mut first = [0.; 4416];
    for i in 0..80.min(2 * count + 5) {
        let dst = (i + 6) * 48;
        let taps: [usize; 5] =
            std::array::from_fn(|t| LUT + (t * 257 + indices[2 * i + t] as usize) * 48);
        for j in (0..48).step_by(4) {
            let mut acc = load(w, CONV + j);
            for tap in taps {
                acc = f32x4_add(acc, load(w, tap + j));
            }
            store(&mut first, dst + j, max4(acc, f32x4_splat(0.)));
        }
    }
    let mut stats = [0.; 192];
    let mut taps = [0.; 240];
    let mut y = [0.; 32];
    for branch in 0..2 {
        let dilation = 1 + 2 * branch;
        for i in 0..count {
            for t in 0..5 {
                let p = (6 + 2 * i + t * dilation - 2 * dilation) * 48;
                taps[t * 48..(t + 1) * 48].copy_from_slice(&first[p..p + 48]);
            }
            linear(w, if branch == 0 { LOCAL } else { WIDE }, &taps, &mut y);
            for j in (0..32).step_by(4) {
                let v = max4(load(&y, j), f32x4_splat(0.));
                let k = j + branch * 32;
                let sum = f32x4_add(load(&stats, k), v);
                let sq = f32x4_add(load(&stats, k + 64), f32x4_mul(v, v));
                let peak = max4(load(&stats, k + 128), v);
                store(&mut stats, k, sum);
                store(&mut stats, k + 64, sq);
                store(&mut stats, k + 128, peak);
            }
        }
    }
    let n = count as f32;
    for j in 0..64 {
        let mean = stats[j] / n;
        stats[j] = mean;
        stats[64 + j] = (stats[64 + j] / n - mean * mean).max(1e-6).sqrt();
    }
    let mut residual = [0.; 128];
    linear(w, PROJ, &stats, &mut residual);
    layer_norm(w, PROJ_NORM, &mut residual, false);
    state[..128].copy_from_slice(&residual);
    if single {
        linear(w, QKV + 256 * 129, &residual, &mut state[384..512]);
    } else {
        linear(w, QKV, &residual, &mut state[128..512]);
    }
}

fn attend(states: &[f32], query: usize, n: usize, ctx: &mut [f32]) {
    let mut scores = [0.; 64];
    let mut best = f32x4_splat(f32::NEG_INFINITY);
    let q = &states[query * 512 + 128..query * 512 + 256];
    for i in 0..n {
        let k = &states[i * 512 + 256..i * 512 + 384];
        let mut dot = f32x4_splat(0.);
        for j in 0..32 {
            dot = f32x4_add(dot, f32x4_mul(load(q, j * 4), load(k, j * 4)));
        }
        let score = f32x4_div(dot, f32x4_splat(32f32.sqrt()));
        store(&mut scores, i * 4, score);
        best = max4(best, score);
    }
    let mut maxima = [0.; 4];
    store(&mut maxima, 0, best);
    for head in 0..4 {
        let h = head * 32;
        let mut total = 0.;
        for i in 0..n {
            let weight = (scores[i * 4 + head] - maxima[head]).exp();
            total += weight;
            for j in 0..32 {
                ctx[h + j] += weight * states[i * 512 + 384 + h + j];
            }
        }
        for j in 0..32 {
            ctx[h + j] /= total;
        }
    }
}

#[inline(never)]
pub fn chunks(data: &[u8], w: &[f32], out: &mut [f32], states: &mut [f32]) {
    assert!(states.len() == 8192);
    let n = 16.min(data.len().div_ceil(160));
    for i in 0..n {
        let start = if data.len() > 2560 {
            ((data.len() - 160) as u64 * i as u64 / 15) as usize
        } else {
            i * 160
        };
        let end = data.len().min(start + 160);
        chunk(
            &data[start..end],
            w,
            n == 1,
            &mut states[i * 512..(i + 1) * 512],
        );
    }
    let mut sq = [0.; 128];
    let mut peak = [f32::NEG_INFINITY; 128];
    for i in 0..n {
        let mut ctx = [0.; 128];
        if n == 1 {
            ctx.copy_from_slice(&states[384..512]);
        } else {
            attend(states, i, n, &mut ctx);
        }
        let mut projected = [0.; 128];
        linear(w, ATTN, &ctx, &mut projected);
        for j in 0..128 {
            let v = projected[j] + states[i * 512 + j];
            out[j] += v;
            sq[j] += v * v;
            peak[j] = peak[j].max(v);
        }
    }
    for j in 0..128 {
        let mean = out[j] / n as f32;
        let sd = ((sq[j] / n as f32 - mean * mean).max(0.) + 1e-6).sqrt();
        out[j] = 0.65 * (mean + sd) + 0.35 * peak[j];
    }
}
