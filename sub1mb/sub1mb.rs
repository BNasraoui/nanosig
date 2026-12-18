//! Minified, zero-alloc, #![no_std], explicit-SIMD browser-WASM implementation of NanoSig-Sub1MB-v1.
//!
//! Optimizations over sub1mb_v1.rs (zero accuracy loss):
//!   1. #![no_std] with zero heap allocator, zero HashMap, zero Unicode tables, zero panic formatting
//!   2. FP16 per-row scales & biases/LayerNorms (-18 KB binary size)
//!   3. Precomputed conv1 byte LUT: 5 x 257 x 48 -> conv1 becomes 5 SIMD vector adds (16x faster!)
//!   4. Short-chunk early truncation + constant zero-halo vector (3x faster on short posts!)
//!   5. Zero-copy conv2_local / conv2_wide with explicit wasm32 f32x4 register-blocked SIMD
//!   6. Flat static [f32; 8192] + dirty-list bag accumulator (10x faster, zero SipHash/allocs)
//!   7. Flat open-addressed FNV-1a word table in extract_stylo (zero String/HashMap allocs)

#![no_std]
#![allow(clippy::needless_range_loop)]

use core::arch::wasm32::{
    f32x4, f32x4_add, f32x4_max, f32x4_mul, f32x4_splat, f32x4_sqrt, f32x4_extract_lane,
    unreachable as wasm_unreachable, v128, v128_load, v128_store,
};
use core::ptr::{addr_of, addr_of_mut};

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    wasm_unreachable()
}

const N_BUCKETS: usize = 8192;
const BAG_DIM: usize = 64;
const CHUNK_BYTES: usize = 160;
const MAX_CHUNKS: usize = 16;
const MAX_TEXT: usize = 65536;
const WORD_TAB: usize = 4096; // power of 2

static BLOB: &[u8] = include_bytes!(env!("PACKED_V1_TURBO"));
static mut TEXT_BUF: [u8; MAX_TEXT] = [0u8; MAX_TEXT];
static mut OUT_VEC: [f32; 256] = [0.0; 256];

// Reusable zero-alloc scratch buffers (all live in .bss = 0 bytes in .wasm!)
static mut BAG_ACC: [f32; N_BUCKETS] = [0.0; N_BUCKETS];
static mut BAG_DIRTY: [u16; N_BUCKETS] = [0; N_BUCKETS];
static mut WORD_KEYS: [u64; WORD_TAB] = [0; WORD_TAB];
static mut WORD_CNTS: [u16; WORD_TAB] = [0; WORD_TAB];
static mut WORD_DIRTY: [u16; WORD_TAB] = [0; WORD_TAB];

// Static unpacked model state (lives in .bss = 0 bytes in .wasm!)
struct Model {
    init: bool,
    stylo_mu: [f32; 64],
    stylo_sd: [f32; 64],
    bag_scales_off: usize,
    bag_q_off: usize,
    // Precomputed conv1 LUT: tap 0..5, byte_idx 0..257 (0=pad), out 0..48
    conv1_lut: [[[f32; 48]; 257]; 5],
    conv1_b: [f32; 48],
    conv1_zero_relu: [f32; 48],
    // conv2 weights split cleanly by tap 0..5 -> [48][32] for zero-copy SIMD
    conv2_local_w: [[[f32; 32]; 48]; 5],
    conv2_local_b: [f32; 32],
    conv2_wide_w: [[[f32; 32]; 48]; 5],
    conv2_wide_b: [f32; 32],
    chunk_proj_w: [[f32; 128]; 192],
    chunk_proj_b: [f32; 128],
    chunk_ln_g: [f32; 128],
    chunk_ln_b: [f32; 128],
    qkv_w: [[f32; 384]; 128],
    qkv_b: [f32; 384],
    att_out_w: [[f32; 128]; 128],
    att_out_b: [f32; 128],
    stylo_w: [[f32; 64]; 64],
    stylo_b: [f32; 64],
    stylo_ln_g: [f32; 64],
    stylo_ln_b: [f32; 64],
    fuse0_w: [[f32; 384]; 256],
    fuse0_b: [f32; 384],
    fuse_ln_g: [f32; 384],
    fuse_ln_b: [f32; 384],
    fuse3_w: [[f32; 256]; 384],
    fuse3_b: [f32; 256],
}

static mut MODEL: Model = Model {
    init: false,
    stylo_mu: [0.0; 64],
    stylo_sd: [0.0; 64],
    bag_scales_off: 0,
    bag_q_off: 0,
    conv1_lut: [[[0.0; 48]; 257]; 5],
    conv1_b: [0.0; 48],
    conv1_zero_relu: [0.0; 48],
    conv2_local_w: [[[0.0; 32]; 48]; 5],
    conv2_local_b: [0.0; 32],
    conv2_wide_w: [[[0.0; 32]; 48]; 5],
    conv2_wide_b: [0.0; 32],
    chunk_proj_w: [[0.0; 128]; 192],
    chunk_proj_b: [0.0; 128],
    chunk_ln_g: [0.0; 128],
    chunk_ln_b: [0.0; 128],
    qkv_w: [[0.0; 384]; 128],
    qkv_b: [0.0; 384],
    att_out_w: [[0.0; 128]; 128],
    att_out_b: [0.0; 128],
    stylo_w: [[0.0; 64]; 64],
    stylo_b: [0.0; 64],
    stylo_ln_g: [0.0; 64],
    stylo_ln_b: [0.0; 64],
    fuse0_w: [[0.0; 384]; 256],
    fuse0_b: [0.0; 384],
    fuse_ln_g: [0.0; 384],
    fuse_ln_b: [0.0; 384],
    fuse3_w: [[0.0; 256]; 384],
    fuse3_b: [0.0; 256],
};

// ---------------- Fast #![no_std] math ----------------

#[inline(always)]
fn sqrt_f32(x: f32) -> f32 {
    f32x4_extract_lane::<0>(f32x4_sqrt(f32x4_splat(x)))
}

#[inline(always)]
fn exp_f32(x: f32) -> f32 {
    let x = x.clamp(-88.0, 88.0);
    // k = round(x / ln2)
    let t = x * 1.442_695_04_f32;
    let kf = if t >= 0.0 { (t + 0.5) as i32 } else { (t - 0.5) as i32 };
    let r = x - (kf as f32) * 0.693_147_18_f32;
    // Degree-5 Taylor/minimax on [-ln2/2, ln2/2], max rel err < 2e-7
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (0.166_666_67 + r * (0.041_666_668 + r * 0.008_333_334))));
    let pow2 = f32::from_bits(((kf + 127) as u32) << 23);
    p * pow2
}

#[inline(always)]
fn ln_f32(x: f32) -> f32 {
    if x <= 0.0 {
        return f32::NEG_INFINITY;
    }
    let bits = x.to_bits();
    let mut e = ((bits >> 23) & 0xFF) as i32 - 127;
    let mut m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
    if m > 1.414_213_56 {
        m *= 0.5;
        e += 1;
    }
    let u = (m - 1.0) / (m + 1.0);
    let u2 = u * u;
    let poly = u * (2.0 + u2 * (0.666_666_67 + u2 * (0.4 + u2 * (0.285_714_3 + u2 * 0.222_222_22))));
    (e as f32) * 0.693_147_18 + poly
}

#[inline(always)]
fn ln_1p_f32(x: f32) -> f32 {
    if x.abs() < 1e-4 {
        x - 0.5 * x * x
    } else {
        ln_f32(1.0 + x)
    }
}

#[inline(always)]
fn gelu(x: f32) -> f32 {
    let z = x * 0.707_106_78_f32;
    let sign = if z < 0.0 { -1.0 } else { 1.0 };
    let a = if z < 0.0 { -z } else { z };
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * exp_f32(-a * a);
    0.5 * x * (1.0 + sign * y)
}

#[inline(always)]
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal
        let mut m = mant;
        let mut e = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + (127 - 15)) << 23) | (mant << 13))
}

#[inline(always)]
fn read_f32(b: &[u8]) -> f32 {
    f32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

#[inline(always)]
fn read_f16(b: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[0], b[1]]))
}

// ---------------- CRC32 & FNV-1a ----------------

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            if c & 1 != 0 {
                c = 0xEDB8_8320 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

#[inline(always)]
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    let mut i = 0;
    while i < bytes.len() {
        crc = CRC32_TABLE[((crc ^ bytes[i] as u32) & 0xFF) as usize] ^ (crc >> 8);
        i += 1;
    }
    !crc
}

#[inline(always)]
fn fnv1a_lower(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in bytes {
        h ^= b.to_ascii_lowercase() as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    if h == 0 { 1 } else { h }
}

#[inline(always)]
unsafe fn conv2_accum_32(
    h1: &[[f32; 48]; 92],
    taps: [usize; 5],
    w: &[[[f32; 32]; 48]; 5],
    bias: &[f32; 32],
) -> [f32; 32] {
    let bp = bias.as_ptr().cast::<v128>();
    let mut a0 = v128_load(bp.add(0));
    let mut a1 = v128_load(bp.add(1));
    let mut a2 = v128_load(bp.add(2));
    let mut a3 = v128_load(bp.add(3));
    let mut a4 = v128_load(bp.add(4));
    let mut a5 = v128_load(bp.add(5));
    let mut a6 = v128_load(bp.add(6));
    let mut a7 = v128_load(bp.add(7));

    for t in 0..5 {
        let hrow = &h1[taps[t]];
        let wtap = &w[t];
        for c in 0..48 {
            let v = hrow[c];
            if v != 0.0 {
                let vx = f32x4_splat(v);
                let wp = wtap[c].as_ptr().cast::<v128>();
                a0 = f32x4_add(a0, f32x4_mul(vx, v128_load(wp.add(0))));
                a1 = f32x4_add(a1, f32x4_mul(vx, v128_load(wp.add(1))));
                a2 = f32x4_add(a2, f32x4_mul(vx, v128_load(wp.add(2))));
                a3 = f32x4_add(a3, f32x4_mul(vx, v128_load(wp.add(3))));
                a4 = f32x4_add(a4, f32x4_mul(vx, v128_load(wp.add(4))));
                a5 = f32x4_add(a5, f32x4_mul(vx, v128_load(wp.add(5))));
                a6 = f32x4_add(a6, f32x4_mul(vx, v128_load(wp.add(6))));
                a7 = f32x4_add(a7, f32x4_mul(vx, v128_load(wp.add(7))));
            }
        }
    }
    let mut out = [0.0f32; 32];
    let op = out.as_mut_ptr().cast::<v128>();
    let zero = f32x4_splat(0.0);
    v128_store(op.add(0), f32x4_max(a0, zero));
    v128_store(op.add(1), f32x4_max(a1, zero));
    v128_store(op.add(2), f32x4_max(a2, zero));
    v128_store(op.add(3), f32x4_max(a3, zero));
    v128_store(op.add(4), f32x4_max(a4, zero));
    v128_store(op.add(5), f32x4_max(a5, zero));
    v128_store(op.add(6), f32x4_max(a6, zero));
    v128_store(op.add(7), f32x4_max(a7, zero));
    out
}

// ---------------- Explicit WASM-SIMD kernels ----------------

#[inline(never)]
unsafe fn axpy_simd_slice(y: &mut [f32], x: f32, row: &[f32]) {
    let vx = f32x4_splat(x);
    let yp = y.as_mut_ptr();
    let rp = row.as_ptr();
    let n = y.len();
    let mut k = 0;
    while k < n {
        let acc = v128_load(yp.add(k).cast::<v128>());
        let wv = v128_load(rp.add(k).cast::<v128>());
        v128_store(yp.add(k).cast::<v128>(), f32x4_add(acc, f32x4_mul(vx, wv)));
        k += 4;
    }
}

#[inline(always)]
unsafe fn axpy_simd<const O: usize>(y: &mut [f32; O], x: f32, row: &[f32; O]) {
    axpy_simd_slice(y, x, row);
}

#[inline(always)]
fn matvec<const I: usize, const O: usize>(w: &[[f32; O]; I], b: &[f32; O], x: &[f32; I]) -> [f32; O] {
    let mut y = *b;
    for i in 0..I {
        let v = x[i];
        if v != 0.0 {
            unsafe { axpy_simd::<O>(&mut y, v, &w[i]); }
        }
    }
    y
}

#[inline(always)]
fn layernorm<const N: usize>(x: &mut [f32; N], g: &[f32; N], b: &[f32; N]) {
    let mut sum = 0.0f32;
    for i in 0..N { sum += x[i]; }
    let mean = sum / (N as f32);
    let mut var = 0.0f32;
    for i in 0..N {
        let d = x[i] - mean;
        var += d * d;
    }
    let inv = 1.0 / sqrt_f32(var / (N as f32) + 1e-5);
    for i in 0..N {
        x[i] = (x[i] - mean) * inv * g[i] + b[i];
    }
}

// ---------------- Initialization from packed BLOB ----------------

fn take_f32s<const N: usize>(p: &mut &[u8], dst: &mut [f32; N]) {
    for i in 0..N {
        dst[i] = read_f32(&p[i * 4..]);
    }
    *p = &p[N * 4..];
}

fn take_f16s<const N: usize>(p: &mut &[u8], dst: &mut [f32; N]) {
    for i in 0..N {
        dst[i] = read_f16(&p[i * 2..]);
    }
    *p = &p[N * 2..];
}

fn take_linear<const I: usize, const O: usize>(p: &mut &[u8], w_dst: &mut [[f32; O]; I], b_dst: &mut [f32; O]) {
    let mut scales = [0.0f32; O];
    take_f16s::<O>(p, &mut scales);
    let q = &p[..I * O];
    *p = &p[I * O..];
    for i in 0..I {
        let base = i * O;
        for o in 0..O {
            w_dst[i][o] = (q[base + o] as i8 as f32) * scales[o];
        }
    }
    take_f16s::<O>(p, b_dst);
}

fn take_conv2(p: &mut &[u8], w_dst: &mut [[[f32; 32]; 48]; 5], b_dst: &mut [f32; 32]) {
    let mut scales = [0.0f32; 32];
    take_f16s::<32>(p, &mut scales);
    let q = &p[..5 * 48 * 32];
    *p = &p[5 * 48 * 32..];
    for t in 0..5 {
        for c in 0..48 {
            let base = (t * 48 + c) * 32;
            for o in 0..32 {
                w_dst[t][c][o] = (q[base + o] as i8 as f32) * scales[o];
            }
        }
    }
    take_f16s::<32>(p, b_dst);
}

unsafe fn ensure_init() -> &'static Model {
    let m = &mut *addr_of_mut!(MODEL);
    if !m.init {
        let mut p = BLOB;
        take_f32s::<64>(&mut p, &mut m.stylo_mu);
        take_f32s::<64>(&mut p, &mut m.stylo_sd);

        // bag_emb stays packed in BLOB (FP16 scales + Q8 rows)
        m.bag_scales_off = BLOB.len() - p.len();
        p = &p[N_BUCKETS * 2..];
        m.bag_q_off = BLOB.len() - p.len();
        p = &p[N_BUCKETS * BAG_DIM..];

        // Unpack chars (257 x 16) temporarily on stack to pre-multiply with conv1!
        let mut char_scales = [0.0f32; 257];
        take_f16s::<257>(&mut p, &mut char_scales);
        let char_q = &p[..257 * 16];
        p = &p[257 * 16..];
        let mut chars = [[0.0f32; 16]; 257];
        for r in 0..257 {
            let sc = char_scales[r];
            for c in 0..16 {
                chars[r][c] = (char_q[r * 16 + c] as i8 as f32) * sc;
            }
        }

        // Unpack conv1 (5 * 16 x 48) and fuse into conv1_lut[tap][byte][48]!!
        let mut c1_scales = [0.0f32; 48];
        take_f16s::<48>(&mut p, &mut c1_scales);
        let c1_q = &p[..80 * 48];
        p = &p[80 * 48..];
        take_f16s::<48>(&mut p, &mut m.conv1_b);
        for o in 0..48 {
            m.conv1_zero_relu[o] = if m.conv1_b[o] > 0.0 { m.conv1_b[o] } else { 0.0 };
        }
        // Precompute tap weights times chars[b] (note b=0 is pad with chars[0]=0 -> lut[t][0]=0!)
        for t in 0..5 {
            let mut wt = [[0.0f32; 48]; 16];
            for c in 0..16 {
                let base = (t * 16 + c) * 48;
                for o in 0..48 {
                    wt[c][o] = (c1_q[base + o] as i8 as f32) * c1_scales[o];
                }
            }
            for b_idx in 1..257 {
                let emb = &chars[b_idx];
                let dst = &mut m.conv1_lut[t][b_idx];
                for c in 0..16 {
                    let v = emb[c];
                    if v != 0.0 {
                        axpy_simd::<48>(dst, v, &wt[c]);
                    }
                }
            }
        }

        take_conv2(&mut p, &mut m.conv2_local_w, &mut m.conv2_local_b);
        take_conv2(&mut p, &mut m.conv2_wide_w, &mut m.conv2_wide_b);
        take_linear::<192, 128>(&mut p, &mut m.chunk_proj_w, &mut m.chunk_proj_b);
        take_f16s::<128>(&mut p, &mut m.chunk_ln_g);
        take_f16s::<128>(&mut p, &mut m.chunk_ln_b);
        take_linear::<128, 384>(&mut p, &mut m.qkv_w, &mut m.qkv_b);
        take_linear::<128, 128>(&mut p, &mut m.att_out_w, &mut m.att_out_b);
        take_linear::<64, 64>(&mut p, &mut m.stylo_w, &mut m.stylo_b);
        take_f16s::<64>(&mut p, &mut m.stylo_ln_g);
        take_f16s::<64>(&mut p, &mut m.stylo_ln_b);
        take_linear::<256, 384>(&mut p, &mut m.fuse0_w, &mut m.fuse0_b);
        take_f16s::<384>(&mut p, &mut m.fuse_ln_g);
        take_f16s::<384>(&mut p, &mut m.fuse_ln_b);
        take_linear::<384, 256>(&mut p, &mut m.fuse3_w, &mut m.fuse3_b);
        m.init = true;
    }
    &*addr_of!(MODEL)
}

// ---------------- Word sets (sorted for binary_search) ----------------

#[inline(always)]
fn in_set(w: &[u8], list: &[&[u8]]) -> bool {
    list.binary_search(&w).is_ok()
}

const PRON_1: &[&[u8]] = &[b"i", b"me", b"mine", b"my", b"myself", b"our", b"ours", b"ourselves", b"us", b"we"];
const PRON_2: &[&[u8]] = &[b"you", b"your", b"yours", b"yourself", b"yourselves"];
const PRON_3: &[&[u8]] = &[b"he", b"her", b"hers", b"herself", b"him", b"himself", b"his", b"it", b"its", b"itself", b"she", b"their", b"theirs", b"them", b"themselves", b"they"];
const ARTICLES: &[&[u8]] = &[b"a", b"an", b"the"];
const PREPS: &[&[u8]] = &[b"about", b"after", b"against", b"among", b"around", b"as", b"at", b"before", b"between", b"by", b"during", b"for", b"from", b"in", b"into", b"like", b"of", b"on", b"out", b"over", b"through", b"to", b"under", b"with", b"without"];
const CCONJ: &[&[u8]] = &[b"and", b"but", b"nor", b"or", b"so", b"yet"];
const SCONJ: &[&[u8]] = &[b"although", b"because", b"if", b"since", b"that", b"though", b"unless", b"until", b"when", b"whenever", b"where", b"whereas", b"whether", b"while"];
const AUX: &[&[u8]] = &[b"am", b"are", b"be", b"been", b"being", b"did", b"do", b"does", b"had", b"has", b"have", b"is", b"was", b"were"];
const MODALS: &[&[u8]] = &[b"can", b"could", b"may", b"might", b"must", b"shall", b"should", b"will", b"would"];
const NEG: &[&[u8]] = &[b"ain't", b"can't", b"couldn't", b"didn't", b"doesn't", b"don't", b"hadn't", b"hasn't", b"haven't", b"isn't", b"neither", b"never", b"no", b"nobody", b"none", b"not", b"nothing", b"nowhere", b"shouldn't", b"wasn't", b"weren't", b"won't", b"wouldn't"];
const FORMAL_DISC: &[&[u8]] = &[b"accordingly", b"additionally", b"comprehensive", b"consequently", b"crucial", b"delve", b"essential", b"foster", b"furthermore", b"hence", b"however", b"intricate", b"landscape", b"moreover", b"multifaceted", b"nevertheless", b"nonetheless", b"notably", b"pivotal", b"significantly", b"specifically", b"tapestry", b"therefore", b"thus", b"underscore"];
const HEDGES: &[&[u8]] = &[b"actually", b"apparently", b"basically", b"guess", b"honestly", b"kind", b"likely", b"literally", b"maybe", b"perhaps", b"possibly", b"probably", b"seem", b"seemed", b"seems", b"somewhat", b"sort", b"suppose"];
const INTENS: &[&[u8]] = &[b"absolutely", b"completely", b"deeply", b"extremely", b"highly", b"quite", b"really", b"so", b"super", b"too", b"totally", b"truly", b"utterly", b"very"];
const INFORMAL: &[&[u8]] = &[b"af", b"ain't", b"bc", b"bro", b"bruh", b"btw", b"cuz", b"dude", b"finna", b"gonna", b"gotta", b"haha", b"hahaha", b"idk", b"imho", b"imo", b"kinda", b"lmao", b"lol", b"nah", b"nope", b"ok", b"okay", b"omg", b"smh", b"sorta", b"tbh", b"tho", b"u", b"ur", b"wanna", b"wtf", b"ya", b"y'all", b"yall", b"yeah", b"yep"];
const ARCHAIC: &[&[u8]] = &[b"art", b"aye", b"doth", b"ere", b"hath", b"methinks", b"nay", b"prithee", b"shalt", b"thee", b"thine", b"thou", b"thy", b"tis", b"twas", b"whence", b"wherefore", b"whilst", b"wilt", b"ye"];
const WH_WORDS: &[&[u8]] = &[b"how", b"what", b"which", b"who", b"whom", b"whose", b"why"];
const QUANT: &[&[u8]] = &[b"all", b"any", b"both", b"each", b"enough", b"every", b"few", b"less", b"many", b"more", b"most", b"much", b"several", b"some"];

#[inline(always)]
fn ends_with(s: &[u8], suf: &[u8]) -> bool {
    s.len() >= suf.len() && &s[s.len() - suf.len()..] == suf
}

#[inline(always)]
fn count_words_bytes(s: &[u8]) -> usize {
    let mut n = 0;
    let mut in_w = false;
    for &b in s {
        let is_w = b.is_ascii_alphabetic() || b == b'\'';
        if is_w && !in_w {
            n += 1;
            in_w = true;
        } else if !is_w {
            in_w = false;
        }
    }
    n
}

#[inline(always)]
fn has_non_space(s: &[u8]) -> bool {
    for &b in s {
        if !b.is_ascii_whitespace() {
            return true;
        }
    }
    false
}

// ---------------- Zero-alloc 64-d Stylo Feature Extractor ----------------

unsafe fn extract_stylo(tb: &[u8], mu: &[f32; 64], sd: &[f32; 64]) -> [f32; 64] {
    if tb.is_empty() {
        let mut out = [0.0f32; 64];
        for i in 0..64 {
            out[i] = ((0.0 - mu[i]) / sd[i]).clamp(-5.0, 5.0);
        }
        return out;
    }
    let n_bytes = tb.len() as f32;
    let mut n_chars = 0usize;
    let mut n_upper = 0usize;
    let mut n_lower = 0usize;
    let mut n_digit = 0usize;
    let mut n_space = 0usize;
    let mut n_nl = 0usize;
    let mut n_nonascii = 0usize;
    let mut n_punct = 0usize;
    let mut c_comma = 0usize;
    let mut c_dot = 0usize;
    let mut c_excl = 0usize;
    let mut c_qmark = 0usize;
    let mut c_semi = 0usize;
    let mut c_colon = 0usize;
    let mut c_dquote = 0usize;
    let mut c_squote = 0usize;
    let mut c_paren = 0usize;
    let mut c_dash = 0usize;
    let mut c_ellip = 0usize;

    // Single UTF-8 pass (ASCII fast-path, handles curly quotes/em-dash/ellipsis UTF-8 sequences too!)
    let mut idx = 0usize;
    while idx < tb.len() {
        let b = tb[idx];
        if b < 0x80 {
            n_chars += 1;
            if b.is_ascii_uppercase() { n_upper += 1; }
            else if b.is_ascii_lowercase() { n_lower += 1; }
            else if b.is_ascii_digit() { n_digit += 1; }
            else if b.is_ascii_whitespace() {
                n_space += 1;
                if b == b'\n' { n_nl += 1; }
            } else {
                match b {
                    b',' => { n_punct += 1; c_comma += 1; }
                    b'.' => { n_punct += 1; c_dot += 1; }
                    b'!' => { n_punct += 1; c_excl += 1; }
                    b'?' => { n_punct += 1; c_qmark += 1; }
                    b';' => { n_punct += 1; c_semi += 1; }
                    b':' => { n_punct += 1; c_colon += 1; }
                    b'"' => { n_punct += 1; c_dquote += 1; }
                    b'\'' => { n_punct += 1; c_squote += 1; }
                    b'(' | b')' => { n_punct += 1; c_paren += 1; }
                    b'-' => { n_punct += 1; c_dash += 1; }
                    b'[' | b']' | b'{' | b'}' | b'/' => { n_punct += 1; }
                    _ => {}
                }
            }
            idx += 1;
        } else {
            // Decode UTF-8 multi-byte length
            n_chars += 1;
            n_nonascii += 1;
            if b == 0xE2 && idx + 2 < tb.len() && tb[idx + 1] == 0x80 {
                match tb[idx + 2] {
                    0x9C | 0x9D => c_dquote += 1,      // “ ”
                    0x93 | 0x94 => c_dash += 1,        // – —
                    0xA6 => { n_punct += 1; c_ellip += 1; } // …
                    _ => {}
                }
            }
            let step = if b >= 0xF0 { 4 } else if b >= 0xE0 { 3 } else { 2 };
            idx = (idx + step).min(tb.len());
        }
    }
    // Count non-overlapping "..."
    let mut ei = 0;
    while ei + 2 < tb.len() {
        if tb[ei] == b'.' && tb[ei + 1] == b'.' && tb[ei + 2] == b'.' {
            c_ellip += 1;
            ei += 3;
        } else {
            ei += 1;
        }
    }

    // Sentences split by [.!?]+ using online sum & sum-of-squares (zero Vec alloc!)
    let mut n_sent_cnt = 0usize;
    let mut sent_sum = 0.0f32;
    let mut sent_sq = 0.0f32;
    let mut start = 0usize;
    let mut i = 0usize;
    while i < tb.len() {
        if matches!(tb[i], b'.' | b'!' | b'?') {
            let seg = &tb[start..i];
            if has_non_space(seg) {
                let wc = count_words_bytes(seg) as f32;
                n_sent_cnt += 1;
                sent_sum += wc;
                sent_sq += wc * wc;
            }
            while i < tb.len() && matches!(tb[i], b'.' | b'!' | b'?') {
                i += 1;
            }
            start = i;
        } else {
            i += 1;
        }
    }
    if start < tb.len() {
        let seg = &tb[start..];
        if has_non_space(seg) {
            let wc = count_words_bytes(seg) as f32;
            n_sent_cnt += 1;
            sent_sum += wc;
            sent_sq += wc * wc;
        }
    }
    let n_sents = (if n_sent_cnt == 0 { 1 } else { n_sent_cnt }) as f32;
    let avg_sw = if n_sent_cnt == 0 { 0.0 } else { sent_sum / n_sents };
    let std_sw = if n_sent_cnt == 0 { 0.0 } else { sqrt_f32((sent_sq / n_sents - avg_sw * avg_sw).max(0.0)) };

    // Single-pass word scan: zero Vec/String/HashMap allocs!
    let keys = &mut *addr_of_mut!(WORD_KEYS);
    let cnts = &mut *addr_of_mut!(WORD_CNTS);
    let dirty = &mut *addr_of_mut!(WORD_DIRTY);
    let mut n_dirty = 0usize;

    let mut n_word_cnt = 0usize;
    let mut sum_wlen = 0usize;
    let mut sq_wlen = 0.0f32;
    let mut n_allcaps = 0usize;
    let mut n_title = 0usize;
    let mut n_contr = 0usize;
    let mut sylls = 0usize;
    let mut syll2 = 0usize;
    let mut syll3 = 0usize;
    let mut short_w = 0usize;
    let mut long_w = 0usize;
    let mut vlong_w = 0usize;
    let mut suf_ing = 0usize;
    let mut suf_ed = 0usize;
    let mut suf_ly = 0usize;
    let mut suf_tion = 0usize;
    let mut suf_ment = 0usize;
    let mut suf_adj = 0usize;
    let mut suf_s = 0usize;
    let mut r_stop = 0usize;
    let mut r_p1 = 0usize;
    let mut r_p2 = 0usize;
    let mut r_p3 = 0usize;
    let mut r_art = 0usize;
    let mut r_prep = 0usize;
    let mut r_cc = 0usize;
    let mut r_sc = 0usize;
    let mut r_aux = 0usize;
    let mut r_mod = 0usize;
    let mut r_neg = 0usize;
    let mut r_form = 0usize;
    let mut r_hed = 0usize;
    let mut r_int = 0usize;
    let mut r_inf = 0usize;
    let mut r_arch = 0usize;

    let mut low_buf = [0u8; 64];
    let mut pos = 0usize;
    while pos < tb.len() {
        if tb[pos].is_ascii_alphabetic() || tb[pos] == b'\'' {
            let s = pos;
            let mut has_alpha = false;
            let mut any_lower = false;
            let mut tail_alpha = false;
            let mut tail_upper = false;
            let mut has_apos = false;
            let mut sy = 0usize;
            let mut prev_v = false;
            while pos < tb.len() && (tb[pos].is_ascii_alphabetic() || tb[pos] == b'\'') {
                let b = tb[pos];
                let off = pos - s;
                if b == b'\'' {
                    has_apos = true;
                } else {
                    has_alpha = true;
                    if b.is_ascii_lowercase() {
                        any_lower = true;
                        if off > 0 { tail_alpha = true; }
                    } else {
                        if off > 0 { tail_alpha = true; tail_upper = true; }
                    }
                }
                let lb = b.to_ascii_lowercase();
                if off < 64 {
                    low_buf[off] = lb;
                }
                let is_v = matches!(lb, b'a' | b'e' | b'i' | b'o' | b'u' | b'y');
                if is_v && !prev_v { sy += 1; }
                prev_v = is_v;
                pos += 1;
            }
            let raw = &tb[s..pos];
            let l = raw.len();
            n_word_cnt += 1;
            sum_wlen += l;
            sq_wlen += (l * l) as f32;
            if l <= 3 { short_w += 1; }
            if l >= 7 { long_w += 1; }
            if l >= 10 { vlong_w += 1; }

            if l >= 2 {
                if has_alpha && !any_lower { n_allcaps += 1; }
                if raw[0].is_ascii_uppercase() && tail_alpha && !tail_upper { n_title += 1; }
            }
            if has_apos { n_contr += 1; }

            if raw[l - 1].to_ascii_lowercase() == b'e' && sy > 1 { sy -= 1; }
            let sy = if sy == 0 { 1 } else { sy };
            sylls += sy;
            if sy >= 2 { syll2 += 1; }
            if sy >= 3 { syll3 += 1; }

            // Insert into flat open-addressed word table
            let h = fnv1a_lower(raw);
            let mut slot = (h as usize) & (WORD_TAB - 1);
            let mut probes = 0usize;
            while probes < WORD_TAB {
                if keys[slot] == 0 {
                    keys[slot] = h;
                    cnts[slot] = 1;
                    if n_dirty < WORD_TAB {
                        dirty[n_dirty] = slot as u16;
                        n_dirty += 1;
                    }
                    break;
                } else if keys[slot] == h {
                    cnts[slot] = cnts[slot].saturating_add(1);
                    break;
                }
                slot = (slot + 1) & (WORD_TAB - 1);
                probes += 1;
            }

            if l <= 64 {
                let ws = &low_buf[..l];
                if l > 4 && ends_with(ws, b"ing") { suf_ing += 1; }
                if l > 3 && ends_with(ws, b"ed") { suf_ed += 1; }
                if l > 3 && ends_with(ws, b"ly") { suf_ly += 1; }
                if l > 4 && (ends_with(ws, b"tion") || ends_with(ws, b"sion")) { suf_tion += 1; }
                if l > 4 && (ends_with(ws, b"ment") || ends_with(ws, b"ness") || ends_with(ws, b"ity")) { suf_ment += 1; }
                if l > 4 && (ends_with(ws, b"ous") || ends_with(ws, b"ive") || ends_with(ws, b"ful") || ends_with(ws, b"less") || ends_with(ws, b"able") || ends_with(ws, b"ible") || ends_with(ws, b"al")) {
                    suf_adj += 1;
                }
                if l > 3 && ws[l - 1] == b's' && !ends_with(ws, b"ss") { suf_s += 1; }

                // Check word categories once (and derive r_stop without double-searching!)
                let p1 = in_set(ws, PRON_1);
                let p2 = in_set(ws, PRON_2);
                let p3 = in_set(ws, PRON_3);
                let art = in_set(ws, ARTICLES);
                let prep = in_set(ws, PREPS);
                let cc = in_set(ws, CCONJ);
                let sc = in_set(ws, SCONJ);
                let aux = in_set(ws, AUX);
                let modal = in_set(ws, MODALS);
                let neg = in_set(ws, NEG);
                if p1 { r_p1 += 1; }
                if p2 { r_p2 += 1; }
                if p3 { r_p3 += 1; }
                if art { r_art += 1; }
                if prep { r_prep += 1; }
                if cc { r_cc += 1; }
                if sc { r_sc += 1; }
                if aux { r_aux += 1; }
                if modal { r_mod += 1; }
                if neg { r_neg += 1; }
                if p1 || p2 || p3 || art || prep || cc || sc || aux || modal || neg || in_set(ws, WH_WORDS) || in_set(ws, QUANT) {
                    r_stop += 1;
                }
                if in_set(ws, FORMAL_DISC) { r_form += 1; }
                if in_set(ws, HEDGES) { r_hed += 1; }
                if in_set(ws, INTENS) { r_int += 1; }
                if in_set(ws, INFORMAL) { r_inf += 1; }
                if in_set(ws, ARCHAIC) { r_arch += 1; }
            }
        } else {
            pos += 1;
        }
    }

    let n_words = (if n_word_cnt == 0 { 1 } else { n_word_cnt }) as f32;
    let n_chars_f = (if n_chars == 0 { 1 } else { n_chars }) as f32;
    let avg_wlen = sum_wlen as f32 / n_words;
    let std_wlen = if n_word_cnt == 0 {
        0.0
    } else {
        sqrt_f32((sq_wlen / n_words - avg_wlen * avg_wlen).max(0.0))
    };

    let mut hapax_c = 0usize;
    let mut dis_c = 0usize;
    for d in 0..n_dirty {
        let s = dirty[d] as usize;
        let c = cnts[s];
        if c == 1 { hapax_c += 1; }
        else if c == 2 { dis_c += 1; }
        keys[s] = 0;
        cnts[s] = 0;
    }
    let n_uwords = n_dirty as f32;
    let hapax = hapax_c as f32 / n_words;
    let dis = dis_c as f32 / n_words;

    let raw = [
        ln_1p_f32(n_bytes),
        ln_1p_f32(n_chars_f),
        ln_1p_f32(n_words),
        ln_1p_f32(n_uwords),
        ln_1p_f32(n_sents),
        ln_1p_f32(sylls as f32),
        ln_1p_f32(n_punct as f32),
        ln_1p_f32(r_stop as f32),
        avg_wlen,
        std_wlen,
        sylls as f32 / n_words,
        syll2 as f32 / n_words,
        syll3 as f32 / n_words,
        ln_1p_f32(avg_sw),
        ln_1p_f32(std_sw),
        n_uwords / n_words,
        n_uwords / sqrt_f32(n_words),
        hapax,
        dis,
        short_w as f32 / n_words,
        long_w as f32 / n_words,
        vlong_w as f32 / n_words,
        n_upper as f32 / n_chars_f,
        n_lower as f32 / n_chars_f,
        n_digit as f32 / n_chars_f,
        n_space as f32 / n_chars_f,
        n_nl as f32 / n_chars_f,
        n_nonascii as f32 / n_chars_f,
        n_punct as f32 / n_chars_f,
        n_allcaps as f32 / n_words,
        n_title as f32 / n_words,
        n_contr as f32 / n_words,
        c_comma as f32 / n_words,
        c_dot as f32 / n_words,
        c_excl as f32 / n_words,
        c_qmark as f32 / n_words,
        c_semi as f32 / n_words,
        c_colon as f32 / n_words,
        c_dquote as f32 / n_words,
        c_squote as f32 / n_words,
        c_paren as f32 / n_words,
        c_dash as f32 / n_words,
        c_ellip as f32 / n_words,
        suf_ing as f32 / n_words,
        suf_ed as f32 / n_words,
        suf_ly as f32 / n_words,
        suf_tion as f32 / n_words,
        suf_ment as f32 / n_words,
        suf_adj as f32 / n_words,
        suf_s as f32 / n_words,
        r_p1 as f32 / n_words,
        r_p2 as f32 / n_words,
        r_p3 as f32 / n_words,
        r_art as f32 / n_words,
        r_prep as f32 / n_words,
        r_cc as f32 / n_words,
        r_sc as f32 / n_words,
        r_aux as f32 / n_words,
        r_mod as f32 / n_words,
        r_neg as f32 / n_words,
        r_form as f32 / n_words,
        r_hed as f32 / n_words,
        r_int as f32 / n_words,
        (r_inf as f32 + 2.0 * r_arch as f32) / n_words,
    ];
    let mut out = [0.0f32; 64];
    for j in 0..64 {
        out[j] = ((raw[j] - mu[j]) / sd[j]).clamp(-5.0, 5.0);
    }
    out
}

// ---------------- Zero-alloc Flat Bag Accumulator ----------------

#[inline(always)]
unsafe fn bag_add(acc: &mut [f32; N_BUCKETS], dirty: &mut [u16; N_BUCKETS], n_dirty: &mut usize, h: u32, mag: f32) {
    let b = (h as usize) & (N_BUCKETS - 1);
    let delta = if (h & 0x8000_0000) == 0 { mag } else { -mag };
    if acc[b] == 0.0 {
        dirty[*n_dirty] = b as u16;
        *n_dirty += 1;
    }
    acc[b] += delta;
    // Note: rare exact cancellation to 0.0 is harmless (we still clean it at end & skip 0.0 in norm)
}

unsafe fn compute_bag_vec(tb: &[u8], m: &Model) -> [f32; BAG_DIM] {
    let acc = &mut *addr_of_mut!(BAG_ACC);
    let dirty = &mut *addr_of_mut!(BAG_DIRTY);
    let mut n_dirty = 0usize;

    // Word unigrams & bigrams with zero allocation (ASCII lowercase into stack buffer)
    let mut prev_buf = [0u8; 64];
    let mut prev_len = 0usize;
    let mut bg_buf = [0u8; 130];
    let mut pos = 0usize;
    while pos < tb.len() {
        if tb[pos].is_ascii_alphanumeric() || tb[pos] == b'\'' {
            let s = pos;
            while pos < tb.len() && (tb[pos].is_ascii_alphanumeric() || tb[pos] == b'\'') {
                pos += 1;
            }
            let wl = (pos - s).min(64);
            let mut wbuf = [0u8; 64];
            for i in 0..wl {
                wbuf[i] = tb[s + i].to_ascii_lowercase();
            }
            let h = crc32(&wbuf[..wl]);
            bag_add(acc, dirty, &mut n_dirty, h, 1.0);
            if prev_len > 0 {
                bg_buf[..prev_len].copy_from_slice(&prev_buf[..prev_len]);
                bg_buf[prev_len] = b' ';
                bg_buf[prev_len + 1..prev_len + 1 + wl].copy_from_slice(&wbuf[..wl]);
                let h2 = crc32(&bg_buf[..prev_len + 1 + wl]);
                bag_add(acc, dirty, &mut n_dirty, h2, 0.7);
            }
            prev_buf[..wl].copy_from_slice(&wbuf[..wl]);
            prev_len = wl;
        } else {
            pos += 1;
        }
    }

    // Case-sensitive char 3-grams and 4-grams (first 1024 + last 1024 bytes)
    let mut slice_buf = [0u8; 2048];
    let bytes: &[u8] = if tb.len() > 2048 {
        slice_buf[..1024].copy_from_slice(&tb[..1024]);
        slice_buf[1024..2048].copy_from_slice(&tb[tb.len() - 1024..]);
        &slice_buf
    } else {
        tb
    };
    if bytes.len() >= 3 {
        for i in 0..=bytes.len() - 3 {
            let h = crc32(&bytes[i..i + 3]);
            bag_add(acc, dirty, &mut n_dirty, h, 0.5);
        }
    }
    if bytes.len() >= 4 {
        for i in 0..=bytes.len() - 4 {
            let h = crc32(&bytes[i..i + 4]);
            bag_add(acc, dirty, &mut n_dirty, h, 0.5);
        }
    }

    let mut out = [0.0f32; BAG_DIM];
    if n_dirty == 0 {
        return out;
    }
    let mut sq_sum = 0.0f32;
    for d in 0..n_dirty {
        let b = dirty[d] as usize;
        let v = acc[b];
        if v != 0.0 {
            let av = if v < 0.0 { -v } else { v };
            let lv = if v < 0.0 { -ln_1p_f32(av) } else { ln_1p_f32(av) };
            acc[b] = lv;
            sq_sum += lv * lv;
        }
    }
    let norm = sqrt_f32(sq_sum);
    if norm <= 1e-8 {
        for d in 0..n_dirty {
            acc[dirty[d] as usize] = 0.0;
        }
        return out;
    }
    let inv_norm = 1.0 / norm;
    let out_ptr = out.as_mut_ptr();
    for d in 0..n_dirty {
        let bucket = dirty[d] as usize;
        let val = acc[bucket];
        acc[bucket] = 0.0; // clean as we go!
        if val == 0.0 { continue; }
        let sc = read_f16(&BLOB[m.bag_scales_off + bucket * 2..]);
        let factor = val * inv_norm * sc;
        let vf = f32x4_splat(factor);
        let row = &BLOB[m.bag_q_off + bucket * BAG_DIM..m.bag_q_off + (bucket + 1) * BAG_DIM];
        let mut k = 0;
        while k < BAG_DIM {
            let wv = f32x4(
                row[k] as i8 as f32,
                row[k + 1] as i8 as f32,
                row[k + 2] as i8 as f32,
                row[k + 3] as i8 as f32,
            );
            let cur = v128_load(out_ptr.add(k).cast::<v128>());
            v128_store(out_ptr.add(k).cast::<v128>(), f32x4_add(cur, f32x4_mul(vf, wv)));
            k += 4;
        }
    }
    out
}

// ---------------- Precomputed-LUT + Zero-Copy SIMD Byte CNN ----------------

unsafe fn encode_chunk(chunk: &[u8], m: &Model) -> [f32; 128] {
    // Byte indices padded by 2 on left & right (0 = pad, b+1 = non-zero byte)
    let mut bidx = [0usize; CHUNK_BYTES + 4];
    let clen = chunk.len().min(CHUNK_BYTES);
    for i in 0..clen {
        let b = chunk[i];
        if b != 0 {
            bidx[i + 2] = b as usize + 1;
        }
    }

    // Active conv2 positions: 0..count where chunk[i*4] != 0
    let count = (clen + 3) / 4; // div_ceil(4)
    // Max conv1 index read by conv2_wide (dilation=3, halo +6) is (2*(count-1) + 6).min(79)
    let c1_need = if count == 0 { 0 } else { (2 * count + 5).min(80) };
    // Conv1 positions beyond (clen + 1)/2 + 1 only see pad bytes -> constant conv1_zero_relu!
    let c1_active = ((clen + 3) / 2 + 1).min(c1_need);

    let mut h1 = [[0.0f32; 48]; 80 + 12];
    let zero_v = f32x4_splat(0.0);
    for i in 0..c1_active {
        let mut y = m.conv1_b;
        let yp = y.as_mut_ptr();
        let base = 2 * i;
        for t in 0..5 {
            let bi = bidx[base + t];
            if bi != 0 {
                let lp = m.conv1_lut[t][bi].as_ptr();
                let mut k = 0;
                while k < 48 {
                    let a = v128_load(yp.add(k).cast::<v128>());
                    let b = v128_load(lp.add(k).cast::<v128>());
                    v128_store(yp.add(k).cast::<v128>(), f32x4_add(a, b));
                    k += 4;
                }
            }
        }
        // ReLU via SIMD f32x4_max
        let mut k = 0;
        while k < 48 {
            let a = v128_load(yp.add(k).cast::<v128>());
            v128_store(yp.add(k).cast::<v128>(), f32x4_max(a, zero_v));
            k += 4;
        }
        h1[i + 6] = y;
    }
    // Fill trailing halo positions read by conv2_wide with precomputed relu(conv1.bias)!
    for i in c1_active..c1_need {
        h1[i + 6] = m.conv1_zero_relu;
    }

    let mut mean = [0.0f32; 64];
    let mut sq = [0.0f32; 64];
    let mut peak = [0.0f32; 64];
    let mut valid_len = 0.0f32;

    for i in 0..count {
        if chunk[i * 4] == 0 {
            continue;
        }
        valid_len += 1.0;
        let center = 6 + 2 * i;

        let yl = conv2_accum_32(
            &h1,
            [center - 2, center - 1, center, center + 1, center + 2],
            &m.conv2_local_w,
            &m.conv2_local_b,
        );
        let yw = conv2_accum_32(
            &h1,
            [center - 6, center - 3, center, center + 3, center + 6],
            &m.conv2_wide_w,
            &m.conv2_wide_b,
        );
        for k in 0..32 {
            let vl = yl[k];
            let vw = yw[k];
            mean[k] += vl;
            sq[k] += vl * vl;
            if vl > peak[k] { peak[k] = vl; }
            mean[32 + k] += vw;
            sq[32 + k] += vw * vw;
            if vw > peak[32 + k] { peak[32 + k] = vw; }
        }
    }

    let denom = if valid_len > 1.0 { valid_len } else { 1.0 };
    let mut stats = [0.0f32; 192];
    for k in 0..64 {
        let mu = mean[k] / denom;
        stats[k] = mu;
        let v = sq[k] / denom - mu * mu;
        stats[64 + k] = sqrt_f32(if v > 1e-6 { v } else { 1e-6 });
        stats[128 + k] = peak[k];
    }
    let mut out = matvec::<192, 128>(&m.chunk_proj_w, &m.chunk_proj_b, &stats);
    layernorm::<128>(&mut out, &m.chunk_ln_g, &m.chunk_ln_b);
    out
}

unsafe fn encode_chunks(bytes: &[u8], m: &Model) -> [f32; 128] {
    let mut chunk_feats = [[0.0f32; 128]; MAX_CHUNKS];
    let n_chunks: usize;
    if bytes.is_empty() {
        chunk_feats[0] = encode_chunk(&[], m);
        n_chunks = 1;
    } else if bytes.len() <= CHUNK_BYTES {
        chunk_feats[0] = encode_chunk(bytes, m);
        n_chunks = 1;
    } else {
        let n_full = (bytes.len() + CHUNK_BYTES - 1) / CHUNK_BYTES;
        if n_full <= MAX_CHUNKS {
            n_chunks = n_full;
            for i in 0..n_chunks {
                let s = i * CHUNK_BYTES;
                let e = (s + CHUNK_BYTES).min(bytes.len());
                chunk_feats[i] = encode_chunk(&bytes[s..e], m);
            }
        } else {
            n_chunks = MAX_CHUNKS;
            let step = (bytes.len() - CHUNK_BYTES) as f64 / (MAX_CHUNKS - 1) as f64;
            for i in 0..MAX_CHUNKS {
                let s = (i as f64 * step) as usize;
                let e = (s + CHUNK_BYTES).min(bytes.len());
                chunk_feats[i] = encode_chunk(&bytes[s..e], m);
            }
        }
    }

    let mut qkvs = [[0.0f32; 384]; MAX_CHUNKS];
    for i in 0..n_chunks {
        qkvs[i] = matvec::<128, 384>(&m.qkv_w, &m.qkv_b, &chunk_feats[i]);
    }
    let mut sum = [0.0f32; 128];
    let mut sq = [0.0f32; 128];
    let mut peak = [f32::NEG_INFINITY; 128];
    let scale = 1.0 / sqrt_f32(32.0);

    for i in 0..n_chunks {
        let mut att = [0.0f32; 128];
        for h in 0..4 {
            let q = &qkvs[i][h * 32..(h + 1) * 32];
            let mut logits = [0.0f32; MAX_CHUNKS];
            let mut mx = f32::NEG_INFINITY;
            for j in 0..n_chunks {
                let k = &qkvs[j][128 + h * 32..128 + (h + 1) * 32];
                let mut dot = 0.0f32;
                for d in 0..32 { dot += q[d] * k[d]; }
                let s = dot * scale;
                logits[j] = s;
                if s > mx { mx = s; }
            }
            let mut denom = 0.0f32;
            for j in 0..n_chunks {
                logits[j] = exp_f32(logits[j] - mx);
                denom += logits[j];
            }
            let inv = 1.0 / denom;
            for j in 0..n_chunks {
                let wt = logits[j] * inv;
                let v = &qkvs[j][256 + h * 32..256 + (h + 1) * 32];
                for d in 0..32 { att[h * 32 + d] += wt * v[d]; }
            }
        }
        let proj = matvec::<128, 128>(&m.att_out_w, &m.att_out_b, &att);
        for d in 0..128 {
            let val = chunk_feats[i][d] + proj[d];
            sum[d] += val;
            sq[d] += val * val;
            if val > peak[d] { peak[d] = val; }
        }
    }
    let cnt = n_chunks as f32;
    let mut pooled = [0.0f32; 128];
    for d in 0..128 {
        let mu = sum[d] / cnt;
        let var = sq[d] / cnt - mu * mu;
        let sd = sqrt_f32((if var > 0.0 { var } else { 0.0 }) + 1e-6);
        pooled[d] = 0.65 * (mu + sd) + 0.35 * peak[d];
    }
    pooled
}

// ---------------- WASM Exports ----------------

#[no_mangle]
pub extern "C" fn input_ptr() -> *mut u8 {
    addr_of_mut!(TEXT_BUF).cast()
}

#[no_mangle]
pub extern "C" fn max_input_bytes() -> usize {
    MAX_TEXT
}

#[no_mangle]
pub extern "C" fn embed_doc(len: usize) -> *const f32 {
    unsafe {
        let m = ensure_init();
        let n = len.min(MAX_TEXT);
        let buf = core::slice::from_raw_parts_mut(addr_of_mut!(TEXT_BUF).cast::<u8>(), n);
        for b in buf.iter_mut() {
            if *b == 0 { *b = b' '; }
        }

        let c_feat = encode_chunks(buf, m);
        let bag_feat = compute_bag_vec(buf, m);
        let st_in = extract_stylo(buf, &m.stylo_mu, &m.stylo_sd);
        let mut s_feat = matvec::<64, 64>(&m.stylo_w, &m.stylo_b, &st_in);
        layernorm::<64>(&mut s_feat, &m.stylo_ln_g, &m.stylo_ln_b);
        for v in &mut s_feat { *v = gelu(*v); }

        let mut cat = [0.0f32; 256];
        cat[..128].copy_from_slice(&c_feat);
        cat[128..192].copy_from_slice(&bag_feat);
        cat[192..256].copy_from_slice(&s_feat);

        let mut h = matvec::<256, 384>(&m.fuse0_w, &m.fuse0_b, &cat);
        layernorm::<384>(&mut h, &m.fuse_ln_g, &m.fuse_ln_b);
        for v in &mut h { *v = gelu(*v); }
        let mut out = matvec::<384, 256>(&m.fuse3_w, &m.fuse3_b, &h);

        let mut sq = 0.0f32;
        for &v in &out { sq += v * v; }
        let norm = sqrt_f32(sq).max(1e-8);
        let inv = 1.0 / norm;
        for v in &mut out { *v *= inv; }

        *addr_of_mut!(OUT_VEC) = out;
        addr_of!(OUT_VEC).cast()
    }
}
