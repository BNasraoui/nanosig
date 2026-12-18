use crate::{BAG_DIM, Model, weights::BAG_BUCKETS};

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0u32;
    while i < 256 {
        let mut c = i;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        table[i as usize] = c;
        i += 1;
    }
    table
};

#[inline]
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc = CRC32_TABLE[((crc ^ u32::from(b)) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

#[inline]
fn bag_add(
    acc: &mut [f32],
    dirty: &mut Vec<usize>,
    seen: &mut [u64; BAG_BUCKETS / 64],
    hash: u32,
    mag: f32,
) {
    let bucket = (hash as usize) & (BAG_BUCKETS - 1);
    let delta = if (hash & 0x8000_0000) == 0 { mag } else { -mag };
    // Signed collisions can bring a previously visited bucket back to zero.
    let bits = &mut seen[bucket / 64];
    let mask = 1 << (bucket % 64);
    if *bits & mask == 0 {
        *bits |= mask;
        dirty.push(bucket);
    }
    acc[bucket] += delta;
}

#[test]
fn signed_collisions_visit_each_bucket_once() {
    let mut acc = vec![0.; BAG_BUCKETS];
    let mut seen = [0; BAG_BUCKETS / 64];
    let mut dirty = Vec::new();
    for hash in [7, 0x8000_0007, 7] {
        bag_add(&mut acc, &mut dirty, &mut seen, hash, 1.);
    }
    assert_eq!(dirty, [7]);
}

impl Model {
    pub(crate) fn extract_bag(&self, bytes: &[u8]) -> [f32; BAG_DIM] {
        let mut acc = vec![0.0_f32; BAG_BUCKETS];
        let mut seen = [0; BAG_BUCKETS / 64];
        let mut dirty = Vec::with_capacity(512);
        let mut add = |token: &[u8], weight| {
            bag_add(&mut acc, &mut dirty, &mut seen, crc32(token), weight);
        };

        let mut prev_buf = [0u8; 64];
        let mut prev_len = 0usize;
        let mut bg_buf = [0u8; 130];
        let mut pos = 0usize;
        while pos < bytes.len() {
            if !(bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'\'') {
                pos += 1;
                continue;
            }
            let start = pos;
            while pos < bytes.len() && (bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'\'') {
                pos += 1;
            }
            let wl = (pos - start).min(64);
            let mut wbuf = [0u8; 64];
            for (dst, &src) in wbuf[..wl].iter_mut().zip(&bytes[start..start + wl]) {
                *dst = src.to_ascii_lowercase();
            }
            add(&wbuf[..wl], 1.0);
            if prev_len > 0 {
                bg_buf[..prev_len].copy_from_slice(&prev_buf[..prev_len]);
                bg_buf[prev_len] = b' ';
                bg_buf[prev_len + 1..prev_len + 1 + wl].copy_from_slice(&wbuf[..wl]);
                add(&bg_buf[..prev_len + 1 + wl], 0.7);
            }
            prev_buf[..wl].copy_from_slice(&wbuf[..wl]);
            prev_len = wl;
        }

        let mut slice_buf = [0u8; 2048];
        let char_bytes: &[u8] = if bytes.len() > 2048 {
            slice_buf[..1024].copy_from_slice(&bytes[..1024]);
            slice_buf[1024..2048].copy_from_slice(&bytes[bytes.len() - 1024..]);
            &slice_buf
        } else {
            bytes
        };
        for win in char_bytes.windows(3) {
            add(win, 0.5);
        }
        for win in char_bytes.windows(4) {
            add(win, 0.5);
        }

        let mut out = [0.0_f32; BAG_DIM];
        if dirty.is_empty() {
            return out;
        }
        let mut sq_sum = 0.0_f32;
        for &b in &dirty {
            let v = acc[b];
            if v != 0.0 {
                let lv = v.signum() * v.abs().ln_1p();
                acc[b] = lv;
                sq_sum += lv * lv;
            }
        }
        let norm = sq_sum.sqrt();
        if norm <= 1e-8 {
            return out;
        }
        let inv_norm = 1.0 / norm;
        for &b in &dirty {
            let val = acc[b];
            if val == 0.0 {
                continue;
            }
            let factor = val * inv_norm * self.bag.scales[b];
            for (dst, &q) in out.iter_mut().zip(&self.bag.rows[b]) {
                *dst += factor * f32::from(q);
            }
        }
        out
    }
}
