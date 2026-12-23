const CRC: [u32; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                (c >> 1) ^ 0xedb88320
            } else {
                c >> 1
            };
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

#[inline]
fn step(h: u32, b: u8) -> u32 {
    CRC[((h ^ u32::from(b)) & 255) as usize] ^ (h >> 8)
}

fn token(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'\''
}

#[inline(never)]
pub fn bag(
    data: &[u8],
    model: &[u8],
    w: &[f32],
    out: &mut [f32],
    acc: &mut [f32],
    order: &mut [u16],
) {
    assert!(acc.len() == 8192 && order.len() == 8192);
    let mut seen = [0u64; 128];
    let mut count = 0;
    let mut add = |crc: u32, magnitude: f32| {
        let h = !crc;
        let bucket = (h & 8191) as usize;
        let bit = 1u64 << (bucket & 63);
        if seen[bucket >> 6] & bit == 0 {
            seen[bucket >> 6] |= bit;
            order[count] = bucket as u16;
            acc[bucket] = 0.;
            count += 1;
        }
        acc[bucket] += if h < 0x80000000 {
            magnitude
        } else {
            -magnitude
        };
    };
    let mut pos = 0;
    let mut prev = 0;
    let mut have_prev = false;
    while pos < data.len() {
        if !token(data[pos]) {
            pos += 1;
            continue;
        }
        let start = pos;
        let mut uni = u32::MAX;
        let mut pair = step(prev, b' ');
        while pos < data.len() && token(data[pos]) {
            if pos - start < 64 {
                let c = data[pos].to_ascii_lowercase();
                uni = step(uni, c);
                pair = step(pair, c);
            }
            pos += 1;
        }
        add(uni, 1.);
        if have_prev {
            add(pair, 0.7);
        }
        prev = uni;
        have_prev = true;
    }
    let mut bytes = [0u8; 2048];
    let n = data.len().min(2048);
    for i in 0..n {
        bytes[i] = if i < 1024 {
            data[i]
        } else {
            data[data.len() - n + i]
        };
    }
    for size in 3..5 {
        for gram in bytes[..n].windows(size) {
            let mut h = step(step(step(u32::MAX, gram[0]), gram[1]), gram[2]);
            if size == 4 {
                h = step(h, gram[3]);
            }
            add(h, 0.5);
        }
    }
    let mut sq = 0.;
    for &index in &order[..count] {
        let b = index as usize;
        let v = acc[b];
        let mag = if v.abs() == 0.5 {
            0.4054651
        } else {
            v.abs().ln_1p()
        };
        let lv = mag.copysign(v);
        acc[b] = lv;
        sq += lv * lv;
    }
    if sq.sqrt() <= 1e-8 {
        return;
    }
    let inv = 1. / sq.sqrt();
    for &index in &order[..count] {
        let b = index as usize;
        let factor = acc[b] * inv * w[b];
        let row = 16896 + b * 64;
        for j in 0..64 {
            out[j] += factor * (model[row + j] as i8) as f32;
        }
    }
}
