use crate::weights::read16;

fn word_char(c: u8) -> bool {
    c.is_ascii_alphabetic() || c == b'\''
}

fn category(lex: &[u8], h: u64, word: &[u8]) -> u16 {
    let mut slot = h as usize & 511;
    loop {
        let p = read16(lex, slot * 2) as usize;
        if p == 0 {
            return 0;
        }
        if lex[p + 2] as usize == word.len() && &lex[p + 3..p + 3 + word.len()] == word {
            return read16(lex, p);
        }
        slot = (slot + 1) & 511;
    }
}

// Indices follow the trained feature order in src/stylo.rs and style.blood.
fn classify(word: &[u8], flags: u16, f: &mut [f32; 64]) {
    if word.len() > 3 {
        if word.ends_with(b"ed") {
            f[44] += 1.;
        }
        if word.ends_with(b"ly") {
            f[45] += 1.;
        }
        if word.ends_with(b"s") && !word.ends_with(b"ss") {
            f[49] += 1.;
        }
    }
    if word.len() > 4 {
        if word.ends_with(b"ing") {
            f[43] += 1.;
        }
        if word.ends_with(b"tion") || word.ends_with(b"sion") {
            f[46] += 1.;
        }
        if word.ends_with(b"ment") || word.ends_with(b"ness") || word.ends_with(b"ity") {
            f[47] += 1.;
        }
        if word.ends_with(b"ous")
            || word.ends_with(b"ive")
            || word.ends_with(b"ful")
            || word.ends_with(b"less")
            || word.ends_with(b"able")
            || word.ends_with(b"ible")
            || word.ends_with(b"al")
        {
            f[48] += 1.;
        }
    }
    if flags == 0 {
        return;
    }
    if flags & 0x83ff != 0 {
        f[7] += 1.;
    }
    for i in 0..14 {
        f[50 + i] += ((flags >> i) & 1) as f32;
    }
    if flags & 0x4000 != 0 {
        f[63] += 2.;
    }
}

fn words(data: &[u8], lex: &[u8], f: &mut [f32; 64], keys: &mut [u64]) {
    assert!(keys.len() == 4096);
    let mut counts = [0u8; 4096];
    let mut buf = [0u8; 64];
    let mut i = 0;
    while i < data.len() {
        if !word_char(data[i]) {
            i += 1;
            continue;
        }
        let start = i;
        let mut h = 0xcbf29ce484222325u64;
        let mut apostrophe = false;
        let mut alpha = false;
        let mut lowercase = false;
        let mut tail_alpha = false;
        let mut tail_upper = false;
        let mut vowel = false;
        let mut syllables = 0;
        while i < data.len() && word_char(data[i]) {
            let c = data[i];
            if c == b'\'' {
                apostrophe = true;
            } else {
                alpha = true;
                lowercase |= c.is_ascii_lowercase();
                if i > start {
                    tail_alpha = true;
                    tail_upper |= c.is_ascii_uppercase();
                }
            }
            let b = c.to_ascii_lowercase();
            if i - start < 64 {
                buf[i - start] = b;
            }
            h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
            let v = matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'y');
            if v && !vowel {
                syllables += 1;
            }
            vowel = v;
            i += 1;
        }
        let n = i - start;
        f[2] += 1.;
        f[8] += n as f32;
        f[9] += n as f32 * n as f32;
        if n <= 3 {
            f[19] += 1.;
        }
        if n >= 7 {
            f[20] += 1.;
        }
        if n >= 10 {
            f[21] += 1.;
        }
        if n >= 2 && alpha && !lowercase {
            f[29] += 1.;
        }
        if data[start].is_ascii_uppercase() && tail_alpha && !tail_upper {
            f[30] += 1.;
        }
        if apostrophe {
            f[31] += 1.;
        }
        if syllables > 1 && data[i - 1].eq_ignore_ascii_case(&b'e') {
            syllables -= 1;
        }
        f[5] += syllables.max(1) as f32;
        if syllables >= 2 {
            f[11] += 1.;
        }
        if syllables >= 3 {
            f[12] += 1.;
        }
        if n <= 64 {
            classify(&buf[..n], category(lex, h, &buf[..n]), f);
        }
        if h == 0 {
            h = 1;
        }
        let mut slot = h as usize & 4095;
        for _ in 0..4096 {
            if counts[slot] == 0 {
                keys[slot] = h;
                f[3] += 1.;
            }
            if keys[slot] == h {
                match counts[slot] {
                    0 => {
                        f[17] += 1.;
                        counts[slot] = 1;
                    }
                    1 => {
                        f[17] -= 1.;
                        f[18] += 1.;
                        counts[slot] = 2;
                    }
                    2 => {
                        f[18] -= 1.;
                        counts[slot] = 3;
                    }
                    _ => {}
                }
                break;
            }
            slot = (slot + 1) & 4095;
        }
    }
}

fn characters(data: &[u8], f: &mut [f32; 64]) {
    let mut sentence = 0.;
    let mut nonempty = false;
    let mut inside = false;
    let mut dots = 0;
    let mut i = 0;
    while i <= data.len() {
        let c = data.get(i).copied().unwrap_or(0);
        if matches!(c, 0 | b'.' | b'!' | b'?') {
            if nonempty {
                f[4] += 1.;
                f[13] += sentence;
                f[14] += sentence * sentence;
            }
            nonempty = false;
            sentence = 0.;
        } else if !c.is_ascii_whitespace() {
            nonempty = true;
        }
        if c == 0 {
            break;
        }
        if word_char(c) && !inside {
            sentence += 1.;
        }
        inside = word_char(c);
        f[1] += 1.;
        if c != b'.' {
            dots = 0;
        }
        if c >= 128 {
            f[27] += 1.;
            if c == 226 && data[i + 1] == 128 {
                match data[i + 2] {
                    156 | 157 => f[38] += 1.,
                    147 | 148 => f[41] += 1.,
                    166 => {
                        f[28] += 1.;
                        f[42] += 1.;
                    }
                    _ => {}
                }
            }
            i += if c >= 240 {
                4
            } else if c >= 224 {
                3
            } else {
                2
            };
            continue;
        }
        if c.is_ascii_uppercase() {
            f[22] += 1.;
        } else if c.is_ascii_lowercase() {
            f[23] += 1.;
        } else if c.is_ascii_digit() {
            f[24] += 1.;
        } else if c.is_ascii_whitespace() {
            f[25] += 1.;
            if c == b'\n' {
                f[26] += 1.;
            }
        } else {
            let slot = match c {
                b',' => 32,
                b'.' => 33,
                b'!' => 34,
                b'?' => 35,
                b';' => 36,
                b':' => 37,
                b'"' => 38,
                b'\'' => 39,
                b'(' | b')' => 40,
                b'-' => 41,
                b'[' | b']' | b'{' | b'}' | b'/' => 28,
                _ => 0,
            };
            if slot != 0 {
                f[28] += 1.;
            }
            if slot >= 32 {
                f[slot] += 1.;
            }
            if c == b'.' {
                dots += 1;
                if dots == 3 {
                    f[42] += 1.;
                    dots = 0;
                }
            }
        }
        i += 1;
    }
}

#[inline(never)]
pub fn style(post: &str, model: &[u8], lex: &[u8], f: &mut [f32; 64], keys: &mut [u64]) -> bool {
    if post.trim().is_empty() {
        return false;
    }
    words(post.as_bytes(), lex, f, keys);
    characters(post.as_bytes(), f);
    f[0] = post.len() as f32;
    f[2] = f[2].max(1.);
    f[4] = f[4].max(1.);
    f[6] = f[28];
    f[8] /= f[2];
    f[9] = (f[9] / f[2] - f[8] * f[8]).max(0.).sqrt();
    f[10] = f[5] / f[2];
    f[11] /= f[2];
    f[12] /= f[2];
    let avg = f[13] / f[4];
    f[13] = avg.ln_1p();
    f[14] = (f[14] / f[4] - avg * avg).max(0.).sqrt().ln_1p();
    f[15] = f[3] / f[2];
    f[16] = f[3] / f[2].sqrt();
    for j in 17..64 {
        f[j] /= if (22..=28).contains(&j) { f[1] } else { f[2] };
    }
    for v in &mut f[..8] {
        *v = v.ln_1p();
    }
    let parameter = |i: usize| f32::from_le_bytes(model[i..i + 4].try_into().unwrap());
    for j in 0..64 {
        let mean = parameter(4 * j);
        let sd = parameter(256 + 4 * j);
        f[j] = if sd.abs() < 1e-12 {
            0.
        } else {
            ((f[j] - mean) / sd).clamp(-5., 5.)
        };
    }
    true
}
