use crate::{Model, STYLO_DIM, words::scan_words};
fn count_words(segment: &[u8]) -> usize {
    let mut n = 0;
    let mut inside = false;
    for &b in segment {
        let is_word = b.is_ascii_alphabetic() || b == b'\'';
        if is_word && !inside {
            n += 1;
            inside = true;
        } else if !is_word {
            inside = false;
        }
    }
    n
}

fn has_non_space(segment: &[u8]) -> bool {
    segment.iter().any(|b| !b.is_ascii_whitespace())
}

#[derive(Default)]
struct CharCounts {
    chars: usize,
    upper: usize,
    lower: usize,
    digit: usize,
    space: usize,
    newline: usize,
    nonascii: usize,
    punct: usize,
    comma: usize,
    dot: usize,
    excl: usize,
    qmark: usize,
    semi: usize,
    colon: usize,
    dquote: usize,
    squote: usize,
    paren: usize,
    dash: usize,
    ellip: usize,
}

fn scan_chars(bytes: &[u8]) -> CharCounts {
    let mut c = CharCounts::default();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        c.chars += 1;
        if b < 0x80 {
            if b.is_ascii_uppercase() {
                c.upper += 1;
            } else if b.is_ascii_lowercase() {
                c.lower += 1;
            } else if b.is_ascii_digit() {
                c.digit += 1;
            } else if b.is_ascii_whitespace() {
                c.space += 1;
                if b == b'\n' {
                    c.newline += 1;
                }
            } else {
                match b {
                    b',' => {
                        c.punct += 1;
                        c.comma += 1;
                    }
                    b'.' => {
                        c.punct += 1;
                        c.dot += 1;
                    }
                    b'!' => {
                        c.punct += 1;
                        c.excl += 1;
                    }
                    b'?' => {
                        c.punct += 1;
                        c.qmark += 1;
                    }
                    b';' => {
                        c.punct += 1;
                        c.semi += 1;
                    }
                    b':' => {
                        c.punct += 1;
                        c.colon += 1;
                    }
                    b'"' => {
                        c.punct += 1;
                        c.dquote += 1;
                    }
                    b'\'' => {
                        c.punct += 1;
                        c.squote += 1;
                    }
                    b'(' | b')' => {
                        c.punct += 1;
                        c.paren += 1;
                    }
                    b'-' => {
                        c.punct += 1;
                        c.dash += 1;
                    }
                    b'[' | b']' | b'{' | b'}' | b'/' => c.punct += 1,
                    _ => {}
                }
            }
            i += 1;
        } else {
            c.nonascii += 1;
            if b == 0xE2 && i + 2 < bytes.len() && bytes[i + 1] == 0x80 {
                match bytes[i + 2] {
                    0x9C | 0x9D => c.dquote += 1,
                    0x93 | 0x94 => c.dash += 1,
                    0xA6 => {
                        c.punct += 1;
                        c.ellip += 1;
                    }
                    _ => {}
                }
            }
            let step = if b >= 0xF0 {
                4
            } else if b >= 0xE0 {
                3
            } else {
                2
            };
            i = (i + step).min(bytes.len());
        }
    }
    let mut ei = 0;
    while ei + 2 < bytes.len() {
        if bytes[ei..ei + 3] == *b"..." {
            c.ellip += 1;
            ei += 3;
        } else {
            ei += 1;
        }
    }
    c
}

fn sentence_stats(bytes: &[u8]) -> (f32, f32, f32) {
    let mut count = 0usize;
    let mut sum = 0.0_f32;
    let mut sq = 0.0_f32;
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if matches!(bytes[i], b'.' | b'!' | b'?') {
            let seg = &bytes[start..i];
            if has_non_space(seg) {
                let wc = count_words(seg) as f32;
                count += 1;
                sum += wc;
                sq += wc * wc;
            }
            while i < bytes.len() && matches!(bytes[i], b'.' | b'!' | b'?') {
                i += 1;
            }
            start = i;
        } else {
            i += 1;
        }
    }
    if start < bytes.len() && has_non_space(&bytes[start..]) {
        let wc = count_words(&bytes[start..]) as f32;
        count += 1;
        sum += wc;
        sq += wc * wc;
    }
    let n_sents = count.max(1) as f32;
    let avg = if count == 0 { 0.0 } else { sum / n_sents };
    let std = if count == 0 {
        0.0
    } else {
        (sq / n_sents - avg.powi(2)).max(0.0).sqrt()
    };
    (n_sents, avg, std)
}

impl Model {
    pub(crate) fn extract_stylo(&self, bytes: &[u8]) -> [f32; STYLO_DIM] {
        let cc = scan_chars(bytes);
        let (n_sents, avg_sw, std_sw) = sentence_stats(bytes);
        let wc = scan_words(bytes);

        let n_words = wc.total.max(1) as f32;
        let n_chars = cc.chars.max(1) as f32;
        let unique = wc.unique as f32;
        let avg_wlen = wc.sum_len as f32 / n_words;
        let std_wlen = if wc.total == 0 {
            0.0
        } else {
            (wc.sq_len / n_words - avg_wlen * avg_wlen).max(0.0).sqrt()
        };

        let raw = [
            (bytes.len() as f32).ln_1p(),
            n_chars.ln_1p(),
            n_words.ln_1p(),
            unique.ln_1p(),
            n_sents.ln_1p(),
            (wc.sylls as f32).ln_1p(),
            (cc.punct as f32).ln_1p(),
            (wc.stop as f32).ln_1p(),
            avg_wlen,
            std_wlen,
            wc.sylls as f32 / n_words,
            wc.syll2 as f32 / n_words,
            wc.syll3 as f32 / n_words,
            avg_sw.ln_1p(),
            std_sw.ln_1p(),
            unique / n_words,
            unique / n_words.sqrt(),
            wc.hapax as f32 / n_words,
            wc.dis as f32 / n_words,
            wc.short_w as f32 / n_words,
            wc.long_w as f32 / n_words,
            wc.vlong_w as f32 / n_words,
            cc.upper as f32 / n_chars,
            cc.lower as f32 / n_chars,
            cc.digit as f32 / n_chars,
            cc.space as f32 / n_chars,
            cc.newline as f32 / n_chars,
            cc.nonascii as f32 / n_chars,
            cc.punct as f32 / n_chars,
            wc.allcaps as f32 / n_words,
            wc.title as f32 / n_words,
            wc.contr as f32 / n_words,
            cc.comma as f32 / n_words,
            cc.dot as f32 / n_words,
            cc.excl as f32 / n_words,
            cc.qmark as f32 / n_words,
            cc.semi as f32 / n_words,
            cc.colon as f32 / n_words,
            cc.dquote as f32 / n_words,
            cc.squote as f32 / n_words,
            cc.paren as f32 / n_words,
            cc.dash as f32 / n_words,
            cc.ellip as f32 / n_words,
            wc.suf_ing as f32 / n_words,
            wc.suf_ed as f32 / n_words,
            wc.suf_ly as f32 / n_words,
            wc.suf_tion as f32 / n_words,
            wc.suf_ment as f32 / n_words,
            wc.suf_adj as f32 / n_words,
            wc.suf_s as f32 / n_words,
            wc.p1 as f32 / n_words,
            wc.p2 as f32 / n_words,
            wc.p3 as f32 / n_words,
            wc.art as f32 / n_words,
            wc.prep as f32 / n_words,
            wc.cc as f32 / n_words,
            wc.sc as f32 / n_words,
            wc.aux as f32 / n_words,
            wc.modal as f32 / n_words,
            wc.neg as f32 / n_words,
            wc.formal as f32 / n_words,
            wc.hedge as f32 / n_words,
            wc.intens as f32 / n_words,
            (wc.informal as f32 + 2.0 * wc.archaic as f32) / n_words,
        ];

        std::array::from_fn(|i| {
            let sd = self.stylo_std[i];
            if sd.abs() < 1e-12 {
                0.0
            } else {
                ((raw[i] - self.stylo_mean[i]) / sd).clamp(-5.0, 5.0)
            }
        })
    }
}
