use crate::lexicon::{
    ARCHAIC, ARTICLES, AUX, CCONJ, FORMAL_DISC, HEDGES, INFORMAL, INTENS, MODALS, NEG, PREPS,
    PRON_1, PRON_2, PRON_3, QUANT, SCONJ, WH_WORDS,
};

const MAX_SLOTS: usize = 4096;

#[inline]
fn fnv1a_lower(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        h ^= u64::from(b.to_ascii_lowercase());
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    if h == 0 { 1 } else { h }
}

#[inline]
fn in_set(word: &[u8], list: &[&[u8]]) -> bool {
    list.binary_search(&word).is_ok()
}

#[derive(Default)]
pub struct WordCounts {
    pub total: usize,
    pub sum_len: usize,
    pub sq_len: f32,
    pub allcaps: usize,
    pub title: usize,
    pub contr: usize,
    pub sylls: usize,
    pub syll2: usize,
    pub syll3: usize,
    pub short_w: usize,
    pub long_w: usize,
    pub vlong_w: usize,
    pub suf_ing: usize,
    pub suf_ed: usize,
    pub suf_ly: usize,
    pub suf_tion: usize,
    pub suf_ment: usize,
    pub suf_adj: usize,
    pub suf_s: usize,
    pub stop: usize,
    pub p1: usize,
    pub p2: usize,
    pub p3: usize,
    pub art: usize,
    pub prep: usize,
    pub cc: usize,
    pub sc: usize,
    pub aux: usize,
    pub modal: usize,
    pub neg: usize,
    pub formal: usize,
    pub hedge: usize,
    pub intens: usize,
    pub informal: usize,
    pub archaic: usize,
    pub unique: usize,
    pub hapax: usize,
    pub dis: usize,
}

pub fn scan_words(bytes: &[u8]) -> WordCounts {
    let mut w = WordCounts::default();
    // Even one-letter words need separators. Short posts can use a much smaller table.
    let slots = bytes.len().min(MAX_SLOTS).next_power_of_two();
    let mut keys = vec![0u64; slots];
    let mut counts = vec![0u16; slots];
    let mut low_buf = [0u8; 64];

    let mut pos = 0usize;
    while pos < bytes.len() {
        if !(bytes[pos].is_ascii_alphabetic() || bytes[pos] == b'\'') {
            pos += 1;
            continue;
        }
        let start = pos;
        let mut has_alpha = false;
        let mut any_lower = false;
        let mut tail_alpha = false;
        let mut tail_upper = false;
        let mut has_apos = false;
        let mut sy = 0usize;
        let mut prev_v = false;
        while pos < bytes.len() && (bytes[pos].is_ascii_alphabetic() || bytes[pos] == b'\'') {
            let b = bytes[pos];
            let off = pos - start;
            if b == b'\'' {
                has_apos = true;
            } else {
                has_alpha = true;
                if b.is_ascii_lowercase() {
                    any_lower = true;
                    if off > 0 {
                        tail_alpha = true;
                    }
                } else if off > 0 {
                    tail_alpha = true;
                    tail_upper = true;
                }
            }
            let lb = b.to_ascii_lowercase();
            if off < low_buf.len() {
                low_buf[off] = lb;
            }
            let is_v = matches!(lb, b'a' | b'e' | b'i' | b'o' | b'u' | b'y');
            if is_v && !prev_v {
                sy += 1;
            }
            prev_v = is_v;
            pos += 1;
        }
        let raw = &bytes[start..pos];
        let len = raw.len();
        w.total += 1;
        w.sum_len += len;
        w.sq_len += (len as f32).powi(2);
        if len <= 3 {
            w.short_w += 1;
        }
        if len >= 7 {
            w.long_w += 1;
        }
        if len >= 10 {
            w.vlong_w += 1;
        }
        if len >= 2 {
            if has_alpha && !any_lower {
                w.allcaps += 1;
            }
            if raw[0].is_ascii_uppercase() && tail_alpha && !tail_upper {
                w.title += 1;
            }
        }
        if has_apos {
            w.contr += 1;
        }
        if raw[len - 1].eq_ignore_ascii_case(&b'e') && sy > 1 {
            sy -= 1;
        }
        let sy = sy.max(1);
        w.sylls += sy;
        if sy >= 2 {
            w.syll2 += 1;
        }
        if sy >= 3 {
            w.syll3 += 1;
        }

        w.unique += usize::from(record_word(raw, &mut keys, &mut counts));
        if len <= low_buf.len() {
            let ws = &low_buf[..len];
            classify_word(ws, &mut w);
        }
    }

    for &count in &counts {
        if count == 1 {
            w.hapax += 1;
        } else if count == 2 {
            w.dis += 1;
        }
    }
    w
}

fn classify_word(ws: &[u8], w: &mut WordCounts) {
    let len = ws.len();
    if len > 4 && ws.ends_with(b"ing") {
        w.suf_ing += 1;
    }
    if len > 3 && ws.ends_with(b"ed") {
        w.suf_ed += 1;
    }
    if len > 3 && ws.ends_with(b"ly") {
        w.suf_ly += 1;
    }
    if len > 4 && (ws.ends_with(b"tion") || ws.ends_with(b"sion")) {
        w.suf_tion += 1;
    }
    if len > 4 && (ws.ends_with(b"ment") || ws.ends_with(b"ness") || ws.ends_with(b"ity")) {
        w.suf_ment += 1;
    }
    if len > 4
        && (ws.ends_with(b"ous")
            || ws.ends_with(b"ive")
            || ws.ends_with(b"ful")
            || ws.ends_with(b"less")
            || ws.ends_with(b"able")
            || ws.ends_with(b"ible")
            || ws.ends_with(b"al"))
    {
        w.suf_adj += 1;
    }
    if len > 3 && ws.ends_with(b"s") && !ws.ends_with(b"ss") {
        w.suf_s += 1;
    }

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
    w.p1 += usize::from(p1);
    w.p2 += usize::from(p2);
    w.p3 += usize::from(p3);
    w.art += usize::from(art);
    w.prep += usize::from(prep);
    w.cc += usize::from(cc);
    w.sc += usize::from(sc);
    w.aux += usize::from(aux);
    w.modal += usize::from(modal);
    w.neg += usize::from(neg);
    if p1
        || p2
        || p3
        || art
        || prep
        || cc
        || sc
        || aux
        || modal
        || neg
        || in_set(ws, WH_WORDS)
        || in_set(ws, QUANT)
    {
        w.stop += 1;
    }
    w.formal += usize::from(in_set(ws, FORMAL_DISC));
    w.hedge += usize::from(in_set(ws, HEDGES));
    w.intens += usize::from(in_set(ws, INTENS));
    w.informal += usize::from(in_set(ws, INFORMAL));
    w.archaic += usize::from(in_set(ws, ARCHAIC));
}

fn record_word(raw: &[u8], keys: &mut [u64], counts: &mut [u16]) -> bool {
    let h = fnv1a_lower(raw);
    let mask = keys.len() - 1;
    let mut slot = usize::try_from(h & mask as u64).unwrap();
    for _ in 0..keys.len() {
        if keys[slot] == 0 {
            keys[slot] = h;
            counts[slot] = 1;
            return true;
        }
        if keys[slot] == h {
            counts[slot] = counts[slot].saturating_add(1);
            break;
        }
        slot = (slot + 1) & mask;
    }

    false
}
