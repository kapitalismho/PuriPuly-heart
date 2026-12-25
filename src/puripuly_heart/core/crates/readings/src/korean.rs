use std::ops::Range;

const VOWELS: [&str; 21] = [
    "a", "ae", "ya", "yae", "eo", "e", "yeo", "ye", "o", "wa", "wae", "oe", "yo", "u", "wo", "we",
    "wi", "yu", "eu", "ui", "i",
];

#[rustfmt::skip]
const JUNCTIONS: [[&str; 20]; 28] = [
    ["", "g", "kk", "n", "d", "tt", "r", "m", "b", "pp", "s", "ss", "", "j", "jj", "ch", "k", "t", "p", "h"],
    ["k", "kg", "kkk", "ngn", "kd", "ktt", "ngn", "ngm", "kb", "kpp", "ks", "kss", "g", "kj", "kjj", "kch", "kk", "kt", "kp", "kh"],
    ["k", "kg", "kkk", "ngn", "kd", "ktt", "ngn", "ngm", "kb", "kpp", "ks", "kss", "kk", "kj", "kjj", "kch", "kk", "kt", "kp", "kh"],
    ["k", "kg", "kkk", "ngn", "kd", "ktt", "ngn", "ngm", "kb", "kpp", "ks", "kss", "ks", "kj", "kjj", "kch", "kk", "kt", "kp", "kh"],
    ["n", "n-g", "nkk", "nn", "nd", "ntt", "ll", "nm", "nb", "npp", "ns", "nss", "n", "nj", "njj", "nch", "nk", "nt", "np", "nh"],
    ["n", "ng", "nkk", "nn", "nd", "ntt", "nn", "nm", "nb", "npp", "ns", "nss", "nj", "nj", "njj", "nch", "nk", "nt", "np", "nch"],
    ["n", "nk", "nk", "nn", "nt", "nt", "nn", "nm", "np", "np", "ns", "nss", "n", "nch", "nch", "nch", "nk", "nt", "np", "nh"],
    ["t", "tg", "tkk", "nn", "td", "ttt", "nn", "nm", "tb", "tpp", "ts", "tss", "d", "tj", "tjj", "tch", "tk", "tt", "tp", "th"],
    ["l", "lg", "lkk", "ll", "ld", "ltt", "ll", "lm", "lb", "lpp", "ls", "lss", "r", "lj", "ljj", "lch", "lk", "lt", "lp", "lh"],
    ["k", "lg", "lkk", "ngn", "kd", "ktt", "ngn", "ngm", "kb", "kpp", "ks", "kss", "lg", "kj", "kjj", "kch", "lk", "kt", "kp", "lk"],
    ["m", "mg", "mkk", "mn", "md", "mtt", "mn", "mm", "mb", "mpp", "ms", "mss", "lm", "mj", "mjj", "mch", "mk", "mt", "mp", "mh"],
    ["l", "lg", "lkk", "ll", "ld", "ltt", "ll", "lm", "lb", "lpp", "ls", "lss", "lb", "lj", "ljj", "lch", "lk", "lt", "lp", "lph"],
    ["l", "lg", "lkk", "ln", "ld", "ltt", "ln", "lm", "lb", "lpp", "ls", "lss", "ls", "lj", "ljj", "lch", "lk", "lt", "lp", "lh"],
    ["l", "lg", "lkk", "ll", "ld", "ltt", "ll", "lm", "lb", "lpp", "ls", "lss", "lt", "lj", "ljj", "lch", "lk", "lt", "lp", "lh"],
    ["p", "pg", "pkk", "mn", "pd", "ptt", "mn", "mm", "pb", "ppp", "ps", "pss", "lp", "pj", "pjj", "pch", "pk", "pt", "pp", "ph"],
    ["l", "lk", "lk", "ll", "lt", "lt", "ll", "lm", "lp", "lp", "ls", "lss", "r", "lch", "lch", "lch", "lk", "lt", "lp", "lh"],
    ["m", "mg", "mkk", "mn", "md", "mtt", "mn", "mm", "mb", "mpp", "ms", "mss", "m", "mj", "mjj", "mch", "mk", "mt", "mp", "mh"],
    ["p", "pg", "pkk", "mn", "pd", "ptt", "mn", "mm", "pb", "ppp", "ps", "pss", "b", "pj", "pjj", "pch", "pk", "pt", "pp", "ph"],
    ["p", "pg", "pkk", "mn", "pd", "ptt", "mn", "mm", "pb", "ppp", "ps", "pss", "ps", "pj", "pjj", "pch", "pk", "pt", "pp", "ph"],
    ["t", "tg", "tkk", "nn", "td", "ttt", "nn", "nm", "tb", "tpp", "ts", "tss", "s", "tj", "tjj", "tch", "tk", "tt", "tp", "th"],
    ["t", "tg", "tkk", "nn", "td", "ttt", "nn", "nm", "tb", "tpp", "ts", "tss", "ss", "tj", "tjj", "tch", "tk", "tt", "tp", "th"],
    ["ng", "ngg", "ngkk", "ngn", "ngd", "ngtt", "ngn", "ngm", "ngb", "ngpp", "ngs", "ngss", "ng-", "ngj", "ngjj", "ngch", "ngk", "ngt", "ngp", "ngh"],
    ["t", "tg", "tkk", "nn", "td", "ttt", "nn", "nm", "tb", "tpp", "ts", "tss", "j", "tj", "tjj", "tch", "tk", "tt", "tp", "ch"],
    ["t", "tg", "tkk", "nn", "td", "ttt", "nn", "nm", "tb", "tpp", "ts", "tss", "ch", "tj", "tjj", "tch", "tk", "tt", "tp", "th"],
    ["k", "kg", "kkk", "ngn", "kd", "ktt", "ngn", "ngm", "kb", "kpp", "ks", "kss", "k", "kj", "kjj", "kch", "kk", "kt", "kp", "kh"],
    ["t", "tg", "tkk", "nn", "td", "ttt", "nn", "nm", "tb", "tpp", "ts", "tss", "t", "tj", "tjj", "tch", "tk", "tt", "tp", "th"],
    ["p", "pg", "pkk", "mn", "pd", "ptt", "mn", "mm", "pb", "ppp", "ps", "pss", "p", "pj", "pjj", "pch", "pk", "pt", "pp", "ph"],
    ["", "k", "k", "nn", "t", "t", "nn", "nm", "p", "p", "s", "ss", "", "ch", "ch", "tch", "k", "t", "p", "h"],
];

const FIRST: u32 = '가' as u32;
const LAST: u32 = '힣' as u32;
const FINALS: u32 = 28;
const SILENT: usize = 12;
const DIGEUT: usize = 7;
const RIEUL_TIEUT: usize = 13;
const BIEUP: usize = 17;
const JIEUT: usize = 22;
const CHIEUT: usize = 23;
const TIEUT: usize = 25;

pub(crate) fn is_syllable(character: char) -> bool {
    (FIRST..=LAST).contains(&(character as u32))
}

pub(crate) fn read(text: &str) -> Vec<(Range<usize>, String)> {
    let mut readings = Vec::new();
    let mut start = 0;
    while let Some(skipped) = text[start..].find(is_syllable) {
        start += skipped;
        let rest = &text[start..];
        let length = rest
            .find(|character| !is_syllable(character))
            .unwrap_or(rest.len());
        readings.push((start..start + length, romanize(&rest[..length])));
        start += length;
    }
    readings
}

fn romanize(word: &str) -> String {
    let mut text = String::with_capacity(word.len());
    let mut syllables = word.chars().peekable();
    let mut following = syllables.peek().map_or(0, |&next| initial(next));
    let mut last = 0;
    text.push_str(JUNCTIONS[last][following]);
    while let Some(syllable) = syllables.next() {
        let index = syllable as u32 - FIRST;
        let vowel = VOWELS[(index / FINALS % VOWELS.len() as u32) as usize];
        if last == 0 && following == SILENT && is_ambiguous(&text, vowel) {
            text.push('-');
        }
        text.push_str(vowel);
        let next = syllables.peek().copied();
        last = match ((index % FINALS) as usize, next) {
            _ if syllable == '밟' => BIEUP,
            (TIEUT | RIEUL_TIEUT, Some('이' | '히')) | (DIGEUT, Some('히')) => CHIEUT,
            (DIGEUT, Some('이')) => JIEUT,
            (written, _) => written,
        };
        following = next.map_or(0, initial);
        text.push_str(JUNCTIONS[last][following]);
    }
    text
}

fn initial(syllable: char) -> usize {
    ((syllable as u32 - FIRST) / (FINALS * VOWELS.len() as u32)) as usize + 1
}

fn is_ambiguous(before: &str, vowel: &str) -> bool {
    let pair = (before.bytes().next_back(), vowel.bytes().next());
    matches!(
        pair,
        (Some(b'o'), Some(b'e'))
            | (Some(b'e'), Some(b'o' | b'u'))
            | (Some(b'a'), Some(b'e'))
            | (Some(b'u'), Some(b'i'))
    )
}
