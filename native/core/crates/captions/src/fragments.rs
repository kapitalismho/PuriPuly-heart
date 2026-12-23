use std::ops::Range;
use std::sync::Arc;

use icu_properties::CodePointMapData;
use icu_properties::props::EastAsianWidth;
use unicode_segmentation::UnicodeSegmentation;

const LINES: usize = 2;
const LINE_WIDTH: f64 = (4096.0 - 2.0 * (48.0 + 24.0 + 5.0)) / 132.0 * 0.95;
const WIDEST: f64 = 1.15;
const CLOSING: &str = "\"')]}”’」』】）》〉";
const SENTENCE_ENDS: &str = ".!?。！？…";
const PAUSES: &str = ";:,，、；：";
const CLINGING: &str = ".,;:!?…。。，、；：！？\"')]}”’」』】）》〉";

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Fragment {
    pub text: Arc<str>,
    pub range: Range<usize>,
    pub left_out: Vec<Range<usize>>,
}

pub fn fragments(text: &str, text_scale: f64) -> Vec<Fragment> {
    if text.is_empty() {
        return Vec::new();
    }
    let limit = LINE_WIDTH / text_scale.max(1.0);
    if (text.chars().count() + 1) as f64 * WIDEST <= limit && !text.contains('\n') {
        let line = text.trim_end_matches('\r');
        return vec![Fragment {
            text: line.into(),
            range: 0..text.len(),
            left_out: left_out(text, line.len()..text.len()).into_iter().collect(),
        }];
    }
    let wrapped = Wrapped::new(text, limit);
    let mut start = 0;
    (1..=wrapped.fragments())
        .rev()
        .map(|remaining| {
            let end = wrapped.cut(start, remaining);
            let fragment = wrapped.fragment(text, start, end);
            start = end;
            fragment
        })
        .collect()
}

pub fn reading_ms(text: &str) -> u64 {
    let widths = CodePointMapData::<EastAsianWidth>::new();
    let (mut wide, mut narrow) = (0_u32, 0_u32);
    for character in text.chars() {
        match widths.get(character) {
            EastAsianWidth::Wide | EastAsianWidth::Fullwidth => wide += 1,
            _ => narrow += 1,
        }
    }
    let seconds = 0.3 + f64::from(wide) / 9.0 + f64::from(narrow) / 17.0;
    (seconds.clamp(1.0, 3.0) * 1_000.0).ceil() as u64
}

struct Wrapped<'a> {
    clusters: Vec<&'a str>,
    offsets: Vec<usize>,
    widths: Vec<f64>,
    full_ends: Vec<usize>,
    line_ends: Vec<usize>,
    lines: Vec<usize>,
    ranks: Vec<u8>,
}

impl<'a> Wrapped<'a> {
    fn new(text: &'a str, limit: f64) -> Self {
        let clusters: Vec<_> = text.graphemes(true).collect();
        let size = clusters.len();
        let mut offsets = Vec::with_capacity(size + 1);
        let mut widths = Vec::with_capacity(size + 1);
        let mut after_space = Vec::with_capacity(size + 1);
        let (mut offset, mut width, mut space) = (0, 0.0, 0);
        for (index, cluster) in clusters.iter().enumerate() {
            offsets.push(offset);
            widths.push(width);
            after_space.push(space);
            offset += cluster.len();
            width += cluster_width(cluster);
            if blank(cluster) {
                space = index + 1;
            }
        }
        offsets.push(offset);
        widths.push(width);
        after_space.push(space);

        let mut breaks = vec![size; size + 1];
        for index in (0..size).rev() {
            breaks[index] = if clusters[index].contains('\n') {
                index
            } else {
                breaks[index + 1]
            };
        }
        let mut full_ends = vec![size; size + 1];
        let mut line_ends = vec![size; size + 1];
        let mut end = 0;
        for start in 0..size {
            end = end.max(start);
            while end < size && widths[end + 1] - widths[start] <= limit {
                end += 1;
            }
            let full = end.max(start + 1).min(breaks[start] + 1).min(size);
            full_ends[start] = full;
            line_ends[start] =
                if full == size || full == breaks[start] + 1 || after_space[full] <= start {
                    full
                } else {
                    after_space[full]
                };
        }
        let mut lines = vec![0; size + 1];
        for start in (0..size).rev() {
            lines[start] = 1 + lines[line_ends[start]];
        }
        Self {
            ranks: ranks(&clusters),
            clusters,
            offsets,
            widths,
            full_ends,
            line_ends,
            lines,
        }
    }

    fn fragments(&self) -> usize {
        self.lines[0].div_ceil(LINES)
    }

    fn cut(&self, start: usize, remaining: usize) -> usize {
        let size = self.clusters.len();
        if remaining == 1 {
            return size;
        }
        let width = |end: usize| self.widths[end] - self.widths[start];
        let target = width(size) / remaining as f64;
        let limit = self.full_ends[self.line_ends[start]].min(size - remaining + 1);
        let fits = |end: &usize| self.lines[*end] <= LINES * (remaining - 1);
        let clings = |end: &usize| CLINGING.contains(self.clusters[*end]);
        let distance = |end: usize| (width(end) - target).abs();
        let mut feasible: Vec<_> = (start + 1..=limit).filter(fits).collect();
        if feasible.iter().any(|end| !clings(end)) {
            feasible.retain(|end| !clings(end));
        }
        let even = |end: &usize| (0.8 * target..=1.2 * target).contains(&width(*end));
        feasible
            .iter()
            .copied()
            .filter(|end| self.ranks[*end] > 0 && even(end))
            .min_by(|a, b| {
                self.ranks[*b]
                    .cmp(&self.ranks[*a])
                    .then(distance(*a).total_cmp(&distance(*b)))
            })
            .or_else(|| {
                feasible
                    .iter()
                    .copied()
                    .min_by(|a, b| distance(*a).total_cmp(&distance(*b)))
            })
            .unwrap_or(limit)
    }

    fn fragment(&self, text: &str, start: usize, cut: usize) -> Fragment {
        let mut shown = String::with_capacity(self.offsets[cut] - self.offsets[start] + 1);
        let mut omitted = Vec::new();
        let mut cursor = start;
        while cursor < cut {
            let end = if cut <= self.full_ends[cursor] {
                cut
            } else {
                self.line_ends[cursor]
            };
            let (from, to) = (self.offsets[cursor], self.offsets[end]);
            let line = text[from..to].trim_end_matches(['\r', '\n']);
            omitted.extend(left_out(text, from + line.len()..to));
            if cursor > start {
                shown.push('\n');
            }
            shown.push_str(line);
            cursor = end;
        }
        Fragment {
            text: shown.into(),
            range: self.offsets[start]..self.offsets[cut],
            left_out: omitted,
        }
    }
}

fn left_out(text: &str, end: Range<usize>) -> Option<Range<usize>> {
    let kept = if text[end.clone()].ends_with("\r\n") {
        2
    } else {
        1
    };
    (end.len() > kept).then(|| end.start..end.end - kept)
}

fn blank(cluster: &str) -> bool {
    cluster.chars().all(char::is_whitespace)
}

fn ranks(clusters: &[&str]) -> Vec<u8> {
    let mut ranks = vec![0];
    let mut last = 0;
    for (index, cluster) in clusters.iter().enumerate() {
        let ends = SENTENCE_ENDS.contains(cluster);
        last = if cluster.contains('\n') {
            3
        } else if blank(cluster) {
            last.max(1)
        } else if CLOSING.contains(cluster) {
            last
        } else if ends || PAUSES.contains(cluster) {
            let outside = clusters
                .get(index + 1)
                .is_none_or(|next| blank(next) || CLOSING.contains(next));
            match (outside || "。！？".contains(cluster), ends) {
                (false, _) => 0,
                (true, true) => 3,
                (true, false) => 2,
            }
        } else {
            0
        };
        ranks.push(last);
    }
    ranks
}

fn cluster_width(cluster: &str) -> f64 {
    if cluster.contains('\n') {
        return 0.0;
    }
    cluster.chars().map(width).fold(0.0, f64::max)
}

fn width(character: char) -> f64 {
    match character {
        _ if character.is_whitespace() => 0.32,
        '\u{1f000}'..='\u{1faff}' => WIDEST,
        '\u{1100}'..='\u{11ff}'
        | '\u{3040}'..='\u{30ff}'
        | '\u{3400}'..='\u{4dbf}'
        | '\u{4e00}'..='\u{9fff}'
        | '\u{ac00}'..='\u{d7af}'
        | '\u{f900}'..='\u{faff}' => 1.0,
        '.' | ',' | ';' | ':' | '!' | '?' | '\'' | '"' | '-' | '–' | '—' | '(' | ')' | '['
        | ']' | '{' | '}' | '·' | '…' => 0.38,
        'i' | 'l' | 'I' | '|' => 0.42,
        _ if character.is_ascii() => 0.62,
        _ => 1.0,
    }
}
