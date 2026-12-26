use windows::Win32::Graphics::DirectWrite::DWRITE_CLUSTER_METRICS;

use super::{dwrite_error, DirectWriteMetrics, LayoutHint, METRIC_EM};

struct Break {
    end: usize,
    next: usize,
    width: f32,
    advance: f32,
    cost: f32,
    required: bool,
}

pub(super) struct Flow<'a> {
    pub lines: Vec<&'a str>,
    pub text: String,
    pub stackable: bool,
    pub hint: LayoutHint,
    pub indent: f32,
    breaks: Vec<Break>,
}

impl<'a> Flow<'a> {
    pub fn new(
        metrics: &mut DirectWriteMetrics,
        text: &'a str,
        hint: LayoutHint,
    ) -> Result<Self, String> {
        let stackable = stackable(&metrics.locale, text)
            && !matches!(
                hint,
                LayoutHint::Left | LayoutHint::Right | LayoutHint::Center | LayoutHint::Item
            )
            && !(hint == LayoutHint::Bubble && metrics.locale.starts_with("ko"));
        let mut joined = String::new();
        let mut newlines = Vec::new();
        let lines: Vec<_> = text
            .lines()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        let records = matches!(
            hint,
            LayoutHint::Item | LayoutHint::Left | LayoutHint::Right | LayoutHint::Center
        ) && lines.iter().any(|s| {
            s.split_once([':', '：']).is_some_and(|(key, value)| {
                !value.is_empty()
                    && !key.is_empty()
                    && (key.chars().count() <= 16 && key.split_whitespace().count() <= 3)
            })
        });
        for &line in &lines {
            if !joined.is_empty() {
                newlines.push(joined.len());
                if !matches!(metrics.locale.split('-').next(), Some("ja" | "zh"))
                    || !joined.ends_with(east_asian)
                    || !line.starts_with(east_asian)
                {
                    joined.push(' ');
                }
            }
            joined.push_str(line);
        }
        let mut protected_until = marker(&joined, hint);
        let indent = if protected_until == 0 {
            0.0
        } else {
            metrics.measure(&joined[..protected_until], 1.0)?.advance
        };
        let korean_words = joined.contains(char::is_whitespace) && metrics.locale.starts_with("ko");
        let utf16: Vec<_> = joined.encode_utf16().collect();
        let layout = metrics.normalized_layout(&utf16)?;
        let mut clusters = vec![DWRITE_CLUSTER_METRICS::default(); utf16.len()];
        let mut count = 0;
        unsafe { layout.GetClusterMetrics(Some(&mut clusters), &mut count) }
            .map_err(dwrite_error)?;
        let mut breaks = vec![Break {
            end: 0,
            next: 0,
            width: 0.0,
            advance: 0.0,
            cost: 0.0,
            required: false,
        }];
        let mut advance = 0.0;
        let mut offset = 0;
        for cluster in &clusters[..count as usize] {
            let start = offset;
            let mut remaining = cluster.length;
            for ch in joined[start..].chars() {
                offset += ch.len_utf8();
                remaining = remaining
                    .checked_sub(ch.len_utf16() as u16)
                    .ok_or("invalid photo text cluster boundary")?;
                if remaining == 0 {
                    break;
                }
            }
            if offset == start || remaining != 0 {
                return Err("invalid photo text cluster length".into());
            }
            let chunk = &joined[start..offset];
            let space = chunk.chars().all(char::is_whitespace);
            let before = if space { start } else { offset };
            let width = advance
                + if space {
                    0.0
                } else {
                    cluster.width / METRIC_EM
                };
            advance += cluster.width / METRIC_EM;
            let tail = &joined[offset..];
            if tail.starts_with(char::is_whitespace) {
                continue;
            }
            let head = joined[..before].trim_end();
            let explicit = newlines.binary_search(&head.len()).is_ok();
            let next_mark = if explicit { marker(tail, hint) } else { 0 };
            let can_wrap = cluster._bitfield & 1 != 0;
            let cost = if tail.is_empty() {
                0.0
            } else if offset <= protected_until
                || (!space
                    && korean_words
                    && head.ends_with(char::is_alphanumeric)
                    && tail.starts_with(char::is_alphanumeric))
                || chunk.contains(['\u{00a0}', '\u{202f}'])
                || head.ends_with([
                    '\u{200d}', '(', '（', '「', '『', '“', '[', '《', '$', '₩', '¥',
                ])
                || tail.starts_with([
                    '\u{200d}', ')', '）', '」', '』', '”', ']', '》', ',', '.', '!', '?', '%',
                    '。', '、', '！', '？', '，', '…', ':', ';', '—', '–',
                ])
            {
                f32::INFINITY
            } else if explicit {
                if matches!(hint, LayoutHint::Heading | LayoutHint::Center) {
                    -0.65
                } else {
                    -0.35
                }
            } else if space || can_wrap {
                break_cost(head, tail, space)
            } else {
                f32::INFINITY
            };
            breaks.push(Break {
                end: head.len(),
                next: offset,
                width,
                advance,
                cost,
                required: next_mark > 0
                    || (explicit
                        && cost.is_finite()
                        && (records
                            || (hint == LayoutHint::Heading
                                && head.ends_with(['!', '?', '！', '？'])))),
            });
            if next_mark > 0 {
                protected_until = offset + next_mark;
            }
        }
        if offset != joined.len() {
            return Err("incomplete photo text cluster metrics".into());
        }
        Ok(Self {
            lines,
            text: joined,
            stackable,
            hint,
            indent,
            breaks,
        })
    }

    pub fn hanging_indent(&self, line: &str) -> f32 {
        if self.indent > 0.0 && marker(line, self.hint) == 0 {
            self.indent
        } else {
            0.0
        }
    }

    pub fn keep_axis(&self) -> bool {
        self.indent > 0.0
            || matches!(
                self.hint,
                LayoutHint::Left | LayoutHint::Right | LayoutHint::Item
            )
    }

    pub fn partition(&self, ratio: f32) -> Option<(&str, &str)> {
        let total = self.breaks.last()?.width.max(0.01);
        let loss = |b: &Break| ((b.width / total) - ratio).abs() + 0.25 * b.cost;
        let best = self
            .breaks
            .get(1..self.breaks.len() - 1)?
            .iter()
            .filter(|b| b.cost.is_finite())
            .min_by(|a, b| loss(a).total_cmp(&loss(b)))?;
        Some((&self.text[..best.end], &self.text[best.next..]))
    }

    pub fn fit_slots(&self, slots: &[super::Rect], size: f32) -> Option<Vec<&str>> {
        let count = self.breaks.len();
        if !(2..=24).contains(&slots.len())
            || count > 512
            || slots.iter().any(|slot| slot.width() <= 0.0)
        {
            return None;
        }
        let mut costs = vec![f32::INFINITY; count];
        costs[0] = 0.0;
        let mut parents = Vec::new();
        for slot in slots {
            let width = slot.width() / size;
            let mut next = vec![f32::INFINITY; count];
            let mut parent = vec![0; count];
            for (start, &base) in costs.iter().enumerate().filter(|(_, c)| c.is_finite()) {
                for end in start + 1..count {
                    let stop = &self.breaks[end];
                    let used = stop.width - self.breaks[start].advance;
                    if used > width {
                        break;
                    }
                    let gap = (width - used) / width;
                    let cost = base + gap * gap * 2.5 + stop.cost;
                    if cost < next[end] {
                        next[end] = cost;
                        parent[end] = start;
                    }
                    if stop.required {
                        break;
                    }
                }
            }
            costs = next;
            parents.push(parent);
        }
        let mut end = count - 1;
        if !costs[end].is_finite() {
            return None;
        }
        let mut lines = Vec::new();
        for parent in parents.iter().rev() {
            let start = parent[end];
            lines.push(&self.text[self.breaks[start].next..self.breaks[end].end]);
            end = start;
        }
        lines.reverse();
        Some(lines)
    }

    pub fn wrap(&self, limit: f32, emergency: bool) -> Option<Vec<&str>> {
        self.wrap_with_margin(limit, limit, emergency)
    }

    pub fn wrap_with_margin(
        &self,
        limit: f32,
        preferred: f32,
        emergency: bool,
    ) -> Option<Vec<&str>> {
        let mut best = vec![(f32::INFINITY, 0usize); self.breaks.len()];
        best[0].0 = 0.0;
        let last = best.len() - 1;
        let used = |stop: &Break, i: usize| {
            stop.width - self.breaks[i].advance
                + if i > 0 && !self.breaks[i].required {
                    self.indent
                } else {
                    0.0
                }
        };
        let mut reachable = vec![0usize];
        let mut first = 0;
        for end in 1..=last {
            let stop = &self.breaks[end];
            if !emergency && !stop.cost.is_finite() {
                continue;
            }
            while first < reachable.len() {
                let start = reachable[first];
                if used(stop, start) <= limit + 0.0001 || (emergency && start + 1 == end) {
                    break;
                }
                first += 1;
            }
            for &start in reachable[first..].iter().take(128) {
                let width = used(stop, start);
                let gap = (1.0 - width / limit.max(0.001)).max(0.0);
                let over = (width - preferred).max(0.0);
                let cost = best[start].0
                    + 1.0
                    + gap * gap * 2.5
                    + 6.0 * over * over
                    + stop.cost.min(100.0);
                if cost < best[end].0 {
                    best[end] = (cost, start);
                }
            }
            if stop.required {
                first = reachable.len();
            }
            if best[end].0.is_finite() {
                reachable.push(end);
            }
        }
        if !best[last].0.is_finite() {
            return None;
        }
        let mut lines = Vec::new();
        let mut end = last;
        while end > 0 {
            let start = best[end].1;
            lines.push(&self.text[self.breaks[start].next..self.breaks[end].end]);
            end = start;
        }
        lines.reverse();
        Some(lines)
    }
}

pub(super) fn marker(text: &str, hint: LayoutHint) -> usize {
    let mut tail = text;
    if let Some(plain) = text.strip_prefix(['•', '▪', '◆', '●', '■', '※', '・']) {
        tail = plain;
    } else if let Some((first, plain)) = text.split_once(char::is_whitespace) {
        let n = first.trim_end_matches(['.', ')']);
        if !n.is_empty()
            && n.len() <= 2
            && n.bytes().all(|b| b.is_ascii_digit())
            && (hint == LayoutHint::Item || n != first)
        {
            tail = plain;
        }
    }
    text.len() - tail.trim_start().len()
}

pub(super) fn stackable(locale: &str, text: &str) -> bool {
    matches!(locale.split('-').next(), Some("ja" | "zh" | "ko"))
        && text.chars().any(east_asian)
        && !text.chars().any(|c| {
            (c.is_alphabetic() && !east_asian(c))
                || c == '\u{200d}'
                || unicode_normalization::char::is_combining_mark(c)
        })
}

fn east_asian(c: char) -> bool {
    matches!(c as u32, 0x3040..=0x30ff | 0x3400..=0x9fff | 0xac00..=0xd7af | 0xf900..=0xfaff)
}

fn break_cost(head: &str, tail: &str, space: bool) -> f32 {
    if head.ends_with(['.', '!', '?', '。', '！', '？', ',', '，', '、', ';', ':']) {
        return -0.2;
    }
    if !space {
        if head.ends_with('-') && tail.starts_with(|ch: char| ch.is_ascii_alphabetic()) {
            return 1.2;
        }
        return if head.ends_with(|c: char| ('가'..='힣').contains(&c)) {
            1.4
        } else {
            0.1
        };
    }
    let word = head.split_whitespace().next_back().unwrap_or_default();
    if word.ends_with(|c: char| c.is_ascii_digit())
        && matches!(
            tail.split_whitespace().next(),
            Some("AM" | "PM" | "am" | "pm" | "kg" | "km" | "mm" | "cm" | "m" | "원" | "시" | "분")
        )
    {
        return 3.0;
    }
    if matches!(
        word,
        "a" | "an" | "the" | "to" | "of" | "in" | "at" | "for" | "on" | "•" | "▪" | "■"
    ) {
        return 0.85;
    }
    0.0
}
