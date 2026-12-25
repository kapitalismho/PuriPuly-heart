const ENDS: [char; 6] = ['.', '!', '?', '。', '！', '？'];
const CLOSERS: [char; 9] = ['"', '\'', '”', '’', '»', ')', ']', '}', '*'];
const SHORTENED: [&str; 9] = ["mr", "mrs", "ms", "dr", "prof", "e.g", "i.e", "etc", "vs"];
const WIDE: char = '\u{3000}';

fn ends(next: char) -> bool {
    ENDS.contains(&next)
}

fn bounds(next: char) -> bool {
    ends(next) || CLOSERS.contains(&next) || next == '_'
}

struct Cut {
    end: usize,
    settled: bool,
}

fn next_cut(text: &str, start: usize) -> Option<Cut> {
    let mut code = 0;
    let mut at = start;
    while let Some(next) = text[at..].chars().next() {
        if next == '`' {
            let ticks = text[at..].bytes().take_while(|next| *next == b'`').count();
            code = match code {
                0 => ticks,
                open if open == ticks => 0,
                open => open,
            };
            at += ticks;
            continue;
        }
        let after = at + next.len_utf8();
        if code > 0 || !ends(next) {
            at = after;
            continue;
        }
        let rest = &text[after..];
        let end = after + rest.find(|next| !bounds(next)).unwrap_or(rest.len());
        let following = text[end..].chars().next();
        if following.is_some_and(|next| !next.is_whitespace() && next < WIDE)
            || goes_on(&text[start..at], next, following)
        {
            at = after;
            continue;
        }
        return Some(Cut {
            end,
            settled: following.is_some(),
        });
    }
    None
}

fn goes_on(before: &str, end: char, following: Option<char>) -> bool {
    let word = before.rsplit([' ', '\n']).next().unwrap_or(before);
    let address = ["https://", "http://"];
    if following.is_none()
        && (address.iter().any(|start| word.contains(start)) || word.starts_with("www."))
    {
        return true;
    }
    if end != '.' {
        return false;
    }
    let line = before.rsplit('\n').next().unwrap_or(before).trim_start();
    let numbered = !line.is_empty() && line.chars().all(char::is_numeric);
    let decimal = before.ends_with(char::is_numeric) && following.is_none_or(char::is_numeric);
    let initial = word.len() == 1 && word.bytes().all(|next| next.is_ascii_alphabetic());
    let word = word.to_lowercase();
    numbered || decimal || initial || SHORTENED.contains(&word.as_str())
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Sentences {
    text: String,
    start: usize,
    settled: usize,
    lines: Vec<String>,
}

impl Sentences {
    pub fn push(&mut self, more: &str) -> bool {
        let last = self.text.chars().next_back();
        self.text.push_str(more);
        if last.is_some_and(|last| !bounds(last)) && !more.contains(bounds) {
            return false;
        }
        let kept = self.settled;
        let shown = self.lines.split_off(kept);
        let mut start = self.start;
        let mut settled = true;
        while let Some(cut) = next_cut(&self.text, start) {
            let sentence = self.text[start..cut.end].trim();
            if !sentence.is_empty() {
                self.lines.push(sentence.to_owned());
            }
            start = cut.end;
            settled &= cut.settled;
            if settled {
                self.start = start;
                self.settled = self.lines.len();
            }
        }
        self.lines[kept..] != shown
    }

    pub fn lines(&self) -> &[String] {
        &self.lines
    }
}

pub(crate) fn whole(text: &str) -> Vec<String> {
    let mut lines = Vec::new();
    let mut start = 0;
    while let Some(cut) = next_cut(text, start) {
        lines.push(text[start..cut.end].trim().to_owned());
        start = cut.end;
    }
    lines.push(text[start..].trim().to_owned());
    lines.retain(|line| !line.is_empty());
    if lines.is_empty() {
        lines.push(text.to_owned());
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sentence_shows_once_it_is_whole() {
        let mut sentences = Sentences::default();
        for (more, changed, shown) in [
            ("Open example", false, &[][..]),
            (".", true, &["Open example."][..]),
            ("com now", true, &[]),
            (". The value is 3", true, &["Open example.com now."]),
            (".", false, &["Open example.com now."]),
            ("5 and", false, &["Open example.com now."]),
            (
                " `a. b` e.g. this!",
                true,
                &[
                    "Open example.com now.",
                    "The value is 3.5 and `a. b` e.g. this!",
                ],
            ),
            (
                "\n1. 켜세요。다음",
                true,
                &[
                    "Open example.com now.",
                    "The value is 3.5 and `a. b` e.g. this!",
                    "1. 켜세요。",
                ],
            ),
        ] {
            assert_eq!(sentences.push(more), changed, "{more}");
            assert_eq!(sentences.lines(), shown, "{more}");
        }
        assert_eq!(whole("One. Two"), ["One.", "Two"]);
    }
}
