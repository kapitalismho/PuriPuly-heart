use std::borrow::Cow;

const TAB_STOP: usize = 8;

fn is_space(character: char) -> bool {
    character.is_whitespace() || ('\x1c'..='\x1f').contains(&character)
}

fn breaks_words(character: char) -> bool {
    matches!(character, '\t' | '\n' | '\x0b' | '\x0c' | '\r' | ' ')
}

pub fn trim(text: &str) -> &str {
    text.trim_matches(is_space)
}

pub fn is_blank(text: &str) -> bool {
    text.chars().all(is_space)
}

pub fn length(text: &str) -> usize {
    text.chars().count()
}

fn split_at_char(text: &str, count: usize) -> (&str, &str) {
    text.char_indices()
        .nth(count)
        .map_or((text, ""), |(index, _)| text.split_at(index))
}

pub fn pages(text: &str, width: usize) -> Vec<String> {
    if length(text) <= width {
        return vec![text.to_owned()];
    }
    wrap(text, width)
}

pub fn slices(text: &str, width: usize) -> Vec<String> {
    let mut rest = text;
    let mut slices = Vec::new();
    while !rest.is_empty() {
        let (slice, remaining) = split_at_char(rest, width);
        slices.push(slice.to_owned());
        rest = remaining;
    }
    slices
}

fn expand_tabs(text: &str) -> Cow<'_, str> {
    if !text.contains('\t') {
        return Cow::Borrowed(text);
    }
    let mut expanded = String::with_capacity(text.len() + TAB_STOP);
    let mut column = 0;
    for character in text.chars() {
        match character {
            '\t' => {
                let width = TAB_STOP - column % TAB_STOP;
                expanded.extend(std::iter::repeat_n(' ', width));
                column += width;
            }
            '\n' | '\r' => {
                expanded.push(character);
                column = 0;
            }
            _ => {
                expanded.push(character);
                column += 1;
            }
        }
    }
    Cow::Owned(expanded)
}

fn chunks(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let mut rest = text;
    while let Some(first) = rest.chars().next() {
        let spaces = breaks_words(first);
        let end = rest
            .find(|character| breaks_words(character) != spaces)
            .unwrap_or(rest.len());
        let (chunk, remaining) = rest.split_at(end);
        chunks.push(chunk);
        rest = remaining;
    }
    chunks
}

fn wrap(text: &str, width: usize) -> Vec<String> {
    let text = expand_tabs(text);
    let mut chunks = chunks(&text).into_iter().peekable();
    let mut lines: Vec<String> = Vec::new();
    while chunks.peek().is_some() {
        let mut line: Vec<&str> = Vec::new();
        let mut filled = 0;
        if !lines.is_empty() {
            chunks.next_if(|chunk| is_blank(chunk));
        }
        while let Some(chunk) = chunks.next_if(|chunk| filled + length(chunk) <= width) {
            filled += length(chunk);
            line.push(chunk);
        }
        if filled < width
            && let Some(chunk) = chunks.peek_mut()
            && length(chunk) > width
        {
            let (fitting, remaining) = split_at_char(chunk, width - filled);
            line.push(fitting);
            *chunk = remaining;
        }
        line.pop_if(|chunk| is_blank(chunk));
        if !line.is_empty() {
            lines.push(line.concat());
        }
    }
    lines
}
