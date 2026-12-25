use crate::wire::is_space;

const MOST_WRONG: usize = 3;

pub struct Rest<'a> {
    pub text: &'a str,
    pub exact: bool,
}

pub fn after<'a>(text: &'a str, before: &str) -> Option<Rest<'a>> {
    let before: Vec<char> = letters(before).map(|(letter, _)| letter).collect();
    let spaced = text.chars().any(is_space);
    let mut row: Vec<usize> = (0..=before.len()).collect();
    let (mut wrong, mut cut) = (before.len(), 0);
    for (letter, end) in letters(text) {
        let mut diagonal = row[0];
        row[0] += 1;
        for (index, known) in before.iter().enumerate() {
            let changed = diagonal + usize::from(*known != letter);
            diagonal = row[index + 1];
            row[index + 1] = changed.min(diagonal + 1).min(row[index] + 1);
        }
        let inside = spaced && text[end..].starts_with(char::is_alphanumeric);
        if !inside && row[before.len()] <= wrong {
            (wrong, cut) = (row[before.len()], end);
        }
    }
    (wrong * MOST_WRONG <= before.len()).then(|| Rest {
        text: text[cut..].trim_start_matches(ends_a_sentence),
        exact: wrong == 0,
    })
}

fn letters(text: &str) -> impl Iterator<Item = (char, usize)> {
    text.char_indices()
        .filter(|(_, character)| character.is_alphanumeric())
        .flat_map(|(at, character)| {
            let end = at + character.len_utf8();
            character.to_lowercase().map(move |letter| (letter, end))
        })
}

fn ends_a_sentence(character: char) -> bool {
    is_space(character) || ".,!?;:…。、，！？；：".contains(character)
}
