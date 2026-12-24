use crate::ids::PhotoCoordinates;

enum Part {
    Text(&'static str),
    Gap,
    One(&'static str),
}

pub fn inferred_coordinates(model: &str) -> Option<PhotoCoordinates> {
    use Part::{Gap, One, Text};
    const GEMMA: &[&[Part]] = &[&[Text("gemma"), Gap, Text("4")]];
    const QWEN: &[&[Part]] = &[&[
        Text("qwen"),
        Gap,
        Text("2"),
        One("._-"),
        Text("5"),
        Gap,
        Text("vl"),
    ]];
    const NORMALIZED: &[&[Part]] = &[
        &[Text("qwen"), Gap, One("23"), Gap, Text("vl")],
        &[Text("qwen"), Gap, Text("3"), One("._"), Text("5")],
        &[Text("qwen"), Gap, Text("4")],
        &[Text("glm"), Gap, Text("4.6v")],
        &[
            Text("minicpm"),
            Gap,
            Text("v"),
            Gap,
            Text("4"),
            One("._"),
            One("57"),
        ],
    ];
    let name = model.to_lowercase();
    let name = name.rsplit('/').next().unwrap_or_default();
    let versioned = |next: char| next.is_ascii_lowercase() || next.is_ascii_digit() || next == '.';
    if mentions(name, GEMMA, versioned) {
        Some(PhotoCoordinates::NormalizedYxyx)
    } else if mentions(name, QWEN, |next| next.is_ascii_lowercase()) {
        Some(PhotoCoordinates::PixelXyxy)
    } else if mentions(name, NORMALIZED, versioned) {
        Some(PhotoCoordinates::NormalizedXyxy)
    } else {
        None
    }
}

fn mentions(name: &str, patterns: &[&[Part]], continues: impl Fn(char) -> bool) -> bool {
    let mut previous = None;
    name.char_indices().any(|(at, character)| {
        let inside = previous
            .replace(character)
            .is_some_and(|before: char| before.is_ascii_lowercase() || before.is_ascii_digit());
        !inside
            && patterns.iter().any(|pattern| {
                after(&name[at..], pattern).is_some_and(|rest| !rest.starts_with(&continues))
            })
    })
}

fn after<'a>(text: &'a str, pattern: &[Part]) -> Option<&'a str> {
    pattern.iter().try_fold(text, |rest, part| match part {
        Part::Text(expected) => rest.strip_prefix(expected),
        Part::Gap => Some(rest.strip_prefix(['-', '_', ' ']).unwrap_or(rest)),
        Part::One(allowed) => rest.strip_prefix(|next| allowed.contains(next)),
    })
}
