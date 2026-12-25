use std::fmt::Write;

use puripuly_base::{Channel, ContextEntry};

use crate::translator::Neighbours;

pub fn render(entries: &[ContextEntry], target_language: &str) -> String {
    let mut output = String::new();
    for entry in entries {
        if !output.is_empty() {
            output.push('\n');
        }
        output.push_str("- [");
        output.push_str(label(entry));
        output.push_str("] ");
        quote(&entry.source.text, &mut output);
        let translation = entry
            .translations
            .iter()
            .find(|translation| &*translation.language == target_language);
        if let Some(translation) = translation {
            output.push_str(" => ");
            quote(&translation.text, &mut output);
        }
    }
    output
}

pub fn add_neighbours(context: &mut String, neighbours: &Neighbours) {
    if neighbours.parts.is_empty() {
        return;
    }
    if !context.is_empty() {
        context.push_str("\n\n");
    }
    write!(
        context,
        "[Current peer turn; target segment={}]",
        neighbours.index
    )
    .expect("writing into a string");
    for (index, part) in neighbours.parts.iter().enumerate() {
        let language = match &*part.language {
            "" => "unknown",
            language => language,
        };
        write!(context, "\n{index} / language={language}: ").expect("writing into a string");
        context.push_str(&serde_json::Value::from(&*part.text).to_string());
    }
}

pub fn add_speaker(context: &mut String, speaker: Option<&str>) {
    let Some(speaker) = speaker else {
        return;
    };
    if !context.is_empty() {
        context.push('\n');
    }
    context.push_str("Current speaker: ");
    context.push_str(speaker);
}

fn label(entry: &ContextEntry) -> &str {
    let numbered = entry.origin.strip_prefix("peer ").is_some_and(|number| {
        !number.is_empty() && number.bytes().all(|digit| digit.is_ascii_digit())
    });
    match entry.channel {
        Channel::Peer if numbered => &entry.origin,
        channel => channel.as_str(),
    }
}

fn quote(text: &str, output: &mut String) {
    output.push('"');
    for character in text.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            '\u{8}' => output.push_str("\\b"),
            '\u{c}' => output.push_str("\\f"),
            '\0'..='\u{1f}' | '<' | '>' | '&' | '\u{2028}' | '\u{2029}' | '\u{7f}'..='\u{9f}' => {
                write!(output, "\\u{:04x}", u32::from(character)).expect("writing into a string");
            }
            _ => output.push(character),
        }
    }
    output.push('"');
}

pub(crate) fn user_message(text: &str, context: &str, participants: Option<u32>) -> String {
    let mut output = String::with_capacity(text.len() + context.len() + 96);
    if !context.is_empty() {
        output.push_str("<context>\n");
        output.push_str(context);
        output.push_str("\n</context>\n\n");
    }
    if let Some(people) = participants.filter(|people| *people > 0) {
        write!(output, "<scene>\nPeople: {people}\n</scene>\n\n").expect("writing into a string");
    }
    output.push_str("<input>\n");
    output.push_str(text);
    output.push_str("\n</input>");
    output
}
