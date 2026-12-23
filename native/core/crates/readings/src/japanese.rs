use std::io::Read;
use std::ops::Range;

use vibrato::dictionary::LexType;
use vibrato::{Dictionary, Tokenizer};

use crate::resolution::is_han;

const MECAB_GROUPING: usize = 24;

pub(crate) struct Japanese {
    tokenizer: Tokenizer,
}

impl Japanese {
    pub fn open(dictionary: impl Read) -> vibrato::errors::Result<Self> {
        let tokenizer = Tokenizer::new(Dictionary::read(dictionary)?)
            .ignore_space(true)?
            .max_grouping_len(MECAB_GROUPING);
        Ok(Self { tokenizer })
    }

    pub fn read(&self, text: &str) -> Vec<(Range<usize>, Box<str>)> {
        let mut readings = Vec::new();
        let mut worker = self.tokenizer.new_worker();
        worker.reset_sentence(text);
        worker.tokenize();
        for index in 0..worker.num_tokens() {
            let token = worker.token(index);
            let surface = token.surface();
            if token.lex_type() == LexType::Unknown || !surface.contains(is_han) {
                continue;
            }
            let bytes = token.range_byte();
            let named = surface == "日本" && index + 1 < worker.num_tokens() && {
                let next = worker.token(index + 1);
                next.range_byte().start == bytes.end && matches!(next.surface(), "語" | "人")
            };
            let reading = if named { "にほん" } else { token.feature() };
            let leading = shared(surface.chars(), reading.chars());
            let (written, spoken) = (&surface[leading..], &reading[leading..]);
            let trailing = shared(written.chars().rev(), spoken.chars().rev());
            let written = &written[..written.len() - trailing];
            let spoken = &spoken[..spoken.len() - trailing];
            if !written.is_empty() && !spoken.is_empty() && spoken.chars().all(is_furigana) {
                let start = bytes.start + leading;
                readings.push((start..start + written.len(), spoken.into()));
            }
        }
        readings
    }
}

fn shared(written: impl Iterator<Item = char>, spoken: impl Iterator<Item = char>) -> usize {
    written
        .zip(spoken)
        .take_while(|(left, right)| left == right)
        .map(|(character, _)| character.len_utf8())
        .sum()
}

fn is_furigana(character: char) -> bool {
    matches!(character, 'ぁ'..='ゖ' | 'ゝ' | 'ゞ' | 'ー')
}

pub(crate) fn hiragana(katakana: &str) -> impl Iterator<Item = char> {
    katakana.chars().map(|character| match character {
        'ァ'..='ヶ' | 'ヽ' | 'ヾ' => {
            char::from_u32(character as u32 - 0x60).unwrap_or(character)
        }
        _ => character,
    })
}
