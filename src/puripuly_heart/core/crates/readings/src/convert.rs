use std::borrow::Cow;
use std::collections::HashMap;
use std::io::{self, Cursor, Read, Write};

use flate2::read::GzDecoder;
use tokio_util::sync::CancellationToken;
use vibrato::SystemDictionaryBuilder;

use crate::japanese::hiragana;
use crate::resolution::is_han;

const DIRECTORY: &str = "unidic-lite-1.0.8/unidic_lite/dicdir/";
const KANA_FIELD: usize = 17;
const CATEGORY_NAME: usize = 32;
const ARCHIVE_READ: usize = 15;
const MATRIX_READ: usize = 85;
const BUILT: u8 = 97;

struct Header {
    keys: usize,
    tokens: usize,
}

struct Unit {
    base: i32,
    check: u32,
}

struct Token {
    left: u16,
    right: u16,
    cost: i16,
    feature: u32,
}

struct Lexicon {
    units: Vec<Unit>,
    tokens: Vec<Token>,
    readings: Readings,
}

struct Costs {
    table: Vec<[u8; 2]>,
    width: usize,
    rights: Vec<usize>,
    lefts: Vec<usize>,
}

#[derive(Default)]
struct Readings {
    text: String,
    entries: Vec<(u32, usize)>,
}

pub(crate) fn convert(
    archive: impl Read,
    mut output: impl Write,
    cancel: &CancellationToken,
    mut progress: impl FnMut(u8),
) -> io::Result<()> {
    let mut archive = tar::Archive::new(GzDecoder::new(Cancellable {
        inner: archive,
        cancel,
    }));
    let (mut characters, mut costs, mut words, mut unknown) = (None, None, None, None);
    for entry in archive.entries()? {
        let entry = entry?;
        let path = entry.path()?.to_string_lossy().into_owned();
        match path.strip_prefix(DIRECTORY) {
            Some("char.bin") => characters = Some(contents(entry)?),
            Some("matrix.bin") => costs = Some(Costs::read(&contents(entry)?)?),
            Some("sys.dic") => words = Some(Lexicon::read(entry)?),
            Some("unk.dic") => unknown = Some(Lexicon::read(entry)?),
            _ => {}
        }
    }
    let (Some(characters), Some(costs), Some(words), Some(unknown)) =
        (characters, costs, words, unknown)
    else {
        return Err(damaged());
    };
    let (words, unknown) = (words.words(&costs)?, unknown.words(&costs)?);
    progress(ARCHIVE_READ as u8);
    let dictionary = SystemDictionaryBuilder::from_readers(
        Cursor::new(words),
        Cancellable {
            inner: MatrixText::new(costs.table, costs.width, &mut progress),
            cancel,
        },
        Cursor::new(character_definitions(&characters)?),
        Cursor::new(unknown),
    )
    .map_err(io::Error::other)?;
    progress(BUILT);
    dictionary.write(&mut output).map_err(io::Error::other)?;
    output.flush()
}

fn damaged() -> io::Error {
    io::ErrorKind::InvalidData.into()
}

fn contents(mut entry: impl Read) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    entry.read_to_end(&mut bytes)?;
    Ok(bytes)
}

fn records<const SIZE: usize, T>(
    source: &mut impl Read,
    bytes: usize,
    read: fn([u8; SIZE]) -> T,
) -> io::Result<Vec<T>> {
    let mut raw = vec![0; bytes];
    source.read_exact(&mut raw)?;
    Ok(raw
        .as_chunks::<SIZE>()
        .0
        .iter()
        .map(|record| read(*record))
        .collect())
}

fn half(high: u8, low: u8) -> u16 {
    u16::from_le_bytes([high, low])
}

impl Header {
    fn read(source: &mut impl Read) -> io::Result<Self> {
        let mut bytes = [0; 72];
        source.read_exact(&mut bytes)?;
        let field = |index: usize| {
            bytes[index * 4..]
                .first_chunk()
                .map_or(0, |field| u32::from_le_bytes(*field)) as usize
        };
        Ok(Self {
            keys: field(6),
            tokens: field(7),
        })
    }
}

impl Lexicon {
    fn read(mut source: impl Read) -> io::Result<Self> {
        let header = Header::read(&mut source)?;
        let units = records(&mut source, header.keys, |[a, b, c, d, e, f, g, h]| Unit {
            base: i32::from_le_bytes([a, b, c, d]),
            check: u32::from_le_bytes([e, f, g, h]),
        })?;
        let tokens = records(
            &mut source,
            header.tokens,
            |[a, b, c, d, _, _, e, f, g, h, i, j, _, _, _, _]| Token {
                left: half(a, b),
                right: half(c, d),
                cost: i16::from_le_bytes([e, f]),
                feature: u32::from_le_bytes([g, h, i, j]),
            },
        )?;
        let readings = Readings::read(source)?;
        Ok(Self {
            units,
            tokens,
            readings,
        })
    }

    fn words(self, costs: &Costs) -> io::Result<Vec<u8>> {
        let mut rows = Vec::new();
        let root = self.units.first().ok_or_else(damaged)?.base;
        let mut pending = vec![(root, Vec::new())];
        while let Some((base, key)) = pending.pop() {
            if let Some(unit) = self.child(base, 0).filter(|unit| unit.base < 0) {
                self.word(&key, (-1 - unit.base) as usize, costs, &mut rows)?;
            }
            for byte in (0..=u8::MAX).rev() {
                if let Some(unit) = self.child(base, usize::from(byte) + 1) {
                    let mut longer = key.clone();
                    longer.push(byte);
                    pending.push((unit.base, longer));
                }
            }
        }
        Ok(rows)
    }

    fn child(&self, base: i32, step: usize) -> Option<&Unit> {
        let base = u32::try_from(base).ok()?;
        self.units
            .get(base as usize + step)
            .filter(|unit| unit.check == base)
    }

    fn word(&self, key: &[u8], value: usize, costs: &Costs, rows: &mut Vec<u8>) -> io::Result<()> {
        let surface = str::from_utf8(key).map_err(|_| damaged())?;
        let quoted = if surface.contains([',', '"', '\r', '\n']) {
            Cow::Owned(format!("\"{}\"", surface.replace('"', "\"\"")))
        } else {
            Cow::Borrowed(surface)
        };
        let readable = surface.contains(is_han);
        let from = value >> 8;
        let tokens = self
            .tokens
            .get(from..from + (value & 0xff))
            .ok_or_else(damaged)?;
        for token in tokens.iter().rev() {
            let reading = if readable {
                self.readings.at(token.feature)
            } else {
                ""
            };
            let left = costs.lefts.get(usize::from(token.left));
            let right = costs.rights.get(usize::from(token.right));
            let (Some(left), Some(right)) = (left, right) else {
                return Err(damaged());
            };
            writeln!(rows, "{quoted},{left},{right},{},{reading}", token.cost)?;
        }
        Ok(())
    }
}

impl Costs {
    fn read(bytes: &[u8]) -> io::Result<Self> {
        let ([a, b, c, d], costs) = bytes.split_first_chunk().ok_or_else(damaged)?;
        let (rights, lefts) = (usize::from(half(*a, *b)), usize::from(half(*c, *d)));
        let (costs, []) = costs.as_chunks() else {
            return Err(damaged());
        };
        if costs.is_empty() || costs.len() != rights * lefts {
            return Err(damaged());
        }
        let (columns, height, lefts) = turn_distinct_rows(costs, rights);
        let (table, width, rights) = turn_distinct_rows(&columns, height);
        Ok(Self {
            table,
            width,
            rights,
            lefts,
        })
    }
}

fn turn_distinct_rows(table: &[[u8; 2]], width: usize) -> (Vec<[u8; 2]>, usize, Vec<usize>) {
    let mut known = HashMap::new();
    let mut kept = Vec::new();
    let numbers = table
        .chunks_exact(width)
        .map(|row| {
            *known.entry(row).or_insert_with(|| {
                kept.push(row);
                kept.len() - 1
            })
        })
        .collect();
    let turned = (0..width)
        .flat_map(|column| kept.iter().map(move |row| row[column]))
        .collect();
    (turned, kept.len(), numbers)
}

impl Readings {
    fn read(source: impl Read) -> io::Result<Self> {
        let mut readings = Self::default();
        let mut source = io::BufReader::with_capacity(1 << 16, source);
        let mut feature = Vec::new();
        let mut offset = 0;
        loop {
            feature.clear();
            let length = io::BufRead::read_until(&mut source, 0, &mut feature)?;
            if length == 0 {
                return Ok(readings);
            }
            let written = str::from_utf8(&feature)
                .map_err(|_| damaged())?
                .trim_end_matches('\0');
            readings.entries.push((offset, readings.text.len()));
            readings.text.extend(hiragana(field(written, KANA_FIELD)));
            offset += u32::try_from(length).map_err(|_| damaged())?;
        }
    }

    fn at(&self, feature: u32) -> &str {
        let Ok(index) = self.entries.binary_search_by_key(&feature, |entry| entry.0) else {
            return "";
        };
        let end = self
            .entries
            .get(index + 1)
            .map_or(self.text.len(), |entry| entry.1);
        &self.text[self.entries[index].1..end]
    }
}

fn field(row: &str, wanted: usize) -> &str {
    let mut quoted = false;
    row.split(|character| {
        quoted ^= character == '"';
        character == ',' && !quoted
    })
    .nth(wanted)
    .unwrap_or_default()
}

fn character_definitions(bytes: &[u8]) -> io::Result<String> {
    let (count, rest) = bytes.split_first_chunk().ok_or_else(damaged)?;
    let (names, characters) = rest
        .split_at_checked(u32::from_le_bytes(*count) as usize * CATEGORY_NAME)
        .ok_or_else(damaged)?;
    let names: Vec<_> = names
        .chunks(CATEGORY_NAME)
        .map(|name| {
            String::from_utf8_lossy(name)
                .trim_end_matches('\0')
                .to_owned()
        })
        .collect();
    let characters: Vec<_> = characters
        .as_chunks()
        .0
        .iter()
        .map(|value| u32::from_le_bytes(*value))
        .collect();
    let category = |value: u32| (value >> 18 & 0xff) as usize;
    let mut text = String::new();
    for (index, name) in names.iter().enumerate() {
        let value = characters
            .iter()
            .find(|value| category(**value) == index)
            .copied()
            .unwrap_or_default();
        text += &format!(
            "{name} {} {} {}\n",
            value >> 31,
            value >> 30 & 1,
            value >> 26 & 0xf
        );
    }
    let mut start = 0;
    for run in characters.chunk_by(|left, right| left == right) {
        let main = category(run[0]);
        text += &format!(
            "0x{start:04X}..0x{:04X} {}",
            start + run.len() - 1,
            names.get(main).ok_or_else(damaged)?
        );
        for (index, name) in names.iter().enumerate() {
            if index != main && run[0] >> index & 1 == 1 {
                text += &format!(" {name}");
            }
        }
        text.push('\n');
        start += run.len();
    }
    Ok(text)
}

struct Cancellable<'a, R> {
    inner: R,
    cancel: &'a CancellationToken,
}

impl<R: Read> Read for Cancellable<'_, R> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        if self.cancel.is_cancelled() {
            return Err(io::Error::other("cancelled"));
        }
        self.inner.read(buffer)
    }
}

struct MatrixText<P> {
    costs: Vec<[u8; 2]>,
    rights: usize,
    lefts: usize,
    left: usize,
    row: Vec<u8>,
    sent: usize,
    progress: P,
}

impl<P: FnMut(u8)> MatrixText<P> {
    fn new(costs: Vec<[u8; 2]>, rights: usize, progress: P) -> Self {
        let lefts = costs.len() / rights;
        Self {
            costs,
            rights,
            lefts,
            left: 0,
            row: format!("{rights} {lefts}\n").into_bytes(),
            sent: 0,
            progress,
        }
    }
}

impl<P: FnMut(u8)> Read for MatrixText<P> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        if self.sent == self.row.len() {
            self.row.clear();
            self.sent = 0;
            for (right, cost) in self
                .costs
                .iter()
                .skip(self.left * self.rights)
                .take(self.rights)
                .enumerate()
            {
                writeln!(
                    self.row,
                    "{right} {} {}",
                    self.left,
                    i16::from_le_bytes(*cost)
                )?;
            }
            let row = self.left.min(self.lefts);
            let share = (MATRIX_READ - ARCHIVE_READ) * row / self.lefts;
            (self.progress)((ARCHIVE_READ + share) as u8);
            self.left += 1;
        }
        let count = (&self.row[self.sent..]).read(buffer)?;
        self.sent += count;
        Ok(count)
    }
}
