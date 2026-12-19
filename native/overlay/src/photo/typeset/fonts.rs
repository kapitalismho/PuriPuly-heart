use std::fs::File;
use std::io;
use std::os::windows::ffi::OsStrExt;
use std::path::Path;

use image::GrayImage;
use sha2::{Digest, Sha256};
use windows::core::{Interface, PCWSTR};
use windows::Win32::Graphics::DirectWrite::{
    IDWriteFactory, IDWriteFactory3, IDWriteFactory5, IDWriteFontCollection, DWRITE_FONT_WEIGHT,
};

use super::{utf16, Direction, LayoutHint, PreparedRegion, SourceMeasurement};
use crate::photo::state::FontHint;
use crate::renderer::FontLanguageBucket as Bucket;

#[cfg(test)]
mod tests;

const CATALOG: &str = include_str!("../../../../../src/puripuly_heart/data/photo-fonts.txt");

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Face {
    Base,
    Bold,
    Round,
}

pub(super) struct Font {
    pub family: &'static str,
    pub weight: DWRITE_FONT_WEIGHT,
    pub collection: IDWriteFontCollection,
}

pub(super) fn sample(bucket: Bucket) -> &'static str {
    match bucket {
        Bucket::CjkKo => "한글가나다라",
        Bucket::CjkJa => "漢字あいうカナ",
        Bucket::CjkZhHans | Bucket::CjkZhHant => "中文國學語",
        Bucket::Arabic => "العربية",
        Bucket::Devanagari => "हिन्दी भाषा",
        Bucket::Thai => "ภาษาไทยที่",
        Bucket::General => "HgjÅÉ",
    }
}

fn pack(bucket: Bucket) -> &'static str {
    match bucket {
        Bucket::CjkKo => "ko",
        Bucket::CjkJa => "ja",
        Bucket::CjkZhHans => "zh-CN",
        Bucket::CjkZhHant => "zh-TW",
        Bucket::Arabic => "ar",
        Bucket::Devanagari => "hi",
        Bucket::Thai => "th",
        Bucket::General => "general",
    }
}

fn stroke_ratio(core: &GrayImage, glyph: f32) -> f32 {
    let width = core.width() as usize;
    let mut area = 0usize;
    let mut runs = 0usize;
    let pixels = core.as_raw();
    for (y, row) in pixels.chunks(width.max(1)).enumerate() {
        for (x, &pixel) in row.iter().enumerate() {
            if pixel != 0 {
                area += 1;
                runs += usize::from(x == 0 || row[x - 1] == 0);
                runs += usize::from(y == 0 || pixels[(y - 1) * width + x] == 0);
            }
        }
    }
    2.0 * area as f32 / runs.max(1) as f32 / glyph.max(1.0)
}

pub(super) fn choose(
    hint: FontHint,
    layout: LayoutHint,
    info: &SourceMeasurement,
    region: &PreparedRegion,
    prior: Option<Face>,
) -> Face {
    if hint == FontHint::Legacy || region.erase.is_none() {
        return Face::Base;
    }
    let vertical = info.direction == Direction::Vertical;
    if !vertical {
        if let Some(face) = prior {
            return face;
        }
    }
    let display = matches!(layout, LayoutHint::Heading | LayoutHint::Strip);
    if info.glyph_size >= 28.0
        && stroke_ratio(&region.core, info.glyph_size) >= if display { 0.26 } else { 0.40 }
    {
        return Face::Bold;
    }
    match hint {
        FontHint::Round | FontHint::Hand if !vertical => Face::Round,
        _ => Face::Base,
    }
}

fn collection(
    factory: &IDWriteFactory,
    path: &Path,
) -> windows::core::Result<IDWriteFontCollection> {
    let wide = path
        .as_os_str()
        .encode_wide()
        .chain([0])
        .collect::<Vec<_>>();
    unsafe {
        let builder = factory.cast::<IDWriteFactory5>()?.CreateFontSetBuilder()?;
        let file = factory.CreateFontFileReference(PCWSTR(wide.as_ptr()), None)?;
        builder.AddFontFile(&file)?;
        let set = builder.CreateFontSet()?;
        factory
            .cast::<IDWriteFactory3>()?
            .CreateFontCollectionFromFontSet(&set)?
            .cast()
    }
}

fn verified(path: &Path, size: u64, expected: &str) -> Option<File> {
    use std::os::windows::fs::OpenOptionsExt;
    let mut file = File::options().read(true).share_mode(1).open(path).ok()?;
    if file.metadata().ok()?.len() != size {
        return None;
    }
    let mut hash = Sha256::new();
    io::copy(&mut file, &mut hash).ok()?;
    (format!("{:x}", hash.finalize()) == expected).then_some(file)
}

pub(super) fn load(
    factory: &IDWriteFactory,
    bundled: &Path,
    directory: Option<&Path>,
    bucket: Bucket,
    face: Face,
) -> Option<Font> {
    let _guard;
    let (path, family, weight) = if face == Face::Round {
        let (file, name, weight) = match bucket {
            Bucket::CjkKo => ("NanumSquareRoundEB.ttf", "NanumSquareRound", 800),
            Bucket::CjkJa | Bucket::General => ("MPLUSRounded1c-Bold.ttf", "Rounded Mplus 1c", 700),
            Bucket::CjkZhHans => (
                "ResourceHanRoundedCN-Bold.ttf",
                "Resource Han Rounded CN",
                700,
            ),
            _ => return None,
        };
        (bundled.join(file), name, weight)
    } else {
        let mut fields = CATALOG
            .lines()
            .map(|line| line.split('|'))
            .find_map(|mut row| {
                (row.next()? == pack(bucket) && row.next()? == "bold").then_some(row)
            })?;
        let family = fields.next()?;
        let size = fields.next()?.parse().ok()?;
        let hash = fields.next()?;
        let file = fields.next()?.rsplit('/').next()?;
        let installed = bundled.join("photo").join(file);
        let path = if let Some(guard) = verified(&installed, size, hash) {
            _guard = guard;
            installed
        } else {
            let cached = directory?.join(file);
            _guard = verified(&cached, size, hash)?;
            cached
        };
        (path, family, 700)
    };
    let collection = collection(factory, &path).ok()?;
    let mut index = 0;
    let mut exists = false.into();
    let name = utf16(family);
    unsafe { collection.FindFamilyName(PCWSTR(name.as_ptr()), &mut index, &mut exists) }.ok()?;
    exists.as_bool().then_some(Font {
        family,
        weight: DWRITE_FONT_WEIGHT(weight),
        collection,
    })
}
