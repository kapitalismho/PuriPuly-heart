use super::*;
use std::ops::Range;
use windows::Win32::Foundation::E_INVALIDARG;
use windows::Win32::Graphics::DirectWrite::IDWriteFontFace;

pub(super) struct GuideMask {
    pub range: Range<u32>,
    pub covered: u32,
}

pub(super) enum Glyphs {
    Original,
    OmitRun,
    Substitute(Vec<u16>),
}

fn empty_glyph(
    factory: &ID2D1Factory1,
    face: &IDWriteFontFace,
    size: f32,
) -> windows::core::Result<u16> {
    let mut space = 0;
    unsafe {
        face.GetGlyphIndices(&u32::from(' '), 1, &mut space)?;
    }
    let path = unsafe { factory.CreatePathGeometry()? };
    let sink = unsafe { path.Open()? };
    let simplified: ID2D1SimplifiedGeometrySink = sink.cast()?;
    unsafe {
        face.GetGlyphRunOutline(size, &space, None, None, 1, false, false, &simplified)?;
        sink.Close()?;
        if path.GetFigureCount()? != 0 {
            return Err(E_INVALIDARG.into());
        }
    }
    Ok(space)
}

impl GuideMask {
    pub(super) unsafe fn glyphs(
        &mut self,
        factory: &ID2D1Factory1,
        face: &IDWriteFontFace,
        run: &DWRITE_GLYPH_RUN,
        desc: *const DWRITE_GLYPH_RUN_DESCRIPTION,
    ) -> windows::core::Result<Glyphs> {
        let desc = unsafe { desc.as_ref() }.ok_or(E_INVALIDARG)?;
        let end = desc
            .textPosition
            .checked_add(desc.stringLength)
            .ok_or(E_INVALIDARG)?;
        let first = self.range.start.max(desc.textPosition);
        let last = self.range.end.min(end);
        if first >= last {
            return Ok(Glyphs::Original);
        }
        self.covered += last - first;
        if first == desc.textPosition && last == end {
            return Ok(Glyphs::OmitRun);
        }
        if desc.clusterMap.is_null()
            || run.glyphIndices.is_null()
            || run.glyphAdvances.is_null()
            || run.glyphCount == 0
        {
            return Err(E_INVALIDARG.into());
        }
        let map =
            unsafe { std::slice::from_raw_parts(desc.clusterMap, desc.stringLength as usize) };
        let selected = (first - desc.textPosition) as usize..(last - desc.textPosition) as usize;
        let mut starts = vec![None; run.glyphCount as usize];
        for (i, &cluster) in map.iter().enumerate() {
            let entry = starts.get_mut(usize::from(cluster)).ok_or(E_INVALIDARG)?;
            let remove = selected.contains(&i);
            if entry.replace(remove).is_some_and(|other| other != remove) {
                return Err(E_INVALIDARG.into());
            }
        }
        if starts[0].is_none() {
            return Err(E_INVALIDARG.into());
        }
        let space = empty_glyph(factory, face, run.fontEmSize)?;
        let mut glyphs =
            unsafe { std::slice::from_raw_parts(run.glyphIndices, run.glyphCount as usize) }
                .to_vec();
        let mut remove = false;
        for (glyph, start) in glyphs.iter_mut().zip(starts) {
            if let Some(value) = start {
                remove = value;
            }
            if remove {
                *glyph = space;
            }
        }
        Ok(Glyphs::Substitute(glyphs))
    }
}
