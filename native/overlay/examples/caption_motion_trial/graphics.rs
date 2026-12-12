use super::{model::Turn, Result};
use puripuly_heart_overlay::{
    basic_scroll::{CaptionOutput, Geometry, SCALE, WIDTH},
    CaptionBlock, CaptionChannel, CaptionPresentation, CaptionRenderer, OpenVrOutputAdapter,
    PresentationBackend, ReadinessCancellation, ReadinessOutcome, RenderedFrame, ScrollSource,
    SpeakerStyle,
};
use serde::Serialize;
use serde_json::{json, Value};
use std::{collections::BTreeMap, path::Path};
use windows::{
    core::{IUnknown, Interface},
    Win32::Graphics::Direct3D11::*,
};

pub const STRIDE: usize = WIDTH as usize * 4;
static TRANSPARENT: [u8; STRIDE] = [0; STRIDE];
/// CPU evidence from the ready source, captured before the next generation can overwrite it.
pub struct Column {
    pub generation: u64,
    pub top: i32,
    pub pixels: Vec<u8>,
}
impl Column {
    pub fn row(&self, canonical_y: i32) -> &[u8] {
        let y = canonical_y - self.top;
        if y < 0 || y as usize >= self.pixels.len() / STRIDE {
            return &TRANSPARENT;
        }
        &self.pixels[y as usize * STRIDE..(y as usize + 1) * STRIDE]
    }
}

#[derive(Default, Clone, Serialize, PartialEq, Debug)]
pub struct Counts {
    pub semantic_renders: u32,
    pub readiness_checks: u32,
    pub pose_draws: u32,
    pub pose_readiness_checks: u32,
    pub pose_publications: u32,
    pub controlled_publications: u32,
    pub openvr_submits: u32,
    pub openvr_bounds_calls: u32,
    pub readbacks: u32,
}

pub fn blocks(turns: &[Turn], g: Geometry) -> Vec<CaptionBlock> {
    let mut blocks: Vec<_> = turns
        .iter()
        .map(|t| {
            let block = CaptionBlock::new(t.id, t.main)
                .with_occupant(t.id, 1)
                .with_secondary_text(t.secondary, true)
                .with_primary_language(t.languages[0])
                .with_secondary_language(t.languages[1])
                .with_channel(if t.peer {
                    CaptionChannel::PeerChannel
                } else {
                    CaptionChannel::SelfChannel
                })
                .with_speaker_style(if t.peer {
                    SpeakerStyle::Gold
                } else {
                    SpeakerStyle::Gray
                });
            if let Some(readings) = t.readings {
                block.with_readings(readings.clone())
            } else {
                block
            }
        })
        .collect();
    if let [block] = blocks.as_mut_slice() {
        block.slot_index = turns[0].slot(0);
    }
    g.place(&mut blocks);
    blocks
}

pub struct Gpu {
    pub renderer: CaptionRenderer,
    context: ID3D11DeviceContext,
    staging: Option<ID3D11Texture2D>,
    // CPU-only offline reference rectangle from the first settled, nonoverlapping pair.
    divider_band: Option<([usize; 4], Vec<u8>)>,
    pub geometry: Geometry,
    pub output: CaptionOutput,
    pub scale: f32,
    pub scroll: bool,
    pub counts: Counts,
    pub allocations: Value,
}
impl Gpu {
    pub fn for_trial(
        adapter: Option<&OpenVrOutputAdapter>,
        scale: f32,
        opt: &super::Options,
    ) -> Result<Self> {
        let offline = !opt.live && !opt.measuring();
        let g = Geometry::new(scale);
        let output = opt.output();
        let renderer = if opt.smooth() {
            let renderer = CaptionRenderer::new_for_caption_output(adapter, g, output)?;
            renderer.enable_event_readiness()?;
            renderer
        } else {
            CaptionRenderer::new_for_scroll_view(adapter, g)?
        };
        Self::with_renderer(renderer, g, scale, opt.variant != "off", offline, output)
    }
    pub fn new(
        adapter: Option<&OpenVrOutputAdapter>,
        scale: f32,
        scroll: bool,
        offline: bool,
    ) -> Result<Self> {
        let geometry = Geometry::new(scale);
        let renderer = CaptionRenderer::new_for_scroll_view(adapter, geometry)?;
        Self::with_renderer(renderer, geometry, scale, scroll, offline, CaptionOutput::Half)
    }
    #[cfg(test)]
    pub fn for_guide_diagnostics(scale: f32) -> Result<Self> {
        let geometry = Geometry::new(scale);
        let renderer = CaptionRenderer::new_for_guide_diagnostics(geometry)?;
        Self::with_renderer(renderer, geometry, scale, false, true, CaptionOutput::Half)
    }
    fn with_renderer(
        renderer: CaptionRenderer,
        geometry: Geometry,
        scale: f32,
        scroll: bool,
        offline: bool,
        output: CaptionOutput,
    ) -> Result<Self> {
        if renderer.presentation_backend() != PresentationBackend::D3d11Hardware {
            return Err("trial requires D3D11 hardware".into());
        }
        if let Some(warning) = renderer.font_initialization_warning() {
            return Err(warning.into());
        }
        let first = renderer
            .viewport_images()
            .into_iter()
            .find(|(n, _)| *n == "primary")
            .ok_or("missing initial output")?
            .1;
        let mut d = D3D11_TEXTURE2D_DESC::default();
        unsafe { first.GetDesc(&mut d) };
        if d.Width != WIDTH || d.Height != geometry.height {
            return Err("wrong initial viewport".into());
        }
        let device = unsafe { first.GetDevice()? };
        let context = unsafe { device.GetImmediateContext()? };
        let mut staging = None;
        if offline {
            let spec = D3D11_TEXTURE2D_DESC {
                Usage: D3D11_USAGE_STAGING,
                Height: geometry.ink_rows(),
                BindFlags: 0,
                CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                MiscFlags: 0,
                ..d
            };
            unsafe { device.CreateTexture2D(&spec, None, Some(&mut staging))? };
        }
        let mut gpu = Self {
            renderer,
            context,
            staging,
            divider_band: None,
            geometry,
            output,
            scale,
            scroll,
            counts: Counts::default(),
            allocations: json!({"basis":"unique BGRA8 D3D11 mip-0 descriptors; excludes driver, vector/font caches, compositor and CPU PNGs","snapshots":[],"peak_owned_image_bytes":0}),
        };
        gpu.ledger(None, "initial")?;
        Ok(gpu)
    }
    const OUTPUT_POOL: [&'static str; 2] = ["compact_primary", "compact_alternate"];

    pub fn pool_binding(&self, frame: &RenderedFrame) -> Result<Value> {
        let id = frame
            .d3d11_texture()
            .ok_or("missing published texture")?
            .cast::<IUnknown>()?;
        for (name, image) in self.renderer.viewport_images() {
            if Self::OUTPUT_POOL.contains(&name) && image.cast::<IUnknown>()? == id {
                return Ok(
                    json!({"texture_id":format!("{:x}",id.as_raw() as usize),"output_index":frame.output_index(),"frame_id":frame.pose_serial(),"source_generation":frame.source_generation()}),
                );
            }
        }
        Err("published texture not owned by the viewport output pool".into())
    }
    pub fn ledger(&mut self, front: Option<&RenderedFrame>, stage: &str) -> Result<()> {
        let mut seen = BTreeMap::new();
        let mut rows = Vec::new();
        let pool = Self::OUTPUT_POOL;
        let submitted = self.output.size(self.geometry.height);
        let mut primary_id = None;
        let mut record = |name: &str, t: &ID3D11Texture2D| -> Result<()> {
            let id = t.cast::<IUnknown>()?.as_raw() as usize;
            let mut d = D3D11_TEXTURE2D_DESC::default();
            unsafe { t.GetDesc(&mut d) };
            let bytes = u64::from(d.Width) * u64::from(d.Height) * 4;
            let is_output = pool.contains(&name) || name == "submitted_front";
            if (is_output && [d.Width, d.Height] != submitted)
                || (!is_output && (d.Width != WIDTH || name.starts_with("compact_")))
                || d.MipLevels != 1
                || d.ArraySize != 1
                || d.SampleDesc.Count != 1
            {
                return Err(format!("unexpected viewport image descriptor for {name}").into());
            }
            if name == pool[0] {
                primary_id = Some(id);
            }
            if name == "submitted_front" {
                if primary_id != Some(id) {
                    return Err("submitted texture is not the committed viewport front".into());
                }
            } else if seen.insert(id, bytes).is_some() {
                return Err(format!("aliased viewport image: {name}").into());
            }
            rows.push(json!({"name":name,"id":format!("{id:x}"),"width":d.Width,"height":d.Height,"dxgi_format":d.Format.0,"bytes":bytes}));
            Ok(())
        };
        for (name, texture) in self.renderer.viewport_images() {
            record(name, &texture)?;
        }
        if let Some(f) = front {
            record(
                "submitted_front",
                f.d3d11_texture().ok_or("missing submitted texture")?,
            )?;
        }
        if let Some(t) = &self.staging {
            record("offline_readback", t)?;
        }
        let total: u64 = seen.values().sum();
        let stage_bytes = if self.staging.is_some() {
            u64::from(self.geometry.ink_rows()) * u64::from(WIDTH) * 4
        } else {
            0
        };
        self.allocations["offline_readback_bytes"] = json!(stage_bytes);
        self.allocations["steady_image_bytes"] = json!(total);
        self.allocations["peak_owned_image_bytes"] = json!(self.allocations
            ["peak_owned_image_bytes"]
            .as_u64()
            .unwrap()
            .max(total));
        self.allocations["snapshots"]
            .as_array_mut()
            .unwrap()
            .push(json!({"stage":stage,"images":rows,"unique_image_bytes":total}));
        Ok(())
    }
    pub fn prepare(&mut self, blocks: Vec<CaptionBlock>, rule: bool) -> Result<ScrollSource> {
        self.renderer.set_presentation(CaptionPresentation {
            text_scale: self.scale,
            speaker_divider: rule,
            ..Default::default()
        });
        let source = self.renderer.prepare_scroll_source(blocks, self.geometry)?;
        self.counts.semantic_renders += 1;
        if source.diagnostics().directwrite_layout_success_count != 1
            || source.diagnostics().heuristic_layout_fallback_count != 0
        {
            return Err("expected DirectWrite layout".into());
        }
        Ok(source)
    }
    pub async fn ready(&mut self, semantic: bool, stop: &ReadinessCancellation) -> Result<()> {
        if semantic {
            self.counts.readiness_checks += 1;
        } else {
            self.counts.pose_readiness_checks += 1;
        }
        match self.renderer.prepare_frame_for_submission(stop).await {
            ReadinessOutcome::Ready if !stop.is_cancelled() => Ok(()),
            other => Err(format!("producer readiness: {other:?}").into()),
        }
    }
    pub fn capturing(&self) -> bool {
        self.staging.is_some()
    }
    pub fn pixels(&mut self, frame: &RenderedFrame) -> Result<Vec<u8>> {
        self.read_rows(
            frame.composed_texture().ok_or("missing D3D11 viewport")?,
            0,
            frame.height(),
        )
    }
    pub fn read_rows(&mut self, texture: &ID3D11Texture2D, y: u32, h: u32) -> Result<Vec<u8>> {
        if h == 0 {
            return Ok(vec![]);
        }
        self.read_region(texture, WIDTH, y, h, |mapped, pitch| {
            let mut bytes = Vec::with_capacity(STRIDE * h as usize);
            for row in mapped.chunks(pitch) {
                bytes.extend_from_slice(&row[..STRIDE]);
            }
            Ok(bytes)
        })
    }

    fn read_region<T>(
        &mut self,
        texture: &ID3D11Texture2D,
        width: u32,
        y: u32,
        h: u32,
        inspect: impl FnOnce(&[u8], usize) -> Result<T>,
    ) -> Result<T> {
        let stage = self.staging.as_ref().ok_or("offline capture unavailable")?;
        let region = D3D11_BOX {
            left: 0,
            right: width,
            top: y,
            bottom: y + h,
            front: 0,
            back: 1,
        };
        unsafe {
            self.context
                .CopySubresourceRegion(stage, 0, 0, 0, 0, texture, 0, Some(&region));
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            self.context
                .Map(stage, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
            let pitch = mapped.RowPitch as usize;
            let len = (h as usize - 1) * pitch + width as usize * 4;
            let bytes = std::slice::from_raw_parts(mapped.pData.cast::<u8>(), len);
            let result = inspect(bytes, pitch);
            self.context.Unmap(stage, 0);
            self.counts.readbacks += 1;
            result
        }
    }

    pub fn verify_output(
        &mut self,
        frame: &RenderedFrame,
        composed: &[u8],
        save: Option<&Path>,
    ) -> Result<usize> {
        self.compare_output(frame, composed, save)?.exact()
    }

    pub(super) fn compare_output(
        &mut self,
        frame: &RenderedFrame,
        composed: &[u8],
        save: Option<&Path>,
    ) -> Result<super::compact_oracle::Comparison> {
        let output = frame.d3d11_texture().ok_or("missing submitted texture")?;
        let route = self.output;
        let mut d = D3D11_TEXTURE2D_DESC::default();
        unsafe { output.GetDesc(&mut d) };
        if [d.Width, d.Height] != route.size(frame.height()) {
            return Err("unexpected submitted texture dimensions".into());
        }
        self.read_region(output, d.Width, 0, d.Height, |bytes, pitch| {
            let compared =
                super::compact_oracle::compare(route, composed, frame.height(), bytes, pitch)?;
            if let Some(path) = save {
                save_pixels(path, bytes, d.Width, d.Height, pitch)?;
            }
            Ok(compared)
        })
    }
    pub fn capture_column(&mut self, source: &ScrollSource) -> Result<Column> {
        let (top, bottom) = source.column_ink();
        let rows = i64::from(bottom) - i64::from(top);
        let capacity = i64::from(self.geometry.ink_rows());
        let expected_top = (1..=capacity).contains(&rows).then(|| {
            let origin = 0i64.clamp(i64::from(bottom) - capacity, i64::from(top));
            (i64::from(top) - origin) as u32
        });
        let storage_top = source.column_source_top();
        if storage_top != expected_top || source.canonical_exception() != (rows > capacity) {
            return Err(format!("column registration for [{top},{bottom}) in {capacity} rows: expected {expected_top:?}, got {storage_top:?}, canonical_exception={}", source.canonical_exception()).into());
        }
        let pixels = if let Some(y) = storage_top {
            let texture = self
                .renderer
                .viewport_images()
                .into_iter()
                .find(|(n, _)| *n == "column")
                .ok_or("missing fitting caption column")?
                .1;
            self.read_rows(&texture, y, rows as u32)?
        } else {
            Vec::new()
        };
        Ok(Column {
            generation: source.generation(),
            top,
            pixels,
        })
    }
    pub fn validate(
        &mut self,
        frame: &RenderedFrame,
        column: &Column,
        shift: f64,
        pixels: &[u8],
    ) -> Result<Value> {
        let (mut check, comparison) =
            self.validate_turns(frame, column, [shift; 2], [1.; 2], pixels)?;
        comparison.exact()?;
        check["boundary"] = json!("composed viewport against independent pose and source; submitted texture against CPU premultiplied area filter");
        Ok(check)
    }

    pub fn validate_turns(
        &mut self,
        frame: &RenderedFrame,
        column: &Column,
        shifts: [f64; 2],
        opacity: [f32; 2],
        pixels: &[u8],
    ) -> Result<(Value, super::compact_oracle::Comparison)> {
        let shift = shifts[0];
        if frame.source_generation() != Some(column.generation)
            || pixels.len() != STRIDE * self.geometry.height as usize
        {
            return Err("viewport or source generation does not match prepared evidence".into());
        }
        let stride = WIDTH as usize * 4;
        let ink = pixels.chunks_exact(4).filter(|p| p[3] != 0).count();
        let band = frame.layout().speaker_divider.map(|b| {
            [
                (b.left_px * SCALE).floor() as usize,
                (b.top_px * SCALE).floor() as usize,
                (b.right_px * SCALE).ceil() as usize,
                (b.bottom_px * SCALE).ceil() as usize,
            ]
        });
        let mut divider_core = Value::Null;
        if let Some([x0, y0, x1, y1]) = band {
            let rect = [x0 + 3, y0 + 3, x1 - 3, y1 - 3];
            if x1 - x0 < 980 || y1 - y0 > 12 || y0.abs_diff(frame.height() as usize / 2) > 10 {
                return Err("misplaced divider bounds".into());
            }
            let actual = &pixels[(rect[1] * WIDTH as usize + rect[0]) * 4..][..4];
            if actual != [230, 230, 230, 255]
                || !(rect[1]..rect[3]).all(|y| {
                    pixels[(y * WIDTH as usize + rect[0]) * 4..(y * WIDTH as usize + rect[2]) * 4]
                        .chunks_exact(4)
                        .all(|p| p == actual)
                })
            {
                return Err("fixed divider fill differs in submitted pixels".into());
            }
            divider_core = json!({"rect":rect,"rgba":actual});
        }
        let mut compared = 0;
        let mut max_filter_diff = 0u8;
        if !frame.canonical_exception() {
            let mut cut = f64::INFINITY;
            if let (Some((_, end)), Some((start, _))) = (frame.turn_ink(0), frame.turn_ink(1)) {
                if shifts[0] != shifts[1] || opacity[0] != opacity[1] {
                    let a = f64::from(end) + shifts[0];
                    let b = f64::from(start) + shifts[1];
                    if end >= start || a > b {
                        return Err("independent caption rows overlap".into());
                    }
                    cut = (a + b) * 0.5;
                }
            }
            let rows = |y: usize| {
                let index = usize::from(y as f64 + 0.5 >= cut);
                let offset = shifts[index];
                let row = y as i32 - offset.floor() as i32;
                let line = |r| {
                    if cut.is_finite() {
                        let (a, b) = frame.turn_ink(index).unwrap();
                        if !(a..b).contains(&r) {
                            return &TRANSPARENT[..];
                        }
                    }
                    column.row(r)
                };
                (
                    line(row),
                    line(row - 1),
                    offset - offset.floor(),
                    f64::from(opacity[index]),
                )
            };
            if let Some(r @ [x0, y0, x1, y1]) = band {
                if self.divider_band.is_none() {
                    if shifts != [0.; 2] || opacity != [1.; 2] {
                        return Err("missing settled divider reference".into());
                    }
                    let mut baseline = Vec::with_capacity((x1 - x0) * (y1 - y0) * 4);
                    for y in y0..y1 {
                        if column.row(y as i32)[x0 * 4..x1 * 4].iter().any(|v| *v != 0) {
                            return Err(
                                "initial rule intersects caption ink; cannot isolate fixed divider"
                                    .into(),
                            );
                        }
                        baseline
                            .extend_from_slice(&pixels[y * stride + x0 * 4..y * stride + x1 * 4]);
                    }
                    self.divider_band = Some((r, baseline));
                }
                let (first, baseline) = self.divider_band.as_ref().unwrap();
                if *first != r {
                    return Err("divider moved within viewport".into());
                }
                for y in y0..y1 {
                    let (a, b, frac, gain) = rows(y);
                    for x in x0..x1 {
                        let i = ((y - y0) * (x1 - x0) + x - x0) * 4;
                        let rule = &baseline[i..i + 4];
                        let actual = &pixels[y * stride + x * 4..y * stride + x * 4 + 4];
                        let j = x * 4;
                        if rule[3] == 255 || (a[j + 3] == 0 && (frac == 0. || b[j + 3] == 0)) {
                            if rule != actual {
                                return Err(format!("stationary divider differs at {x},{y}").into());
                            }
                        } else {
                            // At translucent edge pixels new caption ink legitimately shows through.
                            for c in 0..4 {
                                let caption = gain
                                    * (a[j + c] as f64
                                        + (b[j + c] as f64 - a[j + c] as f64) * frac);
                                let expected = (rule[c] as f64
                                    + caption * (1. - rule[3] as f64 / 255.))
                                    .round() as u8;
                                if actual[c].abs_diff(expected) > 2 {
                                    return Err(format!(
                                        "caption/divider layer order differs at {x},{y}"
                                    )
                                    .into());
                                }
                            }
                        }
                    }
                }
            }
            for (y, actual) in pixels.chunks_exact(stride).enumerate() {
                let (a, b, frac, gain) = rows(y);
                let exclude = band.filter(|r| (r[1]..r[3]).contains(&y));
                let ranges = exclude.map_or([0..stride, 0..0], |r| [0..r[0] * 4, r[2] * 4..stride]);
                for range in ranges {
                    compared += range.len();
                    if gain == 1. && (frac == 0. || a[range.clone()] == b[range.clone()]) {
                        if actual[range.clone()] != a[range.clone()] {
                            return Err(format!(
                                "integer column differs at submitted row {y}, shift {shift}"
                            )
                            .into());
                        }
                    } else {
                        for ((&v, &p), &q) in actual[range.clone()]
                            .iter()
                            .zip(&a[range.clone()])
                            .zip(&b[range])
                        {
                            let expect =
                                (gain * (p as f64 + (q as f64 - p as f64) * frac)).round() as u8;
                            let diff = v.abs_diff(expect);
                            max_filter_diff = max_filter_diff.max(diff);
                            if (p == q && (gain == 1. || p == 0) && v != p) || diff > 1 {
                                return Err(format!("column filtering differs at y={y}, pose={shift}: {p}/{q} -> {v} vs {expect}").into());
                            }
                        }
                    }
                }
            }
        }
        let result = self.compare_output(frame, pixels, None)?;
        Ok((
            json!({"boundary":"composed viewport against requested pose and source; submitted texture against CPU premultiplied area filter","output_bytes":pixels.len(),"visible_ink":ink,"fixed_divider_bbox":band,"divider_core":divider_core,"source_compared_bytes":compared,"canonical_compared_bytes":(shifts==[0.;2] && opacity==[1.;2] && band.is_none() && !frame.canonical_exception()).then_some(compared),"max_filter_difference":max_filter_diff,"source_oracle":{"source_generation":column.generation,"frame_id":frame.pose_serial(),"output_index":frame.output_index(),"expected_shift_px":shift,"compared_bytes":compared,"unexplained_channels":0,"compact_compared_bytes":result.bytes,"compact_mismatched_channels":result.differing_channels}}),
            result,
        ))
    }
}

#[cfg(test)]
#[tokio::test]
async fn unpublished_clear_preserves_submitted_ink() -> Result<()> {
    use super::{model::exceptional_turn, reference_tests::plain};
    let g = Geometry::new(1.);
    let stop = ReadinessCancellation::default();
    for output in [CaptionOutput::Half, CaptionOutput::WideMax] {
        let renderer = CaptionRenderer::new_for_caption_output(None, g, output)?;
        let mut gpu = Gpu::with_renderer(renderer, g, 1., true, true, output)?;
        let mut ordinary = Gpu::new(None, 1., false, true)?;
        let turns = [plain("First", false), plain("Second", true)];
        let reference =
            super::reference_tests::canonical(&mut ordinary, blocks(&turns, g), true).await?;
        let src = gpu.prepare(blocks(&turns, g), true)?;
        let front = gpu.renderer.compose_scroll_pose(&src, 0.)?;
        gpu.ready(true, &stop).await?;
        gpu.renderer.commit_scroll_frame(&front);
        let cleared = gpu.prepare(vec![], false)?;
        let pending = gpu.renderer.compose_scroll_pose(&cleared, 0.)?;
        gpu.ready(true, &stop).await?;
        assert_ne!(
            gpu.pool_binding(&front)?["texture_id"],
            gpu.pool_binding(&pending)?["texture_id"]
        );
        let black = vec![0; g.height as usize * STRIDE];
        gpu.verify_output(&pending, &black, None)?;
        gpu.verify_output(&front, &reference, None)
            .map_err(|e| format!("{output:?} front during clear: {e}"))?;
        let tall = [exceptional_turn(), turns[1]];
        let src = gpu.prepare(blocks(&tall, g), false)?;
        assert!(src.canonical_exception());
        let replacement = gpu.renderer.compose_scroll_pose(&src, 0.)?;
        gpu.ready(true, &stop).await?;
        assert!(!gpu.renderer.scroll_frame_is_pending(&pending));
        gpu.verify_output(&front, &reference, None)
            .map_err(|e| format!("{output:?} front during exception: {e}"))?;
        let expected =
            super::reference_tests::canonical(&mut ordinary, blocks(&tall, g), false).await?;
        gpu.verify_output(&replacement, &expected, None)
            .map_err(|e| format!("{output:?} canonical replacement: {e}"))?;
        gpu.renderer.commit_scroll_frame(&replacement);
        gpu.ledger(Some(&replacement), "canonical replacement")?;
    }
    Ok(())
}

pub fn layout(f: &RenderedFrame) -> Value {
    json!({"logical_size":[f.layout().surface_width_px,f.layout().surface_height_px],"viewport_size":[f.width(),f.height()],"blocks":f.layout().visible_blocks.iter().map(block_layout).collect::<Vec<_>>()})
}
pub fn block_layout(b: &puripuly_heart_overlay::VisibleCaptionBlock) -> Value {
    use puripuly_heart_overlay::renderer::LineRole;
    let row = |l: &puripuly_heart_overlay::CaptionLineLayout| {
        let ink = l.visual_bounds;
        let role = match l.role {
            LineRole::Primary | LineRole::PrimaryReading => "primary",
            LineRole::Secondary | LineRole::SecondaryReading => "secondary",
        };
        json!({"text":l.text,"x":l.origin_x,"y":l.origin_y,"width":l.width_px,"font":l.font_size_px,"role":role,"ink_bounds":[ink.left_px,ink.top_px,ink.right_px,ink.bottom_px]})
    };
    json!({"id":b.id,"logical_top":b.bounds.top_px,"logical_bottom":b.bounds.bottom_px,"primary_lines":b.primary_lines.iter().map(|l|&l.text).collect::<Vec<_>>(),"secondary_line":b.secondary_line.as_ref().map(|l|&l.text),"truncated_primary":b.truncated_primary,"truncated_secondary":b.truncated_secondary,"rows":{"primary":b.primary_lines.iter().map(row).collect::<Vec<_>>(),"secondary":b.secondary_line.as_ref().map(row),"guides":b.reading_lines.iter().map(row).collect::<Vec<_>>()}})
}
pub fn save_pixels(path: &Path, premul: &[u8], w: u32, h: u32, pitch: usize) -> Result<()> {
    let width = w as usize * 4;
    let mut rgba = Vec::with_capacity(width * h as usize);
    for p in premul
        .chunks(pitch)
        .flat_map(|row| row[..width].chunks_exact(4))
    {
        let a = u32::from(p[3]);
        let ch = |c: u8| {
            if a == 0 {
                0
            } else {
                ((u32::from(c) * 255 + a / 2) / a).min(255) as u8
            }
        };
        rgba.extend_from_slice(&[ch(p[2]), ch(p[1]), ch(p[0]), p[3]]);
    }
    image::save_buffer(path, &rgba, w, h, image::ColorType::Rgba8)?;
    Ok(())
}
