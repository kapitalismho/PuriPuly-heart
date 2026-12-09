use super::{model::Turn, Result};
use puripuly_heart_overlay::{
    basic_scroll::{Geometry, SCALE, WIDTH},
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
    pub scale: f32,
    pub scroll: bool,
    pub counts: Counts,
    pub allocations: Value,
}
impl Gpu {
    pub fn new(
        adapter: Option<&OpenVrOutputAdapter>,
        scale: f32,
        scroll: bool,
        offline: bool,
    ) -> Result<Self> {
        let geometry = Geometry::new(scale);
        let renderer = CaptionRenderer::new_for_scroll_view(adapter, geometry)?;
        Self::with_renderer(renderer, geometry, scale, scroll, offline)
    }
    #[cfg(test)]
    pub fn for_guide_diagnostics(scale: f32) -> Result<Self> {
        let geometry = Geometry::new(scale);
        let renderer = CaptionRenderer::new_for_guide_diagnostics(geometry)?;
        Self::with_renderer(renderer, geometry, scale, false, true)
    }
    fn with_renderer(
        renderer: CaptionRenderer,
        geometry: Geometry,
        scale: f32,
        scroll: bool,
        offline: bool,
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
        if (d.Width, d.Height) != (WIDTH, geometry.height) {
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
            scale,
            scroll,
            counts: Counts::default(),
            allocations: json!({"basis":"unique BGRA8 D3D11 mip-0 descriptors; excludes driver, vector/font caches, compositor and CPU PNGs","snapshots":[],"peak_owned_image_bytes":0}),
        };
        gpu.ledger(None, "initial")?;
        Ok(gpu)
    }
    pub fn pool_binding(&self, frame: &RenderedFrame) -> Result<Value> {
        let id = frame
            .d3d11_texture()
            .ok_or("missing published texture")?
            .cast::<IUnknown>()?;
        for (name, image) in self.renderer.viewport_images() {
            if matches!(name, "primary" | "alternate") && image.cast::<IUnknown>()? == id {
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
        let mut record = |name: &str, t: &ID3D11Texture2D| -> Result<()> {
            let id = t.cast::<IUnknown>()?.as_raw() as usize;
            let mut d = D3D11_TEXTURE2D_DESC::default();
            unsafe { t.GetDesc(&mut d) };
            let bytes = u64::from(d.Width) * u64::from(d.Height) * 4;
            if d.Width != WIDTH || d.MipLevels != 1 || d.ArraySize != 1 || d.SampleDesc.Count != 1 {
                return Err("unexpected viewport image descriptor".into());
            }
            seen.insert(id, bytes);
            rows.push(json!({"name":name,"id":format!("{id:x}"),"width":d.Width,"height":d.Height,"dxgi_format":d.Format.0,"bytes":bytes}));
            Ok(())
        };
        for (name, texture) in self.renderer.viewport_images() {
            record(name, &texture)?;
        }
        if let Some(f) = front {
            record("submitted_front", f.d3d11_texture().unwrap())?;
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
            frame.d3d11_texture().ok_or("missing D3D11 viewport")?,
            0,
            frame.height(),
        )
    }
    pub fn read_rows(&mut self, texture: &ID3D11Texture2D, y: u32, h: u32) -> Result<Vec<u8>> {
        if h == 0 {
            return Ok(vec![]);
        }
        let stage = self.staging.as_ref().ok_or("offline capture unavailable")?;
        let region = D3D11_BOX {
            left: 0,
            right: WIDTH,
            top: y,
            bottom: y + h,
            front: 0,
            back: 1,
        };
        let stride = WIDTH as usize * 4;
        let mut bytes = Vec::with_capacity(stride * h as usize);
        unsafe {
            self.context
                .CopySubresourceRegion(stage, 0, 0, 0, 0, texture, 0, Some(&region));
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            self.context
                .Map(stage, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
            for i in 0..h as usize {
                bytes.extend_from_slice(std::slice::from_raw_parts(
                    (mapped.pData as *const u8).add(i * mapped.RowPitch as usize),
                    stride,
                ));
            }
            self.context.Unmap(stage, 0);
        }
        self.counts.readbacks += 1;
        Ok(bytes)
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
            let top = column.top;
            let line = |row: i32| column.row(row + top);
            let phase = shift.floor() as i32;
            // D3D11 linear filtering uses at least eight subtexel bits. Integer placements
            // compare without tolerance; fractional weights may round by half a subtexel.
            let frac = shift - phase as f64;
            if let Some(r @ [x0, y0, x1, y1]) = band {
                if self.divider_band.is_none() {
                    if shift != 0. {
                        return Err("missing settled divider reference".into());
                    }
                    let mut baseline = Vec::with_capacity((x1 - x0) * (y1 - y0) * 4);
                    for y in y0..y1 {
                        if line(y as i32 - top)[x0 * 4..x1 * 4].iter().any(|v| *v != 0) {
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
                    let row = y as i32 - top - phase;
                    let a = line(row);
                    let b = line(row - 1);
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
                                let caption =
                                    a[j + c] as f64 + (b[j + c] as f64 - a[j + c] as f64) * frac;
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
                let row = y as i32 - top - phase;
                let a = line(row);
                let b = line(row - 1);
                let exclude = band.filter(|r| (r[1]..r[3]).contains(&y));
                let ranges = exclude.map_or([0..stride, 0..0], |r| [0..r[0] * 4, r[2] * 4..stride]);
                for range in ranges {
                    compared += range.len();
                    if frac == 0. || a[range.clone()] == b[range.clone()] {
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
                            let expect = (p as f64 + (q as f64 - p as f64) * frac).round() as u8;
                            let diff = v.abs_diff(expect);
                            max_filter_diff = max_filter_diff.max(diff);
                            if (p == q && v != p) || diff > 1 {
                                return Err(format!("column filtering differs at y={y}, pose={shift}: {p}/{q} -> {v} vs {expect}").into());
                            }
                        }
                    }
                }
            }
        }
        Ok(
            json!({"boundary":"actual submitted D3D11 viewport against independently requested pose and captured source","output_bytes":pixels.len(),"visible_ink":ink,"fixed_divider_bbox":band,"divider_core":divider_core,"source_compared_bytes":compared,"canonical_compared_bytes":(shift==0. && band.is_none() && !frame.canonical_exception()).then_some(compared),"max_filter_difference":max_filter_diff,"source_oracle":{"source_generation":column.generation,"frame_id":frame.pose_serial(),"output_index":frame.output_index(),"expected_shift_px":shift,"compared_bytes":compared,"unexplained_channels":0}}),
        )
    }
}

pub fn layout(f: &RenderedFrame) -> Value {
    json!({"logical_size":[f.layout().surface_width_px,f.layout().surface_height_px],"texture_size":[f.width(),f.height()],"blocks":f.layout().visible_blocks.iter().map(block_layout).collect::<Vec<_>>()})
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
pub fn save_pixels(path: &Path, premul: &[u8], h: u32) -> Result<()> {
    let mut rgba = Vec::with_capacity(premul.len());
    for p in premul.chunks_exact(4) {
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
    image::save_buffer(path, &rgba, WIDTH, h, image::ColorType::Rgba8)?;
    Ok(())
}
