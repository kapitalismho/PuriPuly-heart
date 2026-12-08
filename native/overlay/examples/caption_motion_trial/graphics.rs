use super::{model::Turn, Result};
use puripuly_heart_overlay::{
    basic_scroll::{Geometry, ScrollScene, WIDTH},
    CaptionBlock, CaptionChannel, CaptionPresentation, CaptionRenderer, OpenVrOutputAdapter,
    PresentationBackend, ReadinessCancellation, ReadinessOutcome, RenderedFrame, SpeakerStyle,
};
use serde::Serialize;
use serde_json::{json, Value};
use std::path::Path;
use windows::Win32::Graphics::Direct3D11::*;

#[derive(Default, Clone, Serialize, PartialEq)]
pub struct Counts {
    pub semantic_renders: u32,
    pub readiness_checks: u32,
    pub controlled_publications: u32,
    pub openvr_submits: u32,
    pub bounds_requests: u32,
    pub openvr_bounds_calls: u32,
    pub readbacks: u32,
}

pub struct Gpu {
    pub renderer: CaptionRenderer,
    pub source: ID3D11Texture2D,
    context: ID3D11DeviceContext,
    staging: Option<ID3D11Texture2D>,
    pub geometry: Geometry,
    pub scale: f32,
    pub scroll: bool,
    pub frame: RenderedFrame,
    pub counts: Counts,
    pub allocations: Value,
}

pub fn blocks(turns: &[Turn], g: Geometry) -> Vec<CaptionBlock> {
    let mut blocks: Vec<_> = turns
        .iter()
        .map(|t| {
            CaptionBlock::new(t.id, t.main)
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
                })
        })
        .collect();
    g.place(&mut blocks);
    blocks
}

impl Gpu {
    pub fn new(
        adapter: Option<&OpenVrOutputAdapter>,
        scale: f32,
        scroll: bool,
        offline: bool,
    ) -> Result<Self> {
        let renderer = CaptionRenderer::new_for_scroll_view(adapter)?;
        if renderer.presentation_backend() != PresentationBackend::D3d11Hardware {
            return Err("trial requires D3D11 hardware".into());
        }
        if let Some(w) = renderer.font_initialization_warning() {
            return Err(w.into());
        }
        let geometry = Geometry::new(scale);
        renderer.set_presentation(CaptionPresentation {
            text_scale: scale,
            ..Default::default()
        });
        let frame = renderer.render_empty_frame()?;
        let source = frame.d3d11_texture().ok_or("missing D3D11")?.clone();
        let mut d = D3D11_TEXTURE2D_DESC::default();
        unsafe { source.GetDesc(&mut d) };
        if (d.Width, d.Height) != (WIDTH, geometry.height) {
            return Err("unexpected D2D viewport".into());
        }
        let device = unsafe { source.GetDevice()? };
        let context = unsafe { device.GetImmediateContext()? };
        let staging = if offline {
            let mut staging = None;
            let spec = D3D11_TEXTURE2D_DESC {
                Usage: D3D11_USAGE_STAGING,
                Height: if scroll {
                    geometry.ink_rows()
                } else {
                    geometry.height
                },
                BindFlags: 0,
                CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                MiscFlags: 0,
                ..d
            };
            unsafe { device.CreateTexture2D(&spec, None, Some(&mut staging))? };
            staging
        } else {
            None
        };
        let bytes = |h: u32| u64::from(WIDTH) * u64::from(h) * 4;
        let view = bytes(geometry.height);
        let atlas = if scroll {
            bytes(geometry.atlas_rows())
        } else {
            0
        };
        let source_bytes = if scroll {
            bytes(geometry.ink_rows())
        } else {
            view
        };
        let stage = if staging.is_some() { source_bytes } else { 0 };
        let startup = 4096u64 * 1056 * 4 + view;
        let turns = 2 * bytes(geometry.ink_rows());
        let transient = if scroll && geometry.ink_rows() != geometry.height {
            view
        } else {
            0
        };
        let allocations = json!({"format":"BGRA8 mip 0; owned resource payload, not measured VRAM","physical_view_bytes":view,"producer_view_bytes":source_bytes,"turn_raster_buffers":2,"turn_raster_bytes_each":turns/2,"atlas_buffers":if scroll{2}else{0},"atlas_bytes_each":atlas,"fixed_divider_bytes":0,"offline_readback_bytes":stage,"startup_surface_replacement_bytes":startup,"first_source_overlap_bytes":transient,"retained_cue_bytes":0,"steady_image_bytes":source_bytes+turns+atlas*2+stage,"peak_owned_image_bytes":startup.max(source_bytes+turns+atlas*2+stage+transient),"retained_frame_extra_image_bytes":0,"exclusions":"driver, compositor, D2D vector/font caches and CPU capture allocations; handles alias each stage's actual image"});
        Ok(Self {
            renderer,
            source,
            context,
            staging,
            geometry,
            scale,
            scroll,
            frame,
            counts: Counts::default(),
            allocations,
        })
    }
    pub fn account_retained_cue(&mut self) {
        let bytes = self.allocations["physical_view_bytes"].as_u64().unwrap();
        self.allocations["retained_cue_bytes"] = json!(bytes);
        self.allocations["peak_owned_image_bytes"] =
            json!(self.allocations["peak_owned_image_bytes"].as_u64().unwrap() + bytes);
    }
    pub async fn prepare(
        &mut self,
        blocks: Vec<CaptionBlock>,
        scene: &mut ScrollScene,
        rule: bool,
        stop: &ReadinessCancellation,
    ) -> Result<()> {
        self.renderer.set_presentation(CaptionPresentation {
            text_scale: self.scale,
            speaker_divider: rule,
            ..Default::default()
        });
        let f = if self.scroll {
            self.renderer
                .render_scroll_frame(blocks, scene, self.geometry)?
        } else {
            self.renderer.render_blocks(blocks)?
        };
        self.counts.semantic_renders += 1;
        if f.diagnostics().directwrite_layout_success_count != 1
            || f.diagnostics().heuristic_layout_fallback_count != 0
        {
            return Err("DirectWrite layout was not used".into());
        }
        if f.divider_texture().is_some() && self.allocations["fixed_divider_bytes"] == 0 {
            let extra = u64::from(WIDTH) * u64::from(self.geometry.height) * 4;
            self.allocations["fixed_divider_bytes"] = json!(extra);
            let steady = self.allocations["steady_image_bytes"].as_u64().unwrap() + extra;
            self.allocations["steady_image_bytes"] = json!(steady);
            let first = if self.counts.semantic_renders == 1 {
                self.allocations["first_source_overlap_bytes"]
                    .as_u64()
                    .unwrap()
                    + self.allocations["retained_cue_bytes"].as_u64().unwrap()
            } else {
                0
            };
            self.allocations["peak_owned_image_bytes"] = json!(self.allocations
                ["peak_owned_image_bytes"]
                .as_u64()
                .unwrap()
                .max(steady + first));
        }
        self.counts.readiness_checks += 1;
        match self.renderer.prepare_frame_for_submission(stop).await {
            ReadinessOutcome::Ready if !stop.is_cancelled() => (),
            other => return Err(format!("producer readiness: {other:?}").into()),
        }
        self.source = self
            .renderer
            .scroll_source_texture()
            .ok_or("missing producer texture")?;
        self.frame = f;
        Ok(())
    }
    pub fn layout(&self) -> Value {
        let f = &self.frame;
        json!({"logical_size":[f.layout().surface_width_px,f.layout().surface_height_px],"texture_size":[f.width(),f.height()],"blocks":f.layout().visible_blocks.iter().map(|b|json!({"id":b.id,"logical_top":b.bounds.top_px,"primary_lines":b.primary_lines.iter().map(|l|&l.text).collect::<Vec<_>>(),"secondary_line":b.secondary_line.as_ref().map(|l|&l.text),"truncated_primary":b.truncated_primary,"truncated_secondary":b.truncated_secondary})).collect::<Vec<_>>()})
    }
    pub(super) fn read(&mut self, texture: &ID3D11Texture2D, y: u32) -> Result<Vec<u8>> {
        self.read_rows(texture, y, self.geometry.height)
    }
    pub(super) fn read_rows(
        &mut self,
        texture: &ID3D11Texture2D,
        y: u32,
        h: u32,
    ) -> Result<Vec<u8>> {
        if h == 0 {
            return Ok(Vec::new());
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
        let row = WIDTH as usize * 4;
        let mut bytes = Vec::with_capacity(row * h as usize);
        unsafe {
            self.context
                .CopySubresourceRegion(stage, 0, 0, 0, 0, texture, 0, Some(&region));
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            self.context
                .Map(stage, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
            for i in 0..h as usize {
                bytes.extend_from_slice(std::slice::from_raw_parts(
                    (mapped.pData as *const u8).add(i * mapped.RowPitch as usize),
                    row,
                ));
            }
            self.context.Unmap(stage, 0);
        }
        self.counts.readbacks += 1;
        Ok(bytes)
    }
    pub fn integer_turn_view(&mut self, index: usize, shift: i32) -> Result<Vec<u8>> {
        let (tex, place) = self
            .renderer
            .scroll_turn_texture(index)
            .ok_or("missing retained turn texture")?;
        let pos = place + shift;
        let top = pos.max(0).min(self.geometry.height as i32);
        let bottom =
            (pos + self.geometry.ink_rows() as i32).clamp(top, self.geometry.height as i32);
        let stride = WIDTH as usize * 4;
        let mut image = vec![0; stride * self.geometry.height as usize];
        if bottom > top {
            let rows = self.read_rows(&tex, (top - pos) as u32, (bottom - top) as u32)?;
            image[top as usize * stride..bottom as usize * stride].copy_from_slice(&rows);
        }
        Ok(image)
    }
    pub fn crop(&mut self, scene: &ScrollScene) -> Result<Vec<u8>> {
        self.crop_at(scene.requested_row, scene.shift)
    }
    pub fn crop_at(&mut self, requested_row: f64, shift: f64) -> Result<Vec<u8>> {
        let texture = self
            .frame
            .d3d11_texture()
            .ok_or("missing prepared texture")?
            .clone();
        let row = if self.scroll { requested_row } else { 0. };
        let mut pixels = self.read(&texture, row.floor() as u32 + u32::from(self.scroll))?;
        if !self.scroll {
            return Ok(pixels);
        }
        let (ink_top, ink_bottom) = self.frame.column_ink();
        let source = self.read_rows(&self.source.clone(), 0, (ink_bottom - ink_top) as u32)?;
        let verify = |image: &[u8], shift: i64| -> Result<()> {
            let stride = WIDTH as usize * 4;
            for (y, line) in image.chunks_exact(stride).enumerate() {
                let src = y as i64 - shift - i64::from(ink_top);
                if if (0..(source.len() / stride) as i64).contains(&src) {
                    line != &source[src as usize * stride..(src as usize + 1) * stride]
                } else {
                    line.iter().any(|b| *b != 0)
                } {
                    return Err(format!("GPU crop differs from current clipped producer: y={y}, shift={shift}, requested={row}").into());
                }
            }
            Ok(())
        };
        verify(&pixels, shift.ceil() as i64)?;
        let frac = row.fract();
        if frac > 1e-9 && frac < 1. - 1e-9 {
            let next = self.read(&texture, row.ceil() as u32 + 1)?;
            verify(&next, shift.floor() as i64)?;
            interpolate(&mut pixels, &next, frac);
        }
        Ok(pixels)
    }
    pub fn record_alignment(
        &mut self,
        out: &Path,
        generation: u32,
        old: &ID3D11Texture2D,
        a: puripuly_heart_overlay::basic_scroll::OldCropAlignment,
        report: &mut Value,
    ) -> Result<()> {
        let mut before = self.read(old, 1 + a.before_row.floor() as u32)?;
        let right = self.read(old, 1 + a.before_row.ceil() as u32)?;
        interpolate(&mut before, &right, a.before_row.fract());
        let aligned = self.read(old, 1 + a.aligned_row as u32)?;
        let before_png = format!("alignment-{generation}-before.png");
        let aligned_png = format!("alignment-{generation}-nearest.png");
        save_pixels(&out.join(&before_png), &before, self.geometry.height)?;
        save_pixels(&out.join(&aligned_png), &aligned, self.geometry.height)?;
        report["changed_pixels"] = json!(before
            .chunks_exact(4)
            .zip(aligned.chunks_exact(4))
            .filter(|(x, y)| rgba(x) != rgba(y))
            .count());
        report["before_png"] = json!(before_png);
        report["aligned_png"] = json!(aligned_png);
        Ok(())
    }
    pub fn divider(&mut self) -> Result<Option<Vec<u8>>> {
        self.frame
            .divider_texture()
            .cloned()
            .map(|t| self.read(&t, 0))
            .transpose()
    }
}

fn interpolate(a: &mut [u8], b: &[u8], frac: f64) {
    for (x, y) in a.iter_mut().zip(b) {
        *x = (f64::from(*x) * (1. - frac) + f64::from(*y) * frac).round() as u8;
    }
}

fn rgba(p: &[u8]) -> [u8; 4] {
    let a = u32::from(p[3]);
    let channel = |c: u8| {
        if a == 0 {
            0
        } else {
            ((u32::from(c) * 255 + a / 2) / a).min(255) as u8
        }
    };
    [channel(p[2]), channel(p[1]), channel(p[0]), p[3]]
}

pub fn save_pixels(path: &Path, premul: &[u8], h: u32) -> Result<()> {
    let mut rgba = Vec::with_capacity(premul.len());
    for p in premul.chunks_exact(4) {
        rgba.extend_from_slice(&self::rgba(p));
    }
    image::save_buffer(path, &rgba, WIDTH, h, image::ColorType::Rgba8)?;
    Ok(())
}
