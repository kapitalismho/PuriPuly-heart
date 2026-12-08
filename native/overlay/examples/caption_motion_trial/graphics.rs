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
        let stage = if staging.is_some() { view } else { 0 };
        let startup = 4096u64 * 1056 * 4 + view;
        let turns = 2 * bytes(geometry.turn_rows);
        let allocations = json!({"format":"BGRA8 mip 0; image payload, not measured VRAM","producer_view_bytes":view,"turn_raster_buffers":2,"turn_raster_bytes_each":turns/2,"atlas_buffers":if scroll{2}else{0},"atlas_bytes_each":atlas,"fixed_divider_bytes":0,"offline_readback_bytes":stage,"startup_surface_replacement_bytes":startup,"peak_owned_image_bytes":startup.max(view+turns+atlas*2+stage),"retained_frame_extra_image_bytes":0,"exclusions":"driver, compositor, D2D vector/font caches and CPU capture allocations"});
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
    pub async fn prepare(
        &mut self,
        blocks: Vec<CaptionBlock>,
        scene: &ScrollScene,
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
            let extra = self.allocations["producer_view_bytes"].as_u64().unwrap();
            self.allocations["fixed_divider_bytes"] = json!(extra);
            self.allocations["peak_owned_image_bytes"] = json!(
                2 * extra
                    + self.allocations["turn_raster_bytes_each"].as_u64().unwrap() * 2
                    + self.allocations["atlas_bytes_each"].as_u64().unwrap() * 2
                    + self.allocations["offline_readback_bytes"].as_u64().unwrap()
            );
        }
        self.counts.readiness_checks += 1;
        match self.renderer.prepare_frame_for_submission(stop).await {
            ReadinessOutcome::Ready if !stop.is_cancelled() => (),
            other => return Err(format!("producer readiness: {other:?}").into()),
        }
        self.frame = f;
        Ok(())
    }
    pub fn layout(&self) -> Value {
        let f = &self.frame;
        json!({"logical_size":[f.layout().surface_width_px,f.layout().surface_height_px],"texture_size":[f.width(),f.height()],"blocks":f.layout().visible_blocks.iter().map(|b|json!({"id":b.id,"logical_top":b.bounds.top_px,"primary_lines":b.primary_lines.iter().map(|l|&l.text).collect::<Vec<_>>(),"secondary_line":b.secondary_line.as_ref().map(|l|&l.text),"truncated_primary":b.truncated_primary,"truncated_secondary":b.truncated_secondary})).collect::<Vec<_>>()})
    }
    pub(super) fn read(&mut self, texture: &ID3D11Texture2D, y: u32) -> Result<Vec<u8>> {
        let h = self.geometry.height;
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
    pub fn crop(&mut self, scene: &ScrollScene) -> Result<Vec<u8>> {
        let texture = self
            .frame
            .d3d11_texture()
            .ok_or("missing prepared texture")?
            .clone();
        let row = if self.scroll { scene.requested_row } else { 0. };
        let mut pixels = self.read(&texture, row.floor() as u32)?;
        if !self.scroll {
            return Ok(pixels);
        }
        let source = self.read(&self.source.clone(), 0)?;
        let verify = |image: &[u8], shift: i64| -> Result<()> {
            let stride = WIDTH as usize * 4;
            for (y, line) in image.chunks_exact(stride).enumerate() {
                let src = y as i64 - shift;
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
        verify(&pixels, scene.shift.ceil() as i64)?;
        let frac = row.fract();
        if frac > 1e-9 && frac < 1. - 1e-9 {
            let next = self.read(&texture, row.ceil() as u32)?;
            verify(&next, scene.shift.floor() as i64)?;
            for (p, b) in pixels.iter_mut().zip(next) {
                *p = (f64::from(*p) * (1. - frac) + f64::from(b) * frac).round() as u8;
            }
        }
        Ok(pixels)
    }
    pub fn divider(&mut self) -> Result<Option<Vec<u8>>> {
        self.frame
            .divider_texture()
            .cloned()
            .map(|t| self.read(&t, 0))
            .transpose()
    }
}

pub fn save_pixels(path: &Path, premul: &[u8], h: u32) -> Result<()> {
    let mut rgba = Vec::with_capacity(premul.len());
    for p in premul.chunks_exact(4) {
        let a = p[3] as u32;
        let channel = |c: u8| {
            if a == 0 {
                0
            } else {
                ((c as u32 * 255 + a / 2) / a).min(255) as u8
            }
        };
        rgba.extend_from_slice(&[channel(p[2]), channel(p[1]), channel(p[0]), p[3]]);
    }
    image::save_buffer(path, &rgba, WIDTH, h, image::ColorType::Rgba8)?;
    Ok(())
}
