use super::*;
use crate::basic_scroll::WIDTH;
use windows::Win32::Graphics::Direct3D11::{ID3D11RenderTargetView, D3D11_BOX};

struct Buffer {
    texture: ID3D11Texture2D,
    clear: ID3D11RenderTargetView,
}

pub(super) struct Atlas {
    buffers: [Buffer; 2],
    rows: u32,
    divider: Option<(u32, SpeakerDividerBand, ID3D11Texture2D)>,
}

pub(super) struct TurnRaster {
    image: ID2D1Bitmap1,
    key: Option<BlockCacheKey>,
}

impl WindowsCaptionRenderer {
    pub(super) fn prepare_scroll_turns(
        &mut self,
        policy: &CaptionLayoutPolicy,
        layout: &ResolvedFrameLayout,
        prepared: &PreparedFrameVisuals,
        scale: f32,
    ) -> Result<[Option<ID2D1Bitmap1>; 2], CaptionRenderError> {
        let mut views = [None, None];
        if layout.visible_blocks.is_empty() {
            if let Some(turns) = &mut self.scroll_turns {
                for t in turns {
                    t.key = None;
                }
            }
            return Ok(views);
        }
        let rows = Geometry::new(scale).turn_rows;
        if self
            .scroll_turns
            .as_ref()
            .is_none_or(|p| unsafe { p[0].image.GetPixelSize().height } != rows)
        {
            self.scroll_turns = None;
            let make = || -> Result<TurnRaster, CaptionRenderError> {
                let texture = create_target_texture(&self._d3d_device, WIDTH, rows)?;
                Ok(TurnRaster {
                    image: create_target_bitmap(&self.d2d_context, &texture, true)?,
                    key: None,
                })
            };
            self.scroll_turns = Some([make()?, make()?]);
        }
        let mut keys: [Option<BlockCacheKey>; 2] =
            std::array::from_fn(|i| layout.visible_blocks.get(i).map(|b| b.block_cache_key()));
        let turns = self.scroll_turns.as_mut().unwrap();
        for t in turns {
            if !keys.contains(&t.key) {
                t.key = None;
            }
        }
        for (i, block) in layout.visible_blocks.iter().enumerate() {
            let slots = self.scroll_turns.as_mut().unwrap();
            if let Some(t) = slots.iter().find(|t| t.key == keys[i]) {
                views[i] = Some(t.image.clone());
                continue;
            }
            let slot = slots
                .iter()
                .position(|t| t.key.is_none())
                .expect("two visible turn rasters");
            let image = slots[slot].image.clone();
            unsafe {
                self.d2d_context.SetTarget(&image);
                self.d2d_context.SetDpi(96. * SCALE, 96. * SCALE);
                self.d2d_context.BeginDraw();
                self.d2d_context.Clear(Some(&D2D1_COLOR_F::default()));
            }
            let draw = self.draw_turn(policy, block, prepared, Some(16. / SCALE));
            let finish = unsafe {
                let end = self.d2d_context.EndDraw(None, None);
                self.d2d_context.SetDpi(96., 96.);
                self.d2d_context.SetTarget(&self.target_bitmap);
                end
            };
            draw?;
            finish.map_err(|e| CaptionRenderError::from_windows("scroll_turn", e))?;
            self.scroll_turns.as_mut().unwrap()[slot].key = keys[i].take();
            views[i] = Some(image);
        }
        Ok(views)
    }

    pub(super) fn prepare_scroll_atlas(
        &mut self,
        frame: &mut RenderedFrame,
        scene: &ScrollScene,
        g: Geometry,
        band: Option<SpeakerDividerBand>,
    ) -> Result<(), CaptionRenderError> {
        if frame.width != WIDTH || frame.height != g.height {
            return Err(CaptionRenderError::Draw(
                "scroll raster does not match viewport".into(),
            ));
        }
        let rows = g.atlas_rows();
        if self.scroll_atlas.as_ref().is_none_or(|a| a.rows != rows) {
            self.scroll_atlas = None;
            let make = || -> Result<Buffer, CaptionRenderError> {
                let texture = create_target_texture(&self._d3d_device, WIDTH, rows)?;
                let mut rtv = None;
                unsafe {
                    self._d3d_device
                        .CreateRenderTargetView(&texture, None, Some(&mut rtv))
                }
                .map_err(|e| CaptionRenderError::from_windows("scroll_target", e))?;
                Ok(Buffer {
                    texture,
                    clear: rtv
                        .ok_or_else(|| CaptionRenderError::Draw("missing atlas view".into()))?,
                })
            };
            self.scroll_atlas = Some(Atlas {
                buffers: [make()?, make()?],
                rows,
                divider: None,
            });
        }
        if let Some(band) = band {
            if !self
                .scroll_atlas
                .as_ref()
                .unwrap()
                .divider
                .as_ref()
                .is_some_and(|(h, b, _)| *h == g.height && *b == band)
            {
                let texture = create_target_texture(&self._d3d_device, WIDTH, g.height)?;
                let bitmap = create_target_bitmap(&self.d2d_context, &texture, false)?;
                unsafe {
                    self.d2d_context.SetTarget(&bitmap);
                    self.d2d_context.SetDpi(96. * SCALE, 96. * SCALE);
                    self.d2d_context.BeginDraw();
                    self.d2d_context.Clear(Some(&D2D1_COLOR_F::default()));
                    self.draw_speaker_divider(band);
                    let finish = self.d2d_context.EndDraw(None, None);
                    self.d2d_context.SetDpi(96., 96.);
                    self.d2d_context.SetTarget(&self.target_bitmap);
                    finish.map_err(|e| CaptionRenderError::from_windows("scroll_divider", e))?;
                }
                self.scroll_atlas.as_mut().unwrap().divider = Some((g.height, band, texture));
            }
            frame.scroll_divider = self
                .scroll_atlas
                .as_ref()
                .unwrap()
                .divider
                .as_ref()
                .map(|(_, _, t)| t.clone());
        }
        let target = &self.scroll_atlas.as_ref().unwrap().buffers[scene.buffer];
        unsafe {
            self.d3d_context
                .ClearRenderTargetView(&target.clear, &[0.; 4]);
        }
        let mut start = i64::from(scene.origin) - g.period();
        while start < i64::from(rows) {
            let top = (-start).max(0);
            let end = i64::from(g.height).min(i64::from(rows) - start);
            if end > top {
                let region = D3D11_BOX {
                    left: 0,
                    right: WIDTH,
                    top: top as u32,
                    bottom: end as u32,
                    front: 0,
                    back: 1,
                };
                unsafe {
                    self.d3d_context.CopySubresourceRegion(
                        &target.texture,
                        0,
                        0,
                        (start + top) as u32,
                        0,
                        &self.texture,
                        0,
                        Some(&region),
                    );
                }
            }
            start += g.period();
        }
        frame.texture = TextureHandle::D3D11(target.texture.clone());
        frame.height = rows;
        Ok(())
    }
}
