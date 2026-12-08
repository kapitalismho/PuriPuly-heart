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
    local: (i32, i32),
    anchor: i32,
}

pub(super) struct TurnView {
    pub(super) image: Option<ID2D1Bitmap1>,
    pub(super) ink: (i32, i32),
    pub(super) placement: i32,
}

impl TurnRaster {
    fn at(&self, anchor: i32) -> TurnView {
        TurnView {
            image: Some(self.image.clone()),
            ink: (anchor + self.local.0, anchor + self.local.1),
            placement: anchor - self.anchor,
        }
    }
}
impl WindowsCaptionRenderer {
    pub(super) fn canonical_target(
        &self,
    ) -> Result<(ID2D1Bitmap1, ID3D11Texture2D), CaptionRenderError> {
        let unused = self
            .scroll_turns
            .as_ref()
            .unwrap()
            .iter()
            .find(|t| t.key.is_none())
            .expect("direct turn leaves its raster available");
        let texture = unsafe { unused.image.GetSurface() }
            .and_then(|s| s.cast())
            .map_err(|e| CaptionRenderError::from_windows("canonical_viewport", e))?;
        Ok((unused.image.clone(), texture))
    }
    pub(super) fn diagnostic_turn_texture(&self, index: usize) -> Option<(ID3D11Texture2D, i32)> {
        let block = self.previous_layout.as_ref()?.visible_blocks.get(index)?;
        let key = block.block_cache_key();
        let t = self
            .scroll_turns
            .as_ref()?
            .iter()
            .find(|t| t.key.as_ref() == Some(&key))?;
        let texture = unsafe { t.image.GetSurface() }.ok()?.cast().ok()?;
        Some((
            texture,
            (block.bounds.top_px * SCALE).round() as i32 - t.anchor,
        ))
    }
}

impl WindowsCaptionRenderer {
    pub(super) fn prepare_scroll_turns(
        &mut self,
        policy: &CaptionLayoutPolicy,
        layout: &ResolvedFrameLayout,
        prepared: &PreparedFrameVisuals,
        rows: u32,
    ) -> Result<[Option<TurnView>; 2], CaptionRenderError> {
        let mut views = [None, None];
        if layout.visible_blocks.is_empty() {
            if let Some(turns) = &mut self.scroll_turns {
                for t in turns {
                    t.key = None;
                }
            }
            return Ok(views);
        }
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
                    local: (0, 0),
                    anchor: 0,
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
            let anchor = (block.bounds.top_px * SCALE).round() as i32;
            let slots = self.scroll_turns.as_mut().unwrap();
            if let Some(t) = slots.iter().find(|t| t.key == keys[i]) {
                views[i] = Some(t.at(anchor));
                continue;
            }
            let slot = slots
                .iter()
                .position(|t| t.key.is_none())
                .expect("two visible turn rasters");
            let image = slots[slot].image.clone();
            let bounds = self.turn_image_bounds(block, prepared)?;
            if bounds.1 - bounds.0 > rows as i32 {
                views[i] = Some(TurnView {
                    image: None,
                    ink: (anchor + bounds.0, anchor + bounds.1),
                    placement: anchor,
                });
                continue;
            }
            let raster_anchor = anchor.clamp(-bounds.0, rows as i32 - bounds.1);
            unsafe {
                self.d2d_context.SetTarget(&image);
                self.d2d_context.SetDpi(96. * SCALE, 96. * SCALE);
                self.d2d_context.BeginDraw();
                self.d2d_context.Clear(Some(&D2D1_COLOR_F::default()));
            }
            let draw = self.draw_turn(policy, block, prepared, Some(raster_anchor as f32 / SCALE));
            let finish = unsafe {
                let end = self.d2d_context.EndDraw(None, None);
                self.d2d_context.SetDpi(96., 96.);
                self.d2d_context.SetTarget(&self.target_bitmap);
                end
            };
            draw?;
            finish.map_err(|e| CaptionRenderError::from_windows("scroll_turn", e))?;
            let t = &mut self.scroll_turns.as_mut().unwrap()[slot];
            t.key = keys[i].take();
            t.local = bounds;
            t.anchor = raster_anchor;
            views[i] = Some(t.at(anchor));
        }
        Ok(views)
    }

    fn turn_image_bounds(
        &self,
        block: &ResolvedBlockLayout,
        prepared: &PreparedFrameVisuals,
    ) -> Result<(i32, i32), CaptionRenderError> {
        let mut bounds: Option<(f32, f32)> = None;
        let mut include = |image: &ID2D1CommandList,
                           offset: f32|
         -> Result<(), CaptionRenderError> {
            let r = unsafe { self.d2d_context.GetImageLocalBounds(image) }
                .map_err(|e| CaptionRenderError::from_windows("scroll_ink_bounds", e))?;
            if r.bottom > r.top {
                let top = (offset + r.top * block.render_height_scale) * SCALE;
                let bottom = (offset + r.bottom * block.render_height_scale) * SCALE;
                bounds = Some(bounds.map_or((top, bottom), |(a, b)| (a.min(top), b.max(bottom))));
            }
            Ok(())
        };
        if let Some(image) = self
            .cacheable_block(block)
            .then(|| prepared.blocks.get(&self.block_cache_key(block)))
            .flatten()
        {
            include(image, 0.)?;
        } else {
            for (role, line) in block_lines(block).filter(|(_, line)| !line.text.trim().is_empty())
            {
                let image = self.prepared_line_visual(prepared, block, line, role)?;
                let y = stable_line_origin_y(block, line) * block.render_height_scale
                    + if role == block.main_line_role() {
                        block.main_offset_y_px
                    } else {
                        0.
                    };
                include(&image, y)?;
            }
        }
        Ok(bounds.map_or((0, 0), |(a, b)| (a.floor() as i32 - 1, b.ceil() as i32 + 1)))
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
        let (ink_top, ink_bottom) = frame.ink;
        let mut start =
            1 + (i64::from(scene.origin) + i64::from(ink_top)).rem_euclid(g.period()) - g.period();
        while start < i64::from(rows) {
            let top = (-start).max(0);
            let end = i64::from(ink_bottom - ink_top).min(i64::from(rows) - start);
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
