use super::*;

type Image = (ID3D11Texture2D, ID2D1Bitmap1);

#[derive(Default)]
pub(super) struct Viewport {
    direct_back_ready: bool,
    column: Option<Image>,
    alternate: Option<Image>,
    geometry: Option<Geometry>,
    submitted: bool,
}

pub(super) fn axis_limit(device: &ID3D11Device) -> u32 {
    if unsafe { device.GetFeatureLevel() }.0 >= D3D_FEATURE_LEVEL_11_0.0 {
        16384
    } else {
        8192
    }
}

impl WindowsCaptionRenderer {
    fn viewport_image(&self, rows: u32, sampleable: bool) -> Result<Image, CaptionRenderError> {
        let texture = create_target_texture(&self._d3d_device, WIDTH, rows)?;
        let bitmap = create_target_bitmap(&self.d2d_context, &texture, sampleable)?;
        Ok((texture, bitmap))
    }

    pub(super) fn viewport_images(&self) -> Vec<(&'static str, ID3D11Texture2D)> {
        let mut images = vec![("primary", self.texture.clone())];
        if let Some((texture, _)) = &self.viewport.alternate {
            images.push(("alternate", texture.clone()));
        }
        if let Some((texture, _)) = &self.viewport.column {
            images.push(("column", texture.clone()));
        }
        images
    }

    #[cfg(test)]
    pub(super) fn bound_images(
        &self,
    ) -> windows::core::Result<Vec<(&'static str, ID3D11Texture2D)>> {
        let texture =
            |bitmap: &ID2D1Bitmap1| unsafe { bitmap.GetSurface()?.cast::<ID3D11Texture2D>() };
        let selected: ID2D1Bitmap1 = unsafe { self.d2d_context.GetTarget()? }.cast()?;
        let mut images = vec![
            ("context_target", texture(&selected)?),
            ("primary_bitmap", texture(&self.target_bitmap)?),
        ];
        if let Some((_, bitmap)) = &self.viewport.alternate {
            images.push(("alternate_bitmap", texture(bitmap)?));
        }
        if let Some((_, bitmap)) = &self.viewport.column {
            images.push(("column_bitmap", texture(bitmap)?));
        }
        Ok(images)
    }

    pub(super) fn prepare_viewport(&mut self, g: Geometry) -> Result<(), CaptionRenderError> {
        if self.viewport.geometry != Some(g) {
            g.check_viewport_extent(axis_limit(&self._d3d_device))?;
            self.viewport.alternate = None;
            self.viewport.column = None;
            if !self.viewport.submitted {
                self.ensure_surface_size(WIDTH, g.height)?;
            }
            self.viewport.geometry = Some(g);
        }
        self.ensure_viewport_back(g)
    }

    fn ensure_viewport_back(&mut self, g: Geometry) -> Result<(), CaptionRenderError> {
        if self.viewport.submitted && self.viewport.alternate.is_none() {
            self.viewport.alternate = Some(self.viewport_image(g.height, false)?);
        }
        Ok(())
    }

    fn back(&self) -> (&ID3D11Texture2D, &ID2D1Bitmap1) {
        match &self.viewport.alternate {
            Some((t, b)) => (t, b),
            None => (&self.texture, &self.target_bitmap),
        }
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
                let slide = block.main_offset_y_px;
                let y = line.local_origin.1 * block.render_height_scale
                    + if slide != 0. && block.moves_with_main(role) {
                        slide
                    } else {
                        0.
                    };
                include(&image, y)?;
            }
        }
        Ok(bounds.map_or((0, 0), |(a, b)| (a.floor() as i32 - 1, b.ceil() as i32 + 1)))
    }

    pub(super) fn prepare_column(
        &mut self,
        policy: &CaptionLayoutPolicy,
        presentation: &CaptionPresentation,
        layout: ResolvedFrameLayout,
        prepared: PreparedFrameVisuals,
        mut diagnostics: RenderDiagnostics,
        g: Geometry,
    ) -> Result<RenderedFrame, CaptionRenderError> {
        let mut turns = [None, None];
        for (slot, block) in turns.iter_mut().zip(&layout.visible_blocks) {
            let (top, bottom) = self.turn_image_bounds(block, &prepared)?;
            let anchor = (block.bounds.top_px * SCALE).round() as i32;
            *slot = Some((anchor + top, anchor + bottom));
        }
        let ink = turns
            .iter()
            .flatten()
            .copied()
            .reduce(|(a, b), (c, d)| (a.min(c), b.max(d)))
            .unwrap_or((0, 0));
        let required = ink.1 - ink.0;
        let capacity = g.ink_rows() as i32;
        let exception = required > capacity;
        self.viewport.direct_back_ready = exception;
        let visible = resolved_layout_has_drawable_text(&layout);
        let column_source_top = (visible && required > 0 && !exception)
            .then(|| ink.0.clamp(0, capacity - required) as u32);
        let origin = column_source_top.map_or(0, |row| ink.0 - row as i32);
        if visible {
            if !exception && self.viewport.column.is_none() {
                self.viewport.column = Some(self.viewport_image(g.ink_rows(), true)?);
            }
            let image = if exception {
                self.back().1
            } else {
                &self.viewport.column.as_ref().unwrap().1
            };
            let dc = &self.d2d_context;
            unsafe {
                dc.SetTarget(image);
                dc.SetDpi(96. * SCALE, 96. * SCALE);
                dc.BeginDraw();
                dc.Clear(Some(&D2D1_COLOR_F {
                    a: effective_background_alpha(visible, presentation),
                    ..Default::default()
                }));
            }
            let draw = layout.visible_blocks.iter().try_for_each(|block| {
                let top = (origin != 0).then(|| block.bounds.top_px - origin as f32 / SCALE);
                self.draw_turn(policy, block, &prepared, top)
            });
            if exception {
                if let Some(band) = layout.speaker_divider {
                    self.draw_speaker_divider(band);
                }
            }
            let finish = unsafe {
                let e = dc.EndDraw(None, None);
                dc.SetDpi(96., 96.);
                dc.SetTarget(&self.target_bitmap);
                e
            };
            draw?;
            finish.map_err(|e| CaptionRenderError::from_windows("scroll_column", e))?;
        }
        self.record_cache_sizes(&mut diagnostics);
        Ok(RenderedFrame {
            texture: TextureHandle::D3D11(self.back().0.clone()),
            output: None,
            shift: 0.,
            data: FrameData::Direct(FrameInfo {
                width: WIDTH,
                height: g.height,
                fully_transparent: !visible,
                layout: layout.into(),
                diagnostics,
                required_ink_rows: required,
                canonical_exception: exception,
                ink,
                column_source_top,
                turn_ink: turns,
                debug_overlay: None,
            }),
        })
    }

    pub(super) fn compose_pose(
        &mut self,
        source: &ScrollSource,
        shift: f64,
    ) -> Result<ID3D11Texture2D, CaptionRenderError> {
        if source.canonical_exception() && (!self.viewport.direct_back_ready || shift != 0.) {
            return Err(CaptionRenderError::Draw(
                "direct canonical viewport requires fresh semantic preparation".into(),
            ));
        }
        let g = self.viewport.geometry.expect("prepared viewport geometry");
        self.ensure_viewport_back(g)?;
        let (texture, target) = self.back();
        if !source.canonical_exception() {
            let dc = &self.d2d_context;
            unsafe {
                dc.SetTarget(target);
                dc.SetDpi(96., 96.);
                dc.BeginDraw();
                dc.Clear(Some(&D2D1_COLOR_F::default()));
                if let Some(source_top) = source.column_source_top() {
                    let (top, bottom) = source.column_ink();
                    let y = top as f64 + shift;
                    if y < g.height as f64 && bottom as f64 + shift > 0. {
                        let height = (bottom - top) as f32;
                        let dst = D2D_RECT_F {
                            left: 0.,
                            top: y as f32,
                            right: WIDTH as f32,
                            bottom: (y + f64::from(height)) as f32,
                        };
                        let src = D2D_RECT_F {
                            left: 0.,
                            top: source_top as f32,
                            right: WIDTH as f32,
                            bottom: source_top as f32 + height,
                        };
                        dc.DrawBitmap(
                            &self.viewport.column.as_ref().unwrap().1,
                            Some(&dst),
                            1.,
                            D2D1_INTERPOLATION_MODE_LINEAR,
                            Some(&src),
                            None,
                        );
                    }
                }
                if let Some(band) = source.layout().speaker_divider {
                    dc.SetDpi(96. * SCALE, 96. * SCALE);
                    self.draw_speaker_divider(band);
                }
                let end = dc.EndDraw(None, None);
                dc.SetDpi(96., 96.);
                dc.SetTarget(&self.target_bitmap);
                end.map_err(|e| CaptionRenderError::from_windows("scroll_pose", e))?;
            }
        } else {
            debug_assert_eq!(shift, 0.);
        }
        Ok(texture.clone())
    }

    pub(super) fn commit_pose(&mut self, frame: &RenderedFrame) {
        if let Some((mut texture, mut image)) = self.viewport.alternate.take() {
            std::mem::swap(&mut texture, &mut self.texture);
            std::mem::swap(&mut image, &mut self.target_bitmap);
            unsafe {
                self.d2d_context.SetTarget(&self.target_bitmap);
            }
            if self.surface_height_px == frame.height() {
                self.viewport.alternate = Some((texture, image));
            }
        }
        self.surface_width_px = frame.width();
        self.surface_height_px = frame.height();
        self.viewport.submitted = true;
        self.viewport.direct_back_ready = false;
    }
}
