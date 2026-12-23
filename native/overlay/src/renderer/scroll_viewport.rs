use super::compact_output::{CompactPass, CompactTarget};
use super::*;

type Image = (ID3D11Texture2D, ID2D1Bitmap1);

#[derive(Default)]
enum Mode {
    #[default]
    Independent,
    Caption {
        output: CaptionOutput,
        horizontal_ink: [(f32, f32); 2],
    },
}

impl Viewport {
    pub(super) fn caption(geometry: Geometry, output: CaptionOutput) -> Self {
        Self {
            geometry: Some(geometry),
            mode: Mode::Caption {
                output,
                horizontal_ink: [(0., WIDTH as f32); 2],
            },
            ..Default::default()
        }
    }

    pub(super) fn is_caption(&self) -> bool {
        matches!(self.mode, Mode::Caption { .. })
    }

    fn output(&self) -> CaptionOutput {
        match self.mode {
            Mode::Independent => CaptionOutput::Half,
            Mode::Caption { output, .. } => output,
        }
    }

    fn discard_mismatched_back(&mut self, rows: u32) {
        let size = self.output().size(rows);
        let back = if self.submitted {
            &mut self.alternate_output
        } else {
            &mut self.primary_output
        };
        if back.as_ref().is_some_and(|target| target.size() != size) {
            *back = None;
        }
    }
}

#[derive(Default)]
pub(super) struct Viewport {
    mode: Mode,
    direct_back_ready: bool,
    column: Option<Image>,
    alternate: Option<Image>,
    filters: [Option<CompactPass>; 2],
    primary_output: Option<CompactTarget>,
    alternate_output: Option<CompactTarget>,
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

fn near_sampler_tie(shift: f64, g: Geometry) -> bool {
    let rounding_bound = 2. * f64::from(f32::EPSILON) * f64::from(g.ink_rows().max(g.height));
    let phase = (shift * 256.).rem_euclid(1.);
    (phase - 0.5).abs() <= rounding_bound * 256.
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
        if let Some(output) = &self.viewport.primary_output {
            images.push(("compact_primary", output.texture().clone()));
        }
        if let Some(output) = &self.viewport.alternate_output {
            images.push(("compact_alternate", output.texture().clone()));
        }
        if let Some((texture, _)) = &self.viewport.column {
            images.push(("column", texture.clone()));
        }
        images
    }

    pub(super) fn prepare_viewport(&mut self, g: Geometry) -> Result<(), CaptionRenderError> {
        if self.viewport.geometry != Some(g) {
            g.check_viewport_extent(axis_limit(&self._d3d_device))?;
            if self.viewport.is_caption() {
                if self.surface_height_px != g.height {
                    self.ensure_surface_size(WIDTH, g.height)?;
                    let v = &mut self.viewport;
                    v.discard_mismatched_back(g.height);
                    for target in [&mut v.primary_output, &mut v.alternate_output]
                        .into_iter()
                        .flatten()
                    {
                        target.detach_source();
                    }
                }
            } else {
                self.viewport.alternate_output = None;
                self.viewport.alternate = None;
                if !self.viewport.submitted {
                    self.viewport.primary_output = None;
                    self.ensure_surface_size(WIDTH, g.height)?;
                }
            }
            if self
                .viewport
                .geometry
                .is_some_and(|old| old.ink_rows() != g.ink_rows())
            {
                self.viewport.column = None;
            }
            self.viewport.geometry = Some(g);
        }
        self.ensure_viewport_back(g)
    }

    fn ensure_viewport_back(&mut self, g: Geometry) -> Result<(), CaptionRenderError> {
        if !self.viewport.is_caption() && self.viewport.submitted && self.viewport.alternate.is_none()
        {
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
        policy: &CaptionLayoutPolicy,
        block: &ResolvedBlockLayout,
        prepared: &PreparedFrameVisuals,
    ) -> Result<((i32, i32), (f32, f32)), CaptionRenderError> {
        let mut bounds: Option<(f32, f32)> = None;
        let mut x_range = (WIDTH as f32, 0f32);
        let mut include = |image: &ID2D1CommandList,
                           x: f32,
                           offset: f32|
         -> Result<(), CaptionRenderError> {
            let r = unsafe { self.d2d_context.GetImageLocalBounds(image) }
                .map_err(|e| CaptionRenderError::from_windows("scroll_ink_bounds", e))?;
            if r.bottom > r.top {
                if self.viewport.is_caption() {
                    x_range.0 = x_range.0.min((x + r.left) * SCALE);
                    x_range.1 = x_range.1.max((x + r.right) * SCALE);
                }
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
            include(image, block.bounds.left_px, 0.)?;
        } else {
            for (role, line) in block_lines(block).filter(|(_, line)| !line.text.trim().is_empty())
            {
                let image = self.prepared_line_visual(prepared, block, line, role)?;
                let y = line.local_origin.1 * block.render_height_scale;
                let x = if line.retained.is_some() {
                    line.origin_x
                } else {
                    block.bounds.left_px + policy.strip_horizontal_padding_px() as f32
                };
                include(&image, x, y)?;
            }
        }
        let left = (x_range.0.floor() - 2.).max(0.);
        let right = (x_range.1.ceil() + 2.).min(WIDTH as f32);
        Ok((
            bounds.map_or((0, 0), |(a, b)| (a.floor() as i32 - 1, b.ceil() as i32 + 1)),
            (left, right),
        ))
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
        for (i, (slot, block)) in turns.iter_mut().zip(&layout.visible_blocks).enumerate() {
            let ((top, bottom), horizontal) = self.turn_image_bounds(policy, block, &prepared)?;
            if let Mode::Caption { horizontal_ink, .. } = &mut self.viewport.mode {
                horizontal_ink[i] = horizontal;
            }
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
            has_private_notice: false,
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
        shifts: [f64; 2],
        opacity: [f32; 2],
        policy: &CaptionLayoutPolicy,
        private_notice: Option<&str>,
    ) -> Result<TextureHandle, CaptionRenderError> {
        let split =
            source.turn_ink(1).is_some() && (shifts[0] != shifts[1] || opacity[0] != opacity[1]);
        if split && source.turn_ink(0).unwrap().1 >= source.turn_ink(1).unwrap().0 {
            return Err(CaptionRenderError::Draw("inseparable scroll ink".into()));
        }
        if source.canonical_exception()
            && (!self.viewport.direct_back_ready || shifts != [0.; 2] || opacity != [1.; 2])
        {
            return Err(CaptionRenderError::Draw(
                "direct canonical viewport requires fresh semantic preparation".into(),
            ));
        }
        let g = self.viewport.geometry.expect("prepared viewport geometry");
        self.ensure_viewport_back(g)?;
        let private_notice_visual = private_notice
            .map(|text| self.private_notice_visual(policy, text))
            .transpose()?;
        let (texture, target) = self.back();
        if !source.canonical_exception() || private_notice_visual.is_some() {
            let dc = &self.d2d_context;
            unsafe {
                dc.SetTarget(target);
                dc.SetDpi(96., 96.);
                dc.BeginDraw();
                if !source.canonical_exception() {
                    dc.Clear(Some(&D2D1_COLOR_F::default()));
                    if let Some(source_top) = source.column_source_top() {
                        let column = source.column_ink();
                        for i in 0..=usize::from(split) {
                            let (top, bottom) = if split {
                                source.turn_ink(i).unwrap()
                            } else {
                                column
                            };
                            let y = top as f64 + shifts[i];
                            if y >= g.height as f64
                                || bottom as f64 + shifts[i] <= 0.
                                || opacity[i] == 0.
                            {
                                continue;
                            }
                            let source_top = source_top as i32 + top - column.0;
                            let height = (bottom - top) as f32;
                            let (left, right) = match &self.viewport.mode {
                                Mode::Caption { horizontal_ink, .. }
                                    if !near_sampler_tie(shifts[i], g) =>
                                {
                                    if !split && source.turn_ink(1).is_some() {
                                        let [a, b] = horizontal_ink;
                                        (a.0.min(b.0), a.1.max(b.1))
                                    } else {
                                        horizontal_ink[i]
                                    }
                                }
                                _ => (0., WIDTH as f32),
                            };
                            if left >= right {
                                continue;
                            }
                            let dst = D2D_RECT_F {
                                left,
                                top: y as f32,
                                right,
                                bottom: (y + f64::from(height)) as f32,
                            };
                            let src = D2D_RECT_F {
                                left,
                                top: source_top as f32,
                                right,
                                bottom: source_top as f32 + height,
                            };
                            dc.DrawBitmap(
                                &self.viewport.column.as_ref().unwrap().1,
                                Some(&dst),
                                opacity[i],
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
                }
                if let Some(private_notice_visual) = private_notice_visual.as_ref() {
                    dc.SetDpi(96. * SCALE, 96. * SCALE);
                    self.draw_private_notice(
                        private_notice_visual,
                        source.layout().surface_height_px as f32,
                    );
                }
                let end = dc.EndDraw(None, None);
                dc.SetDpi(96., 96.);
                dc.SetTarget(&self.target_bitmap);
                end.map_err(|e| CaptionRenderError::from_windows("scroll_pose", e))?;
            }
        }
        let composed = texture.clone();
        let v = &mut self.viewport;
        let output = v.output();
        let even_unorm = v.is_caption() && g.height.is_multiple_of(2);
        let filter = &mut v.filters[usize::from(even_unorm)];
        if filter.is_none() {
            *filter = Some(CompactPass::new(&self._d3d_device, output, even_unorm)?);
        }
        let filter = filter.as_ref().unwrap();
        let slot = if v.submitted {
            &mut v.alternate_output
        } else {
            &mut v.primary_output
        };
        if slot.is_none() {
            *slot = Some(CompactPass::target(&self._d3d_device, output.size(g.height))?);
        }
        let output = slot.as_mut().unwrap();
        output.draw(&self._d3d_device, &self.d3d_context, filter, &composed)?;
        Ok(TextureHandle::Scroll {
            composed,
            submitted: output.texture().clone(),
        })
    }

    pub(super) fn commit_pose(&mut self, frame: &RenderedFrame) {
        if self.viewport.submitted {
            std::mem::swap(
                &mut self.viewport.primary_output,
                &mut self.viewport.alternate_output,
            );
            if self.viewport.is_caption() {
                self.viewport.discard_mismatched_back(frame.height());
            }
        }
        if let Some((mut texture, mut image)) = self.viewport.alternate.take() {
            std::mem::swap(&mut texture, &mut self.texture);
            std::mem::swap(&mut image, &mut self.target_bitmap);
            unsafe {
                self.d2d_context.SetTarget(&self.target_bitmap);
            }
            if self.surface_height_px == frame.height() {
                self.viewport.alternate = Some((texture, image));
            } else {
                self.viewport.alternate_output = None;
            }
        }
        self.surface_width_px = frame.width();
        self.surface_height_px = frame.height();
        self.viewport.submitted = true;
        self.viewport.direct_back_ready = false;
    }
}
