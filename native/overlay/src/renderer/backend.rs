use crate::basic_scroll::{Geometry, SCALE, WIDTH};
#[cfg(windows)]
#[path = "guide_diagnostics.rs"]
mod guide_diagnostics;
#[cfg(windows)]
#[path = "scroll_viewport.rs"]
mod scroll_viewport;
use std::cell::{Cell, RefCell};
#[cfg(windows)]
use std::collections::HashMap;
use std::ffi::c_void;
#[cfg(windows)]
use std::mem::ManuallyDrop;
use std::sync::Arc;
#[cfg(windows)]
use std::time::{Duration, Instant};
use tokio::sync::Notify;

#[cfg(windows)]
use windows::core::{Interface, PCWSTR};
#[cfg(windows)]
use windows::Win32::Foundation::HMODULE;
#[cfg(windows)]
use windows::Win32::Graphics::Direct2D::{
    Common::{
        D2D1_ALPHA_MODE_PREMULTIPLIED, D2D1_COLOR_F, D2D1_COMPOSITE_MODE_SOURCE_OVER,
        D2D1_PIXEL_FORMAT, D2D_RECT_F,
    },
    D2D1CreateFactory, ID2D1Bitmap1, ID2D1CommandList, ID2D1DeviceContext, ID2D1Factory1,
    ID2D1Layer, ID2D1SolidColorBrush, D2D1_ANTIALIAS_MODE_PER_PRIMITIVE,
    D2D1_BITMAP_OPTIONS_CANNOT_DRAW, D2D1_BITMAP_OPTIONS_TARGET, D2D1_BITMAP_PROPERTIES1,
    D2D1_DEVICE_CONTEXT_OPTIONS_NONE, D2D1_FACTORY_TYPE_SINGLE_THREADED,
    D2D1_INTERPOLATION_MODE_LINEAR, D2D1_LAYER_OPTIONS1_NONE, D2D1_LAYER_PARAMETERS1,
    D2D1_ROUNDED_RECT, D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE,
};
#[cfg(windows)]
use windows::Win32::Graphics::Direct3D::{
    D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_UNKNOWN, D3D_FEATURE_LEVEL_10_0,
    D3D_FEATURE_LEVEL_10_1, D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_11_1,
};
#[cfg(windows)]
use windows::Win32::Graphics::Direct3D11::{
    D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext, ID3D11Query, ID3D11Texture2D,
    D3D11_ASYNC_GETDATA_DONOTFLUSH, D3D11_BIND_RENDER_TARGET, D3D11_BIND_SHADER_RESOURCE,
    D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_QUERY_DESC, D3D11_QUERY_EVENT, D3D11_SDK_VERSION,
    D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT,
};
#[cfg(windows)]
use windows::Win32::Graphics::DirectWrite::{
    DWriteCreateFactory, IDWriteFactory, IDWriteFactory2, IDWriteFontCollection,
    IDWriteFontFallback, IDWriteFontFamily, IDWriteTextFormat, IDWriteTextFormat1,
    IDWriteTextLayout, IDWriteTextLayout2, DWRITE_FACTORY_TYPE_SHARED, DWRITE_FONT_STRETCH_NORMAL,
    DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_WEIGHT, DWRITE_FONT_WEIGHT_MEDIUM,
    DWRITE_FONT_WEIGHT_NORMAL, DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_TEXT_ALIGNMENT_CENTER,
    DWRITE_WORD_WRAPPING_NO_WRAP,
};
#[cfg(windows)]
use windows::Win32::Graphics::Dxgi::{
    Common::{DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC},
    IDXGIAdapter, IDXGIDevice, IDXGISurface,
};
#[cfg(windows)]
use windows_core::BOOL;
#[cfg(windows)]
use windows_numerics::{Matrix3x2, Vector2};

#[cfg(windows)]
use super::cache::WindowsRendererCaches;
#[cfg(windows)]
use super::font_resolver::{
    load_bundled_fonts, runtime_bundled_font_dirs, system_ui_language_hint, FontResolver,
    FontWeight, ResolvedFontStyle, TextStyleKey, WindowsBundledFontCollection,
};
use super::font_resolver::{FontLanguageBucket, FontSource};
#[cfg(windows)]
use super::glyph_run::render_text_layout_to_command_list;
#[cfg(windows)]
use super::layout::DirectWriteLayoutEngine;
use super::layout::{resolved_layout_has_drawable_text, CaptionLayoutPolicy};
#[cfg(windows)]
use super::types::{
    effective_background_alpha, fill_color_for_channel, outline_stroke_width_px, BlockCacheKey,
    CaptionBlockVariant, CaptionChannel, LineCacheKey, LineRole, ResolvedBlockLayout,
    ResolvedLineLayout, ResolvedTextStyle, SpeakerDividerBand, DEFAULT_FONT_SIZE_PX,
    DEFAULT_SURFACE_HEIGHT_PX, DEFAULT_SURFACE_WIDTH_PX, SECONDARY_FONT_SCALE,
    SPEAKER_DIVIDER_FILL_COLOR, TEXT_OUTLINE_COLOR,
};
use super::types::{
    BlockBounds, CaptionDebugOverlay, CaptionFitScales, CaptionLayoutResult, CaptionPresentation,
    CaptionRenderError, DamageBand, RenderDiagnostics, ResolvedFrameLayout, StyleBucketSourceCount,
    TextStyleDescriptor,
};
use crate::openvr::OpenVrOutputAdapter;
use crate::presentation::{
    AdapterIdentity, AdapterMatch, PresentationBackend, ReadinessCancellation, ReadinessOutcome,
};

#[cfg(windows)]
const GPU_READINESS_TIMEOUT: Duration = Duration::from_millis(50);

#[cfg(windows)]
#[derive(Default)]
struct PreparedFrameVisuals {
    lines: HashMap<LineCacheKey, ID2D1CommandList>,
    blocks: HashMap<BlockCacheKey, ID2D1CommandList>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GpuReadinessProbe {
    Ready,
    Pending,
    Failed,
    NativeFailed(crate::runtime_diagnostics::NativeFailure),
}

async fn resolve_bounded_gpu_readiness(
    cancellation: &ReadinessCancellation,
    mut timed_out: impl FnMut() -> bool,
    mut poll: impl FnMut() -> GpuReadinessProbe,
) -> ReadinessOutcome {
    loop {
        if cancellation.is_cancelled() {
            return ReadinessOutcome::Cancelled;
        }
        match poll() {
            GpuReadinessProbe::Ready => return ReadinessOutcome::Ready,
            GpuReadinessProbe::Failed => return ReadinessOutcome::Failed,
            GpuReadinessProbe::NativeFailed(failure) => {
                return ReadinessOutcome::NativeFailed(failure)
            }
            GpuReadinessProbe::Pending if timed_out() => return ReadinessOutcome::TimedOut,
            GpuReadinessProbe::Pending => tokio::task::yield_now().await,
        }
    }
}

#[cfg(windows)]
const DEBUG_OVERLAY_DAMAGE_BOTTOM_PX: f32 = 112.0;
const DAMAGE_BAND_SAFETY_MARGIN_PX: f32 = 32.0;
#[cfg(windows)]
const CJK_WARMUP_SAMPLES: [(&str, &str); 4] = [
    ("ko", "한글"),
    ("ja", "日本語"),
    ("zh-CN", "中文"),
    ("zh-TW", "繁體"),
];

#[cfg(windows)]
#[derive(Debug, Clone, Copy, Default)]
struct FontWarmupStats {
    attempts: u32,
    failures: u32,
}

#[cfg(windows)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TextFormatCollectionRoute {
    Bundled,
    System,
    FallbackToSystem,
}

pub struct CaptionRenderer {
    policy: CaptionLayoutPolicy,
    presentation: RefCell<CaptionPresentation>,
    fitting_history: RefCell<Vec<CaptionFittingMemory>>,
    backend: RefCell<RenderBackend>,
    openvr_adapter_identity: AdapterIdentity,
    test_readiness_pending_yields: Cell<usize>,
    test_readiness_pending_persists_across_cancellation: Cell<bool>,
    test_incomplete_producer: Cell<bool>,
    test_readiness_terminal_outcome: Cell<Option<ReadinessOutcome>>,
    test_readiness_call_count: Cell<usize>,
    test_readiness_pending_on_call: Cell<Option<(usize, usize)>>,
    test_readiness_terminal_on_call: Cell<Option<(usize, ReadinessOutcome)>>,
    test_readiness_started_on_call: RefCell<Option<(usize, Arc<Notify>)>>,
    scroll_generation: Cell<u64>,
    scroll_front: Cell<Option<usize>>,
    current_column: RefCell<std::sync::Weak<FrameInfo>>,
    pose_serial: Cell<u64>,
}

struct CaptionFittingMemory {
    occupant_key: String,
    generation: u64,
    scales: CaptionFitScales,
}

impl CaptionRenderer {
    pub fn new() -> Result<Self, CaptionRenderError> {
        Self::with_policy(CaptionLayoutPolicy::default(), BackendMode::Runtime)
    }

    pub fn new_for_test() -> Result<Self, CaptionRenderError> {
        Self::with_policy(CaptionLayoutPolicy::default(), BackendMode::Test)
    }

    pub fn new_for_openvr(
        output_adapter: &OpenVrOutputAdapter,
    ) -> Result<Self, CaptionRenderError> {
        let renderer = Self::with_policy_and_adapter(
            CaptionLayoutPolicy::default(),
            BackendMode::Runtime,
            Some(output_adapter),
        )?;
        if matches!(output_adapter.identity(), AdapterIdentity::DxgiLuid { .. })
            && renderer.adapter_match(output_adapter.identity()) != AdapterMatch::Match
        {
            return Err(CaptionRenderError::HardwareDevice(
                "renderer adapter does not match OpenVR output adapter".into(),
            ));
        }
        Ok(renderer)
    }
    #[cfg(windows)]
    pub fn new_for_scroll_view(
        adapter: Option<&OpenVrOutputAdapter>,
        geometry: Geometry,
    ) -> Result<Self, CaptionRenderError> {
        let renderer = Self::with_geometry(
            CaptionLayoutPolicy::default(),
            BackendMode::Runtime,
            adapter,
            Some(geometry),
        )?;
        if let Some(adapter) = adapter {
            if matches!(adapter.identity(), AdapterIdentity::DxgiLuid { .. })
                && renderer.adapter_match(adapter.identity()) != AdapterMatch::Match
            {
                return Err(CaptionRenderError::HardwareDevice(
                    "renderer adapter does not match OpenVR output adapter".into(),
                ));
            }
        }
        Ok(renderer)
    }

    #[cfg(windows)]
    pub fn new_for_guide_diagnostics(geometry: Geometry) -> Result<Self, CaptionRenderError> {
        let renderer = Self::new_for_scroll_view(None, geometry)?;
        if let RenderBackend::Windows(w) = &mut *renderer.backend.borrow_mut() {
            w.layout_engine.diagnostic_guide_units = Some(Default::default());
        }
        Ok(renderer)
    }

    #[cfg(windows)]
    pub fn redraw_without_guide_unit(
        &self,
        block_id: &str,
        role: LineRole,
        source_bytes: std::ops::Range<usize>,
    ) -> Result<RenderedFrame, CaptionRenderError> {
        let mut backend = self.backend.borrow_mut();
        let RenderBackend::Windows(w) = &mut *backend else {
            return Err(CaptionRenderError::Draw(
                "guide diagnostics require DirectWrite".into(),
            ));
        };
        w.redraw_without_guide_unit(&self.policy, block_id, role, source_bytes)
    }

    pub fn font_initialization_warning(&self) -> Option<String> {
        match &*self.backend.borrow() {
            #[cfg(windows)]
            RenderBackend::Windows(renderer) => {
                let bundled_font_failure = renderer.font_resolver.bundled_font_failure();
                (bundled_font_failure.is_some() || renderer.font_warmup_failures > 0).then(|| {
                    format!(
                        "font_initialization_degradation bundled_font_failure={bundled_font_failure:?} font_warmup_failures={} scope=startup",
                        renderer.font_warmup_failures,
                    )
                })
            }
            RenderBackend::Test(_) => None,
        }
    }

    pub fn prepare_scroll_source(
        &self,
        blocks: Vec<super::types::CaptionBlock>,
        geometry: Geometry,
    ) -> Result<ScrollSource, CaptionRenderError> {
        let generation = self.scroll_generation.get() + 1;
        self.scroll_generation.set(generation);
        let FrameData::Direct(info) = self.render_column(blocks, None, Some(geometry))?.data else {
            unreachable!()
        };
        let source = ScrollSource {
            generation,
            info: Arc::new(info),
        };
        self.current_column.replace(Arc::downgrade(&source.info));
        Ok(source)
    }

    pub fn scroll_source_is_current(&self, source: &ScrollSource) -> bool {
        source.generation != 0
            && source.generation == self.scroll_generation.get()
            && self.current_column.borrow().as_ptr() == Arc::as_ptr(&source.info)
    }

    pub fn scroll_frame_is_pending(&self, frame: &RenderedFrame) -> bool {
        matches!(&frame.data, FrameData::Column(source) if self.scroll_source_is_current(source))
            && frame.output.is_some_and(|(index, serial)| {
                self.scroll_front.get() != Some(index) && self.pose_serial.get() == serial
            })
    }

    pub fn compose_scroll_pose(
        &self,
        source: &ScrollSource,
        shift: f64,
    ) -> Result<RenderedFrame, CaptionRenderError> {
        if !self.scroll_source_is_current(source) {
            return Err(CaptionRenderError::Draw("superseded scroll source".into()));
        }
        let index = self.scroll_front.get().map_or(0, |i| 1 - i);
        let serial = self.pose_serial.get() + 1;
        self.pose_serial.set(serial);
        let texture = match &mut *self.backend.borrow_mut() {
            #[cfg(windows)]
            RenderBackend::Windows(w) => TextureHandle::D3D11(w.compose_pose(source, shift)?),
            RenderBackend::Test(t) => TextureHandle::Test(t.scroll_outputs[index].clone()),
        };
        Ok(RenderedFrame {
            data: FrameData::Column(source.clone()),
            texture,
            output: Some((index, serial)),
            shift,
        })
    }

    pub fn commit_scroll_frame(&self, frame: &RenderedFrame) {
        assert!(
            self.scroll_frame_is_pending(frame),
            "only the prepared unpublished output can become the front"
        );
        let index = frame.output_index().unwrap();
        #[cfg(windows)]
        if let RenderBackend::Windows(w) = &mut *self.backend.borrow_mut() {
            w.commit_pose(frame);
        }
        self.scroll_front.set(Some(index));
    }

    #[cfg(all(test, windows))]
    pub(crate) fn viewport_pixels_for_test(&self, frame: &RenderedFrame) -> Vec<u8> {
        let backend = self.backend.borrow();
        let RenderBackend::Windows(w) = &*backend else {
            panic!("hardware viewport required")
        };
        tests::read_texture(w, frame.d3d11_texture().unwrap())
    }

    #[cfg(windows)]
    pub fn viewport_images(&self) -> Vec<(&'static str, ID3D11Texture2D)> {
        match &*self.backend.borrow() {
            RenderBackend::Windows(w) => w.viewport_images(),
            RenderBackend::Test(_) => Vec::new(),
        }
    }

    pub fn render_empty_frame(&self) -> Result<RenderedFrame, CaptionRenderError> {
        self.render_empty_frame_with_debug_overlay(None)
    }

    pub fn render_empty_frame_with_debug_overlay(
        &self,
        debug_overlay: Option<CaptionDebugOverlay>,
    ) -> Result<RenderedFrame, CaptionRenderError> {
        self.render_blocks_with_debug_overlay(Vec::new(), debug_overlay)
    }

    pub fn render_blocks(
        &self,
        blocks: Vec<super::types::CaptionBlock>,
    ) -> Result<RenderedFrame, CaptionRenderError> {
        self.render_blocks_with_debug_overlay(blocks, None)
    }

    pub fn render_blocks_with_debug_overlay(
        &self,
        blocks: Vec<super::types::CaptionBlock>,
        debug_overlay: Option<CaptionDebugOverlay>,
    ) -> Result<RenderedFrame, CaptionRenderError> {
        self.render_column(blocks, debug_overlay, None)
    }

    fn render_column(
        &self,
        mut blocks: Vec<super::types::CaptionBlock>,
        debug_overlay: Option<CaptionDebugOverlay>,
        column: Option<Geometry>,
    ) -> Result<RenderedFrame, CaptionRenderError> {
        let presentation = self.presentation.borrow().clone();
        let (width, height) = self.policy.surface_size_for_presentation(&presentation);
        let mut fitting_history = self.fitting_history.borrow_mut();
        fitting_history.retain(|entry| {
            blocks.iter().any(|block| {
                block.occupant_key == entry.occupant_key
                    && block.occupant_generation == entry.generation
            })
        });
        for block in &mut blocks {
            let mut scales = self
                .policy
                .fit_scales_for_block(block, width, &presentation);
            if let Some(entry) = fitting_history.iter_mut().find(|entry| {
                entry.occupant_key == block.occupant_key
                    && entry.generation == block.occupant_generation
            }) {
                scales.primary = scales.primary.min(entry.scales.primary);
                scales.secondary = scales.secondary.min(entry.scales.secondary);
                entry.scales = scales;
            } else {
                fitting_history.push(CaptionFittingMemory {
                    occupant_key: block.occupant_key.clone(),
                    generation: block.occupant_generation,
                    scales,
                });
            }
            block.fit_scales = Some(scales);
        }
        self.backend.borrow_mut().render(
            &self.policy,
            &presentation,
            blocks,
            width,
            height,
            debug_overlay,
            column,
        )
    }

    fn with_policy(
        policy: CaptionLayoutPolicy,
        backend_mode: BackendMode,
    ) -> Result<Self, CaptionRenderError> {
        Self::with_policy_and_adapter(policy, backend_mode, None)
    }

    fn with_policy_and_adapter(
        policy: CaptionLayoutPolicy,
        backend_mode: BackendMode,
        output_adapter: Option<&OpenVrOutputAdapter>,
    ) -> Result<Self, CaptionRenderError> {
        Self::with_geometry(policy, backend_mode, output_adapter, None)
    }

    fn with_geometry(
        policy: CaptionLayoutPolicy,
        backend_mode: BackendMode,
        output_adapter: Option<&OpenVrOutputAdapter>,
        geometry: Option<Geometry>,
    ) -> Result<Self, CaptionRenderError> {
        Ok(Self {
            policy,
            presentation: RefCell::new(CaptionPresentation::default()),
            fitting_history: RefCell::new(Vec::with_capacity(2)),
            openvr_adapter_identity: output_adapter
                .map(OpenVrOutputAdapter::requested_identity)
                .unwrap_or(match backend_mode {
                    BackendMode::Runtime => AdapterIdentity::Unavailable,
                    BackendMode::Test => AdapterIdentity::Test,
                }),
            backend: RefCell::new(match backend_mode {
                BackendMode::Runtime => RenderBackend::new_runtime(output_adapter, geometry)?,
                BackendMode::Test => RenderBackend::new_test()?,
            }),
            test_readiness_pending_yields: Cell::new(0),
            test_readiness_pending_persists_across_cancellation: Cell::new(false),
            test_incomplete_producer: Cell::new(false),
            test_readiness_terminal_outcome: Cell::new(None),
            test_readiness_call_count: Cell::new(0),
            test_readiness_pending_on_call: Cell::new(None),
            test_readiness_terminal_on_call: Cell::new(None),
            test_readiness_started_on_call: RefCell::new(None),
            scroll_generation: Cell::default(),
            scroll_front: Cell::default(),
            current_column: RefCell::default(),
            pose_serial: Cell::default(),
        })
    }

    pub fn set_presentation(&self, presentation: CaptionPresentation) {
        self.presentation.replace(presentation);
    }

    pub fn presentation_backend(&self) -> PresentationBackend {
        self.backend.borrow().presentation_backend()
    }

    pub fn adapter_identity(&self) -> AdapterIdentity {
        self.backend.borrow().adapter_identity()
    }

    pub fn openvr_adapter_identity(&self) -> AdapterIdentity {
        self.openvr_adapter_identity
    }

    pub fn adapter_match(&self, openvr_adapter: AdapterIdentity) -> AdapterMatch {
        match (openvr_adapter, self.adapter_identity()) {
            (
                AdapterIdentity::DxgiLuid {
                    high: a_high,
                    low: a_low,
                },
                AdapterIdentity::DxgiLuid {
                    high: b_high,
                    low: b_low,
                },
            ) => {
                if a_high == b_high && a_low == b_low {
                    AdapterMatch::Match
                } else {
                    AdapterMatch::Mismatch
                }
            }
            (AdapterIdentity::Test, AdapterIdentity::Test) => AdapterMatch::Match,
            _ => AdapterMatch::Unavailable,
        }
    }
    pub fn has_incomplete_producer(&self) -> bool {
        self.test_incomplete_producer.get() || self.backend.borrow().has_incomplete_producer()
    }

    #[cfg(windows)]
    pub fn flush_submitted_frame(&self) {
        if let RenderBackend::Windows(renderer) = &*self.backend.borrow() {
            unsafe {
                renderer.d3d_context.Flush();
            }
        }
    }

    pub async fn prepare_frame_for_submission(
        &self,
        cancellation: &ReadinessCancellation,
    ) -> ReadinessOutcome {
        let call = self.test_readiness_call_count.get() + 1;
        self.test_readiness_call_count.set(call);
        let readiness_started = self
            .test_readiness_started_on_call
            .borrow()
            .as_ref()
            .filter(|(target_call, _)| *target_call == call)
            .map(|(_, notify)| notify.clone());
        if let Some(readiness_started) = readiness_started {
            self.test_readiness_started_on_call.borrow_mut().take();
            readiness_started.notify_one();
        }
        if let Some((target_call, yields)) = self.test_readiness_pending_on_call.get() {
            if call == target_call {
                self.test_readiness_pending_yields.set(yields);
                self.test_readiness_pending_on_call.set(None);
            }
        }
        if let Some((target_call, outcome)) = self.test_readiness_terminal_on_call.get() {
            if call == target_call {
                self.test_readiness_terminal_outcome.set(Some(outcome));
                self.test_readiness_terminal_on_call.set(None);
            }
        }
        if self.test_readiness_pending_yields.get() > 0 {
            self.test_incomplete_producer.set(true);
        }
        let test_readiness_deadline = Instant::now() + GPU_READINESS_TIMEOUT;
        while self.test_readiness_pending_yields.get() > 0 {
            if cancellation.is_cancelled() {
                if !self
                    .test_readiness_pending_persists_across_cancellation
                    .get()
                {
                    self.test_readiness_pending_yields.set(0);
                    self.test_incomplete_producer.set(false);
                }
                return ReadinessOutcome::Cancelled;
            }
            if Instant::now() >= test_readiness_deadline {
                return ReadinessOutcome::TimedOut;
            }
            self.test_readiness_pending_yields
                .set(self.test_readiness_pending_yields.get() - 1);
            tokio::task::yield_now().await;
        }
        let outcome = if let Some(outcome) = self.test_readiness_terminal_outcome.take() {
            outcome
        } else {
            self.backend
                .borrow()
                .prepare_frame_for_submission(cancellation)
                .await
        };
        if matches!(
            outcome,
            ReadinessOutcome::Ready | ReadinessOutcome::Failed | ReadinessOutcome::NativeFailed(_)
        ) {
            self.test_incomplete_producer.set(false);
        }
        outcome
    }

    pub fn set_test_readiness_pending_yields(&self, yields: usize) {
        self.test_readiness_pending_yields.set(yields);
    }

    #[doc(hidden)]
    pub fn set_test_readiness_pending_persists_across_cancellation(&self, persists: bool) {
        self.test_readiness_pending_persists_across_cancellation
            .set(persists);
    }

    #[doc(hidden)]
    pub fn set_test_readiness_pending_yields_on_call(&self, call: usize, yields: usize) {
        self.test_readiness_pending_on_call
            .set(Some((call, yields)));
    }

    #[doc(hidden)]
    pub fn set_test_readiness_started_notify_on_call(&self, call: usize, notify: Arc<Notify>) {
        self.test_readiness_started_on_call
            .replace(Some((call, notify)));
    }

    #[doc(hidden)]
    pub fn set_test_readiness_terminal_outcome_on_call(
        &self,
        call: usize,
        outcome: ReadinessOutcome,
    ) {
        self.test_readiness_terminal_on_call
            .set(Some((call, outcome)));
    }

    #[cfg(windows)]
    #[doc(hidden)]
    pub fn set_windows_readiness_enqueue_barrier_for_test(
        &self,
        enqueued: Arc<Notify>,
        release: Arc<Notify>,
    ) {
        if let RenderBackend::Windows(renderer) = &mut *self.backend.borrow_mut() {
            renderer
                .readiness_enqueue_barrier
                .replace(Some((enqueued, release)));
        }
    }

    pub fn set_test_readiness_terminal_outcome(&self, outcome: ReadinessOutcome) {
        self.test_readiness_terminal_outcome.set(Some(outcome));
    }
}

#[derive(Clone, Copy)]
enum BackendMode {
    Runtime,
    Test,
}

#[derive(Debug)]
pub struct RenderedFrame {
    data: FrameData,
    texture: TextureHandle,
    output: Option<(usize, u64)>,
    shift: f64,
}

#[derive(Debug)]
enum FrameData {
    Direct(FrameInfo),
    Column(ScrollSource),
}

#[derive(Clone, Debug)]
pub struct ScrollSource {
    info: Arc<FrameInfo>,
    generation: u64,
}

#[derive(Debug)]
struct FrameInfo {
    width: u32,
    height: u32,
    fully_transparent: bool,
    layout: CaptionLayoutResult,
    diagnostics: RenderDiagnostics,
    required_ink_rows: i32,
    canonical_exception: bool,
    ink: (i32, i32),
    column_source_top: Option<u32>,
    turn_ink: [Option<(i32, i32)>; 2],
    debug_overlay: Option<CaptionDebugOverlay>,
}

impl ScrollSource {
    pub fn generation(&self) -> u64 {
        self.generation
    }
    pub fn column_ink(&self) -> (i32, i32) {
        self.info.ink
    }
    pub fn column_source_top(&self) -> Option<u32> {
        self.info.column_source_top
    }
    pub fn required_ink_rows(&self) -> i32 {
        self.info.required_ink_rows
    }
    pub fn canonical_exception(&self) -> bool {
        self.info.canonical_exception
    }
    pub fn turn_ink(&self, index: usize) -> Option<(i32, i32)> {
        self.info.turn_ink.get(index).copied().flatten()
    }
    pub fn width(&self) -> u32 {
        self.info.width
    }
    pub fn height(&self) -> u32 {
        self.info.height
    }
    pub fn is_fully_transparent(&self) -> bool {
        self.info.fully_transparent
    }
    pub fn layout(&self) -> &CaptionLayoutResult {
        &self.info.layout
    }
    pub fn diagnostics(&self) -> &RenderDiagnostics {
        &self.info.diagnostics
    }
    pub fn debug_overlay_label(&self) -> Option<&str> {
        self.info
            .debug_overlay
            .as_ref()
            .map(CaptionDebugOverlay::label)
    }
}

impl RenderedFrame {
    fn info(&self) -> &FrameInfo {
        match &self.data {
            FrameData::Direct(info) => info,
            FrameData::Column(source) => &source.info,
        }
    }
    pub fn column_ink(&self) -> (i32, i32) {
        self.info().ink
    }
    pub fn turn_ink(&self, index: usize) -> Option<(i32, i32)> {
        self.info().turn_ink.get(index).copied().flatten()
    }
    pub fn canonical_exception(&self) -> bool {
        self.info().canonical_exception
    }
    pub fn required_ink_rows(&self) -> i32 {
        self.info().required_ink_rows
    }
    pub fn width(&self) -> u32 {
        self.info().width
    }
    pub fn height(&self) -> u32 {
        self.info().height
    }
    pub fn is_fully_transparent(&self) -> bool {
        self.info().fully_transparent
    }
    pub fn diagnostics(&self) -> &RenderDiagnostics {
        &self.info().diagnostics
    }
    pub fn layout(&self) -> &CaptionLayoutResult {
        &self.info().layout
    }
    pub fn debug_overlay_label(&self) -> Option<&str> {
        self.info()
            .debug_overlay
            .as_ref()
            .map(CaptionDebugOverlay::label)
    }
    pub fn pose_serial(&self) -> Option<u64> {
        self.output.map(|(_, serial)| serial)
    }
    pub fn output_index(&self) -> Option<usize> {
        self.output.map(|(index, _)| index)
    }
    pub fn sampled_shift(&self) -> f64 {
        self.shift
    }
    pub fn source_generation(&self) -> Option<u64> {
        match &self.data {
            FrameData::Column(s) => Some(s.generation),
            FrameData::Direct(_) => None,
        }
    }

    pub fn texture_ptr(&self) -> Option<*mut c_void> {
        Some(self.texture.as_ptr())
    }

    #[cfg(windows)]
    pub fn d3d11_texture(&self) -> Option<&ID3D11Texture2D> {
        self.texture.d3d11_texture()
    }
}

#[derive(Debug)]
enum TextureHandle {
    #[cfg(windows)]
    D3D11(ID3D11Texture2D),
    Test(TestTextureHandle),
}

impl TextureHandle {
    fn as_ptr(&self) -> *mut c_void {
        match self {
            #[cfg(windows)]
            Self::D3D11(texture) => texture.as_raw(),
            Self::Test(texture) => texture.as_ptr(),
        }
    }

    #[cfg(windows)]
    fn d3d11_texture(&self) -> Option<&ID3D11Texture2D> {
        match self {
            Self::D3D11(texture) => Some(texture),
            Self::Test(_) => None,
        }
    }
}

#[derive(Default, Clone, Debug)]
struct TestTextureHandle {
    marker: Arc<u8>,
}

impl TestTextureHandle {
    fn new() -> Self {
        Self {
            marker: Arc::new(1),
        }
    }

    fn as_ptr(&self) -> *mut c_void {
        (&*self.marker as *const u8 as *mut u8).cast()
    }
}

enum RenderBackend {
    #[cfg(windows)]
    Windows(WindowsCaptionRenderer),
    Test(TestCaptionRenderer),
}

impl RenderBackend {
    fn new_runtime(
        output_adapter: Option<&OpenVrOutputAdapter>,
        geometry: Option<Geometry>,
    ) -> Result<Self, CaptionRenderError> {
        #[cfg(windows)]
        {
            return WindowsCaptionRenderer::new(output_adapter, geometry).map(Self::Windows);
        }

        #[cfg(not(windows))]
        {
            Err(CaptionRenderError::Init(
                "the Direct3D11 caption renderer is only available on Windows".into(),
            ))
        }
    }

    fn new_test() -> Result<Self, CaptionRenderError> {
        Ok(Self::Test(TestCaptionRenderer::default()))
    }

    fn render(
        &mut self,
        policy: &CaptionLayoutPolicy,
        presentation: &CaptionPresentation,
        blocks: Vec<super::types::CaptionBlock>,
        width: u32,
        height: u32,
        debug_overlay: Option<CaptionDebugOverlay>,
        column: Option<Geometry>,
    ) -> Result<RenderedFrame, CaptionRenderError> {
        match self {
            #[cfg(windows)]
            Self::Windows(renderer) => renderer.render(
                policy,
                presentation,
                blocks,
                width,
                height,
                debug_overlay,
                column,
            ),
            Self::Test(renderer) => {
                let _ = presentation;
                let layout =
                    policy.resolve_blocks_for_presentation(blocks, width, height, presentation);
                renderer.render(layout, debug_overlay)
            }
        }
    }

    fn presentation_backend(&self) -> PresentationBackend {
        match self {
            #[cfg(windows)]
            Self::Windows(renderer) => renderer.presentation_backend,
            Self::Test(_) => PresentationBackend::Test,
        }
    }

    fn adapter_identity(&self) -> AdapterIdentity {
        match self {
            #[cfg(windows)]
            Self::Windows(renderer) => renderer.adapter_identity,
            Self::Test(_) => AdapterIdentity::Test,
        }
    }

    fn has_incomplete_producer(&self) -> bool {
        match self {
            #[cfg(windows)]
            Self::Windows(renderer) => renderer.outstanding_query.borrow().is_some(),
            Self::Test(_) => false,
        }
    }

    async fn prepare_frame_for_submission(
        &self,
        cancellation: &ReadinessCancellation,
    ) -> ReadinessOutcome {
        match self {
            #[cfg(windows)]
            Self::Windows(renderer) => renderer.prepare_frame_for_submission(cancellation).await,
            Self::Test(_) if cancellation.is_cancelled() => ReadinessOutcome::Cancelled,
            Self::Test(_) => ReadinessOutcome::Ready,
        }
    }
}

#[derive(Default)]
struct TestCaptionRenderer {
    previous_layout: Option<ResolvedFrameLayout>,
    scroll_outputs: [TestTextureHandle; 2],
}

impl TestCaptionRenderer {
    fn render(
        &mut self,
        layout: ResolvedFrameLayout,
        debug_overlay: Option<CaptionDebugOverlay>,
    ) -> Result<RenderedFrame, CaptionRenderError> {
        let layout = prepare_layout_for_render(&mut self.previous_layout, layout);
        let fully_transparent = !resolved_layout_has_drawable_text(&layout);
        let debug_overlay = if fully_transparent {
            None
        } else {
            debug_overlay
        };
        let public_layout: CaptionLayoutResult = layout.clone().into();
        let mut diagnostics = RenderDiagnostics::default();
        diagnostics.style_bucket_source_counts = style_bucket_source_counts(&layout);

        Ok(RenderedFrame {
            texture: TextureHandle::Test(TestTextureHandle::new()),
            output: None,
            shift: 0.,
            data: FrameData::Direct(FrameInfo {
                width: public_layout.surface_width_px,
                height: public_layout.surface_height_px,
                fully_transparent,
                layout: public_layout,
                diagnostics,
                ink: (0, 0),
                column_source_top: None,
                required_ink_rows: 0,
                canonical_exception: false,
                turn_ink: [None, None],
                debug_overlay,
            }),
        })
    }
}
#[cfg(windows)]
struct WindowsCaptionRenderer {
    d2d_factory: ID2D1Factory1,
    dwrite_factory: IDWriteFactory,
    diagnostic_stock: Option<Box<(PreparedFrameVisuals, CaptionPresentation)>>,
    system_font_collection: IDWriteFontCollection,
    font_fallback: IDWriteFontFallback,
    font_resolver: FontResolver,
    bundled_font_collection: Option<WindowsBundledFontCollection>,
    layout_engine: DirectWriteLayoutEngine,
    d2d_context: ID2D1DeviceContext,
    cache_outline_brush: ID2D1SolidColorBrush,
    cache_self_text_brush: ID2D1SolidColorBrush,
    cache_peer_text_brushes: Vec<ID2D1SolidColorBrush>,
    speaker_divider_fill_brush: ID2D1SolidColorBrush,
    target_bitmap: ID2D1Bitmap1,
    texture: ID3D11Texture2D,
    surface_width_px: u32,
    surface_height_px: u32,
    raster_scale: f32,
    viewport: scroll_viewport::Viewport,
    caches: WindowsRendererCaches,
    previous_layout: Option<ResolvedFrameLayout>,
    previous_debug_overlay_visible: bool,
    frame_text_format_cache_hits: u32,
    frame_text_format_cache_misses: u32,
    font_warmup_attempts: u32,
    font_warmup_failures: u32,
    _d3d_device: ID3D11Device,
    d3d_context: ID3D11DeviceContext,
    outstanding_query: RefCell<Option<ID3D11Query>>,
    readiness_enqueue_barrier: RefCell<Option<(Arc<Notify>, Arc<Notify>)>>,
    presentation_backend: PresentationBackend,
    adapter_identity: AdapterIdentity,
}

#[cfg(windows)]
impl WindowsCaptionRenderer {
    fn new(
        output_adapter: Option<&OpenVrOutputAdapter>,
        geometry: Option<Geometry>,
    ) -> Result<Self, CaptionRenderError> {
        let (device, d3d_context, presentation_backend) = create_d3d_device(output_adapter)?;
        let adapter_identity = renderer_adapter_identity(&device)?;
        let d2d_factory = create_d2d_factory()?;
        let dwrite_factory = create_dwrite_factory()?;
        let factory2: IDWriteFactory2 = dwrite_factory
            .cast()
            .map_err(|error| CaptionRenderError::from_windows("renderer_init", error))?;
        let system_font_collection = get_system_font_collection(&dwrite_factory)?;
        let system_font_fallback = unsafe {
            factory2
                .GetSystemFontFallback()
                .map_err(|error| CaptionRenderError::from_windows("renderer_init", error))?
        };
        let (font_resolver, bundled_font_collection) =
            initialize_bundled_font_collection(&dwrite_factory);
        let font_fallback = bundled_font_collection
            .as_ref()
            .map_or(system_font_fallback, |bundled| {
                bundled.font_fallback().clone()
            });
        let layout_engine = DirectWriteLayoutEngine::from_shared_resources(
            &d2d_factory,
            geometry.map_or(1., |_| SCALE),
            &dwrite_factory,
            &system_font_collection,
            &font_fallback,
            font_resolver.clone(),
            bundled_font_collection.clone(),
        );
        if let Some(g) = geometry {
            g.check_viewport_extent(scroll_viewport::axis_limit(&device))?;
        }
        let (initial_width, initial_height) = geometry
            .map_or((DEFAULT_SURFACE_WIDTH_PX, DEFAULT_SURFACE_HEIGHT_PX), |g| {
                (WIDTH, g.height)
            });
        let texture = create_target_texture(&device, initial_width, initial_height)?;
        let d2d_context = create_d2d_context(&device, &d2d_factory)?;
        let target_bitmap = create_target_bitmap(&d2d_context, &texture, false)?;
        unsafe {
            d2d_context.SetTarget(&target_bitmap);
            d2d_context.SetTextAntialiasMode(D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE);
        }
        let cache_outline_brush = unsafe {
            d2d_context
                .CreateSolidColorBrush(&d2d_color(TEXT_OUTLINE_COLOR), None)
                .map_err(|error| CaptionRenderError::from_windows("renderer_init", error))?
        };
        let cache_self_text_brush = unsafe {
            d2d_context
                .CreateSolidColorBrush(
                    &d2d_color(fill_color_for_channel(
                        CaptionChannel::SelfChannel,
                        super::types::SpeakerStyle::Gray,
                    )),
                    None,
                )
                .map_err(|error| CaptionRenderError::from_windows("renderer_init", error))?
        };
        let mut cache_peer_text_brushes =
            Vec::with_capacity(super::types::PEER_TEXT_FILL_COLORS.len());
        for color in super::types::PEER_TEXT_FILL_COLORS {
            cache_peer_text_brushes.push(unsafe {
                d2d_context
                    .CreateSolidColorBrush(&d2d_color(color), None)
                    .map_err(|error| CaptionRenderError::from_windows("renderer_init", error))?
            });
        }
        let speaker_divider_fill_brush = unsafe {
            d2d_context
                .CreateSolidColorBrush(&d2d_color(SPEAKER_DIVIDER_FILL_COLOR), None)
                .map_err(|error| CaptionRenderError::from_windows("renderer_init", error))?
        };
        let mut renderer = Self {
            d2d_factory,
            dwrite_factory,
            diagnostic_stock: None,
            system_font_collection,
            font_fallback,
            font_resolver,
            bundled_font_collection,
            layout_engine,
            d2d_context,
            cache_outline_brush,
            cache_self_text_brush,
            cache_peer_text_brushes,
            speaker_divider_fill_brush,
            target_bitmap,
            texture,
            surface_width_px: initial_width,
            surface_height_px: initial_height,
            raster_scale: if geometry.is_some() { SCALE } else { 1. },
            viewport: Default::default(),
            caches: WindowsRendererCaches::default(),
            previous_layout: None,
            previous_debug_overlay_visible: false,
            frame_text_format_cache_hits: 0,
            frame_text_format_cache_misses: 0,
            font_warmup_attempts: 0,
            font_warmup_failures: 0,
            _d3d_device: device,
            d3d_context,
            outstanding_query: RefCell::new(None),
            readiness_enqueue_barrier: RefCell::new(None),
            presentation_backend,
            adapter_identity,
        };
        let warmup_stats = renderer.warm_up_cjk_fonts();
        renderer.font_warmup_attempts = warmup_stats.attempts;
        renderer.font_warmup_failures = warmup_stats.failures;
        Ok(renderer)
    }

    async fn prepare_frame_for_submission(
        &self,
        cancellation: &ReadinessCancellation,
    ) -> ReadinessOutcome {
        if cancellation.is_cancelled() {
            return ReadinessOutcome::Cancelled;
        }
        if self.outstanding_query.borrow().is_none() {
            let description = D3D11_QUERY_DESC {
                Query: D3D11_QUERY_EVENT,
                MiscFlags: 0,
            };
            let mut query: Option<ID3D11Query> = None;
            if let Err(error) =
                unsafe { self._d3d_device.CreateQuery(&description, Some(&mut query)) }
            {
                return ReadinessOutcome::NativeFailed(
                    crate::runtime_diagnostics::NativeFailure::new(
                        "gpu_query_create",
                        Some(error.code().0),
                    ),
                );
            }
            let Some(query) = query else {
                return ReadinessOutcome::Failed;
            };
            unsafe {
                self.d3d_context.End(&query);
                self.d3d_context.Flush();
            }
            self.outstanding_query.replace(Some(query));
        }
        if let Some((enqueued, release)) = self.readiness_enqueue_barrier.borrow_mut().take() {
            enqueued.notify_one();
            release.notified().await;
        }
        let deadline = Instant::now() + GPU_READINESS_TIMEOUT;
        let outcome = resolve_bounded_gpu_readiness(
            cancellation,
            || Instant::now() >= deadline,
            || {
                let query = self.outstanding_query.borrow();
                let Some(query) = query.as_ref() else {
                    return GpuReadinessProbe::Failed;
                };
                let mut ready = BOOL::default();
                let result = unsafe {
                    self.d3d_context.GetData(
                        query,
                        Some((&mut ready as *mut BOOL).cast()),
                        std::mem::size_of::<BOOL>() as u32,
                        D3D11_ASYNC_GETDATA_DONOTFLUSH.0 as u32,
                    )
                };
                if let Err(error) = result {
                    return GpuReadinessProbe::NativeFailed(
                        crate::runtime_diagnostics::NativeFailure::new(
                            "gpu_query_poll",
                            Some(error.code().0),
                        ),
                    );
                }
                if ready.as_bool() {
                    return GpuReadinessProbe::Ready;
                }
                GpuReadinessProbe::Pending
            },
        )
        .await;
        if matches!(
            outcome,
            ReadinessOutcome::Ready | ReadinessOutcome::Failed | ReadinessOutcome::NativeFailed(_)
        ) {
            self.outstanding_query.replace(None);
        }
        outcome
    }

    fn warm_up_cjk_fonts(&self) -> FontWarmupStats {
        let sizes = [
            ("primary", DEFAULT_FONT_SIZE_PX),
            ("secondary", DEFAULT_FONT_SIZE_PX * SECONDARY_FONT_SCALE),
        ];
        let mut attempts = 0u32;
        let mut failures = 0u32;

        for (language, sample) in CJK_WARMUP_SAMPLES {
            for (role, font_size_px) in sizes {
                attempts += 1;
                if let Err(_error) =
                    self.warm_up_cjk_text_format_layout(language, sample, role, font_size_px)
                {
                    failures += 1;
                }
            }
        }

        FontWarmupStats { attempts, failures }
    }

    fn warm_up_cjk_text_format_layout(
        &self,
        language: &str,
        sample: &str,
        _role: &str,
        font_size_px: f32,
    ) -> Result<(), CaptionRenderError> {
        let requested_style = self.font_resolver.resolve(Some(language), sample);
        let resolved_style =
            self.resolve_requested_text_style(&CaptionLayoutPolicy::default(), requested_style);
        let (text_format, _) = self.create_text_format_for_resolved_style(
            &resolved_style,
            font_size_px,
            DWRITE_WORD_WRAPPING_NO_WRAP,
        )?;
        let utf16: Vec<u16> = sample.encode_utf16().collect();
        let text_layout = unsafe {
            self.dwrite_factory
                .CreateTextLayout(&utf16, &text_format, 512.0, font_size_px * 1.5)
                .map_err(|error| CaptionRenderError::from_windows("draw", error))?
        };
        if let Ok(text_layout_2) = text_layout.cast::<IDWriteTextLayout2>() {
            unsafe {
                text_layout_2
                    .SetFontFallback(&self.font_fallback)
                    .map_err(|error| CaptionRenderError::from_windows("draw", error))?;
            }
        }
        let mut metrics = windows::Win32::Graphics::DirectWrite::DWRITE_TEXT_METRICS::default();
        unsafe {
            text_layout
                .GetMetrics(&mut metrics)
                .map_err(|error| CaptionRenderError::from_windows("draw", error))?;
        }
        Ok(())
    }

    fn cache_brush_for_channel(
        &self,
        channel: CaptionChannel,
        style: super::types::SpeakerStyle,
    ) -> ID2D1SolidColorBrush {
        match channel {
            CaptionChannel::SelfChannel => self.cache_self_text_brush.clone(),
            CaptionChannel::PeerChannel => {
                self.cache_peer_text_brushes[style.palette_index()].clone()
            }
        }
    }

    fn line_cache_key(
        &self,
        block: &ResolvedBlockLayout,
        line: &ResolvedLineLayout,
        role: LineRole,
    ) -> LineCacheKey {
        LineCacheKey {
            text: line.text.clone(),
            spacing: line.retained.as_ref().map(|r| r.spacing.clone()),
            role,
            style_key: line.style_key,
            channel: block.channel,
            speaker_style: block.speaker_style,
            block_variant: block.block_variant,
            font_size_key: (line.font_size_px * 100.0).round() as u32,
            content_width_key: block.content_width_px.round() as u32,
            text_scale_key: block.layout_cache_key.text_scale_key,
        }
    }

    fn block_cache_key(&self, block: &ResolvedBlockLayout) -> BlockCacheKey {
        block.block_cache_key()
    }

    fn cacheable_block(&self, block: &ResolvedBlockLayout) -> bool {
        block.main_offset_y_px == 0.0 && block.block_variant == CaptionBlockVariant::Finalized
    }

    fn draw_cached_command_list_with_state(
        &self,
        command_list: &windows::Win32::Graphics::Direct2D::ID2D1CommandList,
        origin_x: f32,
        origin_y: f32,
        opacity: f32,
        render_height_scale: f32,
    ) -> Result<(), CaptionRenderError> {
        let mut previous_transform = Matrix3x2::default();
        unsafe {
            self.d2d_context.GetTransform(&mut previous_transform);
        }
        let transform = Matrix3x2 {
            M11: 1.0,
            M12: 0.0,
            M21: 0.0,
            M22: render_height_scale,
            M31: origin_x,
            M32: origin_y,
        };
        let mut opacity_layer: Option<ID2D1Layer> = None;

        unsafe {
            self.d2d_context.SetTransform(&transform);
        }
        let draw_result = (|| {
            unsafe {
                if opacity < 1.0 - f32::EPSILON {
                    let layer = self
                        .d2d_context
                        .CreateLayer(None)
                        .map_err(|error| CaptionRenderError::from_windows("draw", error))?;
                    let layer_parameters = D2D1_LAYER_PARAMETERS1 {
                        contentBounds: D2D_RECT_F {
                            left: 0.0,
                            top: 0.0,
                            right: self.surface_width_px as f32,
                            bottom: self.surface_height_px as f32,
                        },
                        geometricMask: ManuallyDrop::new(None),
                        maskAntialiasMode: D2D1_ANTIALIAS_MODE_PER_PRIMITIVE,
                        maskTransform: identity_matrix(),
                        opacity,
                        opacityBrush: ManuallyDrop::new(None),
                        layerOptions: D2D1_LAYER_OPTIONS1_NONE,
                    };
                    self.d2d_context.PushLayer(&layer_parameters, &layer);
                    opacity_layer = Some(layer);
                }
                self.d2d_context.DrawImage(
                    command_list,
                    None,
                    None,
                    D2D1_INTERPOLATION_MODE_LINEAR,
                    D2D1_COMPOSITE_MODE_SOURCE_OVER,
                );
            }
            Ok(())
        })();

        unsafe {
            if opacity_layer.is_some() {
                self.d2d_context.PopLayer();
            }
            self.d2d_context.SetTransform(&previous_transform);
        }

        draw_result
    }

    fn build_cached_line_visual(
        &mut self,
        block: &ResolvedBlockLayout,
        line: &ResolvedLineLayout,
    ) -> Result<ID2D1CommandList, CaptionRenderError> {
        let channel = block.channel.unwrap_or(CaptionChannel::SelfChannel);
        let fill_brush = self.cache_brush_for_channel(channel, block.speaker_style);
        let outline_brush = self.cache_outline_brush.clone();
        unsafe {
            fill_brush.SetOpacity(1.0);
            outline_brush.SetOpacity(1.0);
        }
        let text_layout = if let Some(retained) = &line.retained {
            retained.layout.clone()
        } else {
            self.create_text_layout_for_line_style(
                &line.style,
                &line.text,
                line.font_size_px,
                block.content_width_px,
                super::layout::ordinary_paint_height(line.font_size_px),
            )?
        };
        render_text_layout_to_command_list(
            &self.d2d_context,
            &self.d2d_factory,
            &text_layout,
            &fill_brush,
            &outline_brush,
            outline_stroke_width_px(),
        )
    }

    fn cached_line_visual(
        &mut self,
        block: &ResolvedBlockLayout,
        line: &ResolvedLineLayout,
        key: &LineCacheKey,
        diagnostics: &mut RenderDiagnostics,
    ) -> Result<ID2D1CommandList, CaptionRenderError> {
        if let Some(cached) = self.caches.line_cache.get(key) {
            diagnostics.line_cache_hits += 1;
            return Ok(cached.clone());
        }
        diagnostics.line_cache_misses += 1;
        let cached = self.build_cached_line_visual(block, line)?;
        self.caches.line_cache.insert(key.clone(), cached.clone());
        Ok(cached)
    }

    fn prepared_line_visual(
        &self,
        prepared: &PreparedFrameVisuals,
        block: &ResolvedBlockLayout,
        line: &ResolvedLineLayout,
        role: LineRole,
    ) -> Result<ID2D1CommandList, CaptionRenderError> {
        let key = self.line_cache_key(block, line, role);
        prepared.lines.get(&key).cloned().ok_or_else(|| {
            CaptionRenderError::Draw(format!(
                "missing frame line visual for block={} role={role:?}",
                block.id
            ))
        })
    }

    fn build_cached_block_visual(
        &mut self,
        policy: &CaptionLayoutPolicy,
        block: &ResolvedBlockLayout,
        prepared: &PreparedFrameVisuals,
    ) -> Result<ID2D1CommandList, CaptionRenderError> {
        self.build_block_visual_with(policy, block, |role, line| {
            self.prepared_line_visual(prepared, block, line, role)
        })
    }

    fn build_block_visual_with(
        &self,
        policy: &CaptionLayoutPolicy,
        block: &ResolvedBlockLayout,
        visual: impl Fn(LineRole, &ResolvedLineLayout) -> Result<ID2D1CommandList, CaptionRenderError>,
    ) -> Result<ID2D1CommandList, CaptionRenderError> {
        let previous_target = unsafe { self.d2d_context.GetTarget().ok() };
        let command_list = unsafe {
            self.d2d_context
                .CreateCommandList()
                .map_err(|error| CaptionRenderError::from_windows("draw", error))?
        };
        unsafe {
            self.d2d_context.SetTarget(&command_list);
            self.d2d_context.BeginDraw();
        }

        let build_result = (|| {
            for (role, line) in block_lines(block) {
                if line.text.trim().is_empty() {
                    continue;
                }
                let cached = visual(role, line)?;
                let offset = Vector2 {
                    X: if line.retained.is_some() {
                        line.local_origin.0
                    } else {
                        policy.strip_horizontal_padding_px() as f32
                    },
                    Y: line.local_origin.1,
                };
                unsafe {
                    self.d2d_context.DrawImage(
                        &cached,
                        Some(&offset),
                        None,
                        D2D1_INTERPOLATION_MODE_LINEAR,
                        D2D1_COMPOSITE_MODE_SOURCE_OVER,
                    );
                }
            }
            Ok(())
        })();
        let end_draw_result = unsafe {
            self.d2d_context
                .EndDraw(None, None)
                .map_err(|error| CaptionRenderError::from_windows("draw", error))
        };
        unsafe {
            self.d2d_context.SetTarget(previous_target.as_ref());
        }

        match (build_result, end_draw_result) {
            (Err(error), _) => Err(error),
            (Ok(()), Err(error)) => Err(error),
            (Ok(()), Ok(())) => {
                unsafe {
                    command_list
                        .Close()
                        .map_err(|error| CaptionRenderError::from_windows("draw", error))?;
                }
                Ok(command_list)
            }
        }
    }

    fn cached_block_visual(
        &mut self,
        policy: &CaptionLayoutPolicy,
        block: &ResolvedBlockLayout,
        prepared: &PreparedFrameVisuals,
        diagnostics: &mut RenderDiagnostics,
    ) -> Result<ID2D1CommandList, CaptionRenderError> {
        let key = self.block_cache_key(block);
        if let Some(cached) = self.caches.block_cache.get(&key) {
            diagnostics.block_cache_hits += 1;
            return Ok(cached.clone());
        }
        diagnostics.block_cache_misses += 1;
        let cached = self.build_cached_block_visual(policy, block, prepared)?;
        self.caches.block_cache.insert(key, cached.clone());
        Ok(cached)
    }

    fn build_debug_overlay_visual(
        &mut self,
        policy: &CaptionLayoutPolicy,
        overlay: &CaptionDebugOverlay,
    ) -> Result<ID2D1CommandList, CaptionRenderError> {
        let label = overlay.label();
        let font_size_px = 34.0;
        let content_width_px = DEFAULT_SURFACE_WIDTH_PX as f32 - 96.0;
        let line_height_px = 44.0;

        let text_layout = self.create_text_layout(
            policy,
            label,
            font_size_px,
            content_width_px,
            line_height_px,
        )?;

        unsafe {
            self.cache_self_text_brush.SetOpacity(0.72);
            self.cache_outline_brush.SetOpacity(0.85);
        }

        let visual = render_text_layout_to_command_list(
            &self.d2d_context,
            &self.d2d_factory,
            &text_layout,
            &self.cache_self_text_brush,
            &self.cache_outline_brush,
            outline_stroke_width_px(),
        );
        unsafe {
            self.cache_self_text_brush.SetOpacity(1.0);
            self.cache_outline_brush.SetOpacity(1.0);
        }
        visual
    }

    fn draw_speaker_divider(&self, band: SpeakerDividerBand) {
        let rounded = |band: SpeakerDividerBand| {
            let radius = (band.bottom_px - band.top_px) * 0.5;
            D2D1_ROUNDED_RECT {
                rect: D2D_RECT_F {
                    left: band.left_px,
                    top: band.top_px,
                    right: band.right_px,
                    bottom: band.bottom_px,
                },
                radiusX: radius,
                radiusY: radius,
            }
        };
        unsafe {
            self.d2d_context.SetTransform(&identity_matrix());
            self.d2d_context
                .FillRoundedRectangle(&rounded(band), &self.cache_outline_brush);
            self.d2d_context
                .FillRoundedRectangle(&rounded(band.fill_band()), &self.speaker_divider_fill_brush);
        }
    }

    fn draw_debug_overlay_visual(&self, visual: &ID2D1CommandList) {
        let offset = Vector2 { X: 32.0, Y: 24.0 };
        unsafe {
            self.d2d_context.DrawImage(
                visual,
                Some(&offset),
                None,
                D2D1_INTERPOLATION_MODE_LINEAR,
                D2D1_COMPOSITE_MODE_SOURCE_OVER,
            );
        }
    }

    fn prepare_line_visuals(
        &mut self,
        layout: &ResolvedFrameLayout,
        diagnostics: &mut RenderDiagnostics,
    ) -> Result<PreparedFrameVisuals, CaptionRenderError> {
        let mut prepared = PreparedFrameVisuals::default();
        for block in &layout.visible_blocks {
            for (role, line) in block_lines(block) {
                if line.text.trim().is_empty() {
                    continue;
                }
                let key = self.line_cache_key(block, line, role);
                if prepared.lines.contains_key(&key) {
                    continue;
                }
                let visual = self
                    .cached_line_visual(block, line, &key, diagnostics)
                    .map_err(|error| prefix_render_error("line_cache_build", error))?;
                prepared.lines.insert(key, visual);
            }
        }
        Ok(prepared)
    }

    fn prepare_block_visuals(
        &mut self,
        policy: &CaptionLayoutPolicy,
        layout: &ResolvedFrameLayout,
        prepared: &mut PreparedFrameVisuals,
        diagnostics: &mut RenderDiagnostics,
    ) -> Result<(), CaptionRenderError> {
        for block in &layout.visible_blocks {
            if !self.cacheable_block(block) {
                continue;
            }
            let visual = self
                .cached_block_visual(policy, block, prepared, diagnostics)
                .map_err(|error| prefix_render_error("block_cache_build", error))?;
            prepared.blocks.insert(self.block_cache_key(block), visual);
        }
        Ok(())
    }

    fn record_cache_sizes(&self, diagnostics: &mut RenderDiagnostics) {
        diagnostics.text_format_cache_size = self.caches.text_format_cache.len();
        diagnostics.layout_cache_size = self.caches.layout_cache.len();
        diagnostics.line_cache_size = self.caches.line_cache.len();
        diagnostics.block_cache_size = self.caches.block_cache.len();
        diagnostics.text_format_cache_hits = self.frame_text_format_cache_hits;
        diagnostics.text_format_cache_misses = self.frame_text_format_cache_misses;
        diagnostics.font_warmup_attempts = self.font_warmup_attempts;
        diagnostics.font_warmup_failures = self.font_warmup_failures;
    }

    fn ensure_surface_size(&mut self, width: u32, height: u32) -> Result<(), CaptionRenderError> {
        if self.surface_width_px == width && self.surface_height_px == height {
            return Ok(());
        }
        let texture = create_target_texture(&self._d3d_device, width, height)?;
        let target_bitmap = create_target_bitmap(&self.d2d_context, &texture, false)?;
        unsafe {
            self.d2d_context.SetTarget(&target_bitmap);
        }
        self.target_bitmap = target_bitmap;
        self.texture = texture;
        self.surface_width_px = width;
        self.surface_height_px = height;
        self.previous_layout = None;
        Ok(())
    }

    fn draw_turn(
        &self,
        policy: &CaptionLayoutPolicy,
        block: &ResolvedBlockLayout,
        prepared: &PreparedFrameVisuals,
        local_top: Option<f32>,
    ) -> Result<(), CaptionRenderError> {
        if let Some(cached) = self
            .cacheable_block(block)
            .then(|| prepared.blocks.get(&self.block_cache_key(block)))
            .flatten()
        {
            return self.draw_cached_command_list_with_state(
                cached,
                block.bounds.left_px,
                local_top.unwrap_or(block.bounds.top_px),
                block.opacity,
                block.render_height_scale,
            );
        }
        self.draw_turn_lines(policy, block, local_top, |role, line| {
            self.prepared_line_visual(prepared, block, line, role)
        })
    }

    fn draw_turn_lines(
        &self,
        policy: &CaptionLayoutPolicy,
        block: &ResolvedBlockLayout,
        local_top: Option<f32>,
        visual: impl Fn(LineRole, &ResolvedLineLayout) -> Result<ID2D1CommandList, CaptionRenderError>,
    ) -> Result<(), CaptionRenderError> {
        let slide = block.main_offset_y_px;
        for (role, line) in block_lines(block).filter(|(_, line)| !line.text.trim().is_empty()) {
            let visual = visual(role, line)?;
            let y = local_top.map_or(line.origin_y, |top| {
                top + line.local_origin.1 * block.render_height_scale
            });
            let offset = if slide != 0. && block.moves_with_main(role) {
                slide
            } else {
                0.
            };
            let x = if line.retained.is_some() {
                line.origin_x
            } else {
                block.bounds.left_px + policy.strip_horizontal_padding_px() as f32
            };
            self.draw_cached_command_list_with_state(
                &visual,
                x,
                y + offset,
                block.opacity,
                block.render_height_scale,
            )?;
        }
        Ok(())
    }

    fn render(
        &mut self,
        policy: &CaptionLayoutPolicy,
        presentation: &CaptionPresentation,
        mut blocks: Vec<super::types::CaptionBlock>,
        width: u32,
        height: u32,
        debug_overlay: Option<CaptionDebugOverlay>,
        column: Option<Geometry>,
    ) -> Result<RenderedFrame, CaptionRenderError> {
        if self.layout_engine.diagnostic_guide_units.is_some()
            && (column.is_some() || debug_overlay.is_some())
        {
            return Err(CaptionRenderError::Draw(
                "guide diagnostics require a direct stock scene".into(),
            ));
        }
        let (pixel_width, pixel_height) = (
            (width as f32 * self.raster_scale).round() as u32,
            (height as f32 * self.raster_scale).round() as u32,
        );
        if let Some(geometry) = column {
            self.prepare_viewport(geometry)?;
        } else {
            self.ensure_surface_size(pixel_width, pixel_height)?;
        }
        if blocks.iter().any(|b| b.reading_eligible()) && blocks.iter().any(|b| !b.slot_assigned) {
            let count = blocks.len();
            let scale = presentation.text_scale;
            let region = self.layout_engine.reading_region(policy, scale);
            let geometry = (self.raster_scale == SCALE).then(|| Geometry::new(scale));
            for (i, b) in blocks
                .iter_mut()
                .enumerate()
                .filter(|(_, b)| !b.slot_assigned)
            {
                let peer = b.channel == Some(CaptionChannel::PeerChannel);
                let slot = if count == 1 { usize::from(peer) } else { i };
                b.slot_index = slot;
                b.slot_top_px = if b.reading_eligible() {
                    region.anchor(slot, count == 1 && !peer) as f32 / self.raster_scale
                } else if let Some(g) = geometry {
                    g.anchor(count, i, peer).1 as f32 / SCALE
                } else {
                    policy.ordinary_slot_top(slot, scale)
                };
                b.slot_assigned = true;
            }
        }
        self.frame_text_format_cache_hits = 0;
        self.frame_text_format_cache_misses = 0;
        let mut diagnostics = RenderDiagnostics::default();
        let cache = if let Some(units) = &self.layout_engine.diagnostic_guide_units {
            units.borrow_mut().clear();
            self.diagnostic_stock = None;
            None
        } else {
            Some((&mut self.caches.layout_cache, &mut diagnostics))
        };
        let layout = match policy.resolve_blocks_for_presentation_windows_cached(
            &blocks,
            width,
            height,
            presentation,
            &self.layout_engine,
            cache,
        ) {
            Ok(layout) => {
                diagnostics.directwrite_layout_success_count += 1;
                layout
            }
            Err(error) if blocks.iter().any(|b| b.reading_eligible()) => {
                return Err(CaptionRenderError::from_windows("reading_layout", error))
            }
            Err(_error) => {
                diagnostics.heuristic_layout_fallback_count += 1;
                policy.resolve_blocks_for_presentation(blocks, width, height, presentation)
            }
        };
        let layout = prepare_layout_for_render(&mut self.previous_layout, layout);
        diagnostics.style_bucket_source_counts = style_bucket_source_counts(&layout);
        let layout_has_drawable_text = resolved_layout_has_drawable_text(&layout);
        let debug_overlay = if layout_has_drawable_text {
            debug_overlay
        } else {
            None
        };
        let mut prepared = self.prepare_line_visuals(&layout, &mut diagnostics)?;
        self.prepare_block_visuals(policy, &layout, &mut prepared, &mut diagnostics)?;
        if let Some(geometry) = column {
            return self.prepare_column(
                policy,
                presentation,
                layout,
                prepared,
                diagnostics,
                geometry,
            );
        }
        let frame = self.draw_direct(
            policy,
            presentation,
            &layout,
            layout_has_drawable_text,
            diagnostics,
            debug_overlay,
            |w, block| w.draw_turn(policy, block, &prepared, None),
        )?;
        if self.layout_engine.diagnostic_guide_units.is_some() {
            self.diagnostic_stock = Some(Box::new((prepared, presentation.clone())));
        }
        Ok(frame)
    }

    fn draw_direct(
        &mut self,
        policy: &CaptionLayoutPolicy,
        presentation: &CaptionPresentation,
        layout: &ResolvedFrameLayout,
        layout_has_drawable_text: bool,
        mut diagnostics: RenderDiagnostics,
        debug_overlay: Option<CaptionDebugOverlay>,
        draw_turn: impl Fn(&Self, &ResolvedBlockLayout) -> Result<(), CaptionRenderError>,
    ) -> Result<RenderedFrame, CaptionRenderError> {
        let (width, pixel_width, pixel_height) = (
            layout.surface_width_px,
            self.surface_width_px,
            self.surface_height_px,
        );
        let debug_overlay_visual = debug_overlay
            .as_ref()
            .map(|overlay| self.build_debug_overlay_visual(policy, overlay))
            .transpose()?;
        let clear_alpha = effective_background_alpha(layout_has_drawable_text, presentation);
        let mut damage_band = layout.damage_band.unwrap_or(DamageBand {
            top_px: 0.0,
            bottom_px: layout.surface_height_px as f32,
        });
        let should_clear_debug_overlay_band =
            debug_overlay.is_some() || self.previous_debug_overlay_visible;
        if should_clear_debug_overlay_band {
            damage_band.top_px = damage_band.top_px.min(0.0);
            damage_band.bottom_px = damage_band
                .bottom_px
                .max(DEBUG_OVERLAY_DAMAGE_BOTTOM_PX.min(layout.surface_height_px as f32));
            diagnostics.debug_overlay_clear_count += 1;
        }
        if self.raster_scale != 1. {
            damage_band = DamageBand {
                top_px: 0.,
                bottom_px: pixel_height as f32 / self.raster_scale,
            };
        } else {
            damage_band.top_px = damage_band.top_px.floor().clamp(0., pixel_height as f32);
            damage_band.bottom_px = damage_band.bottom_px.ceil().clamp(0., pixel_height as f32);
        }
        let clip = D2D_RECT_F {
            left: 0.,
            top: damage_band.top_px,
            right: width as f32,
            bottom: damage_band.bottom_px,
        };
        unsafe {
            self.d2d_context.SetTarget(&self.target_bitmap);
            if self.raster_scale != 1. {
                self.d2d_context
                    .SetDpi(96. * self.raster_scale, 96. * self.raster_scale);
            }
            self.d2d_context.BeginDraw();
            self.d2d_context
                .PushAxisAlignedClip(&clip, D2D1_ANTIALIAS_MODE_PER_PRIMITIVE);
            self.d2d_context.Clear(Some(&D2D1_COLOR_F {
                r: 0.0,
                g: 0.0,
                b: 0.0,
                a: clear_alpha,
            }));
        }
        let render_result = (|| {
            for block in &layout.visible_blocks {
                if self.raster_scale == 1.
                    && !bounds_intersect_damage_band(block.rendered_visual_bounds(), damage_band)
                {
                    continue;
                }

                draw_turn(self, block)?;
            }
            if let Some(band) = layout
                .speaker_divider
                .filter(|band| bounds_intersect_damage_band(band.as_block_bounds(), damage_band))
            {
                self.draw_speaker_divider(band);
            }
            if let Some(debug_overlay_visual) = debug_overlay_visual.as_ref() {
                self.draw_debug_overlay_visual(debug_overlay_visual);
                diagnostics.debug_overlay_draw_count += 1;
            }
            self.record_cache_sizes(&mut diagnostics);
            let public_layout: CaptionLayoutResult = layout.clone().into();
            Ok(RenderedFrame {
                texture: TextureHandle::D3D11(self.texture.clone()),
                output: None,
                shift: 0.,
                data: FrameData::Direct(FrameInfo {
                    width: pixel_width,
                    height: pixel_height,
                    fully_transparent: !layout_has_drawable_text,
                    layout: public_layout,
                    diagnostics,
                    canonical_exception: false,
                    required_ink_rows: 0,
                    ink: (0, 0),
                    column_source_top: None,
                    turn_ink: [None, None],
                    debug_overlay,
                }),
            })
        })()
        .map_err(|error| prefix_render_error("frame_compose", error));
        unsafe {
            self.d2d_context.PopAxisAlignedClip();
        }
        let end_draw_result = unsafe {
            self.d2d_context
                .EndDraw(None, None)
                .map_err(|error| CaptionRenderError::from_windows("draw", error))
        };
        if self.raster_scale != 1. {
            unsafe { self.d2d_context.SetDpi(96.0, 96.0) };
        }

        match (render_result, end_draw_result) {
            (Err(error), _) => Err(error),
            (Ok(_), Err(error)) => Err(error),
            (Ok(frame), Ok(())) => {
                self.previous_debug_overlay_visible = frame.debug_overlay_label().is_some();
                Ok(frame)
            }
        }
    }

    fn create_text_format(
        &mut self,
        policy: &CaptionLayoutPolicy,
        text: &str,
        font_size_px: f32,
    ) -> Result<IDWriteTextFormat, CaptionRenderError> {
        let font_size_key = (font_size_px * 100.0).round() as u32;
        let resolved_style =
            self.text_format_style_for_available_collections(self.resolve_text_style(policy, text));
        self.cached_text_format_for_resolved_style(resolved_style, font_size_key, font_size_px)
    }

    fn create_text_format_for_line_style(
        &mut self,
        style: &TextStyleDescriptor,
        font_size_px: f32,
    ) -> Result<IDWriteTextFormat, CaptionRenderError> {
        let resolved_style = resolved_text_style_from_descriptor(style);
        let resolved_style = self.text_format_style_for_available_collections(resolved_style);
        let font_size_key = (font_size_px * 100.0).round() as u32;
        self.cached_text_format_for_resolved_style(resolved_style, font_size_key, font_size_px)
    }

    fn cached_text_format_for_resolved_style(
        &mut self,
        resolved_style: ResolvedTextStyle,
        font_size_key: u32,
        font_size_px: f32,
    ) -> Result<IDWriteTextFormat, CaptionRenderError> {
        let text_format_key = (resolved_style.style_key, font_size_key);
        if let Some(text_format) = self.caches.text_format_cache.get(&text_format_key).cloned() {
            self.frame_text_format_cache_hits += 1;
            return Ok(text_format);
        }
        self.frame_text_format_cache_misses += 1;
        let (text_format, actual_style_key) = self.create_text_format_for_resolved_style(
            &resolved_style,
            font_size_px,
            DWRITE_WORD_WRAPPING_NO_WRAP,
        )?;
        self.caches
            .text_format_cache
            .insert((actual_style_key, font_size_key), text_format.clone());
        Ok(text_format)
    }

    #[cfg(test)]
    fn text_format_cache_key_for_test(
        &self,
        policy: &CaptionLayoutPolicy,
        text: &str,
        font_size_px: f32,
    ) -> (TextStyleKey, u32) {
        (
            self.text_format_style_for_available_collections(self.resolve_text_style(policy, text))
                .style_key,
            (font_size_px * 100.0).round() as u32,
        )
    }

    #[cfg(test)]
    fn text_format_cache_key_for_line_test(
        &self,
        line: &ResolvedLineLayout,
    ) -> (TextStyleKey, u32) {
        let resolved_style = resolved_text_style_from_descriptor(&line.style);
        let resolved_style = self.text_format_style_for_available_collections(resolved_style);
        (
            resolved_style.style_key,
            (line.font_size_px * 100.0).round() as u32,
        )
    }

    fn create_text_format_for_resolved_style(
        &self,
        resolved_style: &ResolvedTextStyle,
        font_size_px: f32,
        word_wrapping: windows::Win32::Graphics::DirectWrite::DWRITE_WORD_WRAPPING,
    ) -> Result<(IDWriteTextFormat, TextStyleKey), CaptionRenderError> {
        match text_format_collection_route(
            resolved_style.source,
            self.bundled_font_collection.is_some(),
        ) {
            TextFormatCollectionRoute::FallbackToSystem => {
                let fallback_style = fallback_resolved_text_style_for_bucket_locale(
                    resolved_style.bucket,
                    resolved_style.locale.clone(),
                );
                return self.create_text_format_for_resolved_style(
                    &fallback_style,
                    font_size_px,
                    word_wrapping,
                );
            }
            TextFormatCollectionRoute::Bundled | TextFormatCollectionRoute::System => {}
        }

        let locale = utf16_null(&resolved_style.locale);
        let face_name = utf16_null(&resolved_style.family_name);
        let create_result = match text_format_collection_route(
            resolved_style.source,
            self.bundled_font_collection.is_some(),
        ) {
            TextFormatCollectionRoute::Bundled => {
                let collection = self
                    .bundled_font_collection
                    .as_ref()
                    .expect("bundled collection route requires bundled collection");
                unsafe {
                    self.dwrite_factory.CreateTextFormat(
                        PCWSTR::from_raw(face_name.as_ptr()),
                        collection.collection(),
                        resolved_style.weight,
                        DWRITE_FONT_STYLE_NORMAL,
                        DWRITE_FONT_STRETCH_NORMAL,
                        font_size_px,
                        PCWSTR::from_raw(locale.as_ptr()),
                    )
                }
            }
            TextFormatCollectionRoute::System => unsafe {
                self.dwrite_factory.CreateTextFormat(
                    PCWSTR::from_raw(face_name.as_ptr()),
                    None,
                    resolved_style.weight,
                    DWRITE_FONT_STYLE_NORMAL,
                    DWRITE_FONT_STRETCH_NORMAL,
                    font_size_px,
                    PCWSTR::from_raw(locale.as_ptr()),
                )
            },
            TextFormatCollectionRoute::FallbackToSystem => unreachable!(
                "FallbackToSystem route returns before DirectWrite text format creation"
            ),
        };
        let text_format = match create_result {
            Ok(text_format) => text_format,
            Err(_error) if resolved_style.source != FontSource::SystemFallbackSentinel => {
                let fallback = FontResolver::style_resolution_failure_fallback_for_bucket_locale(
                    resolved_style.bucket,
                    resolved_style.locale.clone(),
                );
                let fallback_style = resolved_text_style_from_resolved_font_style(fallback);
                return self.create_text_format_for_resolved_style(
                    &fallback_style,
                    font_size_px,
                    word_wrapping,
                );
            }
            Err(error) => return Err(CaptionRenderError::from_windows("draw", error)),
        };
        unsafe {
            text_format
                .SetWordWrapping(word_wrapping)
                .map_err(|error| CaptionRenderError::from_windows("draw", error))?;
            text_format
                .SetTextAlignment(DWRITE_TEXT_ALIGNMENT_CENTER)
                .map_err(|error| CaptionRenderError::from_windows("draw", error))?;
            if let Ok(text_format_1) = text_format.cast::<IDWriteTextFormat1>() {
                text_format_1
                    .SetFontFallback(&self.font_fallback)
                    .map_err(|error| CaptionRenderError::from_windows("draw", error))?;
            }
        }
        Ok((text_format, resolved_style.style_key))
    }

    fn create_text_layout(
        &mut self,
        policy: &CaptionLayoutPolicy,
        text: &str,
        font_size_px: f32,
        max_width_px: f32,
        max_height_px: f32,
    ) -> Result<IDWriteTextLayout, CaptionRenderError> {
        let text_format = self.create_text_format(policy, text, font_size_px)?;
        let utf16: Vec<u16> = text.encode_utf16().collect();
        let text_layout = unsafe {
            self.dwrite_factory
                .CreateTextLayout(&utf16, &text_format, max_width_px, max_height_px)
                .map_err(|error| CaptionRenderError::from_windows("draw", error))?
        };
        if let Ok(text_layout_2) = text_layout.cast::<IDWriteTextLayout2>() {
            unsafe {
                text_layout_2
                    .SetFontFallback(&self.font_fallback)
                    .map_err(|error| CaptionRenderError::from_windows("draw", error))?;
            }
        }
        Ok(text_layout)
    }

    fn create_text_layout_for_line_style(
        &mut self,
        style: &TextStyleDescriptor,
        text: &str,
        font_size_px: f32,
        max_width_px: f32,
        max_height_px: f32,
    ) -> Result<IDWriteTextLayout, CaptionRenderError> {
        let text_format = self.create_text_format_for_line_style(style, font_size_px)?;
        let utf16: Vec<u16> = text.encode_utf16().collect();
        let text_layout = unsafe {
            self.dwrite_factory
                .CreateTextLayout(&utf16, &text_format, max_width_px, max_height_px)
                .map_err(|error| CaptionRenderError::from_windows("draw", error))?
        };
        if let Ok(text_layout_2) = text_layout.cast::<IDWriteTextLayout2>() {
            unsafe {
                text_layout_2
                    .SetFontFallback(&self.font_fallback)
                    .map_err(|error| CaptionRenderError::from_windows("draw", error))?;
            }
        }
        Ok(text_layout)
    }

    fn resolve_text_style(&self, policy: &CaptionLayoutPolicy, text: &str) -> ResolvedTextStyle {
        let requested_style = self.font_resolver.resolve(None, text);
        self.resolve_requested_text_style(policy, requested_style)
    }

    fn text_format_style_for_available_collections(
        &self,
        resolved_style: ResolvedTextStyle,
    ) -> ResolvedTextStyle {
        if text_format_collection_route(
            resolved_style.source,
            self.bundled_font_collection.is_some(),
        ) == TextFormatCollectionRoute::FallbackToSystem
        {
            return fallback_resolved_text_style_for_bucket_locale(
                resolved_style.bucket,
                resolved_style.locale,
            );
        }
        resolved_style
    }

    #[cfg(test)]
    fn resolved_text_style_key_for_test(
        &self,
        policy: &CaptionLayoutPolicy,
        text: &str,
    ) -> TextStyleKey {
        self.resolve_text_style(policy, text).style_key
    }

    fn resolve_requested_text_style(
        &self,
        policy: &CaptionLayoutPolicy,
        requested_style: ResolvedFontStyle,
    ) -> ResolvedTextStyle {
        if requested_style.source == FontSource::BundledNotoMedium
            && self.bundled_font_collection.is_some()
        {
            let style_key = requested_style.style_key();
            return ResolvedTextStyle {
                family_name: requested_style.family_name.to_string(),
                weight: dwrite_weight(requested_style.weight),
                locale: requested_style.locale,
                source: requested_style.source,
                bucket: requested_style.bucket,
                style_key,
            };
        }

        for family_name in requested_style
            .system_fallback_families()
            .iter()
            .copied()
            .filter(|candidate| *candidate != "DirectWrite system fallback")
        {
            let family = match self.find_font_family(family_name) {
                Ok(Some(family)) => family,
                Ok(None) => continue,
                Err(_error) => {
                    break;
                }
            };
            let Some(weight) = (match resolve_family_weight(&family, policy) {
                Ok(weight) => weight,
                Err(_error) => {
                    break;
                }
            }) else {
                continue;
            };
            let weight_key = font_weight_from_dwrite_weight(weight);
            let style_key = TextStyleKey::from_parts(
                requested_style.bucket,
                FontSource::SystemFont,
                None,
                family_name,
                weight_key,
                &requested_style.locale,
            );
            return ResolvedTextStyle {
                family_name: family_name.to_string(),
                weight,
                locale: requested_style.locale,
                source: FontSource::SystemFont,
                bucket: requested_style.bucket,
                style_key,
            };
        }

        let fallback = FontResolver::style_resolution_failure_fallback(requested_style.bucket);
        let style_key = fallback.style_key();
        ResolvedTextStyle {
            family_name: fallback.family_name.to_string(),
            weight: dwrite_weight(fallback.weight),
            locale: fallback.locale,
            source: fallback.source,
            bucket: fallback.bucket,
            style_key,
        }
    }

    fn find_font_family(
        &self,
        family_name: &str,
    ) -> Result<Option<IDWriteFontFamily>, CaptionRenderError> {
        let family_name = utf16_null(family_name);
        let mut index = 0;
        let mut exists = false.into();
        unsafe {
            self.system_font_collection
                .FindFamilyName(
                    PCWSTR::from_raw(family_name.as_ptr()),
                    &mut index,
                    &mut exists,
                )
                .map_err(|error| CaptionRenderError::from_windows("draw", error))?;
            if !exists.as_bool() {
                return Ok(None);
            }
            self.system_font_collection
                .GetFontFamily(index)
                .map(Some)
                .map_err(|error| CaptionRenderError::from_windows("draw", error))
        }
    }
}

#[cfg(windows)]
fn d2d_color(color: (f32, f32, f32, f32)) -> D2D1_COLOR_F {
    D2D1_COLOR_F {
        r: color.0,
        g: color.1,
        b: color.2,
        a: color.3,
    }
}

#[cfg(windows)]
fn create_dwrite_factory() -> Result<IDWriteFactory, CaptionRenderError> {
    unsafe {
        DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED)
            .map_err(|error| CaptionRenderError::from_windows("renderer_init", error))
    }
}

#[cfg(windows)]
fn initialize_bundled_font_collection(
    factory: &IDWriteFactory,
) -> (FontResolver, Option<WindowsBundledFontCollection>) {
    let dirs = runtime_bundled_font_dirs()
        .map(Vec::from)
        .map_err(|error| format!("resolve bundled font runtime directory: {error}"));
    load_bundled_fonts(factory, dirs, system_ui_language_hint())
}

#[cfg(windows)]
fn dwrite_weight(weight: FontWeight) -> DWRITE_FONT_WEIGHT {
    match weight {
        FontWeight::Regular => DWRITE_FONT_WEIGHT_NORMAL,
        FontWeight::Medium => DWRITE_FONT_WEIGHT_MEDIUM,
        FontWeight::SemiBold => DWRITE_FONT_WEIGHT_SEMI_BOLD,
    }
}

#[cfg(windows)]
fn resolved_text_style_from_resolved_font_style(style: ResolvedFontStyle) -> ResolvedTextStyle {
    let style_key = style.style_key();
    ResolvedTextStyle {
        family_name: style.family_name.to_string(),
        weight: dwrite_weight(style.weight),
        locale: style.locale,
        source: style.source,
        bucket: style.bucket,
        style_key,
    }
}

#[cfg(windows)]
fn resolved_text_style_from_descriptor(style: &TextStyleDescriptor) -> ResolvedTextStyle {
    ResolvedTextStyle {
        family_name: style.family_name.clone(),
        weight: dwrite_weight(style.weight),
        locale: style.locale.clone(),
        source: style.source,
        bucket: style.bucket,
        style_key: style.style_key,
    }
}

#[cfg(windows)]
fn fallback_resolved_text_style_for_bucket_locale(
    bucket: super::font_resolver::FontLanguageBucket,
    locale: String,
) -> ResolvedTextStyle {
    resolved_text_style_from_resolved_font_style(
        FontResolver::style_resolution_failure_fallback_for_bucket_locale(bucket, locale),
    )
}

#[cfg(windows)]
fn font_weight_from_dwrite_weight(weight: DWRITE_FONT_WEIGHT) -> FontWeight {
    if weight == DWRITE_FONT_WEIGHT_SEMI_BOLD {
        FontWeight::SemiBold
    } else if weight == DWRITE_FONT_WEIGHT_MEDIUM {
        FontWeight::Medium
    } else {
        FontWeight::Regular
    }
}

#[cfg(windows)]
fn text_format_collection_route(
    source: FontSource,
    bundled_collection_available: bool,
) -> TextFormatCollectionRoute {
    match (source, bundled_collection_available) {
        (FontSource::BundledNotoMedium, true) => TextFormatCollectionRoute::Bundled,
        (FontSource::BundledNotoMedium, false) => TextFormatCollectionRoute::FallbackToSystem,
        _ => TextFormatCollectionRoute::System,
    }
}

#[cfg(all(windows, test))]
fn text_format_collection_route_for_test(
    source: FontSource,
    bundled_collection_available: bool,
) -> TextFormatCollectionRoute {
    text_format_collection_route(source, bundled_collection_available)
}

#[cfg(windows)]
fn get_system_font_collection(
    factory: &IDWriteFactory,
) -> Result<IDWriteFontCollection, CaptionRenderError> {
    let mut collection = None;
    unsafe {
        factory
            .GetSystemFontCollection(&mut collection, false)
            .map_err(|error| CaptionRenderError::from_windows("renderer_init", error))?;
    }
    collection.ok_or_else(|| CaptionRenderError::Init("system font collection missing".into()))
}

#[cfg(windows)]
fn create_d2d_factory() -> Result<ID2D1Factory1, CaptionRenderError> {
    unsafe {
        D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, None)
            .map_err(|error| CaptionRenderError::from_windows("renderer_init", error))
    }
}

#[cfg(windows)]
fn create_d3d_device(
    output_adapter: Option<&OpenVrOutputAdapter>,
) -> Result<(ID3D11Device, ID3D11DeviceContext, PresentationBackend), CaptionRenderError> {
    let feature_levels = [
        D3D_FEATURE_LEVEL_11_1,
        D3D_FEATURE_LEVEL_11_0,
        D3D_FEATURE_LEVEL_10_1,
        D3D_FEATURE_LEVEL_10_0,
    ];

    let adapter = output_adapter.and_then(OpenVrOutputAdapter::adapter);
    let driver_type = if adapter.is_some() {
        D3D_DRIVER_TYPE_UNKNOWN
    } else {
        D3D_DRIVER_TYPE_HARDWARE
    };
    create_d3d_device_for_driver(adapter, driver_type, &feature_levels)
        .map(|(device, context)| (device, context, PresentationBackend::D3d11Hardware))
}

#[cfg(windows)]
fn create_d3d_device_for_driver(
    adapter: Option<&IDXGIAdapter>,
    driver_type: windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE,
    feature_levels: &[windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL],
) -> Result<(ID3D11Device, ID3D11DeviceContext), CaptionRenderError> {
    let mut device = None;
    let mut context = None;

    unsafe {
        D3D11CreateDevice(
            adapter,
            driver_type,
            HMODULE::default(),
            D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            Some(feature_levels),
            D3D11_SDK_VERSION,
            Some(&mut device),
            None,
            Some(&mut context),
        )
        .map_err(|error| CaptionRenderError::from_windows("hardware_device", error))?;
    }

    let device =
        device.ok_or_else(|| CaptionRenderError::HardwareDevice("D3D11 device missing".into()))?;
    let context = context
        .ok_or_else(|| CaptionRenderError::HardwareDevice("D3D11 context missing".into()))?;
    Ok((device, context))
}

#[cfg(windows)]
fn renderer_adapter_identity(device: &ID3D11Device) -> Result<AdapterIdentity, CaptionRenderError> {
    let dxgi_device: IDXGIDevice = device
        .cast()
        .map_err(|error| CaptionRenderError::from_windows("renderer_init", error))?;
    let adapter = unsafe { dxgi_device.GetAdapter() }
        .map_err(|error| CaptionRenderError::from_windows("renderer_init", error))?;
    let description = unsafe { adapter.GetDesc() }
        .map_err(|error| CaptionRenderError::from_windows("renderer_init", error))?;
    Ok(AdapterIdentity::DxgiLuid {
        high: description.AdapterLuid.HighPart,
        low: description.AdapterLuid.LowPart,
    })
}

#[cfg(windows)]
fn create_target_texture(
    device: &ID3D11Device,
    width: u32,
    height: u32,
) -> Result<ID3D11Texture2D, CaptionRenderError> {
    let mut texture = None;
    let description = D3D11_TEXTURE2D_DESC {
        Width: width,
        Height: height,
        MipLevels: 1,
        ArraySize: 1,
        Format: DXGI_FORMAT_B8G8R8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: (D3D11_BIND_RENDER_TARGET.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
        CPUAccessFlags: 0,
        MiscFlags: 0,
    };

    unsafe {
        device
            .CreateTexture2D(&description, None, Some(&mut texture))
            .map_err(|error| CaptionRenderError::from_windows("renderer_init", error))?;
    }

    texture.ok_or_else(|| CaptionRenderError::Init("renderer texture missing".into()))
}

#[cfg(windows)]
fn create_target_bitmap(
    context: &ID2D1DeviceContext,
    texture: &ID3D11Texture2D,
    sampleable: bool,
) -> Result<ID2D1Bitmap1, CaptionRenderError> {
    let dxgi_surface: IDXGISurface = texture
        .cast()
        .map_err(|error| CaptionRenderError::from_windows("renderer_init", error))?;
    let bitmap_properties = D2D1_BITMAP_PROPERTIES1 {
        pixelFormat: D2D1_PIXEL_FORMAT {
            format: DXGI_FORMAT_B8G8R8A8_UNORM,
            alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED,
        },
        dpiX: 96.0,
        dpiY: 96.0,
        bitmapOptions: if sampleable {
            D2D1_BITMAP_OPTIONS_TARGET
        } else {
            D2D1_BITMAP_OPTIONS_TARGET | D2D1_BITMAP_OPTIONS_CANNOT_DRAW
        },
        colorContext: ManuallyDrop::new(None),
    };
    unsafe {
        context
            .CreateBitmapFromDxgiSurface(&dxgi_surface, Some(&bitmap_properties))
            .map_err(|error| CaptionRenderError::from_windows("renderer_init", error))
    }
}

#[cfg(windows)]
fn create_d2d_context(
    device: &ID3D11Device,
    factory: &ID2D1Factory1,
) -> Result<ID2D1DeviceContext, CaptionRenderError> {
    let dxgi_device: IDXGIDevice = device
        .cast()
        .map_err(|error| CaptionRenderError::from_windows("renderer_init", error))?;
    let d2d_device = unsafe {
        factory
            .CreateDevice(&dxgi_device)
            .map_err(|error| CaptionRenderError::from_windows("renderer_init", error))?
    };
    let d2d_context = unsafe {
        d2d_device
            .CreateDeviceContext(D2D1_DEVICE_CONTEXT_OPTIONS_NONE)
            .map_err(|error| CaptionRenderError::from_windows("renderer_init", error))?
    };
    Ok(d2d_context)
}

#[cfg(windows)]
fn identity_matrix() -> Matrix3x2 {
    Matrix3x2 {
        M11: 1.0,
        M12: 0.0,
        M21: 0.0,
        M22: 1.0,
        M31: 0.0,
        M32: 0.0,
    }
}

#[cfg(windows)]
fn prefix_render_error(stage: &str, error: CaptionRenderError) -> CaptionRenderError {
    match error {
        CaptionRenderError::Init(message) => {
            CaptionRenderError::Init(format!("{stage}: {message}"))
        }
        CaptionRenderError::HardwareDevice(message) => {
            CaptionRenderError::HardwareDevice(format!("{stage}: {message}"))
        }
        CaptionRenderError::Draw(message) => {
            CaptionRenderError::Draw(format!("{stage}: {message}"))
        }
        CaptionRenderError::Native(failure) => CaptionRenderError::Native(failure),
        extent @ CaptionRenderError::ScrollViewportExtent { .. } => extent,
    }
}

#[cfg(windows)]
fn block_lines(
    block: &ResolvedBlockLayout,
) -> impl Iterator<Item = (LineRole, &ResolvedLineLayout)> + '_ {
    block
        .primary_lines
        .iter()
        .chain(block.secondary_line.iter())
        .chain(&block.reading_lines)
        .map(|line| (line.role, line))
}

fn prepare_layout_for_render(
    previous_layout: &mut Option<ResolvedFrameLayout>,
    mut layout: ResolvedFrameLayout,
) -> ResolvedFrameLayout {
    layout.damage_band = compute_damage_band(previous_layout.as_ref(), &layout);
    *previous_layout = Some(layout.clone());
    layout
}

fn style_bucket_source_counts(layout: &ResolvedFrameLayout) -> Vec<StyleBucketSourceCount> {
    let mut counts = [[0u32; 3]; 8];
    for block in &layout.visible_blocks {
        for line in block
            .primary_lines
            .iter()
            .chain(block.secondary_line.iter())
            .chain(&block.reading_lines)
            .filter(|line| !line.text.trim().is_empty())
        {
            counts[bucket_index(line.style_key.bucket)][source_index(line.style_key.source)] += 1;
        }
    }

    let buckets = [
        FontLanguageBucket::General,
        FontLanguageBucket::Arabic,
        FontLanguageBucket::Devanagari,
        FontLanguageBucket::Thai,
        FontLanguageBucket::CjkKo,
        FontLanguageBucket::CjkJa,
        FontLanguageBucket::CjkZhHans,
        FontLanguageBucket::CjkZhHant,
    ];
    let sources = [
        FontSource::BundledNotoMedium,
        FontSource::SystemFont,
        FontSource::SystemFallbackSentinel,
    ];
    let mut out = Vec::new();
    for (bucket_i, bucket) in buckets.into_iter().enumerate() {
        for (source_i, source) in sources.into_iter().enumerate() {
            let count = counts[bucket_i][source_i];
            if count > 0 {
                out.push(StyleBucketSourceCount {
                    bucket,
                    source,
                    count,
                });
            }
        }
    }
    out
}

fn bucket_index(bucket: FontLanguageBucket) -> usize {
    match bucket {
        FontLanguageBucket::General => 0,
        FontLanguageBucket::Arabic => 1,
        FontLanguageBucket::Devanagari => 2,
        FontLanguageBucket::Thai => 3,
        FontLanguageBucket::CjkKo => 4,
        FontLanguageBucket::CjkJa => 5,
        FontLanguageBucket::CjkZhHans => 6,
        FontLanguageBucket::CjkZhHant => 7,
    }
}

fn source_index(source: FontSource) -> usize {
    match source {
        FontSource::BundledNotoMedium => 0,
        FontSource::SystemFont => 1,
        FontSource::SystemFallbackSentinel => 2,
    }
}

fn compute_damage_band(
    previous_layout: Option<&ResolvedFrameLayout>,
    next_layout: &ResolvedFrameLayout,
) -> Option<DamageBand> {
    let Some(previous_layout) = previous_layout else {
        return Some(DamageBand {
            top_px: 0.0,
            bottom_px: next_layout.surface_height_px as f32,
        });
    };

    if previous_layout.surface_width_px != next_layout.surface_width_px
        || previous_layout.surface_height_px != next_layout.surface_height_px
    {
        return Some(DamageBand {
            top_px: 0.0,
            bottom_px: next_layout.surface_height_px as f32,
        });
    }

    let previous = &previous_layout.visible_blocks;
    let next = &next_layout.visible_blocks;
    let mut block_damage: Option<DamageBand> = None;
    let mut add_bounds = |bounds: BlockBounds| {
        let band = block_damage.get_or_insert(DamageBand {
            top_px: bounds.top_px,
            bottom_px: bounds.bottom_px,
        });
        band.top_px = band.top_px.min(bounds.top_px);
        band.bottom_px = band.bottom_px.max(bounds.bottom_px);
    };
    for old in previous {
        match next.iter().find(|block| old.id == block.id) {
            Some(new)
                if old.visual_bounds == new.visual_bounds
                    && old.layout_cache_key == new.layout_cache_key =>
            {
                if old.main_offset_y_px != new.main_offset_y_px {
                    for bounds in old.rendered_main_bounds().chain(new.rendered_main_bounds()) {
                        add_bounds(bounds);
                    }
                }
            }
            Some(new) => {
                add_bounds(old.rendered_visual_bounds());
                add_bounds(new.rendered_visual_bounds());
            }
            None => add_bounds(old.rendered_visual_bounds()),
        }
    }
    for new in next {
        if !previous.iter().any(|block| block.id == new.id) {
            add_bounds(new.rendered_visual_bounds());
        }
    }
    let block_damage =
        block_damage.map(|band| expand_damage_band_for_render(band, next_layout.surface_height_px));
    let divider_damage = if previous_layout.speaker_divider != next_layout.speaker_divider {
        DamageBand::from_bounds(
            previous_layout
                .speaker_divider
                .iter()
                .chain(next_layout.speaker_divider.iter())
                .map(|band| band.as_block_bounds()),
        )
    } else {
        None
    };
    match (block_damage, divider_damage) {
        (Some(block), Some(divider)) => Some(DamageBand {
            top_px: block.top_px.min(divider.top_px),
            bottom_px: block.bottom_px.max(divider.bottom_px),
        }),
        (block, divider) => block.or(divider),
    }
}

fn expand_damage_band_for_render(damage_band: DamageBand, surface_height_px: u32) -> DamageBand {
    let surface_bottom_px = surface_height_px as f32;
    DamageBand {
        top_px: (damage_band.top_px - DAMAGE_BAND_SAFETY_MARGIN_PX).clamp(0.0, surface_bottom_px),
        bottom_px: (damage_band.bottom_px + DAMAGE_BAND_SAFETY_MARGIN_PX)
            .clamp(0.0, surface_bottom_px),
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
fn bounds_intersect_damage_band(bounds: BlockBounds, damage_band: DamageBand) -> bool {
    bounds.bottom_px >= damage_band.top_px && bounds.top_px <= damage_band.bottom_px
}

#[cfg(all(test, windows))]
#[path = "scroll_viewport_tests.rs"]
mod viewport_tests;

#[cfg(test)]
mod tests {

    #[cfg(windows)]
    fn texture_pixels(renderer: &super::WindowsCaptionRenderer) -> Vec<u8> {
        read_texture(renderer, &renderer.texture)
    }

    #[cfg(windows)]
    pub(super) fn read_texture(
        renderer: &super::WindowsCaptionRenderer,
        texture: &super::ID3D11Texture2D,
    ) -> Vec<u8> {
        use windows::Win32::Graphics::Direct3D11::{
            D3D11_CPU_ACCESS_READ, D3D11_MAPPED_SUBRESOURCE, D3D11_MAP_READ, D3D11_TEXTURE2D_DESC,
            D3D11_USAGE_STAGING,
        };
        unsafe {
            let mut description = D3D11_TEXTURE2D_DESC::default();
            texture.GetDesc(&mut description);
            description.Usage = D3D11_USAGE_STAGING;
            description.BindFlags = 0;
            description.CPUAccessFlags = D3D11_CPU_ACCESS_READ.0 as u32;
            description.MiscFlags = 0;
            let mut staging = None;
            renderer
                ._d3d_device
                .CreateTexture2D(&description, None, Some(&mut staging))
                .unwrap();
            let staging = staging.unwrap();
            renderer.d3d_context.CopyResource(&staging, texture);
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            renderer
                .d3d_context
                .Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))
                .unwrap();
            let mut pixels = Vec::new();
            for row in 0..description.Height as usize {
                pixels.extend_from_slice(std::slice::from_raw_parts(
                    (mapped.pData as *const u8).add(row * mapped.RowPitch as usize),
                    description.Width as usize * 4,
                ));
            }
            renderer.d3d_context.Unmap(&staging, 0);
            pixels
        }
    }

    #[cfg(windows)]
    #[test]
    fn windows_graphics_ordinary_outlined_bounds_contain_centered_ink_and_clear_damage() {
        let (width, height) = (2048_u32, 1056_u32);
        let policy = CaptionLayoutPolicy::default();
        let presentation = CaptionPresentation::default();
        let mut renderer = super::WindowsCaptionRenderer::new(None, None).unwrap();
        let mut reference = super::WindowsCaptionRenderer::new(None, None).unwrap();
        let cases = [
            ("READ", "en"),
            ("ٱلرَّحْمَٰنِ", "ar"),
            ("A\u{301}\u{301}\u{301}\u{301}\u{301}\u{301}", "en"),
            ("OK", "en"),
        ];
        for (i, (label, language)) in cases.into_iter().enumerate() {
            let block = CaptionBlock::new("label", label)
                .with_primary_language(language)
                .with_slot(0, 300.);
            let draw = |renderer: &mut super::WindowsCaptionRenderer| {
                renderer
                    .render(
                        &policy,
                        &presentation,
                        vec![block.clone()],
                        width,
                        height,
                        None,
                        None,
                    )
                    .unwrap()
            };
            let frame = draw(&mut renderer);
            assert_eq!(frame.diagnostics().directwrite_layout_success_count, 1);
            let [line] = &frame.layout().visible_blocks[0].primary_lines[..] else {
                panic!("expected one visible row for {label}")
            };
            assert_eq!(line.text, label);
            let b = line.visual_bounds;
            let bounds = [
                b.left_px.floor() as i32,
                b.top_px.floor() as i32,
                b.right_px.ceil() as i32,
                b.bottom_px.ceil() as i32,
            ];
            let pixels = texture_pixels(&renderer);
            let mut ink = [width as i32, height as i32, 0, 0];
            for (n, _) in pixels
                .chunks_exact(4)
                .enumerate()
                .filter(|(_, p)| p[3] != 0)
            {
                let (x, y) = ((n % width as usize) as i32, (n / width as usize) as i32);
                ink = [
                    ink[0].min(x),
                    ink[1].min(y),
                    ink[2].max(x + 1),
                    ink[3].max(y + 1),
                ];
            }
            assert!(ink[0] < ink[2] && ink[1] < ink[3], "missing {label}");
            if i == 2 {
                assert!(
                    ink[1] < 300,
                    "stacked accent did not overhang its slot: {ink:?}"
                );
            }
            assert!(
                (ink[0] + ink[2] - width as i32).abs() < line.font_size_px as i32,
                "not centered: {ink:?}"
            );
            assert!(
                bounds[0] <= ink[0]
                    && bounds[1] <= ink[1]
                    && ink[2] <= bounds[2]
                    && ink[3] <= bounds[3],
                "{label}: {bounds:?} excludes {ink:?}"
            );
            assert!(
                bounds
                    .into_iter()
                    .zip(ink)
                    .all(|(edge, actual)| edge.abs_diff(actual) <= 2),
                "{label}: {bounds:?} is not tight around {ink:?}"
            );
            if i != 0 {
                let band = frame.layout().damage_band.unwrap();
                assert!(band.bottom_px - band.top_px < height as f32);
                reference.previous_layout = None;
                draw(&mut reference);
                assert!(
                    pixels == texture_pixels(&reference),
                    "stale damage after replacement with {label}"
                );
            }
        }
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn windows_graphics_caption_motion_pixels() {
        for geometry in [None, Some(super::Geometry::new(1.))] {
            assert_caption_motion_pixels(geometry);
        }
    }

    #[cfg(windows)]
    fn assert_caption_motion_pixels(geometry: Option<super::Geometry>) {
        let policy = CaptionLayoutPolicy::default();
        let presentation = CaptionPresentation {
            speaker_divider: true,
            ..Default::default()
        };
        let mut renderer = super::WindowsCaptionRenderer::new(None, geometry).unwrap();
        let raster = renderer.raster_scale;
        let (width, height) = policy.surface_size_for_presentation(&presentation);
        let top = 40.0;
        let lower_top = top + policy.stable_block_height_px(true, 1.0) + 36.0;
        let blocks = vec![
            CaptionBlock::new("self:wrapped", "first row 日本語\nsecond row 한국어")
                .with_channel(CaptionChannel::SelfChannel)
                .with_secondary_text("stationary source", true)
                .with_slot(0, top),
            CaptionBlock::new("peer:source", "")
                .with_channel(CaptionChannel::PeerChannel)
                .with_secondary_text("secondary-only 日本語", true)
                .with_slot(1, lower_top),
        ];
        let baseline = renderer
            .render(
                &policy,
                &presentation,
                blocks.clone(),
                width,
                height,
                None,
                None,
            )
            .unwrap();
        let original_texture = baseline.texture_ptr();
        let baseline_pixels = texture_pixels(&renderer);
        let px = |dip: f32| (dip * raster).round() as usize;
        assert_eq!(
            (baseline.width() as usize, baseline.height() as usize),
            (px(width as f32), px(height as f32))
        );
        let shift = 6;
        let bands = [
            (px(48.), px(392.) + shift),
            (px(870.), baseline.height() as usize),
        ];
        let stride = baseline.width() as usize * 4;
        let band = baseline.layout().speaker_divider.unwrap();
        let x = px((band.left_px + band.right_px) * 0.5);
        let y = px((band.top_px + band.bottom_px) * 0.5);
        assert_eq!(
            &baseline_pixels[y * stride + x * 4..y * stride + x * 4 + 4],
            &[230, 230, 230, 255]
        );
        let secondary = baseline.layout().visible_blocks[0]
            .secondary_line
            .as_ref()
            .unwrap()
            .visual_bounds;
        assert!(
            baseline_pixels[px(secondary.top_px) * stride..px(secondary.bottom_px) * stride]
                .chunks_exact(4)
                .any(|p| p[3] == 255)
        );
        for (index, (start, end)) in bands.into_iter().enumerate() {
            let rest = &baseline.layout().visible_blocks[index];
            let font_size = if index == 0 {
                assert_eq!(rest.primary_lines.len(), 2);
                rest.primary_lines[0].font_size_px
            } else {
                rest.secondary_line.as_ref().unwrap().font_size_px
            };
            let mut moving = blocks.clone();
            moving[index].main_slide_remaining = shift as f32 / (raster * 0.09 * font_size);
            let moved = renderer
                .render(
                    &policy,
                    &presentation,
                    moving.clone(),
                    width,
                    height,
                    None,
                    None,
                )
                .unwrap();
            let damage = moved.layout().damage_band.unwrap();
            assert!(damage.bottom_px - damage.top_px < (height / 2) as f32);
            assert_eq!(moved.texture_ptr(), original_texture);
            assert_eq!(
                moved.layout().visible_blocks,
                baseline.layout().visible_blocks
            );
            assert_eq!(
                moved.layout().speaker_divider,
                baseline.layout().speaker_divider
            );
            assert_eq!(moved.diagnostics().line_cache_misses, 0);
            assert_eq!(moved.diagnostics().block_cache_hits, 1);
            let moved_pixels = texture_pixels(&renderer);
            renderer.previous_layout = None;
            renderer
                .render(&policy, &presentation, moving, width, height, None, None)
                .unwrap();
            let full_pixels = texture_pixels(&renderer);
            if moved_pixels != full_pixels {
                let width = moved.width();
                let height = moved.height();
                let mut extent = [width as usize, height as usize, 0, 0];
                let mut counts = [0usize; 3];
                let mut first = [None; 3];
                let mut strongest = (0, 0, 0, [[0u8; 4]; 3]);
                for (p, (partial, full)) in moved_pixels
                    .chunks_exact(4)
                    .zip(full_pixels.chunks_exact(4))
                    .enumerate()
                {
                    if partial == full {
                        continue;
                    }
                    let (x, y) = (p % width as usize, p / width as usize);
                    extent = [
                        extent[0].min(x),
                        extent[1].min(y),
                        extent[2].max(x + 1),
                        extent[3].max(y + 1),
                    ];
                    let y0 = y as f32;
                    let zone = if y0 + 1. <= damage.top_px || y0 >= damage.bottom_px {
                        0
                    } else if y0 < damage.top_px || y0 + 1. > damage.bottom_px {
                        1
                    } else {
                        2
                    };
                    let samples: [[u8; 4]; 3] = [
                        baseline_pixels[p * 4..p * 4 + 4].try_into().unwrap(),
                        partial.try_into().unwrap(),
                        full.try_into().unwrap(),
                    ];
                    counts[zone] += 1;
                    first[zone].get_or_insert((x, y, samples));
                    let delta = partial
                        .iter()
                        .zip(full)
                        .map(|(a, b)| a.abs_diff(*b))
                        .max()
                        .unwrap();
                    if delta > strongest.0 {
                        strongest = (delta, x, y, samples);
                    }
                }
                if let Some(dir) = std::env::var_os("PURIPULY_TRIAL_DIFF_EVIDENCE") {
                    let dir =
                        std::path::PathBuf::from(dir).join(format!("slide-damage-{width}-{index}"));
                    std::fs::create_dir_all(&dir).unwrap();
                    for (label, pixels) in [
                        ("baseline", &baseline_pixels),
                        ("partial", &moved_pixels),
                        ("full", &full_pixels),
                    ] {
                        std::fs::write(dir.join(format!("{label}.bgra")), pixels).unwrap();
                    }
                }
                panic!("slot {index}: damage draw differs from full draw; {width}x{height}, band={damage:?}, diff={extent:?}, counts[outside,edge,inside]={counts:?}, first[baseline,partial,full]={first:?}, strongest={strongest:?}, blocks={:?}, divider={:?}", moved.layout().visible_blocks, moved.layout().speaker_divider);
            }
            let mut expected = baseline_pixels.clone();
            let main_pixels = &baseline_pixels[start * stride..end * stride];
            assert!(main_pixels.iter().any(|byte| *byte != 0));
            expected[start * stride..end * stride].fill(0);
            let line_end = end - shift;
            assert!(
                baseline_pixels[line_end * stride..end * stride]
                    .iter()
                    .all(|byte| *byte == 0),
                "moving slot {index} needs at least {shift} transparent rows before the band end",
            );
            expected[(start + shift) * stride..end * stride]
                .copy_from_slice(&baseline_pixels[start * stride..line_end * stride]);
            if raster == 1. {
                let first_mismatch = moved_pixels.iter().zip(&expected).enumerate().find(
                    |(byte, (actual, expected))| {
                        let tolerance = u8::from((start..end).contains(&(byte / stride)));
                        actual.abs_diff(**expected) > tolerance
                    },
                );
                assert!(
                    first_mismatch.is_none(),
                    "slot {index}: unexpected pixel {first_mismatch:?}"
                );
            } else {
                assert!(
                    moved_pixels[..start * stride] == expected[..start * stride]
                        && moved_pixels[end * stride..] == expected[end * stride..],
                    "3072 slot {index}: stationary pixels changed"
                );
                let occupied_rows = |p: &[u8]| {
                    let mut rows = p[start * stride..end * stride]
                        .chunks_exact(stride)
                        .enumerate()
                        .filter_map(|(y, row)| row.chunks_exact(4).any(|p| p[3] != 0).then_some(y));
                    let first = rows.next().unwrap();
                    (first, rows.next_back().unwrap_or(first))
                };
                assert_eq!(
                    occupied_rows(&moved_pixels),
                    occupied_rows(&expected),
                    "3072 slot {index}: main ink did not move {shift} physical rows"
                );
            }

            let settled = renderer
                .render(
                    &policy,
                    &presentation,
                    blocks.clone(),
                    width,
                    height,
                    None,
                    None,
                )
                .unwrap();
            assert_eq!(settled.diagnostics().block_cache_hits, 2);
            assert!(
                texture_pixels(&renderer) == baseline_pixels,
                "motion damage left stale pixels in slot {index}"
            );
        }
        let mut outgoing = blocks;
        outgoing[1].main_slide_remaining = 1.0;
        renderer
            .render(&policy, &presentation, outgoing, width, height, None, None)
            .unwrap();
        let clear = renderer
            .render(
                &policy,
                &presentation,
                Vec::new(),
                width,
                height,
                None,
                None,
            )
            .unwrap();
        assert!(clear.is_fully_transparent());
        assert!(texture_pixels(&renderer).iter().all(|pixel| *pixel == 0));
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn windows_graphics_resized_surfaces_render_lower_text_and_clear_empty_frames() {
        let policy = CaptionLayoutPolicy::default();
        let mut renderer = super::WindowsCaptionRenderer::new(None, None).unwrap();
        for (scale, has_text) in [
            (1.0, true),
            (1.2, true),
            (1.0, false),
            (1.2, false),
            (1.2, false),
            (1.0, true),
            (1.0, false),
        ] {
            let presentation = CaptionPresentation {
                text_scale: scale,
                ..Default::default()
            };
            let (width, height) = policy.surface_size_for_presentation(&presentation);
            let blocks = if has_text {
                (0..2)
                    .map(|slot| {
                        CaptionBlock::new(format!("slot-{slot}"), "FIRST\nSECOND")
                            .with_secondary_text("THIRD", true)
                            .with_slot(slot, 40.0 + slot as f32 * (468.0 * scale + 36.0))
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let frame = renderer
                .render(&policy, &presentation, blocks, width, height, None, None)
                .unwrap();
            assert_eq!(
                renderer
                    .prepare_frame_for_submission(&ReadinessCancellation::default())
                    .await,
                ReadinessOutcome::Ready,
            );
            let pixels = texture_pixels(&renderer);
            assert_eq!(pixels.len(), width as usize * height as usize * 4);
            if has_text {
                for block in &frame.layout().visible_blocks {
                    for line in block
                        .primary_lines
                        .iter()
                        .chain(block.secondary_line.iter())
                    {
                        let start = line.origin_y as usize;
                        let end = (line.origin_y + line.font_size_px * 1.5) as usize;
                        assert!(end < height as usize);
                        let region = &pixels[start * width as usize * 4..end * width as usize * 4];
                        assert!(region.chunks_exact(4).any(|pixel| pixel[3] != 0));
                    }
                }
            } else {
                assert!(pixels.iter().all(|byte| *byte == 0));
            }
        }
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn windows_graphics_style_changes_repaint_both_rows_and_replay_identically() {
        use crate::renderer::SpeakerStyle;

        let mut renderer = super::WindowsCaptionRenderer::new(None, None).unwrap();
        let mut previous_pixels = None;
        for (channel, style, rgb) in [
            (
                CaptionChannel::PeerChannel,
                SpeakerStyle::Gold,
                [255, 215, 0],
            ),
            (
                CaptionChannel::PeerChannel,
                SpeakerStyle::Cyan,
                [64, 219, 255],
            ),
            (
                CaptionChannel::PeerChannel,
                SpeakerStyle::Coral,
                [255, 127, 92],
            ),
            (
                CaptionChannel::PeerChannel,
                SpeakerStyle::Blue,
                [117, 147, 255],
            ),
            (
                CaptionChannel::PeerChannel,
                SpeakerStyle::Gray,
                [180, 180, 180],
            ),
            (
                CaptionChannel::SelfChannel,
                SpeakerStyle::Cyan,
                [255, 255, 255],
            ),
        ] {
            let block = CaptionBlock::new("same-block", "COLOR")
                .with_channel(channel)
                .with_speaker_style(style)
                .with_secondary_text("SECOND", true);
            for replay in 0..2 {
                let frame = renderer
                    .render(
                        &CaptionLayoutPolicy::default(),
                        &CaptionPresentation::default(),
                        vec![block.clone()],
                        super::DEFAULT_SURFACE_WIDTH_PX,
                        super::DEFAULT_SURFACE_HEIGHT_PX,
                        None,
                        None,
                    )
                    .unwrap();
                assert_eq!(
                    renderer
                        .prepare_frame_for_submission(&ReadinessCancellation::default())
                        .await,
                    ReadinessOutcome::Ready,
                );
                let pixels = texture_pixels(&renderer);
                let visible = &frame.layout().visible_blocks[0];
                let secondary = visible.secondary_line.as_ref().unwrap();
                for (origin_y, font_size) in [
                    (
                        visible.primary_lines[0].origin_y,
                        visible.primary_lines[0].font_size_px,
                    ),
                    (secondary.origin_y, secondary.font_size_px),
                ] {
                    let start = origin_y.max(0.0) as usize;
                    let end = (origin_y + font_size * 1.5)
                        .min(super::DEFAULT_SURFACE_HEIGHT_PX as f32)
                        as usize;
                    let width = super::DEFAULT_SURFACE_WIDTH_PX as usize;
                    let row = &pixels[start * width * 4..end * width * 4];
                    assert!(
                        row.chunks_exact(4).any(|pixel| {
                            pixel[3] > 245
                                && pixel[2].abs_diff(rgb[0]) < 8
                                && pixel[1].abs_diff(rgb[1]) < 8
                                && pixel[0].abs_diff(rgb[2]) < 8
                        }),
                        "missing {:?} {:?} text at y={origin_y}",
                        channel,
                        style
                    );
                }
                if replay == 1 {
                    assert_eq!(pixels, previous_pixels.take().unwrap());
                } else {
                    if let Some(previous) = &previous_pixels {
                        assert_ne!(&pixels, previous);
                    }
                    previous_pixels = Some(pixels);
                }
            }
        }
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn windows_graphics_speaker_divider_band_pixels_appear_and_clear() {
        use crate::renderer::SpeakerStyle;

        let mut renderer = super::WindowsCaptionRenderer::new(None, None).unwrap();
        let blocks = vec![
            CaptionBlock::new("upper", "EEEE")
                .with_channel(CaptionChannel::PeerChannel)
                .with_speaker_style(SpeakerStyle::Gray)
                .with_secondary_text("eeee", true)
                .with_slot(0, 40.0),
            CaptionBlock::new("lower", "FFFF")
                .with_channel(CaptionChannel::PeerChannel)
                .with_speaker_style(SpeakerStyle::Gray)
                .with_secondary_text("ffff", true)
                .with_slot(1, 544.0),
        ];
        let width = super::DEFAULT_SURFACE_WIDTH_PX as usize;
        let render = |renderer: &mut super::WindowsCaptionRenderer, speaker_divider: bool| {
            renderer
                .render(
                    &CaptionLayoutPolicy::default(),
                    &CaptionPresentation {
                        speaker_divider,
                        ..CaptionPresentation::default()
                    },
                    blocks.clone(),
                    super::DEFAULT_SURFACE_WIDTH_PX,
                    super::DEFAULT_SURFACE_HEIGHT_PX,
                    None,
                    None,
                )
                .unwrap()
        };
        let pixel = |pixels: &[u8], x: usize, y: usize| {
            let offset = (y * width + x) * 4;
            [
                pixels[offset + 2],
                pixels[offset + 1],
                pixels[offset],
                pixels[offset + 3],
            ]
        };

        render(&mut renderer, false);
        let before = texture_pixels(&renderer);
        for y in 515..538 {
            assert_eq!(pixel(&before, 2048, y)[3], 0, "row {y} before divider");
        }

        let frame = render(&mut renderer, true);
        let band = frame.layout().speaker_divider.unwrap();
        assert_eq!(
            (band.left_px, band.top_px, band.right_px, band.bottom_px),
            (1388.0, 520.0, 2708.0, 532.0)
        );
        let pixels = texture_pixels(&renderer);
        for x in [1400, 2048, 2690] {
            for y in [519, 532] {
                assert_eq!(pixel(&pixels, x, y)[3], 0, "outside row {y} at x={x}");
            }
            for y in [520, 521, 530, 531] {
                assert_eq!(
                    pixel(&pixels, x, y),
                    [0, 0, 0, 255],
                    "outline row {y} at x={x}"
                );
            }
            for y in 522..530 {
                assert_eq!(
                    pixel(&pixels, x, y),
                    [230, 230, 230, 255],
                    "fill row {y} at x={x}"
                );
            }
        }
        for y in [525, 526] {
            assert_eq!(pixel(&pixels, 1387, y)[3], 0, "left edge row {y}");
            assert_eq!(pixel(&pixels, 2708, y)[3], 0, "right edge row {y}");
            for x in [1389, 2706] {
                assert_eq!(pixel(&pixels, x, y), [0, 0, 0, 255], "end outline {x},{y}");
            }
            for x in [1388, 2707] {
                let [r, g, b, a] = pixel(&pixels, x, y);
                assert!(a > 200 && r == 0 && g == 0 && b == 0, "rounded end {x},{y}");
            }
        }

        let removed = render(&mut renderer, false);
        let damage_band = removed.layout().damage_band.unwrap();
        assert_eq!((damage_band.top_px, damage_band.bottom_px), (520.0, 532.0));
        let after = texture_pixels(&renderer);
        let differing = (0..after.len() / 4)
            .filter(|index| after[index * 4..index * 4 + 4] != before[index * 4..index * 4 + 4])
            .map(|index| (index % width, index / width))
            .collect::<Vec<_>>();
        assert!(
            differing.is_empty(),
            "{} pixels differ after divider removal, first {:?}",
            differing.len(),
            differing
                .iter()
                .take(8)
                .map(|(x, y)| (x, y, pixel(&before, *x, *y), pixel(&after, *x, *y)))
                .collect::<Vec<_>>()
        );
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn windows_graphics_cache_rejection_and_eviction_preserve_current_pixels_and_target() {
        use crate::renderer::cache::{BoundedLruCache, LayoutCache};
        for entries in [0, 1, 2] {
            let mut renderer = super::WindowsCaptionRenderer::new(None, None).unwrap();
            let mut reference = super::WindowsCaptionRenderer::new(None, None).unwrap();
            renderer.caches.layout_cache = LayoutCache::with_capacity(entries);
            renderer.caches.line_cache = BoundedLruCache::with_capacity(entries);
            renderer.caches.block_cache = BoundedLruCache::with_capacity(entries);
            let mut previous_target = None;
            let mut previous_pixels = None;
            for revision in 0..8 {
                let text = format!(
                    "revision {revision} 日本語 한국어 中文 {}",
                    "字幕 ".repeat(40)
                );
                let peer =
                    CaptionBlock::new("peer:one", if revision % 2 == 0 { "" } else { &text })
                        .with_channel(CaptionChannel::PeerChannel)
                        .with_variant(CaptionBlockVariant::Finalized)
                        .with_secondary_text(if revision % 2 == 0 { &text } else { "" }, true);
                let self_revision = revision / 2;
                let blocks = vec![
                    CaptionBlock::new("self:one", format!("self {self_revision} e\u{301} ☕"))
                        .with_channel(CaptionChannel::SelfChannel)
                        .with_variant(if self_revision % 2 == 0 {
                            CaptionBlockVariant::ActiveSelf
                        } else {
                            CaptionBlockVariant::Finalized
                        }),
                    peer,
                ];
                let frame = renderer
                    .render(
                        &CaptionLayoutPolicy::default(),
                        &CaptionPresentation::default(),
                        blocks.clone(),
                        super::DEFAULT_SURFACE_WIDTH_PX,
                        super::DEFAULT_SURFACE_HEIGHT_PX,
                        None,
                        None,
                    )
                    .unwrap();
                assert_eq!(
                    renderer
                        .prepare_frame_for_submission(&ReadinessCancellation::default())
                        .await,
                    ReadinessOutcome::Ready
                );
                let unchanged_reference = reference
                    .render(
                        &CaptionLayoutPolicy::default(),
                        &CaptionPresentation::default(),
                        blocks,
                        super::DEFAULT_SURFACE_WIDTH_PX,
                        super::DEFAULT_SURFACE_HEIGHT_PX,
                        None,
                        None,
                    )
                    .unwrap();
                assert_eq!(
                    reference
                        .prepare_frame_for_submission(&ReadinessCancellation::default())
                        .await,
                    ReadinessOutcome::Ready
                );
                assert_eq!(frame.layout(), unchanged_reference.layout());
                assert_eq!(frame.diagnostics().directwrite_layout_success_count, 1);
                let expected_hits = u32::from(entries == 2 && revision % 2 == 1);
                assert_eq!(frame.diagnostics().layout_cache_hits, expected_hits);
                assert_eq!(frame.diagnostics().layout_cache_misses, 2 - expected_hits);
                assert!(frame.diagnostics().layout_cache_size <= entries);
                assert!(frame.diagnostics().line_cache_size <= entries);
                assert!(frame.diagnostics().block_cache_size <= entries);
                if let Some(target) = previous_target {
                    assert_eq!(frame.texture_ptr(), target);
                }
                previous_target = Some(frame.texture_ptr());
                let pixels = texture_pixels(&renderer);
                assert_eq!(pixels, texture_pixels(&reference));
                if let Some(previous) = previous_pixels {
                    assert_ne!(pixels, previous);
                }
                previous_pixels = Some(pixels);
            }
        }
    }

    #[cfg(windows)]
    #[test]
    fn windows_graphics_ruby_layout_replays_retained_glyphs_after_intervening_plain_scene() {
        let renderer = super::WindowsCaptionRenderer::new(None, None).unwrap();
        let policy = CaptionLayoutPolicy::default();
        let presentation = CaptionPresentation::default();
        let mut plain = CaptionBlock::new("peer", "도쿄역에서 만나요.");
        plain.secondary_enabled = true;
        plain.secondary_text = "東京駅で会いましょう。".into();
        let mut annotated = plain.clone();
        annotated.readings = serde_json::from_value(serde_json::json!({"secondary_readings":[
            {"start":0,"end":2,"text":"東京","reading":"とうきょう","language":"ja","scheme":"furigana"},
            {"start":2,"end":3,"text":"駅","reading":"えき","language":"ja","scheme":"furigana"},
            {"start":3,"end":4,"text":"で"},
            {"start":4,"end":5,"text":"会","reading":"あ","language":"ja","scheme":"furigana"},
            {"start":5,"end":11,"text":"いましょう。"}
        ]})).unwrap();
        annotated
            .readings
            .validate(&annotated.primary_text, &annotated.secondary_text, true);
        let mut cache = crate::renderer::cache::LayoutCache::with_capacity(2);
        let mut retained = None;
        for (scene, block, hit) in [
            ("off", &plain, false),
            ("on", &annotated, false),
            ("off", &plain, true),
            ("on", &annotated, true),
        ] {
            let mut diagnostics = super::RenderDiagnostics::default();
            let start = std::time::Instant::now();
            let layout = policy
                .resolve_blocks_for_presentation_windows_cached(
                    std::slice::from_ref(block),
                    4096,
                    1400,
                    &presentation,
                    &renderer.layout_engine,
                    Some((&mut cache, &mut diagnostics)),
                )
                .unwrap();
            println!(
                "bundled DirectWrite layout-only scene={scene} hit={hit} elapsed={:?}",
                start.elapsed()
            );
            assert_eq!(diagnostics.layout_cache_hits, u32::from(hit));
            let readings = &layout.visible_blocks[0].reading_lines;
            if scene == "on" {
                assert_eq!(readings[0].text, "とうきょう えき あ");
                let actual = readings[0].retained.as_ref().unwrap().layout.clone();
                if let Some(first) = retained {
                    assert_eq!(actual, first);
                }
                retained = Some(actual);
            } else {
                assert!(readings.is_empty());
            }
        }
    }

    #[cfg(windows)]
    #[test]
    fn windows_graphics_large_drawing_bounds_are_not_a_memory_admission_limit() {
        let mut renderer = super::WindowsCaptionRenderer::new(None, None).unwrap();
        let policy = CaptionLayoutPolicy::default();
        let layout = policy
            .resolve_blocks_for_presentation_windows_cached(
                &[CaptionBlock::new("large", "hello")],
                4096,
                1056,
                &CaptionPresentation::default(),
                &renderer.layout_engine,
                None,
            )
            .unwrap();
        let mut block = layout.visible_blocks[0].clone();
        let mut line = block.primary_lines[0].clone();
        line.text = "W".repeat(80);
        line.font_size_px = 1024.0;
        let mut diagnostics = super::RenderDiagnostics::default();
        for channel in [CaptionChannel::SelfChannel, CaptionChannel::PeerChannel] {
            block.channel = Some(channel);
            for role in [LineRole::Primary, LineRole::Secondary] {
                let key = renderer.line_cache_key(&block, &line, role);
                let visual = renderer
                    .cached_line_visual(&block, &line, &key, &mut diagnostics)
                    .unwrap();
                let bounds = unsafe { renderer.d2d_context.GetImageLocalBounds(&visual) }.unwrap();
                let pixel_equivalent_bytes = f64::from(bounds.right - bounds.left)
                    * f64::from(bounds.bottom - bounds.top)
                    * 4.0;
                assert!(pixel_equivalent_bytes > 64.0 * 1024.0 * 1024.0);
                renderer
                    .cached_line_visual(&block, &line, &key, &mut diagnostics)
                    .unwrap();
            }
        }
        assert_eq!(diagnostics.line_cache_misses, 4);
        assert_eq!(diagnostics.line_cache_hits, 4);
    }

    use super::{prepare_layout_for_render, resolve_bounded_gpu_readiness, GpuReadinessProbe};
    use crate::presentation::{ReadinessCancellation, ReadinessOutcome};
    use crate::renderer::{
        BlockBounds, CaptionBlock, CaptionBlockVariant, CaptionChannel, CaptionLayoutPolicy,
        CaptionPresentation, FontLanguageBucket, FontResolver, FontSource, LayoutCacheKey,
        LineRole, ResolvedBlockLayout, ResolvedFrameLayout, ResolvedLineLayout, TextStyleKey,
        VisualBounds,
    };
    use std::cell::Cell;
    #[cfg(windows)]
    use std::time::Duration;

    fn style_key(language: &str) -> TextStyleKey {
        FontResolver::with_bundle_available()
            .resolve(Some(language), "漢字")
            .style_key()
    }

    #[tokio::test]
    async fn bounded_gpu_readiness_has_terminal_ready_timeout_cancelled_and_failed_outcomes() {
        let cancellation = ReadinessCancellation::default();
        let pending_polls = Cell::new(0usize);
        assert_eq!(
            resolve_bounded_gpu_readiness(
                &cancellation,
                || false,
                || {
                    pending_polls.set(pending_polls.get() + 1);
                    if pending_polls.get() < 3 {
                        GpuReadinessProbe::Pending
                    } else {
                        GpuReadinessProbe::Ready
                    }
                }
            )
            .await,
            ReadinessOutcome::Ready
        );
        assert_eq!(pending_polls.get(), 3);
        assert_eq!(
            resolve_bounded_gpu_readiness(&cancellation, || true, || GpuReadinessProbe::Pending)
                .await,
            ReadinessOutcome::TimedOut
        );
        let live_cancellation = ReadinessCancellation::default();
        let cancel_handle = live_cancellation.clone();
        let (outcome, ()) = tokio::join!(
            resolve_bounded_gpu_readiness(
                &live_cancellation,
                || false,
                || GpuReadinessProbe::Pending
            ),
            async move {
                tokio::task::yield_now().await;
                cancel_handle.cancel();
            }
        );
        assert_eq!(outcome, ReadinessOutcome::Cancelled);
        assert_eq!(
            resolve_bounded_gpu_readiness(&cancellation, || false, || GpuReadinessProbe::Failed)
                .await,
            ReadinessOutcome::Failed
        );
        #[cfg(windows)]
        assert_eq!(super::GPU_READINESS_TIMEOUT, Duration::from_millis(50));
    }

    fn layout_key(seed: &str) -> LayoutCacheKey {
        LayoutCacheKey {
            primary_text: seed.to_string(),
            secondary_text: String::new(),
            readings: Default::default(),
            primary_style_key: style_key("ko"),
            secondary_style_key: style_key("ja"),
            channel: Some(CaptionChannel::PeerChannel),
            speaker_style: crate::renderer::SpeakerStyle::Gray,
            block_variant: CaptionBlockVariant::Finalized,
            secondary_enabled: false,
            secondary_reserved: false,
            primary_font_size_key: 132,
            secondary_font_size_key: 82,
            content_width_key: 1024,
            text_scale_key: 1000,
        }
    }

    fn block(id: &str, top_px: f32, bottom_px: f32, key_seed: &str) -> ResolvedBlockLayout {
        let bounds = BlockBounds::new(100.0, top_px, 800.0, bottom_px);
        ResolvedBlockLayout {
            id: id.to_string(),
            layout_cache_key: layout_key(key_seed),
            channel: Some(CaptionChannel::PeerChannel),
            speaker_style: crate::renderer::SpeakerStyle::Gray,
            block_variant: CaptionBlockVariant::Finalized,
            primary_lines: Vec::new(),
            secondary_line: None,
            reading_lines: Vec::new(),
            secondary_reserved: false,
            bounds,
            visual_bounds: VisualBounds::new(
                bounds.left_px,
                bounds.top_px,
                bounds.right_px,
                bounds.bottom_px,
            ),
            content_width_px: 700.0,
            opacity: 1.0,
            render_offset_y_px: 0.0,
            render_height_scale: 1.0,
            main_offset_y_px: 0.0,
            truncated_primary: false,
            truncated_secondary: false,
        }
    }

    fn frame(blocks: Vec<ResolvedBlockLayout>, height_px: u32) -> ResolvedFrameLayout {
        ResolvedFrameLayout {
            visible_blocks: blocks,
            dropped_block_ids: Vec::new(),
            surface_width_px: 1024,
            surface_height_px: height_px,
            damage_band: None,
            speaker_divider: None,
        }
    }

    #[test]
    fn changed_damage_band_expands_and_clamps_to_surface() {
        for (case, height, old, new, expected) in [
            (
                "interior",
                500,
                (100.0, 200.0),
                (120.0, 220.0),
                (68.0, 252.0),
            ),
            ("both edges", 40, (4.0, 16.0), (8.0, 24.0), (0.0, 40.0)),
            ("above", 100, (-120.0, -80.0), (-110.0, -90.0), (0.0, 0.0)),
            ("below", 100, (180.0, 220.0), (190.0, 230.0), (100.0, 100.0)),
        ] {
            let mut previous_layout =
                Some(frame(vec![block("peer:1", old.0, old.1, "old")], height));
            let rendered = prepare_layout_for_render(
                &mut previous_layout,
                frame(vec![block("peer:1", new.0, new.1, "new")], height),
            );
            let damage_band = rendered.damage_band.expect("changed block should damage");
            assert_eq!(
                (damage_band.top_px, damage_band.bottom_px),
                expected,
                "{case}"
            );
        }
    }

    #[test]
    fn first_damage_band_remains_full_surface() {
        let mut previous_layout = None;

        let rendered = prepare_layout_for_render(
            &mut previous_layout,
            frame(vec![block("peer:1", 100.0, 200.0, "new")], 500),
        );

        let damage_band = rendered.damage_band.expect("first frame should damage");
        assert_eq!(damage_band.top_px, 0.0);
        assert_eq!(damage_band.bottom_px, 500.0);
    }

    #[cfg(windows)]
    #[test]
    fn windows_graphics_production_font_resolver_applies_ui_language_hint_to_bundle_states() {
        let factory = super::create_dwrite_factory().unwrap();
        let fonts = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../src/puripuly_heart/data/fonts");
        let (available, collection) =
            super::load_bundled_fonts(&factory, Ok(vec![fonts]), Some("ja-JP".to_string()));
        assert!(collection.is_some());
        assert_eq!(
            available.resolve(None, "日本語").bucket,
            FontLanguageBucket::CjkJa
        );

        let (unavailable, collection) = super::load_bundled_fonts(
            &factory,
            Err("missing bundled fonts".to_string()),
            Some("zh-HK".to_string()),
        );
        assert!(collection.is_none());
        assert_eq!(
            unavailable.resolve(Some("x-madeup"), "繁體").bucket,
            FontLanguageBucket::CjkZhHant
        );
    }

    #[cfg(windows)]
    #[test]
    fn windows_graphics_line_cache_key_and_text_format_key_share_resolved_style_identity() {
        let renderer = super::WindowsCaptionRenderer::new(None, None)
            .expect("Windows caption renderer should initialize for style-key test");
        let policy = CaptionLayoutPolicy::default();
        let layout = policy
            .resolve_blocks_for_presentation_windows_cached(
                &[CaptionBlock::new("latin", "hello style identity")],
                3840,
                1024,
                &CaptionPresentation::default(),
                &renderer.layout_engine,
                None,
            )
            .expect("DirectWrite layout should initialize on Windows");

        let block = &layout.visible_blocks[0];
        let line = block
            .primary_lines
            .first()
            .expect("primary line should be present");
        let resolved_style_key = renderer.resolved_text_style_key_for_test(&policy, &line.text);
        let line_cache_key = renderer.line_cache_key(block, line, line.role);
        let text_format_key =
            renderer.text_format_cache_key_for_test(&policy, &line.text, line.font_size_px);

        assert_eq!(block.layout_cache_key.primary_style_key, resolved_style_key);
        assert_eq!(line.style_key, resolved_style_key);
        assert_eq!(line_cache_key.style_key, resolved_style_key);
        assert_eq!(text_format_key.0, resolved_style_key);
    }

    #[cfg(windows)]
    #[test]
    fn windows_graphics_line_text_format_cache_key_uses_measured_line_style_without_reresolving_text(
    ) {
        let renderer = super::WindowsCaptionRenderer::new(None, None)
            .expect("Windows caption renderer should initialize for style-key test");
        let policy = CaptionLayoutPolicy::default();
        let resolved_line_style =
            FontResolver::with_bundle_unavailable("test style").resolve(Some("ja"), "日本語");
        let line_style_key = resolved_line_style.style_key();
        let line_style = crate::renderer::TextStyleDescriptor::from_parts(
            resolved_line_style.family_name,
            resolved_line_style.weight,
            resolved_line_style.locale,
            resolved_line_style.source,
            resolved_line_style.bucket,
            line_style_key,
        );
        let line = ResolvedLineLayout {
            retained: None,
            local_origin: (0.0, 0.0),
            text: "plain latin text".into(),
            role: LineRole::Primary,
            style_key: line_style_key,
            style: line_style,
            width_px: 120.0,
            origin_x: 0.0,
            origin_y: 0.0,
            font_size_px: 132.0,
            visual_bounds: VisualBounds::new(0.0, 0.0, 120.0, 150.0),
        };

        assert_ne!(
            renderer
                .text_format_cache_key_for_test(&policy, &line.text, line.font_size_px)
                .0,
            line.style_key,
            "test setup requires text-only re-resolution to differ from measured style"
        );
        assert_eq!(
            renderer.text_format_cache_key_for_line_test(&line).0,
            line.style_key
        );
    }

    #[cfg(windows)]
    #[test]
    fn bundled_source_without_collection_routes_to_system_fallback_before_text_format_creation() {
        assert_eq!(
            super::text_format_collection_route_for_test(FontSource::BundledNotoMedium, false),
            super::TextFormatCollectionRoute::FallbackToSystem
        );
        assert_eq!(
            super::text_format_collection_route_for_test(FontSource::BundledNotoMedium, true),
            super::TextFormatCollectionRoute::Bundled
        );
        assert_eq!(
            super::text_format_collection_route_for_test(FontSource::SystemFont, false),
            super::TextFormatCollectionRoute::System
        );
    }
}

#[cfg(windows)]
fn resolve_family_weight(
    family: &IDWriteFontFamily,
    policy: &CaptionLayoutPolicy,
) -> Result<Option<DWRITE_FONT_WEIGHT>, CaptionRenderError> {
    for weight in preferred_weight_chain(policy) {
        let font = unsafe {
            family
                .GetFirstMatchingFont(weight, DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL)
                .map_err(|error| CaptionRenderError::from_windows("draw", error))?
        };
        if unsafe { font.GetWeight() } == weight {
            return Ok(Some(weight));
        }
    }
    Ok(None)
}

#[cfg(windows)]
fn preferred_weight_chain(policy: &CaptionLayoutPolicy) -> Vec<DWRITE_FONT_WEIGHT> {
    policy
        .preferred_weights()
        .into_iter()
        .map(|weight| match weight {
            "Semibold" => DWRITE_FONT_WEIGHT_SEMI_BOLD,
            "Medium" => DWRITE_FONT_WEIGHT_MEDIUM,
            _ => DWRITE_FONT_WEIGHT_NORMAL,
        })
        .collect()
}

#[cfg(windows)]
fn utf16_null(value: &str) -> Vec<u16> {
    value.encode_utf16().chain(std::iter::once(0)).collect()
}
