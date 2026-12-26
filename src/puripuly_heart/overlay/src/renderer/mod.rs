mod backend;
mod cache;
mod font_resolver;
pub(crate) mod glyph_run;
mod layout;
#[cfg(windows)]
mod signal;
mod types;

pub use backend::{CaptionRenderer, RenderedFrame, ScrollSource};
#[cfg(windows)]
pub(crate) use font_resolver::load_bundled_fonts;
pub(crate) use font_resolver::system_ui_language_hint;
#[cfg(windows)]
pub use font_resolver::WindowsBundledFontCollection;
pub use font_resolver::{
    bundled_font_dir_candidates, runtime_bundled_font_dirs, BundledFaceId, BundledFaceSet,
    FontFallbackReason, FontLanguageBucket, FontResolver, FontSource, FontWeight,
    ResolvedFontStyle, TextFamilyKey, TextLocaleKey, TextStyleKey, BUNDLED_FONT_FILE_NAMES,
};
pub use layout::CaptionLayoutPolicy;
pub(crate) use layout::ReadingRegion;
pub(crate) use types::has_drawable_caption_text;
pub use types::{
    BlockBounds, BlockCacheKey, CaptionBlock, CaptionBlockVariant, CaptionChannel,
    CaptionDebugOverlay, CaptionLayoutResult, CaptionLineLayout, CaptionPresentation,
    CaptionRenderError, DamageBand, LayoutCacheKey, LineCacheKey, LineRole, RenderDiagnostics,
    ResolvedBlockLayout, ResolvedFrameLayout, ResolvedLineLayout, SpeakerDividerBand, SpeakerStyle,
    StyleBucketSourceCount, TextStyleDescriptor, VisibleCaptionBlock, VisualBounds,
};
