use std::collections::{HashMap, VecDeque};
use std::hash::Hash;

#[cfg(windows)]
use windows::Win32::Graphics::Direct2D::ID2D1CommandList;
#[cfg(windows)]
use windows::Win32::Graphics::DirectWrite::IDWriteTextFormat;

#[cfg(windows)]
use super::font_resolver::TextStyleKey;
use super::types::{BlockBounds, LayoutCacheKey, LineRole, TextStyleDescriptor, VisualBounds};
#[cfg(windows)]
use super::types::{BlockCacheKey, LineCacheKey};

pub(crate) const TEXT_FORMAT_CACHE_CAP: usize = 16;
pub(crate) const LAYOUT_CACHE_CAP: usize = 64;
pub(crate) const LINE_CACHE_CAP: usize = 256;
pub(crate) const BLOCK_CACHE_CAP: usize = 128;

#[derive(Debug)]
pub(crate) struct BoundedLruCache<K, V> {
    capacity: usize,
    entries: HashMap<K, V>,
    recency: VecDeque<K>,
}

impl<K, V> BoundedLruCache<K, V>
where
    K: Clone + Eq + Hash,
{
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self {
            capacity,
            entries: HashMap::with_capacity(capacity),
            recency: VecDeque::with_capacity(capacity),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn contains_key(&self, key: &K) -> bool {
        self.entries.contains_key(key)
    }

    pub(crate) fn get(&mut self, key: &K) -> Option<&V> {
        if !self.entries.contains_key(key) {
            return None;
        }
        self.touch(key);
        self.entries.get(key)
    }

    pub(crate) fn insert(&mut self, key: K, value: V) {
        if self.capacity == 0 {
            return;
        }
        if self.entries.contains_key(&key) {
            self.entries.insert(key.clone(), value);
            self.touch(&key);
            return;
        }
        while self.entries.len() >= self.capacity {
            let Some(oldest_key) = self.recency.pop_front() else {
                break;
            };
            self.entries.remove(&oldest_key);
        }
        self.recency.push_back(key.clone());
        self.entries.insert(key, value);
    }

    fn touch(&mut self, key: &K) {
        self.recency.retain(|candidate| candidate != key);
        self.recency.push_back(key.clone());
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CachedLineLayoutTemplate {
    pub text: String,
    pub role: LineRole,
    pub style_key: super::font_resolver::TextStyleKey,
    pub style: TextStyleDescriptor,
    pub width_px: f32,
    pub origin_x: f32,
    pub origin_y: f32,
    pub font_size_px: f32,
    pub visual_bounds: VisualBounds,
    pub retained: Option<super::types::RetainedLine>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CachedBlockLayoutTemplate {
    pub primary_lines: Vec<CachedLineLayoutTemplate>,
    pub secondary_line: Option<CachedLineLayoutTemplate>,
    pub reading_lines: Vec<CachedLineLayoutTemplate>,
    pub secondary_reserved: bool,
    pub bounds: BlockBounds,
    pub visual_bounds: VisualBounds,
    pub content_width_px: f32,
    pub truncated_primary: bool,
    pub truncated_secondary: bool,
}

#[derive(Debug)]
pub(crate) struct LayoutCache {
    entries: BoundedLruCache<LayoutCacheKey, CachedBlockLayoutTemplate>,
}

impl Default for LayoutCache {
    fn default() -> Self {
        Self::with_capacity(LAYOUT_CACHE_CAP)
    }
}

impl LayoutCache {
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self {
            entries: BoundedLruCache::with_capacity(capacity),
        }
    }

    pub(crate) fn get(&mut self, key: &LayoutCacheKey) -> Option<&CachedBlockLayoutTemplate> {
        self.entries.get(key)
    }

    pub(crate) fn insert(&mut self, key: LayoutCacheKey, value: CachedBlockLayoutTemplate) {
        self.entries.insert(key, value);
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn contains_key(&self, key: &LayoutCacheKey) -> bool {
        self.entries.contains_key(key)
    }
}

#[cfg(windows)]
#[derive(Debug)]
pub(crate) struct WindowsRendererCaches {
    pub text_format_cache: BoundedLruCache<(TextStyleKey, u32), IDWriteTextFormat>,
    pub layout_cache: LayoutCache,
    pub line_cache: BoundedLruCache<LineCacheKey, ID2D1CommandList>,
    pub block_cache: BoundedLruCache<BlockCacheKey, ID2D1CommandList>,
}

#[cfg(windows)]
impl Default for WindowsRendererCaches {
    fn default() -> Self {
        Self {
            text_format_cache: BoundedLruCache::with_capacity(TEXT_FORMAT_CACHE_CAP),
            layout_cache: LayoutCache::default(),
            line_cache: BoundedLruCache::with_capacity(LINE_CACHE_CAP),
            block_cache: BoundedLruCache::with_capacity(BLOCK_CACHE_CAP),
        }
    }
}

