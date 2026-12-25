//! Bounded offline SVG validation and CPU rasterization via `resvg`.

mod policy;

#[cfg(test)]
pub(crate) use policy::{ALLOWED_ATTRIBUTES, ALLOWED_ELEMENTS};

pub(crate) use bonsai_markdown_wire::{
    BITMAP_HEADER_BYTES as RASTER_HEADER_BYTES, BITMAP_MAGIC as RASTER_MAGIC,
};
pub use bonsai_markdown_wire::{MAX_RASTER_DIMENSION, MAX_RASTER_PIXELS, MAX_SVG_BYTES};
use std::{
    collections::VecDeque,
    hash::{DefaultHasher, Hash, Hasher},
    sync::{Arc, LazyLock, Mutex},
};

/// Maximum number of inline SVG images extracted per assistant message.
pub const MAX_SVG_IMAGES: usize = 8;
const MIN_INTRINSIC_DIM: f32 = 1.0e-3;
const MAX_INTRINSIC_DIM: f32 = 1.0e7;
const PARSE_TREE_CACHE_CAPACITY: usize = MAX_SVG_IMAGES;

/// Validates finite intrinsic SVG dimensions against the wire protocol bounds.
pub(crate) fn valid_intrinsic_dimensions(width: f32, height: f32) -> bool {
    (MIN_INTRINSIC_DIM..=MAX_INTRINSIC_DIM).contains(&width)
        && (MIN_INTRINSIC_DIM..=MAX_INTRINSIC_DIM).contains(&height)
}

const SANS_FONT_KEY: resvg::usvg::FontKey = resvg::usvg::FontKey(0);
const MONO_FONT_KEY: resvg::usvg::FontKey = resvg::usvg::FontKey(1);

struct EmbeddedFontResolver;

impl resvg::usvg::FontResolver for EmbeddedFontResolver {
    fn select_font(&self, font: &resvg::usvg::Font) -> Option<resvg::usvg::FontKey> {
        for family in font.families() {
            match family {
                resvg::usvg::FontFamily::Monospace => return Some(MONO_FONT_KEY),
                resvg::usvg::FontFamily::Named(name) if name.eq_ignore_ascii_case("hack") => {
                    return Some(MONO_FONT_KEY);
                }
                resvg::usvg::FontFamily::Named(name) if name.eq_ignore_ascii_case("ubuntu") => {
                    return Some(SANS_FONT_KEY);
                }
                resvg::usvg::FontFamily::SansSerif
                | resvg::usvg::FontFamily::Serif
                | resvg::usvg::FontFamily::Cursive
                | resvg::usvg::FontFamily::Fantasy => return Some(SANS_FONT_KEY),
                resvg::usvg::FontFamily::Named(_) => {}
            }
        }
        Some(SANS_FONT_KEY)
    }

    fn select_fallback(
        &self,
        _c: char,
        _font: &resvg::usvg::Font,
        used: &[resvg::usvg::FontKey],
    ) -> Option<resvg::usvg::FontKey> {
        [SANS_FONT_KEY, MONO_FONT_KEY]
            .into_iter()
            .find(|key| !used.contains(key))
    }

    fn load(&self, key: resvg::usvg::FontKey) -> Option<resvg::usvg::FontData> {
        match key {
            SANS_FONT_KEY => Some(resvg::usvg::FontData::new(
                epaint_default_fonts::UBUNTU_LIGHT,
                0,
            )),
            MONO_FONT_KEY => Some(resvg::usvg::FontData::new(
                epaint_default_fonts::HACK_REGULAR,
                0,
            )),
            _ => None,
        }
    }
}

static EMBEDDED_FONT_RESOLVER: EmbeddedFontResolver = EmbeddedFontResolver;

fn locked_options() -> Option<resvg::usvg::Options> {
    let default_size = resvg::usvg::Size::from_wh(100.0, 100.0)?;
    Some(resvg::usvg::Options {
        resources_dir: None,
        dpi: 96.0,
        font_family: "sans-serif".to_owned(),
        font_size: 12.0,
        languages: vec!["en".to_owned()],
        shape_rendering: resvg::usvg::ShapeRendering::GeometricPrecision,
        text_rendering: resvg::usvg::TextRendering::OptimizeLegibility,
        image_rendering: resvg::usvg::ImageRendering::OptimizeQuality,
        default_size,
        style_sheet: None,
        max_depth: policy::MAX_SVG_DEPTH,
    })
}

fn locked_resolvers() -> resvg::usvg::Resolvers<'static> {
    resvg::usvg::Resolvers {
        // Disallow all external or data-URI `<image>` resolution as defense in depth
        // behind `policy::validate_untrusted_xml` (which already rejects `<image>`).
        image_href: resvg::usvg::ImageHrefResolver {
            resolve_data: Box::new(|_, _, _, _| None),
            resolve_string: Box::new(|_, _, _| None),
        },
        font: &EMBEDDED_FONT_RESOLVER,
    }
}

struct CachedTree {
    hash: u64,
    svg: Box<str>,
    tree: Arc<resvg::usvg::Tree>,
}

struct ParseTreeCache {
    entries: VecDeque<CachedTree>,
}

impl ParseTreeCache {
    fn new() -> Self {
        Self {
            entries: VecDeque::with_capacity(PARSE_TREE_CACHE_CAPACITY),
        }
    }

    fn key_hash(svg: &str) -> u64 {
        let mut hasher = DefaultHasher::new();
        svg.hash(&mut hasher);
        hasher.finish()
    }

    fn get(&mut self, hash: u64, svg: &str) -> Option<Arc<resvg::usvg::Tree>> {
        let pos = self
            .entries
            .iter()
            .position(|entry| entry.hash == hash && &*entry.svg == svg)?;
        let entry = self.entries.remove(pos)?;
        let tree = Arc::clone(&entry.tree);
        self.entries.push_back(entry);
        Some(tree)
    }

    fn insert(
        &mut self,
        hash: u64,
        svg: &str,
        tree: Arc<resvg::usvg::Tree>,
    ) -> Arc<resvg::usvg::Tree> {
        if let Some(existing) = self.get(hash, svg) {
            return existing;
        }
        if self.entries.len() == PARSE_TREE_CACHE_CAPACITY {
            let _ = self.entries.pop_front();
        }
        self.entries.push_back(CachedTree {
            hash,
            svg: svg.into(),
            tree: Arc::clone(&tree),
        });
        tree
    }
}

static PARSE_TREE_CACHE: LazyLock<Mutex<ParseTreeCache>> =
    LazyLock::new(|| Mutex::new(ParseTreeCache::new()));

fn parse_validated_tree(trimmed: &str) -> Option<Arc<resvg::usvg::Tree>> {
    let xml = resvg::usvg::roxmltree::Document::parse_with_options(
        trimmed,
        resvg::usvg::roxmltree::ParsingOptions {
            allow_dtd: false,
            nodes_limit: policy::MAX_XML_NODES,
            entity_resolver: None,
        },
    )
    .ok()?;
    if !policy::validate_untrusted_xml(&xml) {
        return None;
    }
    let options = locked_options()?;
    let resolvers = locked_resolvers();
    let tree = resvg::usvg::Tree::from_xmltree(&xml, &options, &resolvers).ok()?;
    policy::validate_resolved_tree(&tree).then(|| Arc::new(tree))
}

fn parse_tree_with_cache(
    cache: &Mutex<ParseTreeCache>,
    svg: &str,
) -> Option<Arc<resvg::usvg::Tree>> {
    if svg.len() > MAX_SVG_BYTES {
        return None;
    }
    let trimmed = svg.trim();
    if trimmed.is_empty() {
        return None;
    }
    let hash = ParseTreeCache::key_hash(trimmed);
    {
        let mut guard = cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(cached) = guard.get(hash, trimmed) {
            return Some(cached);
        }
    }
    let parsed = parse_validated_tree(trimmed)?;
    let mut guard = cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Some(guard.insert(hash, trimmed, parsed))
}

pub(super) fn parse_tree(svg: &str) -> Option<Arc<resvg::usvg::Tree>> {
    parse_tree_with_cache(&PARSE_TREE_CACHE, svg)
}

#[cfg(test)]
pub(crate) fn parse_tree_cache_for_test_roundtrip(
    svgs: &[&str],
) -> Vec<Option<Arc<resvg::usvg::Tree>>> {
    let cache = Mutex::new(ParseTreeCache::new());
    svgs.iter()
        .map(|svg| parse_tree_with_cache(&cache, svg))
        .collect()
}

/// Validates SVG syntax/structure offline and returns finite positive `(width, height)`.
pub(crate) fn inspect(svg: &str) -> Option<(f32, f32)> {
    let tree = parse_tree(svg)?;
    let size = tree.size();
    let width = size.width();
    let height = size.height();
    valid_intrinsic_dimensions(width, height).then_some((width, height))
}

fn clamp_round_u16(value: f64, limit: u16) -> u16 {
    let mut low = 1_u16;
    let mut high = limit.max(1);
    while low < high {
        let mid = low + (high - low) / 2;
        if f64::from(mid) + 0.5 <= value {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    low
}

#[cfg(test)]
pub(crate) fn target_dimensions_for_test(
    intrinsic_w: f32,
    intrinsic_h: f32,
    max_width: u32,
    max_height: u32,
    max_pixels_limit: usize,
) -> Option<(u32, u32)> {
    target_dimensions(
        intrinsic_w,
        intrinsic_h,
        max_width,
        max_height,
        max_pixels_limit,
    )
}

fn target_dimensions(
    intrinsic_w: f32,
    intrinsic_h: f32,
    max_width: u32,
    max_height: u32,
    max_pixels_limit: usize,
) -> Option<(u32, u32)> {
    if !valid_intrinsic_dimensions(intrinsic_w, intrinsic_h) || max_width == 0 || max_height == 0 {
        return None;
    }
    let max_w = u16::try_from(max_width.min(MAX_RASTER_DIMENSION)).ok()?;
    let max_h = u16::try_from(max_height.min(MAX_RASTER_DIMENSION)).ok()?;
    let iw = f64::from(intrinsic_w);
    let ih = f64::from(intrinsic_h);
    let scale = (f64::from(max_w) / iw).min(f64::from(max_h) / ih);
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let mut w = clamp_round_u16(iw * scale, max_w);
    let mut h = clamp_round_u16(ih * scale, max_h);
    let max_pixels = u32::try_from(max_pixels_limit).ok()?;
    let pixels = usize::from(w).saturating_mul(usize::from(h));
    if pixels > max_pixels_limit {
        let shrink = (f64::from(max_pixels) / f64::from(u32::from(w) * u32::from(h))).sqrt();
        w = clamp_round_u16(f64::from(w) * shrink, max_w);
        h = clamp_round_u16(f64::from(h) * shrink, max_h);
        while usize::from(w).saturating_mul(usize::from(h)) > max_pixels_limit {
            if w >= h && w > 1 {
                w -= 1;
            } else if h > 1 {
                h -= 1;
            } else {
                break;
            }
        }
    }
    Some((u32::from(w), u32::from(h)))
}

fn failed_packet() -> Vec<u8> {
    let mut packet = Vec::with_capacity(RASTER_HEADER_BYTES);
    packet.extend_from_slice(RASTER_MAGIC);
    packet.extend_from_slice(&[0; RASTER_HEADER_BYTES - RASTER_MAGIC.len()]);
    packet
}

/// Renders bounded SVG source into an inert `BMG1` premultiplied RGBA8 packet.
///
/// Unrenderable or out-of-range inputs return a well-framed `ok = 0` packet so
/// the caller can fall back gracefully without tearing down the worker pipe.
#[must_use]
pub fn rasterize(svg: &str, max_width: u32, max_height: u32) -> Vec<u8> {
    rasterize_bounded(svg, max_width, max_height, MAX_RASTER_PIXELS)
}

#[cfg(test)]
pub(crate) fn rasterize_with_pixel_cap(
    svg: &str,
    max_width: u32,
    max_height: u32,
    max_pixels_limit: usize,
) -> Vec<u8> {
    rasterize_bounded(svg, max_width, max_height, max_pixels_limit)
}

fn rasterize_bounded(
    svg: &str,
    max_width: u32,
    max_height: u32,
    max_pixels_limit: usize,
) -> Vec<u8> {
    let Some(tree) = parse_tree(svg) else {
        return failed_packet();
    };
    let size = tree.size();
    let Some((width, height)) = target_dimensions(
        size.width(),
        size.height(),
        max_width,
        max_height,
        max_pixels_limit,
    ) else {
        return failed_packet();
    };
    let Some(w16) = u16::try_from(width).ok() else {
        return failed_packet();
    };
    let Some(h16) = u16::try_from(height).ok() else {
        return failed_packet();
    };
    let sx = f32::from(w16) / size.width();
    let sy = f32::from(h16) / size.height();
    if !sx.is_finite() || !sy.is_finite() || sx <= 0.0 || sy <= 0.0 {
        return failed_packet();
    }
    let Some(mut pixmap) = resvg::tiny_skia::Pixmap::new(width, height) else {
        return failed_packet();
    };
    resvg::render(
        &*tree,
        resvg::tiny_skia::Transform::from_scale(sx, sy),
        &mut pixmap.as_mut(),
    );
    let data = pixmap.data();
    let Some(packet_len) = RASTER_HEADER_BYTES.checked_add(data.len()) else {
        return failed_packet();
    };
    let mut packet = Vec::with_capacity(packet_len);
    packet.extend_from_slice(RASTER_MAGIC);
    packet.push(1);
    packet.extend_from_slice(&width.to_le_bytes());
    packet.extend_from_slice(&height.to_le_bytes());
    packet.extend_from_slice(data);
    packet
}
