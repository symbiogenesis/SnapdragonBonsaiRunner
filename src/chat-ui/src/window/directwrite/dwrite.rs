//! Native Windows DirectWrite shaping, system fallback, monitor ClearType
//! calibration, and subpixel-binned glyph rasterization.

#![allow(
    unsafe_code,
    reason = "Audited Windows DirectWrite COM boundary for native font loading, OpenType shaping, fallback, and ClearType glyph rasterization."
)]

use crate::window::{
    appearance::{self, LoadedFontFace},
    fnv1a64,
};
use std::{
    cell::RefCell, collections::HashMap, mem::ManuallyDrop, ops::Range, path::Path, ptr, rc::Rc,
    sync::Arc,
};
use windows::{
    Win32::{
        Foundation::{ERROR_INSUFFICIENT_BUFFER, HWND, RECT},
        Graphics::{
            DirectWrite::{
                DWRITE_FACTORY_TYPE_SHARED, DWRITE_FONT_AXIS_TAG_OPTICAL_SIZE,
                DWRITE_FONT_AXIS_TAG_WEIGHT, DWRITE_FONT_AXIS_VALUE, DWRITE_FONT_SIMULATIONS_NONE,
                DWRITE_FONT_SIMULATIONS_OBLIQUE, DWRITE_GLYPH_OFFSET, DWRITE_GLYPH_RUN,
                DWRITE_GRID_FIT_MODE_ENABLED, DWRITE_MEASURING_MODE_NATURAL,
                DWRITE_PIXEL_GEOMETRY_BGR, DWRITE_PIXEL_GEOMETRY_FLAT, DWRITE_PIXEL_GEOMETRY_RGB,
                DWRITE_RENDERING_MODE1_NATURAL_SYMMETRIC, DWRITE_SCRIPT_ANALYSIS,
                DWRITE_SHAPING_GLYPH_PROPERTIES, DWRITE_SHAPING_TEXT_PROPERTIES,
                DWRITE_TEXT_ANTIALIAS_MODE_CLEARTYPE, DWRITE_TEXT_ANTIALIAS_MODE_GRAYSCALE,
                DWRITE_TEXTURE_ALIASED_1x1, DWRITE_TEXTURE_CLEARTYPE_3x1, DWriteCreateFactory,
                IDWriteFactory, IDWriteFactory2, IDWriteFactory3, IDWriteFactory6, IDWriteFontFace,
                IDWriteFontFace5, IDWriteFontFallback1, IDWriteRenderingParams,
                IDWriteTextAnalyzer,
            },
            Gdi::{HMONITOR, MONITOR_DEFAULTTONEAREST, MonitorFromWindow},
        },
    },
    core::{HRESULT, HSTRING, Interface as _, PCWSTR, w},
};

const MAX_SHAPED_RUN_CACHE: usize = 8_192;
const INSUFFICIENT_BUFFER_HR: HRESULT = HRESULT::from_win32(ERROR_INSUFFICIENT_BUFFER.0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PixelGeometry {
    Rgb,
    Bgr,
    Flat,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct MonitorCalibration {
    pub(super) gamma: f32,
    pub(super) enhanced_contrast: f32,
    pub(super) clear_type_level: f32,
    pub(super) pixel_geometry: PixelGeometry,
}

impl Default for MonitorCalibration {
    fn default() -> Self {
        Self {
            gamma: 1.8,
            enhanced_contrast: 0.5,
            clear_type_level: 1.0,
            pixel_geometry: PixelGeometry::Rgb,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum FontSlot {
    Proportional,
    Semibold,
    Strong,
    Italic,
    StrongItalic,
    Monospace,
    CodeBlock,
    CodeItalic,
}

impl FontSlot {
    fn face_spec(self) -> Option<&'static LoadedFontFace> {
        let set = appearance::loaded_font_set();
        match self {
            Self::Proportional => set.reading.as_ref(),
            Self::Semibold => set.semibold.as_ref(),
            Self::Strong => set.strong.as_ref(),
            Self::Italic => set.italic.as_ref(),
            Self::StrongItalic => set.strong_italic.as_ref(),
            Self::Monospace => set.monospace.as_ref(),
            Self::CodeBlock => set.code_block.as_ref(),
            Self::CodeItalic => set.code_italic.as_ref(),
        }
    }

    const fn fallback_family_name(self) -> PCWSTR {
        match self {
            Self::Proportional
            | Self::Semibold
            | Self::Strong
            | Self::Italic
            | Self::StrongItalic => w!("Segoe UI"),
            Self::Monospace | Self::CodeBlock | Self::CodeItalic => w!("Consolas"),
        }
    }

    const fn uses_opsz(self) -> bool {
        matches!(
            self,
            Self::Proportional | Self::Semibold | Self::Strong | Self::Italic | Self::StrongItalic
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct FaceKey {
    slot: FontSlot,
    weight_q1: u16,
    opsz_q1: u16,
    synthetic_oblique: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum SubpixelBin {
    Zero = 0,
    One = 1,
    Two = 2,
    Three = 3,
}

impl SubpixelBin {
    pub(super) fn from_pos(pos_px: f32) -> (i32, Self) {
        let floor = pos_px.floor();
        let fract = pos_px - floor;
        let base_i32 = f32_to_i32_saturating(floor);
        if fract < 0.125 {
            (base_i32, Self::Zero)
        } else if fract < 0.375 {
            (base_i32, Self::One)
        } else if fract < 0.625 {
            (base_i32, Self::Two)
        } else if fract < 0.875 {
            (base_i32, Self::Three)
        } else {
            (base_i32.saturating_add(1), Self::Zero)
        }
    }

    pub(super) const fn as_float(self) -> f32 {
        match self {
            Self::Zero => 0.0,
            Self::One => 0.25,
            Self::Two => 0.50,
            Self::Three => 0.75,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct GlyphCacheKey {
    pub(super) face_id: u32,
    pub(super) glyph_id: u16,
    pub(super) em_size_q8: u16,
    pub(super) bin: SubpixelBin,
    pub(super) clear_type: bool,
}

pub(super) struct RasterizedGlyphRef<'a> {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) offset_x_px: i32,
    pub(super) offset_y_px: i32,
    pub(super) rgba8: &'a [u8],
}

#[derive(Clone, Copy, Debug)]
pub(super) enum ClusterShape {
    Glyphs {
        face_id: u32,
        em_size_px: f32,
        glyph_start: u32,
        glyph_end: u32,
    },
    FallbackToEpaint,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ShapedGlyphItem {
    pub(super) glyph_id: u16,
    pub(super) x_offset_px: f32,
    pub(super) y_offset_px: f32,
    pub(super) advance_px: f32,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ShapedCluster {
    pub(super) byte_start: usize,
    pub(super) byte_end: usize,
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "Retained for CJK fallback inspection in tests.")
    )]
    pub(super) is_cjk: bool,
    pub(super) shape: ClusterShape,
}

#[derive(Clone, Debug)]
pub(super) struct ShapedRun {
    pub(super) clusters: Box<[ShapedCluster]>,
    pub(super) glyphs: Box<[ShapedGlyphItem]>,
}

impl ShapedRun {
    pub(super) fn cluster_glyphs(&self, start: u32, end: u32) -> &[ShapedGlyphItem] {
        let Ok(start_idx) = usize::try_from(start) else {
            return &[];
        };
        let Ok(end_idx) = usize::try_from(end) else {
            return &[];
        };
        self.glyphs.get(start_idx..end_idx).unwrap_or(&[])
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ShapedRunCacheKey {
    face: FaceKey,
    em_size_q8: u16,
    text_hash: u64,
    text_len: usize,
}

#[allow(
    trivial_casts,
    clippy::ref_as_ptr,
    clippy::inline_always,
    reason = "windows-core COM implementation macro generates pointer casts and inline adapters."
)]
mod com_analysis {
    use super::*;
    use windows::Win32::Graphics::DirectWrite::{
        DWRITE_LINE_BREAKPOINT, DWRITE_READING_DIRECTION, DWRITE_READING_DIRECTION_LEFT_TO_RIGHT,
        IDWriteNumberSubstitution, IDWriteTextAnalysisSink, IDWriteTextAnalysisSink_Impl,
        IDWriteTextAnalysisSource, IDWriteTextAnalysisSource_Impl,
    };

    const EN_US_UTF16: PCWSTR = w!("en-US");

    #[windows_core::implement(IDWriteTextAnalysisSource)]
    pub(super) struct AnalysisSource {
        utf16: Vec<u16>,
        utf16_len: u32,
    }

    impl AnalysisSource {
        pub(super) fn new(utf16: Vec<u16>) -> Self {
            let utf16_len = u32::try_from(utf16.len()).unwrap_or(u32::MAX);
            Self { utf16, utf16_len }
        }
    }

    impl IDWriteTextAnalysisSource_Impl for AnalysisSource_Impl {
        fn GetTextAtPosition(
            &self,
            textposition: u32,
            textstring: *mut *mut u16,
            textlength: *mut u32,
        ) -> windows_core::Result<()> {
            if textstring.is_null() || textlength.is_null() {
                return Err(windows_core::Error::from_hresult(
                    windows::Win32::Foundation::E_POINTER,
                ));
            }
            let pos = usize::try_from(textposition).unwrap_or(usize::MAX);
            if pos >= self.utf16.len() {
                // SAFETY: Caller supplied valid out-pointers for DirectWrite text analysis.
                unsafe {
                    *textstring = ptr::null_mut();
                }
                // SAFETY: Caller supplied valid out-pointer for length.
                unsafe {
                    *textlength = 0;
                }
            } else {
                let ptr_slice = self.utf16[pos..].as_ptr().cast_mut();
                let rem = u32::try_from(self.utf16.len() - pos).unwrap_or(u32::MAX);
                // SAFETY: `self.utf16` lives for the synchronous `AnalyzeScript` / `MapCharacters` call.
                unsafe {
                    *textstring = ptr_slice;
                }
                // SAFETY: Caller supplied valid out-pointer for length.
                unsafe {
                    *textlength = rem;
                }
            }
            Ok(())
        }

        fn GetTextBeforePosition(
            &self,
            textposition: u32,
            textstring: *mut *mut u16,
            textlength: *mut u32,
        ) -> windows_core::Result<()> {
            if textstring.is_null() || textlength.is_null() {
                return Err(windows_core::Error::from_hresult(
                    windows::Win32::Foundation::E_POINTER,
                ));
            }
            let pos = usize::try_from(textposition).unwrap_or(self.utf16.len());
            let clamped = pos.min(self.utf16.len());
            if clamped == 0 {
                // SAFETY: Caller supplied valid out-pointer.
                unsafe {
                    *textstring = ptr::null_mut();
                }
                // SAFETY: Caller supplied valid out-pointer.
                unsafe {
                    *textlength = 0;
                }
            } else {
                let ptr_slice = self.utf16.as_ptr().cast_mut();
                let len_u32 = u32::try_from(clamped).unwrap_or(u32::MAX);
                // SAFETY: `self.utf16` lives for the synchronous call.
                unsafe {
                    *textstring = ptr_slice;
                }
                // SAFETY: Caller supplied valid out-pointer.
                unsafe {
                    *textlength = len_u32;
                }
            }
            Ok(())
        }

        fn GetParagraphReadingDirection(&self) -> DWRITE_READING_DIRECTION {
            DWRITE_READING_DIRECTION_LEFT_TO_RIGHT
        }

        fn GetLocaleName(
            &self,
            textposition: u32,
            textlength: *mut u32,
            localename: *mut *mut u16,
        ) -> windows_core::Result<()> {
            if textlength.is_null() || localename.is_null() {
                return Err(windows_core::Error::from_hresult(
                    windows::Win32::Foundation::E_POINTER,
                ));
            }
            let rem = self.utf16_len.saturating_sub(textposition);
            // SAFETY: Caller supplied valid out-pointer.
            unsafe {
                *textlength = rem;
            }
            // SAFETY: `EN_US_UTF16` has `'static` lifetime and is NUL-terminated.
            unsafe {
                *localename = EN_US_UTF16.as_ptr().cast_mut();
            }
            Ok(())
        }

        fn GetNumberSubstitution(
            &self,
            textposition: u32,
            textlength: *mut u32,
            numbersubstitution: windows_core::OutRef<'_, IDWriteNumberSubstitution>,
        ) -> windows_core::Result<()> {
            if textlength.is_null() {
                return Err(windows_core::Error::from_hresult(
                    windows::Win32::Foundation::E_POINTER,
                ));
            }
            let rem = self.utf16_len.saturating_sub(textposition);
            // SAFETY: Caller supplied valid out-pointer.
            unsafe {
                *textlength = rem;
            }
            let _ = numbersubstitution.write(None);
            Ok(())
        }
    }

    #[derive(Clone, Copy)]
    pub(super) struct ScriptRun {
        pub(super) start: u32,
        pub(super) len: u32,
        pub(super) analysis: DWRITE_SCRIPT_ANALYSIS,
    }

    #[windows_core::implement(IDWriteTextAnalysisSink)]
    pub(super) struct ScriptSink {
        runs: Rc<RefCell<Vec<ScriptRun>>>,
    }

    impl ScriptSink {
        pub(super) fn new(runs: Rc<RefCell<Vec<ScriptRun>>>) -> Self {
            Self { runs }
        }
    }

    impl IDWriteTextAnalysisSink_Impl for ScriptSink_Impl {
        fn SetScriptAnalysis(
            &self,
            textposition: u32,
            textlength: u32,
            scriptanalysis: *const DWRITE_SCRIPT_ANALYSIS,
        ) -> windows_core::Result<()> {
            if scriptanalysis.is_null() || textlength == 0 {
                return Ok(());
            }
            // SAFETY: DirectWrite passes a valid non-null `DWRITE_SCRIPT_ANALYSIS` pointer.
            let analysis = unsafe { *scriptanalysis };
            self.runs.borrow_mut().push(ScriptRun {
                start: textposition,
                len: textlength,
                analysis,
            });
            Ok(())
        }

        fn SetLineBreakpoints(
            &self,
            _textposition: u32,
            _textlength: u32,
            _linebreakpoints: *const DWRITE_LINE_BREAKPOINT,
        ) -> windows_core::Result<()> {
            Ok(())
        }

        fn SetBidiLevel(
            &self,
            _textposition: u32,
            _textlength: u32,
            _explicitlevel: u8,
            _resolvedlevel: u8,
        ) -> windows_core::Result<()> {
            Ok(())
        }

        fn SetNumberSubstitution(
            &self,
            _textposition: u32,
            _textlength: u32,
            _numbersubstitution: windows_core::Ref<'_, IDWriteNumberSubstitution>,
        ) -> windows_core::Result<()> {
            Ok(())
        }
    }
}

struct RegisteredFace {
    face5: IDWriteFontFace5,
    face_base: IDWriteFontFace,
    ascii_mask: u128,
}

impl RegisteredFace {
    fn has_char(&self, ch: char) -> bool {
        let code = u32::from(ch);
        if (0x20..=0x7E).contains(&code) {
            (self.ascii_mask & (1_u128 << code)) != 0
        } else {
            // SAFETY: `self.face5` is a valid `IDWriteFontFace5` (inherits `IDWriteFontFace3`).
            unsafe { self.face5.HasCharacter(code) }.as_bool()
        }
    }
}

#[derive(Default)]
struct ShapingScratch {
    char_entries: Vec<(usize, usize, char, usize, usize)>,
    utf16: Vec<u16>,
    cluster_map: Vec<u16>,
    text_props: Vec<DWRITE_SHAPING_TEXT_PROPERTIES>,
    glyph_indices: Vec<u16>,
    glyph_props: Vec<DWRITE_SHAPING_GLYPH_PROPERTIES>,
    advances: Vec<f32>,
    offsets: Vec<DWRITE_GLYPH_OFFSET>,
    raw_alpha: Vec<u8>,
    rgba_scratch: Vec<u8>,
}

pub(super) struct DirectWriteEngine {
    factory6: IDWriteFactory6,
    factory3: IDWriteFactory3,
    factory: IDWriteFactory,
    analyzer: IDWriteTextAnalyzer,
    fallback: Option<IDWriteFontFallback1>,
    rendering_params: IDWriteRenderingParams,
    calibration: MonitorCalibration,
    latin_script: DWRITE_SCRIPT_ANALYSIS,
    last_monitor: isize,
    faces_by_key: HashMap<FaceKey, u32>,
    faces_by_ptr: HashMap<usize, u32>,
    faces: Vec<RegisteredFace>,
    shaped_cache: ShapedRunCache,
    scratch: ShapingScratch,
}

struct ShapedRunCache {
    entries: HashMap<ShapedRunCacheKey, (u64, Arc<ShapedRun>)>,
    tick: u64,
}

// SAFETY: `factory6`/`factory3`/`factory`/`analyzer`/`fallback`/`rendering_params`
// and `IDWriteFontFace5`/`IDWriteFontFace` are created from `DWRITE_FACTORY_TYPE_SHARED`, which Microsoft
// documents as thread-safe; mutable caches are only accessed under external `&mut` or `Mutex`.
unsafe impl Send for DirectWriteEngine {}
// SAFETY: Shared access only reads immutable COM factories or is synchronized via external `Mutex`.
unsafe impl Sync for DirectWriteEngine {}

impl DirectWriteEngine {
    pub(super) fn new(hwnd: Option<isize>) -> Option<Self> {
        // SAFETY: `DWRITE_FACTORY_TYPE_SHARED` returns a process-shared DirectWrite factory.
        let factory6: IDWriteFactory6 =
            unsafe { DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED) }.ok()?;
        let factory3: IDWriteFactory3 = factory6.cast().ok()?;
        let factory: IDWriteFactory = factory6.cast().ok()?;
        // SAFETY: `factory` is a valid `IDWriteFactory`.
        let analyzer = unsafe { factory.CreateTextAnalyzer() }.ok()?;
        let fallback = factory6
            .cast::<IDWriteFactory2>()
            .ok()
            // SAFETY: `IDWriteFactory2` is valid.
            .and_then(|f2| unsafe { f2.GetSystemFontFallback() }.ok())
            .and_then(|fb| fb.cast::<IDWriteFontFallback1>().ok());

        let (rendering_params, calibration, last_monitor) =
            query_monitor_calibration(&factory, hwnd);
        let latin_script = query_latin_script_analysis(&analyzer);

        Some(Self {
            factory6,
            factory3,
            factory,
            analyzer,
            fallback,
            rendering_params,
            calibration,
            latin_script,
            last_monitor,
            faces_by_key: HashMap::new(),
            faces_by_ptr: HashMap::new(),
            faces: Vec::new(),
            shaped_cache: ShapedRunCache {
                entries: HashMap::new(),
                tick: 0,
            },
            scratch: ShapingScratch::default(),
        })
    }

    pub(super) const fn calibration(&self) -> MonitorCalibration {
        self.calibration
    }

    pub(super) fn refresh_calibration(&mut self, hwnd: Option<isize>, force: bool) -> bool {
        let monitor_handle = monitor_from_hwnd(hwnd);
        let monitor_bits = monitor_handle.map_or(0_isize, |h| h.0.addr().cast_signed());
        if !force && monitor_bits == self.last_monitor {
            return false;
        }
        let (params, cal, mon) = query_monitor_calibration(&self.factory, hwnd);
        let changed = cal != self.calibration;
        self.rendering_params = params;
        self.calibration = cal;
        self.last_monitor = mon;
        changed
    }

    fn register_face(&mut self, face5: IDWriteFontFace5) -> Option<u32> {
        let ptr_key = face5.as_raw().addr();
        if let Some(&id) = self.faces_by_ptr.get(&ptr_key) {
            return Some(id);
        }
        let face_base: IDWriteFontFace = face5.cast().ok()?;
        let mut ascii_mask = 0_u128;
        for code in 0x20_u32..=0x7E_u32 {
            // SAFETY: `face5` is a valid `IDWriteFontFace5` (inherits `IDWriteFontFace3`).
            if unsafe { face5.HasCharacter(code) }.as_bool() {
                ascii_mask |= 1_u128 << code;
            }
        }
        let id = u32::try_from(self.faces.len()).unwrap_or(u32::MAX);
        self.faces.push(RegisteredFace {
            face5,
            face_base,
            ascii_mask,
        });
        self.faces_by_ptr.insert(ptr_key, id);
        Some(id)
    }

    fn load_face_from_path(
        &self,
        path: &Path,
        weight: f32,
        opsz: f32,
        is_variable: bool,
        uses_opsz: bool,
        synthetic_oblique: bool,
    ) -> Option<IDWriteFontFace5> {
        let path_hstring = HSTRING::from(path.as_os_str());
        // SAFETY: `path_hstring` is a valid NUL-terminated UTF-16 path string.
        let font_file =
            unsafe { self.factory.CreateFontFileReference(&path_hstring, None) }.ok()?;
        let simulations = if synthetic_oblique {
            DWRITE_FONT_SIMULATIONS_OBLIQUE
        } else {
            DWRITE_FONT_SIMULATIONS_NONE
        };
        let mut axes: [DWRITE_FONT_AXIS_VALUE; 2] = [DWRITE_FONT_AXIS_VALUE::default(); 2];
        let axis_slice: &[DWRITE_FONT_AXIS_VALUE] = if is_variable {
            axes[0] = DWRITE_FONT_AXIS_VALUE {
                axisTag: DWRITE_FONT_AXIS_TAG_WEIGHT,
                value: weight,
            };
            if uses_opsz {
                axes[1] = DWRITE_FONT_AXIS_VALUE {
                    axisTag: DWRITE_FONT_AXIS_TAG_OPTICAL_SIZE,
                    value: opsz,
                };
                &axes[..2]
            } else {
                &axes[..1]
            }
        } else {
            &[]
        };
        // SAFETY: `font_file` and `axis_slice` live through `CreateFontFaceReference`.
        let face_ref = unsafe {
            self.factory6
                .CreateFontFaceReference(&font_file, 0, simulations, axis_slice)
        }
        .ok()?;
        // SAFETY: `face_ref` is a valid `IDWriteFontFaceReference1`.
        unsafe { face_ref.CreateFontFace() }.ok()
    }

    fn resolve_primary_face_id(
        &mut self,
        slot: FontSlot,
        weight: f32,
        opsz: f32,
        synthetic_oblique: bool,
    ) -> Option<u32> {
        let spec = slot.face_spec()?;
        let effective_weight = if weight > 0.0 {
            weight
        } else {
            spec.default_weight
        };
        let key = FaceKey {
            slot,
            weight_q1: quantize_half(effective_weight),
            opsz_q1: if spec.is_variable && slot.uses_opsz() {
                quantize_half(opsz.clamp(8.0, 36.0))
            } else {
                0
            },
            synthetic_oblique: synthetic_oblique && !spec.italic,
        };
        if let Some(&id) = self.faces_by_key.get(&key) {
            return Some(id);
        }
        let face = self.load_face_from_path(
            &spec.path,
            f32::from(key.weight_q1) * 0.5,
            if key.opsz_q1 > 0 {
                f32::from(key.opsz_q1) * 0.5
            } else {
                16.0
            },
            spec.is_variable,
            slot.uses_opsz(),
            key.synthetic_oblique,
        )?;
        let id = self.register_face(face)?;
        self.faces_by_key.insert(key, id);
        Some(id)
    }

    pub(super) fn shape_run(
        &mut self,
        slot: FontSlot,
        text: &str,
        em_size_px: f32,
        weight: f32,
        opsz: f32,
        synthetic_oblique: bool,
    ) -> Arc<ShapedRun> {
        if text.is_empty() {
            return Arc::new(ShapedRun {
                clusters: Box::new([]),
                glyphs: Box::new([]),
            });
        }
        let spec = slot.face_spec();
        let effective_weight = if weight > 0.0 {
            weight
        } else {
            spec.map_or(400.0, |s| s.default_weight)
        };
        let face_key = FaceKey {
            slot,
            weight_q1: quantize_half(effective_weight),
            opsz_q1: if spec.is_some_and(|s| s.is_variable) && slot.uses_opsz() {
                quantize_half(opsz.clamp(8.0, 36.0))
            } else {
                0
            },
            synthetic_oblique: synthetic_oblique && !spec.is_some_and(|s| s.italic),
        };
        let em_size_q8 = quantize_q8(em_size_px);
        let cache_key = ShapedRunCacheKey {
            face: face_key,
            em_size_q8,
            text_hash: fnv1a64(text.as_bytes()),
            text_len: text.len(),
        };
        self.shaped_cache.tick = self.shaped_cache.tick.wrapping_add(1);
        let tick = self.shaped_cache.tick;
        if let Some((last_tick, run)) = self.shaped_cache.entries.get_mut(&cache_key) {
            *last_tick = tick;
            return Arc::clone(run);
        }

        let primary_id =
            self.resolve_primary_face_id(slot, effective_weight, opsz, synthetic_oblique);
        let run = Arc::new(self.shape_run_uncached(
            slot,
            primary_id,
            text,
            em_size_px,
            f32::from(face_key.weight_q1) * 0.5,
            if face_key.opsz_q1 > 0 {
                f32::from(face_key.opsz_q1) * 0.5
            } else {
                16.0
            },
        ));

        if self.shaped_cache.entries.len() >= MAX_SHAPED_RUN_CACHE {
            let cutoff = self
                .shaped_cache
                .tick
                .saturating_sub(u64::try_from(MAX_SHAPED_RUN_CACHE / 2).unwrap_or(4096));
            self.shaped_cache
                .entries
                .retain(|_, (used_tick, _)| *used_tick >= cutoff);
            if self.shaped_cache.entries.len() >= MAX_SHAPED_RUN_CACHE {
                self.shaped_cache.entries.clear();
            }
        }
        self.shaped_cache.tick = self.shaped_cache.tick.wrapping_add(1);
        let tick = self.shaped_cache.tick;
        self.shaped_cache
            .entries
            .insert(cache_key, (tick, Arc::clone(&run)));
        run
    }

    fn shape_run_uncached(
        &mut self,
        slot: FontSlot,
        primary_id: Option<u32>,
        text: &str,
        em_size_px: f32,
        weight: f32,
        opsz: f32,
    ) -> ShapedRun {
        self.shape_run_uncached_impl(slot, primary_id, text, em_size_px, weight, opsz, true)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Internal shaping entry point supports disabling the ASCII fast path in parity tests."
    )]
    fn shape_run_uncached_impl(
        &mut self,
        slot: FontSlot,
        primary_id: Option<u32>,
        text: &str,
        em_size_px: f32,
        weight: f32,
        opsz: f32,
        allow_ascii_fast_path: bool,
    ) -> ShapedRun {
        self.scratch.char_entries.clear();
        self.scratch.utf16.clear();
        let mut buf_16 = [0_u16; 2];
        let mut all_printable_ascii = allow_ascii_fast_path;
        let mut ascii_used_mask = 0_u128;
        for (byte_start, ch) in text.char_indices() {
            let u16_start = self.scratch.utf16.len();
            let code = u32::from(ch);
            if (0x20..=0x7E).contains(&code) {
                ascii_used_mask |= 1_u128 << code;
                self.scratch
                    .utf16
                    .push(u16::try_from(code).unwrap_or_default());
            } else {
                all_printable_ascii = false;
                let encoded = ch.encode_utf16(&mut buf_16);
                self.scratch.utf16.extend_from_slice(encoded);
            }
            let u16_end = self.scratch.utf16.len();
            self.scratch.char_entries.push((
                byte_start,
                byte_start + ch.len_utf8(),
                ch,
                u16_start,
                u16_end,
            ));
        }

        let char_len = self.scratch.char_entries.len();
        let utf16_len = self.scratch.utf16.len();
        let mut clusters: Vec<ShapedCluster> = Vec::with_capacity(char_len);
        let mut glyphs: Vec<ShapedGlyphItem> = Vec::with_capacity(char_len);

        if all_printable_ascii
            && let Some(face_id) = primary_id
            && self
                .faces
                .get(usize::try_from(face_id).unwrap_or(usize::MAX))
                .is_some_and(|face| (face.ascii_mask & ascii_used_mask) == ascii_used_mask)
        {
            let latin_script = self.latin_script;
            self.shape_segment_into_clusters(
                face_id,
                em_size_px,
                0..utf16_len,
                0..char_len,
                &latin_script,
                &mut clusters,
                &mut glyphs,
            );
            return ShapedRun {
                clusters: clusters.into_boxed_slice(),
                glyphs: glyphs.into_boxed_slice(),
            };
        }

        let source_obj = com_analysis::AnalysisSource::new(self.scratch.utf16.clone());
        let source_iface: windows::Win32::Graphics::DirectWrite::IDWriteTextAnalysisSource =
            source_obj.into();
        let sink_runs = Rc::new(RefCell::new(Vec::new()));
        let sink_obj = com_analysis::ScriptSink::new(Rc::clone(&sink_runs));
        let sink_iface: windows::Win32::Graphics::DirectWrite::IDWriteTextAnalysisSink =
            sink_obj.into();
        let utf16_len_u32 = u32::try_from(utf16_len).unwrap_or(u32::MAX);
        // SAFETY: `source_iface` and `sink_iface` are valid COM objects for this call.
        let analyzed = unsafe {
            self.analyzer
                .AnalyzeScript(&source_iface, 0, utf16_len_u32, &sink_iface)
        }
        .is_ok();
        let script_runs = if analyzed {
            let borrowed = sink_runs.borrow();
            if borrowed.is_empty() {
                vec![com_analysis::ScriptRun {
                    start: 0,
                    len: utf16_len_u32,
                    analysis: DWRITE_SCRIPT_ANALYSIS::default(),
                }]
            } else {
                borrowed.clone()
            }
        } else {
            vec![com_analysis::ScriptRun {
                start: 0,
                len: utf16_len_u32,
                analysis: DWRITE_SCRIPT_ANALYSIS::default(),
            }]
        };

        let mut char_cursor = 0_usize;
        let fallback = self.fallback.clone();
        let base_family = slot.fallback_family_name();
        let axes = [
            DWRITE_FONT_AXIS_VALUE {
                axisTag: DWRITE_FONT_AXIS_TAG_WEIGHT,
                value: weight,
            },
            DWRITE_FONT_AXIS_VALUE {
                axisTag: DWRITE_FONT_AXIS_TAG_OPTICAL_SIZE,
                value: opsz,
            },
        ];

        // Partition by resolved font face across script runs.
        for s_run in script_runs {
            let s_start = usize::try_from(s_run.start).unwrap_or(0);
            let s_end = s_start
                .saturating_add(usize::try_from(s_run.len).unwrap_or(0))
                .min(utf16_len);
            let mut pos_u16 = s_start;
            while pos_u16 < s_end {
                while char_cursor < char_len && self.scratch.char_entries[char_cursor].4 <= pos_u16
                {
                    char_cursor += 1;
                }
                if char_cursor >= char_len {
                    break;
                }
                let ch = self.scratch.char_entries[char_cursor].2;
                let primary_has = primary_id.is_some_and(|id| {
                    self.faces
                        .get(usize::try_from(id).unwrap_or(usize::MAX))
                        .is_some_and(|face| face.has_char(ch))
                });

                let (seg_face_id, seg_end_u16, seg_em_size) = if primary_has {
                    let mut end_idx = char_cursor + 1;
                    while end_idx < char_len && self.scratch.char_entries[end_idx].3 < s_end {
                        let next_ch = self.scratch.char_entries[end_idx].2;
                        let ok = primary_id.is_some_and(|id| {
                            self.faces
                                .get(usize::try_from(id).unwrap_or(usize::MAX))
                                .is_some_and(|face| face.has_char(next_ch))
                        });
                        if !ok {
                            break;
                        }
                        end_idx += 1;
                    }
                    let end_u16 = self.scratch.char_entries[end_idx - 1].4.min(s_end);
                    (primary_id, end_u16, em_size_px)
                } else if let Some(fb) = &fallback {
                    let mut mapped_len = 0_u32;
                    let mut scale = 1.0_f32;
                    let mut mapped_face: Option<IDWriteFontFace5> = None;
                    let pos_u32 = u32::try_from(pos_u16).unwrap_or(u32::MAX);
                    let rem_u32 = u32::try_from(s_end - pos_u16).unwrap_or(0);
                    // SAFETY: All pointers and COM interfaces are valid for `MapCharacters`.
                    let res = unsafe {
                        fb.MapCharacters(
                            &source_iface,
                            pos_u32,
                            rem_u32,
                            None,
                            base_family,
                            &axes,
                            &raw mut mapped_len,
                            &raw mut scale,
                            &raw mut mapped_face,
                        )
                    };
                    let mapped_u16 = usize::try_from(mapped_len)
                        .unwrap_or(0)
                        .max(self.scratch.char_entries[char_cursor].4 - pos_u16);
                    let end_u16 = (pos_u16 + mapped_u16).min(s_end);
                    if res.is_ok()
                        && let Some(face) = mapped_face
                        && let Some(id) = self.register_face(face)
                    {
                        let scaled_em = if scale.is_finite() && scale > 0.1 && scale < 4.0 {
                            em_size_px * scale
                        } else {
                            em_size_px
                        };
                        (Some(id), end_u16, scaled_em)
                    } else {
                        (None, end_u16, em_size_px)
                    }
                } else {
                    (
                        None,
                        self.scratch.char_entries[char_cursor].4.min(s_end),
                        em_size_px,
                    )
                };

                let seg_chars_start = char_cursor;
                while char_cursor < char_len
                    && self.scratch.char_entries[char_cursor].4 <= seg_end_u16
                {
                    char_cursor += 1;
                }

                if let Some(face_id) = seg_face_id {
                    self.shape_segment_into_clusters(
                        face_id,
                        seg_em_size,
                        pos_u16..seg_end_u16,
                        seg_chars_start..char_cursor,
                        &s_run.analysis,
                        &mut clusters,
                        &mut glyphs,
                    );
                } else {
                    for &(b_start, b_end, ch, _, _) in
                        &self.scratch.char_entries[seg_chars_start..char_cursor]
                    {
                        clusters.push(ShapedCluster {
                            byte_start: b_start,
                            byte_end: b_end,
                            is_cjk: is_cjk(ch),
                            shape: ClusterShape::FallbackToEpaint,
                        });
                    }
                }

                pos_u16 = seg_end_u16.max(pos_u16 + 1);
            }
        }

        ShapedRun {
            clusters: clusters.into_boxed_slice(),
            glyphs: glyphs.into_boxed_slice(),
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Segment shaping passes explicit UTF-16 and char index ranges, script analysis, and output buffers."
    )]
    fn shape_segment_into_clusters(
        &mut self,
        face_id: u32,
        em_size_px: f32,
        u16_range: Range<usize>,
        char_range: Range<usize>,
        script: &DWRITE_SCRIPT_ANALYSIS,
        out: &mut Vec<ShapedCluster>,
        out_glyphs: &mut Vec<ShapedGlyphItem>,
    ) {
        let seg_u16_base = u16_range.start;
        let Some(registered) = self
            .faces
            .get(usize::try_from(face_id).unwrap_or(usize::MAX))
        else {
            for &(b_start, b_end, ch, _, _) in &self.scratch.char_entries[char_range] {
                out.push(ShapedCluster {
                    byte_start: b_start,
                    byte_end: b_end,
                    is_cjk: is_cjk(ch),
                    shape: ClusterShape::FallbackToEpaint,
                });
            }
            return;
        };
        let face_base = &registered.face_base;
        let scratch = &mut self.scratch;
        let seg_utf16 = &scratch.utf16[u16_range];
        let seg_chars = &scratch.char_entries[char_range];
        let text_len = seg_utf16.len();
        let Ok(text_len_u32) = u32::try_from(text_len) else {
            return;
        };
        if text_len_u32 == 0 || seg_chars.is_empty() {
            return;
        }

        let mut max_glyphs = text_len * 3 / 2 + 16;
        scratch.cluster_map.clear();
        scratch.cluster_map.resize(text_len, 0);
        scratch.text_props.clear();
        scratch
            .text_props
            .resize(text_len, DWRITE_SHAPING_TEXT_PROPERTIES::default());
        scratch.glyph_indices.clear();
        scratch.glyph_indices.resize(max_glyphs, 0);
        scratch.glyph_props.clear();
        scratch
            .glyph_props
            .resize(max_glyphs, DWRITE_SHAPING_GLYPH_PROPERTIES::default());
        let mut actual_glyph_count = 0_u32;

        let text_pcwstr = PCWSTR::from_raw(seg_utf16.as_ptr());
        loop {
            let max_u32 = u32::try_from(max_glyphs).unwrap_or(u32::MAX);
            // SAFETY: Buffers are sized to `text_len` and `max_glyphs` respectively.
            let res = unsafe {
                self.analyzer.GetGlyphs(
                    text_pcwstr,
                    text_len_u32,
                    face_base,
                    false,
                    false,
                    script,
                    w!("en-US"),
                    None,
                    None,
                    None,
                    0,
                    max_u32,
                    scratch.cluster_map.as_mut_ptr(),
                    scratch.text_props.as_mut_ptr(),
                    scratch.glyph_indices.as_mut_ptr(),
                    scratch.glyph_props.as_mut_ptr(),
                    &raw mut actual_glyph_count,
                )
            };
            match res {
                Ok(()) => break,
                Err(err)
                    if err.code() == INSUFFICIENT_BUFFER_HR && max_glyphs < text_len * 4 + 64 =>
                {
                    max_glyphs = (max_glyphs * 2).min(text_len * 4 + 64);
                    scratch.glyph_indices.resize(max_glyphs, 0);
                    scratch
                        .glyph_props
                        .resize(max_glyphs, DWRITE_SHAPING_GLYPH_PROPERTIES::default());
                }
                Err(_) => {
                    for &(b_start, b_end, ch, _, _) in seg_chars {
                        out.push(ShapedCluster {
                            byte_start: b_start,
                            byte_end: b_end,
                            is_cjk: is_cjk(ch),
                            shape: ClusterShape::FallbackToEpaint,
                        });
                    }
                    return;
                }
            }
        }

        let glyph_count = usize::try_from(actual_glyph_count).unwrap_or(0);
        if glyph_count == 0 {
            return;
        }
        scratch.advances.clear();
        scratch.advances.resize(glyph_count, 0.0_f32);
        scratch.offsets.clear();
        scratch
            .offsets
            .resize(glyph_count, DWRITE_GLYPH_OFFSET::default());
        // SAFETY: Output slices have length `glyph_count == actual_glyph_count`.
        let placed = unsafe {
            self.analyzer.GetGlyphPlacements(
                text_pcwstr,
                scratch.cluster_map.as_ptr(),
                scratch.text_props.as_mut_ptr(),
                text_len_u32,
                scratch.glyph_indices.as_ptr(),
                scratch.glyph_props.as_ptr(),
                actual_glyph_count,
                face_base,
                em_size_px,
                false,
                false,
                script,
                w!("en-US"),
                None,
                None,
                0,
                scratch.advances.as_mut_ptr(),
                scratch.offsets.as_mut_ptr(),
            )
        };
        if placed.is_err() {
            for &(b_start, b_end, ch, _, _) in seg_chars {
                out.push(ShapedCluster {
                    byte_start: b_start,
                    byte_end: b_end,
                    is_cjk: is_cjk(ch),
                    shape: ClusterShape::FallbackToEpaint,
                });
            }
            return;
        }

        // Group `seg_chars` by DirectWrite cluster boundaries (`cluster_map`).
        let mut idx = 0_usize;
        while idx < seg_chars.len() {
            let rel_u16 = seg_chars[idx].3.saturating_sub(seg_u16_base);
            let g_start = usize::from(scratch.cluster_map.get(rel_u16).copied().unwrap_or(0));
            let mut end_idx = idx + 1;
            while end_idx < seg_chars.len() {
                let next_rel_u16 = seg_chars[end_idx].3.saturating_sub(seg_u16_base);
                let next_g =
                    usize::from(scratch.cluster_map.get(next_rel_u16).copied().unwrap_or(0));
                if next_g != g_start {
                    break;
                }
                end_idx += 1;
            }
            let g_end = if end_idx < seg_chars.len() {
                let next_rel_u16 = seg_chars[end_idx].3.saturating_sub(seg_u16_base);
                usize::from(scratch.cluster_map.get(next_rel_u16).copied().unwrap_or(0))
                    .min(glyph_count)
            } else {
                glyph_count
            };

            let byte_start = seg_chars[idx].0;
            let byte_end = seg_chars[end_idx - 1].1;
            let any_cjk = seg_chars[idx..end_idx].iter().any(|entry| is_cjk(entry.2));

            let slice = if g_start < g_end && g_end <= glyph_count {
                &scratch.glyph_indices[g_start..g_end]
            } else {
                &[]
            };
            let has_notdef = slice.is_empty() || slice.contains(&0);
            let shape = if has_notdef {
                ClusterShape::FallbackToEpaint
            } else if let (Ok(glyph_start), Ok(glyph_end)) = (
                u32::try_from(out_glyphs.len()),
                u32::try_from(out_glyphs.len().saturating_add(g_end - g_start)),
            ) {
                out_glyphs.extend((g_start..g_end).map(|g| ShapedGlyphItem {
                    glyph_id: scratch.glyph_indices[g],
                    x_offset_px: scratch.offsets[g].advanceOffset,
                    y_offset_px: scratch.offsets[g].ascenderOffset,
                    advance_px: scratch.advances[g],
                }));
                ClusterShape::Glyphs {
                    face_id,
                    em_size_px,
                    glyph_start,
                    glyph_end,
                }
            } else {
                ClusterShape::FallbackToEpaint
            };
            out.push(ShapedCluster {
                byte_start,
                byte_end,
                is_cjk: any_cjk,
                shape,
            });
            idx = end_idx;
        }
    }

    pub(super) fn rasterize_glyph(&mut self, key: GlyphCacheKey) -> Option<RasterizedGlyphRef<'_>> {
        let face_base = self
            .faces
            .get(usize::try_from(key.face_id).ok()?)?
            .face_base
            .clone();
        let em_size_px = f32::from(key.em_size_q8) / 256.0;
        let glyph_id = key.glyph_id;
        let advance = 0.0_f32;
        let offset = DWRITE_GLYPH_OFFSET::default();
        let font_face_slot = ManuallyDrop::new(Some(face_base));
        let glyph_run = DWRITE_GLYPH_RUN {
            fontFace: font_face_slot,
            fontEmSize: em_size_px,
            glyphCount: 1,
            glyphIndices: &raw const glyph_id,
            glyphAdvances: &raw const advance,
            glyphOffsets: &raw const offset,
            isSideways: false.into(),
            bidiLevel: 0,
        };
        let antialias_mode = if key.clear_type {
            DWRITE_TEXT_ANTIALIAS_MODE_CLEARTYPE
        } else {
            DWRITE_TEXT_ANTIALIAS_MODE_GRAYSCALE
        };
        // SAFETY: `glyph_run` and all its referenced stack fields remain valid during `CreateGlyphRunAnalysis`.
        let analysis = unsafe {
            self.factory3.CreateGlyphRunAnalysis(
                &raw const glyph_run,
                None,
                DWRITE_RENDERING_MODE1_NATURAL_SYMMETRIC,
                DWRITE_MEASURING_MODE_NATURAL,
                DWRITE_GRID_FIT_MODE_ENABLED,
                antialias_mode,
                key.bin.as_float(),
                0.0,
            )
        };
        let _dropped_face = ManuallyDrop::into_inner(glyph_run.fontFace);
        let analysis = analysis.ok()?;

        let texture_type = if key.clear_type {
            DWRITE_TEXTURE_CLEARTYPE_3x1
        } else {
            DWRITE_TEXTURE_ALIASED_1x1
        };
        // SAFETY: `analysis` is a valid `IDWriteGlyphRunAnalysis`.
        let bounds: RECT = unsafe { analysis.GetAlphaTextureBounds(texture_type) }.ok()?;
        let width_i32 = bounds.right - bounds.left;
        let height_i32 = bounds.bottom - bounds.top;
        if width_i32 <= 0 || height_i32 <= 0 {
            return None;
        }
        let width = u32::try_from(width_i32).ok()?;
        let height = u32::try_from(height_i32).ok()?;
        let pixel_count = usize::try_from(width)
            .ok()?
            .checked_mul(usize::try_from(height).ok()?)?;

        let rgba_len = pixel_count.checked_mul(4)?;
        self.scratch.rgba_scratch.clear();
        self.scratch.rgba_scratch.reserve(rgba_len);

        if key.clear_type {
            let raw_len = pixel_count.checked_mul(3)?;
            self.scratch.raw_alpha.clear();
            self.scratch.raw_alpha.resize(raw_len, 0);
            // SAFETY: `self.scratch.raw_alpha` is sized to `width * height * 3` for `DWRITE_TEXTURE_CLEARTYPE_3x1`.
            unsafe {
                analysis.CreateAlphaTexture(
                    texture_type,
                    &raw const bounds,
                    &mut self.scratch.raw_alpha,
                )
            }
            .ok()?;
            let bgr = self.calibration.pixel_geometry == PixelGeometry::Bgr;
            for rgb in self.scratch.raw_alpha.chunks_exact(3) {
                let (r, g, b) = if bgr {
                    (rgb[2], rgb[1], rgb[0])
                } else {
                    (rgb[0], rgb[1], rgb[2])
                };
                let a = r.max(g).max(b);
                self.scratch.rgba_scratch.extend_from_slice(&[r, g, b, a]);
            }
        } else {
            self.scratch.raw_alpha.clear();
            self.scratch.raw_alpha.resize(pixel_count, 0);
            // SAFETY: `self.scratch.raw_alpha` is sized to `width * height` for `DWRITE_TEXTURE_ALIASED_1x1`.
            unsafe {
                analysis.CreateAlphaTexture(
                    texture_type,
                    &raw const bounds,
                    &mut self.scratch.raw_alpha,
                )
            }
            .ok()?;
            for &a in &self.scratch.raw_alpha {
                self.scratch.rgba_scratch.extend_from_slice(&[a, a, a, a]);
            }
        }

        Some(RasterizedGlyphRef {
            width,
            height,
            offset_x_px: bounds.left,
            offset_y_px: bounds.top,
            rgba8: &self.scratch.rgba_scratch,
        })
    }
}

fn query_latin_script_analysis(analyzer: &IDWriteTextAnalyzer) -> DWRITE_SCRIPT_ANALYSIS {
    let source_obj = com_analysis::AnalysisSource::new(vec![u16::from(b'a')]);
    let source_iface: windows::Win32::Graphics::DirectWrite::IDWriteTextAnalysisSource =
        source_obj.into();
    let sink_runs = Rc::new(RefCell::new(Vec::new()));
    let sink_obj = com_analysis::ScriptSink::new(Rc::clone(&sink_runs));
    let sink_iface: windows::Win32::Graphics::DirectWrite::IDWriteTextAnalysisSink =
        sink_obj.into();
    // SAFETY: `source_iface` and `sink_iface` are valid COM objects for this call.
    if unsafe { analyzer.AnalyzeScript(&source_iface, 0, 1, &sink_iface) }.is_ok()
        && let Some(first) = sink_runs.borrow().first()
    {
        return first.analysis;
    }
    DWRITE_SCRIPT_ANALYSIS::default()
}

fn monitor_from_hwnd(hwnd: Option<isize>) -> Option<HMONITOR> {
    let hwnd = hwnd?;
    if hwnd == 0 {
        return None;
    }
    let handle = HWND(ptr::without_provenance_mut(hwnd.cast_unsigned()));
    // SAFETY: `MonitorFromWindow` accepts any HWND and returns the nearest HMONITOR.
    let monitor = unsafe { MonitorFromWindow(handle, MONITOR_DEFAULTTONEAREST) };
    (!monitor.is_invalid()).then_some(monitor)
}

fn query_monitor_calibration(
    factory: &IDWriteFactory,
    hwnd: Option<isize>,
) -> (IDWriteRenderingParams, MonitorCalibration, isize) {
    let monitor = monitor_from_hwnd(hwnd);
    let monitor_bits = monitor.map_or(0_isize, |h| h.0.addr().cast_signed());
    let params = monitor
        // SAFETY: `monitor` is a valid non-null `HMONITOR` from `MonitorFromWindow`.
        .and_then(|mon| unsafe { factory.CreateMonitorRenderingParams(mon) }.ok())
        // SAFETY: `factory` is a valid `IDWriteFactory`.
        .or_else(|| unsafe { factory.CreateRenderingParams() }.ok());
    let Some(params) = params else {
        // Fallback: synthesize default params isn't needed if CreateRenderingParams ever failed,
        // though CreateRenderingParams only fails under catastrophic OOM.
        return (
            // SAFETY: `factory` is valid.
            unsafe { factory.CreateRenderingParams() }.unwrap_or_else(|_| {
                // Only reachable on catastrophic system error; callers guard initialization.
                unreachable_params(factory)
            }),
            MonitorCalibration::default(),
            monitor_bits,
        );
    };
    // SAFETY: `params` is a valid `IDWriteRenderingParams`.
    let raw_gamma = unsafe { params.GetGamma() };
    // SAFETY: `params` is a valid `IDWriteRenderingParams`.
    let raw_contrast = unsafe { params.GetEnhancedContrast() };
    // SAFETY: `params` is a valid `IDWriteRenderingParams`.
    let raw_ct = unsafe { params.GetClearTypeLevel() };
    // SAFETY: `params` is a valid `IDWriteRenderingParams`.
    let raw_geom = unsafe { params.GetPixelGeometry() };

    let pixel_geometry = if raw_geom == DWRITE_PIXEL_GEOMETRY_BGR {
        PixelGeometry::Bgr
    } else if raw_geom == DWRITE_PIXEL_GEOMETRY_FLAT {
        PixelGeometry::Flat
    } else if raw_geom == DWRITE_PIXEL_GEOMETRY_RGB {
        PixelGeometry::Rgb
    } else {
        PixelGeometry::Rgb
    };

    let calibration = MonitorCalibration {
        gamma: if raw_gamma.is_finite() {
            raw_gamma.clamp(1.0, 2.6)
        } else {
            1.8
        },
        enhanced_contrast: if raw_contrast.is_finite() {
            raw_contrast.clamp(0.0, 2.0)
        } else {
            0.5
        },
        clear_type_level: if raw_ct.is_finite() {
            raw_ct.clamp(0.0, 1.0)
        } else {
            1.0
        },
        pixel_geometry,
    };
    (params, calibration, monitor_bits)
}

fn unreachable_params(factory: &IDWriteFactory) -> IDWriteRenderingParams {
    // SAFETY: `CreateCustomRenderingParams` with defaults cannot fail under normal operation.
    unsafe {
        factory.CreateCustomRenderingParams(
            1.8,
            0.5,
            1.0,
            DWRITE_PIXEL_GEOMETRY_RGB,
            windows::Win32::Graphics::DirectWrite::DWRITE_RENDERING_MODE_DEFAULT,
        )
    }
    .unwrap_or_else(|_| std::process::abort())
}

pub(super) fn quantize_half(value: f32) -> u16 {
    if !value.is_finite() || value <= 0.0 {
        return 0;
    }
    let scaled = (value * 2.0).round().clamp(0.0, f32::from(u16::MAX));
    f32_to_u16_exact(scaled)
}

pub(super) fn quantize_q8(value: f32) -> u16 {
    if !value.is_finite() || value <= 0.0 {
        return 256;
    }
    let scaled = (value * 256.0).round().clamp(1.0, f32::from(u16::MAX));
    f32_to_u16_exact(scaled)
}

fn f32_to_u16_exact(value: f32) -> u16 {
    if !value.is_finite() || value < 1.0 {
        return 0;
    }
    let bits = value.to_bits();
    let exp = (bits >> 23) & 0xFF;
    if exp >= 143 {
        return u16::MAX;
    }
    let shift = exp - 127;
    let sig = 0x0080_0000_u32 | (bits & 0x007F_FFFF);
    u16::try_from(sig >> (23 - shift)).unwrap_or(u16::MAX)
}

pub(super) fn f32_to_i32_saturating(value: f32) -> i32 {
    let bits = value.to_bits();
    let sign = (bits >> 31) != 0;
    let exp = (bits >> 23) & 0xFF;
    let frac = bits & 0x007F_FFFF;
    if exp == 0xFF && frac != 0 {
        return 0;
    }
    if exp < 127 {
        return 0;
    }
    if exp >= 152 {
        return if sign { -33_554_432 } else { 33_554_432 };
    }
    let shift = exp - 127;
    let sig = 0x0080_0000_u32 | frac;
    let mag = if shift >= 23 {
        sig << (shift - 23)
    } else {
        sig >> (23 - shift)
    };
    let mag_i32 = i32::try_from(mag).unwrap_or(33_554_432);
    if sign { -mag_i32 } else { mag_i32 }
}

fn is_cjk(c: char) -> bool {
    matches!(
        u32::from(c),
        0x2E80..=0x9FFF
            | 0xAC00..=0xD7AF
            | 0xF900..=0xFAFF
            | 0xFE30..=0xFE4F
            | 0x20000..=0x2FA1F
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn directwrite_engine_initializes_and_reads_monitor_calibration() {
        let engine = DirectWriteEngine::new(None);
        assert!(engine.is_some(), "DirectWriteEngine failed to initialize");
        if let Some(engine) = engine {
            let cal = engine.calibration();
            assert!((1.0..=2.6).contains(&cal.gamma));
            assert!((0.0..=2.0).contains(&cal.enhanced_contrast));
            assert!((0.0..=1.0).contains(&cal.clear_type_level));
        }
    }

    #[test]
    fn directwrite_shapes_variable_fonts_ligatures_and_cjk_fallback() {
        let mut engine = match DirectWriteEngine::new(None) {
            Some(e) => e,
            None => return,
        };
        let latin = engine.shape_run(
            FontSlot::Proportional,
            "Hello, typography!",
            20.0,
            400.0,
            20.0,
            false,
        );
        assert!(!latin.clusters.is_empty());
        assert!(
            latin
                .clusters
                .iter()
                .all(|c| matches!(c.shape, ClusterShape::Glyphs { .. }))
        );
        let latin_hit = engine.shape_run(
            FontSlot::Proportional,
            "Hello, typography!",
            20.0,
            400.0,
            20.0,
            false,
        );
        assert!(Arc::ptr_eq(&latin, &latin_hit));

        let code = engine.shape_run(
            FontSlot::CodeBlock,
            "a -> b !== c",
            18.0,
            400.0,
            18.0,
            false,
        );
        assert!(!code.clusters.is_empty());
        assert!(
            code.clusters
                .iter()
                .all(|c| matches!(c.shape, ClusterShape::Glyphs { .. }))
        );

        let cjk = engine.shape_run(
            FontSlot::Proportional,
            "日本語テスト",
            20.0,
            400.0,
            20.0,
            false,
        );
        assert_eq!(cjk.clusters.len(), 6);
        assert!(cjk.clusters.iter().all(|c| c.is_cjk));
        assert!(
            cjk.clusters
                .iter()
                .all(|c| matches!(c.shape, ClusterShape::Glyphs { .. }))
        );
    }

    #[test]
    fn directwrite_rasterizes_cleartype_3x1_and_grayscale_1x1_across_bins() {
        let mut engine = match DirectWriteEngine::new(None) {
            Some(e) => e,
            None => return,
        };
        let shaped = engine.shape_run(FontSlot::Proportional, "H", 24.0, 600.0, 24.0, false);
        let Some(first) = shaped.clusters.first() else {
            return;
        };
        let ClusterShape::Glyphs {
            face_id,
            em_size_px,
            glyph_start,
            glyph_end,
        } = first.shape
        else {
            return;
        };
        let glyphs = shaped.cluster_glyphs(glyph_start, glyph_end);
        let glyph_id = glyphs[0].glyph_id;
        let em_size_q8 = quantize_q8(em_size_px);

        for bin in [
            SubpixelBin::Zero,
            SubpixelBin::One,
            SubpixelBin::Two,
            SubpixelBin::Three,
        ] {
            let ct = engine.rasterize_glyph(GlyphCacheKey {
                face_id,
                glyph_id,
                em_size_q8,
                bin,
                clear_type: true,
            });
            assert!(ct.is_some(), "Missing ClearType glyph for bin {bin:?}");
            if let Some(bmp) = ct {
                assert!(bmp.width > 0 && bmp.height > 0);
                assert_eq!(
                    bmp.rgba8.len(),
                    usize::try_from(bmp.width * bmp.height * 4).unwrap_or(0)
                );
            }
        }

        let gs = engine.rasterize_glyph(GlyphCacheKey {
            face_id,
            glyph_id,
            em_size_q8,
            bin: SubpixelBin::Zero,
            clear_type: false,
        });
        assert!(gs.is_some(), "Missing Grayscale glyph");
        if let Some(bmp) = gs {
            assert!(bmp.width > 0 && bmp.height > 0);
            assert!(
                bmp.rgba8
                    .chunks_exact(4)
                    .all(|px| px[0] == px[1] && px[1] == px[2] && px[2] == px[3])
            );
        }
    }

    #[test]
    fn fast_float_to_int_conversions_match_exact_boundaries() {
        let i32_cases = [
            (0.0_f32, 0_i32),
            (-0.0_f32, 0),
            (0.5, 0),
            (-0.5, 0),
            (0.999, 0),
            (-0.999, 0),
            (1.0, 1),
            (-1.0, -1),
            (1.9, 1),
            (-1.9, -1),
            (1024.75, 1024),
            (-1024.75, -1024),
            (16_777_216.0, 16_777_216),
            (-16_777_216.0, -16_777_216),
            (33_554_432.0, 33_554_432),
            (-33_554_432.0, -33_554_432),
            (1e20, 33_554_432),
            (-1e20, -33_554_432),
            (f32::NAN, 0),
            (f32::INFINITY, 33_554_432),
            (f32::NEG_INFINITY, -33_554_432),
        ];
        for (input, expected) in i32_cases {
            assert_eq!(f32_to_i32_saturating(input), expected, "input={input}");
        }

        let u16_cases = [
            (-1.0_f32, 0_u16),
            (0.0, 0),
            (0.5, 0),
            (0.999, 0),
            (1.0, 1),
            (1.9, 1),
            (65_535.0, u16::MAX),
            (65_536.0, u16::MAX),
            (f32::NAN, 0),
            (f32::INFINITY, 0),
        ];
        for (input, expected) in u16_cases {
            assert_eq!(f32_to_u16_exact(input), expected, "input={input}");
        }
    }

    #[test]
    fn ascii_fast_path_matches_full_analyze_script_path() {
        let Some(mut engine) = DirectWriteEngine::new(None) else {
            return;
        };
        let cases = [
            (
                FontSlot::Proportional,
                "Hello, typography!",
                20.0,
                400.0,
                20.0,
            ),
            (FontSlot::Strong, "123 + 456 = 579", 18.0, 700.0, 18.0),
            (FontSlot::CodeBlock, "a -> b !== c", 16.0, 400.0, 16.0),
            (
                FontSlot::Proportional,
                "   leading and trailing   ",
                16.0,
                400.0,
                16.0,
            ),
            (
                FontSlot::Monospace,
                "!@#$%^&*()_+-=[]{}|;':\",./<>?",
                15.0,
                400.0,
                15.0,
            ),
        ];

        for (slot, text, em_size_px, weight, opsz) in cases {
            let primary_id = engine.resolve_primary_face_id(slot, weight, opsz, false);
            assert!(primary_id.is_some(), "Expected primary face for {slot:?}");
            let fast = engine
                .shape_run_uncached_impl(slot, primary_id, text, em_size_px, weight, opsz, true);
            let full = engine
                .shape_run_uncached_impl(slot, primary_id, text, em_size_px, weight, opsz, false);

            assert_eq!(fast.clusters.len(), full.clusters.len(), "text={text:?}");
            assert_eq!(fast.glyphs.len(), full.glyphs.len(), "text={text:?}");
            for (fc, sc) in fast.clusters.iter().zip(full.clusters.iter()) {
                assert_eq!(fc.byte_start, sc.byte_start);
                assert_eq!(fc.byte_end, sc.byte_end);
                assert_eq!(fc.is_cjk, sc.is_cjk);
                match (fc.shape, sc.shape) {
                    (
                        ClusterShape::Glyphs {
                            face_id: f1,
                            em_size_px: e1,
                            glyph_start: s1,
                            glyph_end: n1,
                        },
                        ClusterShape::Glyphs {
                            face_id: f2,
                            em_size_px: e2,
                            glyph_start: s2,
                            glyph_end: n2,
                        },
                    ) => {
                        assert_eq!(f1, f2);
                        assert!((e1 - e2).abs() < 1e-6);
                        assert_eq!(s1, s2);
                        assert_eq!(n1, n2);
                    }
                    (ClusterShape::FallbackToEpaint, ClusterShape::FallbackToEpaint) => {}
                    _ => assert!(false, "ClusterShape mismatch for {text:?}"),
                }
            }
            for (fg, sg) in fast.glyphs.iter().zip(full.glyphs.iter()) {
                assert_eq!(fg.glyph_id, sg.glyph_id);
                assert!((fg.x_offset_px - sg.x_offset_px).abs() < 1e-6);
                assert!((fg.y_offset_px - sg.y_offset_px).abs() < 1e-6);
                assert!((fg.advance_px - sg.advance_px).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn shaping_and_rasterization_reuse_scratch_buffers() {
        let Some(mut engine) = DirectWriteEngine::new(None) else {
            return;
        };
        let long_text = "The quick brown fox jumps over the lazy dog 0123456789 repeatedly!";
        let long_run =
            engine.shape_run(FontSlot::Proportional, long_text, 20.0, 400.0, 20.0, false);
        assert!(!long_run.glyphs.is_empty());

        let cap_utf16 = engine.scratch.utf16.capacity();
        let cap_char = engine.scratch.char_entries.capacity();
        let cap_cmap = engine.scratch.cluster_map.capacity();
        let cap_glyphs = engine.scratch.glyph_indices.capacity();
        let cap_adv = engine.scratch.advances.capacity();

        let short_run = engine.shape_run(FontSlot::Proportional, "Hi!", 20.0, 400.0, 20.0, false);
        assert!(!short_run.glyphs.is_empty());
        assert_eq!(engine.scratch.utf16.capacity(), cap_utf16);
        assert_eq!(engine.scratch.char_entries.capacity(), cap_char);
        assert_eq!(engine.scratch.cluster_map.capacity(), cap_cmap);
        assert_eq!(engine.scratch.glyph_indices.capacity(), cap_glyphs);
        assert_eq!(engine.scratch.advances.capacity(), cap_adv);

        if let Some(ClusterShape::Glyphs {
            face_id,
            em_size_px,
            glyph_start,
            glyph_end,
        }) = long_run.clusters.first().map(|c| c.shape)
        {
            let glyphs = long_run.cluster_glyphs(glyph_start, glyph_end);
            let em_q8 = quantize_q8(em_size_px);
            let _ = engine.rasterize_glyph(GlyphCacheKey {
                face_id,
                glyph_id: glyphs[0].glyph_id,
                em_size_q8: em_q8,
                bin: SubpixelBin::Zero,
                clear_type: true,
            });
            let cap_raw = engine.scratch.raw_alpha.capacity();
            let cap_rgba = engine.scratch.rgba_scratch.capacity();
            assert!(cap_raw > 0 && cap_rgba > 0);

            let second = engine.rasterize_glyph(GlyphCacheKey {
                face_id,
                glyph_id: glyphs[0].glyph_id,
                em_size_q8: em_q8,
                bin: SubpixelBin::Two,
                clear_type: false,
            });
            assert!(second.is_some());
            assert!(engine.scratch.raw_alpha.capacity() >= cap_raw);
            assert!(engine.scratch.rgba_scratch.capacity() >= cap_rgba);
        }
    }

    #[test]
    fn non_ascii_and_emoji_fallback_preserved() {
        let Some(mut engine) = DirectWriteEngine::new(None) else {
            return;
        };
        let mixed = "Hello 世界 🚀 café";
        let run = engine.shape_run(FontSlot::Proportional, mixed, 20.0, 400.0, 20.0, false);
        assert!(!run.clusters.is_empty());
        assert_eq!(run.clusters.first().map(|c| c.byte_start), Some(0));
        assert_eq!(run.clusters.last().map(|c| c.byte_end), Some(mixed.len()));
        for pair in run.clusters.windows(2) {
            assert_eq!(pair[0].byte_end, pair[1].byte_start);
        }
        assert!(run.clusters.iter().any(|c| c.is_cjk));
    }
}
