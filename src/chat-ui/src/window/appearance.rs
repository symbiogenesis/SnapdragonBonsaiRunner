//! Device-wide reading preferences, independent of conversation recovery.
use super::{coalescing_store::CoalescingStore, egui, platform};
use egui::{Color32, FontId};
use serde::{Deserialize, Serialize};
use std::{
    io,
    path::Path,
    sync::{Arc, LazyLock},
    time::Duration,
};

const MAX_BYTES: u64 = 4_096;
static STRONG_FAMILY: LazyLock<Arc<str>> = LazyLock::new(|| Arc::from(fonts::STRONG_FAMILY));
static SEMIBOLD_FAMILY: LazyLock<Arc<str>> = LazyLock::new(|| Arc::from(fonts::SEMIBOLD_FAMILY));

fn strong_font_ready_id() -> egui::Id {
    egui::Id::unique("bonsai-strong-font-ready")
}

fn mark_strong_font_ready(ctx: &egui::Context, ready: bool) {
    ctx.data_mut(|data| data.insert_temp(strong_font_ready_id(), ready));
}

fn named_font_or_proportional(ctx: &egui::Context, family: &Arc<str>, size: f32) -> FontId {
    let ready = ctx
        .data(|data| data.get_temp::<bool>(strong_font_ready_id()))
        .unwrap_or(false);
    if ready {
        FontId::new(size, egui::FontFamily::Name(Arc::clone(family)))
    } else {
        FontId::proportional(size)
    }
}

pub(super) fn strong_font(ctx: &egui::Context, size: f32) -> FontId {
    named_font_or_proportional(ctx, &STRONG_FAMILY, size)
}

pub(super) fn semibold_font(ctx: &egui::Context, size: f32) -> FontId {
    named_font_or_proportional(ctx, &SEMIBOLD_FAMILY, size)
}

pub(super) fn has_native_italics() -> bool {
    fonts::has_native_italics()
}

pub(super) fn has_native_code_italic() -> bool {
    fonts::has_native_code_italic()
}

pub(super) fn loaded_font_set() -> &'static LoadedFontSet {
    fonts::loaded_font_set()
}

pub(super) fn accent_color(visuals: &egui::Visuals) -> Color32 {
    if is_high_contrast(visuals) {
        visuals.text_color()
    } else if visuals.dark_mode {
        visuals.selection.bg_fill
    } else {
        Color32::from_rgb(42, 108, 60)
    }
}

pub(super) mod fonts;
pub(super) use fonts::{LoadedFontFace, LoadedFontSet};

pub(super) fn prepare_fonts() {
    fonts::prepare();
}

pub(super) fn configure_fonts(ctx: &egui::Context) {
    fonts::configure(ctx);
    ctx.add_glyph_rasterizer(super::transcript::formatting::math::spacer());
    mark_strong_font_ready(ctx, true);
}

#[cfg(test)]
pub(super) fn base_fonts() -> egui::FontDefinitions {
    fonts::base_fonts()
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Theme {
    #[default]
    System,
    Light,
    Dark,
}

impl Theme {
    pub(super) const ALL: [Self; 3] = [Self::System, Self::Light, Self::Dark];

    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::System => "System",
            Self::Light => "Light",
            Self::Dark => "Dark",
        }
    }

    const fn preference(self) -> egui::ThemePreference {
        match self {
            Self::System => egui::ThemePreference::System,
            Self::Light => egui::ThemePreference::Light,
            Self::Dark => egui::ThemePreference::Dark,
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Preferences {
    pub(super) theme: Theme,
    pub(super) text_size: u16,
    pub(super) reading_width: u16,
    pub(super) sidebar_width: f32,
    pub(super) sidebar_visible: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) vision_projector_preference: Option<bonsai_cpu_policy::VisionProjector>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(super) original_asr: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(super) original_tts: bool,
}

impl Default for Preferences {
    fn default() -> Self {
        Self {
            theme: Theme::System,
            text_size: 16,
            reading_width: 800,
            sidebar_width: 256.0,
            sidebar_visible: true,
            vision_projector_preference: None,
            original_asr: false,
            original_tts: false,
        }
    }
}

#[derive(Clone, PartialEq)]
struct AppliedAppearance {
    theme: Theme,
    text_size: u16,
    resolved_theme: egui::Theme,
    high_contrast: Option<egui::Visuals>,
}

impl Preferences {
    fn valid(self) -> bool {
        (14..=24).contains(&self.text_size)
            && (640..=1_040).contains(&self.reading_width)
            && self.sidebar_width.is_finite()
            && (216.0..=340.0).contains(&self.sidebar_width)
    }

    pub(super) fn column_width(self) -> f32 {
        f32::from(self.reading_width)
    }

    pub(super) fn apply(self, ctx: &egui::Context) {
        let cache_id = egui::Id::unique("applied-appearance");
        let theme_pref_changed = ctx.data(|data| {
            data.get_temp::<AppliedAppearance>(cache_id)
                .is_none_or(|prev| prev.theme != self.theme)
        });
        if theme_pref_changed {
            ctx.set_theme(self.theme.preference());
        }
        let resolved_theme = ctx.theme();
        let high_contrast = platform::high_contrast_visuals();
        let changes = ctx.data(|data| {
            let previous = data.get_temp::<AppliedAppearance>(cache_id);
            match previous {
                Some(ref prev)
                    if prev.theme == self.theme
                        && prev.text_size == self.text_size
                        && prev.resolved_theme == resolved_theme
                        && prev.high_contrast == high_contrast =>
                {
                    None
                }
                Some(ref prev) => Some((
                    prev.resolved_theme != resolved_theme || prev.high_contrast != high_contrast,
                    prev.text_size != self.text_size,
                )),
                None => Some((true, true)),
            }
        });
        let Some((visuals_changed, size_changed)) = changes else {
            return;
        };
        if visuals_changed {
            ctx.set_visuals(
                high_contrast
                    .clone()
                    .unwrap_or_else(|| palette(resolved_theme)),
            );
        }
        ctx.data_mut(|data| {
            if size_changed {
                data.insert_temp(
                    egui::Id::unique("reading-text-size"),
                    f32::from(self.text_size),
                );
            }
            data.insert_temp(
                cache_id,
                AppliedAppearance {
                    theme: self.theme,
                    text_size: self.text_size,
                    resolved_theme,
                    high_contrast,
                },
            );
        });
    }
}

pub(super) fn text_size(ctx: &egui::Context) -> f32 {
    ctx.data(|data| {
        data.get_temp::<f32>(egui::Id::unique("reading-text-size"))
            .unwrap_or(16.0)
    })
}

pub(super) fn configure(ctx: &egui::Context) {
    configure_fonts(ctx);
    ctx.add_glyph_rasterizer(super::directwrite::emoji_rasterizer());
    configure_style(ctx);
}

#[cfg(test)]
pub(super) fn configure_with_fonts(ctx: &egui::Context, fonts: egui::FontDefinitions) {
    let has_strong = fonts
        .families
        .contains_key(&egui::FontFamily::Name(Arc::clone(&STRONG_FAMILY)));
    ctx.set_fonts(fonts);
    ctx.add_glyph_rasterizer(super::transcript::formatting::math::spacer());
    mark_strong_font_ready(ctx, has_strong);
    configure_style(ctx);
}

fn configure_style(ctx: &egui::Context) {
    for theme in [egui::Theme::Dark, egui::Theme::Light] {
        let mut style = (*ctx.style_of(theme)).clone();
        style
            .text_styles
            .insert(egui::TextStyle::Small, FontId::proportional(12.0));
        style
            .text_styles
            .insert(egui::TextStyle::Body, FontId::proportional(16.0));
        style
            .text_styles
            .insert(egui::TextStyle::Button, FontId::proportional(14.0));
        style
            .text_styles
            .insert(egui::TextStyle::Monospace, FontId::monospace(15.0));
        style
            .text_styles
            .insert(egui::TextStyle::Heading, strong_font(ctx, 19.0));
        style.spacing.item_spacing = egui::vec2(10.0, 8.0);
        style.spacing.button_padding = egui::vec2(12.0, 7.0);
        style.spacing.interact_size.y = 34.0;
        style.spacing.scroll.bar_width = 8.0;
        style.spacing.scroll.handle_min_length = 28.0;
        style.visuals = palette(theme);
        ctx.set_style_of(theme, style);
    }
    Preferences::default().apply(ctx);
}

pub(super) fn is_high_contrast(visuals: &egui::Visuals) -> bool {
    visuals.panel_fill == visuals.window_fill
        && visuals.faint_bg_color == visuals.panel_fill
        && visuals.extreme_bg_color == visuals.panel_fill
}

pub(super) fn accent_dot_color(visuals: &egui::Visuals) -> Color32 {
    accent_color(visuals)
}

pub(super) fn apply_primary_button_visuals(visuals: &mut egui::Visuals) {
    let text_color = visuals.selection.stroke.color;
    if is_high_contrast(visuals) {
        let fill = visuals.selection.bg_fill;
        for widget in [
            &mut visuals.widgets.noninteractive,
            &mut visuals.widgets.inactive,
            &mut visuals.widgets.hovered,
            &mut visuals.widgets.active,
            &mut visuals.widgets.open,
        ] {
            widget.weak_bg_fill = fill;
            widget.bg_fill = fill;
            widget.fg_stroke.color = text_color;
        }
        return;
    }
    let dark = visuals.dark_mode;
    let states = if dark {
        [
            (
                &mut visuals.widgets.noninteractive,
                Color32::from_rgb(236, 236, 236),
                Color32::from_rgb(236, 236, 236),
            ),
            (
                &mut visuals.widgets.inactive,
                Color32::from_rgb(236, 236, 236),
                Color32::from_rgb(236, 236, 236),
            ),
            (
                &mut visuals.widgets.hovered,
                Color32::from_rgb(255, 255, 255),
                Color32::from_rgb(255, 255, 255),
            ),
            (
                &mut visuals.widgets.active,
                Color32::from_rgb(212, 212, 212),
                Color32::from_rgb(212, 212, 212),
            ),
        ]
    } else {
        [
            (
                &mut visuals.widgets.noninteractive,
                Color32::from_rgb(24, 24, 24),
                Color32::from_rgb(24, 24, 24),
            ),
            (
                &mut visuals.widgets.inactive,
                Color32::from_rgb(24, 24, 24),
                Color32::from_rgb(24, 24, 24),
            ),
            (
                &mut visuals.widgets.hovered,
                Color32::from_rgb(46, 46, 46),
                Color32::from_rgb(46, 46, 46),
            ),
            (
                &mut visuals.widgets.active,
                Color32::from_rgb(68, 68, 68),
                Color32::from_rgb(68, 68, 68),
            ),
        ]
    };
    for (widget, fill, stroke_color) in states {
        widget.weak_bg_fill = fill;
        widget.bg_fill = fill;
        widget.bg_stroke = egui::Stroke::new(1.0, stroke_color);
        widget.fg_stroke.color = text_color;
    }
}

fn palette(theme: egui::Theme) -> egui::Visuals {
    let mut visuals = theme.default_visuals();
    visuals.handle_shape = egui::style::HandleShape::Circle;
    if theme == egui::Theme::Dark {
        visuals.panel_fill = Color32::from_rgb(33, 33, 33);
        visuals.window_fill = Color32::from_rgb(23, 23, 23);
        visuals.extreme_bg_color = Color32::from_rgb(38, 38, 38);
        visuals.faint_bg_color = Color32::from_rgb(47, 47, 47);
        visuals.code.bg_color = Color32::from_rgb(24, 24, 24);
        visuals.weak_text_color = Some(Color32::from_rgb(168, 168, 168));
        visuals.selection.bg_fill = Color32::from_rgb(154, 196, 158);
        visuals.selection.stroke = egui::Stroke::new(1.0, Color32::from_rgb(15, 26, 17));
        visuals.widgets.noninteractive.bg_stroke =
            egui::Stroke::new(1.0, Color32::from_rgb(56, 56, 56));
        visuals.widgets.inactive.weak_bg_fill = Color32::from_rgb(44, 44, 44);
        visuals.widgets.inactive.bg_fill = Color32::from_rgb(48, 48, 48);
        visuals.widgets.inactive.bg_stroke = egui::Stroke::new(1.0, Color32::from_rgb(62, 62, 62));
        visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(56, 56, 56);
        visuals.widgets.hovered.bg_fill = Color32::from_rgb(60, 60, 60);
        visuals.widgets.hovered.bg_stroke = egui::Stroke::new(1.0, Color32::from_rgb(82, 82, 82));
        visuals.widgets.active.weak_bg_fill = Color32::from_rgb(68, 68, 68);
        visuals.widgets.active.bg_fill = Color32::from_rgb(72, 72, 72);
        visuals.widgets.active.bg_stroke = egui::Stroke::new(1.0, Color32::from_rgb(116, 116, 116));
        visuals.widgets.open.weak_bg_fill = Color32::from_rgb(56, 56, 56);
        visuals.widgets.open.bg_fill = Color32::from_rgb(60, 60, 60);
        visuals.widgets.open.bg_stroke = egui::Stroke::new(1.0, Color32::from_rgb(76, 76, 76));
        visuals.window_stroke = egui::Stroke::new(1.0, Color32::from_rgb(56, 56, 56));
        visuals.window_shadow = egui::Shadow {
            offset: [0, 8],
            blur: 24,
            spread: 0,
            color: Color32::from_black_alpha(100),
        };
        visuals.popup_shadow = egui::Shadow {
            offset: [0, 4],
            blur: 16,
            spread: 0,
            color: Color32::from_black_alpha(76),
        };
        visuals.hyperlink_color = Color32::from_rgb(142, 202, 150);
        visuals.warn_fg_color = Color32::from_rgb(232, 182, 92);
        visuals.error_fg_color = Color32::from_rgb(246, 145, 145);
        visuals.text_cursor.stroke = egui::Stroke::new(2.0, Color32::from_rgb(236, 236, 236));
    } else {
        visuals.panel_fill = Color32::from_rgb(255, 255, 255);
        visuals.window_fill = Color32::from_rgb(249, 249, 249);
        visuals.extreme_bg_color = Color32::from_rgb(255, 255, 255);
        visuals.faint_bg_color = Color32::from_rgb(243, 243, 243);
        visuals.code.bg_color = Color32::from_rgb(245, 245, 245);
        visuals.weak_text_color = Some(Color32::from_rgb(102, 102, 102));
        visuals.selection.bg_fill = Color32::from_rgb(24, 24, 24);
        visuals.selection.stroke = egui::Stroke::new(1.0, Color32::from_rgb(255, 255, 255));
        visuals.widgets.noninteractive.bg_stroke =
            egui::Stroke::new(1.0, Color32::from_rgb(229, 229, 229));
        visuals.widgets.inactive.weak_bg_fill = Color32::from_rgb(242, 242, 242);
        visuals.widgets.inactive.bg_fill = Color32::from_rgb(238, 238, 238);
        visuals.widgets.inactive.bg_stroke =
            egui::Stroke::new(1.0, Color32::from_rgb(220, 220, 220));
        visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(232, 232, 232);
        visuals.widgets.hovered.bg_fill = Color32::from_rgb(228, 228, 228);
        visuals.widgets.hovered.bg_stroke =
            egui::Stroke::new(1.0, Color32::from_rgb(198, 198, 198));
        visuals.widgets.active.weak_bg_fill = Color32::from_rgb(220, 220, 220);
        visuals.widgets.active.bg_fill = Color32::from_rgb(216, 216, 216);
        visuals.widgets.active.bg_stroke = egui::Stroke::new(1.0, Color32::from_rgb(164, 164, 164));
        visuals.widgets.open.weak_bg_fill = Color32::from_rgb(232, 232, 232);
        visuals.widgets.open.bg_fill = Color32::from_rgb(228, 228, 228);
        visuals.widgets.open.bg_stroke = egui::Stroke::new(1.0, Color32::from_rgb(198, 198, 198));
        visuals.window_stroke = egui::Stroke::new(1.0, Color32::from_rgb(229, 229, 229));
        visuals.window_shadow = egui::Shadow {
            offset: [0, 8],
            blur: 24,
            spread: 0,
            color: Color32::from_black_alpha(22),
        };
        visuals.popup_shadow = egui::Shadow {
            offset: [0, 4],
            blur: 14,
            spread: 0,
            color: Color32::from_black_alpha(14),
        };
        visuals.hyperlink_color = Color32::from_rgb(32, 106, 56);
        visuals.warn_fg_color = Color32::from_rgb(130, 77, 15);
        visuals.error_fg_color = Color32::from_rgb(164, 48, 48);
        visuals.text_cursor.stroke = egui::Stroke::new(2.0, Color32::from_rgb(23, 23, 23));
    }
    visuals.interact_cursor = Some(egui::CursorIcon::PointingHand);
    visuals.slider_trailing_fill = true;
    let radius = egui::CornerRadius::same(8);
    visuals.widgets.noninteractive.corner_radius = radius;
    visuals.widgets.inactive.corner_radius = radius;
    visuals.widgets.hovered.corner_radius = radius;
    visuals.widgets.active.corner_radius = radius;
    visuals.widgets.open.corner_radius = radius;
    visuals.widgets.hovered.expansion = 0.0;
    visuals.widgets.active.expansion = 0.0;
    // A global text override also overrides the contrasting selection ink on
    // selectable buttons, including dropdown entries. Theme ordinary widget ink
    // instead, so selected controls can use their own foreground/background pair.
    let (ink, strong_ink) = if theme == egui::Theme::Dark {
        (
            Color32::from_rgb(236, 236, 236),
            Color32::from_rgb(249, 249, 249),
        )
    } else {
        (Color32::from_rgb(23, 23, 23), Color32::from_rgb(13, 13, 13))
    };
    visuals.widgets.noninteractive.fg_stroke.color = ink;
    visuals.widgets.inactive.fg_stroke.color = ink;
    visuals.widgets.hovered.fg_stroke.color = ink;
    visuals.widgets.active.fg_stroke.color = strong_ink;
    visuals.widgets.open.fg_stroke.color = ink;
    visuals.text_options.font_hinting = true;
    visuals.text_options.subpixel_binning = true;
    visuals.text_options.color_transfer_function = match theme {
        egui::Theme::Dark => egui::epaint::FontColorTransferFunction::Gamma(0.62),
        egui::Theme::Light => egui::epaint::FontColorTransferFunction::Gamma(0.92),
    };
    visuals
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Saved {
    version: u32,
    preferences: Preferences,
}

pub(super) struct Store {
    inner: CoalescingStore<Preferences>,
    last_queued: Option<Preferences>,
}

impl Store {
    pub(super) fn open(data: &Path) -> io::Result<(Self, Preferences)> {
        let path = data.join("chat-appearance.json");
        bonsai_windows_credentials::validate_external_path(&path)?;
        let preferences = read(&path).unwrap_or_default();
        let store = CoalescingStore::spawn(
            "bonsai-chat-appearance",
            "Appearance saving worker stopped.",
            Some(preferences),
            Some(Duration::from_secs(3)),
            move |preferences| save(&path, preferences),
        )?;
        Ok((
            Self {
                inner: store,
                last_queued: Some(preferences),
            },
            preferences,
        ))
    }

    pub(super) fn needs_queue(&self, preferences: Preferences) -> bool {
        self.last_queued != Some(preferences) || self.inner.has_pending_retry()
    }

    pub(super) fn queue(&mut self, preferences: Preferences) -> io::Result<()> {
        if !preferences.valid() {
            return Err(io::Error::other("Invalid appearance preferences."));
        }
        if self.inner.queue(preferences)? {
            self.last_queued = Some(preferences);
        }
        Ok(())
    }

    pub(super) fn flush(&mut self, preferences: Preferences) -> io::Result<()> {
        if !preferences.valid() {
            return Err(io::Error::other("Invalid appearance preferences."));
        }
        if self.inner.flush(preferences)? {
            self.last_queued = Some(preferences);
        }
        Ok(())
    }

    pub(super) fn take_error(&mut self) -> bool {
        if self.inner.take_error() {
            self.last_queued = None;
            true
        } else {
            false
        }
    }
}

fn read(path: &Path) -> io::Result<Preferences> {
    let bytes = crate::bounded_file::read_regular_optional(path, MAX_BYTES)?.ok_or_else(|| {
        io::Error::other("Appearance settings are unavailable or exceed their size limit.")
    })?;
    let saved: Saved = serde_json::from_slice(&bytes).map_err(io::Error::other)?;
    if saved.version != 1 || !saved.preferences.valid() {
        return Err(io::Error::other("Invalid appearance settings."));
    }
    Ok(saved.preferences)
}

fn save(path: &Path, preferences: Preferences) -> io::Result<()> {
    let bytes = serde_json::to_vec(&Saved {
        version: 1,
        preferences,
    })
    .map_err(io::Error::other)?;
    super::atomic_file::replace(path, &bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn appearance_preferences_reject_unbounded_or_nonfinite_geometry() {
        assert!(Preferences::default().valid());
        for sidebar_width in [f32::NAN, f32::INFINITY, 215.0, 341.0] {
            assert!(
                !Preferences {
                    sidebar_width,
                    ..Preferences::default()
                }
                .valid()
            );
        }
        assert!(
            !Preferences {
                text_size: 25,
                ..Preferences::default()
            }
            .valid()
        );
        assert!(
            !Preferences {
                reading_width: 639,
                ..Preferences::default()
            }
            .valid()
        );
    }

    #[test]
    fn appearance_preferences_update_reader_size_and_selected_theme() {
        let ctx = egui::Context::default();
        configure(&ctx);
        let preferences = Preferences {
            theme: Theme::Light,
            text_size: 22,
            ..Preferences::default()
        };
        preferences.apply(&ctx);
        assert_eq!(text_size(&ctx).to_bits(), 22.0_f32.to_bits());
        assert_eq!(ctx.theme(), egui::Theme::Light);
        Preferences {
            theme: Theme::Dark,
            ..preferences
        }
        .apply(&ctx);
        assert_eq!(ctx.theme(), egui::Theme::Dark);
    }

    #[test]
    fn appearance_store_flushes_latest_and_defaults_invalid_files() -> io::Result<()> {
        let directory = crate::test_directory("appearance")?;
        let (mut store, initial) = Store::open(&directory)?;
        assert_eq!(initial, Preferences::default());
        store.queue(Preferences {
            text_size: 20,
            ..initial
        })?;
        let latest = Preferences {
            theme: Theme::Light,
            text_size: 24,
            reading_width: 1_040,
            sidebar_width: 216.0,
            sidebar_visible: false,
            vision_projector_preference: Some(bonsai_cpu_policy::VisionProjector::Zwz2),
            original_asr: true,
            original_tts: true,
        };
        store.queue(latest)?;
        drop(store);
        let path = directory.join("chat-appearance.json");
        assert_eq!(read(&path)?, latest);
        let (store, reopened) = Store::open(&directory)?;
        assert_eq!(reopened, latest);
        drop(store);
        for bytes in [b"{}".to_vec(), vec![b' '; 4_097]] {
            fs::write(&path, bytes)?;
            let (store, preferences) = Store::open(&directory)?;
            assert_eq!(preferences, Preferences::default());
            drop(store);
        }
        fs::remove_file(path)?;
        fs::remove_dir(directory)
    }

    #[test]
    fn appearance_store_retries_after_cooldown_and_flushes_on_drop() -> io::Result<()> {
        let attempts = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let fail_first = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let saved_values = Arc::new(std::sync::Mutex::new(Vec::new()));
        let attempts_worker = Arc::clone(&attempts);
        let fail_worker = Arc::clone(&fail_first);
        let saved_worker = Arc::clone(&saved_values);
        let cooldown = Duration::from_millis(40);
        let inner = CoalescingStore::spawn(
            "bonsai-chat-appearance-test",
            "Appearance saving worker stopped.",
            Some(Preferences::default()),
            Some(cooldown),
            move |prefs| {
                attempts_worker.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                if fail_worker.swap(false, std::sync::atomic::Ordering::AcqRel) {
                    return Err(io::Error::from_raw_os_error(32));
                }
                if let Ok(mut guard) = saved_worker.lock() {
                    guard.push(prefs);
                }
                Ok(())
            },
        )?;
        let mut store = Store {
            inner,
            last_queued: Some(Preferences::default()),
        };
        let target = Preferences {
            theme: Theme::Dark,
            text_size: 20,
            ..Preferences::default()
        };
        store.queue(target)?;
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while !store.take_error() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(store.needs_queue(target));
        // Within cooldown: queue does not mark clean or drop retry tracking.
        store.queue(target)?;
        assert!(store.needs_queue(target));
        std::thread::sleep(cooldown + Duration::from_millis(10));
        store.queue(target)?;
        // Second failure then immediate flush bypassing cooldown.
        drop(store);
        let recorded = saved_values
            .lock()
            .map_err(|_| io::Error::other("poisoned"))?;
        assert_eq!(recorded.as_slice(), &[target]);
        Ok(())
    }

    #[test]
    fn appearance_store_flush_bypasses_retry_cooldown() -> io::Result<()> {
        let fail_first = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let saved_values = Arc::new(std::sync::Mutex::new(Vec::new()));
        let fail_worker = Arc::clone(&fail_first);
        let saved_worker = Arc::clone(&saved_values);
        let inner = CoalescingStore::spawn(
            "bonsai-chat-appearance-flush-test",
            "Appearance saving worker stopped.",
            Some(Preferences::default()),
            Some(Duration::from_secs(60)),
            move |prefs| {
                if fail_worker.swap(false, std::sync::atomic::Ordering::AcqRel) {
                    return Err(io::Error::from_raw_os_error(32));
                }
                if let Ok(mut guard) = saved_worker.lock() {
                    guard.push(prefs);
                }
                Ok(())
            },
        )?;
        let mut store = Store {
            inner,
            last_queued: Some(Preferences::default()),
        };
        let target = Preferences {
            theme: Theme::Dark,
            text_size: 22,
            ..Preferences::default()
        };
        store.queue(target)?;
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while !store.take_error() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(store.needs_queue(target));
        store.flush(target)?;
        assert!(!store.inner.has_pending_retry());
        drop(store);
        let recorded = saved_values
            .lock()
            .map_err(|_| io::Error::other("poisoned"))?;
        assert_eq!(recorded.as_slice(), &[target]);
        Ok(())
    }

    fn relative_luminance(color: Color32) -> f64 {
        let linearize = |channel: u8| {
            let s = f64::from(channel) / 255.0;
            if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            }
        };
        0.2126 * linearize(color.r())
            + 0.7152 * linearize(color.g())
            + 0.0722 * linearize(color.b())
    }

    fn contrast_ratio(a: Color32, b: Color32) -> f64 {
        let la = relative_luminance(a);
        let lb = relative_luminance(b);
        let (bright, dark) = if la >= lb { (la, lb) } else { (lb, la) };
        (bright + 0.05) / (dark + 0.05)
    }

    #[test]
    fn theme_palettes_meet_wcag_aa_contrast_and_preserve_high_contrast_accents() {
        for theme in [egui::Theme::Dark, egui::Theme::Light] {
            let visuals = palette(theme);
            let surfaces = [
                visuals.panel_fill,
                visuals.window_fill,
                visuals.faint_bg_color,
                visuals.extreme_bg_color,
                visuals.code.bg_color,
            ];
            for surface in surfaces {
                assert!(
                    contrast_ratio(visuals.text_color(), surface) >= 4.5,
                    "{theme:?} body text contrast below 4.5 on {surface:?}"
                );
                assert!(
                    contrast_ratio(visuals.strong_text_color(), surface) >= 4.5,
                    "{theme:?} strong text contrast below 4.5 on {surface:?}"
                );
                assert!(
                    contrast_ratio(visuals.weak_text_color(), surface) >= 4.5,
                    "{theme:?} weak text contrast below 4.5 on {surface:?}"
                );
            }
            assert!(
                contrast_ratio(visuals.selection.stroke.color, visuals.selection.bg_fill) >= 4.5,
                "{theme:?} selection foreground/background contrast below 4.5"
            );
            let accent = accent_color(&visuals);
            for surface in [
                visuals.panel_fill,
                visuals.window_fill,
                visuals.faint_bg_color,
            ] {
                assert!(
                    contrast_ratio(accent, surface) >= 4.5,
                    "{theme:?} accent contrast below 4.5 on {surface:?}"
                );
            }
            for token_val in 0_u8..=7 {
                if let Some(token) = bonsai_markdown_wire::SyntaxToken::from_u8(token_val) {
                    let fg = crate::window::transcript::formatting::presentation::syntax_color(
                        token, &visuals,
                    );
                    for surface in [visuals.code.bg_color, visuals.faint_bg_color] {
                        assert!(
                            contrast_ratio(fg, surface) >= 4.5,
                            "{theme:?} syntax token {token:?} contrast below 4.5 on {surface:?}"
                        );
                    }
                }
            }
            assert_ne!(visuals.window_shadow, egui::Shadow::NONE);
        }

        let mut hc = palette(egui::Theme::Dark);
        hc.window_fill = Color32::BLACK;
        hc.panel_fill = Color32::BLACK;
        hc.faint_bg_color = Color32::BLACK;
        hc.extreme_bg_color = Color32::BLACK;
        hc.widgets.noninteractive.fg_stroke.color = Color32::WHITE;
        hc.widgets.inactive.fg_stroke.color = Color32::WHITE;
        assert!(is_high_contrast(&hc));
        assert_eq!(accent_color(&hc), Color32::WHITE);
    }

    #[test]
    fn button_palette_keeps_consistent_stroke_widths_and_primary_hover_feedback() {
        for theme in [egui::Theme::Dark, egui::Theme::Light] {
            let visuals = palette(theme);
            assert_eq!(
                visuals.widgets.inactive.bg_stroke.width.to_bits(),
                1.0_f32.to_bits()
            );
            assert_eq!(
                visuals.widgets.hovered.bg_stroke.width.to_bits(),
                1.0_f32.to_bits()
            );
            assert_eq!(
                visuals.widgets.active.bg_stroke.width.to_bits(),
                1.0_f32.to_bits()
            );
            assert_eq!(
                visuals.widgets.open.bg_stroke.width.to_bits(),
                1.0_f32.to_bits()
            );
            assert_eq!(
                visuals.interact_cursor,
                Some(egui::CursorIcon::PointingHand)
            );
            assert!(visuals.slider_trailing_fill);
            assert_ne!(
                accent_dot_color(&visuals),
                visuals.widgets.inactive.weak_bg_fill
            );

            let mut primary = visuals.clone();
            apply_primary_button_visuals(&mut primary);
            assert_ne!(
                primary.widgets.inactive.bg_fill,
                primary.widgets.hovered.bg_fill
            );
            assert_ne!(
                primary.widgets.hovered.bg_fill,
                primary.widgets.active.bg_fill
            );
            assert_eq!(
                primary.widgets.inactive.bg_stroke.width.to_bits(),
                1.0_f32.to_bits()
            );
            assert_eq!(
                primary.widgets.hovered.bg_stroke.width.to_bits(),
                1.0_f32.to_bits()
            );
            assert_eq!(
                primary.widgets.active.bg_stroke.width.to_bits(),
                1.0_f32.to_bits()
            );
            assert_eq!(
                primary.widgets.inactive.fg_stroke.color,
                visuals.selection.stroke.color
            );
        }

        let mut high_contrast = egui::Visuals {
            panel_fill: Color32::BLACK,
            window_fill: Color32::BLACK,
            faint_bg_color: Color32::BLACK,
            extreme_bg_color: Color32::BLACK,
            override_text_color: None,
            ..egui::Visuals::dark()
        };
        high_contrast.widgets.hovered.bg_stroke.width = 2.0;
        high_contrast.selection.bg_fill = Color32::from_rgb(34, 68, 102);
        high_contrast.selection.stroke.color = Color32::YELLOW;
        assert!(is_high_contrast(&high_contrast));
        assert_eq!(accent_dot_color(&high_contrast), high_contrast.text_color());

        apply_primary_button_visuals(&mut high_contrast);
        assert_eq!(
            high_contrast.widgets.hovered.bg_stroke.width.to_bits(),
            2.0_f32.to_bits()
        );
        assert_eq!(
            high_contrast.widgets.inactive.bg_fill,
            high_contrast.selection.bg_fill
        );
        assert_eq!(
            high_contrast.widgets.inactive.fg_stroke.color,
            high_contrast.selection.stroke.color
        );
    }

    #[test]
    fn appearance_preferences_round_trip_and_default_missing_vision_projector() -> io::Result<()> {
        let directory = crate::test_directory("appearance-vision-projector")?;
        let path = directory.join("chat-appearance.json");
        let legacy_json = br#"{"version":1,"preferences":{"theme":"dark","text_size":18,"reading_width":840,"sidebar_width":240.0,"sidebar_visible":true}}"#;
        fs::write(&path, legacy_json)?;
        let (store, loaded) = Store::open(&directory)?;
        drop(store);
        assert_eq!(loaded.theme, Theme::Dark);
        assert_eq!(loaded.text_size, 18);
        assert_eq!(loaded.reading_width, 840);
        assert_eq!(loaded.vision_projector_preference, None);
        assert!(!loaded.original_asr && !loaded.original_tts);

        for projector in [
            Some(bonsai_cpu_policy::VisionProjector::Bonsai),
            Some(bonsai_cpu_policy::VisionProjector::Zwz2),
            None,
        ] {
            let (mut store, _) = Store::open(&directory)?;
            let next = Preferences {
                vision_projector_preference: projector,
                ..loaded
            };
            store.flush(next)?;
            drop(store);
            assert_eq!(read(&path)?, next);
            if projector.is_none() {
                let raw = fs::read_to_string(&path)?;
                assert!(!raw.contains("vision_projector_preference"));
            }
        }

        fs::remove_file(path)?;
        fs::remove_dir(directory)
    }
}
