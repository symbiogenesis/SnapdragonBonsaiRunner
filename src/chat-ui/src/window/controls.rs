//! Shared native control styling. Callers own availability, focus and actions.
use super::{RichText, appearance, egui};
use egui::class::HasClasses as _;
use std::time::Duration;

pub(super) const MODAL_BACKDROP: egui::Color32 = egui::Color32::from_black_alpha(145);

pub(super) fn strong_text(ui: &egui::Ui, text: impl Into<String>, size: f32) -> RichText {
    RichText::new(text)
        .font(appearance::strong_font(ui.ctx(), size))
        .strong()
}

pub(super) fn section_label(ui: &egui::Ui, text: impl Into<String>) -> RichText {
    RichText::new(text)
        .font(appearance::strong_font(ui.ctx(), 11.0))
        .color(ui.visuals().weak_text_color())
}

pub(super) fn paint_close_icon(ui: &egui::Ui, rect: egui::Rect, color: egui::Color32) {
    super::icons::paint_close(ui, rect, color);
}

pub(super) fn paint_more_icon(ui: &egui::Ui, rect: egui::Rect, color: egui::Color32) {
    super::icons::paint_more(ui, rect, color);
}

pub(super) fn paint_chevron(ui: &egui::Ui, rect: egui::Rect, color: egui::Color32, expanded: bool) {
    let dir = if expanded {
        super::icons::ChevronDir::Down
    } else {
        super::icons::ChevronDir::Right
    };
    super::icons::paint_chevron(ui, rect, color, dir);
}

/// A width-stable copy action whose caller owns content identity and production.
#[must_use]
pub(super) struct CopyButton<'a> {
    label: &'a str,
    accessible_name: Option<&'a str>,
    feedback: egui::Id,
    source: egui::Id,
    min_size: egui::Vec2,
    corner_radius: Option<u8>,
    primary: bool,
    quiet: bool,
    icon_only: bool,
    muted_color: Option<egui::Color32>,
    tooltip: Option<&'a str>,
    confirmation_duration: Duration,
}

impl<'a> CopyButton<'a> {
    /// Reuse one stable feedback slot for this control across source changes.
    pub(super) const fn new(label: &'a str, feedback: egui::Id) -> Self {
        Self {
            label,
            accessible_name: None,
            feedback,
            source: feedback,
            min_size: egui::Vec2::ZERO,
            corner_radius: None,
            primary: false,
            quiet: false,
            icon_only: false,
            muted_color: None,
            tooltip: None,
            confirmation_duration: Duration::from_millis(1_500),
        }
    }

    /// Override the AccessKit accessible name independently of the visible button text.
    pub(super) const fn accessible_name(mut self, name: &'a str) -> Self {
        self.accessible_name = Some(name);
        self
    }

    /// Invalidate confirmation when the caller's copyable content changes.
    pub(super) const fn source(mut self, source: egui::Id) -> Self {
        self.source = source;
        self
    }

    /// Preserve the surrounding control row's geometry during confirmation.
    pub(super) const fn min_size(mut self, size: egui::Vec2) -> Self {
        self.min_size = size;
        self
    }

    /// Match the caller's control shape rather than changing its native default.
    pub(super) const fn corner_radius(mut self, radius: u8) -> Self {
        self.corner_radius = Some(radius);
        self
    }

    /// Use the theme's paired selection colors for a primary action.
    pub(super) const fn primary(mut self, primary: bool) -> Self {
        self.primary = primary;
        self
    }

    /// Omit the inactive background frame while preserving hover feedback.
    pub(super) const fn quiet(mut self, quiet: bool) -> Self {
        self.quiet = quiet;
        self
    }

    /// Render only the vector copy/check icon while retaining the accessible label.
    pub(super) const fn icon_only(mut self, icon_only: bool) -> Self {
        self.icon_only = icon_only;
        self
    }

    /// Override the resting icon color for quiet icon-only clusters.
    pub(super) const fn muted_color(mut self, color: egui::Color32) -> Self {
        self.muted_color = Some(color);
        self
    }

    /// Optional tooltip override (automatically replaced with "Copied" on confirmation).
    pub(super) const fn tooltip(mut self, tooltip: &'a str) -> Self {
        self.tooltip = Some(tooltip);
        self
    }

    /// Set the duration of the caller's transient copy confirmation.
    pub(super) const fn confirmation_duration(mut self, duration: Duration) -> Self {
        self.confirmation_duration = duration;
        self
    }

    /// Produce the complete clipboard payload only after activation.
    pub(super) fn show(
        self,
        ui: &mut egui::Ui,
        contents: impl FnOnce() -> String,
    ) -> egui::Response {
        let now = ui.input(|input| input.time);
        let feedback = ui
            .ctx()
            .data(|data| data.get_temp::<CopyFeedback>(self.feedback));
        let until = match feedback {
            Some(feedback) if feedback.source == self.source && now < feedback.until => {
                Some(feedback.until)
            }
            Some(_) => {
                ui.ctx().data_mut(|data| {
                    data.remove::<CopyFeedback>(self.feedback);
                });
                None
            }
            None => None,
        };
        let copied = until.is_some();
        let response = if self.icon_only {
            let size = egui::vec2(
                if self.min_size.x > 0.0 {
                    self.min_size.x
                } else {
                    32.0
                },
                if self.min_size.y > 0.0 {
                    self.min_size.y
                } else {
                    32.0
                },
            );
            let mut button = egui::Button::new(())
                .min_size(size)
                .corner_radius(self.corner_radius.unwrap_or(8));
            if self.quiet {
                button = button.frame_when_inactive(false);
            }
            let response = ui
                .scope(|ui| {
                    ui.spacing_mut().interact_size = size;
                    ui.spacing_mut().button_padding = egui::Vec2::ZERO;
                    ui.add(button)
                })
                .inner
                .accessible_name(self.accessible_name.unwrap_or(self.label))
                .on_hover_cursor(egui::CursorIcon::PointingHand);
            let icon_color = if appearance::is_high_contrast(ui.visuals()) {
                ui.style().interact(&response).fg_stroke.color
            } else if copied {
                appearance::accent_color(ui.visuals())
            } else if response.hovered() || response.has_focus() {
                ui.visuals().text_color()
            } else {
                self.muted_color
                    .unwrap_or_else(|| ui.visuals().weak_text_color())
            };
            if copied {
                super::icons::paint_check(ui, response.rect, icon_color);
            } else {
                super::icons::paint_copy(ui, response.rect, icon_color);
            }
            if copied {
                response.on_hover_text("Copied")
            } else if let Some(tooltip) = self.tooltip {
                response.on_hover_text(tooltip)
            } else {
                response
            }
        } else {
            let font = if self.primary {
                appearance::strong_font(ui.ctx(), egui::TextStyle::Button.resolve(ui.style()).size)
            } else {
                egui::TextStyle::Button.resolve(ui.style())
            };
            let text_color = ui.visuals().text_color();
            let font_size_bits = font.size.to_bits();
            let ppp_bits = ui.ctx().pixels_per_point().to_bits();
            let label_hash = super::fnv1a64(self.label.as_bytes());
            let width_cache_id = egui::Id::unique((
                "copy-button-width",
                self.primary,
                label_hash,
                font_size_bits,
                ppp_bits,
            ));
            let text_width = ui
                .ctx()
                .data(|data| data.get_temp::<CopyWidthCache>(width_cache_id))
                .filter(|cached| {
                    cached.font_size_bits == font_size_bits
                        && cached.ppp_bits == ppp_bits
                        && cached.label_hash == label_hash
                })
                .map(|cached| cached.width)
                .unwrap_or_else(|| {
                    let measured = ui.fonts_mut(|fonts| {
                        let label_w = fonts
                            .layout(
                                self.label.to_owned(),
                                font.clone(),
                                text_color,
                                f32::INFINITY,
                            )
                            .size()
                            .x;
                        let copied_w = fonts
                            .layout("Copied".to_owned(), font.clone(), text_color, f32::INFINITY)
                            .size()
                            .x;
                        label_w.max(copied_w)
                    });
                    ui.ctx().data_mut(|data| {
                        data.insert_temp(
                            width_cache_id,
                            CopyWidthCache {
                                font_size_bits,
                                ppp_bits,
                                label_hash,
                                width: measured,
                            },
                        );
                    });
                    measured
                });
            const ICON_SIDE: f32 = 14.0;
            const ICON_GAP: f32 = 5.0;
            let width =
                ui.spacing().button_padding.x.mul_add(2.0, text_width) + ICON_SIDE + ICON_GAP;
            let icon_color = if self.primary {
                ui.visuals().selection.stroke.color
            } else if copied {
                appearance::accent_color(ui.visuals())
            } else {
                ui.visuals().weak_text_color()
            };
            let icon = egui::Atom::paint(egui::Vec2::splat(ICON_SIDE), move |ui, args| {
                if copied {
                    super::icons::paint_check(ui, args.rect, icon_color);
                } else {
                    super::icons::paint_copy(ui, args.rect, icon_color);
                }
            });
            let mut text = RichText::new(if copied { "Copied" } else { self.label }).font(font);
            if self.primary {
                text = text.color(ui.visuals().selection.stroke.color);
            }
            let mut button = egui::Button::new((icon, text))
                .gap(ICON_GAP)
                .min_size(egui::vec2(width.max(self.min_size.x), self.min_size.y));
            if let Some(radius) = self.corner_radius {
                button = button.corner_radius(radius);
            }
            let response = if self.primary {
                ui.scope(|ui| {
                    appearance::apply_primary_button_visuals(ui.visuals_mut());
                    ui.add(button)
                })
                .inner
            } else {
                if self.quiet {
                    button = button.frame_when_inactive(false);
                }
                ui.add(button)
            }
            .accessible_name(self.accessible_name.unwrap_or(self.label))
            .on_hover_cursor(egui::CursorIcon::PointingHand);
            if let Some(tooltip) = self.tooltip {
                response.on_hover_text(tooltip)
            } else {
                response
            }
        };
        if response.clicked() {
            ui.ctx().copy_text(contents());
            ui.ctx().data_mut(|data| {
                data.insert_temp(
                    self.feedback,
                    CopyFeedback {
                        source: self.source,
                        until: now + self.confirmation_duration.as_secs_f64(),
                    },
                );
            });
            ui.ctx().request_repaint();
            ui.ctx().request_repaint_after(self.confirmation_duration);
        } else if let Some(until) = until {
            let remaining =
                Duration::try_from_secs_f64(until - now).unwrap_or(self.confirmation_duration);
            ui.ctx().request_repaint_after(remaining);
        }
        response
    }
}

/// One transient confirmation per control, regardless of content revisions.
#[derive(Clone, Copy)]
struct CopyFeedback {
    source: egui::Id,
    until: f64,
}

/// Cached measured button label width keyed by font size, scale, and label hash.
#[derive(Clone, Copy)]
struct CopyWidthCache {
    font_size_bits: u32,
    ppp_bits: u32,
    label_hash: u64,
    width: f32,
}

/// Progress spinner throttled to ~12.5 Hz so idle/background waits never drive 60+ Hz redraws.
#[must_use]
pub(super) struct ThrottledSpinner {
    size: Option<f32>,
    color: Option<egui::Color32>,
}

impl ThrottledSpinner {
    pub(super) const fn new() -> Self {
        Self {
            size: None,
            color: None,
        }
    }

    pub(super) const fn size(mut self, size: f32) -> Self {
        self.size = Some(size);
        self
    }

    pub(super) const fn color(mut self, color: egui::Color32) -> Self {
        self.color = Some(color);
        self
    }

    pub(super) fn paint_at(&self, ui: &egui::Ui, rect: egui::Rect) {
        if !ui.is_rect_visible(rect) {
            return;
        }
        ui.ctx().request_repaint_after(Duration::from_millis(80));
        let color = self
            .color
            .unwrap_or_else(|| ui.visuals().strong_text_color());
        let radius = (rect.height().min(rect.width()) * 0.5 - 2.0).max(2.0);
        let center = rect.center();
        let time = ui.input(|input| input.time);
        let start = time * std::f64::consts::TAU;
        let sweep = (time * 1.3).sin().mul_add(0.95, 1.45);
        let mut points = Vec::with_capacity(17);
        for step in 0..=16_u8 {
            let angle = start + sweep * (f64::from(step) / 16.0);
            let (sin, cos) = angle.sin_cos();
            #[expect(
                clippy::as_conversions,
                clippy::cast_possible_truncation,
                reason = "Bounded unit-circle coordinates convert from f64 time angle to f32."
            )]
            let offset = egui::vec2(cos as f32, sin as f32) * radius;
            points.push(center + offset);
        }
        ui.painter()
            .add(egui::Shape::line(points, egui::Stroke::new(2.5, color)));
    }
}

impl egui::Widget for ThrottledSpinner {
    fn ui(self, ui: &mut egui::Ui) -> egui::Response {
        let size = self.size.unwrap_or(ui.spacing().interact_size.y);
        let (rect, response) =
            ui.allocate_exact_size(egui::Vec2::splat(size), egui::Sense::hover());
        response.widget_info(|| egui::WidgetInfo::new(egui::Role::ProgressIndicator));
        self.paint_at(ui, rect);
        response
    }
}

/// A standard-sized secondary action, with its label and behavior at the call site.
pub(super) fn action_button(label: &str) -> egui::Button<'_> {
    egui::Button::new(label)
        .min_size(egui::vec2(0.0, 36.0))
        .corner_radius(8)
}

/// A quiet inline notice that follows native theme and high-contrast colors.
pub(super) fn notice_frame(ui: &egui::Ui) -> egui::Frame {
    egui::Frame::new()
        .fill(ui.visuals().faint_bg_color)
        .stroke(ui.visuals().widgets.noninteractive.bg_stroke)
        .corner_radius(12)
        .inner_margin(egui::Margin::symmetric(14, 12))
}

/// Shared dialog chrome; modality and focus ownership belong to the caller.
pub(super) fn dialog_frame(ctx: &egui::Context) -> egui::Frame {
    let visuals = &ctx.global_style().visuals;
    egui::Frame::new()
        .fill(visuals.window_fill)
        .stroke(visuals.window_stroke)
        .shadow(visuals.window_shadow)
        .corner_radius(16)
        .inner_margin(20)
}

/// Theme-scoped primary action button with tactile hover/active feedback.
#[must_use]
pub(super) struct PrimaryButton<'a>(egui::Button<'a>);

impl PrimaryButton<'_> {
    pub(super) fn min_size(mut self, min_size: egui::Vec2) -> Self {
        self.0 = self.0.min_size(min_size);
        self
    }

    pub(super) fn corner_radius(mut self, corner_radius: impl Into<egui::CornerRadius>) -> Self {
        self.0 = self.0.corner_radius(corner_radius);
        self
    }
}

impl egui::Widget for PrimaryButton<'_> {
    fn ui(self, ui: &mut egui::Ui) -> egui::Response {
        ui.scope(|ui| {
            appearance::apply_primary_button_visuals(ui.visuals_mut());
            ui.add(self.0)
        })
        .inner
    }
}

/// Use the current theme's paired selection colors for a primary action.
pub(super) fn primary_button(ui: &egui::Ui, text: &str) -> PrimaryButton<'static> {
    PrimaryButton(
        egui::Button::new(strong_text(ui, text, 14.0).color(ui.visuals().selection.stroke.color))
            .corner_radius(8),
    )
}

/// Primary action with a trailing vector icon (used by Queue).
pub(super) fn primary_icon_button(
    ui: &egui::Ui,
    text: &str,
    paint_icon: impl Fn(&egui::Ui, egui::Rect, egui::Color32) + Send + Sync + 'static,
) -> PrimaryButton<'static> {
    let color = ui.visuals().selection.stroke.color;
    let icon = egui::Atom::paint(egui::Vec2::splat(14.0), move |ui, args| {
        paint_icon(ui, args.rect, args.fallback_text_color);
    });
    PrimaryButton(
        egui::Button::new((strong_text(ui, text, 14.0).color(color), icon))
            .gap(6.0)
            .corner_radius(18),
    )
}

/// Circular primary icon button (used by Send and Stop in the floating composer).
pub(super) fn primary_circle_icon_button(
    ui: &mut egui::Ui,
    enabled: bool,
    size: f32,
    radius: u8,
    paint_icon: impl FnOnce(&egui::Ui, egui::Rect, egui::Color32),
) -> egui::Response {
    let high_contrast = appearance::is_high_contrast(ui.visuals());
    let response = ui
        .scope(|ui| {
            ui.spacing_mut().interact_size = egui::Vec2::splat(size);
            ui.spacing_mut().button_padding = egui::Vec2::ZERO;
            if enabled || high_contrast {
                appearance::apply_primary_button_visuals(ui.visuals_mut());
            } else {
                let visuals = ui.visuals_mut();
                let muted = visuals.widgets.inactive.weak_bg_fill;
                let stroke = visuals.widgets.noninteractive.bg_stroke;
                let fg = visuals.weak_text_color().gamma_multiply(0.5);
                for widget in [
                    &mut visuals.widgets.noninteractive,
                    &mut visuals.widgets.inactive,
                ] {
                    widget.weak_bg_fill = muted;
                    widget.bg_fill = muted;
                    widget.bg_stroke = stroke;
                    widget.fg_stroke.color = fg;
                }
            }
            ui.add_enabled(
                enabled,
                egui::Button::new(())
                    .min_size(egui::Vec2::splat(size))
                    .corner_radius(radius),
            )
        })
        .inner
        .on_hover_cursor(egui::CursorIcon::PointingHand);
    let icon_color = if enabled || high_contrast {
        ui.visuals().selection.stroke.color
    } else {
        ui.visuals().weak_text_color().gamma_multiply(0.5)
    };
    paint_icon(ui, response.rect, icon_color);
    response
}

/// Use the current theme's paired selection colors for a primary action with a throttled loading indicator.
pub(super) fn primary_loading_button(ui: &egui::Ui, text: &str) -> PrimaryButton<'static> {
    let color = ui.visuals().selection.stroke.color;
    let spinner = egui::Atom::paint(egui::Vec2::splat(16.0), move |ui, args| {
        ThrottledSpinner::new().color(color).paint_at(ui, args.rect);
    });
    PrimaryButton(
        egui::Button::new((spinner, strong_text(ui, text, 14.0).color(color)))
            .gap(8.0)
            .corner_radius(8),
    )
}

pub(super) fn choice_text(ui: &egui::Ui, text: &str, selected: bool) -> RichText {
    if selected {
        strong_text(ui, text, 14.0).color(ui.visuals().selection.stroke.color)
    } else {
        RichText::new(text).color(ui.visuals().text_color())
    }
}

/// An icon-and-label choice announcing its selected state.
pub(super) fn choice_button_atoms<'a>(
    contents: impl egui::IntoAtoms<'a>,
    selected: bool,
) -> egui::Button<'a> {
    egui::Button::selectable(selected, contents).corner_radius(10)
}

/// A choice announces its selected state, unlike a popup opener.
pub(super) fn choice_button(ui: &egui::Ui, text: &str, selected: bool) -> egui::Button<'static> {
    choice_button_atoms(choice_text(ui, text, selected), selected)
}

/// De-emphasize secondary actions while retaining hover and keyboard feedback.
pub(super) fn quiet_button<'a>(contents: impl egui::IntoAtoms<'a>) -> egui::Button<'a> {
    egui::Button::new(contents)
        .frame_when_inactive(false)
        .corner_radius(8)
}

/// Keep popup openers consistent across native themes without toggle semantics.
pub(super) fn toolbar_button(ui: &mut egui::Ui, text: &str, active: bool) -> egui::Response {
    let color = if active {
        ui.visuals().selection.stroke.color
    } else {
        ui.visuals().text_color()
    };
    let chevron = egui::Atom::paint(egui::Vec2::splat(10.0), move |ui, args| {
        super::icons::paint_chevron(ui, args.rect, color, super::icons::ChevronDir::Down);
    });
    toolbar_action(
        ui,
        (RichText::new(text).size(13.0).color(color), chevron),
        active,
    )
}

/// Compact icon-only popup opener with the same active highlight and non-toggle semantics.
pub(super) fn toolbar_icon_button(
    ui: &mut egui::Ui,
    paint_icon: impl FnOnce(&egui::Ui, egui::Rect, egui::Color32),
    active: bool,
) -> egui::Response {
    let response = ui
        .scope(|ui| {
            ui.spacing_mut().interact_size = egui::Vec2::splat(32.0);
            ui.spacing_mut().button_padding = egui::Vec2::ZERO;
            let mut button = egui::Button::new(())
                .corner_radius(16)
                .min_size(egui::Vec2::splat(32.0))
                .with_class_if(egui::Button::CLASS_SELECTED, active);
            if !active {
                button = button.frame_when_inactive(false);
            }
            ui.add(button)
        })
        .inner
        .on_hover_cursor(egui::CursorIcon::PointingHand);
    let icon_color = if active {
        ui.visuals().selection.stroke.color
    } else if appearance::is_high_contrast(ui.visuals()) {
        ui.style().interact(&response).fg_stroke.color
    } else if response.hovered() || response.has_focus() {
        ui.visuals().text_color()
    } else {
        ui.visuals().weak_text_color()
    };
    paint_icon(ui, response.rect, icon_color);
    response
}

/// Draw arbitrary toolbar contents with the same scoped geometry and feedback.
pub(super) fn toolbar_action<'a>(
    ui: &mut egui::Ui,
    contents: impl egui::IntoAtoms<'a>,
    active: bool,
) -> egui::Response {
    ui.scope(|ui| {
        ui.spacing_mut().interact_size.y = 32.0;
        ui.spacing_mut().button_padding = egui::vec2(10.0, 6.0);
        let mut button = egui::Button::new(contents)
            .gap(7.0)
            .corner_radius(16)
            .min_size(egui::vec2(0.0, 32.0))
            // Highlight the setting represented by the opener. Its action
            // still opens a popup rather than directly toggling a setting.
            .with_class_if(egui::Button::CLASS_SELECTED, active);
        if !active {
            button = button.frame_when_inactive(false);
        }
        ui.add(button)
    })
    .inner
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui_kittest::{Harness, kittest::Queryable as _};

    #[test]
    fn copy_button_builds_complete_payload_only_on_activation_and_preserves_geometry() {
        struct Fixture {
            payload: String,
            productions: usize,
            copied: Option<String>,
        }

        let mut control = Harness::builder()
            .with_size([420.0, 100.0])
            .with_context_setup(super::super::configure)
            .build_ui_state(
                |ui, fixture: &mut Fixture| {
                    let id = ui.make_persistent_id("lazy-copy");
                    CopyButton::new("Copy complete message", id)
                        .min_size(egui::vec2(0.0, 36.0))
                        .corner_radius(8)
                        .primary(true)
                        .confirmation_duration(Duration::from_secs(2))
                        .show(ui, || {
                            fixture.productions += 1;
                            fixture.payload.clone()
                        });
                    ui.ctx().output(|output| {
                        for command in &output.commands {
                            if let egui::OutputCommand::CopyText(text) = command {
                                fixture.copied = Some(text.clone());
                            }
                        }
                    });
                },
                Fixture {
                    payload: "Complete Unicode details: 日本語 🌱\r\n".repeat(1_000),
                    productions: 0,
                    copied: None,
                },
            );
        control.run();
        assert_eq!(control.state().productions, 0);
        assert!(control.state().copied.is_none());
        let before = control
            .get_by_role_and_label(egui::Role::Button, "Copy complete message")
            .rect();
        control
            .get_by_role_and_label(egui::Role::Button, "Copy complete message")
            .click();
        control.run();
        assert_eq!(control.state().productions, 1);
        assert_eq!(
            control.state().copied.as_deref(),
            Some(control.state().payload.as_str())
        );
        let after = control
            .get_by_role_and_label(egui::Role::Button, "Copy complete message")
            .rect();
        assert!((before.width() - after.width()).abs() < 0.5);
        assert!((before.height() - after.height()).abs() < 0.5);
        control.run();
        assert_eq!(control.state().productions, 1);
    }

    #[test]
    fn copy_button_reuses_one_feedback_slot_across_sources_and_removes_expired_confirmation() {
        struct Fixture {
            source: u64,
        }

        let mut control = Harness::builder()
            .with_size([200.0, 100.0])
            .with_context_setup(super::super::configure)
            .build_ui_state(
                |ui, fixture: &mut Fixture| {
                    let slot = ui.make_persistent_id("bounded-copy-feedback");
                    CopyButton::new("Copy", slot)
                        .source(egui::Id::unique(fixture.source))
                        .show(ui, || format!("Payload {}", fixture.source));
                },
                Fixture { source: 0 },
            );
        for source in 0..16 {
            control.state_mut().source = source;
            control.step();
            assert_eq!(
                control
                    .ctx
                    .data(egui::util::IdTypeMap::count::<CopyFeedback>),
                0
            );
            let before = control
                .get_by_role_and_label(egui::Role::Button, "Copy")
                .rect();
            control
                .get_by_role_and_label(egui::Role::Button, "Copy")
                .click();
            control.step();
            control.step();
            assert_eq!(
                control
                    .ctx
                    .data(egui::util::IdTypeMap::count::<CopyFeedback>),
                1
            );
            let after = control
                .get_by_role_and_label(egui::Role::Button, "Copy")
                .rect();
            assert!((before.width() - after.width()).abs() < 0.5);
            assert!((before.height() - after.height()).abs() < 0.5);
        }
        let expired = control.ctx.input(|input| input.time) + 2.0;
        control.input_mut().time = Some(expired);
        control.step();
        assert_eq!(
            control
                .ctx
                .data(egui::util::IdTypeMap::count::<CopyFeedback>),
            0
        );
        assert_eq!(
            control
                .ctx
                .data(egui::util::IdTypeMap::count::<CopyWidthCache>),
            1
        );
    }

    #[test]
    fn throttled_spinner_schedules_delayed_repaint_and_announces_progress_role() {
        let delays = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let recorded = std::sync::Arc::clone(&delays);
        let mut harness = Harness::builder()
            .with_size([120.0, 80.0])
            .with_context_setup(move |ctx| {
                super::super::configure(ctx);
                let recorded = std::sync::Arc::clone(&recorded);
                ctx.set_request_repaint_callback(move |info| {
                    if let Ok(mut list) = recorded.lock() {
                        list.push(info.delay);
                    }
                });
            })
            .build_ui(|ui| {
                ui.add(ThrottledSpinner::new().size(16.0));
            });
        if let Ok(mut list) = delays.lock() {
            list.clear();
        }
        harness.step();
        assert!(
            harness
                .query_by_role(egui::Role::ProgressIndicator)
                .is_some()
        );
        let recorded_delays = delays.lock().map(|list| list.clone()).unwrap_or_default();
        assert!(
            recorded_delays
                .iter()
                .any(|delay| *delay >= Duration::from_millis(50)),
            "expected throttled spinner repaint delay, got {recorded_delays:?}"
        );
        assert!(
            recorded_delays
                .iter()
                .all(|delay| *delay >= Duration::from_millis(50)),
            "spinner must not request immediate 0ms repaints: {recorded_delays:?}"
        );
    }

    #[test]
    fn primary_loading_button_renders_spinner_and_schedules_throttled_repaint() {
        use egui_kittest::kittest::NodeT as _;

        let delays = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let recorded = std::sync::Arc::clone(&delays);
        let mut harness = Harness::builder()
            .with_size([360.0, 120.0])
            .with_context_setup(move |ctx| {
                super::super::configure(ctx);
                let recorded = std::sync::Arc::clone(&recorded);
                ctx.set_request_repaint_callback(move |info| {
                    if let Ok(mut list) = recorded.lock() {
                        list.push(info.delay);
                    }
                });
            })
            .build_ui(|ui| {
                ui.add_enabled(false, primary_loading_button(ui, "Restart to update"));
                ui.add_enabled(false, primary_button(ui, "Plain restart"));
            });
        if let Ok(mut list) = delays.lock() {
            list.clear();
        }
        harness.step();
        let loading = harness.get_by_role_and_label(egui::Role::Button, "Restart to update");
        assert!(loading.accesskit_node().is_disabled());
        let plain = harness.get_by_role_and_label(egui::Role::Button, "Plain restart");
        assert!(loading.rect().width() > plain.rect().width());
        let recorded_delays = delays.lock().map(|list| list.clone()).unwrap_or_default();
        assert!(
            recorded_delays
                .iter()
                .any(|delay| *delay >= Duration::from_millis(50)),
            "expected throttled spinner repaint delay, got {recorded_delays:?}"
        );
        assert!(
            recorded_delays
                .iter()
                .all(|delay| *delay >= Duration::from_millis(50)),
            "spinner must not request immediate 0ms repaints: {recorded_delays:?}"
        );
    }

    #[test]
    fn quiet_copy_button_preserves_geometry_and_accessible_name_on_click() {
        let mut copied: Option<String> = None;
        let mut control = Harness::builder()
            .with_size([200.0, 100.0])
            .with_context_setup(super::super::configure)
            .build_ui_state(
                |ui, copied: &mut Option<String>| {
                    let id = ui.make_persistent_id("quiet-copy");
                    CopyButton::new("Copy", id)
                        .quiet(true)
                        .min_size(egui::vec2(0.0, 32.0))
                        .corner_radius(8)
                        .show(ui, || "Hello".to_owned());
                    ui.ctx().output(|output| {
                        for command in &output.commands {
                            if let egui::OutputCommand::CopyText(text) = command {
                                *copied = Some(text.clone());
                            }
                        }
                    });
                },
                None,
            );
        control.run();
        let before = control
            .get_by_role_and_label(egui::Role::Button, "Copy")
            .rect();
        control
            .get_by_role_and_label(egui::Role::Button, "Copy")
            .click();
        control.run();
        let after = control
            .get_by_role_and_label(egui::Role::Button, "Copy")
            .rect();
        assert!((before.width() - after.width()).abs() < 0.5);
        assert!((before.height() - after.height()).abs() < 0.5);
        std::mem::swap(&mut copied, control.state_mut());
        assert_eq!(copied.as_deref(), Some("Hello"));
    }

    #[test]
    fn copy_button_icon_only_preserves_square_geometry_and_accessible_name() {
        let mut copied: Option<String> = None;
        let mut control = Harness::builder()
            .with_size([120.0, 80.0])
            .with_context_setup(super::super::configure)
            .build_ui_state(
                |ui, copied: &mut Option<String>| {
                    let id = ui.make_persistent_id("icon-only-copy");
                    CopyButton::new("Copy", id)
                        .quiet(true)
                        .icon_only(true)
                        .min_size(egui::Vec2::splat(32.0))
                        .corner_radius(8)
                        .tooltip("Copy message")
                        .show(ui, || "Payload".to_owned());
                    ui.ctx().output(|output| {
                        for command in &output.commands {
                            if let egui::OutputCommand::CopyText(text) = command {
                                *copied = Some(text.clone());
                            }
                        }
                    });
                },
                None,
            );
        control.run();
        let before = control
            .get_by_role_and_label(egui::Role::Button, "Copy")
            .rect();
        assert!((before.width() - 32.0).abs() < 0.5);
        assert!((before.height() - 32.0).abs() < 0.5);
        control
            .get_by_role_and_label(egui::Role::Button, "Copy")
            .click();
        control.run();
        let after = control
            .get_by_role_and_label(egui::Role::Button, "Copy")
            .rect();
        assert!((before.width() - after.width()).abs() < 0.5);
        assert!((before.height() - after.height()).abs() < 0.5);
        std::mem::swap(&mut copied, control.state_mut());
        assert_eq!(copied.as_deref(), Some("Payload"));
    }
}
