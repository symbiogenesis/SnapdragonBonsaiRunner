//! A single, native status line beneath Settings, with full accessible descriptions.
use super::{State, appearance, egui};
use std::sync::Arc;

#[derive(Clone, Copy)]
enum StatusTone {
    Active,
    Pending,
    Caution,
    Muted,
}

impl State {
    pub(super) fn sidebar_status(&self, ui: &mut egui::Ui) {
        let (model, description, tone, filled) = if self.preview {
            ("Preview", "Interface preview", StatusTone::Muted, false)
        } else if self.model.busy() {
            ("Replying", "Model responding", StatusTone::Active, true)
        } else if self.model.ready() {
            ("Ready", "Model ready", StatusTone::Active, true)
        } else if self.model.reloadable() {
            ("Paused", "Model paused", StatusTone::Caution, true)
        } else if self.model == super::ModelLifecycle::Stopping {
            ("Stopping", "Stopping response", StatusTone::Pending, false)
        } else if self.model.stopping() {
            ("Stopping", "Releasing model", StatusTone::Pending, false)
        } else if self.model.waiting_model() {
            ("Loading", "Preparing model", StatusTone::Pending, false)
        } else {
            ("Offline", "Model unavailable", StatusTone::Muted, true)
        };
        let saving_description = if self.save_conversations {
            "Conversation saving is on for drafts and history on this device. Change it in Settings → Privacy."
        } else {
            "Conversation saving is off. Conversations stay in this window. Change it in Settings → Privacy."
        };
        let galleys = cached_galleys(ui, model);
        // Include the status dot, two icons, and their four-point label gaps. Only the gaps
        // between groups tighten on a narrow dock; text keeps its natural width.
        let content_width =
            galleys.model.size().x + galleys.history.size().x + galleys.private.size().x + 48.0;
        let available = ui.available_width();
        let group_gap = ((available - content_width) * 0.5).clamp(0.0, 14.0);
        let inset = (2.0_f32.mul_add(-group_gap, available - content_width) * 0.5).max(0.0);
        let dot_color = status_dot_color(ui.visuals(), tone);
        let is_active = matches!(tone, StatusTone::Active);
        super::navigation::bounded_width(ui, |ui| {
            ui.allocate_ui_with_layout(
                egui::vec2(available, 0.0),
                egui::Layout::left_to_right(egui::Align::Center).with_main_wrap(false),
                |ui| {
                    ui.spacing_mut().item_spacing.x = 0.0;
                    ui.add_space(inset);
                    status_dot(ui, dot_color, filled, is_active).on_hover_text(description);
                    ui.add_space(4.0);
                    ui.add(egui::Label::new(Arc::clone(&galleys.model)).extend())
                        .accessible_name(description)
                        .on_hover_text(description);
                    ui.add_space(group_gap);
                    history_indicator(ui, self.save_conversations)
                        .on_hover_text(saving_description);
                    ui.add_space(4.0);
                    ui.add(egui::Label::new(Arc::clone(&galleys.history)).extend())
                        .accessible_name(saving_description)
                        .on_hover_text(saving_description);
                    ui.add_space(group_gap);
                    privacy_icon(ui).on_hover_text("Private · On your device");
                    ui.add_space(4.0);
                    ui.add(egui::Label::new(Arc::clone(&galleys.private)).extend())
                        .accessible_name("Private · On your device")
                        .on_hover_text("Private · On your device");
                },
            );
        });
    }
}

fn status_dot_color(visuals: &egui::Visuals, tone: StatusTone) -> egui::Color32 {
    if appearance::is_high_contrast(visuals) {
        return visuals.text_color();
    }
    match tone {
        StatusTone::Active => {
            if visuals.dark_mode {
                egui::Color32::from_rgb(132, 186, 134)
            } else {
                egui::Color32::from_rgb(66, 132, 76)
            }
        }
        StatusTone::Pending | StatusTone::Caution => visuals.warn_fg_color,
        StatusTone::Muted => visuals.weak_text_color(),
    }
}

fn status_dot(
    ui: &mut egui::Ui,
    color: egui::Color32,
    filled: bool,
    is_active: bool,
) -> egui::Response {
    let (slot, response) = ui.allocate_exact_size(egui::vec2(10.0, 12.0), egui::Sense::hover());
    if !ui.is_rect_visible(slot) {
        return response;
    }
    let center = slot.center();
    if filled {
        if is_active && !appearance::is_high_contrast(ui.visuals()) {
            ui.painter()
                .circle_filled(center, 5.2, color.gamma_multiply(0.22));
        }
        ui.painter().circle_filled(center, 3.0, color);
    } else {
        ui.painter()
            .circle_stroke(center, 2.75, egui::Stroke::new(1.3, color));
    }
    response
}

#[derive(Clone)]
struct SidebarStatusGalleys {
    model_label: &'static str,
    font: egui::FontId,
    text_color: egui::Color32,
    weak_color: egui::Color32,
    pixels_per_point_bits: u32,
    model: Arc<egui::Galley>,
    history: Arc<egui::Galley>,
    private: Arc<egui::Galley>,
}

fn cached_galleys(ui: &egui::Ui, model_label: &'static str) -> SidebarStatusGalleys {
    let font = egui::TextStyle::Small.resolve(ui.style());
    let text_color = ui.visuals().text_color();
    let weak_color = ui.visuals().weak_text_color();
    let pixels_per_point_bits = ui.ctx().pixels_per_point().to_bits();
    let cache_id = egui::Id::unique("sidebar-status-galleys");
    if let Some(cached) = ui
        .ctx()
        .data(|data| data.get_temp::<SidebarStatusGalleys>(cache_id))
        && cached.font == font
        && cached.text_color == text_color
        && cached.weak_color == weak_color
        && cached.pixels_per_point_bits == pixels_per_point_bits
    {
        if cached.model_label == model_label {
            return cached;
        }
        let updated = SidebarStatusGalleys {
            model_label,
            model: ui
                .painter()
                .layout_no_wrap(model_label.to_owned(), font, text_color),
            ..cached
        };
        let result = updated.clone();
        ui.ctx()
            .data_mut(|data| data.insert_temp(cache_id, updated));
        return result;
    }
    let created = SidebarStatusGalleys {
        model_label,
        model: ui
            .painter()
            .layout_no_wrap(model_label.to_owned(), font.clone(), text_color),
        history: ui
            .painter()
            .layout_no_wrap("History".to_owned(), font.clone(), weak_color),
        private: ui
            .painter()
            .layout_no_wrap("Private".to_owned(), font.clone(), weak_color),
        font,
        text_color,
        weak_color,
        pixels_per_point_bits,
    };
    let result = created.clone();
    ui.ctx()
        .data_mut(|data| data.insert_temp(cache_id, created));
    result
}

fn history_indicator(ui: &mut egui::Ui, enabled: bool) -> egui::Response {
    let (calendar, response) =
        ui.allocate_exact_size(egui::Vec2::splat(16.0), egui::Sense::hover());
    if !ui.is_rect_visible(calendar) {
        return response;
    }
    let point = |x, y| calendar.min + egui::vec2(x, y);
    let stroke = egui::Stroke::new(1.2, ui.visuals().weak_text_color());
    let painter = ui.painter_at(calendar);
    painter.rect_stroke(
        egui::Rect::from_min_max(point(1.5, 3.0), point(14.5, 14.5)),
        1.5,
        stroke,
        egui::StrokeKind::Middle,
    );
    for x in [5.0, 11.0] {
        painter.line_segment([point(x, 1.0), point(x, 4.5)], stroke);
    }
    painter.line_segment([point(1.5, 6.0), point(14.5, 6.0)], stroke);
    // State stays legible without relying on color or a tiny switch thumb.
    let state_stroke = egui::Stroke::new(1.4, ui.visuals().text_color());
    if enabled {
        painter.add(egui::Shape::line(
            vec![point(4.5, 10.2), point(6.8, 12.3), point(11.5, 8.0)],
            state_stroke,
        ));
    } else {
        painter.line_segment([point(2.0, 14.0), point(14.0, 2.0)], state_stroke);
    }
    response
}

fn privacy_icon(ui: &mut egui::Ui) -> egui::Response {
    let (lock, response) = ui.allocate_exact_size(egui::vec2(10.0, 12.0), egui::Sense::hover());
    if !ui.is_rect_visible(lock) {
        return response;
    }
    let stroke = egui::Stroke::new(1.2, ui.visuals().weak_text_color());
    ui.painter().rect_stroke(
        egui::Rect::from_min_max(
            lock.min + egui::vec2(2.5, 1.0),
            lock.min + egui::vec2(7.5, 8.0),
        ),
        2.5,
        stroke,
        egui::StrokeKind::Inside,
    );
    ui.painter().rect(
        egui::Rect::from_min_max(lock.min + egui::vec2(1.0, 5.0), lock.max),
        1.5,
        ui.visuals().window_fill,
        stroke,
        egui::StrokeKind::Inside,
    );
    response
}
