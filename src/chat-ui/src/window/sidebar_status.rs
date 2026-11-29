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

#[derive(Clone, Copy)]
struct ModelStatusPresentation {
    label: &'static str,
    description: &'static str,
    tone: StatusTone,
    filled: bool,
}

impl State {
    fn model_status_presentation(&self) -> ModelStatusPresentation {
        let (label, description, tone, filled) = if self.preview {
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
        ModelStatusPresentation {
            label,
            description,
            tone,
            filled,
        }
    }

    pub(super) fn sidebar_status_row_height(&self, ui: &egui::Ui) -> f32 {
        let presentation = self.model_status_presentation();
        cached_galleys(ui, presentation.label)
            .model
            .size()
            .y
            .max(14.0)
            .max(ui.spacing().interact_size.y)
    }

    pub(super) fn sidebar_status(&self, ui: &mut egui::Ui) {
        let presentation = self.model_status_presentation();
        let saving_description = if self.save_conversations {
            "Conversation saving is on for drafts and history on this device. Change it in Settings → Privacy."
        } else {
            "Conversation saving is off. Conversations stay in this window. Change it in Settings → Privacy."
        };
        let galleys = cached_galleys(ui, presentation.label);
        // Include the status dot, two icons, and their four-point label gaps. Only the gaps
        // between groups tighten on a narrow dock; text keeps its natural width.
        let content_width =
            galleys.model.size().x + galleys.history.size().x + galleys.private.size().x + 52.0;
        let available = ui.available_width();
        let row_height = self.sidebar_status_row_height(ui);
        let group_gap = ((available - content_width) * 0.5).clamp(0.0, 14.0);
        let inset = (2.0_f32.mul_add(-group_gap, available - content_width) * 0.5).max(0.0);
        let dot_color = status_dot_color(ui.visuals(), presentation.tone);
        let is_active = matches!(presentation.tone, StatusTone::Active);
        super::navigation::bounded_width(ui, |ui| {
            ui.allocate_ui_with_layout(
                egui::vec2(available, row_height),
                egui::Layout::left_to_right(egui::Align::Center).with_main_wrap(false),
                |ui| {
                    ui.spacing_mut().item_spacing.x = 0.0;
                    ui.add_space(inset);
                    status_dot(ui, dot_color, presentation.filled, is_active)
                        .on_hover_text(presentation.description);
                    ui.add_space(4.0);
                    ui.add(egui::Label::new(Arc::clone(&galleys.model)).extend())
                        .accessible_name(presentation.description)
                        .on_hover_text(presentation.description);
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

    pub(super) fn collapsed_sidebar_status(&self, ui: &mut egui::Ui) {
        let presentation = self.model_status_presentation();
        let dot_color = status_dot_color(ui.visuals(), presentation.tone);
        let is_active = matches!(presentation.tone, StatusTone::Active);
        let available = ui.available_width();
        let height = self.sidebar_status_row_height(ui);
        super::navigation::bounded_width(ui, |ui| {
            let (slot, response) =
                ui.allocate_exact_size(egui::vec2(available, height), egui::Sense::hover());
            response.widget_info(|| {
                egui::WidgetInfo::labeled(
                    egui::Role::Label,
                    ui.is_enabled(),
                    presentation.description,
                )
            });
            if ui.is_rect_visible(slot) {
                paint_status_dot(ui, slot.center(), dot_color, presentation.filled, is_active);
            }
            response.on_hover_text(presentation.description);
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

fn paint_status_dot(
    ui: &egui::Ui,
    center: egui::Pos2,
    color: egui::Color32,
    filled: bool,
    is_active: bool,
) {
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
}

fn status_dot(
    ui: &mut egui::Ui,
    color: egui::Color32,
    filled: bool,
    is_active: bool,
) -> egui::Response {
    let (slot, response) = ui.allocate_exact_size(egui::vec2(12.0, 14.0), egui::Sense::hover());
    if !ui.is_rect_visible(slot) {
        return response;
    }
    paint_status_dot(ui, slot.center(), color, filled, is_active);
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
        ui.allocate_exact_size(egui::Vec2::splat(14.0), egui::Sense::hover());
    if !ui.is_rect_visible(calendar) {
        return response;
    }
    super::icons::paint_history_calendar(
        ui,
        calendar,
        ui.visuals().weak_text_color(),
        ui.visuals().text_color(),
        enabled,
    );
    response
}

fn privacy_icon(ui: &mut egui::Ui) -> egui::Response {
    let (lock, response) = ui.allocate_exact_size(egui::Vec2::splat(14.0), egui::Sense::hover());
    if !ui.is_rect_visible(lock) {
        return response;
    }
    super::icons::paint_lock(
        ui,
        lock,
        ui.visuals().weak_text_color(),
        ui.visuals().window_fill,
    );
    response
}
