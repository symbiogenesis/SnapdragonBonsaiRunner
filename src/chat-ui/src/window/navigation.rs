//! Responsive native navigation and device-local appearance integration.
use super::{State, appearance, egui};

mod controls;

pub(super) const DOCK_THRESHOLD: f32 = 900.0;
pub(super) const SIDEBAR_MARGIN: egui::Margin = egui::Margin {
    left: 16,
    right: 16,
    top: 16,
    bottom: 8,
};
pub(super) const SIDEBAR_FOOTER_MARGIN: egui::Margin = egui::Margin {
    left: 0,
    right: 0,
    top: 10,
    bottom: 2,
};
pub(super) const SIDEBAR_FOOTER_SPACING: f32 = 8.0;
pub(super) const NAV_BUTTON_SIZE: f32 = controls::NAV_BUTTON_SIZE;
// Narrow rail compacts horizontal padding (4 + 36 + 4) to preserve minimum-window workspace width;
// docked rail matches expanded sidebar horizontal padding (16 + 36 + 16) so the toggle stays aligned.
pub(super) const NARROW_RAIL_WIDTH: f32 = 44.0;
pub(super) const DOCKED_RAIL_WIDTH: f32 = 68.0;
const NARROW_RAIL_MARGIN: egui::Margin = egui::Margin {
    left: 4,
    right: 4,
    top: SIDEBAR_MARGIN.top,
    bottom: SIDEBAR_MARGIN.bottom,
};

pub(super) const fn rail_width(narrow: bool) -> f32 {
    if narrow {
        NARROW_RAIL_WIDTH
    } else {
        DOCKED_RAIL_WIDTH
    }
}

pub(super) fn bounded_width(ui: &mut egui::Ui, contents: impl FnOnce(&mut egui::Ui)) {
    // Keep unwrapped labels from increasing their parent's measured width.
    let rect = ui.available_rect_before_wrap();
    let mut content = ui.new_child(egui::UiBuilder::new().max_rect(rect));
    content.shrink_clip_rect(rect);
    contents(&mut content);
    let used = egui::Rect::from_min_size(rect.min, egui::vec2(rect.width(), content.min_size().y));
    ui.allocate_rect(used, egui::Sense::empty());
}

impl State {
    pub(super) fn attach_appearance(
        &mut self,
        opened: std::io::Result<(appearance::Store, appearance::Preferences)>,
        ctx: &egui::Context,
    ) {
        match opened {
            Ok((store, preferences)) => {
                self.appearance = preferences;
                self.appearance_store = Some(store);
            }
            Err(_) => self
                .record("Could not open appearance preferences. Using defaults for this window."),
        }
        self.appearance.apply(ctx);
    }

    pub(super) fn appearance_changed(&mut self, ctx: &egui::Context) {
        self.appearance.apply(ctx);
        self.poll_appearance(ctx);
        ctx.request_repaint();
    }

    pub(super) fn poll_appearance(&mut self, ctx: &egui::Context) {
        let Some(store) = &mut self.appearance_store else {
            return;
        };
        let failed = store.take_error();
        let queue_failed = store.needs_queue(self.appearance)
            && !ctx.input(|input| input.pointer.any_down())
            && store.queue(self.appearance).is_err();
        if failed || queue_failed {
            self.record(
                "Could not save appearance preferences. Your conversations are saved separately.",
            );
        }
    }

    pub(super) fn toggle_navigation(&mut self, ctx: &egui::Context) {
        if ctx.content_rect().width() < DOCK_THRESHOLD {
            self.sidebar_open = !self.sidebar_open;
            self.sidebar_focus = self.sidebar_open;
            self.focus_composer = !self.sidebar_open;
            ctx.request_repaint();
        } else {
            self.sidebar_open = false;
            self.appearance.sidebar_visible = !self.appearance.sidebar_visible;
            self.appearance_changed(ctx);
        }
    }

    pub(super) fn navigation_button(&mut self, ui: &mut egui::Ui, narrow: bool) {
        let label = if narrow {
            "Conversation menu"
        } else if self.appearance.sidebar_visible {
            "Hide conversations"
        } else {
            "Show conversations"
        };
        let response = controls::navigation_toggle(ui, label);
        if response.clicked() {
            self.toggle_navigation(ui.ctx());
        }
    }

    pub(super) fn collapsed_settings_button(&mut self, ui: &mut egui::Ui) {
        let pending = self.update_pending();
        if controls::settings_icon_button(ui, pending).clicked() {
            self.open_settings(if pending {
                super::settings::Page::Application
            } else {
                super::settings::Page::Response
            });
        }
    }

    fn collapsed_new_chat_button(&mut self, ui: &mut egui::Ui) {
        if controls::new_conversation_icon_button(ui, self.model.workspace_available()).clicked() {
            self.new_chat();
        }
    }

    fn collapsed_sidebar(&mut self, ui: &mut egui::Ui, narrow: bool) {
        let footer_default_height = f32::from(SIDEBAR_FOOTER_MARGIN.top)
            + f32::from(SIDEBAR_FOOTER_MARGIN.bottom)
            + controls::NAV_BUTTON_SIZE * 2.0
            + SIDEBAR_FOOTER_SPACING * 2.0
            + self.sidebar_status_row_height(ui);
        super::settle_panel_height(
            ui,
            "navigation-rail-footer",
            SIDEBAR_FOOTER_MARGIN,
            true,
            Some(footer_default_height),
            |ui| {
                ui.spacing_mut().item_spacing =
                    egui::vec2(SIDEBAR_FOOTER_SPACING, SIDEBAR_FOOTER_SPACING);
                self.collapsed_settings_button(ui);
                self.navigation_button(ui, narrow);
                self.collapsed_sidebar_status(ui);
            },
        );
        ui.add_space(4.0);
        super::branding::logo_mark(ui);
        ui.add_space(8.0);
        self.collapsed_new_chat_button(ui);
    }

    pub(super) fn docked_navigation(&mut self, ui: &mut egui::Ui, narrow: bool) {
        // A drawer never survives a transition back to the docked layout.
        if !narrow {
            self.sidebar_open = false;
            self.sidebar_focus = false;
        }
        if narrow || !self.appearance.sidebar_visible {
            let rail_margin = if narrow {
                NARROW_RAIL_MARGIN
            } else {
                SIDEBAR_MARGIN
            };
            egui::Panel::left("navigation-rail")
                .exact_size(rail_width(narrow))
                .resizable(false)
                .frame(
                    egui::Frame::new()
                        .fill(ui.visuals().window_fill)
                        .inner_margin(rail_margin),
                )
                .show(ui, |ui| {
                    if !(narrow && self.sidebar_open) {
                        bounded_width(ui, |ui| self.collapsed_sidebar(ui, narrow));
                    }
                });
            return;
        }
        let response = egui::Panel::left("navigation")
            .default_size(self.appearance.sidebar_width)
            .size_range(216.0..=340.0)
            .resizable(true)
            .frame(
                egui::Frame::new()
                    .fill(ui.visuals().window_fill)
                    .inner_margin(SIDEBAR_MARGIN),
            )
            .show(ui, |ui| bounded_width(ui, |ui| self.sidebar(ui)));
        self.appearance.sidebar_width = response.response.rect.width().clamp(216.0, 340.0);
    }

    pub(super) fn navigation_drawer(&mut self, ctx: &egui::Context) {
        if !self.sidebar_open || ctx.content_rect().width() >= DOCK_THRESHOLD {
            return;
        }
        if self.rename_conversation.is_some()
            || self.delete_conversation.is_some()
            || self.edit_message.is_some()
        {
            self.sidebar_open = false;
            return;
        }
        let content = ctx.content_rect();
        let width = (self.appearance.sidebar_width + 24.0).min((content.width() - 56.0).max(200.0));
        let (window_fill, window_stroke) = {
            let visuals = &ctx.global_style().visuals;
            (visuals.window_fill, visuals.window_stroke)
        };
        let frame = egui::Frame::new()
            .fill(window_fill)
            .stroke(window_stroke)
            .inner_margin(SIDEBAR_MARGIN)
            .corner_radius(egui::CornerRadius {
                nw: 0,
                ne: 16,
                sw: 0,
                se: 16,
            });
        let total_margin = frame.total_margin().sum();
        let mut close = false;
        let modal = egui::Modal::new(egui::Id::unique("conversation-drawer"))
            .area(
                egui::Area::new(egui::Id::unique("conversation-drawer"))
                    .kind(egui::UiKind::Modal)
                    .order(egui::Order::Foreground)
                    .sense(egui::Sense::hover())
                    .fixed_pos(content.left_top())
                    .movable(false),
            )
            .frame(frame)
            .backdrop_color(egui::Color32::from_black_alpha(100))
            .show(ctx, |ui| {
                ui.set_width((width - total_margin.x).max(160.0));
                ui.set_height((content.height() - total_margin.y).max(200.0));
                let response = controls::drawer_header(ui);
                if self.sidebar_focus {
                    response.request_focus();
                    self.sidebar_focus = false;
                }
                close = response.clicked();
                ui.add_space(8.0);
                bounded_width(ui, |ui| self.sidebar(ui));
            });
        if close || modal.should_close() {
            self.sidebar_open = false;
            self.focus_composer = true;
            ctx.request_repaint();
        }
        if self.rename_conversation.is_some() || self.delete_conversation.is_some() {
            self.sidebar_open = false;
        }
    }
}
