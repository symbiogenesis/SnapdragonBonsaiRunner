//! Stateless conversation controls render borrowed values and emit intent.
use super::Conversation;
use crate::window::{RichText, appearance, controls, egui, history_search};
use std::time::Duration;

pub(super) const ROW_HEIGHT: f32 = 36.0;

#[derive(Clone, Copy)]
pub(super) enum Action {
    Select(u64),
    Rename(u64),
    Copy(u64),
    Delete(u64),
}

pub(super) struct Availability {
    pub(super) select: bool,
    pub(super) rename: bool,
    pub(super) delete: bool,
}

pub(super) struct Row<'a> {
    pub(super) conversation: &'a Conversation,
    pub(super) active: bool,
    pub(super) responding: bool,
    pub(super) queued_count: usize,
    pub(super) copy_available: bool,
    pub(super) availability: Availability,
}

impl Row<'_> {
    pub(super) fn show(&self, ui: &mut egui::Ui, width: f32) -> Option<Action> {
        // Stable identities survive row removal and duplicate titles.
        ui.push_id(self.conversation.id, |ui| self.contents(ui, width))
            .inner
    }

    fn contents(&self, ui: &mut egui::Ui, width: f32) -> Option<Action> {
        let mut action = None;
        ui.allocate_ui_with_layout(
            egui::vec2(width, ROW_HEIGHT),
            egui::Layout::right_to_left(egui::Align::Center),
            |ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                // Reserve the menu's actual padded width before sizing the title.
                let (response, menu_action) = ui
                    .scope(|ui| {
                        ui.spacing_mut().interact_size = egui::vec2(32.0, ROW_HEIGHT);
                        ui.spacing_mut().button_padding = egui::Vec2::ZERO;
                        let mut menu_action = None;
                        let (response, _) = egui::containers::menu::MenuButton::from_button(
                            controls::quiet_button("").min_size(egui::vec2(32.0, ROW_HEIGHT)),
                        )
                        .ui(ui, |ui| {
                            menu_action = self.menu(ui);
                        });
                        (response, menu_action)
                    })
                    .inner;
                if menu_action.is_some() {
                    action = menu_action;
                }
                let high_contrast = appearance::is_high_contrast(ui.visuals());
                let dot_color = if high_contrast {
                    ui.style().interact(&response).fg_stroke.color
                } else if response.hovered() || response.has_focus() {
                    ui.visuals().text_color()
                } else {
                    ui.visuals().weak_text_color()
                };
                controls::paint_more_icon(ui, response.rect, dot_color);
                response
                    .accessible_name(format!("Actions for {}", self.conversation.title))
                    .on_hover_text("Conversation actions")
                    .on_hover_cursor(egui::CursorIcon::PointingHand);
                let active_text = if high_contrast {
                    ui.visuals().selection.stroke.color
                } else {
                    ui.visuals().text_color()
                };
                let title = if self.active {
                    controls::strong_text(ui, &self.conversation.title, 14.0).color(active_text)
                } else {
                    RichText::new(&self.conversation.title).color(ui.visuals().text_color())
                };
                let is_active = self.active;
                let response = ui
                    .add_enabled_ui(self.availability.select, |ui| {
                        ui.spacing_mut().button_padding = egui::vec2(10.0, 6.0);
                        if !high_contrast {
                            let visuals = ui.visuals_mut();
                            visuals.selection.bg_fill = if visuals.dark_mode {
                                visuals.faint_bg_color
                            } else {
                                visuals.widgets.hovered.weak_bg_fill
                            };
                            visuals.selection.stroke = egui::Stroke::new(0.0, visuals.text_color());
                        }
                        let button = egui::Button::selectable(self.active, title)
                            .truncate()
                            .corner_radius(8);
                        let button = if self.responding {
                            button.right_text(egui::Atom::paint(
                                egui::vec2(3.0, 20.0),
                                |ui, args| {
                                    let color = if is_active {
                                        active_text
                                    } else {
                                        args.fallback_text_color
                                    };
                                    response_progress(
                                        ui,
                                        args.rect,
                                        color,
                                        &self.conversation.title,
                                    );
                                },
                            ))
                        } else if self.queued_count > 0 {
                            let badge_color = if self.active {
                                active_text
                            } else {
                                ui.visuals().text_color()
                            };
                            button.right_text(
                                controls::strong_text(
                                    ui,
                                    format!("{} queued", self.queued_count),
                                    12.0,
                                )
                                .color(badge_color),
                            )
                        } else {
                            button.right_text(())
                        };
                        ui.add_sized([ui.available_width().max(40.0), ROW_HEIGHT], button)
                    })
                    .inner;
                if response.on_hover_text(&self.conversation.title).clicked() {
                    action = Some(Action::Select(self.conversation.id));
                }
            },
        );
        action
    }

    fn menu(&self, ui: &mut egui::Ui) -> Option<Action> {
        ui.set_min_width(156.0);
        ui.spacing_mut().button_padding = egui::vec2(8.0, 4.0);
        let mut action = None;
        if ui
            .add_enabled(
                self.availability.rename,
                controls::quiet_button("Rename")
                    .min_size(egui::vec2(0.0, 30.0))
                    .corner_radius(6),
            )
            .clicked()
        {
            action = Some(Action::Rename(self.conversation.id));
        }
        if ui
            .add_enabled(
                self.copy_available,
                controls::quiet_button("Copy conversation")
                    .min_size(egui::vec2(0.0, 30.0))
                    .corner_radius(6),
            )
            .clicked()
        {
            action = Some(Action::Copy(self.conversation.id));
        }
        ui.separator();
        if ui
            .add_enabled(
                self.availability.delete,
                controls::quiet_button(RichText::new("Delete").color(ui.visuals().error_fg_color))
                    .min_size(egui::vec2(0.0, 30.0))
                    .corner_radius(6),
            )
            .clicked()
        {
            action = Some(Action::Delete(self.conversation.id));
        }
        if action.is_some() {
            ui.close();
        }
        action
    }
}

#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "The bounded animation phase converts the egui clock to f32 painting coordinates."
)]
fn response_progress(ui: &egui::Ui, rect: egui::Rect, color: egui::Color32, title: &str) {
    if !ui.is_rect_visible(rect) {
        return;
    }
    ui.interact(
        rect,
        ui.make_persistent_id("response-progress"),
        egui::Sense::hover(),
    )
    .widget_info(|| {
        egui::WidgetInfo::labeled(
            egui::Role::ProgressIndicator,
            ui.is_enabled(),
            format!("Receiving response in {title}"),
        )
    });
    ui.painter()
        .rect_filled(rect, 2.0, color.gamma_multiply(0.25));
    let phase = ui.input(|input| (input.time * 4.0).sin().midpoint(1.0)) as f32;
    let top = phase.mul_add(rect.height() - 8.0, rect.top());
    ui.painter().rect_filled(
        egui::Rect::from_min_size(egui::pos2(rect.left(), top), egui::vec2(rect.width(), 8.0)),
        2.0,
        color,
    );
    // Keep activity moving without requesting continuous frames or waking for
    // rows outside the virtualized list's viewport.
    ui.ctx().request_repaint_after(Duration::from_millis(80));
}

pub(super) fn search_field(
    ui: &mut egui::Ui,
    search: &mut history_search::Search,
) -> egui::Response {
    const CLEAR_BUTTON_SIZE: f32 = 24.0;
    const ITEM_SPACING: f32 = 6.0;

    let focused = ui
        .ctx()
        .memory(|memory| memory.has_focus(history_search::field_id()));
    let frame_id = ui.make_persistent_id("conversation-search-frame");
    let hovered = ui
        .ctx()
        .data(|data| data.get_temp::<bool>(frame_id))
        .unwrap_or(false);
    let high_contrast = appearance::is_high_contrast(ui.visuals());
    let stroke = if focused {
        ui.visuals().widgets.active.bg_stroke
    } else if hovered {
        ui.visuals().widgets.hovered.bg_stroke
    } else {
        ui.visuals().widgets.inactive.bg_stroke
    };
    let fill = if high_contrast {
        ui.visuals().extreme_bg_color
    } else {
        ui.visuals().faint_bg_color
    };
    let frame_stroke = if focused || hovered || high_contrast {
        egui::Stroke::new(1.0, stroke.color)
    } else {
        egui::Stroke::new(1.0, egui::Color32::TRANSPARENT)
    };
    let frame_response = egui::Frame::new()
        .fill(fill)
        .stroke(frame_stroke)
        .corner_radius(10)
        .inner_margin(egui::Margin::symmetric(10, 6))
        .show(ui, |ui| {
            let clear_size = egui::Vec2::splat(CLEAR_BUTTON_SIZE);
            ui.spacing_mut().item_spacing.x = ITEM_SPACING;
            ui.spacing_mut().button_padding = egui::Vec2::ZERO;
            ui.spacing_mut().interact_size = clear_size;
            ui.horizontal(|ui| {
                search_icon(ui);
                let clear_width = ITEM_SPACING + CLEAR_BUTTON_SIZE;
                let field = ui
                    .add(
                        egui::TextEdit::singleline(&mut search.text)
                            .id(history_search::field_id())
                            .hint_text("Search conversations")
                            .event_filter(egui::EventFilter {
                                horizontal_arrows: true,
                                vertical_arrows: true,
                                escape: true,
                                ..Default::default()
                            })
                            .align(egui::Align2::LEFT_CENTER)
                            .desired_width((ui.available_width() - clear_width).max(24.0))
                            .frame(egui::Frame::NONE)
                            .return_key(None),
                    )
                    .accessible_name("Search conversations");
                if search.text.is_empty() {
                    ui.allocate_exact_size(clear_size, egui::Sense::hover());
                } else {
                    let clear = ui
                        .add_sized(clear_size, controls::quiet_button("").min_size(clear_size))
                        .accessible_name("Clear conversation search")
                        .on_hover_text("Clear search · Escape")
                        .on_hover_cursor(egui::CursorIcon::PointingHand);
                    let icon_color = ui.style().interact(&clear).fg_stroke.color;
                    controls::paint_close_icon(ui, clear.rect, icon_color);
                    if clear.clicked() {
                        search.clear();
                        field.request_focus();
                    }
                }
                field
            })
            .inner
        });
    if focused {
        let mut focus_stroke = stroke;
        if !high_contrast {
            focus_stroke.width = 1.5;
        }
        ui.painter().rect_stroke(
            frame_response.response.rect,
            10.0,
            focus_stroke,
            egui::StrokeKind::Inside,
        );
    }
    let next_hovered = ui.rect_contains_pointer(frame_response.response.rect);
    if next_hovered != hovered {
        ui.ctx()
            .data_mut(|data| data.insert_temp(frame_id, next_hovered));
    }
    frame_response.inner
}

fn search_icon(ui: &mut egui::Ui) {
    let (icon, _) = ui.allocate_exact_size(egui::vec2(16.0, 24.0), egui::Sense::hover());
    crate::window::icons::paint_search(ui, icon, ui.visuals().weak_text_color());
}

pub(super) fn list_heading(ui: &mut egui::Ui, shown: usize, total: usize, filtered: bool) {
    ui.add_space(10.0);
    ui.scope(|ui| {
        ui.spacing_mut().interact_size.y = 0.0;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            ui.label(controls::section_label(ui, "CONVERSATIONS"));
            let count_text = if filtered {
                format!("{shown} / {total}")
            } else {
                total.to_string()
            };
            ui.label(RichText::new(count_text).size(11.0).weak());
        });
    });
    ui.add_space(4.0);
}

pub(super) fn empty_list(ui: &mut egui::Ui) {
    ui.add_space(12.0);
    ui.label(controls::strong_text(ui, "No conversations found", 14.0));
    ui.label(
        RichText::new("Try another word from a title or message.")
            .small()
            .weak(),
    );
}
