//! Stateless queued-message tray presentation; callers own queue state and dispatch.
use crate::window::{RichText, appearance, egui};

pub(super) struct ItemView<'a> {
    pub(super) id: u64,
    pub(super) text: &'a str,
    pub(super) attachment_count: usize,
    pub(super) first_attachment_name: Option<&'a str>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Action {
    SendNext,
    ClearAll,
    Edit(u64),
    Remove(u64),
}

pub(super) fn panel(
    ui: &mut egui::Ui,
    conversation_id: u64,
    items: &[ItemView<'_>],
    generating: bool,
    paused: bool,
    can_send_next: bool,
    can_edit: bool,
) -> Option<Action> {
    if items.is_empty() {
        return None;
    }
    let mut action = None;
    let count = items.len();
    let heading = if count == 1 {
        "1 queued message".to_owned()
    } else {
        format!("{count} queued messages")
    };
    let subtitle = status_subtitle(count, generating, paused, can_send_next);
    let reading_size = appearance::text_size(ui.ctx());
    let prompt_size = (reading_size - 1.0).clamp(14.0, 17.0);

    egui::Frame::new()
        .fill(ui.visuals().window_fill)
        .stroke(ui.visuals().widgets.noninteractive.bg_stroke)
        .corner_radius(14)
        .inner_margin(egui::Margin::symmetric(14, 12))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            header(ui, &heading, subtitle, paused, can_send_next, &mut action);
            ui.add_space(8.0);
            let scroll_max = (ui.ctx().content_rect().height() * 0.26).clamp(96.0, 220.0);
            egui::ScrollArea::vertical()
                .id_salt(("queued-messages-scroll", conversation_id))
                .max_height(scroll_max)
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 6.0;
                    for (index, item) in items.iter().enumerate() {
                        queued_item_card(
                            ui,
                            index,
                            item,
                            paused,
                            can_edit,
                            prompt_size,
                            &mut action,
                        );
                    }
                });
        });
    ui.add_space(8.0);
    action
}

const fn status_subtitle(
    count: usize,
    generating: bool,
    paused: bool,
    can_send_next: bool,
) -> &'static str {
    if paused && can_send_next {
        "Auto-send paused · click Send next to continue"
    } else if paused {
        "Auto-send paused"
    } else if generating {
        if count == 1 {
            "Sends automatically when the current reply finishes"
        } else {
            "Sends in order when the current reply finishes"
        }
    } else if can_send_next {
        "Ready to send"
    } else {
        "Waiting for the model to become ready"
    }
}

fn header(
    ui: &mut egui::Ui,
    heading: &str,
    subtitle: &str,
    paused: bool,
    can_send_next: bool,
    action: &mut Option<Action>,
) {
    ui.horizontal(|ui| {
        ui.set_width(ui.available_width());
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            ui.scope(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                ui.spacing_mut().button_padding = egui::vec2(10.0, 5.0);
                ui.spacing_mut().interact_size.y = 30.0;
                if ui
                    .add(
                        egui::Button::new(RichText::new("Clear").size(13.0))
                            .corner_radius(8)
                            .min_size(egui::vec2(0.0, 30.0)),
                    )
                    .accessible_name("Clear queued messages")
                    .on_hover_text("Remove all queued messages for this conversation")
                    .on_hover_cursor(egui::CursorIcon::PointingHand)
                    .clicked()
                {
                    *action = Some(Action::ClearAll);
                }
                if can_send_next
                    && ui
                        .add(
                            egui::Button::new(
                                RichText::new("Send next")
                                    .size(13.0)
                                    .strong()
                                    .color(ui.visuals().selection.stroke.color),
                            )
                            .fill(ui.visuals().selection.bg_fill)
                            .corner_radius(8)
                            .min_size(egui::vec2(0.0, 30.0)),
                        )
                        .accessible_name("Send next queued message")
                        .on_hover_text("Send the first queued message now")
                        .on_hover_cursor(egui::CursorIcon::PointingHand)
                        .clicked()
                {
                    *action = Some(Action::SendNext);
                }
            });
            let left_width = ui.available_width().max(80.0);
            ui.allocate_ui_with_layout(
                egui::vec2(left_width, 0.0),
                egui::Layout::left_to_right(egui::Align::Center),
                |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        let (icon_rect, _) =
                            ui.allocate_exact_size(egui::Vec2::splat(16.0), egui::Sense::hover());
                        paint_queue_icon(
                            ui,
                            icon_rect,
                            ui.visuals().text_color(),
                            ui.visuals().weak_text_color(),
                        );
                        ui.label(RichText::new(heading).size(14.5).strong());
                        if paused {
                            paused_pill(ui);
                        }
                    });
                },
            );
        });
    });
    ui.add_space(2.0);
    ui.add(egui::Label::new(RichText::new(subtitle).size(12.5).weak()).wrap());
}

fn paused_pill(ui: &mut egui::Ui) {
    let warn = ui.visuals().warn_fg_color;
    egui::Frame::new()
        .fill(warn.gamma_multiply(0.14))
        .stroke(egui::Stroke::new(1.0, warn.gamma_multiply(0.55)))
        .corner_radius(10)
        .inner_margin(egui::Margin::symmetric(8, 2))
        .show(ui, |ui| {
            ui.label(RichText::new("Paused").size(12.0).strong().color(warn));
        });
}

fn queued_item_card(
    ui: &mut egui::Ui,
    index: usize,
    item: &ItemView<'_>,
    paused: bool,
    can_edit: bool,
    prompt_size: f32,
    action: &mut Option<Action>,
) {
    let position = index + 1;
    let is_next = index == 0;
    let card_fill = if ui.visuals().dark_mode {
        ui.visuals().faint_bg_color
    } else {
        ui.visuals().extreme_bg_color
    };

    ui.push_id(("queued-message", item.id), |ui| {
        let frame_response = egui::Frame::new()
            .fill(card_fill)
            .stroke(ui.visuals().widgets.noninteractive.bg_stroke)
            .corner_radius(10)
            .inner_margin(egui::Margin {
                left: 14,
                right: 10,
                top: 10,
                bottom: 10,
            })
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    card_actions(ui, item.id, position, can_edit, action);

                    let left_width = ui.available_width().max(80.0);
                    ui.allocate_ui_with_layout(
                        egui::vec2(left_width, 0.0),
                        egui::Layout::left_to_right(egui::Align::Min),
                        |ui| {
                            ui.spacing_mut().item_spacing.x = 10.0;
                            order_badge(ui, position, is_next, paused);

                            let text_width = ui.available_width().max(48.0);
                            ui.vertical(|ui| {
                                ui.set_width(text_width);
                                ui.spacing_mut().item_spacing.y = 4.0;
                                if is_next {
                                    up_next_eyebrow(ui, paused);
                                }
                                let collapsed = collapse_whitespace(item.text, 200);
                                if !collapsed.is_empty() {
                                    let label = ui.add(
                                        egui::Label::new(
                                            RichText::new(&collapsed).size(prompt_size),
                                        )
                                        .wrap(),
                                    );
                                    let needs_hover =
                                        collapsed.ends_with('…') || item.attachment_count > 0;
                                    if needs_hover {
                                        label.on_hover_ui(|ui| {
                                            ui.set_max_width(ui.spacing().tooltip_width);
                                            let full_preview = collapse_whitespace(item.text, 480);
                                            if !full_preview.is_empty() {
                                                ui.label(RichText::new(full_preview).size(13.5));
                                            }
                                            if let Some(note) = attachment_note(item) {
                                                ui.label(RichText::new(note).size(12.5).weak());
                                            }
                                        });
                                    }
                                }
                                if let Some(note) = attachment_note(item) {
                                    attachment_chip(ui, &note);
                                }
                            });
                        },
                    );
                });
            });

        if is_next {
            let rect = frame_response.response.rect;
            let bar_height = (rect.height() - 16.0).max(8.0);
            let bar_rect = egui::Rect::from_min_size(
                egui::pos2(rect.left() + 4.0, rect.top() + 8.0),
                egui::vec2(3.0, bar_height),
            );
            let bar_color = if paused {
                ui.visuals().warn_fg_color
            } else {
                ui.visuals().selection.bg_fill
            };
            ui.painter().rect_filled(bar_rect, 1.5, bar_color);
        }
    });
}

fn card_actions(
    ui: &mut egui::Ui,
    id: u64,
    position: usize,
    can_edit: bool,
    action: &mut Option<Action>,
) {
    ui.scope(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        ui.spacing_mut().button_padding = egui::vec2(8.0, 4.0);
        ui.spacing_mut().interact_size.y = 28.0;

        let remove_response = ui
            .add(
                egui::Button::new("")
                    .min_size(egui::Vec2::splat(28.0))
                    .corner_radius(7)
                    .frame_when_inactive(false),
            )
            .accessible_name(format!("Remove queued message {position}"))
            .on_hover_text("Remove from queue")
            .on_hover_cursor(egui::CursorIcon::PointingHand);
        let remove_color = if remove_response.hovered() || remove_response.has_focus() {
            ui.visuals().error_fg_color
        } else {
            ui.visuals().weak_text_color()
        };
        paint_close_icon(ui, remove_response.rect, remove_color);
        if remove_response.clicked() {
            *action = Some(Action::Remove(id));
        }

        let pencil = egui::Atom::paint(egui::Vec2::splat(13.0), |ui, args| {
            paint_pencil_icon(ui, args.rect, args.fallback_text_color);
        });
        let edit_response = ui
            .add_enabled(
                can_edit,
                egui::Button::new((pencil, RichText::new("Edit").size(13.0)))
                    .gap(5.0)
                    .corner_radius(7)
                    .min_size(egui::vec2(0.0, 28.0)),
            )
            .accessible_name(format!("Edit queued message {position}"))
            .on_hover_text("Move back to the message box to edit")
            .on_disabled_hover_text(
                "Clear or queue your current draft before editing a queued message.",
            )
            .on_hover_cursor(egui::CursorIcon::PointingHand);
        if edit_response.clicked() {
            *action = Some(Action::Edit(id));
        }
    });
}

fn order_badge(ui: &mut egui::Ui, position: usize, is_next: bool, paused: bool) {
    let (fill, stroke, text_color) = if is_next && !paused {
        (
            ui.visuals().selection.bg_fill,
            egui::Stroke::NONE,
            ui.visuals().selection.stroke.color,
        )
    } else if is_next && paused {
        let warn = ui.visuals().warn_fg_color;
        (
            warn.gamma_multiply(0.16),
            egui::Stroke::new(1.0, warn.gamma_multiply(0.55)),
            warn,
        )
    } else {
        (
            ui.visuals().widgets.inactive.bg_fill,
            ui.visuals().widgets.noninteractive.bg_stroke,
            ui.visuals().text_color(),
        )
    };
    let (rect, _) = ui.allocate_exact_size(egui::Vec2::splat(24.0), egui::Sense::hover());
    ui.painter().rect_filled(rect, 12.0, fill);
    if stroke != egui::Stroke::NONE {
        ui.painter()
            .rect_stroke(rect, 12.0, stroke, egui::StrokeKind::Inside);
    }
    ui.painter().text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        position.to_string(),
        egui::FontId::proportional(12.5),
        text_color,
    );
}

fn up_next_eyebrow(ui: &mut egui::Ui, paused: bool) {
    let dot_color = if paused {
        ui.visuals().warn_fg_color
    } else {
        ui.visuals().selection.bg_fill
    };
    let text_color = if paused {
        ui.visuals().warn_fg_color
    } else {
        ui.visuals().weak_text_color()
    };
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        let (dot_rect, _) = ui.allocate_exact_size(egui::vec2(6.0, 14.0), egui::Sense::hover());
        ui.painter()
            .circle_filled(dot_rect.center(), 3.0, dot_color);
        ui.label(
            RichText::new("Up next")
                .size(11.5)
                .strong()
                .color(text_color),
        );
    });
}

fn attachment_chip(ui: &mut egui::Ui, note: &str) {
    egui::Frame::new()
        .fill(ui.visuals().widgets.inactive.bg_fill)
        .stroke(ui.visuals().widgets.noninteractive.bg_stroke)
        .corner_radius(6)
        .inner_margin(egui::Margin::symmetric(7, 2))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                let (icon_rect, _) =
                    ui.allocate_exact_size(egui::Vec2::splat(12.0), egui::Sense::hover());
                paint_file_icon(ui, icon_rect, ui.visuals().weak_text_color());
                ui.add(egui::Label::new(RichText::new(note).size(12.0)).truncate());
            });
        });
}

fn paint_queue_icon(
    ui: &egui::Ui,
    rect: egui::Rect,
    primary: egui::Color32,
    secondary: egui::Color32,
) {
    let painter = ui.painter_at(rect);
    let min = rect.min;
    painter.circle_filled(min + egui::vec2(2.5, 4.0), 1.5, primary);
    painter.line_segment(
        [min + egui::vec2(5.5, 4.0), min + egui::vec2(14.5, 4.0)],
        egui::Stroke::new(1.6, primary),
    );
    painter.line_segment(
        [min + egui::vec2(2.0, 8.0), min + egui::vec2(14.5, 8.0)],
        egui::Stroke::new(1.5, secondary),
    );
    painter.line_segment(
        [min + egui::vec2(2.0, 12.0), min + egui::vec2(11.5, 12.0)],
        egui::Stroke::new(1.5, secondary),
    );
}

fn paint_pencil_icon(ui: &egui::Ui, rect: egui::Rect, color: egui::Color32) {
    let painter = ui.painter_at(rect);
    let stroke = egui::Stroke::new(1.3, color);
    let point = |x, y| rect.min + egui::vec2(x, y);
    painter.add(egui::Shape::closed_line(
        vec![
            point(2.0, 11.0),
            point(2.2, 8.4),
            point(8.8, 1.8),
            point(11.2, 4.2),
            point(4.6, 10.8),
        ],
        stroke,
    ));
    painter.line_segment([point(7.3, 3.3), point(9.7, 5.7)], stroke);
}

fn paint_close_icon(ui: &egui::Ui, rect: egui::Rect, color: egui::Color32) {
    let center = rect.center();
    let stroke = egui::Stroke::new(1.6, color);
    let painter = ui.painter_at(rect);
    painter.line_segment(
        [
            center + egui::vec2(-3.5, -3.5),
            center + egui::vec2(3.5, 3.5),
        ],
        stroke,
    );
    painter.line_segment(
        [
            center + egui::vec2(3.5, -3.5),
            center + egui::vec2(-3.5, 3.5),
        ],
        stroke,
    );
}

fn paint_file_icon(ui: &egui::Ui, rect: egui::Rect, color: egui::Color32) {
    let painter = ui.painter_at(rect);
    let stroke = egui::Stroke::new(1.2, color);
    let point = |x, y| rect.min + egui::vec2(x, y);
    painter.add(egui::Shape::closed_line(
        vec![
            point(2.2, 1.2),
            point(7.4, 1.2),
            point(9.8, 3.6),
            point(9.8, 10.8),
            point(2.2, 10.8),
        ],
        stroke,
    ));
    painter.add(egui::Shape::line(
        vec![point(7.4, 1.2), point(7.4, 3.6), point(9.8, 3.6)],
        stroke,
    ));
}

fn attachment_note(item: &ItemView<'_>) -> Option<String> {
    match (item.attachment_count, item.first_attachment_name) {
        (0, _) => None,
        (1, Some(name)) => Some(truncate_name(name, 28)),
        (count, Some(name)) => Some(format!("{} +{}", truncate_name(name, 24), count - 1)),
        (count, None) => Some(format!("{count} attachments")),
    }
}

fn truncate_name(name: &str, max_chars: usize) -> String {
    let mut chars = name.chars();
    let prefix: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{prefix}…")
    } else {
        prefix
    }
}

fn collapse_whitespace(text: &str, max_chars: usize) -> String {
    let mut out = String::new();
    let mut count = 0_usize;
    let mut last_space = true;
    for ch in text.chars() {
        if ch.is_whitespace() {
            if !last_space {
                if count >= max_chars {
                    out.push('…');
                    break;
                }
                out.push(' ');
                count += 1;
                last_space = true;
            }
            continue;
        }
        if count >= max_chars {
            out.push('…');
            break;
        }
        out.push(ch);
        count += 1;
        last_space = false;
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui_kittest::{
        Harness,
        kittest::{NodeT as _, Queryable as _},
    };

    fn sample_items<'a>() -> Vec<ItemView<'a>> {
        vec![
            ItemView {
                id: 1,
                text: "Summarize the key architectural differences between these two designs.",
                attachment_count: 0,
                first_attachment_name: None,
            },
            ItemView {
                id: 2,
                text: "Then generate a concise checklist for review.",
                attachment_count: 2,
                first_attachment_name: Some("notes-with-a-very-long-filename.md"),
            },
        ]
    }

    #[test]
    fn queue_tray_layout_has_readable_text_and_non_overlapping_controls_across_sizes_and_themes() {
        for size in [[780.0, 360.0], [440.0, 360.0]] {
            for theme in [egui::ThemePreference::Light, egui::ThemePreference::Dark] {
                let items = sample_items();
                let bounds = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::from(size));
                let mut harness = Harness::builder()
                    .with_size(size)
                    .with_context_setup(move |ctx| {
                        crate::window::configure(ctx);
                        ctx.set_theme(theme);
                    })
                    .build_ui(|ui| {
                        panel(ui, 1, &items, true, false, false, true);
                    });
                harness.run();

                let heading = harness.get_by_label("2 queued messages").rect();
                let subtitle = harness
                    .get_by_label("Sends in order when the current reply finishes")
                    .rect();
                let up_next = harness.get_by_label("Up next").rect();
                let first_prompt = harness.get_by_label(items[0].text).rect();
                let second_prompt = harness.get_by_label(items[1].text).rect();
                let clear_btn = harness
                    .get_by_role_and_label(egui::Role::Button, "Clear queued messages")
                    .rect();
                let edit_1 = harness
                    .get_by_role_and_label(egui::Role::Button, "Edit queued message 1")
                    .rect();
                let remove_1 = harness
                    .get_by_role_and_label(egui::Role::Button, "Remove queued message 1")
                    .rect();

                assert!(bounds.contains_rect(heading));
                assert!(bounds.contains_rect(subtitle));
                assert!(bounds.contains_rect(clear_btn));
                assert!(bounds.contains_rect(edit_1));
                assert!(bounds.contains_rect(remove_1));
                assert!(heading.right() <= clear_btn.left());
                assert!(first_prompt.right() <= edit_1.left());
                assert!(edit_1.right() <= remove_1.left());
                assert!(up_next.bottom() <= first_prompt.top() + 2.0);
                assert!(first_prompt.bottom() <= second_prompt.top());
                // Prompt text should render comfortably above the old tiny 12pt line height (~14pt).
                assert!(
                    first_prompt.height() >= 16.0,
                    "expected readable >= 14pt prompt text, got rect height {}",
                    first_prompt.height()
                );
            }
        }
    }

    #[test]
    fn queue_tray_paused_and_ready_actions_emit_expected_intents() {
        let items = sample_items();
        let mut emitted = Vec::new();
        let mut harness = Harness::builder()
            .with_size([720.0, 560.0])
            .with_context_setup(crate::window::configure)
            .build_ui_state(
                |ui, log: &mut Vec<Action>| {
                    if let Some(action) = panel(ui, 7, &items, false, true, true, true) {
                        log.push(action);
                    }
                },
                Vec::new(),
            );
        harness.run();

        assert!(
            harness
                .get_by_label("2 queued messages")
                .rect()
                .is_positive()
        );
        assert!(harness.get_by_label("Paused").rect().is_positive());
        assert!(
            harness
                .get_by_label("Auto-send paused · click Send next to continue")
                .rect()
                .is_positive()
        );

        harness
            .get_by_role_and_label(egui::Role::Button, "Send next queued message")
            .click();
        harness.run();
        harness
            .get_by_role_and_label(egui::Role::Button, "Edit queued message 1")
            .click();
        harness.run();
        harness
            .get_by_role_and_label(egui::Role::Button, "Remove queued message 2")
            .click();
        harness.run();
        harness
            .get_by_role_and_label(egui::Role::Button, "Clear queued messages")
            .click();
        harness.run();

        std::mem::swap(&mut emitted, harness.state_mut());
        assert_eq!(
            emitted,
            vec![
                Action::SendNext,
                Action::Edit(1),
                Action::Remove(2),
                Action::ClearAll,
            ]
        );
    }

    #[test]
    fn queue_tray_attachment_only_and_disabled_edit_states_render_cleanly() {
        let items = vec![ItemView {
            id: 42,
            text: "",
            attachment_count: 1,
            first_attachment_name: Some("diagram.png"),
        }];
        let mut harness = Harness::builder()
            .with_size([600.0, 260.0])
            .with_context_setup(crate::window::configure)
            .build_ui(|ui| {
                panel(ui, 3, &items, false, false, false, false);
            });
        harness.run();

        assert!(
            harness
                .get_by_label("1 queued message")
                .rect()
                .is_positive()
        );
        assert!(
            harness
                .get_by_label("Waiting for the model to become ready")
                .rect()
                .is_positive()
        );
        assert!(harness.get_by_label("diagram.png").rect().is_positive());
        assert!(harness.query_by_label("[diagram.png]").is_none());
        assert!(
            harness
                .get_by_role_and_label(egui::Role::Button, "Edit queued message 1")
                .accesskit_node()
                .is_disabled()
        );
    }
}
