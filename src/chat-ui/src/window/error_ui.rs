//! Compact failure presentation; preview limits never affect the copied error.
use super::{RichText, State, egui};

const PREVIEW_CHARS: usize = 320;
const DETAIL_CHARS: usize = 4_096;

/// Keep arbitrary newlines and long paths from growing a notice or its parent.
pub(super) fn summary(ui: &mut egui::Ui, message: &str) {
    let message = message
        .split("Protected credentials and technical evidence:")
        .next()
        .unwrap_or(message);
    let mut characters = message.chars();
    let mut text: String = characters
        .by_ref()
        .take(PREVIEW_CHARS)
        .map(|character| {
            if character.is_whitespace() {
                ' '
            } else {
                character
            }
        })
        .collect();
    if characters.next().is_some() {
        text.push('…');
    }
    let mut job = egui::text::LayoutJob::simple(
        text,
        egui::TextStyle::Body.resolve(ui.style()),
        ui.visuals().text_color(),
        ui.available_width().max(1.0),
    );
    job.wrap.max_rows = 2;
    job.wrap.break_anywhere = false;
    ui.add(egui::Label::new(job));
}

pub(super) fn copy_button(ui: &mut egui::Ui, label: &str, message: &str) {
    let id = ui.make_persistent_id(("error-copy", label));
    let hash = super::fnv1a64(message.as_bytes());
    super::controls::CopyButton::new(label, id)
        .source(egui::Id::unique(("alert-copy", hash, message.len())))
        .show(ui, || message.to_owned())
        .on_hover_text("Copy the complete message, including details beyond the preview.");
}

pub(super) fn details(ui: &mut egui::Ui, message: &str) {
    let mut characters = message.chars();
    let preview: String = characters.by_ref().take(DETAIL_CHARS).collect();
    let shortened = characters.next().is_some();
    egui::ScrollArea::vertical()
        .id_salt("error-details-scroll")
        .max_height((ui.ctx().content_rect().height() * 0.4).clamp(80.0, 320.0))
        .min_scrolled_height(0.0)
        .auto_shrink([false, true])
        .show(ui, |ui| {
            super::navigation::bounded_width(ui, |ui| {
                ui.add(
                    egui::Label::new(RichText::new(preview).small().monospace())
                        .selectable(true)
                        .wrap(),
                );
            });
        });
    if shortened {
        ui.add(
            egui::Label::new(
                RichText::new("Preview shortened. Copy includes the full message.")
                    .small()
                    .weak(),
            )
            .truncate(),
        );
    }
}

/// Stable source identities keep selection and copy feedback independent.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) enum AlertKind {
    Setup,
    Model,
    Recovery,
    SpeechSetup,
    AudioFile,
    Speech,
    Update,
}

/// Alert presentation is transient and never enters conversation recovery.
#[derive(Default)]
pub(super) struct View {
    pub(super) selection: Option<AlertKind>,
    pub(super) details: Option<AlertKind>,
    dismissed_setup: Option<String>,
    dismissed_model: bool,
    dismissed_recovery: Option<String>,
    dismissed_speech_setup: Option<String>,
}

impl View {
    pub(super) fn clear_dismissed(&mut self, kind: AlertKind) {
        match kind {
            AlertKind::Setup => self.dismissed_setup = None,
            AlertKind::Model => self.dismissed_model = false,
            AlertKind::Recovery => self.dismissed_recovery = None,
            AlertKind::SpeechSetup => self.dismissed_speech_setup = None,
            AlertKind::AudioFile | AlertKind::Speech | AlertKind::Update => {}
        }
    }
}

impl AlertKind {
    const fn title(self) -> &'static str {
        match self {
            Self::Setup => "Setup needs attention",
            Self::Model => "Model needs attention",
            Self::Recovery => "Conversation saving needs attention",
            Self::SpeechSetup => "Speech setup needs attention",
            Self::AudioFile => "Audio transcription failed",
            Self::Speech => "Speech needs attention",
            Self::Update => "Update needs attention",
        }
    }
}

fn needs_windows_update(summary: &str, detail: &str) -> bool {
    let matches_update = |text: &str| {
        text.contains("Windows Update")
            || text.contains("Windows updates")
            || text.contains("Update Windows")
            || text.contains("pending update restart")
    };
    matches_update(summary) || matches_update(detail)
}

struct ActiveAlerts {
    items: [AlertKind; 7],
    len: usize,
}

impl ActiveAlerts {
    fn as_slice(&self) -> &[AlertKind] {
        &self.items[..self.len]
    }

    fn contains(&self, kind: AlertKind) -> bool {
        self.as_slice().contains(&kind)
    }
}

impl State {
    fn prune_dismissed_alerts(&mut self) {
        let preparing =
            self.worker.is_none() && (self.startup_request.is_some() || self.startup.is_some());
        if self.setup.error.is_none() || preparing {
            self.alerts.dismissed_setup = None;
        }
        if (!self.warning && !self.model.can_retry()) || self.setup.error.is_some() {
            self.alerts.dismissed_model = false;
        }
        if !self.recovery_notice.starts_with("Could not") {
            self.alerts.dismissed_recovery = None;
        }
        if self.setup.speech_error.is_none() {
            self.alerts.dismissed_speech_setup = None;
        }
    }

    pub(super) fn model_alert_active(&self) -> bool {
        (self.warning || self.model.can_retry())
            && self.setup.error.is_none()
            && !self.alerts.dismissed_model
    }

    fn active_alert_list(&self) -> ActiveAlerts {
        let preparing =
            self.worker.is_none() && (self.startup_request.is_some() || self.startup.is_some());
        let sources = [
            (
                AlertKind::Setup,
                self.setup.error.is_some()
                    && !preparing
                    && self.alerts.dismissed_setup.as_deref() != self.setup.error.as_deref(),
            ),
            (AlertKind::Model, self.model_alert_active()),
            (
                AlertKind::Recovery,
                self.recovery_notice.starts_with("Could not")
                    && self.alerts.dismissed_recovery.as_deref()
                        != Some(self.recovery_notice.as_str()),
            ),
            (
                AlertKind::SpeechSetup,
                self.setup.speech_error.is_some()
                    && self.alerts.dismissed_speech_setup.as_deref()
                        != self.setup.speech_error.as_deref(),
            ),
            (
                AlertKind::AudioFile,
                self.audio_file_error && self.audio_file_notice.is_some(),
            ),
            (
                AlertKind::Speech,
                self.speech_notice
                    && self.help.is_none()
                    && self.setup.speech_error.is_none()
                    && self.audio_file_notice.as_deref() != Some(self.speech_status.as_str()),
            ),
            (
                AlertKind::Update,
                self.updates
                    .as_ref()
                    .is_some_and(|updates| updates.error_notice().is_some()),
            ),
        ];
        let mut items = [AlertKind::Setup; 7];
        let mut len = 0;
        for (kind, active) in sources {
            if active {
                items[len] = kind;
                len += 1;
            }
        }
        ActiveAlerts { items, len }
    }

    #[cfg(test)]
    pub(super) fn active_alerts(&self) -> Vec<AlertKind> {
        self.active_alert_list().as_slice().to_vec()
    }

    pub(super) fn dismiss_alert(&mut self, kind: AlertKind) {
        if self.alerts.details == Some(kind) {
            self.alerts.details = None;
        }
        if self.alerts.selection == Some(kind) {
            self.alerts.selection = None;
        }
        match kind {
            AlertKind::Setup => {
                self.alerts.dismissed_setup = self.setup.error.clone();
            }
            AlertKind::Model => {
                if self.model.is_ready() {
                    self.warning = false;
                    self.alerts.dismissed_model = false;
                } else {
                    self.alerts.dismissed_model = true;
                }
            }
            AlertKind::Recovery => {
                self.alerts.dismissed_recovery = Some(self.recovery_notice.clone());
            }
            AlertKind::SpeechSetup => {
                self.alerts.dismissed_speech_setup = self.setup.speech_error.clone();
            }
            AlertKind::AudioFile => self.clear_audio_file_status(),
            AlertKind::Speech => self.speech_notice = false,
            AlertKind::Update => {
                if let Some(updates) = &mut self.updates {
                    updates.dismiss_error();
                }
            }
        }
    }

    fn alert_text(&self, kind: AlertKind) -> (&str, &str) {
        match kind {
            AlertKind::Setup => (
                &self.status,
                self.setup.error.as_deref().unwrap_or_default(),
            ),
            AlertKind::Model => (
                &self.status,
                if self.status_detail.is_empty() {
                    &self.status
                } else {
                    &self.status_detail
                },
            ),
            AlertKind::Recovery => (&self.recovery_notice, &self.recovery_notice),
            AlertKind::SpeechSetup => (
                "Speech setup could not finish. You can continue using text chat.",
                self.setup.speech_error.as_deref().unwrap_or_default(),
            ),
            AlertKind::AudioFile => {
                let message = self.audio_file_notice.as_deref().unwrap_or_default();
                (message, message)
            }
            AlertKind::Speech => (&self.speech_status, &self.speech_status),
            AlertKind::Update => self
                .updates
                .as_ref()
                .and_then(super::updates::Updates::error_notice)
                .unwrap_or_default(),
        }
    }

    pub(super) fn alert_panel(&mut self, ui: &mut egui::Ui) {
        self.prune_dismissed_alerts();
        let active = self.active_alert_list();
        let alerts = active.as_slice();
        let Some(first) = alerts.first().copied() else {
            self.alerts.selection = None;
            return;
        };
        let mut selected = self
            .alerts
            .selection
            .filter(|kind| alerts.contains(kind))
            .unwrap_or(first);
        let mut dismiss = false;
        super::navigation::bounded_width(ui, |ui| {
            let high_contrast = super::appearance::is_high_contrast(ui.visuals());
            let stroke = if high_contrast {
                ui.visuals().widgets.noninteractive.bg_stroke
            } else {
                egui::Stroke::new(1.0, ui.visuals().warn_fg_color.gamma_multiply(0.45))
            };
            let frame_response = egui::Frame::new()
                .fill(ui.visuals().faint_bg_color)
                .stroke(stroke)
                .corner_radius(12)
                .inner_margin(egui::Margin {
                    left: 14,
                    right: 12,
                    top: 12,
                    bottom: 12,
                })
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.spacing_mut().item_spacing = egui::vec2(8.0, 4.0);
                    ui.spacing_mut().button_padding = egui::vec2(8.0, 4.0);
                    ui.spacing_mut().interact_size.y = 28.0;
                    ui.horizontal(|ui| {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let dismiss_response = ui
                                .add(
                                    super::controls::quiet_button("")
                                        .min_size(egui::Vec2::splat(28.0)),
                                )
                                .accessible_name("Dismiss alert")
                                .on_hover_text("Dismiss alert")
                                .on_hover_cursor(egui::CursorIcon::PointingHand);
                            let icon_color = ui.style().interact(&dismiss_response).fg_stroke.color;
                            super::controls::paint_close_icon(
                                ui,
                                dismiss_response.rect,
                                icon_color,
                            );
                            dismiss = dismiss_response.clicked();
                            ui.with_layout(
                                egui::Layout::left_to_right(egui::Align::Center),
                                |ui| {
                                    let count: std::borrow::Cow<'static, str> = if alerts.len() == 1 {
                                        std::borrow::Cow::Borrowed("1 alert")
                                    } else {
                                        std::borrow::Cow::Owned(format!("{} alerts", alerts.len()))
                                    };
                                    let warn = ui.visuals().warn_fg_color;
                                    let high_contrast =
                                        super::appearance::is_high_contrast(ui.visuals());
                                    let pill_stroke = if high_contrast {
                                        ui.visuals().widgets.noninteractive.bg_stroke
                                    } else {
                                        egui::Stroke::new(1.0, warn.gamma_multiply(0.45))
                                    };
                                    egui::Frame::new()
                                        .fill(if high_contrast {
                                            egui::Color32::TRANSPARENT
                                        } else {
                                            warn.gamma_multiply(0.14)
                                        })
                                        .stroke(pill_stroke)
                                        .corner_radius(8)
                                        .inner_margin(egui::Margin::symmetric(7, 2))
                                        .show(ui, |ui| {
                                            ui.label(
                                                RichText::new(count.as_ref()).small().color(warn),
                                            );
                                        });
                                    if alerts.len() == 1 {
                                        ui.add(
                                            egui::Label::new(
                                                super::controls::strong_text(
                                                    ui,
                                                    selected.title(),
                                                    14.0,
                                                ),
                                            )
                                            .truncate(),
                                        )
                                        .on_hover_text(selected.title());
                                    } else {
                                        egui::ComboBox::from_id_salt("alert-selector")
                                            .selected_text(super::controls::strong_text(
                                                ui,
                                                selected.title(),
                                                14.0,
                                            ))
                                            .width(ui.available_width())
                                            .truncate()
                                            .show_ui(ui, |ui| {
                                                ui.style_mut().wrap_mode =
                                                    Some(egui::TextWrapMode::Wrap);
                                                for kind in alerts {
                                                    if ui
                                                        .add_sized(
                                                            [ui.available_width(), 0.0],
                                                            egui::Button::selectable(
                                                                selected == *kind,
                                                                kind.title(),
                                                            )
                                                            .wrap(),
                                                        )
                                                        .clicked()
                                                    {
                                                        selected = *kind;
                                                    }
                                                }
                                            })
                                            .response
                                            .accessible_name("Current alert")
                                            .on_hover_text(format!(
                                                "{}\nChoose an alert to see its message and actions.",
                                                selected.title()
                                            ));
                                    }
                                },
                            );
                        });
                    });
                    self.alerts.selection = Some(selected);
                    {
                        let (message, _) = self.alert_text(selected);
                        summary(ui, message);
                    }
                    ui.push_id(selected, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            self.alert_actions(ui, selected);
                            if ui.button("View details").clicked() {
                                self.alerts.details = Some(selected);
                                self.focus_composer = false;
                            }
                            let (_, error) = self.alert_text(selected);
                            copy_button(ui, "Copy error", error);
                        });
                    });
                });
            if !high_contrast {
                let rect = frame_response.response.rect;
                let bar_height = (rect.height() - 16.0).max(8.0);
                let bar_rect = egui::Rect::from_min_size(
                    egui::pos2(rect.left() + 4.0, rect.top() + 8.0),
                    egui::vec2(3.0, bar_height),
                );
                ui.painter()
                    .rect_filled(bar_rect, 1.5, ui.visuals().warn_fg_color);
            }
        });
        if dismiss {
            self.dismiss_alert(selected);
            ui.ctx().request_repaint();
        }
        ui.add_space(8.0);
    }

    fn alert_actions(&mut self, ui: &mut egui::Ui, kind: AlertKind) {
        let windows_update = matches!(
            kind,
            AlertKind::Setup
                | AlertKind::Model
                | AlertKind::SpeechSetup
                | AlertKind::Speech
                | AlertKind::AudioFile
        ) && {
            let (summary, detail) = self.alert_text(kind);
            needs_windows_update(summary, detail)
        };
        if windows_update
            && ui
                .button("Open Windows Update")
                .on_hover_text(
                    "Open Windows Settings to install pending Windows updates or restart.",
                )
                .clicked()
            && !super::platform::open_windows_update()
        {
            self.record(
                "Could not open Windows Update settings automatically. Open Settings > Windows Update manually.",
            );
        }
        match kind {
            AlertKind::Setup => self.setup_error_actions(ui),
            AlertKind::Model => {
                if self.model.can_retry() && ui.button("Retry model").clicked() {
                    self.retry();
                }
            }
            AlertKind::SpeechSetup => self.speech_setup_current_error_actions(ui),
            AlertKind::AudioFile => self.audio_file_error_actions(ui),
            AlertKind::Update => {
                if ui.button("Application settings").clicked() {
                    self.open_settings(super::settings::Page::Application);
                }
            }
            AlertKind::Recovery | AlertKind::Speech => {}
        }
    }

    pub(super) fn alert_details_dialog(&mut self, ctx: &egui::Context) {
        let Some(kind) = self.alerts.details else {
            return;
        };
        if !self.active_alert_list().contains(kind) {
            self.alerts.details = None;
            self.focus_composer = true;
            ctx.request_repaint();
            return;
        }
        let (_, error) = self.alert_text(kind);
        let modal = egui::Modal::new(egui::Id::unique("alert-details"))
            .frame(super::controls::dialog_frame(ctx))
            .backdrop_color(super::controls::MODAL_BACKDROP)
            .show(ctx, |ui| {
                ui.set_width((ctx.content_rect().width() - 80.0).clamp(240.0, 680.0));
                ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Wrap);
                ui.label(super::controls::strong_text(ui, "Error details", 20.0));
                ui.label(kind.title());
                ui.push_id(kind, |ui| details(ui, error));
                ui.separator();
                ui.add_space(6.0);
                let mut close = false;
                ui.with_layout(
                    egui::Layout::right_to_left(egui::Align::Center).with_main_wrap(true),
                    |ui| {
                        close = ui
                            .add(
                                super::controls::action_button("Close")
                                    .min_size(egui::vec2(0.0, 34.0)),
                            )
                            .on_hover_cursor(egui::CursorIcon::PointingHand)
                            .clicked();
                        copy_button(ui, "Copy full error", error);
                    },
                );
                close
            });
        if modal.inner || modal.should_close() {
            self.alerts.details = None;
            self.focus_composer = true;
            ctx.request_repaint();
        }
    }
}
