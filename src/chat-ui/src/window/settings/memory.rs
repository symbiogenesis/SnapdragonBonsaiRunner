//! Native Settings surface for conversation search, persistent instructions and context cards.
use super::{RichText, State, controls, egui, settings_card};
use crate::context_cards::{
    CardDecision, MAX_CARD_CONTENT_CHARS, MAX_CARD_TITLE_CHARS, MAX_INSTRUCTIONS_CHARS,
    MAX_TOKEN_BUDGET, MIN_TOKEN_BUDGET, ResolvedMemory,
};

#[derive(Clone, Copy, PartialEq, Eq)]
struct MemoryCacheKey {
    memory_revision: u64,
    input_revision: u64,
    committed_len: usize,
    active_conversation: u64,
}

#[derive(Default)]
pub(in crate::window) struct MemoryEditorDraft {
    title: String,
    triggers: String,
    content: String,
    pinned: bool,
    notice: Option<&'static str>,
    cached_resolved: Option<(MemoryCacheKey, ResolvedMemory)>,
    #[cfg(test)]
    resolve_computations: usize,
}

impl State {
    fn ensure_memory_resolved(&mut self) {
        let key = MemoryCacheKey {
            memory_revision: self.memory_revision,
            input_revision: self.input_revision,
            committed_len: self.committed.len(),
            active_conversation: self.active_conversation,
        };
        if self
            .memory_draft
            .cached_resolved
            .as_ref()
            .is_none_or(|(cached_key, _)| *cached_key != key)
        {
            let resolved = self.memory.resolve(&self.committed, &self.input);
            self.memory_draft.cached_resolved = Some((key, resolved));
            #[cfg(test)]
            {
                self.memory_draft.resolve_computations += 1;
            }
        }
    }

    pub(super) fn memory_preferences(&mut self, ui: &mut egui::Ui) {
        self.ensure_memory_resolved();
        let (instructions_rejected_control, instructions_rejected_budget) = self
            .memory_draft
            .cached_resolved
            .as_ref()
            .map_or((false, false), |(_, resolved)| {
                (
                    resolved.instructions_rejected_control,
                    resolved.instructions_rejected_budget,
                )
            });
        ui.label(
            RichText::new(
                "Persistent instructions and pinned cards stay in the system message \
                 for prefix cache stability. Triggered cards attach to the current user \
                 turn when their keywords appear.",
            )
            .small()
            .weak(),
        );
        ui.add_space(8.0);

        settings_card(ui, |ui| {
            let instr_label = ui.label(controls::strong_text(ui, "Persistent instructions", 15.0));
            ui.add_space(6.0);
            let instr_response = ui
                .add(
                    egui::TextEdit::multiline(&mut self.memory.persistent_instructions)
                        .id_salt("memory-persistent-instructions")
                        .desired_rows(3)
                        .desired_width(f32::INFINITY)
                        .char_limit(MAX_INSTRUCTIONS_CHARS)
                        .hint_text(
                            "Optional standing instructions included in every conversation.",
                        ),
                )
                .labelled_by(instr_label.id);
            if instr_response.changed() {
                self.recovery_dirty = true;
                self.memory_revision = self.memory_revision.wrapping_add(1);
            }
            if instructions_rejected_control {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(
                        "Persistent instructions contain a reserved model control token and were \
                         excluded from requests.",
                    )
                    .small()
                    .color(ui.visuals().warn_fg_color),
                );
            } else if instructions_rejected_budget {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(
                        "Persistent instructions exceed the selected memory token budget.",
                    )
                    .small()
                    .color(ui.visuals().warn_fg_color),
                );
            }
            ui.add_space(8.0);
            let budget_changed = ui
                .add(
                    egui::Slider::new(
                        &mut self.memory.token_budget,
                        MIN_TOKEN_BUDGET..=MAX_TOKEN_BUDGET,
                    )
                    .step_by(64.0)
                    .text("Memory token budget"),
                )
                .changed();
            if budget_changed {
                self.recovery_dirty = true;
                self.memory_revision = self.memory_revision.wrapping_add(1);
            }
        });

        ui.add_space(8.0);
        settings_card(ui, |ui| {
            self.recovery_dirty |= ui
                .checkbox(
                    &mut self.memory.search_conversations,
                    "Let the model search other conversations",
                )
                .changed();
            ui.label(
                RichText::new(
                    "The model can look up useful messages from other conversations in this \
                     workspace. Searches run on this device.",
                )
                .small()
                .weak(),
            );
        });

        ui.add_space(8.0);
        settings_card(ui, |ui| {
            ui.label(controls::strong_text(ui, "Context cards", 15.0));
            ui.add_space(6.0);
            let mut remove_id = None;
            let mut cards_changed = false;
            if self.memory.cards.is_empty() {
                ui.label(RichText::new("No context cards added yet.").small().weak());
            } else {
                let resolved_reports = self
                    .memory_draft
                    .cached_resolved
                    .as_ref()
                    .map(|(_, resolved)| resolved.reports.as_slice());
                for card in &mut self.memory.cards {
                    let has_control_token = resolved_reports.is_some_and(|reports| {
                        reports.iter().any(|report| {
                            report.card_id == card.id
                                && matches!(report.decision, CardDecision::SkippedControlToken)
                        })
                    });
                    ui.push_id(card.id, |ui| {
                        ui.group(|ui| {
                            ui.horizontal_wrapped(|ui| {
                                cards_changed |=
                                    ui.checkbox(&mut card.enabled, &card.title).changed();
                                cards_changed |= ui
                                    .checkbox(&mut card.pinned, "Pin")
                                    .accessible_name(format!("Pin {}", card.title))
                                    .changed();
                                if ui
                                    .small_button("Remove")
                                    .accessible_name(format!("Remove {}", card.title))
                                    .clicked()
                                {
                                    remove_id = Some(card.id);
                                }
                            });
                            if !card.pinned && !card.triggers.is_empty() {
                                ui.label(
                                    RichText::new(format!(
                                        "Triggers: {}",
                                        card.triggers.join(", ")
                                    ))
                                    .small()
                                    .weak(),
                                );
                            }
                            ui.label(RichText::new(&card.content).small());
                            if has_control_token {
                                ui.label(
                                    RichText::new("Blocked: contains a reserved control token.")
                                        .small()
                                        .color(ui.visuals().warn_fg_color),
                                );
                            }
                        });
                    });
                    ui.add_space(4.0);
                }
            }
            if cards_changed {
                self.recovery_dirty = true;
                self.memory_revision = self.memory_revision.wrapping_add(1);
            }
            if let Some(id) = remove_id {
                self.memory.remove_card(id);
                self.recovery_dirty = true;
                self.memory_revision = self.memory_revision.wrapping_add(1);
            }

            ui.add_space(8.0);
            ui.separator();
            ui.add_space(6.0);
            ui.label(controls::strong_text(ui, "Add context card", 15.0));
            ui.add_space(4.0);
            ui.add(
                egui::TextEdit::singleline(&mut self.memory_draft.title)
                    .id_salt("memory-card-title")
                    .desired_width(f32::INFINITY)
                    .char_limit(MAX_CARD_TITLE_CHARS)
                    .hint_text("Card title (e.g. Project style rules)"),
            )
            .accessible_name("Card title");
            ui.add_space(4.0);
            ui.add(
                egui::TextEdit::singleline(&mut self.memory_draft.triggers)
                    .id_salt("memory-card-triggers")
                    .desired_width(f32::INFINITY)
                    .hint_text("Comma-separated keyword triggers (ignored when pinned)"),
            )
            .accessible_name("Card keyword triggers");
            ui.add_space(4.0);
            ui.add(
                egui::TextEdit::multiline(&mut self.memory_draft.content)
                    .id_salt("memory-card-content")
                    .desired_rows(2)
                    .desired_width(f32::INFINITY)
                    .char_limit(MAX_CARD_CONTENT_CHARS)
                    .hint_text("Card guidance to inject when active."),
            )
            .accessible_name("Card guidance");
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.memory_draft.pinned, "Pin for every turn");
                if ui.button("Add card").clicked() {
                    match self.memory.add_card(
                        &self.memory_draft.title,
                        &self.memory_draft.triggers,
                        &self.memory_draft.content,
                        self.memory_draft.pinned,
                    ) {
                        Ok(()) => {
                            let cached_resolved = None;
                            #[cfg(test)]
                            let resolve_computations = self.memory_draft.resolve_computations;
                            self.memory_draft = MemoryEditorDraft {
                                cached_resolved,
                                #[cfg(test)]
                                resolve_computations,
                                ..MemoryEditorDraft::default()
                            };
                            self.recovery_dirty = true;
                            self.memory_revision = self.memory_revision.wrapping_add(1);
                        }
                        Err(message) => self.memory_draft.notice = Some(message),
                    }
                }
            });
            if let Some(notice) = self.memory_draft.notice {
                ui.label(
                    RichText::new(notice)
                        .small()
                        .color(ui.visuals().warn_fg_color),
                );
            }
        });

        ui.add_space(8.0);
        self.ensure_memory_resolved();
        settings_card(ui, |ui| {
            egui::CollapsingHeader::new("Active context inspector")
                .id_salt("memory-active-inspector")
                .show(ui, |ui| {
                    if let Some((_, resolved)) = &self.memory_draft.cached_resolved {
                        ui.label(
                            RichText::new(format!(
                                "Estimated active memory: ~{} / {} tokens",
                                resolved.estimated_tokens, self.memory.token_budget
                            ))
                            .small(),
                        );
                        if !self.memory.persistent_instructions.trim().is_empty() {
                            let status = if resolved.instructions_included {
                                "Persistent instructions: Included"
                            } else if resolved.instructions_rejected_control {
                                "Persistent instructions: Blocked (control token)"
                            } else {
                                "Persistent instructions: Skipped (budget)"
                            };
                            ui.label(RichText::new(status).small().weak());
                        }
                        for report in &resolved.reports {
                            ui.label(
                                RichText::new(format!(
                                    "{} — {}",
                                    report.title,
                                    report.decision.describe()
                                ))
                                .small()
                                .weak(),
                            );
                        }
                    }
                });
        });
        ui.add_space(12.0);
        if ui
            .button("Reset memory settings")
            .on_hover_text(
                "Restores the memory token budget and conversation search option. Keeps persistent instructions and context cards.",
            )
            .on_hover_cursor(egui::CursorIcon::PointingHand)
            .clicked()
        {
            self.reset_memory_settings();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{client, window::mpsc};
    use egui_kittest::{Harness, kittest::Queryable as _};

    #[test]
    fn memory_settings_caches_resolve_across_idle_frames_and_refreshes_on_delete() {
        let (commands, _incoming) = mpsc::channel();
        let (_events, incoming_events) = client::event_channel();
        let mut app = State::create(commands, incoming_events, None, None);
        assert!(
            app.memory
                .add_card("Alpha", "alpha", "Alpha body", false)
                .is_ok()
        );
        assert!(
            app.memory
                .add_card("Beta", "beta", "Beta body", true)
                .is_ok()
        );
        let beta_id = app.memory.cards[1].id;

        let mut harness = Harness::builder()
            .with_size([560.0, 720.0])
            .with_context_setup(crate::window::configure)
            .build_ui_state(|ui, state: &mut State| state.memory_preferences(ui), app);
        harness.step();
        harness.step();
        harness.step();
        assert_eq!(harness.state().memory_draft.resolve_computations, 1);

        harness
            .get_by_role_and_label(egui::Role::Button, "Remove Alpha")
            .click();
        harness.run();
        assert_eq!(harness.state().memory_draft.resolve_computations, 2);
        assert_eq!(harness.state().memory.cards.len(), 1);
        assert_eq!(harness.state().memory.cards[0].id, beta_id);
    }
}
