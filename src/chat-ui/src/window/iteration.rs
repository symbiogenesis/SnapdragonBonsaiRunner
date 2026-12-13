//! Explicit message iteration preserves the source conversation and exact history.
use super::{
    Command, Conversation, INPUT_LIMIT, ModelLifecycle, State, Transcript, TurnSubmission,
    branch_diff::{BranchDiffJob, BranchDiffOrigin, BranchDiffSource, DiffOp, UnicodeDiff},
    client, egui,
    transcript::Message,
};
use crate::attachment_import::Attachment;

pub(super) const CONTINUE_PROMPT: &str = "Continue your previous response from where it stopped, without repeating what you already wrote.";

#[derive(Clone, Copy, Debug)]
pub(super) enum MessageAction {
    Retry(u64),
    Edit(u64),
    Regenerate(u64),
    Branch(u64),
    Continue(u64),
}

#[derive(Clone, Copy, Default)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "Each explicit message action has an independent eligibility rule."
)]
pub(super) struct MessageOptions {
    pub(super) edit: bool,
    pub(super) regenerate: bool,
    pub(super) branch: bool,
    pub(super) continue_response: bool,
}

#[derive(Clone, Copy)]
pub(super) enum IterationTarget {
    Prompt { prefix: usize },
    Answer { index: usize },
}

impl IterationTarget {
    pub(super) fn options(
        self,
        history: &[client::Message],
        can_send: bool,
        can_branch: bool,
    ) -> MessageOptions {
        match self {
            Self::Prompt { .. } => MessageOptions {
                edit: can_send && can_branch,
                branch: can_branch,
                ..MessageOptions::default()
            },
            Self::Answer { index } => MessageOptions {
                regenerate: can_send
                    && can_branch
                    && index > 0
                    && history[index - 1].role == "user",
                branch: can_branch,
                continue_response: can_send && index + 1 == history.len(),
                ..MessageOptions::default()
            },
        }
    }
}

pub(super) struct EditMessage {
    pub(super) source_conversation: u64,
    pub(super) message: u64,
    pub(super) original_text: String,
    pub(super) text: String,
    pub(super) attachments: Vec<Attachment>,
    focus: bool,
    limit_notice: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ComparisonSide {
    Left,
    Right,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ComparisonAcceptanceTarget {
    ActiveDraft {
        conversation_id: u64,
    },
    NewBranchDraft {
        source_conversation: u64,
        history_prefix: usize,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct AcceptComparisonReplacement {
    pub(super) generation: u64,
    pub(super) side: ComparisonSide,
    pub(super) target: ComparisonAcceptanceTarget,
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct DiffJobCacheKey {
    generation: u64,
    text_color: egui::Color32,
    error_fg_color: egui::Color32,
    faint_bg_color: egui::Color32,
    selection_bg: egui::Color32,
    selection_fg: egui::Color32,
    font_size_bits: u32,
}

impl DiffJobCacheKey {
    fn from_ui(generation: u64, ui: &egui::Ui) -> Self {
        let visuals = ui.visuals();
        let font = egui::TextStyle::Body.resolve(ui.style());
        Self {
            generation,
            text_color: visuals.text_color(),
            error_fg_color: visuals.error_fg_color,
            faint_bg_color: visuals.faint_bg_color,
            selection_bg: visuals.selection.bg_fill,
            selection_fg: visuals.selection.stroke.color,
            font_size_bits: font.size.to_bits(),
        }
    }
}

pub(super) struct BranchComparison {
    pub(super) job: BranchDiffJob,
    target: ComparisonAcceptanceTarget,
    target_revision: ComparisonTargetRevision,
    announced_ready: bool,
    cached_preview: Option<(DiffJobCacheKey, egui::text::LayoutJob, bool)>,
}

enum ComparisonTargetRevision {
    Draft(u64),
    History(Vec<client::Message>),
}

impl BranchComparison {
    pub(super) fn is_running(&self) -> bool {
        self.job.is_running()
    }

    pub(super) const fn generation(&self) -> u64 {
        self.job.generation()
    }

    fn target_is_current(
        &self,
        conversation: u64,
        input_revision: u64,
        committed: &[client::Message],
    ) -> bool {
        match (self.target, &self.target_revision) {
            (
                ComparisonAcceptanceTarget::ActiveDraft { conversation_id },
                ComparisonTargetRevision::Draft(revision),
            ) => conversation_id == conversation && *revision == input_revision,
            (
                ComparisonAcceptanceTarget::NewBranchDraft {
                    source_conversation,
                    history_prefix,
                },
                ComparisonTargetRevision::History(prefix),
            ) => {
                source_conversation == conversation
                    && committed.get(..history_prefix) == Some(prefix.as_slice())
            }
            _ => false,
        }
    }
}

impl State {
    pub(super) fn message_options(&self, id: u64) -> MessageOptions {
        self.iteration_target(id)
            .map_or_else(MessageOptions::default, |(_, _, options)| options)
    }

    fn iteration_target(&self, id: u64) -> Option<(&Message, IterationTarget, MessageOptions)> {
        let message = self
            .transcript
            .messages
            .iter()
            .find(|message| message.id == id)?;
        let target = message.iteration_target(&self.committed)?;
        let available = !self
            .updates
            .as_ref()
            .is_some_and(super::updates::Updates::installing);
        let can_send = available && !self.preview && self.model == ModelLifecycle::Ready;
        let can_branch = available && self.model.workspace_available();
        Some((
            message,
            target,
            target.options(&self.committed, can_send, can_branch),
        ))
    }

    pub(super) fn message_action(&mut self, action: MessageAction) {
        use IterationTarget::{Answer, Prompt};

        let id = match action {
            MessageAction::Retry(id) => return self.retry_response(id),
            MessageAction::Edit(id)
            | MessageAction::Regenerate(id)
            | MessageAction::Branch(id)
            | MessageAction::Continue(id) => id,
        };
        let Some((message, target, options)) = self.iteration_target(id) else {
            return;
        };
        match (action, target) {
            (MessageAction::Edit(_), _) if options.edit => {
                let text = message.body.as_str().to_owned();
                let attachments = message.attachments.clone();
                self.stop_speech();
                self.help = None;
                self.edit_message = Some(EditMessage {
                    source_conversation: self.active_conversation,
                    message: id,
                    original_text: text.clone(),
                    text,
                    attachments,
                    focus: true,
                    limit_notice: false,
                });
                self.focus_composer = false;
            }
            (MessageAction::Regenerate(_), Answer { index }) if options.regenerate => {
                let prompt_index = index - 1;
                let prompt =
                    self.transcript.messages.iter().find(|message| {
                        message.committed_index(&self.committed) == Some(prompt_index)
                    });
                // Use the visible prompt when available to keep attachments separate
                // from their formatted history representation.
                let (text, attachments) = prompt.map_or_else(
                    || {
                        let committed = &self.committed[prompt_index];
                        let attachments = Attachment::from_committed_images(&committed.images)
                            .into_iter()
                            .collect();
                        (committed.content.to_string(), attachments)
                    },
                    |prompt| (prompt.body.as_str().to_owned(), prompt.attachments.clone()),
                );
                if self.branch_history(prompt_index, "Regenerated") {
                    self.set_iteration_draft(text, attachments);
                    self.submit_turn(TurnSubmission::Regenerate);
                }
            }
            (MessageAction::Branch(_), _) if options.branch => {
                let (end, prompt, attachments) = match target {
                    Prompt { prefix } => (
                        prefix,
                        message.body.as_str().to_owned(),
                        message.attachments.clone(),
                    ),
                    Answer { index } => (index + 1, String::new(), Vec::new()),
                };
                if self.branch_history(end, "Branch") {
                    self.set_iteration_draft(prompt, attachments);
                    self.place_composer_cursor(self.input.chars().count());
                }
            }
            (MessageAction::Continue(_), _) if options.continue_response => {
                // Continue is an explicit ordinary followup, not an automatic
                // replay or modification of an already committed answer.
                self.with_temporary_draft(CONTINUE_PROMPT.to_owned(), Vec::new(), Self::submit);
            }
            _ => {}
        }
    }

    fn set_iteration_draft(&mut self, prompt: String, attachments: Vec<Attachment>) {
        self.input = prompt;
        self.input_revision = self.input_revision.wrapping_add(1);
        self.set_draft_attachments(attachments);
    }

    fn with_temporary_draft(
        &mut self,
        prompt: String,
        attachments: Vec<Attachment>,
        action: impl FnOnce(&mut Self),
    ) {
        let draft = std::mem::replace(&mut self.input, prompt);
        self.input_revision = self.input_revision.wrapping_add(1);
        let draft_attachments = self.replace_draft_attachments(attachments);
        let cursor = (
            self.composer_cursor,
            self.pending_cursor,
            self.focus_composer,
        );
        self.restore_selected_history();
        action(self);
        self.input = draft;
        self.input_revision = self.input_revision.wrapping_add(1);
        self.set_draft_attachments(draft_attachments);
        (
            self.composer_cursor,
            self.pending_cursor,
            self.focus_composer,
        ) = cursor;
        self.recovery_dirty = true;
    }

    fn retry_response(&mut self, id: u64) {
        if self.preview
            || self
                .updates
                .as_ref()
                .is_some_and(super::updates::Updates::installing)
        {
            return;
        }
        let Some(message) = self
            .transcript
            .messages
            .iter()
            .find(|message| message.id == id)
        else {
            return;
        };
        let Some(prefix) = message.retry_prefix(&self.committed) else {
            return;
        };
        if self.model.can_reload() {
            self.retry();
            return;
        }
        if self.model != ModelLifecycle::Ready {
            return;
        }
        if message.role == super::Role::Assistant {
            self.message_action(MessageAction::Regenerate(id));
            return;
        }
        let prompt = message.body.as_str().to_owned();
        let prompt_attachments = message.attachments.clone();
        self.with_temporary_draft(prompt, prompt_attachments, |state| {
            if state.model == ModelLifecycle::Ready && prefix == state.committed.len() {
                state.submit_turn(TurnSubmission::Retry(id));
            }
        });
    }

    pub(super) fn branch_history(&mut self, end: usize, label: &str) -> bool {
        if !self.model.workspace_available() || end > self.committed.len() || !end.is_multiple_of(2)
        {
            return false;
        }
        let Some(next) = self.next_conversation.checked_add(1) else {
            self.conversation_notice = Some(super::ConversationNotice::persistent(
                "Cannot create another conversation in this workspace.",
            ));
            return false;
        };
        let history = self.committed[..end].to_vec();
        let mut transcript = Transcript::from_committed(&history);
        transcript.copy_interrupted_marks(&self.transcript, &history);
        let title = self
            .conversations
            .iter()
            .find(|conversation| conversation.id == self.active_conversation)
            .map_or_else(
                || "Conversation".to_owned(),
                |conversation| conversation.title.chars().take(44).collect::<String>(),
            );
        let settings = (
            self.extra_effort,
            self.cognitive,
            self.auto_continue,
            self.enable_thinking,
            self.streaming_read_aloud,
            self.output_budget,
            self.daisyrose_enabled,
            self.daisyrose_scale,
            self.weight_edit_identities.clone(),
            self.extra_lora_states.clone(),
            self.residual_projection.enabled,
            self.residual_projection.scale,
            self.residual_projection.norm_preserving,
            self.residual_projection.layer_min,
            self.residual_projection.layer_max,
            self.residual_projection.threshold,
        );
        self.stop_speech();
        self.cancel_attachment_import();
        self.save_conversation();
        self.clear_conversation();
        self.active_conversation = self.next_conversation;
        self.next_conversation = next;
        let mut branch = Conversation::new(self.active_conversation);
        branch.title = format!("{title} · {label}");
        branch.renamed = true;
        self.conversations.insert(0, branch);
        self.clear_conversation_search();
        self.transcript = transcript;
        self.committed = history;
        (
            self.extra_effort,
            self.cognitive,
            self.auto_continue,
            self.enable_thinking,
            self.streaming_read_aloud,
            self.output_budget,
            self.daisyrose_enabled,
            self.daisyrose_scale,
            self.weight_edit_identities,
            self.extra_lora_states,
            self.residual_projection.enabled,
            self.residual_projection.scale,
            self.residual_projection.norm_preserving,
            self.residual_projection.layer_min,
            self.residual_projection.layer_max,
            self.residual_projection.threshold,
        ) = settings;
        self.daisyrose_customized = true;
        self.residual_projection.customized = true;
        if let Some(answer) = self.committed.last() {
            self.last_answer = answer.content.to_string();
            self.answer_complete = true;
        }
        self.update_worker_conversation(Command::RestoreChat(self.committed.clone()));
        if self.model == ModelLifecycle::Ready {
            self.set_status("Ready in your new branch.", false);
        }
        self.conversation_notice = Some(super::ConversationNotice::persistent(
            "Created a branch. The original conversation is unchanged.",
        ));
        self.recovery_dirty = true;
        true
    }

    fn resend_edited_message(&mut self, edit: EditMessage) {
        if edit.source_conversation != self.active_conversation
            || (edit.text.trim().is_empty() && edit.attachments.is_empty())
            || edit.text.chars().count() > INPUT_LIMIT
        {
            return;
        }
        let Some((_, IterationTarget::Prompt { prefix }, MessageOptions { edit: true, .. })) =
            self.iteration_target(edit.message)
        else {
            return;
        };
        if !self.vision_available
            && (edit.attachments.iter().any(Attachment::is_media)
                || self.history_has_media_up_to(prefix))
        {
            self.set_status(
                "Images and videos require the vision projector (mmproj). Remove media attachments or relaunch without --no-mmproj.",
                true,
            );
            return;
        }
        if self.branch_history(prefix, "Edited") {
            self.set_iteration_draft(edit.text, edit.attachments);
            self.submit();
        }
    }

    pub(super) fn cancel_branch_comparison(&mut self) {
        if let Some(comparison) = self.branch_comparison.take() {
            comparison.job.cancel();
        }
    }

    pub(super) fn poll_branch_comparison(&mut self, _ctx: &egui::Context) {
        let Some(comparison) = self.branch_comparison.as_mut() else {
            return;
        };
        if comparison.job.poll().is_some() && !comparison.announced_ready {
            comparison.announced_ready = true;
        }
    }

    pub(super) fn start_branch_comparison(
        &mut self,
        left: BranchDiffSource,
        right: BranchDiffSource,
        target: ComparisonAcceptanceTarget,
        ctx: Option<&egui::Context>,
    ) -> bool {
        let target_revision = match target {
            ComparisonAcceptanceTarget::ActiveDraft { .. } => {
                ComparisonTargetRevision::Draft(self.input_revision)
            }
            ComparisonAcceptanceTarget::NewBranchDraft { history_prefix, .. } => {
                let Some(prefix) = self.committed.get(..history_prefix) else {
                    return false;
                };
                // Committed payloads are immutable and shared with the snapshot.
                ComparisonTargetRevision::History(prefix.to_vec())
            }
        };
        self.cancel_branch_comparison();
        self.branch_diff_generation = self.branch_diff_generation.wrapping_add(1);
        let generation = self.branch_diff_generation;
        let repaint_ctx = ctx.cloned().or_else(|| self.repaint_ctx.clone());
        match BranchDiffJob::start(generation, left, right, move || {
            if let Some(ctx) = repaint_ctx {
                ctx.request_repaint();
            }
        }) {
            Ok(job) => {
                self.branch_comparison = Some(BranchComparison {
                    job,
                    target,
                    target_revision,
                    announced_ready: false,
                    cached_preview: None,
                });
                if let Some(ctx) = ctx {
                    ctx.request_repaint();
                }
                true
            }
            Err(_) => {
                self.set_status("Could not start branch comparison worker.", true);
                false
            }
        }
    }

    pub(super) fn compare_message_with_draft(
        &mut self,
        message_id: u64,
        ctx: Option<&egui::Context>,
    ) -> bool {
        let Some(message) = self
            .transcript
            .messages
            .iter()
            .find(|message| message.id == message_id)
        else {
            return false;
        };
        let left = BranchDiffSource {
            origin: BranchDiffOrigin::Message {
                conversation_id: self.active_conversation,
                message_id,
                history_index: message.committed_index(&self.committed),
            },
            title: if message.role == super::Role::User {
                "Selected prompt".to_owned()
            } else {
                "Selected response".to_owned()
            },
            text: message.body.as_str().to_owned(),
        };
        let right = BranchDiffSource {
            origin: BranchDiffOrigin::Draft {
                conversation_id: self.active_conversation,
            },
            title: "Current draft".to_owned(),
            text: self.input.clone(),
        };
        self.start_branch_comparison(
            left,
            right,
            ComparisonAcceptanceTarget::ActiveDraft {
                conversation_id: self.active_conversation,
            },
            ctx,
        )
    }

    fn conversation_last_message_source(&self, conversation_id: u64) -> Option<BranchDiffSource> {
        let (title, transcript, committed) = if conversation_id == self.active_conversation {
            let title = self
                .conversations
                .iter()
                .find(|conversation| conversation.id == conversation_id)
                .map_or("Active branch", |conversation| conversation.title.as_str());
            (title, &self.transcript, &self.committed)
        } else {
            let conversation = self
                .conversations
                .iter()
                .find(|conversation| conversation.id == conversation_id)?;
            let saved = conversation.saved.as_ref()?;
            (
                conversation.title.as_str(),
                &saved.transcript,
                &saved.committed,
            )
        };
        let message = transcript
            .messages
            .iter()
            .rfind(|message| message.role == super::Role::Assistant)
            .or_else(|| transcript.messages.last())?;
        Some(BranchDiffSource {
            origin: BranchDiffOrigin::Message {
                conversation_id,
                message_id: message.id,
                history_index: message.committed_index(committed),
            },
            title: title.to_owned(),
            text: message.body.as_str().to_owned(),
        })
    }

    pub(super) fn compare_conversations_last_answer(
        &mut self,
        left_conversation: u64,
        right_conversation: u64,
        target: ComparisonAcceptanceTarget,
        ctx: Option<&egui::Context>,
    ) -> bool {
        let Some(left) = self.conversation_last_message_source(left_conversation) else {
            return false;
        };
        let Some(right) = self.conversation_last_message_source(right_conversation) else {
            return false;
        };
        self.start_branch_comparison(left, right, target, ctx)
    }

    pub(super) fn accept_comparison_replacement(
        &mut self,
        acceptance: AcceptComparisonReplacement,
    ) -> bool {
        let Some(comparison) = self.branch_comparison.as_mut() else {
            return false;
        };
        if comparison.job.generation() != acceptance.generation
            || comparison.target != acceptance.target
            || !comparison.target_is_current(
                self.active_conversation,
                self.input_revision,
                &self.committed,
            )
        {
            return false;
        }
        let Some(outcome) = comparison.job.poll() else {
            return false;
        };
        if outcome.result.is_err() {
            return false;
        }
        let chosen_text = match acceptance.side {
            ComparisonSide::Left => outcome.left_source.text.clone(),
            ComparisonSide::Right => outcome.right_source.text.clone(),
        };
        if chosen_text.chars().count() > INPUT_LIMIT {
            self.set_status(super::draft_buffer::LIMIT_MESSAGE, true);
            return false;
        }

        match acceptance.target {
            ComparisonAcceptanceTarget::ActiveDraft { conversation_id } => {
                self.input = chosen_text;
                self.input_revision = self.input_revision.wrapping_add(1);
                self.place_composer_cursor(self.input.chars().count());
                self.touch_conversation(conversation_id);
                self.branch_comparison = None;
                self.edit_message = None;
                self.focus_composer = true;
                true
            }
            ComparisonAcceptanceTarget::NewBranchDraft { history_prefix, .. } => {
                if !self.branch_history(history_prefix, "Compared") {
                    return false;
                }
                self.input = chosen_text;
                self.input_revision = self.input_revision.wrapping_add(1);
                self.set_draft_attachments(Vec::new());
                self.place_composer_cursor(self.input.chars().count());
                self.branch_comparison = None;
                self.edit_message = None;
                self.focus_composer = true;
                true
            }
        }
    }

    pub(super) fn iteration_dialog(&mut self, ctx: &egui::Context) {
        if self.branch_comparison.is_some() {
            self.branch_comparison_dialog(ctx);
            return;
        }
        let Some(mut edit) = self.edit_message.take() else {
            return;
        };
        let mut confirmed = false;
        let mut cancelled = false;
        let mut compare_requested = false;
        let mut compare_draft_requested = false;
        let mut compare_branch_target: Option<u64> = None;
        let other_branch_id = self
            .conversations
            .iter()
            .find(|conversation| {
                conversation.id != edit.source_conversation && conversation.saved.is_some()
            })
            .map(|conversation| conversation.id);
        let enabled = edit.source_conversation == self.active_conversation
            && self.message_options(edit.message).edit;
        let modal = egui::Modal::new(egui::Id::unique("edit-and-resend"))
            .frame(super::controls::dialog_frame(ctx))
            .backdrop_color(super::controls::MODAL_BACKDROP)
            .show(ctx, |ui| {
                ui.set_width((ctx.content_rect().width() - 80.0).clamp(280.0, 560.0));
                ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Wrap);
                ui.heading("Edit and resend");
                ui.label("Creates a new conversation from this prompt. The original conversation and its draft stay unchanged.");
                ui.add_space(8.0);
                let label = ui.label("Edited message");
                egui::ScrollArea::vertical()
                    .id_salt("edit-and-resend-scroll")
                    .max_height((ctx.content_rect().height() - 240.0).max(100.0))
                    .show(ui, |ui| {
                    let id = ui.make_persistent_id("edited-message");
                    let mut buffer = super::draft_buffer::Buffer::new(
                        &mut edit.text, ui.ctx(), id, INPUT_LIMIT,
                    );
                    let mut output = egui::TextEdit::multiline(&mut buffer)
                            .id(id)
                            .desired_width(f32::INFINITY)
                            .desired_rows(6)
                            .show(ui);
                    if buffer.finish(&mut output) {
                        edit.limit_notice = true;
                    } else if output.response.response.changed() {
                        edit.limit_notice = false;
                    }
                    let response = output.response.response.labelled_by(label.id);
                    if edit.focus {
                        response.request_focus();
                        edit.focus = false;
                    }
                });
            if edit.limit_notice {
                ui.label(super::draft_buffer::LIMIT_MESSAGE);
            }
            if !edit.attachments.is_empty() {
                ui.label(
                    super::RichText::new(format!(
                        "{} attached context item(s) preserved.",
                        edit.attachments.len()
                    ))
                    .small()
                    .weak(),
                );
            }
            if !enabled {
                ui.label("Return to the source conversation and wait until the model is ready to resend.");
            }
            ui.add_space(8.0);
            ui.separator();
            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                confirmed = ui
                    .add_enabled(
                        enabled && (!edit.text.trim().is_empty() || !edit.attachments.is_empty()),
                        super::controls::primary_button(ui, "Create branch and send")
                            .min_size(egui::vec2(0.0, 34.0)),
                    )
                    .clicked();
                compare_requested = ui
                    .add_enabled(
                        edit.text != edit.original_text,
                        super::controls::action_button("Compare changes"),
                    )
                    .on_hover_text(
                        "Inspect Unicode word and newline changes before replacing or branching.",
                    )
                    .clicked();
                if ui
                    .add(super::controls::action_button("Compare with draft"))
                    .on_hover_text("Compare this message against the active composer draft.")
                    .clicked()
                {
                    compare_draft_requested = true;
                }
                if let Some(other_id) = other_branch_id
                    && ui
                        .add(super::controls::action_button("Compare previous branch"))
                        .on_hover_text(
                            "Compare the latest response from the previous branch against this conversation.",
                        )
                        .clicked()
                {
                    compare_branch_target = Some(other_id);
                }
                cancelled = ui
                    .add(super::controls::action_button("Cancel"))
                    .clicked();
            });
        });
        if confirmed {
            self.resend_edited_message(edit);
        } else if compare_requested {
            let history_index = self
                .transcript
                .committed_index(edit.message, &self.committed);
            let history_prefix = history_index.or_else(|| {
                self.transcript
                    .messages
                    .iter()
                    .find(|message| message.id == edit.message && message.role == super::Role::User)
                    .and_then(|message| message.retry_prefix(&self.committed))
            });
            let left = BranchDiffSource {
                origin: BranchDiffOrigin::Message {
                    conversation_id: edit.source_conversation,
                    message_id: edit.message,
                    history_index,
                },
                title: "Original prompt".to_owned(),
                text: edit.original_text.clone(),
            };
            let right = BranchDiffSource {
                origin: BranchDiffOrigin::Snapshot {
                    conversation_id: edit.source_conversation,
                    label: "Edited prompt".to_owned(),
                },
                title: "Edited prompt".to_owned(),
                text: edit.text.clone(),
            };
            let source_conversation = edit.source_conversation;
            let target = match history_prefix {
                Some(prefix) if self.model.workspace_available() => {
                    ComparisonAcceptanceTarget::NewBranchDraft {
                        source_conversation,
                        history_prefix: prefix,
                    }
                }
                _ => ComparisonAcceptanceTarget::ActiveDraft {
                    conversation_id: source_conversation,
                },
            };
            self.edit_message = Some(edit);
            self.start_branch_comparison(left, right, target, Some(ctx));
        } else if compare_draft_requested {
            let message_id = edit.message;
            self.edit_message = Some(edit);
            self.compare_message_with_draft(message_id, Some(ctx));
        } else if let Some(other_id) = compare_branch_target {
            let source_conversation = edit.source_conversation;
            self.edit_message = Some(edit);
            self.compare_conversations_last_answer(
                other_id,
                source_conversation,
                ComparisonAcceptanceTarget::ActiveDraft {
                    conversation_id: source_conversation,
                },
                Some(ctx),
            );
        } else if !cancelled && !modal.should_close() {
            self.edit_message = Some(edit);
        } else {
            self.focus_composer = true;
            ctx.request_repaint();
        }
    }

    fn branch_comparison_dialog(&mut self, ctx: &egui::Context) {
        let can_accept_branch_workspace = self.model.workspace_available();
        let active_conversation = self.active_conversation;
        let input_revision = self.input_revision;
        let Some(comparison) = self.branch_comparison.as_mut() else {
            return;
        };
        let mut dismiss = false;
        let mut accepted: Option<AcceptComparisonReplacement> = None;
        let generation = comparison.generation();
        let target_is_current =
            comparison.target_is_current(active_conversation, input_revision, &self.committed);
        let BranchComparison {
            job,
            target,
            cached_preview,
            ..
        } = comparison;
        let target = *target;
        let (left_title, right_title, result) = job.poll_view();

        let modal = egui::Modal::new(egui::Id::unique("branch-diff-comparison"))
            .frame(super::controls::dialog_frame(ctx))
            .backdrop_color(super::controls::MODAL_BACKDROP)
            .show(ctx, |ui| {
                ui.set_width((ctx.content_rect().width() - 80.0).clamp(280.0, 640.0));
                ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Wrap);
                ui.heading("Compare branch and draft");
                ui.label(
                    super::RichText::new(format!("Left: {left_title}  ·  Right: {right_title}"))
                        .small()
                        .weak(),
                );
                ui.add_space(8.0);

                match result {
                    None => {
                        ui.horizontal(|ui| {
                            ui.add(super::controls::ThrottledSpinner::new());
                            ui.label("Comparing Unicode text off-thread…");
                        });
                        ui.add_space(12.0);
                        if ui.button("Cancel comparison").clicked() {
                            dismiss = true;
                        }
                    }
                    Some(Err(error)) => {
                        ui.label(
                            super::RichText::new(error.to_string())
                                .color(ui.visuals().error_fg_color),
                        );
                        ui.add_space(12.0);
                        if ui.button("Close").clicked() {
                            dismiss = true;
                        }
                    }
                    Some(Ok(diff)) => {
                        let summary: std::borrow::Cow<'static, str> = if diff.has_changes() {
                            std::borrow::Cow::Owned(format!(
                                "{} unchanged · +{} inserted · -{} deleted",
                                diff.equal_tokens, diff.inserted_tokens, diff.deleted_tokens
                            ))
                        } else {
                            std::borrow::Cow::Borrowed("No text differences found.")
                        };
                        ui.label(super::RichText::new(summary.as_ref()).small().weak());
                        ui.add_space(6.0);
                        let preview_height =
                            (ctx.content_rect().height() - 280.0).clamp(100.0, 340.0);
                        egui::ScrollArea::vertical()
                            .id_salt(("branch-diff-preview", generation))
                            .max_height(preview_height)
                            .show(ui, |ui| {
                                let cache_key = DiffJobCacheKey::from_ui(generation, ui);
                                // Reuse a matching cached layout job, or rebuild and
                                // store an updated preview in one pass.
                                let (_, job, truncated) = if let Some(entry) =
                                    cached_preview.as_ref()
                                    && entry.0 == cache_key
                                {
                                    entry
                                } else {
                                    let (job, truncated) = build_diff_layout_job(diff, ui);
                                    &*cached_preview.insert((cache_key, job, truncated))
                                };
                                ui.add(egui::Label::new(job.clone()).wrap());
                                if *truncated {
                                    ui.add_space(6.0);
                                    ui.label(
                                        super::RichText::new(
                                            "Diff preview truncated for responsiveness; full text applies on acceptance.",
                                        )
                                        .small()
                                        .weak(),
                                    );
                                }
                            });
                        ui.add_space(12.0);
                        let (left_label, right_label, can_accept) = match target {
                            ComparisonAcceptanceTarget::ActiveDraft { .. } => (
                                "Use left in draft",
                                "Use right in draft",
                                target_is_current,
                            ),
                            ComparisonAcceptanceTarget::NewBranchDraft { history_prefix, .. } => (
                                "Branch with left draft",
                                "Branch with right draft",
                                target_is_current
                                    && can_accept_branch_workspace
                                    && history_prefix.is_multiple_of(2),
                            ),
                        };
                        if !target_is_current {
                            ui.label("The draft or branch changed. Open a new comparison to use either text.");
                        }
                        ui.horizontal_wrapped(|ui| {
                            if ui
                                .add_enabled(can_accept, egui::Button::new(left_label))
                                .clicked()
                            {
                                accepted = Some(AcceptComparisonReplacement {
                                    generation,
                                    side: ComparisonSide::Left,
                                    target,
                                });
                            }
                            if ui
                                .add_enabled(can_accept, egui::Button::new(right_label))
                                .clicked()
                            {
                                accepted = Some(AcceptComparisonReplacement {
                                    generation,
                                    side: ComparisonSide::Right,
                                    target,
                                });
                            }
                            if ui.button("Dismiss comparison").clicked() {
                                dismiss = true;
                            }
                        });
                    }
                }
            });

        if dismiss || modal.should_close() {
            self.cancel_branch_comparison();
            if let Some(edit) = &mut self.edit_message {
                edit.focus = true;
            } else {
                self.focus_composer = true;
            }
            ctx.request_repaint();
        } else if let Some(acceptance) = accepted {
            if !self.accept_comparison_replacement(acceptance) {
                self.focus_composer = true;
            }
            ctx.request_repaint();
        }
    }
}

fn safe_prefix_utf8(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut end = 0_usize;
    for (idx, ch) in text.char_indices() {
        let next = idx + ch.len_utf8();
        if next > max_bytes {
            break;
        }
        end = next;
    }
    &text[..end]
}

fn build_diff_layout_job(diff: &UnicodeDiff, ui: &egui::Ui) -> (egui::text::LayoutJob, bool) {
    const MAX_PREVIEW_SPANS: usize = 1_024;
    const MAX_PREVIEW_BYTES: usize = 64 * 1024;

    let visuals = ui.visuals();
    let font = egui::TextStyle::Body.resolve(ui.style());
    let equal_fmt = egui::TextFormat::simple(font.clone(), visuals.text_color());
    let mut delete_fmt = egui::TextFormat::simple(font.clone(), visuals.error_fg_color);
    delete_fmt.background = visuals.faint_bg_color;
    delete_fmt.strikethrough = egui::Stroke::new(1.0, visuals.error_fg_color);

    let insert_color = visuals.selection.stroke.color;
    let mut insert_fmt = egui::TextFormat::simple(font, insert_color);
    insert_fmt.background = visuals.selection.bg_fill;
    insert_fmt.underline = egui::Stroke::new(1.0, insert_color);

    let mut job = egui::text::LayoutJob::default();
    let mut truncated = false;
    let mut remaining_bytes = MAX_PREVIEW_BYTES;

    for (idx, span) in diff.spans.iter().enumerate() {
        if idx >= MAX_PREVIEW_SPANS || remaining_bytes == 0 {
            truncated = true;
            break;
        }
        let slice = safe_prefix_utf8(&span.text, remaining_bytes);
        if slice.len() < span.text.len() {
            truncated = true;
        }
        if slice.is_empty() {
            break;
        }
        remaining_bytes = remaining_bytes.saturating_sub(slice.len());
        let format = match span.op {
            DiffOp::Equal => equal_fmt.clone(),
            DiffOp::Delete => delete_fmt.clone(),
            DiffOp::Insert => insert_fmt.clone(),
        };
        job.append(slice, 0.0, format);
    }
    (job, truncated)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::window::mpsc;

    fn fixture() -> (State, mpsc::Receiver<Command>) {
        let (commands, incoming) = mpsc::channel();
        let (_events, incoming_events) = client::event_channel();
        let mut state = State::create(commands, incoming_events, None, None);
        state.preview = false;
        state.model = ModelLifecycle::Ready;
        state.committed = [
            ("user", "Same question"),
            ("assistant", "First answer"),
            ("user", "Same question"),
            ("assistant", "Second answer"),
        ]
        .into_iter()
        .map(|(role, content)| client::Message {
            role,
            content: content.into(),
            images: std::sync::Arc::default(),
            reasoning_content: None,
        })
        .collect();
        state.transcript = Transcript::from_committed(&state.committed);
        state.input = "Unsent source draft 🌱".into();
        state.enable_thinking = true;
        state.extra_effort = true;
        state.output_budget = 1;
        (state, incoming)
    }

    #[test]
    fn retry_response_reuses_failed_prompt_preserves_draft_and_never_replays_on_ready() {
        let (mut state, commands) = fixture();
        let source = state.active_conversation;
        state.input = "Same question".into();
        state.submit();
        assert!(matches!(commands.try_recv(), Ok(Command::Send { .. })));
        let prompt = state.transcript.messages[4].id;
        state.input = "Same question".into();
        state.place_composer_cursor(4);
        state.model_event(client::Event::Stopping("Same question".into()));
        let cursor = (
            state.composer_cursor,
            state.pending_cursor,
            state.focus_composer,
        );
        state.message_action(MessageAction::Retry(prompt));
        assert!(commands.try_recv().is_err());
        state.model_event(client::Event::Stopped);
        assert_eq!(state.model, ModelLifecycle::Ready);
        assert!(!state.warning);
        state.message_action(MessageAction::Retry(prompt));
        assert!(
            matches!(commands.try_recv(), Ok(Command::Send { text, .. }) if text == "Same question")
        );
        state.message_action(MessageAction::Retry(prompt));
        assert!(commands.try_recv().is_err());
        assert_eq!(state.active_conversation, source);
        assert_eq!(state.transcript.messages.len(), 6);
        assert_eq!(state.transcript.messages[4].id, prompt);
        assert_eq!(state.committed.len(), 4);
        assert_eq!(state.input, "Same question");
        // Readiness and Stop may focus the composer; retry preserves the cursor.
        assert_eq!(
            (state.composer_cursor, state.pending_cursor),
            (cursor.0, cursor.1)
        );
        // Genuine backend teardown still requires Reload model before Retry response.
        state.model_event(client::Event::Rejected {
            message: "The response did not complete.".into(),
            text: "Same question".into(),
            retry_required: true,
        });
        state.model_event(client::Event::Retryable("Select Retry model.".into()));
        state.message_action(MessageAction::Retry(prompt));
        assert!(matches!(commands.try_recv(), Ok(Command::Retry)));
        assert!(commands.try_recv().is_err());
        state.model_event(client::Event::Starting);
        state.model_event(client::Event::Ready);
        assert!(commands.try_recv().is_err());
        state.input = "A newer draft 🌱".into();
        state.message_action(MessageAction::Retry(prompt));
        assert!(matches!(commands.try_recv(), Ok(Command::Send { .. })));
        assert_eq!(state.transcript.messages[4].id, prompt);
        assert_eq!(state.transcript.messages.len(), 6);
        assert_eq!(state.input, "A newer draft 🌱");
    }

    #[test]
    fn interruption_keeps_working_stages_out_of_retry_and_recovered_history() -> std::io::Result<()>
    {
        for reviewing in [false, true] {
            let (mut state, commands) = fixture();
            let prefix = state.committed.clone();
            state.input = "Same question".into();
            state.submit();
            assert!(matches!(commands.try_recv(), Ok(Command::Send { .. })));
            let prompt = state.transcript.messages[4].id;
            state.model_event(client::Event::WorkingStage("Plan"));
            state.model_event(client::Event::Text("Planning notes".into()));
            state.model_event(client::Event::WorkingStage("Draft"));
            state.model_event(client::Event::Text("Intermediate draft".into()));
            if reviewing {
                state.model_event(client::Event::Draft("Intermediate draft".into()));
                state.model_event(client::Event::Stage("Review"));
            }

            let (mut recovered, incoming) = fixture();
            recovered.restore_workspace(&state.workspace_bytes()?)?;
            assert!(recovered.committed == prefix);
            assert!(incoming.try_recv().is_err());

            state.stop_generation();
            assert!(matches!(commands.try_recv(), Ok(Command::Stop)));
            state.model_event(client::Event::Stopping("Same question".into()));
            state.model_event(client::Event::Stopped);
            assert_eq!(state.input, "Same question");
            assert!(state.committed == prefix);
            assert!(state.transcript.plain_text().contains("Intermediate draft"));
            assert!(commands.try_recv().is_err());
            recovered.restore_workspace(&state.workspace_bytes()?)?;
            assert!(recovered.committed == prefix);
            state.message_action(MessageAction::Retry(prompt));
            assert!(matches!(
                commands.try_recv(),
                Ok(Command::Send { text, .. }) if text == "Same question"
            ));
            assert_eq!(state.transcript.messages[4].id, prompt);
            assert_eq!(state.transcript.messages.len(), 6);
        }
        Ok(())
    }

    #[test]
    fn retry_response_keeps_the_capped_card_when_commit_wins_stop() {
        for stop_before_commit in [false, true] {
            let (mut state, commands) = fixture();
            let prefix = state.committed.clone();
            state.input = "Same question".into();
            state.submit();
            assert!(matches!(commands.try_recv(), Ok(Command::Send { .. })));
            let mut committed = prefix.clone();
            committed.extend_from_slice(&prefix[..2]);
            if stop_before_commit {
                state.stop_generation();
            } else {
                state.model_event(client::Event::Text("First answer".into()));
            }
            state.model_event(client::Event::Committed(committed));
            if !stop_before_commit {
                state.stop_generation();
            }
            assert!(matches!(commands.try_recv(), Ok(Command::Stop)));
            state.model_event(client::Event::Complete(client::Completion::TokenLimit));
            let answer = state.transcript.messages[5].id;
            state.message_action(MessageAction::Retry(answer));
            assert!(commands.try_recv().is_err());
            assert!(state.model.is_stopping());
            if stop_before_commit {
                state.model_event(client::Event::Stopping("Same question".into()));
            }
            state.model_event(client::Event::Stopped);
            assert!(state.input.is_empty());
            state.message_action(MessageAction::Retry(answer));
            assert!(matches!(
                commands.try_recv(),
                Ok(Command::RestoreChat(history)) if history == prefix
            ));
            assert!(matches!(
                commands.try_recv(),
                Ok(Command::Send { text, .. }) if text == "Same question"
            ));
            assert!(commands.try_recv().is_err());
        }

        // A review can reach its limit and fall back to a complete draft.
        // Stop freezes streamed output, but the retained answer is not capped.
        let (mut state, commands) = fixture();
        state.input = "Same question".into();
        state.submit();
        assert!(matches!(commands.try_recv(), Ok(Command::Send { .. })));
        state.stop_generation();
        assert!(matches!(commands.try_recv(), Ok(Command::Stop)));
        let mut committed = state.committed.clone();
        committed.extend_from_within(..2);
        state.model_event(client::Event::Draft("First answer".into()));
        state.model_event(client::Event::Stage("Review"));
        state.model_event(client::Event::RetainedAnswer(committed[5].clone()));
        state.model_event(client::Event::Committed(committed));
        state.model_event(client::Event::Complete(client::Completion::TokenLimit));
        state.model_event(client::Event::Stopped);
        assert_eq!(state.last_answer, "First answer");
        assert!(!state.transcript.messages[5].token_limit);
        assert!(state.input.is_empty());
        assert!(commands.try_recv().is_err());
    }

    #[test]
    fn retry_response_branches_partial_answer_from_original_prefix_and_keeps_source() {
        let (mut state, commands) = fixture();
        let source = state.active_conversation;
        state.input = "Same question".into();
        state.submit();
        assert!(matches!(commands.try_recv(), Ok(Command::Send { .. })));
        state.model_event(client::Event::Text("Partial answer".into()));
        state.model_event(client::Event::Stopping("Same question".into()));
        state.model_event(client::Event::Stopped);
        assert_eq!(state.model, ModelLifecycle::Ready);
        assert!(
            matches!(commands.try_recv(), Ok(Command::RestoreChat(history)) if history.len() == 6)
        );
        let answer = state.transcript.messages[5].id;
        state.input = "Keep this draft".into();
        state.message_action(MessageAction::Retry(answer));
        assert_ne!(state.active_conversation, source);
        assert!(
            matches!(commands.try_recv(), Ok(Command::RestoreChat(history)) if history.len() == 4 && history[3].content.as_ref() == "Second answer")
        );
        assert!(
            matches!(commands.try_recv(), Ok(Command::Send { text, .. }) if text == "Same question")
        );
        assert!(commands.try_recv().is_err());
        assert_eq!(state.committed.len(), 4);
        assert_eq!(state.conversations[0].id, state.active_conversation);
        assert!(state.conversations[1].saved.as_ref().is_some_and(|saved| {
            saved.input == "Keep this draft"
                && saved.committed[5].content.as_ref() == "Partial answer"
        }));
    }

    #[test]
    fn iteration_regenerates_selected_duplicate_turn_in_a_branch_with_exact_prefix() {
        let (mut state, commands) = fixture();
        let settings = client::CognitiveOptions {
            reasoning_effort: client::ReasoningEffort::Medium,
            thinking_budget: client::ThinkingBudgetMode::Concise,
            sampling_preset: client::SamplingPreset::Creative,
            extra_effort_strategy: client::ExtraEffortStrategy::SequentialThinking,
        };
        state.cognitive = settings;
        let source = state.active_conversation;
        let answer = state.transcript.messages[3].id;
        state.message_action(MessageAction::Regenerate(answer));
        assert_ne!(state.active_conversation, source);
        assert_eq!(state.committed.len(), 2);
        assert_eq!(state.committed[1].content.as_ref(), "First answer");
        assert!(
            matches!(commands.try_recv(), Ok(Command::RestoreChat(history)) if history.len() == 2)
        );
        assert!(matches!(
            commands.try_recv(),
            Ok(Command::Send {
                text,
                cognitive,
                enable_thinking: true,
                extra_effort: true,
                max_completion_tokens: 1024,
                ..
            }) if text == "Same question" && cognitive == settings
        ));
        assert_eq!(state.cognitive, settings);
        assert_eq!(state.conversations[0].id, state.active_conversation);
        let original = state.conversations[1].saved.as_ref();
        assert!(original.is_some_and(|saved| saved.cognitive == settings));
        assert!(original.is_some_and(
            |saved| saved.committed.len() == 4 && saved.input == "Unsent source draft 🌱"
        ));
        assert!(state.model.is_generating());
    }

    #[test]
    fn iteration_preserves_attachments_and_formats_them_once_when_regenerating() {
        let (mut state, commands) = fixture();
        let attachment = Attachment::Text {
            name: "notes.txt".into(),
            text: "Original notes.".into(),
        };
        let prompt = &mut state.transcript.messages[2];
        prompt.attachments.push(attachment);
        let (wire_text, _) =
            crate::attachment_import::format_user_turn(&prompt.body, &prompt.attachments);
        state.committed[2].content = wire_text.clone().into();
        let prompt_id = prompt.id;
        let answer_id = state.transcript.messages[3].id;

        state.message_action(MessageAction::Edit(prompt_id));
        assert!(
            state.edit_message.take().is_some_and(|edit| {
                edit.text == "Same question" && edit.attachments.len() == 1
            })
        );
        state.message_action(MessageAction::Regenerate(answer_id));
        assert!(
            matches!(commands.try_recv(), Ok(Command::RestoreChat(history)) if history.len() == 2)
        );
        assert!(matches!(commands.try_recv(), Ok(Command::Send { text, .. }) if text == wire_text));
        let regenerated_prompt = &state.transcript.messages[2];
        assert_eq!(regenerated_prompt.body.as_str(), "Same question");
        assert_eq!(regenerated_prompt.attachments.len(), 1);
    }

    #[test]
    fn regeneration_preserves_committed_images_after_prompt_eviction() {
        use std::sync::Arc;

        for (wire_text, vision_available) in [
            ("", false),
            (
                "File: notes.txt\n```\nFirst line\n\n\nLast line\n```\n\nVideo: clip.mp4 (2 keyframes: 0.0s, 1.5s)\n\nCompare 🌱",
                true,
            ),
        ] {
            let (mut state, commands) = fixture();
            state.vision_available = vision_available;
            let source = state.active_conversation;
            let prompt_id = state.transcript.messages[2].id;
            let answer_id = state.transcript.messages[3].id;
            let prefix = state.committed[..2].to_vec();
            let images: Arc<[Arc<str>]> = [
                Arc::from("data:image/png;base64,AAAA"),
                Arc::from("data:image/png;base64,BBBB"),
                Arc::from("data:image/png;base64,CCCC"),
            ]
            .into();
            state.committed[2].content = wire_text.into();
            state.committed[2].images = Arc::clone(&images);
            for _ in 1..super::super::transcript::MAX_MESSAGES {
                state
                    .transcript
                    .push(super::super::Role::User, "Other prompt".into());
            }
            assert_eq!(state.transcript.messages[0].id, answer_id);
            assert!(
                state
                    .transcript
                    .messages
                    .iter()
                    .all(|msg| msg.id != prompt_id)
            );

            state.message_action(MessageAction::Regenerate(answer_id));
            assert_ne!(state.active_conversation, source);
            assert!(
                matches!(commands.try_recv(), Ok(Command::RestoreChat(history)) if history == prefix)
            );
            if !vision_available {
                assert!(commands.try_recv().is_err());
                assert_eq!(state.input, wire_text);
                assert!(state.has_unsent_or_history_media());

                state.vision_available = true;
                state.submit();
            }
            assert!(matches!(
                commands.try_recv(),
                Ok(Command::Send { text, images: sent, .. })
                    if text == wire_text && Arc::ptr_eq(&sent, &images)
            ));
            assert!(commands.try_recv().is_err());

            state.model_event(client::Event::Text("Partial response".into()));
            state.model_event(client::Event::Stopping(wire_text.into()));
            assert_eq!(state.committed[2].content.as_ref(), wire_text);
            assert!(Arc::ptr_eq(&state.committed[2].images, &images));
            assert!(state.conversations[1].saved.as_ref().is_some_and(|saved| {
                saved.input == "Unsent source draft 🌱"
                    && Arc::ptr_eq(&saved.committed[2].images, &images)
            }));
        }
    }

    #[test]
    fn regeneration_and_retry_reuse_evicted_text_only_prompt_verbatim() {
        let (mut state, commands) = fixture();
        let wire_text = "  Previous draft 🌱\n\n\nKeep these line breaks.\n";
        state.committed[2].content = wire_text.into();
        let original_prompt = state.transcript.messages[2].id;
        let original_answer = state.transcript.messages[3].id;
        for _ in 1..super::super::transcript::MAX_MESSAGES {
            state
                .transcript
                .push(super::super::Role::User, String::new());
        }
        assert_eq!(state.transcript.messages[0].id, original_answer);
        assert!(
            state
                .transcript
                .messages
                .iter()
                .all(|message| message.id != original_prompt)
        );

        state.message_action(MessageAction::Regenerate(original_answer));
        assert!(
            matches!(commands.try_recv(), Ok(Command::RestoreChat(history)) if history.len() == 2)
        );
        assert!(
            matches!(commands.try_recv(), Ok(Command::Send { text, images, .. }) if text == wire_text && images.is_empty())
        );
        let prompt = &state.transcript.messages[2];
        let retry_id = prompt.id;
        assert_eq!(prompt.body.as_str(), wire_text);

        state.model_event(client::Event::Stopping(wire_text.into()));
        state.model_event(client::Event::Stopped);
        state.input = "A newer draft 🌱".into();
        state.message_action(MessageAction::Retry(retry_id));

        assert!(
            matches!(commands.try_recv(), Ok(Command::Send { text, images, .. }) if text == wire_text && images.is_empty())
        );
        assert_eq!(state.transcript.messages[2].id, retry_id);
        assert_eq!(state.input, "A newer draft 🌱");
    }

    #[test]
    fn iteration_edit_cancellation_is_inert_and_confirmation_preserves_original()
    -> std::io::Result<()> {
        let (mut state, commands) = fixture();
        let prompt = state.transcript.messages[0].id;
        state.message_action(MessageAction::Edit(prompt));
        let mut edit = state
            .edit_message
            .take()
            .ok_or_else(|| std::io::Error::other("Edit must open a review dialog"))?;
        assert_eq!(edit.text, "Same question");
        assert!(commands.try_recv().is_err());
        assert_eq!(state.conversations.len(), 1);
        assert_eq!(state.input, "Unsent source draft 🌱");
        edit.text = "Revised question".into();
        state.resend_edited_message(edit);
        assert!(
            matches!(commands.try_recv(), Ok(Command::RestoreChat(history)) if history.is_empty())
        );
        assert!(
            matches!(commands.try_recv(), Ok(Command::Send { text, .. }) if text == "Revised question")
        );
        assert!(state.committed.is_empty());
        assert_eq!(state.conversations[0].id, state.active_conversation);
        assert!(
            state.conversations[1]
                .saved
                .as_ref()
                .is_some_and(|saved| saved.committed.len() == 4)
        );
        Ok(())
    }

    #[test]
    fn iteration_branches_a_user_prompt_without_committing_or_sending_it() {
        let (mut state, commands) = fixture();
        let prompt = state.transcript.messages[2].id;
        state.message_action(MessageAction::Branch(prompt));
        assert_eq!(state.committed.len(), 2);
        assert_eq!(state.input, "Same question");
        assert_eq!(state.transcript.messages.len(), 2);
        assert!(
            matches!(commands.try_recv(), Ok(Command::RestoreChat(history)) if history.len() == 2)
        );
        assert!(commands.try_recv().is_err());
        assert_eq!(state.model, ModelLifecycle::Ready);
    }

    #[test]
    fn iteration_branch_retains_committed_image_only_cards_and_their_bindings() {
        use std::sync::Arc;

        let (mut state, commands) = fixture();
        let images: Arc<[Arc<str>]> = [
            Arc::from("data:image/png;base64,AAAA"),
            Arc::from("data:image/png;base64,BBBB"),
        ]
        .into();
        state.committed[0].content = "".into();
        state.committed[0].images = Arc::clone(&images);

        let answer = state.transcript.messages[1].id;
        state.message_action(MessageAction::Branch(answer));
        assert!(matches!(
            commands.try_recv(),
            Ok(Command::RestoreChat(history))
                if history.len() == 2 && Arc::ptr_eq(&history[0].images, &images)
        ));
        assert!(commands.try_recv().is_err());

        let prompt = &state.transcript.messages[0];
        assert!(prompt.body.is_empty());
        assert!(matches!(
            prompt.attachments.as_slice(),
            [Attachment::CommittedImages { images: shown }] if Arc::ptr_eq(shown, &images)
        ));
        assert_eq!(prompt.committed_index(&state.committed), Some(0));
        let prompt_id = prompt.id;
        state.message_action(MessageAction::Branch(prompt_id));
        assert!(state.input.is_empty());
        assert!(matches!(
            state.draft_attachments.as_slice(),
            [Attachment::CommittedImages { images: draft }] if Arc::ptr_eq(draft, &images)
        ));
        assert!(
            matches!(commands.try_recv(), Ok(Command::RestoreChat(history)) if history.is_empty())
        );
        assert!(commands.try_recv().is_err());
    }

    #[test]
    fn iteration_continue_preserves_draft_and_only_targets_the_last_committed_answer() {
        let (mut state, commands) = fixture();
        state.place_composer_cursor(7);
        let cursor = (state.composer_cursor, state.pending_cursor);
        let earlier = state.transcript.messages[1].id;
        let last = state.transcript.messages[3].id;
        state.message_action(MessageAction::Continue(earlier));
        assert!(commands.try_recv().is_err());
        state.message_action(MessageAction::Continue(last));
        assert!(
            matches!(commands.try_recv(), Ok(Command::Send { text, .. }) if text == CONTINUE_PROMPT)
        );
        assert_eq!(state.input, "Unsent source draft 🌱");
        assert_eq!((state.composer_cursor, state.pending_cursor), cursor);
        assert_eq!(state.committed.len(), 4);
        assert_eq!(state.transcript.messages[4].body.as_str(), CONTINUE_PROMPT);
    }

    #[test]
    fn iteration_respects_busy_request_ownership() {
        let (mut state, commands) = fixture();
        let answer = state.transcript.messages[3].id;
        state.model = ModelLifecycle::Generating;
        state.request_conversation = Some(state.active_conversation);
        let owner = state.active_conversation;
        state.message_action(MessageAction::Regenerate(answer));
        state.message_action(MessageAction::Continue(answer));
        assert!(commands.try_recv().is_err());
        state.message_action(MessageAction::Branch(answer));
        assert_eq!(state.request_conversation, Some(owner));
        assert_ne!(state.active_conversation, owner);
        assert!(state.restore_history);
        assert!(commands.try_recv().is_err());
    }

    #[test]
    fn conversation_history_iteration_has_no_count_cap_and_reveals_new_branches()
    -> std::io::Result<()> {
        for action in 0..3 {
            let (mut state, commands) = fixture();
            let source = state.active_conversation;
            for _ in 1..32 {
                state.new_chat();
            }
            state.switch_conversation(source);
            while commands.try_recv().is_ok() {}
            state.conversation_search.text = "An unrelated search".into();
            let answer = state.transcript.messages[3].id;
            let prompt = state.transcript.messages[2].id;
            match action {
                0 => state.message_action(MessageAction::Branch(answer)),
                1 => state.message_action(MessageAction::Regenerate(answer)),
                _ => {
                    state.message_action(MessageAction::Edit(prompt));
                    let mut edit = state.edit_message.take().ok_or_else(|| {
                        std::io::Error::other("Edit must remain available after the former limit.")
                    })?;
                    edit.text = "A revised question".into();
                    state.resend_edited_message(edit);
                }
            }
            assert_eq!(state.conversations.len(), 33);
            assert_ne!(state.active_conversation, source);
            assert_eq!(state.conversation_search.text, "");
            let original = state
                .conversations
                .iter()
                .find(|item| item.id == source)
                .and_then(|item| item.saved.as_ref());
            assert_eq!(
                original.map(|saved| saved.input.as_str()),
                Some("Unsent source draft 🌱")
            );
        }
        Ok(())
    }

    #[test]
    fn interruption_continue_and_branch_use_partial_reply_and_preserve_draft() -> std::io::Result<()>
    {
        let (mut state, commands) = fixture();
        state.input = "Interrupted prompt".into();
        state.submit();
        assert!(matches!(commands.try_recv(), Ok(Command::Send { .. })));
        state.model_event(client::Event::Text("Partial answer".into()));
        state.input = "New draft".into();
        state.model_event(client::Event::Stopping("Interrupted prompt".into()));
        let answer = state
            .transcript
            .messages
            .last()
            .ok_or_else(|| std::io::Error::other("partial answer missing"))?
            .id;
        assert!(
            state
                .committed
                .last()
                .is_some_and(|message| message.content.as_ref() == "Partial answer")
        );
        assert!(!state.message_options(answer).continue_response);
        state.model_event(client::Event::Stopped);
        assert_eq!(state.model, ModelLifecycle::Ready);
        assert!(state.message_options(answer).branch);
        assert!(
            matches!(commands.try_recv(), Ok(Command::RestoreChat(history)) if history.last().is_some_and(|message| message.content.as_ref() == "Partial answer"))
        );
        assert!(state.message_options(answer).continue_response);
        state.message_action(MessageAction::Branch(answer));
        assert!(
            matches!(commands.try_recv(), Ok(Command::RestoreChat(history)) if history.last().is_some_and(|message| message.content.as_ref() == "Partial answer"))
        );
        assert_eq!(state.conversations[0].id, state.active_conversation);
        assert!(
            state.conversations[1]
                .saved
                .as_ref()
                .is_some_and(|saved| saved.input == "New draft")
        );
        let branch_answer = state
            .transcript
            .messages
            .last()
            .ok_or_else(|| std::io::Error::other("branch answer missing"))?
            .id;
        state.message_action(MessageAction::Continue(branch_answer));
        assert!(
            matches!(commands.try_recv(), Ok(Command::Send { text, .. }) if text == CONTINUE_PROMPT)
        );
        assert!(
            state
                .committed
                .last()
                .is_some_and(|message| message.content.as_ref() == "Partial answer")
        );
        Ok(())
    }

    #[test]
    fn token_limit_marks_only_truncated_replies_and_preserves_marks_across_branches()
    -> std::io::Result<()> {
        let entry = |role, content: &str| client::Message {
            role,
            content: content.into(),
            images: std::sync::Arc::default(),
            reasoning_content: None,
        };
        let (mut state, commands) = fixture();
        state.input = "Long explanation".into();
        state.submit();
        assert!(matches!(commands.try_recv(), Ok(Command::Send { .. })));
        state.model_event(client::Event::Text("Truncated part one".into()));
        let mut committed = state.committed.clone();
        committed.push(entry("user", "Long explanation"));
        committed.push(entry("assistant", "Truncated part one"));
        state.model_event(client::Event::Committed(committed));
        state.model_event(client::Event::Complete(client::Completion::TokenLimit));
        let capped = state
            .transcript
            .messages
            .last()
            .ok_or_else(|| std::io::Error::other("capped answer missing"))?;
        assert!(capped.token_limit);
        assert!(capped.can_continue(&state.committed));
        assert_eq!(capped.retry_prefix(&state.committed), Some(4));
        let capped_id = capped.id;

        state.message_action(MessageAction::Branch(capped_id));
        assert!(matches!(commands.try_recv(), Ok(Command::RestoreChat(_))));
        let branched = state
            .transcript
            .messages
            .last()
            .ok_or_else(|| std::io::Error::other("branched capped answer missing"))?;
        assert!(branched.token_limit);
        assert!(branched.can_continue(&state.committed));

        // Extra-effort Review hitting TokenLimit while retaining a complete draft
        // must not mark the retained draft as truncated.
        state.extra_effort = true;
        state.input = "Careful answer".into();
        state.submit();
        assert!(matches!(commands.try_recv(), Ok(Command::Send { .. })));
        state.model_event(client::Event::Draft("Complete draft".into()));
        let mut answer = entry("assistant", "Complete draft");
        answer.reasoning_content = Some("Original draft reasoning".into());
        state.model_event(client::Event::Stage("Review exceeded capacity"));
        state.model_event(client::Event::RetainedAnswer(answer.clone()));
        let mut retained = state.committed.clone();
        retained.push(entry("user", "Careful answer"));
        retained.push(answer);
        state.model_event(client::Event::Committed(retained));
        state.model_event(client::Event::Complete(client::Completion::TokenLimit));
        let final_answer = state
            .transcript
            .messages
            .last()
            .ok_or_else(|| std::io::Error::other("retained draft missing"))?;
        assert!(!final_answer.token_limit);
        assert!(!final_answer.can_continue(&state.committed));
        assert_eq!(final_answer.reasoning(), "Original draft reasoning");
        assert_eq!(
            final_answer.committed_index(&state.committed),
            state.committed.len().checked_sub(1)
        );
        assert!(!state.warning);
        Ok(())
    }

    #[test]
    fn worker_continuing_events_keep_single_card_and_token_limit_settles_quietly()
    -> std::io::Result<()> {
        let entry = |role, content: &str| client::Message {
            role,
            content: content.into(),
            images: std::sync::Arc::default(),
            reasoning_content: None,
        };
        let (mut state, commands) = fixture();
        state.context_tokens = Some(131_072);
        state.extra_effort = false;
        state.input = "Long walkthrough".into();
        state.submit();
        assert!(matches!(
            commands.try_recv(),
            Ok(Command::Send {
                auto_continue: true,
                ..
            })
        ));

        state.input = "Keep my next draft 🌱".into();
        state.place_composer_cursor(6);
        let cursor = (state.composer_cursor, state.pending_cursor);

        let before_count = state.transcript.messages.len();
        state.model_event(client::Event::Text("Part one.".into()));
        state.model_event(client::Event::Continuing(2));
        assert_eq!(state.model, ModelLifecycle::Generating);
        assert_eq!(state.status, "Continuing response (part 2)…");
        state.stage = Some("Extra effort: Drafting (2/3)");
        state.model_event(client::Event::Continuing(3));
        assert_eq!(
            state.status,
            "Extra effort: Drafting (2/3) — continuing (part 3)…"
        );
        state.stage = None;
        assert!(!state.warning);
        assert!(state.active_alerts().is_empty());
        state.model_event(client::Event::Text(" Part two.".into()));
        assert_eq!(state.transcript.messages.len(), before_count);
        assert_eq!(state.last_answer, "Part one. Part two.");
        assert_eq!(state.input, "Keep my next draft 🌱");
        assert_eq!((state.composer_cursor, state.pending_cursor), cursor);
        assert!(commands.try_recv().is_err());

        let mut committed = state.committed.clone();
        committed.push(entry("user", "Long walkthrough"));
        committed.push(entry("assistant", "Part one. Part two."));
        state.model_event(client::Event::Committed(committed));
        state.model_event(client::Event::Complete(client::Completion::TokenLimit));

        assert_eq!(state.model, ModelLifecycle::Ready);
        assert!(!state.warning);
        assert!(state.active_alerts().is_empty());
        assert!(commands.try_recv().is_err());
        let capped = state
            .transcript
            .messages
            .last()
            .ok_or_else(|| std::io::Error::other("capped answer missing"))?;
        assert_eq!(capped.body.as_str(), "Part one. Part two.");
        assert!(capped.token_limit);
        assert!(capped.can_continue(&state.committed));
        assert_eq!(state.input, "Keep my next draft 🌱");
        Ok(())
    }

    #[test]
    fn stopping_mid_continuation_adopts_single_stitched_partial_answer() -> std::io::Result<()> {
        let (mut state, commands) = fixture();
        state.context_tokens = Some(32_768);
        state.extra_effort = false;
        state.input = "Another long guide".into();
        state.submit();
        assert!(matches!(commands.try_recv(), Ok(Command::Send { .. })));
        assert!(state.input.is_empty());

        state.model_event(client::Event::Text("First section.".into()));
        state.model_event(client::Event::Continuing(2));
        state.model_event(client::Event::Text(" Second section.".into()));
        state.stop_generation();
        assert!(matches!(commands.try_recv(), Ok(Command::Stop)));
        state.model_event(client::Event::Stopping("Another long guide".into()));
        state.model_event(client::Event::Stopped);

        assert_eq!(state.model, ModelLifecycle::Ready);
        assert!(!state.warning);
        assert!(state.input.is_empty());
        let stopped_last = state
            .transcript
            .messages
            .last()
            .ok_or_else(|| std::io::Error::other("stitched partial answer missing"))?;
        assert_eq!(stopped_last.body.as_str(), "First section. Second section.");
        assert!(stopped_last.interrupted);
        assert!(stopped_last.can_continue(&state.committed));
        Ok(())
    }

    #[test]
    fn background_worker_continuation_routes_to_owner_and_defers_selected_history_restore() {
        let (mut state, commands) = fixture();
        state.context_tokens = Some(65_536);
        state.extra_effort = false;
        let owner = state.active_conversation;
        state.input = "Background walkthrough".into();
        state.submit();
        assert!(matches!(commands.try_recv(), Ok(Command::Send { .. })));
        state.input = "Owner draft".into();

        state.new_chat();
        let selected = state.active_conversation;
        state.input = "Selected draft 🌱".into();
        assert!(state.restore_history);

        state.model_event(client::Event::Text("Background part one.".into()));
        state.model_event(client::Event::Continuing(2));
        state.model_event(client::Event::Text(" Background part two.".into()));

        assert_eq!(state.active_conversation, selected);
        assert_eq!(state.request_conversation, Some(owner));
        assert_eq!(state.model, ModelLifecycle::Generating);
        assert!(state.restore_history);
        assert!(!state.warning);
        assert_eq!(state.input, "Selected draft 🌱");
        assert!(commands.try_recv().is_err());

        let mut owner_history = state
            .conversations
            .iter()
            .find(|conversation| conversation.id == owner)
            .and_then(|conversation| conversation.saved.as_ref())
            .map(|saved| saved.committed.clone())
            .unwrap_or_default();
        owner_history.push(client::Message {
            role: "user",
            content: "Background walkthrough".into(),
            images: std::sync::Arc::default(),
            reasoning_content: None,
        });
        owner_history.push(client::Message {
            role: "assistant",
            content: "Background part one. Background part two.".into(),
            images: std::sync::Arc::default(),
            reasoning_content: None,
        });
        state.model_event(client::Event::Committed(owner_history));
        state.model_event(client::Event::Complete(client::Completion::Finished));

        assert_eq!(state.model, ModelLifecycle::Ready);
        assert!(!state.restore_history);
        assert!(
            matches!(commands.try_recv(), Ok(Command::RestoreChat(history)) if history.is_empty())
        );
        assert!(commands.try_recv().is_err());
        state.switch_conversation(owner);
        assert_eq!(state.input, "Owner draft");
        assert_eq!(state.committed.len(), 6);
        assert_eq!(
            state.last_answer,
            "Background part one. Background part two."
        );
    }

    #[test]
    fn continuation_actions_stages_failures_retained_draft_and_reasoning_bind()
    -> std::io::Result<()> {
        let entry = |role, content: &str, reasoning: Option<&str>| client::Message {
            role,
            content: content.into(),
            images: std::sync::Arc::default(),
            reasoning_content: reasoning.map(Into::into),
        };

        // 1. submit(), Continue, Retry, Regenerate, Edit, and Branch forward/preserve auto_continue = false
        let (mut state, commands) = fixture();
        state.context_tokens = Some(65_536);
        state.extra_effort = false;
        state.auto_continue = false;
        state.input = "First turn".into();
        state.submit();
        assert!(matches!(
            commands.try_recv(),
            Ok(Command::Send {
                auto_continue: false,
                ..
            })
        ));
        state.model_event(client::Event::Reasoning("Thought".into()));
        state.model_event(client::Event::Text("Alpha".into()));
        state.model_event(client::Event::Continuing(2));
        assert_eq!(state.status, "Continuing response (part 2)…");
        assert!(!state.awaiting_first_token);
        state.model_event(client::Event::Text(" Beta".into()));
        assert_eq!(state.status, "Writing…");
        let mut hist = state.committed.clone();
        hist.push(entry("user", "First turn", None));
        hist.push(entry("assistant", "Alpha Beta", Some("Thought")));
        state.model_event(client::Event::Committed(hist));
        state.model_event(client::Event::Complete(client::Completion::TokenLimit));

        let last_assistant = state
            .transcript
            .messages
            .last()
            .ok_or_else(|| std::io::Error::other("missing last assistant"))?
            .id;
        let last_prompt = state
            .transcript
            .messages
            .iter()
            .rev()
            .find(|m| m.role == crate::window::Role::User)
            .ok_or_else(|| std::io::Error::other("missing last prompt"))?
            .id;
        assert!(
            state
                .transcript
                .committed_index(last_assistant, &state.committed)
                .is_some()
        );

        state.message_action(MessageAction::Continue(last_assistant));
        assert!(matches!(
            commands.try_recv(),
            Ok(Command::Send {
                auto_continue: false,
                ..
            })
        ));
        state.model_event(client::Event::Stopping("Continue".into()));
        state.model_event(client::Event::Stopped);

        state.message_action(MessageAction::Regenerate(last_assistant));
        assert!(matches!(commands.try_recv(), Ok(Command::RestoreChat(_))));
        assert!(matches!(
            commands.try_recv(),
            Ok(Command::Send {
                auto_continue: false,
                ..
            })
        ));
        assert!(!state.auto_continue);
        state.model_event(client::Event::Stopping("First turn".into()));
        state.model_event(client::Event::Stopped);

        let cur_prompt = state
            .transcript
            .messages
            .iter()
            .rev()
            .find(|m| m.role == crate::window::Role::User)
            .ok_or_else(|| std::io::Error::other("missing prompt"))?
            .id;
        state.message_action(MessageAction::Edit(cur_prompt));
        if let Some(mut edit) = state.edit_message.take() {
            edit.text = "Edited turn".into();
            state.resend_edited_message(edit);
        }
        assert!(matches!(commands.try_recv(), Ok(Command::RestoreChat(_))));
        assert!(matches!(
            commands.try_recv(),
            Ok(Command::Send {
                auto_continue: false,
                ..
            })
        ));
        let edited_prompt = state
            .transcript
            .messages
            .iter()
            .rev()
            .find(|m| m.role == crate::window::Role::User)
            .ok_or_else(|| std::io::Error::other("missing edited prompt"))?
            .id;

        // Retry with Retryable state
        state.model_event(client::Event::Rejected {
            message: "Needs retry".into(),
            text: "Edited turn".into(),
            retry_required: true,
        });
        state.model_event(client::Event::Retryable("Select Retry model.".into()));
        state.message_action(MessageAction::Retry(edited_prompt));
        assert!(matches!(commands.try_recv(), Ok(Command::Retry)));
        state.model_event(client::Event::Starting);
        state.model_event(client::Event::Ready);
        state.message_action(MessageAction::Retry(edited_prompt));
        assert!(matches!(
            commands.try_recv(),
            Ok(Command::Send {
                auto_continue: false,
                ..
            })
        ));
        state.model_event(client::Event::Stopping("Edited turn".into()));
        state.model_event(client::Event::Stopped);
        let _ = last_prompt;

        // 2. Stage + Continuing + Text status transitions & stale Continuing ignored when Ready/Stopping
        let (mut st, cmds2) = fixture();
        st.context_tokens = Some(65_536);
        st.extra_effort = true;
        st.input = "Extra effort task".into();
        st.submit();
        assert!(matches!(cmds2.try_recv(), Ok(Command::Send { .. })));
        st.model_event(client::Event::WorkingStage("Extra effort: Drafting (2/3)"));
        st.model_event(client::Event::Text("D1".into()));
        st.model_event(client::Event::Continuing(2));
        assert_eq!(
            st.status,
            "Extra effort: Drafting (2/3) — continuing (part 2)…"
        );
        st.model_event(client::Event::Text(" D2".into()));
        assert_eq!(st.status, "Extra effort: Drafting (2/3)");
        st.model_event(client::Event::Draft("D1 D2".into()));
        st.model_event(client::Event::Stage("Extra effort: Reviewing (3/3)"));
        st.model_event(client::Event::Text("Partial".into()));
        st.model_event(client::Event::Continuing(2));
        assert_eq!(
            st.status,
            "Extra effort: Reviewing (3/3) — continuing (part 2)…"
        );
        st.model_event(client::Event::Stage(
            "Revision incomplete; complete draft retained",
        ));
        st.model_event(client::Event::RetainedAnswer(entry(
            "assistant",
            "D1 D2",
            None,
        )));
        let mut ee_hist = st.committed.clone();
        ee_hist.push(entry("user", "Extra effort task", None));
        ee_hist.push(entry("assistant", "D1 D2", None));
        st.model_event(client::Event::Committed(ee_hist));
        st.model_event(client::Event::Complete(client::Completion::TokenLimit));
        assert_eq!(
            st.status,
            "Review did not finish. Your complete draft is retained."
        );
        let retained_msg = st
            .transcript
            .messages
            .last()
            .ok_or_else(|| std::io::Error::other("missing retained draft"))?;
        assert!(!retained_msg.token_limit);
        // Stale Continuing(9) in Ready is ignored
        st.model_event(client::Event::Continuing(9));
        assert_eq!(
            st.status,
            "Review did not finish. Your complete draft is retained."
        );

        // 3. Rejected, Failed, and thinking-only Stopping mid-continuation; background swap preserves auto_continue
        let (mut st_err, _c3) = fixture();
        st_err.context_tokens = Some(65_536);
        st_err.auto_continue = false;
        let owner_id = st_err.active_conversation;
        st_err.input = "Mid-cont failure".into();
        st_err.submit();
        st_err.model_event(client::Event::Text("Seg1".into()));
        st_err.model_event(client::Event::Continuing(2));
        st_err.model_event(client::Event::Text(" Seg2".into()));
        st_err.new_chat();
        assert!(st_err.auto_continue);
        st_err.model_event(client::Event::Continuing(3));
        // Active conversation status stays clean while background owner receives Continuing(3)
        assert_ne!(st_err.status, "Continuing response (part 3)…");
        st_err.model_event(client::Event::Rejected {
            message: "Rejected mid-cont".into(),
            text: "Mid-cont failure".into(),
            retry_required: true,
        });
        assert_eq!(st_err.model, ModelLifecycle::AwaitingTeardown);
        st_err.model_event(client::Event::Retryable("Select Retry model.".into()));
        assert_eq!(st_err.model, ModelLifecycle::Retryable);
        st_err.switch_conversation(owner_id);
        assert!(!st_err.auto_continue);
        assert_eq!(st_err.last_answer, "Seg1 Seg2");

        // Thinking-only Stopping mid-continuation restores prompt and leaves no empty response
        let (mut st_think, _c4) = fixture();
        st_think.context_tokens = Some(65_536);
        st_think.input = "Think only".into();
        st_think.submit();
        st_think.model_event(client::Event::Reasoning("Thinking...".into()));
        st_think.model_event(client::Event::Continuing(2));
        st_think.model_event(client::Event::Stopping("Think only".into()));
        st_think.model_event(client::Event::Stopped);
        assert_eq!(st_think.input, "Think only");

        // Failed mid-continuation adopts stitched partial and sets Unavailable
        let (mut st_fail, _c5) = fixture();
        st_fail.context_tokens = Some(65_536);
        st_fail.input = "Fail mid-cont".into();
        st_fail.submit();
        st_fail.model_event(client::Event::Text("Part A".into()));
        st_fail.model_event(client::Event::Continuing(2));
        st_fail.model_event(client::Event::Text(" Part B".into()));
        st_fail.model_event(client::Event::Failed("Connection lost".into()));
        assert_eq!(st_fail.model, ModelLifecycle::Unavailable);
        assert_eq!(
            st_fail.transcript.messages.last().map(|m| m.body.as_str()),
            Some("Part A Part B")
        );
        Ok(())
    }
}
