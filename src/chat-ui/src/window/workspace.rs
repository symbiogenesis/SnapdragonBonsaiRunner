//! Bounded conversation workspace. Locally identified interrupted replies are
//! retained as context without replaying their original requests.
use super::{Command, State, Transcript, client, egui, history_search};
use std::sync::{Arc, OnceLock};

mod dialogs;
mod list;

const fn default_true() -> bool {
    true
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "Independent response choices and transcript status are preserved for each conversation."
)]
pub(super) struct ConversationSnapshot {
    pub(super) transcript: Transcript,
    #[serde(deserialize_with = "super::persistence::deserialize_history")]
    pub(super) committed: Vec<client::Message>,
    #[serde(skip)]
    pub(super) context_history: crate::context::IncrementalHistoryTokens,
    pub(super) input: String,
    #[serde(skip)]
    pub(super) composer_cursor: Option<egui::text::CCursorRange>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) draft_attachments: Vec<crate::attachment_import::Attachment>,
    pub(super) last_answer: String,
    pub(super) retained_draft: String,
    pub(super) answer_complete: bool,
    pub(super) extra_effort: bool,
    #[serde(default = "default_true")]
    pub(super) auto_continue: bool,
    #[serde(default)]
    pub(super) enable_thinking: bool,
    #[serde(default)]
    pub(super) streaming_read_aloud: bool,
    pub(super) output_budget: usize,
    #[serde(default, skip_serializing, rename = "abliteration_scale")]
    pub(super) _legacy_abliteration_scale: Option<serde::de::IgnoredAny>,
    #[serde(default)]
    pub(super) daisyrose_enabled: bool,
    #[serde(default = "client::default_daisyrose_scale")]
    pub(super) daisyrose_scale: f32,
    // In this session a draft may have been parked before broker readiness.
    // Keep recovered preferences authoritative, including legacy opt-outs.
    #[serde(skip, default = "default_true")]
    pub(super) daisyrose_customized: bool,
    #[serde(skip, default = "default_true")]
    pub(super) residual_projection_customized: bool,
    #[serde(default, skip_serializing_if = "WeightEditIdentities::is_empty")]
    pub(super) weight_edit_identities: WeightEditIdentities,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) extra_lora_states: Vec<client::ExtraLoraSlotState>,
    #[serde(default)]
    pub(super) residual_projection_enabled: bool,
    #[serde(default = "client::default_residual_projection_scale")]
    pub(super) residual_projection_scale: f32,
    #[serde(default = "client::default_residual_projection_norm_preserving")]
    pub(super) residual_projection_norm_preserving: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) residual_projection_layer_min: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) residual_projection_layer_max: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) residual_projection_threshold: Option<f32>,
    #[serde(default)]
    pub(super) cognitive: client::CognitiveOptions,
    pub(super) status: String,
    #[serde(skip)]
    pub(super) status_detail: String,
    pub(super) warning: bool,
    #[serde(skip)]
    pub(super) stage: Option<&'static str>,
}

pub(super) type ConversationJsonCache = Arc<OnceLock<Arc<[u8]>>>;

pub(in crate::window) struct DeletedConversation {
    conversation: Conversation,
    original_index: usize,
    created_empty_placeholder: bool,
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Conversation {
    pub(super) id: u64,
    pub(super) title: String,
    pub(super) renamed: bool,
    pub(super) saved: Option<ConversationSnapshot>,
    #[serde(skip)]
    pub(super) search: history_search::MatchCache,
    #[serde(skip)]
    pub(super) cached_json: ConversationJsonCache,
}

impl Conversation {
    pub(super) fn new(id: u64) -> Self {
        Self {
            id,
            title: "New conversation".to_owned(),
            renamed: false,
            saved: None,
            search: history_search::MatchCache::default(),
            cached_json: Arc::default(),
        }
    }

    pub(super) fn invalidate_json_cache(&mut self) {
        // An encoding job may still own the old slot. Reuse the allocation in
        // place when unique, or detach so in-flight work cannot populate stale chat state.
        if let Some(slot) = Arc::get_mut(&mut self.cached_json) {
            slot.take();
        } else {
            self.cached_json = Arc::default();
        }
    }
}

/// Bind per-conversation settings independently. These are preference keys,
/// never the authority for loading or verifying a weight file.
#[derive(Clone, Default, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct WeightEditIdentities {
    #[serde(skip_serializing_if = "Option::is_none")]
    primary: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    steering: Option<String>,
}

impl WeightEditIdentities {
    pub(super) const fn is_empty(&self) -> bool {
        self.primary.is_none() && self.steering.is_none()
    }

    pub(super) fn valid(&self) -> bool {
        self.primary
            .iter()
            .chain(&self.steering)
            .all(|id| id.len() == 64 && client::ExtraAdapterReadiness::valid_fingerprint(id))
    }

    // Only untouched drafts follow defaults on first binding. A temporarily
    // unavailable slot keeps its association, including explicit zero.
    fn needs_defaults(saved: &mut Option<String>, loaded: Option<&str>, untouched: bool) -> bool {
        let Some(loaded) = loaded.filter(|id| id.len() == 64) else {
            return false;
        };
        if saved.as_deref() == Some(loaded) {
            return false;
        }
        let use_defaults = saved.is_some() || untouched;
        *saved = Some(loaded.to_owned());
        use_defaults
    }
}

impl State {
    pub(super) fn bind_weight_edit_settings(&mut self) {
        let draft = self.committed.is_empty() && self.transcript.messages.is_empty();
        if WeightEditIdentities::needs_defaults(
            &mut self.weight_edit_identities.primary,
            self.daisyrose_fingerprint.as_deref(),
            draft && !self.daisyrose_customized,
        ) {
            self.daisyrose_enabled = self.daisyrose_default_enabled();
            self.daisyrose_scale = self.daisyrose_default_scale();
            self.daisyrose_customized = false;
        }
        if WeightEditIdentities::needs_defaults(
            &mut self.weight_edit_identities.steering,
            self.residual_projection.readiness.fingerprint.as_deref(),
            draft && !self.residual_projection.customized,
        ) {
            self.reset_steering_defaults();
        }
    }

    pub(super) const fn daisyrose_default_enabled(&self) -> bool {
        self.daisyrose_available && self.daisyrose_default_scale_tenths > 0
    }

    pub(super) fn daisyrose_default_scale(&self) -> f32 {
        if self.daisyrose_default_enabled() {
            f32::from(self.daisyrose_default_scale_tenths) / 10.0
        } else {
            client::DEFAULT_DAISYROSE_SCALE
        }
    }

    pub(super) const fn effective_daisyrose_scale(&self) -> f32 {
        if self.daisyrose_available && self.daisyrose_enabled {
            self.daisyrose_scale
        } else {
            client::DEFAULT_DAISYROSE_SCALE
        }
    }

    pub(super) fn effective_extra_loras(&self) -> Vec<client::WireLoraEntry> {
        self.extra_adapters
            .iter()
            .map(|adapter| {
                let scale = self
                    .extra_lora_states
                    .iter()
                    .find(|state| state.slot_id == adapter.slot_id && state.enabled)
                    .map_or(0.0, |state| state.scale);
                client::WireLoraEntry {
                    id: adapter.slot_id,
                    scale,
                }
            })
            .collect()
    }

    pub(super) fn restore_extra_adapter_settings(&mut self) {
        if self.extra_adapters.is_empty() {
            return;
        }
        self.extra_lora_states = self
            .extra_adapters
            .iter()
            .map(|adapter| {
                let mut state = adapter.initial_state();
                // Older workspaces recorded only the slot. Bind that preference on first use.
                if let Some(saved) = self
                    .extra_lora_states
                    .iter()
                    .find(|saved| saved.fingerprint.as_deref() == Some(&adapter.fingerprint))
                    .or_else(|| {
                        self.extra_lora_states.iter().find(|saved| {
                            saved.fingerprint.is_none() && saved.slot_id == adapter.slot_id
                        })
                    })
                {
                    state.enabled = saved.enabled;
                    state.scale = saved.scale;
                }
                state
            })
            .collect();
    }

    pub(super) const fn residual_projection_default_enabled(&self) -> bool {
        self.residual_projection.readiness.available
            && self.residual_projection.readiness.default_enabled
    }

    pub(super) fn residual_projection_default_scale(&self) -> f32 {
        if self.residual_projection.readiness.available {
            self.residual_projection.readiness.default_scale()
        } else {
            client::DEFAULT_RESIDUAL_PROJECTION_SCALE
        }
    }

    pub(super) const fn residual_projection_default_norm_preserving(&self) -> bool {
        if self.residual_projection.readiness.available {
            self.residual_projection.readiness.default_norm_preserving
        } else {
            client::DEFAULT_RESIDUAL_PROJECTION_NORM_PRESERVING
        }
    }

    pub(super) fn effective_residual_projection(&self) -> client::ResidualProjectionRequest {
        if !self.residual_projection.readiness.available || !self.residual_projection.enabled {
            return client::ResidualProjectionRequest {
                scale: 0.0,
                norm_preserving: self.residual_projection.norm_preserving,
                layer_min: None,
                layer_max: None,
                threshold: None,
            };
        }
        let (layer_min, layer_max) = if client::valid_residual_projection_layer_band(
            self.residual_projection.layer_min,
            self.residual_projection.layer_max,
        ) {
            (
                self.residual_projection.layer_min,
                self.residual_projection.layer_max,
            )
        } else {
            (None, None)
        };
        let threshold = if self.residual_projection.readiness.threshold_supported
            && !self.residual_projection.readiness.is_v2
        {
            self.residual_projection
                .threshold
                .filter(|&t| client::valid_residual_projection_threshold(t))
        } else {
            None
        };
        client::ResidualProjectionRequest {
            scale: self.residual_projection.scale,
            norm_preserving: self.residual_projection.norm_preserving,
            layer_min,
            layer_max,
            threshold,
        }
    }

    pub(super) fn update_worker_conversation(&mut self, command: Command) {
        // Startup and generation consume history commands without applying them.
        // Coalesce navigation until the worker can accept the selected history.
        self.restore_history = true;
        if self.preview || self.model != super::ModelLifecycle::Ready {
            return;
        }
        if self.commands.send(command).is_ok() {
            self.restore_history = false;
        } else {
            // A lost worker must not prevent local conversation management.
            self.fail("The model worker stopped. Close and restart the app.");
        }
    }

    pub(super) fn sync_conversation_find(&mut self) {
        let query = self.conversation_search.text.trim();
        self.transcript.sync_find_query(query);
        if query.is_empty() {
            for conversation in &mut self.conversations {
                if let Some(saved) = conversation.saved.as_mut() {
                    saved.transcript.close_find();
                }
            }
        }
    }

    pub(super) fn clear_conversation_search(&mut self) {
        self.conversation_search.clear();
        self.sync_conversation_find();
    }

    pub(super) fn take_conversation(&mut self) -> ConversationSnapshot {
        self.input_revision = self.input_revision.wrapping_add(1);
        self.draft_attachments_revision = self.draft_attachments_revision.wrapping_add(1);
        ConversationSnapshot {
            transcript: std::mem::take(&mut self.transcript),
            committed: std::mem::take(&mut self.committed),
            context_history: std::mem::take(&mut self.context_history),
            input: std::mem::take(&mut self.input),
            composer_cursor: self.composer_cursor,
            draft_attachments: std::mem::take(&mut self.draft_attachments),
            last_answer: std::mem::take(&mut self.last_answer),
            retained_draft: std::mem::take(&mut self.retained_draft),
            answer_complete: self.answer_complete,
            extra_effort: self.extra_effort,
            auto_continue: self.auto_continue,
            enable_thinking: self.enable_thinking,
            streaming_read_aloud: self.streaming_read_aloud,
            output_budget: self.output_budget,
            _legacy_abliteration_scale: None,
            daisyrose_enabled: self.daisyrose_enabled,
            daisyrose_scale: self.daisyrose_scale,
            daisyrose_customized: self.daisyrose_customized,
            residual_projection_customized: self.residual_projection.customized,
            weight_edit_identities: self.weight_edit_identities.clone(),
            extra_lora_states: self.extra_lora_states.clone(),
            residual_projection_enabled: self.residual_projection.enabled,
            residual_projection_scale: self.residual_projection.scale,
            residual_projection_norm_preserving: self.residual_projection.norm_preserving,
            residual_projection_layer_min: self.residual_projection.layer_min,
            residual_projection_layer_max: self.residual_projection.layer_max,
            residual_projection_threshold: self.residual_projection.threshold,
            cognitive: self.cognitive,
            status: if self.model.is_ready() {
                self.status.clone()
            } else {
                "Ready when you are.".to_owned()
            },
            warning: self.model.is_ready() && self.warning,
            status_detail: if self.model.is_ready() {
                self.status_detail.clone()
            } else {
                String::new()
            },
            stage: self.stage,
        }
    }

    pub(super) fn save_conversation(&mut self) {
        let snapshot = self.take_conversation();
        if let Some(conversation) = self
            .conversations
            .iter_mut()
            .find(|conversation| conversation.id == self.active_conversation)
        {
            conversation.saved = Some(snapshot);
            conversation.invalidate_json_cache();
        }
    }

    pub(super) fn clear_conversation(&mut self) {
        self.wheel_scroll.cancel();
        self.transcript.clear();
        self.committed.clear();
        self.context_history.clear();
        self.input.clear();
        self.input_revision = self.input_revision.wrapping_add(1);
        self.set_draft_attachments(Vec::new());
        self.attachment_notice = None;
        super::clear_and_shrink_buffer(&mut self.last_answer);
        super::clear_and_shrink_buffer(&mut self.retained_draft);
        self.stage = None;
        self.answer_complete = false;
        self.streaming_svg_filter.reset();
        self.lightbox = None;
        self.extra_effort = false;
        self.auto_continue = true;
        self.enable_thinking = false;
        self.streaming_read_aloud = false;
        self.output_budget = super::DEFAULT_OUTPUT_BUDGET;
        self.restore_weight_edit_defaults();
        self.cognitive = client::CognitiveOptions::default();
        self.place_composer_cursor(0);
        self.focus_composer = true;
    }

    pub(super) fn reset_response_settings(&mut self) {
        self.extra_effort = false;
        self.auto_continue = true;
        self.enable_thinking = false;
        self.output_budget = super::DEFAULT_OUTPUT_BUDGET;
        self.restore_weight_edit_defaults();
        self.cognitive = client::CognitiveOptions::default();
        self.recovery_dirty = true;
    }

    pub(super) fn reset_saved_conversation_response_settings(&mut self) {
        let daisyrose_enabled = self.daisyrose_default_enabled();
        let daisyrose_scale = self.daisyrose_default_scale();
        let weight_edit_identities = self.weight_edit_identities.clone();
        let extra_lora_states: Vec<client::ExtraLoraSlotState> = self
            .extra_adapters
            .iter()
            .map(client::ExtraAdapterReadiness::initial_state)
            .collect();
        let residual_enabled = self.residual_projection_default_enabled();
        let residual_scale = self.residual_projection_default_scale();
        let residual_norm_preserving = self.residual_projection_default_norm_preserving();
        for conversation in &mut self.conversations {
            let Some(snapshot) = &mut conversation.saved else {
                continue;
            };
            snapshot.extra_effort = false;
            snapshot.auto_continue = true;
            snapshot.enable_thinking = false;
            snapshot.streaming_read_aloud = false;
            snapshot.output_budget = super::DEFAULT_OUTPUT_BUDGET;
            snapshot.daisyrose_enabled = daisyrose_enabled;
            snapshot.daisyrose_scale = daisyrose_scale;
            snapshot.daisyrose_customized = false;
            snapshot.weight_edit_identities = weight_edit_identities.clone();
            snapshot.extra_lora_states = extra_lora_states.clone();
            snapshot.residual_projection_enabled = residual_enabled;
            snapshot.residual_projection_scale = residual_scale;
            snapshot.residual_projection_norm_preserving = residual_norm_preserving;
            snapshot.residual_projection_layer_min = None;
            snapshot.residual_projection_layer_max = None;
            snapshot.residual_projection_threshold = None;
            snapshot.residual_projection_customized = false;
            snapshot.cognitive = client::CognitiveOptions::default();
            conversation.invalidate_json_cache();
        }
    }

    pub(super) fn restore_weight_edit_defaults(&mut self) {
        self.weight_edit_identities = WeightEditIdentities::default();
        self.bind_weight_edit_settings();
        self.daisyrose_enabled = self.daisyrose_default_enabled();
        self.daisyrose_scale = self.daisyrose_default_scale();
        self.daisyrose_customized = false;
        self.extra_lora_states = self
            .extra_adapters
            .iter()
            .map(client::ExtraAdapterReadiness::initial_state)
            .collect();
        self.reset_steering_defaults();
    }

    fn reset_steering_defaults(&mut self) {
        self.residual_projection.enabled = self.residual_projection_default_enabled();
        self.residual_projection.scale = self.residual_projection_default_scale();
        self.residual_projection.norm_preserving =
            self.residual_projection_default_norm_preserving();
        self.residual_projection.layer_min = None;
        self.residual_projection.layer_max = None;
        self.residual_projection.threshold = None;
        self.residual_projection.customized = false;
    }

    pub(super) fn bypass_weight_edits(&mut self) {
        if self.daisyrose_available {
            self.daisyrose_enabled = false;
            self.daisyrose_customized = true;
        }
        if !self.extra_adapters.is_empty() {
            for slot in &mut self.extra_lora_states {
                slot.enabled = false;
            }
        }
        if self.residual_projection.readiness.available {
            self.residual_projection.enabled = false;
            self.residual_projection.customized = true;
        }
    }

    pub(super) fn load_conversation(&mut self, snapshot: ConversationSnapshot) {
        self.wheel_scroll.cancel();
        self.transcript = snapshot.transcript;
        self.committed = snapshot.committed;
        self.context_history = snapshot.context_history;
        self.input = snapshot.input;
        self.input_revision = self.input_revision.wrapping_add(1);
        self.set_draft_attachments(snapshot.draft_attachments);
        self.attachment_notice = None;
        self.last_answer = snapshot.last_answer;
        self.retained_draft = snapshot.retained_draft;
        self.answer_complete = snapshot.answer_complete;
        self.extra_effort = snapshot.extra_effort;
        self.auto_continue = snapshot.auto_continue;
        self.enable_thinking = snapshot.enable_thinking;
        self.streaming_read_aloud = snapshot.streaming_read_aloud;
        self.output_budget = snapshot.output_budget;
        self.daisyrose_enabled = snapshot.daisyrose_enabled;
        self.weight_edit_identities = snapshot.weight_edit_identities;
        self.daisyrose_scale = snapshot.daisyrose_scale;
        self.daisyrose_customized = snapshot.daisyrose_customized;
        self.extra_lora_states = snapshot.extra_lora_states;
        self.restore_extra_adapter_settings();
        self.residual_projection.enabled = snapshot.residual_projection_enabled;
        self.residual_projection.scale = snapshot.residual_projection_scale;
        self.residual_projection.norm_preserving = snapshot.residual_projection_norm_preserving;
        self.residual_projection.layer_min = snapshot.residual_projection_layer_min;
        self.residual_projection.layer_max = snapshot.residual_projection_layer_max;
        self.residual_projection.threshold = snapshot.residual_projection_threshold;
        self.residual_projection.customized = snapshot.residual_projection_customized;
        self.bind_weight_edit_settings();
        self.cognitive = snapshot.cognitive;
        // Loading/failure status belongs to the model, not a saved transcript.
        if self.model.is_ready() {
            self.status = snapshot.status;
            self.status_detail = snapshot.status_detail;
            self.warning = snapshot.warning;
            if self.warning {
                self.alerts
                    .clear_dismissed(super::error_ui::AlertKind::Model);
            }
        }
        self.stage = snapshot.stage;
        if let Some(cursor) = snapshot.composer_cursor {
            self.composer_cursor = Some(cursor);
            self.pending_cursor = Some(cursor);
        } else {
            self.place_composer_cursor(self.input.chars().count());
        }
        self.focus_composer = true;
    }

    pub(super) fn active_or_routed_conversation(&self) -> u64 {
        self.routed_conversation.unwrap_or(self.active_conversation)
    }

    pub(super) fn touch_conversation(&mut self, id: u64) {
        if self
            .conversations
            .first()
            .is_some_and(|value| value.id == id)
        {
            self.recovery_dirty = true;
            return;
        }
        if let Some(index) = self
            .conversations
            .iter()
            .position(|conversation| conversation.id == id)
        {
            self.conversations[..=index].rotate_right(1);
            self.recovery_dirty = true;
        }
    }

    // Event routing and background queue dispatch swap only conversation content.
    // The actual selection, Find state in its transcript, and live composer
    // cursor/focus stay with the user.
    pub(super) fn with_conversation(&mut self, target: u64, action: impl FnOnce(&mut Self)) {
        if self.routed_conversation.is_some() || target == self.active_conversation {
            action(self);
            return;
        }
        let Some(mut saved) = self
            .conversations
            .iter_mut()
            .find(|value| value.id == target)
            .and_then(|value| value.saved.take())
        else {
            return;
        };
        let cursor = (self.pending_cursor.take(), self.focus_composer);
        let draft_revisions = (self.input_revision, self.draft_attachments_revision);
        self.swap_conversation(&mut saved);
        let previous = (
            self.model,
            self.status.clone(),
            self.warning,
            self.status_detail.clone(),
        );
        self.routed_conversation = Some(target);
        action(self);
        self.routed_conversation = None;
        // Late rejections, completion races and failed background dispatches can
        // update a hidden transcript without losing global stop/restart/error status.
        let changed = previous.0 != self.model
            || previous.1 != self.status
            || previous.2 != self.warning
            || previous.3 != self.status_detail;
        let global_status = (!self.model.is_ready() && changed).then(|| {
            (
                self.status.clone(),
                self.warning,
                self.status_detail.clone(),
            )
        });
        self.swap_conversation(&mut saved);
        if let Some(conversation) = self
            .conversations
            .iter_mut()
            .find(|value| value.id == target)
        {
            conversation.saved = Some(saved);
            conversation.invalidate_json_cache();
        }
        (self.pending_cursor, self.focus_composer) = cursor;
        (self.input_revision, self.draft_attachments_revision) = draft_revisions;
        if let Some((status, warning, detail)) = global_status {
            self.status = status;
            self.status_detail = detail;
            self.warning = warning;
        }
    }

    pub(super) fn with_request_conversation(&mut self, action: impl FnOnce(&mut Self)) {
        if self.routed_conversation.is_some() {
            action(self);
            return;
        }
        let Some(owner) = self
            .request_conversation
            .filter(|id| *id != self.active_conversation)
        else {
            action(self);
            return;
        };
        match self.conversations.iter().find(|value| value.id == owner) {
            Some(value) if value.saved.is_some() => self.with_conversation(owner, action),
            Some(_) => {}
            None => action(self),
        }
    }

    const fn swap_conversation(&mut self, saved: &mut ConversationSnapshot) {
        std::mem::swap(&mut self.transcript, &mut saved.transcript);
        std::mem::swap(&mut self.committed, &mut saved.committed);
        std::mem::swap(&mut self.context_history, &mut saved.context_history);
        std::mem::swap(&mut self.input, &mut saved.input);
        std::mem::swap(&mut self.composer_cursor, &mut saved.composer_cursor);
        self.input_revision = self.input_revision.wrapping_add(1);
        std::mem::swap(&mut self.draft_attachments, &mut saved.draft_attachments);
        self.draft_attachments_revision = self.draft_attachments_revision.wrapping_add(1);
        std::mem::swap(&mut self.last_answer, &mut saved.last_answer);
        std::mem::swap(&mut self.retained_draft, &mut saved.retained_draft);
        std::mem::swap(&mut self.answer_complete, &mut saved.answer_complete);
        std::mem::swap(&mut self.extra_effort, &mut saved.extra_effort);
        std::mem::swap(&mut self.auto_continue, &mut saved.auto_continue);
        std::mem::swap(&mut self.enable_thinking, &mut saved.enable_thinking);
        std::mem::swap(
            &mut self.streaming_read_aloud,
            &mut saved.streaming_read_aloud,
        );
        std::mem::swap(&mut self.output_budget, &mut saved.output_budget);
        std::mem::swap(&mut self.daisyrose_enabled, &mut saved.daisyrose_enabled);
        std::mem::swap(&mut self.daisyrose_scale, &mut saved.daisyrose_scale);
        std::mem::swap(
            &mut self.daisyrose_customized,
            &mut saved.daisyrose_customized,
        );
        std::mem::swap(
            &mut self.residual_projection.customized,
            &mut saved.residual_projection_customized,
        );
        std::mem::swap(
            &mut self.weight_edit_identities,
            &mut saved.weight_edit_identities,
        );
        std::mem::swap(&mut self.extra_lora_states, &mut saved.extra_lora_states);
        std::mem::swap(
            &mut self.residual_projection.enabled,
            &mut saved.residual_projection_enabled,
        );
        std::mem::swap(
            &mut self.residual_projection.scale,
            &mut saved.residual_projection_scale,
        );
        std::mem::swap(
            &mut self.residual_projection.norm_preserving,
            &mut saved.residual_projection_norm_preserving,
        );
        std::mem::swap(
            &mut self.residual_projection.layer_min,
            &mut saved.residual_projection_layer_min,
        );
        std::mem::swap(
            &mut self.residual_projection.layer_max,
            &mut saved.residual_projection_layer_max,
        );
        std::mem::swap(
            &mut self.residual_projection.threshold,
            &mut saved.residual_projection_threshold,
        );
        std::mem::swap(&mut self.cognitive, &mut saved.cognitive);
        std::mem::swap(&mut self.status, &mut saved.status);
        std::mem::swap(&mut self.status_detail, &mut saved.status_detail);
        std::mem::swap(&mut self.warning, &mut saved.warning);
        std::mem::swap(&mut self.stage, &mut saved.stage);
    }

    pub(super) fn restore_selected_history(&mut self) {
        if self.restore_history && self.model == super::ModelLifecycle::Ready {
            self.update_worker_conversation(Command::RestoreChat(self.committed.clone()));
        }
    }

    pub(super) fn background_generation_title(&self) -> Option<&str> {
        let owner = self
            .request_conversation
            .filter(|_| self.model.is_generating())
            .filter(|&owner| owner != self.active_conversation)?;
        self.conversations
            .iter()
            .find(|value| value.id == owner)
            .map(|conversation| conversation.title.as_str())
    }

    pub(super) fn active_conversation_busy(&self) -> bool {
        self.model.is_generating() && self.background_generation_title().is_none()
    }

    pub(super) fn generation_status(&self) -> String {
        if let Some(title) = self.background_generation_title() {
            return format!("Responding in ‘{title}’. You can queue messages here while you wait.");
        }
        format!(
            "{} You can queue your next message while you wait.",
            self.status
        )
    }

    fn can_remove_conversation(&self, id: u64) -> bool {
        self.model.workspace_available()
            && !(self.model.is_generating() && self.request_conversation == Some(id))
    }

    pub(super) fn switch_conversation(&mut self, id: u64) {
        if !self.model.workspace_available() || id == self.active_conversation {
            return;
        }
        let Some(index) = self
            .conversations
            .iter()
            .position(|conversation| conversation.id == id)
        else {
            return;
        };
        let Some(saved) = self.conversations[index].saved.as_ref() else {
            return;
        };
        self.update_worker_conversation(Command::RestoreChat(saved.committed.clone()));
        self.stop_speech();
        self.cancel_attachment_import();
        self.save_conversation();
        self.conversation_notice = None;
        if let Some(snapshot) = self.conversations[index].saved.take() {
            self.conversations[index].invalidate_json_cache();
            self.active_conversation = id;
            self.load_conversation(snapshot);
            self.recovery_dirty = true;
            self.recovery_flush_now = true;
        }
    }

    pub(super) fn remove_conversation(&mut self, id: u64) {
        if !self.can_remove_conversation(id) {
            return;
        }
        let Some(original_index) = self
            .conversations
            .iter()
            .position(|conversation| conversation.id == id)
        else {
            return;
        };
        let mut created_empty_placeholder = false;
        if id == self.active_conversation {
            if let Some(next) = self
                .conversations
                .iter()
                .find(|conversation| conversation.id != id)
                .map(|conversation| conversation.id)
            {
                self.switch_conversation(next);
                if self.active_conversation == id {
                    return;
                }
            } else {
                self.update_worker_conversation(Command::NewChat);
                self.stop_speech();
                self.cancel_attachment_import();
                self.save_conversation();
                self.clear_conversation();
                self.active_conversation = self.next_conversation;
                self.next_conversation = self.next_conversation.saturating_add(1);
                self.conversations
                    .insert(0, Conversation::new(self.active_conversation));
                created_empty_placeholder = true;
                if self.model.is_ready() {
                    self.set_status("Ready for a new conversation.", false);
                }
            }
        }
        if let Some(current_index) = self
            .conversations
            .iter()
            .position(|conversation| conversation.id == id)
        {
            let mut removed = self.conversations.remove(current_index);
            removed.invalidate_json_cache();
            self.recently_deleted = Some(DeletedConversation {
                conversation: removed,
                original_index,
                created_empty_placeholder,
            });
        }
        self.queued_messages
            .retain(|item| item.conversation_id != id);
        if self.queued_messages.is_empty() {
            self.queue_paused = false;
        }
        self.recovery_dirty = true;
        self.recovery_flush_now = true;
        self.conversation_notice = Some(super::ConversationNotice::auto_dismiss(
            "Conversation deleted.",
            super::CONVERSATION_DELETED_NOTICE_DURATION,
        ));
    }

    pub(in crate::window) fn undo_delete_conversation(&mut self) -> bool {
        if !self.model.workspace_available() {
            return false;
        }
        let Some(mut deleted) = self.recently_deleted.take() else {
            return false;
        };
        let id = deleted.conversation.id;
        if deleted.conversation.saved.is_none()
            || self
                .conversations
                .iter()
                .any(|conversation| conversation.id == id)
        {
            return false;
        }
        let sole_empty_placeholder = deleted.created_empty_placeholder
            && self.conversations.len() == 1
            && self.conversations[0].id == self.active_conversation
            && !self.conversations[0].renamed
            && self.conversations[0].title == "New conversation"
            && self.transcript.messages.is_empty()
            && self.committed.is_empty()
            && self.input.is_empty()
            && self.draft_attachments.is_empty()
            && self.last_answer.is_empty()
            && self.retained_draft.is_empty();
        if sole_empty_placeholder {
            let Some(snapshot) = deleted.conversation.saved.take() else {
                return false;
            };
            deleted.conversation.invalidate_json_cache();
            self.conversations.clear();
            self.conversations.push(deleted.conversation);
            self.active_conversation = id;
            self.next_conversation = self.next_conversation.max(id.saturating_add(1));
            self.update_worker_conversation(Command::RestoreChat(snapshot.committed.clone()));
            self.stop_speech();
            self.load_conversation(snapshot);
            self.conversation_notice = None;
            self.recovery_dirty = true;
            self.recovery_flush_now = true;
            return true;
        }
        let insert_at = deleted.original_index.min(self.conversations.len());
        self.conversations.insert(insert_at, deleted.conversation);
        self.next_conversation = self.next_conversation.max(id.saturating_add(1));
        self.switch_conversation(id);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn effective_residual_projection_suppresses_threshold_when_v2() {
        let (commands, _incoming) = mpsc::channel();
        let (_events, incoming_events) = client::event_channel();
        let mut state = State::create(commands, incoming_events, None, None);
        state.residual_projection.enabled = true;
        state.residual_projection.threshold = Some(0.25);
        state.residual_projection.readiness = client::ResidualProjectionReadiness {
            available: true,
            is_v2: false,
            threshold_supported: true,
            ..client::ResidualProjectionReadiness::default()
        };
        assert_eq!(state.effective_residual_projection().threshold, Some(0.25));

        state.residual_projection.readiness.is_v2 = true;
        assert_eq!(state.effective_residual_projection().threshold, None);
    }
}
