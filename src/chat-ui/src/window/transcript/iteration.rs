//! Bind visible messages to exact committed positions before allowing iteration.
use super::{Message, Role, Transcript};
use crate::{
    attachment_import::Attachment,
    client,
    window::iteration::{IterationTarget, MessageOptions},
};

impl Message {
    pub(in crate::window) fn retry_prefix(&self, history: &[client::Message]) -> Option<usize> {
        if self.role == Role::User {
            self.retry_prefix.filter(|prefix| {
                *prefix == history.len()
                    && prefix.is_multiple_of(2)
                    && self.history_index.is_none()
                    && (!self.body.trim().is_empty() || !self.attachments.is_empty())
                    && crate::window::draft_buffer::fits(&self.body)
            })
        } else if self.interrupted || self.token_limit {
            self.committed_index(history)
                .filter(|index| *index > 0 && history[index - 1].role == "user")
                .map(|index| index - 1)
        } else {
            // Every displayed message checks retry availability while measuring
            // its card. Ordinary replies need no full text/history comparison.
            None
        }
    }

    pub(in crate::window) fn can_continue(&self, history: &[client::Message]) -> bool {
        self.role == Role::Assistant
            && (self.interrupted || self.token_limit)
            && history
                .len()
                .checked_sub(1)
                .is_some_and(|last| self.committed_index(history) == Some(last))
    }

    pub(in crate::window) const fn matches_turn_prefix(&self, prefix: usize) -> bool {
        self.history_index.is_none()
            && (matches!(self.turn_prefix, Some(value) if value == prefix)
                || matches!(self.retry_prefix, Some(value) if value == prefix))
    }

    fn matches_history(&self, message: &client::Message) -> bool {
        #[cfg(test)]
        self.history_checks.set(self.history_checks.get() + 1);
        let expected_role = match self.role {
            Role::User => "user",
            Role::Assistant => "assistant",
        };
        if message.role != expected_role
            || self.reasoning.as_str() != message.reasoning_content.as_deref().unwrap_or_default()
        {
            return false;
        }
        match (self.role, self.attachments.as_slice()) {
            (Role::User, [Attachment::CommittedImages { images }]) => {
                self.body.as_str() == message.content.as_ref() && images == &message.images
            }
            (Role::User, attachments) if !attachments.is_empty() => {
                let (expected_text, expected_images) =
                    crate::attachment_import::format_user_turn(&self.body, attachments);
                expected_text == message.content.as_ref()
                    && expected_images.as_ref() == message.images.as_ref()
            }
            _ => message.images.is_empty() && self.body.as_str() == message.content.as_ref(),
        }
    }

    pub(in crate::window) fn committed_index(&self, history: &[client::Message]) -> Option<usize> {
        self.history_index.filter(|index| {
            history
                .get(*index)
                .is_some_and(|entry| self.matches_history(entry))
        })
    }

    pub(in crate::window) fn iteration_target(
        &self,
        history: &[client::Message],
    ) -> Option<IterationTarget> {
        if let Some(index) = self.committed_index(history) {
            return Some(match self.role {
                Role::User => IterationTarget::Prompt { prefix: index },
                Role::Assistant => IterationTarget::Answer { index },
            });
        }
        if self.role == Role::User {
            return self
                .retry_prefix(history)
                .map(|prefix| IterationTarget::Prompt { prefix });
        }
        None
    }

    pub(in crate::window) fn iteration_options(
        &self,
        history: &[client::Message],
        can_send: bool,
        can_branch: bool,
    ) -> MessageOptions {
        self.iteration_target(history)
            .map_or_else(MessageOptions::default, |target| {
                target.options(history, can_send, can_branch)
            })
    }
}

impl Transcript {
    #[cfg(test)]
    pub(in crate::window) fn start_turn(&mut self, prompt: String, prefix: usize) {
        self.start_turn_with_attachments(prompt, Vec::new(), prefix);
    }

    pub(in crate::window) fn start_turn_with_attachments(
        &mut self,
        prompt: String,
        attachments: Vec<crate::attachment_import::Attachment>,
        prefix: usize,
    ) {
        self.history_limited = false;
        for message in &mut self.messages {
            message.retry_prefix = None;
        }
        self.push_with_attachments(Role::User, prompt, attachments);
        if let Some(message) = self.messages.last_mut() {
            message.turn_prefix = Some(prefix);
        }
        self.push(Role::Assistant, String::new());
        if let Some(message) = self.messages.last_mut() {
            message.turn_prefix = Some(prefix);
        }
    }

    pub(in crate::window) fn restart_turn(&mut self, id: u64, prefix: usize) {
        let Some(index) = self.messages.iter().position(|message| message.id == id) else {
            return;
        };
        self.history_limited = false;
        for message in self.messages.drain(index + 1..) {
            self.text_bytes = self.text_bytes.saturating_sub(message.text_bytes());
        }
        self.history_revision = self.history_revision.wrapping_add(1);
        self.search.invalidate();
        self.messages[index].retry_prefix = None;
        self.messages[index].turn_prefix = Some(prefix);
        self.push(Role::Assistant, String::new());
        if let Some(message) = self.messages.last_mut() {
            message.turn_prefix = Some(prefix);
        }
    }

    pub(in crate::window) fn interrupt_turn(&mut self, prefix: usize) {
        if let Some(prompt) = self
            .messages
            .iter_mut()
            .rfind(|message| message.role == Role::User && message.turn_prefix == Some(prefix))
        {
            prompt.retry_prefix = Some(prefix);
        }
        self.clear_turn(prefix);
    }

    /// Adopt only a locally identified turn, never a text-matched legacy turn.
    /// No request is sent: the next explicit send restores this history first.
    pub(in crate::window) fn adopt_interrupted(
        &mut self,
        history: &mut Vec<client::Message>,
    ) -> bool {
        let prefix = history.len();
        if prefix > client::MAX_STORED_HISTORY_MESSAGES || !prefix.is_multiple_of(2) {
            return false;
        }
        let Some(prompt_index) = self
            .messages
            .iter()
            .rposition(|message| message.role == Role::User && message.turn_prefix == Some(prefix))
        else {
            return false;
        };
        let Some(answer_offset) = self.messages[prompt_index + 1..]
            .iter()
            .rposition(|message| {
                message.role == Role::Assistant
                    && message.turn_prefix == Some(prefix)
                    && !message.body.trim().is_empty()
            })
        else {
            return false;
        };
        let answer_index = prompt_index + 1 + answer_offset;
        let prompt = &self.messages[prompt_index];
        let answer = &self.messages[answer_index];
        let (prompt_content, prompt_images) =
            crate::attachment_import::format_user_turn(&prompt.body, &prompt.attachments);
        let prompt_bytes = prompt_images
            .iter()
            .fold(prompt_content.len(), |bytes, image| {
                bytes.saturating_add(image.len())
            });
        if (prompt_content.is_empty() && prompt_images.is_empty())
            || prompt_bytes > client::MAX_MULTIMODAL_REQUEST
            || prompt_images.len() > client::MAX_REQUEST_IMAGES
            || answer.body.len() > client::MAX_BODY
            || answer.reasoning.len() > client::MAX_BODY
        {
            return false;
        }
        history.push(client::Message {
            role: "user",
            content: prompt_content.into(),
            reasoning_content: None,
            images: prompt_images,
        });
        history.push(client::Message {
            role: "assistant",
            content: answer.body.as_str().into(),
            reasoning_content: (!answer.reasoning.is_empty())
                .then(|| answer.reasoning.as_str().into()),
            images: std::sync::Arc::default(),
        });
        for message in &mut self.messages[prompt_index..] {
            if message.turn_prefix == Some(prefix) {
                message.turn_prefix = None;
                message.pending = false;
            }
        }
        self.messages[prompt_index].history_index = Some(prefix);
        self.messages[answer_index].history_index = Some(prefix + 1);
        self.messages[answer_index].interrupted = true;
        self.rebase_history(client::trim_stored_history(history));
        true
    }

    /// Older snapshots saved the active answer and completion state, but had no
    /// turn marker. Use that state only for the last unbound prompt/answer pair.
    pub(in crate::window) fn recover_interrupted(
        &mut self,
        history: &mut Vec<client::Message>,
        last_answer: &str,
        answer_complete: bool,
    ) -> bool {
        if self.adopt_interrupted(history) {
            return true;
        }
        if answer_complete
            || last_answer.trim().is_empty()
            || history.len() > client::MAX_STORED_HISTORY_MESSAGES
        {
            return false;
        }
        let Some(answer_index) = self.messages.len().checked_sub(1) else {
            return false;
        };
        let answer = &self.messages[answer_index];
        if answer.role != Role::Assistant
            || answer.history_index.is_some()
            || answer.turn_prefix.is_some()
            || answer.body.as_str() != last_answer
        {
            return false;
        }
        let Some(prompt_index) = self.messages[..answer_index]
            .iter()
            .rposition(|message| message.role == Role::User)
        else {
            return false;
        };
        if self.messages[prompt_index].history_index.is_some()
            || self.messages[prompt_index].turn_prefix.is_some()
            || self.messages[prompt_index].retry_prefix.is_some()
        {
            return false;
        }
        let prefix = history.len();
        self.messages[prompt_index].turn_prefix = Some(prefix);
        self.messages[answer_index].turn_prefix = Some(prefix);
        let adopted = self.adopt_interrupted(history);
        if !adopted {
            self.clear_turn(prefix);
        }
        adopted
    }

    pub(in crate::window) fn clear_turn(&mut self, prefix: usize) {
        for message in &mut self.messages {
            if message.turn_prefix == Some(prefix) {
                message.turn_prefix = None;
            }
        }
    }

    pub(in crate::window) fn latest_interrupted(&self, history: &[client::Message]) -> bool {
        history.len().checked_sub(1).is_some_and(|last| {
            self.messages.iter().any(|message| {
                message.interrupted && message.committed_index(history) == Some(last)
            })
        })
    }

    pub(in crate::window) fn mark_token_limit(&mut self, history: &[client::Message]) {
        let Some(last) = history.len().checked_sub(1) else {
            return;
        };
        if let Some(answer) = self.messages.last_mut().filter(|message| {
            message.role == Role::Assistant && message.committed_index(history) == Some(last)
        }) {
            answer.token_limit = true;
        }
    }

    pub(in crate::window) fn copy_interrupted_marks(
        &mut self,
        source: &Self,
        history: &[client::Message],
    ) {
        let mut attachments_restored = false;
        for message in &mut self.messages {
            let Some(index) = message.history_index.filter(|&index| index < history.len()) else {
                continue;
            };
            if let Some(original) = source.messages.iter().find(|original| {
                original.history_index == Some(index) && original.matches_history(&history[index])
            }) {
                message.interrupted = original.interrupted;
                message.token_limit = original.token_limit;
                if message.role == Role::User && !original.attachments.is_empty() {
                    self.text_bytes = self
                        .text_bytes
                        .saturating_sub(message.body.len())
                        .saturating_add(original.body.len());
                    message.body = std::sync::Arc::clone(&original.body);
                    message.attachments = original.attachments.clone();
                    message.body_revision = message.body_revision.wrapping_add(1);
                    message.cache = None;
                    attachments_restored = true;
                } else if !message.matches_history(&history[index]) {
                    message.interrupted = false;
                    message.token_limit = false;
                }
            }
        }
        if attachments_restored {
            self.history_revision = self.history_revision.wrapping_add(1);
            self.search.invalidate();
        }
    }

    pub(in crate::window) fn committed_index(
        &self,
        id: u64,
        history: &[client::Message],
    ) -> Option<usize> {
        self.messages
            .iter()
            .find(|message| message.id == id)
            .and_then(|message| message.committed_index(history))
    }

    pub(in crate::window) fn bind_committed(
        &mut self,
        previous: &[client::Message],
        history: &[client::Message],
    ) {
        let expanded_len = previous.len().saturating_add(2);
        if !(2..=expanded_len.min(client::MAX_STORED_HISTORY_MESSAGES)).contains(&history.len())
            || !history.len().is_multiple_of(2)
            || !previous.len().is_multiple_of(2)
        {
            return;
        }
        let removed = expanded_len - history.len();
        if !history
            .iter()
            .zip(&previous[removed..])
            .all(|(left, right)| left == right)
        {
            return;
        }
        let prompt_index = history.len() - 2;
        let answer_index = prompt_index + 1;
        if history[prompt_index].role != "user" || history[answer_index].role != "assistant" {
            return;
        }
        self.clear_turn(previous.len());
        self.rebase_history(removed);
        if let Some(prompt) = self
            .messages
            .iter_mut()
            .rfind(|message| message.role == Role::User)
            && prompt.matches_history(&history[prompt_index])
        {
            prompt.history_index = Some(prompt_index);
        }
        if let Some(answer) = self.messages.last_mut()
            && answer.matches_history(&history[answer_index])
        {
            answer.history_index = Some(answer_index);
        }
    }

    fn rebase_history(&mut self, removed: usize) {
        if removed == 0 {
            return;
        }
        for message in &mut self.messages {
            message.history_index = message
                .history_index
                .and_then(|index| index.checked_sub(removed));
            message.retry_prefix = message
                .retry_prefix
                .and_then(|index| index.checked_sub(removed));
            message.turn_prefix = message
                .turn_prefix
                .and_then(|index| index.checked_sub(removed));
        }
    }

    pub(in crate::window) fn from_committed(history: &[client::Message]) -> Self {
        let mut transcript = Self::default();
        for (index, message) in history.iter().enumerate() {
            let role = if message.role == "user" {
                Role::User
            } else {
                Role::Assistant
            };
            let attachments = Attachment::from_committed_images(&message.images)
                .into_iter()
                .collect();
            transcript.push_with_attachments(role, message.content.to_string(), attachments);
            if let Some(visible) = transcript.messages.last_mut() {
                visible.history_index = Some(index);
                visible.pending = false;
                if let Some(reasoning) = &message.reasoning_content {
                    visible.reasoning = std::sync::Arc::new(reasoning.to_string());
                    transcript.text_bytes = transcript.text_bytes.saturating_add(reasoning.len());
                }
            }
            transcript.trim();
        }
        transcript
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(role: &'static str, text: &str) -> client::Message {
        client::Message {
            role,
            content: text.into(),
            reasoning_content: None,
            images: std::sync::Arc::default(),
        }
    }

    #[test]
    fn retry_layout_skips_completed_history_and_still_verifies_interrupted_answers() {
        let mut history = vec![entry("user", "Question"), entry("assistant", "Answer")];
        history[1].reasoning_content = Some("Private reasoning".into());
        let mut transcript = Transcript::from_committed(&history);
        let answer = &mut transcript.messages[1];
        for _ in 0..8 {
            assert_eq!(answer.retry_prefix(&history), None);
            assert!(!answer.can_continue(&history));
        }
        assert_eq!(answer.history_checks.get(), 0);

        answer.interrupted = true;
        assert_eq!(answer.retry_prefix(&history), Some(0));
        assert!(answer.can_continue(&history));
        assert_eq!(answer.history_checks.get(), 2);

        answer.interrupted = false;
        answer.token_limit = true;
        assert_eq!(answer.retry_prefix(&history), Some(0));
        assert!(answer.can_continue(&history));
        assert_eq!(answer.history_checks.get(), 4);

        let mut extended = history.clone();
        extended.extend([entry("user", "Followup"), entry("assistant", "Continued")]);
        assert_eq!(answer.retry_prefix(&extended), Some(0));
        assert!(!answer.can_continue(&extended));

        history[1].reasoning_content = Some("Different reasoning".into());
        assert_eq!(answer.retry_prefix(&history), None);
        assert!(!answer.can_continue(&history));
        history[1].reasoning_content = Some("Private reasoning".into());
        history[0].role = "assistant";
        assert_eq!(answer.retry_prefix(&history), None);
    }

    #[test]
    fn interruption_uses_last_identified_effort_stage_and_rejects_unidentified_text() {
        let mut history = vec![
            entry("user", "Same prompt"),
            entry("assistant", "Old answer"),
        ];
        let mut transcript = Transcript::from_committed(&history);
        transcript.start_turn("Same prompt".into(), history.len());
        transcript.append("First draft", false);
        transcript.begin_response_stage(true);
        transcript.append("Partial revision", false);
        assert!(transcript.adopt_interrupted(&mut history));
        assert_eq!(history.len(), 4);
        assert_eq!(history[3].content.as_ref(), "Partial revision");
        assert_eq!(transcript.messages[2].committed_index(&history), Some(2));
        assert_eq!(transcript.messages[3].committed_index(&history), None);
        assert_eq!(transcript.messages[4].committed_index(&history), Some(3));
        assert!(transcript.messages[4].interrupted);
        assert!(!transcript.adopt_interrupted(&mut history));

        let mut legacy = Transcript::from_committed(&history);
        legacy.push(Role::User, "Same prompt".into());
        legacy.push(Role::Assistant, "Partial revision".into());
        assert!(!legacy.adopt_interrupted(&mut history));
        assert_eq!(history.len(), 4);
    }

    #[test]
    fn interruption_legacy_recovery_requires_unfinished_snapshot_and_exact_tail() {
        let mut history = vec![entry("user", "Same"), entry("assistant", "Old")];
        let mut transcript = Transcript::from_committed(&history);
        transcript.push(Role::User, "Same".into());
        transcript.push(Role::Assistant, "Partial".into());
        assert!(!transcript.recover_interrupted(&mut history, "Partial", true));
        assert!(!transcript.recover_interrupted(&mut history, "Different", false));
        assert!(transcript.recover_interrupted(&mut history, "Partial", false));
        assert_eq!(history[2].content.as_ref(), "Same");
        assert_eq!(history[3].content.as_ref(), "Partial");
        assert!(!transcript.recover_interrupted(&mut history, "Partial", false));
    }

    #[test]
    fn interruption_retains_large_multimodal_turn_and_rejects_oversized_media() {
        use crate::attachment_import::{Attachment, PrehashedPng};

        let image = |data_url: std::sync::Arc<str>| Attachment::Image {
            name: "reference.png".into(),
            width: 1,
            height: 1,
            data_url,
            thumbnail_png: PrehashedPng::from([1_u8]),
        };
        let caption = "x".repeat(1024 * 1024);
        let answer = "y".repeat(1024 * 1024 + 1);
        let data_url: std::sync::Arc<str> = "data:image/png;base64,AA==".into();
        let mut history = Vec::new();
        let mut transcript = Transcript::default();
        transcript.start_turn_with_attachments(
            caption.clone(),
            vec![
                Attachment::Text {
                    name: "notes.txt".into(),
                    text: "Attachment context".into(),
                },
                image(std::sync::Arc::clone(&data_url)),
            ],
            0,
        );
        transcript.append(&answer, false);
        assert!(transcript.recover_interrupted(&mut history, &answer, false));
        assert!(history[0].content.len() > caption.len());
        assert!(history[0].content.ends_with(&caption));
        assert_eq!(history[0].images.as_ref(), &[data_url]);
        assert_eq!(history[1].content.as_ref(), answer);
        assert_eq!(transcript.messages[1].committed_index(&history), Some(1));
        assert!(transcript.messages[1].interrupted);

        let mut oversized = Transcript::default();
        oversized.start_turn_with_attachments(
            "Prompt".into(),
            vec![image("A".repeat(client::MAX_MULTIMODAL_REQUEST).into())],
            history.len(),
        );
        oversized.append("Partial", false);
        assert!(!oversized.adopt_interrupted(&mut history));
        assert_eq!(history.len(), 2);
    }

    #[test]
    fn iteration_binding_distinguishes_duplicate_committed_and_interrupted_turns() {
        let history = vec![
            entry("user", "Again"),
            entry("assistant", "Answer"),
            entry("user", "Again"),
            entry("assistant", "Answer"),
        ];
        let mut transcript = Transcript::from_committed(&history[..2]);
        transcript.push(Role::User, "Again".into());
        transcript.push(Role::Assistant, "Answer".into());
        let interrupted = transcript.messages[2].id;
        assert_eq!(transcript.committed_index(interrupted, &history[..2]), None);
        transcript.bind_committed(&history[..2], &history);
        assert_eq!(transcript.committed_index(interrupted, &history), Some(2));
        assert_eq!(
            transcript.committed_index(transcript.messages[0].id, &history),
            Some(0)
        );
        transcript.push(Role::User, "Again".into());
        transcript.push(Role::Assistant, "Answer".into());
        transcript.remove_empty_response();
        let uncommitted = transcript.messages[4].id;
        assert_eq!(transcript.committed_index(uncommitted, &history), None);
    }

    #[test]
    fn branch_copy_verifies_each_bound_source_once_and_ignores_stale_marks() {
        let history = vec![
            entry("user", "Again"),
            entry("assistant", "Repeated answer"),
            entry("user", "Again"),
            entry("assistant", "Repeated answer"),
        ];
        let mut source = Transcript::from_committed(&history);
        source.messages[1].interrupted = true;
        source.messages[3].token_limit = true;
        source.messages[3].body = std::sync::Arc::new("Replaced answer".to_owned());

        let mut branch = Transcript::from_committed(&history);
        branch.copy_interrupted_marks(&source, &history);

        assert!(branch.messages[1].interrupted);
        assert!(!branch.messages[3].token_limit);
        assert!(
            source
                .messages
                .iter()
                .all(|message| message.history_checks.get() == 1)
        );
    }

    #[test]
    fn iteration_binding_survives_eviction_recovery_and_rejects_mismatched_identity()
    -> std::io::Result<()> {
        let history = (0..520)
            .map(|index: usize| {
                entry(
                    if index.is_multiple_of(2) {
                        "user"
                    } else {
                        "assistant"
                    },
                    &index.to_string(),
                )
            })
            .collect::<Vec<_>>();
        let transcript = Transcript::from_committed(&history);
        assert_eq!(transcript.messages.len(), super::super::MAX_MESSAGES);
        assert_eq!(transcript.messages[0].history_index, Some(8));
        let bytes = serde_json::to_vec(&transcript)?;
        let restored: Transcript = serde_json::from_slice(&bytes)?;
        assert_eq!(
            restored.committed_index(restored.messages[0].id, &history),
            Some(8)
        );
        let mut changed = history;
        changed[8].content = "Changed".into();
        assert_eq!(
            restored.committed_index(restored.messages[0].id, &changed),
            None
        );
        Ok(())
    }

    fn full_stored_history() -> Vec<client::Message> {
        (0..client::MAX_STORED_HISTORY_MESSAGES / 2)
            .flat_map(|turn| {
                [
                    entry("user", &format!("Question {turn}")),
                    entry("assistant", &format!("Answer {turn}")),
                ]
            })
            .collect()
    }

    #[test]
    fn rolling_commit_rebases_transcript_after_validating_the_retained_prefix() {
        let previous = full_stored_history();
        for removed in [2, 6] {
            let mut transcript = Transcript::from_committed(&previous);
            transcript.start_turn("New question".into(), previous.len());
            transcript.append("New answer", false);
            let oldest_visible = transcript.messages[0].id;
            let oldest_retained = transcript.messages[removed - 2].id;
            let mut history = previous[removed..].to_vec();
            history.extend([
                entry("user", "New question"),
                entry("assistant", "New answer"),
            ]);

            let mut changed = history.clone();
            changed[0].content = "Different question".into();
            transcript.bind_committed(&previous, &changed);
            assert_eq!(
                transcript.committed_index(oldest_visible, &previous),
                Some(2)
            );

            transcript.bind_committed(&previous, &history);
            assert_eq!(
                transcript.committed_index(oldest_visible, &history),
                2_usize.checked_sub(removed)
            );
            assert_eq!(
                transcript.committed_index(oldest_retained, &history),
                Some(0)
            );
            assert_eq!(transcript.messages[0].body.as_str(), "Question 1");
            let len = transcript.messages.len();
            let prompt = &transcript.messages[len - 2];
            let answer = &transcript.messages[len - 1];
            assert_eq!(prompt.committed_index(&history), Some(history.len() - 2));
            assert_eq!(answer.committed_index(&history), Some(history.len() - 1));
            assert!(prompt.turn_prefix.is_none() && answer.turn_prefix.is_none());
        }
    }

    #[test]
    fn rolling_interruption_preserves_the_newest_partial_and_rebases_history() {
        let mut history = full_stored_history();
        let mut transcript = Transcript::from_committed(&history);
        transcript.start_turn("New question".into(), history.len());
        transcript.append("Partial answer", false);
        let oldest_visible = transcript.messages[0].id;
        assert!(transcript.adopt_interrupted(&mut history));

        assert_eq!(history.len(), client::MAX_STORED_HISTORY_MESSAGES);
        assert_eq!(history[0].content.as_ref(), "Question 1");
        assert_eq!(
            transcript.committed_index(oldest_visible, &history),
            Some(0)
        );
        assert!(transcript.latest_interrupted(&history));
        let answer = &transcript.messages[transcript.messages.len() - 1];
        assert_eq!(answer.retry_prefix(&history), Some(history.len() - 2));
        assert!(answer.can_continue(&history));
        assert!(!transcript.adopt_interrupted(&mut history));
    }

    #[test]
    fn iteration_legacy_duplicate_text_never_establishes_committed_positions() {
        let history = vec![entry("user", "Question"), entry("assistant", "Answer")];
        // An interrupted duplicate after display eviction can have exactly the
        // same text as committed history. Only a saved index or a fresh commit
        // event establishes identity; legacy text is never linked by equality.
        let mut transcript = Transcript::from_committed(&history);
        for message in &mut transcript.messages {
            message.history_index = None;
        }
        for message in &transcript.messages {
            assert_eq!(message.committed_index(&history), None);
        }
        transcript.push(Role::User, "Question".into());
        transcript.push(Role::Assistant, "Answer".into());
        let mut extended = history.clone();
        extended.extend(history.iter().cloned());
        transcript.bind_committed(&history, &extended);
        assert_eq!(transcript.messages[0].history_index, None);
        assert_eq!(transcript.messages[1].history_index, None);
        assert_eq!(transcript.messages[2].history_index, Some(2));
        assert_eq!(transcript.messages[3].history_index, Some(3));
    }

    #[test]
    fn iteration_commit_links_only_final_effort_answer_and_validated_original_prefix() {
        let history = vec![entry("user", "Question"), entry("assistant", "Final")];
        let mut transcript = Transcript::default();
        transcript.push(Role::User, "Question".into());
        transcript.push(Role::Assistant, "Draft".into());
        transcript.begin_response_stage(true);
        transcript.append("Final", false);
        transcript.bind_committed(&[], &history);
        assert_eq!(transcript.messages[0].history_index, Some(0));
        assert_eq!(transcript.messages[1].history_index, None);
        assert_eq!(transcript.messages[2].history_index, Some(1));

        transcript.push(Role::User, "Later".into());
        transcript.push(Role::Assistant, "Answer".into());
        let mut changed = history.clone();
        changed[1].content = "Different prefix".into();
        changed.extend([entry("user", "Later"), entry("assistant", "Answer")]);
        transcript.bind_committed(&history, &changed);
        assert_eq!(transcript.messages[3].history_index, None);
        assert_eq!(transcript.messages[4].history_index, None);
    }
}
