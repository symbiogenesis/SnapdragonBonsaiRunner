//! Background response ownership with inert model and speech channels.
use super::*;

fn background() -> (State, Receiver<Command>, client::EventSender, u64) {
    let (commands, incoming) = mpsc::channel();
    let (events, incoming_events) = client::event_channel();
    let mut state = State::create(commands, incoming_events, None, None);
    state.preview = false;
    state.model = ModelLifecycle::Ready;
    state.input = "Original question".into();
    state.submit();
    assert!(matches!(incoming.try_recv(), Ok(Command::Send { .. })));
    let owner = state.active_conversation;
    state.input = "Owner's next draft".into();
    state.new_chat();
    assert_ne!(state.active_conversation, owner);
    state.input = "Browsing draft 🌱".into();
    assert!(incoming.try_recv().is_err());
    (state, incoming, events, owner)
}

fn completed_history() -> Vec<client::Message> {
    vec![
        client::Message {
            role: "user",
            content: "Original question".into(),
            images: std::sync::Arc::default(),
            reasoning_content: None,
        },
        client::Message {
            role: "assistant",
            content: "Finished answer".into(),
            images: std::sync::Arc::default(),
            reasoning_content: Some("Reasoning".into()),
        },
    ]
}

#[test]
fn bounded_model_recovery_keeps_drafts_queue_and_profile_without_stale_capabilities() {
    let (commands, incoming) = mpsc::channel();
    let (_events, incoming_events) = client::event_channel();
    let mut state = State::create(commands, incoming_events, None, None);
    state.preview = false;
    state.model = ModelLifecycle::Preparing;
    let adapter = client::DaisyRoseReadiness {
        available: true,
        default_scale_tenths: 10,
        max_rank: Some(32),
        fingerprint: Some("a".repeat(64)),
    };
    state.model_event(Event::DaisyRoseAvailable(adapter.clone()));
    state.model_event(Event::CognitiveControlsAvailable(true));
    state.model_event(Event::ContextCapacity(8192));
    state.model_event(Event::Ready);
    state.daisyrose_customized = true;
    state.daisyrose_enabled = false;
    state.input = "Original question".into();
    state.submit();
    assert!(matches!(incoming.try_recv(), Ok(Command::Send { .. })));
    state.model_event(Event::Committed(completed_history()));
    state.model_event(Event::Complete(Completion::Finished));
    state.input = "Follow-up".into();
    state.submit();
    assert!(matches!(incoming.try_recv(), Ok(Command::Send { .. })));
    state.input = "Queued".into();
    state.queue_draft();
    state.input = "Draft".into();
    state.model_event(Event::Rejected {
        text: "Follow-up".into(),
        message: "Backend failed".into(),
        retry_required: true,
    });
    state.retry();
    assert!(incoming.try_recv().is_err());
    state.model_event(Event::Retryable("Cleanup confirmed".into()));
    assert_eq!(state.context_tokens, None);
    assert!(!state.daisyrose_available && !state.cognitive_controls_available);
    assert!(state.daisyrose_fingerprint.is_none());
    state.retry();
    state.retry();
    assert!(matches!(incoming.try_recv(), Ok(Command::Retry)));
    state.model_event(Event::Starting);
    state.model_event(Event::DaisyRoseAvailable(adapter));
    state.model_event(Event::Ready);
    assert!(state.daisyrose_customized && !state.daisyrose_enabled);
    assert!(state.daisyrose_available && !state.cognitive_controls_available);
    assert!(state.committed == completed_history());
    assert_eq!(state.input, "Draft");
    assert!(state.queue_paused);
    assert_eq!(state.queued_messages.len(), 1);
    assert_eq!(state.queued_messages[0].text, "Queued");
    assert!(incoming.try_recv().is_err());
}

#[test]
fn conversation_ownership_across_large_workspace_and_failure() {
    fn matches(state: &mut State, query: &str) -> Vec<u64> {
        query.clone_into(&mut state.conversation_search.text);
        state.conversation_search.update(
            &mut state.conversations,
            state.active_conversation,
            &state.transcript,
        );
        state
            .conversation_search
            .rows
            .iter()
            .map(|&index| state.conversations[index].id)
            .collect()
    }

    let (commands, incoming) = mpsc::channel();
    let (_events, incoming_events) = client::event_channel();
    let mut state = State::create(commands, incoming_events, None, None);
    state.preview = false;
    state.model = ModelLifecycle::Preparing;
    let owner = state.active_conversation;
    state.input = "Original question".into();
    for index in 0..20 {
        state.new_chat();
        state.input = format!("Draft {index}");
        state.conversations[0].title = format!("Notebook [{index}]");
    }
    let selected = state.active_conversation;
    assert_eq!(matches(&mut state, "NOTEBOOK [19]"), [selected]);
    state.switch_conversation(owner);
    state.remove_conversation(selected - 1);
    assert_eq!(state.conversations.len(), 20);
    assert_eq!(state.input, "Original question");
    assert!(incoming.try_recv().is_err());
    state.model_event(Event::Ready);
    assert!(matches!(incoming.try_recv(), Ok(Command::RestoreChat(history)) if history.is_empty()));
    state.streaming_read_aloud = true;
    state.submit();
    assert!(matches!(incoming.try_recv(), Ok(Command::Send { .. })));

    state.new_chat();
    let temporary = state.active_conversation;
    state.switch_conversation(selected);
    state.remove_conversation(temporary);
    state.remove_conversation(owner);
    assert_eq!(state.conversations.len(), 20);
    assert_eq!(
        state.background_generation_title(),
        Some("Original question")
    );
    state.speech_event(speech::Event::Capabilities {
        input: true,
        output: true,
    });
    state.model_event(Event::Text("Orch".into()));
    assert!(matches(&mut state, "orchid").is_empty());
    state.model_event(Event::Text("id 🌱".into()));
    assert_eq!(matches(&mut state, "orchid"), [owner]);
    assert!(!state.speaking && !state.streaming_active);
    state.model_event(Event::Rejected {
        message: "Connection lost".into(),
        text: "Original question".into(),
        retry_required: true,
    });
    assert!(state.background_generation_title().is_none());
    state.model_event(Event::Retryable("Stopped".into()));
    assert_eq!(state.model, ModelLifecycle::Retryable);
    assert_eq!(state.active_conversation, selected);
    assert_eq!(state.input, "Draft 19");
    assert!(state.transcript.messages.is_empty() && state.committed.is_empty());
    assert_eq!(matches(&mut state, "orchid"), [owner]);
    state.switch_conversation(owner);
    assert_eq!(state.committed[1].content.as_ref(), "Orchid 🌱");
    assert!(state.transcript.latest_interrupted(&state.committed));
    state.new_chat();
    state.remove_conversation(owner);
    assert!(matches(&mut state, "orchid").is_empty());
    state.switch_conversation(selected);
    assert_eq!(state.input, "Draft 19");
    assert!(state.speech_output && state.audio_file_input);
    assert!(incoming.try_recv().is_err());
}

#[test]
fn other_conversation_search_respects_the_background_owner_and_current_workspace() {
    let (mut state, _commands, _events, owner) = background();
    let selected = state.active_conversation;
    state
        .transcript
        .push(Role::User, "Orchid from the selected chat".into());
    state
        .transcript
        .push(Role::Assistant, "Orchid preliminary work".into());
    state.input = "Orchid secret draft".into();
    let (reply, incoming) = mpsc::sync_channel(1);
    state.model_event(Event::SearchConversations(reply));
    assert_eq!(
        incoming.try_recv().err(),
        Some(mpsc::TryRecvError::Disconnected)
    );

    state.memory.search_conversations = true;
    let (reply, incoming) = mpsc::sync_channel(1);
    state.model_event(Event::SearchConversations(reply));
    let result = incoming
        .try_recv()
        .ok()
        .and_then(|snapshot| snapshot.test_result_json("Orchid"));
    assert!(result.is_some_and(|result| {
        result.contains("Orchid from the selected chat")
            && !result.contains("Orchid preliminary work")
            && !result.contains("Orchid secret draft")
    }));
    assert_eq!(state.active_conversation, selected);
    assert_eq!(state.input, "Orchid secret draft");
    let result = state
        .conversation_search_snapshot(owner)
        .test_result_json("Original question");
    assert_eq!(result.as_deref(), Some("[]"));

    state.remove_conversation(selected);
    let result = state
        .conversation_search_snapshot(owner)
        .test_result_json("Orchid");
    assert_eq!(result.as_deref(), Some("[]"));
}

#[test]
fn background_completion_preserves_browsing_drafts_and_restores_selected_history() {
    let (mut state, commands, _events, owner) = background();
    let selected = state.active_conversation;
    state.extra_effort = true;
    state.output_budget = 1;
    state.focus_composer = false;
    state.place_composer_cursor(3);
    let cursor = (state.composer_cursor, state.pending_cursor);
    let draft_revisions = (state.input_revision, state.draft_attachments_revision);
    assert!(commands.try_recv().is_err());

    state.model_event(Event::Stage("Draft"));
    state.model_event(Event::Reasoning("Reasoning".into()));
    state.model_event(Event::Text("Finished answer".into()));
    state.model_event(Event::Draft("Finished answer".into()));
    state.model_event(Event::Committed(completed_history()));
    assert!(state.model.is_generating());
    assert!(state.transcript.messages.is_empty() && state.committed.is_empty());
    assert_eq!(state.active_conversation, selected);
    assert_eq!(state.input, "Browsing draft 🌱");
    assert_eq!((state.composer_cursor, state.pending_cursor), cursor);
    assert_eq!(
        (state.input_revision, state.draft_attachments_revision),
        draft_revisions
    );
    assert!(!state.focus_composer);
    assert!(commands.try_recv().is_err());
    state.remove_conversation(owner);
    assert_eq!(state.conversations.len(), 2);

    state.switch_conversation(owner);
    assert_eq!(state.stage, Some("Draft"));
    assert_eq!(state.input, "Owner's next draft");
    state.switch_conversation(selected);
    state.model_event(Event::Complete(Completion::Finished));
    assert_eq!(state.model, ModelLifecycle::Ready);
    assert_eq!(state.input, "Browsing draft 🌱");
    assert!(state.extra_effort && state.output_budget == 1);
    assert!(matches!(commands.try_recv(), Ok(Command::RestoreChat(history)) if history.is_empty()));
    state.submit();
    assert!(
        matches!(commands.try_recv(), Ok(Command::Send { text, .. }) if text == "Browsing draft 🌱")
    );
    assert!(commands.try_recv().is_err());
    state.switch_conversation(owner);
    assert_eq!(state.last_answer, "Finished answer");
    assert_eq!(state.committed.len(), 2);
    assert_eq!(
        state.committed[1].reasoning_content.as_deref(),
        Some("Reasoning")
    );
    assert!(state.answer_complete);
}

#[test]
fn conversation_switch_restores_each_draft_selection_after_background_rejection() {
    let (mut state, _commands, _events, owner) = background();
    let selected = state.active_conversation;
    state.switch_conversation(owner);
    state.input.clear();
    state.place_composer_cursor(0);
    state.switch_conversation(selected);

    state.input = "אב e\u{301} 🧑\u{200d}💻".into();
    let backward = egui::text::CCursorRange::two(
        egui::text::CCursor::new(state.input.chars().count()),
        egui::text::CCursor::new(1),
    );
    state.composer_cursor = Some(backward);
    state.pending_cursor = None;

    state.model_event(Event::Rejected {
        message: "Rejected response".into(),
        text: "Original question".into(),
        retry_required: false,
    });
    assert_eq!(state.composer_cursor, Some(backward));
    assert_eq!(state.pending_cursor, None);

    state.switch_conversation(owner);
    assert_eq!(state.input, "Original question");
    let restored =
        egui::text::CCursorRange::one(egui::text::CCursor::new(state.input.chars().count()));
    assert_eq!(state.composer_cursor, Some(restored));
    assert_eq!(state.pending_cursor, Some(restored));
    state.switch_conversation(selected);
    assert_eq!(state.input, "אב e\u{301} 🧑\u{200d}💻");
    assert_eq!(state.composer_cursor, Some(backward));
    assert_eq!(state.pending_cursor, Some(backward));
}

#[test]
fn background_stop_completion_race_preserves_both_drafts_and_exact_owner_history() {
    let (mut state, commands, _events, owner) = background();
    state.model_event(Event::Text("Partial".into()));
    state.stop_generation();
    assert!(matches!(commands.try_recv(), Ok(Command::Stop)));
    state.model_event(Event::Text("Ignored after Stop".into()));
    state.model_event(Event::Committed(completed_history()));
    state.model_event(Event::Stopping("Original question".into()));
    state.model_event(Event::Stopped);
    assert_eq!(state.model, ModelLifecycle::Ready);
    assert!(!state.warning);
    assert!(matches!(commands.try_recv(), Ok(Command::RestoreChat(history)) if history.is_empty()));
    assert_eq!(state.input, "Browsing draft 🌱");
    assert!(state.transcript.messages.is_empty());
    state.switch_conversation(owner);
    assert_eq!(state.input, "Owner's next draft");
    assert_eq!(state.last_answer, "Finished answer");
    assert_eq!(state.committed.len(), 2);
    assert!(state.transcript.plain_text().contains("Finished answer"));
    assert!(!state.transcript.plain_text().contains("Ignored after Stop"));
    assert!(matches!(commands.try_recv(), Ok(Command::RestoreChat(history)) if history.len() == 2));
    assert!(commands.try_recv().is_err());
}

#[test]
fn background_rejection_restores_only_empty_owner_drafts_and_preserves_lifecycle() {
    for retry_required in [false, true] {
        for owner_draft in ["", "Keep newer draft"] {
            let (mut state, commands, _events, owner) = background();
            let selected = state.active_conversation;
            state.switch_conversation(owner);
            owner_draft.clone_into(&mut state.input);
            state.switch_conversation(selected);
            state.model_event(Event::Rejected {
                message: "Rejected response".into(),
                text: "Original question".into(),
                retry_required,
            });
            assert_eq!(state.input, "Browsing draft 🌱");
            assert_eq!(
                state.model,
                if retry_required {
                    ModelLifecycle::AwaitingTeardown
                } else {
                    ModelLifecycle::Ready
                }
            );
            if retry_required {
                assert!(commands.try_recv().is_err());
                state.model_event(Event::Retryable("Cleanup complete".into()));
            } else {
                assert!(
                    matches!(commands.try_recv(), Ok(Command::RestoreChat(history)) if history.is_empty())
                );
            }
            state.switch_conversation(owner);
            assert_eq!(
                state.input,
                if owner_draft.is_empty() {
                    "Original question"
                } else {
                    owner_draft
                }
            );
            assert!(state.committed.is_empty());
        }
    }
}

#[test]
fn background_restart_late_rejection_preserves_global_status_and_visible_draft() {
    let (mut state, commands, _events, owner) = background();
    state.stop_generation();
    assert!(matches!(commands.try_recv(), Ok(Command::Stop)));
    state.model_event(Event::Stopping("Original question".into()));
    state.model_event(Event::Restarting);
    let status = state.status.clone();
    state.model_event(Event::Rejected {
        message: "Old request could not run".into(),
        text: "Original question".into(),
        retry_required: true,
    });
    assert_eq!(state.model, ModelLifecycle::Restarting);
    assert_eq!(state.status, status);
    assert_eq!(state.input, "Browsing draft 🌱");
    state.model_event(Event::Starting);
    state.model_event(Event::Ready);
    assert!(matches!(commands.try_recv(), Ok(Command::RestoreChat(history)) if history.is_empty()));
    state.switch_conversation(owner);
    assert_eq!(state.input, "Owner's next draft");
}

#[test]
fn background_disconnect_cleans_up_the_owner_and_preserves_browsed_content() {
    let (mut state, commands, events, owner) = background();
    state
        .transcript
        .push(Role::Assistant, "Existing browsed answer".into());
    drop(events);
    state.drain_events();
    assert_eq!(state.model, ModelLifecycle::Unavailable);
    assert_eq!(state.input, "Browsing draft 🌱");
    assert!(state.warning);
    assert_eq!(
        state.transcript.messages[0].body.as_str(),
        "Existing browsed answer"
    );
    state.switch_conversation(owner);
    assert_eq!(state.transcript.messages.len(), 1);
    assert_eq!(state.input, "Owner's next draft");
    assert!(commands.try_recv().is_err());
}

#[test]
fn background_worker_disconnect_keeps_pending_work_with_its_owner() {
    for partial in [false, true] {
        let (mut state, commands, events, owner) = background();
        let selected = state.active_conversation;
        state.switch_conversation(owner);
        state.input.clear();
        state.switch_conversation(selected);
        state.queue_draft();
        state.input = "New selected draft".into();
        if partial {
            state.model_event(Event::Text("Owner’s partial answer".into()));
        }
        state.recovery_flush_now = false;

        drop(events);
        state.drain_events();
        assert_eq!(state.model, ModelLifecycle::Unavailable);
        assert!(state.queue_paused && state.recovery_flush_now);
        assert_eq!(state.queued_messages[0].text, "Browsing draft 🌱");
        assert_eq!(state.queued_messages[0].conversation_id, selected);
        assert_eq!(state.input, "New selected draft");
        assert!(commands.try_recv().is_err());

        state.switch_conversation(owner);
        if partial {
            assert_eq!(
                state.committed[1].content.as_ref(),
                "Owner’s partial answer"
            );
            assert!(state.transcript.latest_interrupted(&state.committed));
            assert!(state.input.is_empty());
        } else {
            assert_eq!(state.input, "Original question");
            assert!(state.committed.is_empty());
        }
    }
}

#[test]
fn failed_queued_send_preserves_the_completed_owner() {
    let (mut state, commands, _events, owner) = background();
    let selected = state.active_conversation;
    state.switch_conversation(owner);
    state.input = "Queued follow-up".into();
    state.queue_draft();
    state.input = "Owner's next draft".into();
    state.switch_conversation(selected);

    state.model_event(Event::Text("Finished answer".into()));
    state.model_event(Event::Committed(completed_history()));
    drop(commands);
    state.model_event(Event::Complete(Completion::Finished));

    assert_eq!(state.model, ModelLifecycle::Unavailable);
    assert!(state.queue_paused);
    assert_eq!(state.queued_count_for(owner), 1);
    assert_eq!(state.queued_messages[0].text, "Queued follow-up");
    assert_eq!(state.input, "Browsing draft 🌱");
    assert!(state.transcript.messages.is_empty());
    state.switch_conversation(owner);
    assert_eq!(state.input, "Owner's next draft");
    assert_eq!(state.last_answer, "Finished answer");
    assert!(state.answer_complete);
    assert!(state.committed == completed_history());
}

#[test]
fn rejected_turn_restores_attachments_only_into_an_empty_composer() {
    use crate::attachment_import::Attachment;

    for (new_text, new_attachment) in [("", false), ("New draft", false), ("", true)] {
        let (commands, incoming) = mpsc::channel();
        let (_events, incoming_events) = client::event_channel();
        let mut state = State::create(commands, incoming_events, None, None);
        state.preview = false;
        state.model = ModelLifecycle::Ready;
        state.input = "Original question".into();
        state.set_draft_attachments(vec![Attachment::Text {
            name: "original.txt".into(),
            text: "Original context".into(),
        }]);
        state.submit();
        assert!(matches!(incoming.try_recv(), Ok(Command::Send { .. })));
        new_text.clone_into(&mut state.input);
        if new_attachment {
            state.set_draft_attachments(vec![Attachment::Text {
                name: "new.txt".into(),
                text: "New context".into(),
            }]);
        }
        state.model_event(Event::Rejected {
            message: "Context limit".into(),
            text: "Original question and formatted attachment".into(),
            retry_required: false,
        });
        let draft_attachment = state.draft_attachments.first().map(Attachment::name);
        if new_attachment || !new_text.is_empty() {
            assert_eq!(state.input, new_text);
            assert_eq!(draft_attachment, new_attachment.then_some("new.txt"));
        } else {
            assert_eq!(state.input, "Original question");
            assert_eq!(draft_attachment, Some("original.txt"));
        }
        assert_eq!(state.transcript.messages[0].attachments.len(), 1);
    }
}

#[test]
fn background_recovery_keeps_partial_owner_text_separate_from_committed_history() -> io::Result<()>
{
    let (mut state, _commands, _events, owner) = background();
    state.model_event(Event::Text("Partial owner answer".into()));
    let saved: serde_json::Value = serde_json::from_slice(&state.workspace_bytes()?)?;
    assert_eq!(saved["active"]["input"], "Browsing draft 🌱");
    assert_eq!(
        saved["active"]["transcript"]["messages"],
        serde_json::json!([])
    );
    let owner = saved["conversations"]
        .as_array()
        .and_then(|conversations| conversations.iter().find(|value| value["id"] == owner))
        .ok_or_else(|| io::Error::other("Owner conversation was not saved"))?;
    assert_eq!(owner["saved"]["input"], "Owner's next draft");
    assert_eq!(
        owner["saved"]["transcript"]["messages"][1]["body"],
        "Partial owner answer"
    );
    assert_eq!(owner["saved"]["committed"], serde_json::json!([]));
    assert!(owner["saved"].get("stage").is_none());
    Ok(())
}

fn assert_uninterrupted_readout(
    state: &mut State,
    commands: &Receiver<speech::Command>,
    selected: &str,
) -> io::Result<()> {
    // Join the fixture relay so setup and background commands are observed in order.
    state
        .speech
        .as_mut()
        .ok_or_else(|| io::Error::other("missing speech fixture"))?
        .shutdown()?;
    let mut readout = commands.try_iter().skip_while(|command| {
        matches!(
            command,
            speech::Command::StopListening | speech::Command::StopSpeaking
        )
    });
    assert!(matches!(
        readout.next(),
        Some(speech::Command::Speak { text, .. }) if text == selected
    ));
    assert!(readout.next().is_none());
    Ok(())
}

#[test]
fn background_speech_never_starts_hidden_playback_or_finishes_selected_playback() -> io::Result<()>
{
    let (mut state, _commands, _events, owner) = background();
    let selected = state.active_conversation;
    let (session, speech_commands) = speech::Session::fixture()?;
    state.speech = Some(session);
    state.speech_output = true;
    state
        .transcript
        .push(Role::Assistant, "Selected answer".into());
    state.transcript.remove_empty_response();
    state.last_answer = "Selected answer".into();
    state.toggle_streaming_read_aloud();
    assert!(!state.streaming_active);
    state.switch_conversation(owner);
    state.streaming_read_aloud = true;
    state.switch_conversation(selected);
    state.streaming_suppressed = false;
    let message = state.transcript.messages[0].id;
    state.toggle_read_aloud(message);
    assert!(state.speaking);
    state.model_event(Event::Stage("Draft"));
    state.model_event(Event::Text("Hidden answer".into()));
    state.model_event(Event::Complete(Completion::Finished));
    assert!(state.speaking);
    assert_uninterrupted_readout(&mut state, &speech_commands, "Selected answer")
}

#[test]
fn queued_messages_dispatch_fifo_while_preserving_active_draft_and_cursor() {
    let (commands, incoming) = mpsc::channel();
    let (_events, incoming_events) = client::event_channel();
    let mut state = State::create(commands, incoming_events, None, None);
    state.preview = false;
    state.model = ModelLifecycle::Ready;
    state.input = "First turn".into();
    state.submit();
    assert!(matches!(
        incoming.try_recv(),
        Ok(Command::Send { text, .. }) if text == "First turn"
    ));

    state.input = "Queued one".into();
    state.submit();
    assert_eq!(state.input, "");
    assert_eq!(state.queued_messages.len(), 1);
    assert!(incoming.try_recv().is_err());

    state.input = "Queued two".into();
    state.queue_draft();
    assert_eq!(state.input, "");
    assert_eq!(state.queued_messages.len(), 2);

    state.input = "Still typing".into();
    state.place_composer_cursor(5);
    state.focus_composer = false;
    let cursor = (state.composer_cursor, state.pending_cursor);

    state.model_event(Event::Text("First answer".into()));
    state.model_event(Event::Committed(completed_history()));
    state.model_event(Event::Complete(Completion::Finished));

    assert_eq!(state.model, ModelLifecycle::Generating);
    assert_eq!(state.queued_messages.len(), 1);
    assert_eq!(state.input, "Still typing");
    assert_eq!((state.composer_cursor, state.pending_cursor), cursor);
    assert!(!state.focus_composer);
    assert!(matches!(
        incoming.try_recv(),
        Ok(Command::Send { text, .. }) if text == "Queued one"
    ));
    assert!(incoming.try_recv().is_err());

    let second_history = vec![
        client::Message {
            role: "user",
            content: "Original question".into(),
            images: std::sync::Arc::default(),
            reasoning_content: None,
        },
        client::Message {
            role: "assistant",
            content: "Finished answer".into(),
            images: std::sync::Arc::default(),
            reasoning_content: None,
        },
        client::Message {
            role: "user",
            content: "Queued one".into(),
            images: std::sync::Arc::default(),
            reasoning_content: None,
        },
        client::Message {
            role: "assistant",
            content: "Second answer".into(),
            images: std::sync::Arc::default(),
            reasoning_content: None,
        },
    ];
    state.model_event(Event::Text("Second answer".into()));
    state.model_event(Event::Committed(second_history));
    state.model_event(Event::Complete(Completion::Finished));

    assert_eq!(state.model, ModelLifecycle::Generating);
    assert!(state.queued_messages.is_empty());
    assert_eq!(state.input, "Still typing");
    assert!(matches!(
        incoming.try_recv(),
        Ok(Command::Send { text, .. }) if text == "Queued two"
    ));
    assert!(incoming.try_recv().is_err());
}

#[test]
fn background_owner_queue_dispatches_without_disturbing_active_draft_or_speech() -> io::Result<()> {
    let (commands, incoming) = mpsc::channel();
    let (_events, incoming_events) = client::event_channel();
    let mut state = State::create(commands, incoming_events, None, None);
    state.preview = false;
    state.model = ModelLifecycle::Ready;
    let (session, speech_commands) = speech::Session::fixture()?;
    state.speech = Some(session);
    state.speech_output = true;

    state.input = "Owner prompt 1".into();
    state.submit();
    assert!(matches!(incoming.try_recv(), Ok(Command::Send { .. })));
    let owner = state.active_conversation;

    state.input = "Owner queued prompt 2".into();
    state.queue_draft();
    assert_eq!(state.queued_messages.len(), 1);

    state.new_chat();
    let selected = state.active_conversation;
    assert_ne!(selected, owner);
    state
        .transcript
        .push(Role::Assistant, "Selected existing answer".into());
    state.transcript.remove_empty_response();
    let message_id = state.transcript.messages[0].id;
    state.toggle_read_aloud(message_id);
    assert!(state.speaking);

    state.input = "Active browsing draft".into();
    state.attachment_notice = Some(("Selected file was too large".into(), true));
    state.place_composer_cursor(6);
    state.focus_composer = false;
    let cursor = (state.composer_cursor, state.pending_cursor);

    state.model_event(Event::Text("Owner answer 1".into()));
    state.model_event(Event::Committed(completed_history()));
    state.model_event(Event::Complete(Completion::Finished));

    assert_eq!(state.active_conversation, selected);
    assert_eq!(state.request_conversation, Some(owner));
    assert_eq!(state.model, ModelLifecycle::Generating);
    assert!(state.queued_messages.is_empty());
    assert_eq!(state.input, "Active browsing draft");
    assert!(matches!(
        &state.attachment_notice,
        Some((notice, true)) if notice == "Selected file was too large"
    ));
    assert_eq!((state.composer_cursor, state.pending_cursor), cursor);
    assert!(!state.focus_composer);
    assert!(state.speaking);
    assert!(matches!(
        incoming.try_recv(),
        Ok(Command::Send { text, .. }) if text == "Owner queued prompt 2"
    ));
    assert!(incoming.try_recv().is_err());

    state.model_event(Event::Text("Owner answer 2".into()));
    state.model_event(Event::Complete(Completion::Finished));
    assert_eq!(state.model, ModelLifecycle::Ready);
    assert!(matches!(
        incoming.try_recv(),
        Ok(Command::RestoreChat(history)) if history.is_empty()
    ));
    assert_uninterrupted_readout(&mut state, &speech_commands, "Selected existing answer")
}

#[test]
fn deferred_hidden_queue_cannot_change_selected_worker_history() {
    let (mut state, commands, _events, _) = background();
    let selected = state.active_conversation;
    state.input = "Original question".into();
    state.queue_draft();
    state.new_chat();
    let hidden = state.active_conversation;
    // This draft is editable, but becomes empty during prompt compaction.
    let raw = " \u{feff}\r\n ";
    state.input = raw.into();
    state.queue_draft();
    state.switch_conversation(selected);
    state.model_event(Event::Complete(Completion::Finished));
    assert!(matches!(commands.try_recv(), Ok(Command::RestoreChat(history)) if history.is_empty()));
    assert!(matches!(commands.try_recv(), Ok(Command::Send { .. })));
    assert_eq!(state.request_conversation, Some(selected));
    assert!(!state.restore_history);

    state.model_event(Event::Reasoning("Reasoning".into()));
    state.model_event(Event::Text("Finished answer".into()));
    state.model_event(Event::Committed(completed_history()));
    state.model_event(Event::Complete(Completion::Finished));
    assert!(state.queue_paused);
    assert_eq!(state.model, ModelLifecycle::Ready);
    assert!(matches!(commands.try_recv(), Ok(Command::RestoreChat(history)) if history.is_empty()));
    assert!(matches!(
        commands.try_recv(), Ok(Command::RestoreChat(history)) if history == completed_history()
    ));
    assert!(commands.try_recv().is_err());
    let id = state.queued_messages[0].id;
    state.edit_queued_message(id);
    state.remove_queued_message(id);
    assert_eq!(state.queued_count_for(hidden), 1);
    assert!(state.input.is_empty());
    state.switch_conversation(hidden);
    state.edit_queued_message(id);
    assert_eq!(state.input, raw);
}

#[test]
fn cross_conversation_queue_restores_target_history_before_sending() {
    let (mut state, commands, _events, owner) = background();
    let selected = state.active_conversation;
    state.committed = vec![
        client::Message {
            role: "user",
            content: "Prior selected turn".into(),
            images: std::sync::Arc::default(),
            reasoning_content: None,
        },
        client::Message {
            role: "assistant",
            content: "Prior selected reply".into(),
            images: std::sync::Arc::default(),
            reasoning_content: None,
        },
    ];
    state.input = "Queued in selected".into();
    state.submit();
    assert_eq!(state.queued_messages.len(), 1);
    assert_eq!(state.input, "");
    assert!(commands.try_recv().is_err());

    state.model_event(Event::Text("Owner answer".into()));
    state.model_event(Event::Committed(completed_history()));
    state.model_event(Event::Complete(Completion::Finished));

    assert_eq!(state.model, ModelLifecycle::Generating);
    assert_eq!(state.request_conversation, Some(selected));
    assert!(state.queued_messages.is_empty());
    assert!(matches!(
        commands.try_recv(),
        Ok(Command::RestoreChat(history)) if history.len() == 2 && history[0].content.as_ref() == "Prior selected turn"
    ));
    assert!(matches!(
        commands.try_recv(),
        Ok(Command::Send { text, .. }) if text == "Queued in selected"
    ));
    assert!(commands.try_recv().is_err());

    state.switch_conversation(owner);
    assert_eq!(state.committed.len(), 2);
}

#[test]
fn non_finished_outcomes_pause_queue_without_replaying_items() {
    // 1. User Stop pauses queue and preserves items.
    {
        let (commands, incoming) = mpsc::channel();
        let (_events, incoming_events) = client::event_channel();
        let mut state = State::create(commands, incoming_events, None, None);
        state.preview = false;
        state.model = ModelLifecycle::Ready;
        state.input = "Turn 1".into();
        state.submit();
        assert!(matches!(incoming.try_recv(), Ok(Command::Send { .. })));
        state.input = "Queued follow-up".into();
        state.queue_draft();
        state.model_event(Event::Text("Partial".into()));
        state.stop_generation();
        assert!(matches!(incoming.try_recv(), Ok(Command::Stop)));
        assert!(state.queue_paused);
        state.model_event(Event::Stopping("Turn 1".into()));
        state.model_event(Event::Stopped);
        assert_eq!(state.model, ModelLifecycle::Ready);
        assert!(state.queue_paused);
        assert_eq!(state.queued_messages.len(), 1);
        assert!(matches!(
            incoming.try_recv(),
            Ok(Command::RestoreChat(history)) if history.len() == 2
        ));
        assert!(incoming.try_recv().is_err());

        state.send_next_queued_for_active();
        assert!(!state.queue_paused);
        assert!(state.queued_messages.is_empty());
        assert!(matches!(
            incoming.try_recv(),
            Ok(Command::Send { text, .. }) if text == "Queued follow-up"
        ));
    }

    // 2. TokenLimit pauses queue without auto-dispatching.
    {
        let (commands, incoming) = mpsc::channel();
        let (_events, incoming_events) = client::event_channel();
        let mut state = State::create(commands, incoming_events, None, None);
        state.preview = false;
        state.model = ModelLifecycle::Ready;
        state.input = "Turn 1".into();
        state.submit();
        assert!(matches!(incoming.try_recv(), Ok(Command::Send { .. })));
        state.input = "Queued follow-up".into();
        state.queue_draft();
        state.model_event(Event::Text("Capped".into()));
        state.model_event(Event::Committed(completed_history()));
        state.model_event(Event::Complete(Completion::TokenLimit));
        assert_eq!(state.model, ModelLifecycle::Ready);
        assert!(state.queue_paused);
        assert_eq!(state.queued_messages.len(), 1);
        assert!(incoming.try_recv().is_err());
    }

    // 3. Rejection, Retryable, and Failed pause queue and keep items across Ready.
    for outcome in [0, 1, 2] {
        let (commands, incoming) = mpsc::channel();
        let (_events, incoming_events) = client::event_channel();
        let mut state = State::create(commands, incoming_events, None, None);
        state.preview = false;
        state.model = ModelLifecycle::Ready;
        state.input = "Turn 1".into();
        state.submit();
        assert!(matches!(incoming.try_recv(), Ok(Command::Send { .. })));
        state.input = "Queued follow-up".into();
        state.queue_draft();
        match outcome {
            0 => state.model_event(Event::Rejected {
                message: "Too large".into(),
                text: "Turn 1".into(),
                retry_required: false,
            }),
            1 => state.model_event(Event::Retryable("Temporary teardown".into())),
            _ => state.model_event(Event::Failed("Fatal failure".into())),
        }
        assert!(state.queue_paused);
        assert_eq!(state.queued_messages.len(), 1);
        assert!(incoming.try_recv().is_err());
    }
}

#[test]
fn adding_a_followup_does_not_resume_an_interrupted_queue() {
    let (commands, incoming) = mpsc::channel();
    let (_events, incoming_events) = client::event_channel();
    let mut state = State::create(commands, incoming_events, None, None);
    state.preview = false;
    state.model = ModelLifecycle::Ready;
    state.input = "First question".into();
    state.submit();
    assert!(matches!(incoming.try_recv(), Ok(Command::Send { .. })));
    state.input = "First queued followup".into();
    state.queue_draft();
    state.model_event(Event::Rejected {
        message: "Context limit".into(),
        text: "First question".into(),
        retry_required: false,
    });
    assert!(state.queue_paused);

    state.input = "Original question".into();
    state.submit();
    assert!(matches!(incoming.try_recv(), Ok(Command::Send { .. })));
    state.input = "Second queued followup".into();
    state.queue_draft();
    state.model_event(Event::Reasoning("Reasoning".into()));
    state.model_event(Event::Text("Finished answer".into()));
    state.model_event(Event::Committed(completed_history()));
    state.model_event(Event::Complete(Completion::Finished));
    assert!(state.queue_paused);
    assert_eq!(state.queued_messages.len(), 2);
    assert!(incoming.try_recv().is_err());

    state.send_next_queued_for_active();
    assert!(!state.queue_paused);
    assert!(matches!(
        incoming.try_recv(),
        Ok(Command::Send { text, .. }) if text == "First queued followup"
    ));
    assert_eq!(state.queued_messages[0].text, "Second queued followup");
}

#[test]
fn queue_limit_vision_and_edit_preserve_drafts_and_attachments() {
    let (commands, incoming) = mpsc::channel();
    let (_events, incoming_events) = client::event_channel();
    let mut state = State::create(commands, incoming_events, None, None);
    state.preview = false;
    state.model = ModelLifecycle::Ready;
    state.vision_available = false;
    state.input = "Initial".into();
    state.submit();
    assert!(matches!(incoming.try_recv(), Ok(Command::Send { .. })));

    let png = crate::attachment_import::PrehashedPng::new(std::sync::Arc::from(vec![1, 2, 3, 4]));
    let media = crate::attachment_import::Attachment::Image {
        name: "photo.png".into(),
        width: 100,
        height: 100,
        data_url: "data:image/png;base64,AAAA".into(),
        thumbnail_png: png,
    };
    state.set_draft_attachments(vec![media]);
    state.queue_draft();
    assert!(state.queued_messages.is_empty());
    assert_eq!(state.draft_attachments.len(), 1);
    assert!(state.warning);

    state.set_draft_attachments(Vec::new());
    state.warning = false;
    for index in 1..=MAX_QUEUED_MESSAGES {
        state.input = format!("\tMessage {index} 雨🌱\r\n ");
        state.queue_draft();
        assert_eq!(state.input, "");
        assert_eq!(state.queued_messages.len(), index);
    }

    state.input = "Ninth message".into();
    state.queue_draft();
    assert_eq!(state.queued_messages.len(), MAX_QUEUED_MESSAGES);
    assert_eq!(state.input, "Ninth message");
    assert!(state.conversation_notice.is_some());

    let first_id = state.queued_messages[0].id;
    state.edit_queued_message(first_id);
    assert_eq!(state.queued_messages.len(), MAX_QUEUED_MESSAGES);
    assert_eq!(state.input, "Ninth message");

    state.input.clear();
    state.edit_queued_message(first_id);
    assert_eq!(state.input, "\tMessage 1 雨🌱\r\n ");
    assert_eq!(
        state.composer_cursor,
        Some(egui::text::CCursorRange::one(egui::text::CCursor::new(
            state.input.chars().count()
        )))
    );
    assert_eq!(state.queued_messages.len(), MAX_QUEUED_MESSAGES - 1);

    let second_id = state.queued_messages[0].id;
    state.remove_queued_message(second_id);
    assert_eq!(state.queued_messages.len(), MAX_QUEUED_MESSAGES - 2);

    state.clear_queued_messages_for_active();
    assert!(state.queued_messages.is_empty());
}

#[test]
fn deleting_conversation_prunes_its_queue_and_recovery_never_persists_queue() -> io::Result<()> {
    let (mut state, _commands, _events, owner) = background();
    let selected = state.active_conversation;
    state.input = "Queued in selected".into();
    state.queue_draft();
    state.switch_conversation(owner);
    state.input = "Queued in owner".into();
    state.queue_draft();
    assert_eq!(state.queued_messages.len(), 2);

    let bytes = state.workspace_bytes()?;
    let (commands2, incoming2) = mpsc::channel();
    let (_events2, incoming_events2) = client::event_channel();
    let mut restored = State::create(commands2, incoming_events2, None, None);
    restored.preview = false;
    restored.restore_workspace(&bytes)?;
    restored.model = ModelLifecycle::Ready;
    restored.restore_selected_history();
    assert!(restored.queued_messages.is_empty());
    assert!(matches!(incoming2.try_recv(), Ok(Command::RestoreChat(_))));
    assert!(incoming2.try_recv().is_err());

    state.remove_conversation(selected);
    assert_eq!(state.queued_messages.len(), 1);
    assert_eq!(state.queued_messages[0].conversation_id, owner);
    Ok(())
}

#[test]
fn context_limit_notice_stays_with_the_request_owner_until_its_next_send() {
    let (mut state, commands, _events, owner) = background();
    state.model_event(Event::HistoryLimited);
    state.model_event(Event::Text("Finished answer".into()));
    state.model_event(Event::Complete(Completion::Finished));
    state.model_event(Event::HistoryLimited);
    assert!(!state.transcript.history_limited);
    assert!(matches!(commands.try_recv(), Ok(Command::RestoreChat(_))));
    state.switch_conversation(owner);
    assert!(state.transcript.history_limited);
    assert!(matches!(commands.try_recv(), Ok(Command::RestoreChat(_))));
    state.submit();
    assert!(!state.transcript.history_limited);
    assert!(matches!(commands.try_recv(), Ok(Command::Send { .. })));
}

#[test]
fn stop_and_opt_out_toggling_mid_background_reply_preserves_ownership_and_erasure() -> io::Result<()>
{
    // Part A: Controlled recovery verifies Stop + rapid opt-out toggling mid-background-reply
    // never lets late model events or stale save/erase acks clear deletion intent.
    {
        let (mut state, commands, _events, owner) = background();
        let selected = state.active_conversation;
        let (store, controlled) = crate::recovery::Recovery::controlled();
        state.recovery = Some(store);
        state.save_conversations = true;

        state.model_event(Event::Text("Partial background".into()));

        state.save_conversations = false;
        state.conversation_saving_changed();
        assert!(state.recovery_erase_pending && state.recovery_flush_now && !state.recovery_dirty);
        state.poll_recovery();
        let first_erase = controlled.next_completion()?;
        assert!(matches!(first_erase, crate::recovery::Event::Erased(_)));

        // Re-enable briefly, queue a mid-reply save, then opt back out and Stop mid-reply.
        state.save_conversations = true;
        state.conversation_saving_changed();
        state.poll_recovery();
        let mid_save = controlled.next_completion()?;
        assert!(matches!(mid_save, crate::recovery::Event::Saved(_)));

        state.save_conversations = false;
        state.conversation_saving_changed();
        state.stop_generation();
        assert!(matches!(commands.try_recv(), Ok(Command::Stop)));
        state.model_event(Event::Text("Ignored after Stop".into()));
        state.model_event(Event::Stopping("Original question".into()));
        state.model_event(Event::Stopped);
        assert!(!state.save_conversations);
        assert!(state.recovery_erase_pending);

        state.poll_recovery();
        let final_erase = controlled.next_completion()?;
        assert!(matches!(final_erase, crate::recovery::Event::Erased(_)));

        controlled.complete(first_erase)?;
        state.poll_recovery();
        assert!(state.recovery_erase_pending);
        controlled.complete(mid_save)?;
        state.poll_recovery();
        assert!(state.recovery_erase_pending);
        controlled.complete(final_erase)?;
        state.poll_recovery();
        assert!(!state.recovery_erase_pending);
        assert!(!state.save_conversations);
        assert!(state.recovery_notice.contains("removed"));

        // Even after elapsed autosave interval with `recovery_dirty` set by model events,
        // opted-out state must never enqueue a Save.
        state.last_recovery_save = Instant::now()
            .checked_sub(Duration::from_secs(3))
            .unwrap_or_else(Instant::now);
        state.poll_recovery();
        drop(controlled);

        assert_eq!(state.model, ModelLifecycle::Ready);
        assert_eq!(state.active_conversation, selected);
        assert_eq!(state.input, "Browsing draft 🌱");
        assert!(state.transcript.messages.is_empty() && state.committed.is_empty());
        assert!(matches!(
            commands.try_recv(),
            Ok(Command::RestoreChat(history)) if history.is_empty()
        ));

        state.switch_conversation(owner);
        assert_eq!(state.input, "Owner's next draft");
        assert_eq!(state.committed.len(), 2);
        assert_eq!(state.committed[1].content.as_ref(), "Partial background");
        assert!(state.transcript.latest_interrupted(&state.committed));
        assert!(matches!(
            commands.try_recv(),
            Ok(Command::RestoreChat(history)) if history.len() == 2
        ));
        assert!(commands.try_recv().is_err());
    }

    // Part B: Real DPAPI recovery erases existing artifacts and stays opted out across Stop + close.
    let directory = crate::test_directory("bg-stop-optout")?;
    let primary = directory.join("chat-recovery.dpapi");
    let backup = directory.join("chat-recovery.backup.dpapi");
    let preserved = directory.join("chat-recovery.preserved.dpapi");

    {
        let (commands, _incoming) = mpsc::channel();
        let (_events, incoming_events) = client::event_channel();
        let mut initial = State::create(commands, incoming_events, None, None);
        initial.attach_recovery(crate::recovery::Recovery::open(&directory));
        initial.memory.persistent_instructions = "Keep canon.".to_owned();
        initial.recovery_dirty = true;
        drop(initial);
        assert!(primary.exists());
    }

    {
        let (commands, incoming) = mpsc::channel();
        let (_events, incoming_events) = client::event_channel();
        let mut state = State::create(commands, incoming_events, None, None);
        state.attach_recovery(crate::recovery::Recovery::open(&directory));
        assert!(state.save_conversations);
        assert_eq!(state.memory.persistent_instructions, "Keep canon.");
        state.preview = false;
        state.model = ModelLifecycle::Ready;
        state.input = "Original question".into();
        state.submit();
        assert!(matches!(incoming.try_recv(), Ok(Command::Send { .. })));
        let owner = state.active_conversation;
        state.new_chat();
        assert_ne!(state.active_conversation, owner);
        state.input = "Browsing draft 🌱".into();
        state.model_event(Event::Text("Partial background".into()));

        state.save_conversations = false;
        state.conversation_saving_changed();
        state.stop_generation();
        assert!(matches!(incoming.try_recv(), Ok(Command::Stop)));
        state.model_event(Event::Stopping("Original question".into()));
        state.model_event(Event::Stopped);
        assert!(!state.save_conversations && state.recovery_erase_pending);
        drop(state);
    }

    assert!(!primary.exists());
    assert!(!backup.exists());
    assert!(!preserved.exists());

    {
        let (commands, _incoming) = mpsc::channel();
        let (_events, incoming_events) = client::event_channel();
        let mut reopened = State::create(commands, incoming_events, None, None);
        reopened.attach_recovery(crate::recovery::Recovery::open(&directory));
        assert!(!reopened.save_conversations);
        assert!(reopened.memory.is_default_empty());
        assert!(reopened.committed.is_empty());
        assert!(reopened.input.is_empty());
        drop(reopened);
    }

    for name in [
        "chat-recovery.dpapi",
        "chat-recovery.backup.dpapi",
        "chat-recovery.preserved.dpapi",
        "chat-recovery.lock",
    ] {
        let path = directory.join(name);
        if path.exists() {
            std::fs::remove_file(path)?;
        }
    }
    std::fs::remove_dir(directory)
}
