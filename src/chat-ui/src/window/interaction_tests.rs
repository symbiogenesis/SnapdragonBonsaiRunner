//! Real egui input/accessibility regressions with inert backend channels.
//! GPU rendering is opt-in and writes captures only to validated external storage.
use super::*;
use egui_kittest::{
    Harness,
    kittest::{NodeT as _, Queryable as _},
};
use std::{fs, path::PathBuf, sync::Arc};

const QUESTION: &str = "I have a few ideas for a short story, but I am not sure where to start.";
const ANSWER: &str = "Start with the moment something changes.\n\nA quiet bookshop receives a letter addressed to someone who has never existed. Its owner recognizes the handwriting as their own.\n\nWhat draws you in more: the mystery of the letter, or the person who finds it?";

struct Fixture {
    app: State,
    commands: Receiver<Command>,
    _events: client::EventSender,
}

impl Fixture {
    fn new(seeded: bool) -> Self {
        let (commands, incoming) = mpsc::channel();
        let (events, incoming_events) = client::event_channel();
        let mut app = State::create(commands, incoming_events, None, None);
        app.preview = false;
        app.model = ModelLifecycle::Ready;
        app.status = "Ready when you are.".to_owned();
        if seeded {
            app.transcript.push(Role::User, QUESTION.to_owned());
            app.transcript.push(Role::Assistant, ANSWER.to_owned());
            app.transcript.remove_empty_response();
            app.last_answer = ANSWER.to_owned();
            app.answer_complete = true;
        }
        Self {
            app,
            commands: incoming,
            _events: events,
        }
    }
}

fn harness(size: [f32; 2], seeded: bool) -> Harness<'static, Fixture> {
    Harness::builder()
        .with_size(size)
        // Newly revealed nested controls need six style-settlement frames in
        // egui 0.37. Keep a finite allowance while preserving repaint checks.
        .with_max_steps(8)
        .with_theme(egui::Theme::Dark)
        .with_context_setup(configure_test_context)
        .build_ui_state(
            |ui, fixture: &mut Fixture| {
                fixture.app.handle_input_shortcuts(ui.ctx());
                fixture.app.draw(ui);
            },
            Fixture::new(seeded),
        )
}

fn open_sidebar(chat: &mut Harness<'_, Fixture>, size: [f32; 2]) {
    if size[0] < 900.0 {
        chat.get_by_role_and_label(egui::Role::Button, "Conversation menu")
            .click();
        chat.run();
    }
}

fn request_conversation_deletion(chat: &mut Harness<'_, Fixture>, title: &str) {
    chat.get_by_role_and_label(egui::Role::Button, &format!("Actions for {title}"))
        .click();
    chat.run();
    chat.get_by_role_and_label(egui::Role::Button, "Delete")
        .click();
    chat.run();
    assert!(
        chat.get_by_label("Delete conversation?")
            .rect()
            .is_positive()
    );
}

#[test]
fn conversation_deletion_confirms_with_one_pointer_click_after_repeated_reopening() {
    for size in [[1180.0, 860.0], [620.0, 640.0]] {
        let mut chat = harness(size, false);
        for cycle in 0..3 {
            let id = chat.state().app.active_conversation;
            let title = format!("Conversation {cycle}");
            chat.state_mut().app.conversations[0].title = title.clone();
            chat.state_mut().app.input = format!("Unsent draft {cycle}");
            chat.run();
            // The narrow drawer closes when the confirmation dialog opens.
            // Each repeated deletion must enter through navigation again.
            open_sidebar(&mut chat, size);
            request_conversation_deletion(&mut chat, &title);
            assert_eq!(chat.state().app.delete_conversation, Some(id));
            // Node::click sends pointer movement, press and release; AccessKit
            // activation would bypass the hit testing this regression covers.
            chat.get_by_role_and_label(egui::Role::Button, "Delete conversation")
                .click();
            chat.run();
            assert_eq!(chat.state().app.delete_conversation, None);
            assert_ne!(chat.state().app.active_conversation, id);
            assert_eq!(chat.state().app.conversations.len(), 1);
            assert!(
                chat.state()
                    .app
                    .conversations
                    .iter()
                    .all(|item| item.id != id)
            );
            assert_eq!(chat.state().app.input, "");
            assert!(matches!(
                chat.state().commands.try_recv(),
                Ok(Command::NewChat)
            ));
            assert!(chat.state().commands.try_recv().is_err());
        }
    }
}

#[test]
fn conversation_deletion_cancel_and_escape_preserve_the_target_and_unsent_draft() {
    for size in [[1180.0, 860.0], [620.0, 640.0]] {
        let mut chat = harness(size, false);
        let id = chat.state().app.active_conversation;
        chat.state_mut().app.conversations[0].title = "A draft to keep".to_owned();
        chat.state_mut().app.input = "Keep this unsent text.\nAnd this line.".to_owned();
        chat.run();
        for escape in [false, true] {
            open_sidebar(&mut chat, size);
            request_conversation_deletion(&mut chat, "A draft to keep");
            if escape {
                chat.key_press(egui::Key::Escape);
            } else {
                chat.get_by_role_and_label(egui::Role::Button, "Keep conversation")
                    .click();
            }
            chat.run();
            assert_eq!(chat.state().app.delete_conversation, None);
            assert_eq!(chat.state().app.active_conversation, id);
            assert_eq!(chat.state().app.conversations.len(), 1);
            assert_eq!(
                chat.state().app.input,
                "Keep this unsent text.\nAnd this line."
            );
            assert!(chat.state().commands.try_recv().is_err());
        }
    }
}

#[test]
fn conversation_actions_delete_an_inactive_row_without_switching_the_active_draft() {
    for size in [[1180.0, 860.0], [620.0, 640.0]] {
        let mut chat = harness(size, false);
        let inactive = chat.state().app.active_conversation;
        chat.state_mut().app.conversations[0].title = "Saved conversation".to_owned();
        chat.state_mut().app.new_chat();
        assert!(matches!(
            chat.state().commands.try_recv(),
            Ok(Command::NewChat)
        ));
        let active = chat.state().app.active_conversation;
        chat.state_mut().app.conversations[0].title = "Current conversation".to_owned();
        chat.state_mut().app.input = "Continue this draft".to_owned();
        open_sidebar(&mut chat, size);
        chat.run();
        request_conversation_deletion(&mut chat, "Saved conversation");
        assert_eq!(chat.state().app.delete_conversation, Some(inactive));
        chat.get_by_role_and_label(egui::Role::Button, "Delete conversation")
            .click();
        chat.run();
        assert_eq!(chat.state().app.active_conversation, active);
        assert_eq!(chat.state().app.input, "Continue this draft");
        assert_eq!(chat.state().app.conversations.len(), 1);
        assert_eq!(chat.state().app.conversations[0].id, active);
        assert!(chat.state().commands.try_recv().is_err());
    }
}

#[test]
fn streaming_read_aloud_control_is_available_during_generation_and_stops_audio() -> io::Result<()> {
    for size in [[1180.0, 960.0], [620.0, 800.0]] {
        let mut chat = harness(size, true);
        let (session, _commands) = speech::Session::fixture()?;
        chat.state_mut().app.speech = Some(session);
        chat.state_mut().app.speech_output = true;
        chat.state_mut().app.transcript.messages[1].body = Arc::new("Older answer.".into());
        // AccessKit focus requests use the previous frame's focusable widgets.
        // Publish the newly enabled checkbox before asking it to take focus.
        chat.run();
        chat.get_by_role_and_label(egui::Role::CheckBox, "Read Aloud")
            .focus();
        chat.run();
        assert!(
            chat.get_by_role_and_label(egui::Role::CheckBox, "Read Aloud")
                .is_focused()
        );
        chat.key_press(egui::Key::Space);
        chat.run();
        assert!(chat.state().app.streaming_read_aloud);
        chat.state_mut().app.input = "Next answer".to_owned();
        chat.state_mut().app.submit();
        chat.state_mut()
            .app
            .model_event(Event::Text("Live answer.".to_owned()));
        chat.run_steps(2);
        assert!(chat.state().app.model.is_generating() && chat.state().app.streaming_active);
        chat.get_by_role_and_label(egui::Role::Button, "Stop speech")
            .click();
        chat.run_steps(2);
        assert!(!chat.state().app.speaking);
        assert!(chat.state().app.model.is_generating() && chat.state().app.streaming_read_aloud);
        chat.get_all_by_role_and_label(egui::Role::Button, "Read this response aloud")
            .next()
            .ok_or_else(|| io::Error::other("Missing older response speaker"))?
            .click();
        chat.run_steps(2);
        assert_eq!(
            chat.state().app.speaking_message,
            Some(chat.state().app.transcript.messages[1].id)
        );
        chat.get_by_role_and_label(egui::Role::CheckBox, "Read Aloud")
            .click();
        chat.run_steps(2);
        assert!(!chat.state().app.streaming_read_aloud);
        assert!(chat.state().app.speaking);
    }
    Ok(())
}

#[test]
fn compact_message_headers_keep_short_exchanges_and_actions_visible() -> io::Result<()> {
    for size in [[1180.0, 860.0], [620.0, 640.0]] {
        let mut chat = harness(size, false);
        chat.state_mut()
            .app
            .transcript
            .push(Role::User, "A short prompt.".to_owned());
        chat.state_mut()
            .app
            .transcript
            .push(Role::Assistant, "A short response.".to_owned());
        chat.state_mut().app.transcript.remove_empty_response();
        chat.state_mut().app.transcript.messages[1].interrupted = true;
        chat.state_mut()
            .app
            .transcript
            .push(Role::User, "A follow-up.".to_owned());
        chat.run();
        let prompt = chat.get_by_label("A short prompt.").rect();
        let answer = chat.get_by_label("A short response.").rect();
        let followup = chat.get_by_label("A follow-up.").rect();
        // A short exchange should leave room to read and write at minimum size,
        // without an empty speech footer separating the answer from its followup.
        assert!(followup.bottom() - prompt.top() < 230.0);
        assert!(followup.top() - answer.bottom() < 100.0);
        assert!(
            followup.bottom()
                < chat
                    .get_by_role_and_label(egui::Role::MultilineTextInput, "Message")
                    .rect()
                    .top()
        );
        let speaker = chat
            .get_by_role_and_label(egui::Role::Button, "Read this response aloud")
            .rect();
        let interrupted = chat.get_by_label("Interrupted").rect();
        assert!(interrupted.right() < speaker.left());
        assert!(speaker.bottom() <= answer.top());
        let copy_rects: Vec<egui::Rect> = chat
            .get_all_by_role_and_label(egui::Role::Button, "Copy")
            .map(|button| {
                let rect = button.rect();
                assert!((rect.width() - 32.0).abs() < 0.5);
                assert!((rect.height() - 32.0).abs() < 0.5);
                assert!(rect.left() >= 0.0 && rect.right() <= size[0]);
                assert!(!rect.intersects(speaker));
                rect
            })
            .collect();
        let action = chat
            .get_by_role_and_label(egui::Role::Button, "Actions for message 2")
            .rect();
        let assistant_copy = copy_rects[1];
        assert!((assistant_copy.height() - speaker.height()).abs() < 0.5);
        assert!((speaker.height() - action.height()).abs() < 0.5);
        assert!((assistant_copy.width() - speaker.width()).abs() < 0.5);
        assert!((speaker.width() - action.width()).abs() < 0.5);
        assert!((assistant_copy.center().y - speaker.center().y).abs() < 0.5);
        assert!((speaker.center().y - action.center().y).abs() < 0.5);
        let gap_left = assistant_copy.left() - speaker.right();
        let gap_right = action.left() - assistant_copy.right();
        assert!((gap_left - 2.0).abs() < 0.5, "gap_left={gap_left}");
        assert!((gap_right - 2.0).abs() < 0.5, "gap_right={gap_right}");
        assert!(assistant_copy.left() >= speaker.right());
        assert!(action.left() >= assistant_copy.right());
        assert!(action.right() <= size[0]);
        if let Some(value) = std::env::var_os("BONSAI_UI_CAPTURE_DIRECTORY") {
            let directory = capture_directory(value)?;
            fs::create_dir_all(&directory)?;
            let name = if size[0] < 900.0 {
                "messages-narrow.png"
            } else {
                "messages-wide.png"
            };
            chat.render()
                .map_err(io::Error::other)?
                .save(directory.join(name))
                .map_err(io::Error::other)?;
        }
    }
    Ok(())
}

#[test]
fn response_speakers_stay_in_bubbles_and_support_keyboard_play_and_stop() -> io::Result<()> {
    for size in [[1180.0, 960.0], [620.0, 800.0]] {
        let mut chat = harness(size, true);
        chat.state_mut()
            .app
            .transcript
            .append("Private reasoning", true);
        chat.run();
        assert!(
            chat.query_by_role_and_label(egui::Role::Button, "Read aloud")
                .is_none()
        );
        let body = chat.get_by_label(ANSWER).rect();
        let speaker = chat
            .get_by_role_and_label(egui::Role::Button, "Read this response aloud")
            .rect();
        assert!(speaker.bottom() <= body.top());
        assert!(speaker.center().x > body.center().x);
        assert!(
            speaker.bottom()
                < chat
                    .get_by_role_and_label(egui::Role::MultilineTextInput, "Message")
                    .rect()
                    .top()
        );
        chat.get_by_role_and_label(egui::Role::Button, "Show thinking")
            .click();
        chat.run();
        let speaker = chat
            .get_by_role_and_label(egui::Role::Button, "Read this response aloud")
            .rect();
        let reasoning = chat.get_by_label("Private reasoning").rect();
        assert!(
            speaker.bottom() <= body.top() && reasoning.top() > body.bottom(),
            "Speaker {speaker:?} overlaps reasoning {reasoning:?} at {size:?}"
        );
        assert!(
            chat.get_by_role_and_label(egui::Role::Button, "Read this response aloud")
                .accesskit_node()
                .is_disabled()
        );
        assert!(!chat.state().app.dictation_requested);
        let (session, _commands) = speech::Session::fixture()?;
        chat.state_mut().app.speech = Some(session);
        chat.state_mut().app.speech_output = true;
        chat.run();
        chat.get_by_role_and_label(egui::Role::Button, "Read this response aloud")
            .focus();
        chat.run();
        chat.key_press(egui::Key::Space);
        chat.run_steps(2);
        assert!(chat.state().app.speaking);
        assert_eq!(
            chat.state().app.speaking_message,
            Some(chat.state().app.transcript.messages[1].id)
        );
        chat.get_by_role_and_label(egui::Role::Button, "Stop reading this response")
            .click();
        chat.run();
        assert!(!chat.state().app.speaking);
        assert_eq!(chat.state().app.speaking_message, None);
    }
    Ok(())
}

#[test]
fn speech_controls_follow_speech_readiness_independently_of_chat_readiness() -> io::Result<()> {
    let mut chat = harness([1180.0, 960.0], true);
    let (session, _commands) = speech::Session::fixture()?;
    chat.state_mut().app.speech = Some(session);
    for model in [ModelLifecycle::Preparing, ModelLifecycle::Ready] {
        chat.state_mut().app.model = model;
        for output in [false, true] {
            chat.state_mut()
                .app
                .speech_event(speech::Event::Capabilities {
                    input: false,
                    output,
                });
            chat.run();
            for (role, label) in [
                (egui::Role::Button, "Read this response aloud"),
                (egui::Role::CheckBox, "Read Aloud"),
            ] {
                assert_eq!(
                    chat.get_by_role_and_label(role, label)
                        .accesskit_node()
                        .is_disabled(),
                    !output
                );
            }
        }
    }
    Ok(())
}

#[test]
fn response_speakers_play_the_clicked_bubble_in_a_multi_answer_conversation() -> io::Result<()> {
    let mut chat = harness([1180.0, 960.0], false);
    let (session, _commands) = speech::Session::fixture()?;
    chat.state_mut().app.speech = Some(session);
    chat.state_mut().app.speech_output = true;
    chat.state_mut()
        .app
        .transcript
        .push(Role::User, "A question".to_owned());
    chat.state_mut()
        .app
        .transcript
        .push(Role::Assistant, "An older answer".to_owned());
    chat.state_mut().app.transcript.remove_empty_response();
    chat.state_mut()
        .app
        .transcript
        .push(Role::Assistant, "A newer answer".to_owned());
    chat.state_mut().app.transcript.remove_empty_response();
    chat.run_steps(8);
    assert_eq!(
        chat.get_all_by_role_and_label(egui::Role::Button, "Read this response aloud")
            .count(),
        2
    );
    if let Some(speaker) = chat
        .get_all_by_role_and_label(egui::Role::Button, "Read this response aloud")
        .next()
    {
        speaker.click();
    }
    chat.run_steps(8);
    assert_eq!(
        chat.state().app.speaking_message,
        Some(chat.state().app.transcript.messages[1].id)
    );
    chat.get_by_role_and_label(egui::Role::Button, "Read this response aloud")
        .click();
    chat.run_steps(8);
    assert_eq!(
        chat.state().app.speaking_message,
        Some(chat.state().app.transcript.messages[2].id)
    );
    assert_eq!(
        chat.get_all_by_role_and_label(egui::Role::Button, "Stop reading this response")
            .count(),
        1
    );
    Ok(())
}

#[test]
fn thinking_setting_defaults_off_reaches_next_turn_and_locks_while_busy() {
    let mut chat = harness([1180.0, 960.0], false);
    assert!(!chat.state().app.enable_thinking);
    chat.state_mut().app.show_settings = true;
    chat.run();
    chat.get_by_role_and_label(egui::Role::CheckBox, "Thinking")
        .click();
    chat.run();
    assert!(chat.state().app.enable_thinking);
    assert!(chat.state().app.recovery_dirty);
    chat.state_mut().app.show_settings = false;
    chat.state_mut().app.input = "A story about a garden".to_owned();
    chat.state_mut().app.submit();
    assert!(matches!(
        chat.state().commands.try_recv(),
        Ok(Command::Send {
            enable_thinking: true,
            ..
        })
    ));
    chat.state_mut().app.show_settings = true;
    chat.run();
    chat.get_by_role_and_label(egui::Role::CheckBox, "Thinking")
        .click();
    chat.run();
    assert!(chat.state().app.enable_thinking);
    chat.state_mut().app.model = ModelLifecycle::Ready;
    chat.run();
    chat.get_by_role_and_label(egui::Role::CheckBox, "Thinking")
        .click();
    chat.run();
    assert!(!chat.state().app.enable_thinking);
    chat.state_mut().app.show_settings = false;
    chat.state_mut().app.input = "Another garden story".to_owned();
    chat.state_mut().app.submit();
    assert!(matches!(
        chat.state().commands.try_recv(),
        Ok(Command::Send {
            enable_thinking: false,
            ..
        })
    ));
}

#[test]
fn daisyrose_settings_toggle_and_slider_default_off_and_reach_next_turn() {
    let mut chat = harness([1180.0, 960.0], false);
    assert!(!chat.state().app.daisyrose_available);
    assert!(!chat.state().app.daisyrose_enabled);
    assert!((chat.state().app.daisyrose_scale - 0.0).abs() < f32::EPSILON);

    chat.state_mut().app.daisyrose_available = true;
    chat.state_mut().app.show_settings = true;
    chat.run();
    chat.get_by_role_and_label(egui::Role::DisclosureTriangle, "Advanced response controls")
        .scroll_to_me();
    chat.run();
    chat.get_by_role_and_label(egui::Role::DisclosureTriangle, "Advanced response controls")
        .click();
    chat.run();
    chat.get_by_role_and_label(egui::Role::CheckBox, "Enable DaisyRose adapter")
        .scroll_to_me();
    chat.run();
    chat.get_by_role_and_label(egui::Role::CheckBox, "Enable DaisyRose adapter")
        .click();
    chat.run();
    assert!(chat.state().app.daisyrose_enabled);

    chat.get_by_role_and_label(egui::Role::Slider, "DaisyRose scale")
        .scroll_to_me();
    chat.run();
    chat.get_by_role_and_label(egui::Role::Slider, "DaisyRose scale")
        .focus();
    chat.run();
    chat.key_press(egui::Key::ArrowRight);
    chat.run();
    chat.key_press(egui::Key::ArrowRight);
    chat.run();
    let selected = chat.state().app.daisyrose_scale;
    assert!((selected - 0.2).abs() < 0.01);

    chat.state_mut().app.show_settings = false;
    chat.state_mut().app.input = "Test DaisyRose turn".to_owned();
    chat.state_mut().app.submit();
    assert!(matches!(
        chat.state().commands.try_recv(),
        Ok(Command::Send { daisyrose_scale, .. })
            if (daisyrose_scale - selected).abs() < f32::EPSILON
    ));
}

#[test]
fn daisyrose_promoted_readiness_enables_fresh_and_new_conversations_without_clobbering_saved()
-> io::Result<()> {
    let mut chat = harness([1180.0, 960.0], false);
    chat.state_mut().app.model = ModelLifecycle::Preparing;
    chat.state_mut()
        .app
        .model_event(Event::DaisyRoseAvailable(client::DaisyRoseReadiness {
            available: true,
            default_scale_tenths: 10,
            max_rank: Some(16),
            fingerprint: Some("1b850494b875".to_owned()),
        }));
    chat.state_mut().app.model_event(Event::Ready);
    chat.run();

    assert!(chat.state().app.daisyrose_available);
    assert_eq!(chat.state().app.daisyrose_max_rank, Some(16));
    assert_eq!(
        chat.state().app.daisyrose_fingerprint.as_deref(),
        Some("1b850494b875")
    );
    assert!(chat.state().app.daisyrose_enabled);
    assert!((chat.state().app.daisyrose_scale - 1.0).abs() < f32::EPSILON);

    chat.state_mut().app.input = "Promoted default turn".to_owned();
    chat.state_mut().app.submit();
    assert!(matches!(
        chat.state().commands.try_recv(),
        Ok(Command::Send { daisyrose_scale, .. })
            if (daisyrose_scale - 1.0).abs() < f32::EPSILON
    ));

    chat.state_mut().app.show_settings = true;
    chat.run();
    chat.get_by_role_and_label(egui::Role::DisclosureTriangle, "Advanced response controls")
        .scroll_to_me();
    chat.run();
    chat.get_by_role_and_label(egui::Role::DisclosureTriangle, "Advanced response controls")
        .click();
    chat.run();
    let default_hint =
        chat.get_by_label("0 disables contribution. Default: 1.0. Applies to your next response.");
    default_hint.scroll_to_me();
    chat.run();
    assert!(
        chat.get_by_label("0 disables contribution. Default: 1.0. Applies to your next response.")
            .rect()
            .is_positive()
    );
    let loaded_label = chat.get_by_label("Loaded: rank \u{2264}16 · 1b850494b875");
    loaded_label.scroll_to_me();
    chat.run();
    assert!(
        chat.get_by_label("Loaded: rank \u{2264}16 · 1b850494b875")
            .rect()
            .is_positive()
    );
    chat.state_mut().app.show_settings = false;
    chat.run();

    chat.state_mut().app.new_chat();
    assert!(chat.state().app.daisyrose_enabled);
    assert!((chat.state().app.daisyrose_scale - 1.0).abs() < f32::EPSILON);

    // Tight-RAM shedding on restart marks DaisyRose unavailable and clears identity metadata.
    chat.state_mut().app.model = ModelLifecycle::Retryable;
    chat.state_mut().app.retry();
    assert!(matches!(
        chat.state().commands.try_recv(),
        Ok(Command::Retry)
    ));
    assert!(!chat.state().app.daisyrose_available);
    assert_eq!(chat.state().app.daisyrose_max_rank, None);
    assert_eq!(chat.state().app.daisyrose_fingerprint, None);
    chat.state_mut().app.model_event(Event::Starting);
    chat.state_mut().app.model_event(Event::DaisyRoseAvailable(
        client::DaisyRoseReadiness::default(),
    ));
    chat.state_mut().app.model_event(Event::Ready);
    assert!(!chat.state().app.daisyrose_available);
    assert_eq!(chat.state().app.daisyrose_max_rank, None);
    assert_eq!(chat.state().app.daisyrose_fingerprint, None);
    assert!((chat.state().app.effective_daisyrose_scale() - 0.0).abs() < f32::EPSILON);
    chat.state_mut().app.new_chat();
    assert!(!chat.state().app.daisyrose_enabled);
    assert!((chat.state().app.effective_daisyrose_scale() - 0.0).abs() < f32::EPSILON);

    // Teardown via ModelStopped also clears DaisyRose availability and metadata.
    chat.state_mut().app.model = ModelLifecycle::Preparing;
    chat.state_mut()
        .app
        .model_event(Event::DaisyRoseAvailable(client::DaisyRoseReadiness {
            available: true,
            default_scale_tenths: 10,
            max_rank: Some(16),
            fingerprint: Some("1b850494b875".to_owned()),
        }));
    chat.state_mut().app.model_event(Event::Ready);
    assert_eq!(chat.state().app.daisyrose_max_rank, Some(16));
    assert_eq!(
        chat.state().app.daisyrose_fingerprint.as_deref(),
        Some("1b850494b875")
    );
    chat.state_mut().app.model = ModelLifecycle::StoppingModel;
    chat.state_mut().app.model_event(Event::ModelStopped);
    assert!(!chat.state().app.daisyrose_available);
    assert_eq!(chat.state().app.daisyrose_max_rank, None);
    assert_eq!(chat.state().app.daisyrose_fingerprint, None);

    // Restoring a saved or legacy conversation before promoted readiness preserves disabled state,
    // while new conversations still initialize to the promoted default.
    let mut source = Fixture::new(false);
    source.app.daisyrose_enabled = false;
    source.app.daisyrose_scale = 0.0;
    let saved_bytes = source.app.workspace_bytes()?;
    let mut legacy: serde_json::Value =
        serde_json::from_slice(&saved_bytes).map_err(io::Error::other)?;
    let active = legacy["active"]
        .as_object_mut()
        .ok_or_else(|| io::Error::other("active object"))?;
    active.remove("daisyrose_enabled");
    active.remove("daisyrose_scale");
    let legacy_bytes = serde_json::to_vec(&legacy).map_err(io::Error::other)?;

    for bytes in [saved_bytes, legacy_bytes] {
        let mut restored = Fixture::new(false);
        restored.app.model = ModelLifecycle::Preparing;
        restored.app.restore_workspace(&bytes)?;
        restored
            .app
            .model_event(Event::DaisyRoseAvailable(client::DaisyRoseReadiness {
                available: true,
                default_scale_tenths: 10,
                ..client::DaisyRoseReadiness::default()
            }));
        restored.app.model_event(Event::Ready);
        assert!(!restored.app.daisyrose_enabled);
        assert!((restored.app.daisyrose_scale - 0.0).abs() < f32::EPSILON);
        assert!((restored.app.effective_daisyrose_scale() - 0.0).abs() < f32::EPSILON);

        restored.app.new_chat();
        assert!(restored.app.daisyrose_enabled);
        assert!((restored.app.daisyrose_scale - 1.0).abs() < f32::EPSILON);
        assert!((restored.app.effective_daisyrose_scale() - 1.0).abs() < f32::EPSILON);
    }
    Ok(())
}

#[test]
fn weight_edit_controls_bypass_and_restore_all_loaded_slots_without_resetting_the_draft() {
    let mut app = Fixture::new(false).app;
    app.input = "Keep this draft".to_owned();
    app.model = ModelLifecycle::Preparing;
    app.model_event(Event::DaisyRoseAvailable(client::DaisyRoseReadiness {
        available: true,
        default_scale_tenths: 10,
        max_rank: Some(16),
        fingerprint: Some("a".repeat(12)),
    }));
    app.model_event(Event::ExtraAdaptersAvailable(vec![
        client::ExtraAdapterReadiness {
            slot_id: 1,
            max_rank: 4,
            fingerprint: "b".repeat(64),
        },
    ]));
    app.model_event(Event::ResidualProjectionAvailable(
        client::ResidualProjectionReadiness {
            available: true,
            is_v2: true,
            default_enabled: true,
            default_scale_tenths: 10,
            default_norm_preserving: false,
            threshold_supported: false,
            fingerprint: Some("c".repeat(12)),
        },
    ));
    app.model_event(Event::CompactedFfnActive(true));
    app.model_event(Event::Ready);
    app.extra_lora_states[0].scale = 0.7;
    app.residual_projection.layer_min = Some(5);
    app.residual_projection.layer_max = Some(8);
    app.bypass_weight_edits();
    assert_eq!(app.effective_daisyrose_scale(), 0.0);
    assert_eq!(app.effective_extra_loras()[0].scale, 0.0);
    assert_eq!(app.effective_residual_projection().scale, 0.0);
    assert_eq!(app.extra_lora_states[0].scale, 0.7);
    app.restore_weight_edit_defaults();
    assert_eq!(app.effective_daisyrose_scale(), 1.0);
    assert_eq!(app.effective_extra_loras()[0].scale, 1.0);
    let steering = app.effective_residual_projection();
    assert_eq!(steering.scale, 1.0);
    assert!(!steering.norm_preserving);
    assert!(steering.layer_min.is_none() && steering.layer_max.is_none());
    assert!(app.compacted_ffn_active);
    assert_eq!(app.input, "Keep this draft");
}

#[test]
fn weight_edit_drafts_parked_before_readiness_get_the_selected_bundle_on_first_send() {
    let mut fixture = Fixture::new(false);
    let app = &mut fixture.app;
    app.model = ModelLifecycle::Preparing;
    let parked = app.active_conversation;
    app.input = "Draft from setup".into();
    app.new_chat();
    app.model_event(Event::DaisyRoseAvailable(client::DaisyRoseReadiness {
        available: true,
        default_scale_tenths: 10,
        max_rank: Some(16),
        fingerprint: Some("a".repeat(64)),
    }));
    app.model_event(Event::ResidualProjectionAvailable(
        client::ResidualProjectionReadiness {
            available: true,
            is_v2: true,
            default_enabled: true,
            default_scale_tenths: 10,
            default_norm_preserving: false,
            threshold_supported: false,
            fingerprint: Some("b".repeat(64)),
        },
    ));
    app.model_event(Event::Ready);
    app.bypass_weight_edits();
    app.switch_conversation(parked);
    app.submit();
    assert!(fixture.commands.try_iter().any(|command| matches!(
        command,
        Command::Send { text, daisyrose_scale, residual_projection, .. }
            if text == "Draft from setup"
                && daisyrose_scale == 1.0
                && residual_projection.scale == 1.0
                && !residual_projection.norm_preserving
    )));
}

#[test]
fn queued_weight_edits_rebind_only_changed_digests_before_background_send() {
    for changed in [false, true] {
        let mut fixture = Fixture::new(false);
        let app = &mut fixture.app;
        let load = |app: &mut State, revision: u8| {
            app.model = ModelLifecycle::Preparing;
            app.model_event(Event::Starting);
            app.model_event(Event::ResidualProjectionAvailable(
                client::ResidualProjectionReadiness {
                    available: true,
                    is_v2: true,
                    default_enabled: true,
                    default_scale_tenths: 10,
                    default_norm_preserving: false,
                    threshold_supported: false,
                    fingerprint: Some(format!("{}{revision}", "a".repeat(63))),
                },
            ));
            app.model_event(Event::ExtraAdaptersAvailable(vec![
                client::ExtraAdapterReadiness {
                    slot_id: 1,
                    max_rank: 4,
                    fingerprint: format!("{}{revision}", "b".repeat(63)),
                },
            ]));
            app.model_event(Event::Ready);
        };
        load(app, 1);
        app.residual_projection.scale = 0.0;
        app.residual_projection.norm_preserving = true;
        app.residual_projection.layer_min = Some(25);
        app.residual_projection.customized = true;
        app.extra_lora_states[0].enabled = false;
        app.model = ModelLifecycle::Generating;
        app.input = "Queued before reload".into();
        app.queue_draft();
        app.new_chat();
        load(app, if changed { 2 } else { 1 });
        app.input = "Keep this draft".into();
        app.dispatch_next_queued_message();
        let expected = if changed { 1.0 } else { 0.0 };
        assert!(fixture.commands.try_iter().any(|command| matches!(
            command,
            Command::Send { text, residual_projection, extra_loras, .. }
                if text == "Queued before reload"
                    && residual_projection.scale == expected
                    && residual_projection.norm_preserving != changed
                    && residual_projection.layer_min == (!changed).then_some(25)
                    && extra_loras[0].scale == expected
        )));
        assert_eq!(app.input, "Keep this draft");
        assert!(!app.residual_projection.customized);
        assert!(!app.daisyrose_customized);
        assert_eq!(app.effective_residual_projection().scale, 1.0);
        assert_eq!(app.effective_extra_loras()[0].scale, 1.0);
    }
}

#[test]
fn saved_weight_edit_settings_follow_the_full_loaded_identity_and_branch() -> io::Result<()> {
    let primary = |last| {
        Event::DaisyRoseAvailable(client::DaisyRoseReadiness {
            available: true,
            default_scale_tenths: 10,
            max_rank: Some(16),
            fingerprint: Some(format!("{}{last}", "a".repeat(63))),
        })
    };
    let steering = |last| {
        Event::ResidualProjectionAvailable(client::ResidualProjectionReadiness {
            available: true,
            is_v2: true,
            default_enabled: true,
            default_scale_tenths: 10,
            default_norm_preserving: true,
            threshold_supported: false,
            fingerprint: Some(format!("{}{last}", "b".repeat(63))),
        })
    };
    let extra = || {
        Event::ExtraAdaptersAvailable(vec![client::ExtraAdapterReadiness {
            slot_id: 1,
            max_rank: 4,
            fingerprint: "c".repeat(64),
        }])
    };
    let mut fixture = Fixture::new(false);
    let original = &mut fixture.app;
    original.model = ModelLifecycle::Preparing;
    original.model_event(primary(1));
    original.model_event(steering(1));
    original.model_event(extra());
    original.model_event(Event::Ready);
    original.daisyrose_scale = 0.5;
    original.extra_lora_states[0].enabled = false;
    original.residual_projection.layer_min = Some(4);
    original.residual_projection.layer_max = Some(8);
    original.residual_projection.norm_preserving = false;
    assert!(original.branch_history(0, "Copy"));
    assert!(matches!(
        fixture.commands.try_recv(),
        Ok(Command::RestoreChat(_))
    ));
    assert_eq!(original.effective_extra_loras()[0].scale, 0.0);
    let saved = original.workspace_bytes()?;
    for (p, s) in [(1, 1), (2, 1), (1, 2)] {
        let mut restored_fixture = Fixture::new(false);
        let restored = &mut restored_fixture.app;
        restored.model = ModelLifecycle::Preparing;
        restored.restore_workspace(&saved)?;
        restored.model_event(primary(p));
        restored.model_event(steering(s));
        restored.model_event(extra());
        restored.model_event(Event::Ready);
        assert_eq!(
            restored.effective_daisyrose_scale(),
            if p == 1 { 0.5 } else { 1.0 }
        );
        assert_eq!(restored.effective_extra_loras()[0].scale, 0.0);
        assert_eq!(
            restored.residual_projection.layer_min,
            (s == 1).then_some(4)
        );
        assert_eq!(restored.residual_projection.norm_preserving, s == 2);
    }
    Ok(())
}

#[test]
fn extra_adapter_defaults_follow_verified_weights_and_preserve_saved_opt_out() -> io::Result<()> {
    let adapter = |slot_id, digit: char| client::ExtraAdapterReadiness {
        slot_id,
        max_rank: 16,
        fingerprint: digit.to_string().repeat(64),
    };
    let stack = |a, b| Event::ExtraAdaptersAvailable(vec![adapter(1, a), adapter(2, b)]);
    let scales = |app: &State| {
        app.effective_extra_loras()
            .iter()
            .map(|entry| (entry.id, entry.scale))
            .collect::<Vec<_>>()
    };
    let mut fixture = Fixture::new(false);
    let app = &mut fixture.app;
    app.model = ModelLifecycle::Preparing;
    app.model_event(stack('a', 'b'));
    assert_eq!(scales(app), [(1, 1.0), (2, 1.0)]);
    app.extra_lora_states[0].enabled = false;
    app.extra_lora_states[1].scale = 0.5;
    let saved = app.workspace_bytes()?;

    let mut restored_fixture = Fixture::new(false);
    let restored = &mut restored_fixture.app;
    restored.model = ModelLifecycle::Preparing;
    restored.restore_workspace(&saved)?;
    restored.model_event(stack('b', 'a'));
    assert_eq!(scales(restored), [(1, 0.5), (2, 0.0)]);
    restored.model_event(stack('c', 'a'));
    assert_eq!(scales(restored), [(1, 1.0), (2, 0.0)]);
    restored.model_event(Event::Ready);
    assert!(matches!(
        restored_fixture.commands.try_recv(),
        Ok(Command::RestoreChat(_))
    ));
    restored.new_chat();
    assert!(matches!(
        restored_fixture.commands.try_recv(),
        Ok(Command::NewChat)
    ));
    assert_eq!(scales(restored), [(1, 1.0), (2, 1.0)]);

    let mut legacy: serde_json::Value = serde_json::from_slice(&saved)?;
    for state in legacy["active"]["extra_lora_states"]
        .as_array_mut()
        .ok_or_else(|| io::Error::other("missing slots"))?
    {
        state
            .as_object_mut()
            .ok_or_else(|| io::Error::other("invalid slot"))?
            .remove("fingerprint");
    }
    restored.model = ModelLifecycle::Preparing;
    restored.model_event(stack('a', 'b'));
    restored.restore_workspace(&serde_json::to_vec(&legacy)?)?;
    assert_eq!(scales(restored), [(1, 0.0), (2, 0.5)]);
    Ok(())
}

#[test]
fn orca_residual_projection_settings_default_off_and_reach_next_turn() {
    let mut chat = harness([1180.0, 960.0], false);
    assert!(!chat.state().app.residual_projection.readiness.available);
    assert!(!chat.state().app.residual_projection.enabled);
    assert!((chat.state().app.residual_projection.scale - 1.0).abs() < f32::EPSILON);
    assert!(chat.state().app.residual_projection.norm_preserving);
    assert_eq!(chat.state().app.residual_projection.layer_min, None);
    assert_eq!(chat.state().app.residual_projection.layer_max, None);
    assert_eq!(chat.state().app.residual_projection.threshold, None);

    chat.state_mut().app.model = ModelLifecycle::Preparing;
    chat.state_mut()
        .app
        .model_event(Event::ResidualProjectionAvailable(
            client::ResidualProjectionReadiness {
                available: true,
                is_v2: false,
                default_enabled: false,
                default_scale_tenths: 10,
                default_norm_preserving: true,
                threshold_supported: false,
                fingerprint: Some("9f3201aa4b1c".to_owned()),
            },
        ));
    chat.state_mut().app.model_event(Event::Ready);
    chat.run();

    assert!(chat.state().app.residual_projection.readiness.available);
    assert!(
        !chat
            .state()
            .app
            .residual_projection
            .readiness
            .threshold_supported
    );
    assert!(!chat.state().app.residual_projection.enabled);

    chat.state_mut().app.show_settings = true;
    chat.run();
    chat.get_by_role_and_label(egui::Role::DisclosureTriangle, "Advanced response controls")
        .scroll_to_me();
    chat.run();
    chat.get_by_role_and_label(egui::Role::DisclosureTriangle, "Advanced response controls")
        .click();
    chat.run();
    chat.get_by_role_and_label(egui::Role::CheckBox, "Enable residual steering")
        .scroll_to_me();
    chat.run();
    assert!(
        chat.query_by_label("Artifact format: v1 (single vector)")
            .is_some()
    );
    chat.get_by_role_and_label(egui::Role::CheckBox, "Enable residual steering")
        .click();
    chat.run();
    assert!(chat.state().app.residual_projection.enabled);

    chat.get_by_role_and_label(egui::Role::Slider, "Scale")
        .scroll_to_me();
    chat.run();
    chat.get_by_role_and_label(egui::Role::Slider, "Scale")
        .focus();
    chat.run();
    chat.key_press(egui::Key::ArrowRight);
    chat.run();
    let selected_scale = chat.state().app.residual_projection.scale;
    assert!((selected_scale - 1.1).abs() < 0.01);

    chat.get_by_role_and_label(egui::Role::CheckBox, "Preserve residual norm")
        .scroll_to_me();
    chat.run();
    chat.get_by_role_and_label(egui::Role::CheckBox, "Preserve residual norm")
        .click();
    chat.run();
    assert!(!chat.state().app.residual_projection.norm_preserving);

    // Select Mid-late surgical (24–47) preset via Layer band ComboBox.
    chat.get_by_role_and_label(egui::Role::ComboBox, "Layer band")
        .scroll_to_me();
    chat.run();
    chat.get_by_role_and_label(egui::Role::ComboBox, "Layer band")
        .click();
    chat.run();
    chat.get_by_label("Mid-late surgical (24\u{2013}47)")
        .click();
    chat.run();
    assert_eq!(chat.state().app.residual_projection.layer_min, Some(24));
    assert_eq!(chat.state().app.residual_projection.layer_max, Some(47));

    // When threshold_supported is false, even if a threshold is stored, effective_residual_projection omits it.
    chat.state_mut().app.residual_projection.threshold = Some(0.25);
    assert!(
        chat.query_by_label(
            "Half-space threshold requires Prism v0.1.49+ on non-Vulkan placement."
        )
        .is_some()
    );

    chat.state_mut().app.show_settings = false;
    chat.state_mut().app.input = "Test Orca turn".to_owned();
    chat.state_mut().app.submit();
    assert!(matches!(
        chat.state().commands.try_recv(),
        Ok(Command::Send { residual_projection, .. })
            if (residual_projection.scale - selected_scale).abs() < f32::EPSILON
                && !residual_projection.norm_preserving
                && residual_projection.layer_min == Some(24)
                && residual_projection.layer_max == Some(47)
                && residual_projection.threshold.is_none()
    ));

    // When threshold_supported becomes true, threshold is forwarded cleanly, and Custom band keeps min <= max.
    chat.state_mut().app.model = ModelLifecycle::Ready;
    chat.state_mut()
        .app
        .residual_projection
        .readiness
        .threshold_supported = true;
    chat.state_mut().app.residual_projection.layer_min = Some(40);
    chat.state_mut().app.residual_projection.layer_max = Some(63);
    chat.state_mut().app.residual_projection.threshold = Some(0.5);
    let effective = chat.state().app.effective_residual_projection();
    assert_eq!(effective.layer_min, Some(40));
    assert_eq!(effective.layer_max, Some(63));
    assert_eq!(effective.threshold, Some(0.5));

    chat.state_mut().app.show_settings = true;
    chat.run();
    chat.get_by_role_and_label(egui::Role::ComboBox, "Layer band")
        .scroll_to_me();
    chat.run();
    chat.get_by_role_and_label(egui::Role::ComboBox, "Layer band")
        .click();
    chat.run();
    chat.get_by_label("Custom").click();
    chat.run();
    assert!(
        chat.query_by_role_and_label(egui::Role::Slider, "Min layer")
            .is_some()
    );
    assert!(
        chat.query_by_role_and_label(egui::Role::Slider, "Max layer")
            .is_some()
    );
    chat.state_mut().app.residual_projection.layer_min = Some(30);
    chat.state_mut().app.residual_projection.layer_max = Some(30);
    chat.run();
    chat.get_by_role_and_label(egui::Role::Slider, "Min layer")
        .focus();
    chat.run();
    chat.key_press(egui::Key::ArrowRight);
    chat.run();
    assert!(
        chat.state().app.residual_projection.layer_min
            <= chat.state().app.residual_projection.layer_max
    );
    assert_eq!(chat.state().app.residual_projection.layer_min, Some(31));
    assert_eq!(chat.state().app.residual_projection.layer_max, Some(31));
    chat.get_by_role_and_label(egui::Role::Slider, "Max layer")
        .focus();
    chat.run();
    chat.key_press(egui::Key::ArrowLeft);
    chat.run();
    assert!(
        chat.state().app.residual_projection.layer_min
            <= chat.state().app.residual_projection.layer_max
    );
    assert_eq!(chat.state().app.residual_projection.layer_min, Some(30));
    assert_eq!(chat.state().app.residual_projection.layer_max, Some(30));
    assert!(
        chat.query_by_label(
            "Half-space threshold requires Prism v0.1.49+ on non-Vulkan placement."
        )
        .is_none()
    );

    // Explicit Half-space rectification checkbox cleanly toggles between None (unrectified) and Some(0.0).
    chat.state_mut().app.residual_projection.threshold = None;
    chat.run();
    assert_eq!(
        chat.state().app.effective_residual_projection().threshold,
        None
    );
    chat.get_by_role_and_label(egui::Role::CheckBox, "Half-space rectification")
        .scroll_to_me();
    chat.run();
    chat.get_by_role_and_label(egui::Role::CheckBox, "Half-space rectification")
        .click();
    chat.run();
    assert_eq!(chat.state().app.residual_projection.threshold, Some(0.0));
    assert_eq!(
        chat.state().app.effective_residual_projection().threshold,
        Some(0.0)
    );
    chat.get_by_role_and_label(egui::Role::CheckBox, "Half-space rectification")
        .click();
    chat.run();
    assert_eq!(chat.state().app.residual_projection.threshold, None);
    assert_eq!(
        chat.state().app.effective_residual_projection().threshold,
        None
    );

    // v2 SB2STR02 bundles show the v2 badge and disable global threshold controls.
    chat.state_mut().app.residual_projection.readiness.is_v2 = true;
    chat.state_mut()
        .app
        .residual_projection
        .readiness
        .threshold_supported = false;
    chat.run();
    assert!(
        chat.query_by_label("Artifact format: v2 (SB2STR02)")
            .is_some()
    );
    assert!(
        chat.query_by_label(
            "Global threshold disabled for v2 SB2STR02 bundles (uses per-layer embedded thresholds)."
        )
        .is_some()
    );
    assert!(
        chat.query_by_label(
            "Half-space threshold requires Prism v0.1.49+ on non-Vulkan placement."
        )
        .is_none()
    );
    chat.get_by_role_and_label(egui::Role::CheckBox, "Half-space rectification")
        .click();
    chat.run();
    assert_eq!(chat.state().app.residual_projection.threshold, None);
}

#[test]
fn accessible_chat_controls_handle_enter_and_shift_enter() {
    let mut menu = harness([760.0, 800.0], false);
    menu.get_by_role_and_label(egui::Role::Button, "Conversation menu")
        .click();
    menu.run();
    assert!(menu.state().app.sidebar_open);
    assert!(
        menu.get_by_role_and_label(egui::Role::Button, "+ New conversation")
            .rect()
            .is_positive()
    );
    drop(menu);

    let mut chat = harness([1180.0, 860.0], false);
    chat.get_by_role_and_label(egui::Role::MultilineTextInput, "Message")
        .focus();
    chat.run();
    chat.get_by_role_and_label(egui::Role::MultilineTextInput, "Message")
        .type_text("First line");
    chat.run();
    assert!(
        chat.get_by_role_and_label(egui::Role::Button, "Send  ↑")
            .rect()
            .is_positive()
    );

    chat.key_press_modifiers(egui::Modifiers::SHIFT, egui::Key::Enter);
    chat.run();
    assert_eq!(chat.state().app.input, "First line\n");
    assert!(chat.state().app.transcript.messages.is_empty());
    assert!(matches!(
        chat.state().commands.try_recv(),
        Err(mpsc::TryRecvError::Empty)
    ));

    chat.get_by_role_and_label(egui::Role::MultilineTextInput, "Message")
        .type_text("Second line");
    chat.run();
    chat.key_press(egui::Key::Enter);
    chat.run();
    assert!(
        matches!(chat.state().commands.try_recv(), Ok(Command::Send { text, .. })
        if text == "First line\nSecond line")
    );
    assert!(chat.state().app.model.is_generating());
    assert_eq!(chat.state().app.transcript.messages.len(), 2);
    assert_eq!(chat.state().app.input, "");
    assert!(
        chat.get_by_role_and_label(egui::Role::Button, "Stop")
            .rect()
            .is_positive()
    );
    assert!(chat.state().app.worker.is_none());
    assert!(chat.state().app.speech.is_none());
    assert!(chat.state().app.microphone.is_none());
}

#[test]
fn background_generation_keeps_composer_and_conversation_navigation_available() {
    for size in [[1180.0, 860.0], [620.0, 760.0]] {
        let mut chat = harness(size, false);
        chat.state_mut().app.input = "Original question".into();
        chat.state_mut().app.submit();
        let owner = chat.state().app.active_conversation;
        assert!(matches!(
            chat.state().commands.try_recv(),
            Ok(Command::Send { .. })
        ));
        chat.run();
        chat.get_by_role_and_label(egui::Role::MultilineTextInput, "Message")
            .focus();
        chat.run();
        chat.get_by_role_and_label(egui::Role::MultilineTextInput, "Message")
            .type_text("Owner's queued followup");
        chat.run();
        chat.key_press(egui::Key::Enter);
        chat.run();
        assert_eq!(chat.state().app.input, "");
        assert_eq!(chat.state().app.queued_messages.len(), 1);
        assert!(chat.state().commands.try_recv().is_err());
        chat.get_by_role_and_label(egui::Role::MultilineTextInput, "Message")
            .type_text("Owner's next draft");
        chat.run();
        assert_eq!(chat.state().app.input, "Owner's next draft");
        open_sidebar(&mut chat, size);
        chat.get_by_role_and_label(egui::Role::Button, "+ New conversation")
            .click();
        chat.run();
        let selected = chat.state().app.active_conversation;
        assert_ne!(selected, owner);
        chat.state_mut().app.sidebar_open = false;
        chat.run();
        chat.get_by_role_and_label(egui::Role::MultilineTextInput, "Message")
            .type_text("Draft in another chat");
        chat.run();
        chat.state_mut()
            .app
            .model_event(Event::Text("Owner answer".into()));
        chat.run();
        assert_eq!(chat.state().app.input, "Draft in another chat");
        assert!(chat.state().app.transcript.messages.is_empty());
        assert!(chat.state().commands.try_recv().is_err());
        assert!(
            chat.query_by_role_and_label(egui::Role::Button, "Show response")
                .is_none()
        );
        assert!(
            chat.query_by_role_and_label(egui::Role::Button, "Stop")
                .is_none()
        );
        let composer_rect = chat
            .get_by_role_and_label(egui::Role::MultilineTextInput, "Message")
            .rect();
        let notices: Vec<_> = chat
            .get_all_by_label(
                "Responding in ‘Original question’. You can queue messages here while you wait.",
            )
            .map(|node| node.rect())
            .collect();
        assert_eq!(notices.len(), 1);
        assert!(notices[0].top() >= composer_rect.bottom());
        assert!(
            !chat
                .get_by_role_and_label(egui::Role::Button, "Queue  ↑")
                .accesskit_node()
                .is_disabled()
        );
        chat.key_press(egui::Key::Escape);
        chat.run();
        assert!(chat.state().app.model.is_generating());
        assert!(chat.state().commands.try_recv().is_err());
        open_sidebar(&mut chat, size);
        chat.get_by_role_and_label(egui::Role::Button, "Original question")
            .click();
        chat.run();
        assert_eq!(chat.state().app.active_conversation, owner);
        assert_eq!(chat.state().app.input, "Owner's next draft");
        assert!(chat.get_by_label("1 queued message").rect().is_positive());
        assert!(
            chat.state()
                .app
                .transcript
                .plain_text()
                .contains("Owner answer")
        );
        chat.get_by_role_and_label(egui::Role::Button, "Stop")
            .click();
        chat.run();
        assert!(matches!(
            chat.state().commands.try_recv(),
            Ok(Command::Stop)
        ));
    }
}

#[test]
fn conversation_progress_follows_the_response_owner_and_clears_when_generation_ends() {
    const TITLE: &str = "A long conversation title that must leave room for response progress";
    let progress_label = format!("Receiving response in {TITLE}");
    for size in [[1180.0, 860.0], [480.0, 640.0]] {
        for outcome in 0..4 {
            let mut chat = harness(size, false);
            chat.state_mut().app.appearance.sidebar_width = 216.0;
            chat.state_mut().app.conversations[0].title = TITLE.to_owned();
            chat.state_mut().app.conversations[0].renamed = true;
            open_sidebar(&mut chat, size);
            chat.run();
            let row = chat.get_by_role_and_label(egui::Role::Button, TITLE).rect();
            let menu_label = format!("Actions for {TITLE}");
            let menu = chat
                .get_by_role_and_label(egui::Role::Button, &menu_label)
                .rect();
            assert!(chat.query_by_label(&progress_label).is_none());
            chat.state_mut().app.input = "Original question".into();
            chat.state_mut().app.submit();
            let owner = chat.state().app.active_conversation;
            chat.run();
            let progress = chat
                .get_by_role_and_label(egui::Role::ProgressIndicator, &progress_label)
                .rect();
            assert!(progress.height() > progress.width());
            assert!(row.contains_rect(progress));
            assert_eq!(
                row,
                chat.get_by_role_and_label(egui::Role::Button, TITLE).rect()
            );
            assert_eq!(
                menu,
                chat.get_by_role_and_label(egui::Role::Button, &menu_label)
                    .rect()
            );

            chat.state_mut().app.new_chat();
            let browsing = chat.state().app.active_conversation;
            chat.state_mut().app.conversations[0].title = "Browsing conversation".into();
            chat.state_mut().app.input = "Keep this draft".into();
            chat.state_mut()
                .app
                .model_event(Event::Reasoning("Thinking".into()));
            chat.state_mut()
                .app
                .model_event(Event::Text("Answer".into()));
            chat.run();
            open_sidebar(&mut chat, size);
            assert!(
                chat.query_by_label("Receiving response in Browsing conversation")
                    .is_none()
            );
            // The hover-only indicator must leave its conversation clickable.
            chat.get_by_role_and_label(egui::Role::ProgressIndicator, &progress_label)
                .click();
            chat.run();
            assert_eq!(chat.state().app.active_conversation, owner);
            open_sidebar(&mut chat, size);
            chat.get_by_role_and_label(egui::Role::Button, "Browsing conversation")
                .click();
            chat.run();
            assert_eq!(chat.state().app.active_conversation, browsing);
            assert_eq!(chat.state().app.input, "Keep this draft");
            open_sidebar(&mut chat, size);
            match outcome {
                0 => chat
                    .state_mut()
                    .app
                    .model_event(Event::Complete(Completion::Finished)),
                1 => chat.state_mut().app.stop_generation(),
                2 => chat.state_mut().app.model_event(Event::Rejected {
                    message: "Rejected response".into(),
                    text: "Original question".into(),
                    retry_required: false,
                }),
                _ => chat
                    .state_mut()
                    .app
                    .model_event(Event::Failed("Worker failed".into())),
            }
            chat.run();
            assert!(chat.query_by_label(&progress_label).is_none());
            assert_eq!(chat.state().app.input, "Keep this draft");
        }
    }
}

#[test]
fn conversation_controls_work_while_loading_without_sending() {
    let mut chat = harness([1180.0, 860.0], true);
    chat.state_mut().app.model = ModelLifecycle::Preparing;
    chat.state_mut().app.conversations[0].title = "Original conversation".into();
    chat.state_mut().app.input = "Original draft".into();
    let original = chat.state().app.active_conversation;
    chat.run();
    chat.get_by_role_and_label(egui::Role::Button, "+ New conversation")
        .click();
    chat.run();
    let second = chat.state().app.active_conversation;
    assert_ne!(second, original);
    chat.get_by_role_and_label(egui::Role::MultilineTextInput, "Message")
        .type_text("Draft while loading");
    chat.run();
    chat.key_press(egui::Key::Enter);
    chat.run();
    assert_eq!(chat.state().app.input, "Draft while loading");
    chat.get_by_role_and_label(egui::Role::Button, "Send  ↑")
        .click();
    chat.run();
    assert!(chat.state().commands.try_recv().is_err());
    chat.get_by_role_and_label(egui::Role::Button, "Original conversation")
        .click();
    chat.run();
    assert_eq!(chat.state().app.active_conversation, original);
    assert_eq!(chat.state().app.input, "Original draft");
    assert_eq!(chat.state().app.transcript.messages.len(), 2);
    request_conversation_deletion(&mut chat, "Original conversation");
    chat.get_by_role_and_label(egui::Role::Button, "Delete conversation")
        .click();
    chat.run();
    assert_eq!(chat.state().app.active_conversation, second);
    assert_eq!(chat.state().app.input, "Draft while loading");
    assert_eq!(chat.state().app.conversations.len(), 1);
    assert!(chat.state().commands.try_recv().is_err());
    assert_eq!(chat.state().app.model, ModelLifecycle::Preparing);
}

#[test]
fn composer_keeps_a_draft_while_the_model_prepares() {
    let mut chat = harness([620.0, 760.0], false);
    chat.state_mut().app.model = ModelLifecycle::Preparing;
    chat.run();
    chat.get_by_role_and_label(egui::Role::MultilineTextInput, "Message")
        .focus();
    chat.run();
    chat.get_by_role_and_label(egui::Role::MultilineTextInput, "Message")
        .type_text("Keep this draft while loading 🌱");
    chat.run();
    chat.key_press(egui::Key::Enter);
    chat.run();
    assert_eq!(chat.state().app.input, "Keep this draft while loading 🌱");
    assert!(chat.state().app.transcript.messages.is_empty());
    assert!(matches!(
        chat.state().commands.try_recv(),
        Err(mpsc::TryRecvError::Empty)
    ));
}

#[test]
fn long_drafts_keep_transcript_and_actions_visible_and_editable() {
    let drafts: Vec<String> = [
        "A manuscript line with a thought.\n",
        "A wrapped manuscript passage. ",
    ]
    .into_iter()
    .map(|line| line.chars().cycle().take(4_096).collect())
    .collect();
    for size in [[1180.0, 860.0], [620.0, 640.0]] {
        for draft in &drafts {
            let mut chat = harness(size, true);
            chat.state_mut().app.input.clone_from(&draft);
            chat.run();
            for label in ["Microphone", "Read this response aloud", "Send  ↑"] {
                let action = chat.get_by_role_and_label(egui::Role::Button, label).rect();
                assert!(action.top() >= 0.0 && action.bottom() <= size[1]);
                assert!(action.left() >= 0.0 && action.right() <= size[0]);
            }
            let transcript = chat.get_by_label(ANSWER).rect();
            let send = chat
                .get_by_role_and_label(egui::Role::Button, "Send  ↑")
                .rect();
            assert!(transcript.top() >= 0.0 && transcript.bottom() < send.top());
            chat.get_by_role_and_label(egui::Role::MultilineTextInput, "Message")
                .focus();
            chat.run();
            chat.key_press_modifiers(egui::Modifiers::CTRL, egui::Key::End);
            chat.run();
            let geometry = chat.ctx.data(|data| {
                data.get_temp::<(Option<egui::Rect>, egui::Rect, egui::Vec2)>(egui::Id::unique(
                    "composer-viewport",
                ))
            });
            assert!(
                geometry.is_some_and(|(caret, viewport, offset)| {
                    offset.y > 0.0
                        && viewport.height() <= 160.0
                        && caret.is_some_and(|caret| viewport.expand(1.0).contains_rect(caret))
                }),
                "Composer caret must scroll into view: {geometry:?}"
            );
            chat.key_press_modifiers(egui::Modifiers::SHIFT, egui::Key::Enter);
            chat.run();
            assert_eq!(chat.state().app.input, format!("{draft}\n"));
            assert!(matches!(
                chat.state().commands.try_recv(),
                Err(mpsc::TryRecvError::Empty)
            ));
            chat.key_press(egui::Key::Enter);
            chat.run();
            assert!(
                matches!(chat.state().commands.try_recv(), Ok(Command::Send { text, .. }) if text == draft.trim())
            );
            assert!(chat.state().app.model.is_generating());
            let stop = chat
                .get_by_role_and_label(egui::Role::Button, "Stop")
                .rect();
            assert!(stop.top() >= 0.0 && stop.bottom() <= size[1]);
        }
    }
}

#[test]
fn oversized_composer_paste_keeps_selection_text_and_working_undo_redo() -> io::Result<()> {
    let mut chat = harness([1180.0, 860.0], false);
    let draft = "Keep café 🌱 and this exact draft.";
    let older = "Older draft";
    chat.state_mut().app.input = older.into();
    chat.run();
    chat.get_by_role_and_label(egui::Role::MultilineTextInput, "Message")
        .focus();
    chat.run();
    chat.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
    chat.run();
    chat.event(egui::Event::Paste(draft.to_owned()));
    chat.run();
    assert_eq!(chat.state().app.input, draft);
    chat.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
    chat.run();
    let id = chat
        .state()
        .app
        .composer_id
        .ok_or_else(|| io::Error::other("Composer editor missing"))?;
    let selection = egui::TextEdit::load_state(&chat.ctx, id)
        .and_then(|state| state.cursor.char_range())
        .ok_or_else(|| io::Error::other("Selected draft missing"))?;
    chat.event(egui::Event::Paste("x".repeat(INPUT_LIMIT + 1)));
    chat.run();
    assert_eq!(chat.state().app.input, draft);
    assert!(chat.state().app.status.contains("draft limit"));
    assert_eq!(
        egui::TextEdit::load_state(&chat.ctx, id).and_then(|state| state.cursor.char_range()),
        Some(selection)
    );
    assert!(chat.state().commands.try_recv().is_err());

    // The earlier edit remains available in both directions after rejection.
    chat.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::Z);
    chat.run();
    assert_eq!(chat.state().app.input, older);
    chat.key_press_modifiers(
        egui::Modifiers::COMMAND | egui::Modifiers::SHIFT,
        egui::Key::Z,
    );
    chat.run();
    assert_eq!(chat.state().app.input, draft);
    Ok(())
}

#[test]
fn transcript_export_preserves_roles_spacing_and_visible_unicode_only() {
    let mut transcript = Transcript::default();
    assert_eq!(transcript.plain_text(), "");
    transcript.push(Role::User, "First line\n\n界".to_owned());
    transcript.push(Role::Assistant, String::new());
    transcript.append("Private thinking", true);
    assert_eq!(transcript.plain_text(), "You\nFirst line\n\n界");
    transcript.begin_response_stage(true);
    transcript.append("Answer 🌱\n", false);
    transcript.append("More private thinking", true);
    transcript.push(Role::User, String::new());
    assert_eq!(
        transcript.plain_text(),
        "You\nFirst line\n\n界\n\nBonsai\nAnswer 🌱\n"
    );
    transcript.clear();
    assert_eq!(transcript.plain_text(), "");
}

#[test]
fn thinking_toggle_reveals_current_streamed_reasoning_after_each_expansion() {
    let mut chat = harness([1180.0, 860.0], true);
    chat.state_mut().app.model = ModelLifecycle::Generating;
    chat.state_mut()
        .app
        .model_event(Event::Reasoning("First thought.".to_owned()));
    chat.run();
    assert!(chat.query_by_label("First thought.").is_none());
    chat.get_by_role_and_label(egui::Role::Button, "Show thinking")
        .click();
    chat.run();
    assert!(chat.get_by_label("First thought.").rect().is_positive());

    chat.state_mut()
        .app
        .model_event(Event::Reasoning(" A second thought.".to_owned()));
    chat.run();
    assert!(
        chat.get_by_label("First thought. A second thought.")
            .rect()
            .is_positive()
    );
    chat.get_by_role_and_label(egui::Role::Button, "Hide thinking")
        .click();
    chat.run();
    assert!(
        chat.query_by_label("First thought. A second thought.")
            .is_none()
    );

    chat.state_mut()
        .app
        .model_event(Event::Reasoning(" Latest thought.".to_owned()));
    chat.run();
    assert!(
        chat.query_by_label("First thought. A second thought. Latest thought.")
            .is_none()
    );
    chat.get_by_role_and_label(egui::Role::Button, "Show thinking")
        .click();
    chat.run();
    assert!(
        chat.get_by_label("First thought. A second thought. Latest thought.")
            .rect()
            .is_positive()
    );
    assert!(chat.get_by_label(ANSWER).rect().is_positive());
    assert!(!chat.state().app.transcript.plain_text().contains("thought"));
    assert!(chat.state().app.worker.is_none());
    assert!(chat.state().app.speech.is_none());
    assert!(chat.state().app.microphone.is_none());
}

#[test]
fn copy_thinking_button_copies_message_reasoning() {
    let mut fixture = (Fixture::new(true), Option::<String>::None);
    let expected = "External ledger reasoning block.";
    fixture.0.app.model = ModelLifecycle::Generating;
    fixture
        .0
        .app
        .model_event(Event::Reasoning(expected.to_owned()));
    let mut chat = Harness::builder()
        .with_size([1180.0, 860.0])
        .with_max_steps(8)
        .with_theme(egui::Theme::Dark)
        .with_context_setup(configure_test_context)
        .build_ui_state(
            |ui, (fixture, copied): &mut (Fixture, Option<String>)| {
                fixture.app.handle_input_shortcuts(ui.ctx());
                fixture.app.draw(ui);
                ui.ctx().output(|output| {
                    for command in &output.commands {
                        if let egui::OutputCommand::CopyText(text) = command {
                            *copied = Some(text.clone());
                        }
                    }
                });
            },
            fixture,
        );
    chat.run();
    let toggle = chat
        .get_by_role_and_label(egui::Role::Button, "Show thinking")
        .rect();
    let copy_button = chat
        .get_by_role_and_label(egui::Role::Button, "Copy thinking")
        .rect();
    assert!((copy_button.center().y - toggle.center().y).abs() < 0.5);
    assert!(copy_button.left() >= toggle.right());
    chat.get_by_role_and_label(egui::Role::Button, "Copy thinking")
        .click();
    chat.run();
    assert_eq!(chat.state().1.as_deref(), Some(expected));
}

#[test]
fn streaming_append_preserves_a_real_transcript_text_selection() {
    let mut chat = harness([1180.0, 860.0], true);
    chat.state_mut().app.model = ModelLifecycle::Generating;
    chat.run();
    let answer = chat.get_by_label(ANSWER).rect();
    let start = answer.left_top() + egui::vec2(3.0, 8.0);
    let end = answer.left_top() + egui::vec2(130.0, 8.0);
    chat.hover_at(start);
    chat.drag_at(start);
    chat.run_steps(1);
    chat.hover_at(end);
    chat.run_steps(1);
    chat.drop_at(end);
    chat.run();
    assert!(
        chat.ctx
            .plugin::<egui::text_selection::LabelSelectionState>()
            .lock()
            .has_selection()
    );

    chat.state_mut()
        .app
        .model_event(Event::Text("\n\nWe can build from there.".to_owned()));
    chat.run();
    assert!(
        chat.ctx
            .plugin::<egui::text_selection::LabelSelectionState>()
            .lock()
            .has_selection()
    );
    assert!(
        chat.state()
            .app
            .transcript
            .plain_text()
            .ends_with("We can build from there.")
    );
    assert!(chat.state().app.worker.is_none());
    assert!(chat.state().app.speech.is_none());
    assert!(chat.state().app.microphone.is_none());
}

fn capture_directory(value: std::ffi::OsString) -> io::Result<PathBuf> {
    let directory = PathBuf::from(value);
    // This existing boundary rejects relative/unexpanded paths, reparse points,
    // and every Git ancestor before any directory or image can be written.
    bonsai_windows_credentials::validate_external_path(&directory)?;
    Ok(directory)
}

#[test]
fn capture_destination_rejects_relative_and_unexpanded_paths() {
    assert!(capture_directory("captures".into()).is_err());
    assert!(capture_directory("%TEMP%\\Bonsai-ui".into()).is_err());
    assert!(capture_directory(env!("CARGO_MANIFEST_DIR").into()).is_err());
}

#[test]
fn capture_chat_layouts_when_requested() -> io::Result<()> {
    let Some(value) = std::env::var_os("BONSAI_UI_CAPTURE_DIRECTORY") else {
        // Ordinary local/hosted regressions do not initialize a GPU.
        return Ok(());
    };
    let directory = capture_directory(value)?;
    fs::create_dir_all(&directory)?;
    for (name, size, seeded) in [
        ("conversation-wide.png", [1180.0, 860.0], true),
        ("conversation-narrow.png", [620.0, 760.0], true),
        ("navigation-wide.png", [1180.0, 860.0], true),
        ("navigation-narrow.png", [620.0, 640.0], true),
        ("empty-state.png", [1180.0, 860.0], false),
        ("settings-narrow.png", [620.0, 640.0], true),
        ("draft-wide.png", [1180.0, 860.0], true),
        ("draft-narrow.png", [620.0, 640.0], true),
        ("sidebar-narrow.png", [620.0, 640.0], true),
        ("sidebar-many.png", [1180.0, 860.0], true),
        ("delete-conversation.png", [620.0, 640.0], true),
        ("rename-conversation.png", [620.0, 640.0], true),
    ] {
        let mut chat = harness(size, seeded);
        if name == "settings-narrow.png" {
            chat.state_mut().app.show_settings = true;
        } else if name == "sidebar-many.png" {
            for index in 1..128 {
                chat.state_mut().app.new_chat();
                chat.state_mut().app.conversations[0].title =
                    format!("Conversation {index}: a longer title to browse");
            }
        } else if matches!(
            name,
            "sidebar-narrow.png" | "delete-conversation.png" | "rename-conversation.png"
        ) {
            chat.state_mut().app.sidebar_open = true;
            chat.state_mut().app.conversations[0].title =
                "A quiet bookshop and a mysterious letter".to_owned();
            let id = chat.state().app.active_conversation;
            if name == "delete-conversation.png" {
                chat.state_mut().app.delete_conversation = Some(id);
            } else if name == "rename-conversation.png" {
                chat.state_mut().app.rename_conversation =
                    Some((id, "A quiet bookshop and a mysterious letter".to_owned()));
            }
        } else if name.starts_with("draft-") {
            chat.state_mut().app.input = "A manuscript line with a thought.\n"
                .chars()
                .cycle()
                .take(65_536 - "\nEnd of draft.".len())
                .collect();
            chat.state_mut().app.input.push_str("\nEnd of draft.");
        }
        chat.run();
        if name.starts_with("navigation-") {
            for index in 0..20 {
                chat.state_mut().app.transcript.push(
                    Role::Assistant,
                    format!("A detail to revisit {index}.\n\n{ANSWER}"),
                );
            }
            chat.run();
            chat.key_press_modifiers(egui::Modifiers::CTRL, egui::Key::F);
            chat.run();
            chat.get_by_role_and_label(egui::Role::TextInput, "Find in conversation")
                .type_text("quiet bookshop");
            chat.run();
        }
        if name.starts_with("draft-") {
            chat.get_by_role_and_label(egui::Role::MultilineTextInput, "Message")
                .focus();
            chat.run();
            chat.key_press_modifiers(egui::Modifiers::CTRL, egui::Key::End);
            chat.run();
        }
        chat.render()
            .map_err(io::Error::other)?
            .save(directory.join(name))
            .map_err(io::Error::other)?;
        assert!(chat.state().app.worker.is_none());
        assert!(chat.state().app.speech.is_none());
        assert!(chat.state().app.microphone.is_none());
    }
    Ok(())
}

#[test]
fn find_controls_navigate_unicode_matches_and_refresh_streamed_text() {
    let mut chat = Harness::builder()
        .with_size([900.0, 760.0])
        .with_context_setup(configure_test_context)
        .build_ui_state(
            |ui, transcript: &mut Transcript| {
                transcript.close_find_on_escape(ui.ctx());
                transcript.search_bar(ui);
                egui::ScrollArea::vertical()
                    .animated(false)
                    .show_viewport(ui, |ui, viewport| {
                        transcript.show(ui, 700.0, viewport, None, true)
                    });
            },
            {
                let mut transcript = Transcript::default();
                transcript.push(Role::User, "Élan and an idea".to_owned());
                transcript.push(Role::Assistant, "An éLAN, then another Élan.".to_owned());
                transcript.append("Reasoning with Élan stays private.", true);
                transcript
            },
        );
    chat.state_mut().focus_find();
    chat.run();
    chat.get_by_role_and_label(egui::Role::TextInput, "Find in conversation")
        .type_text("ÉLAN");
    chat.run();
    assert!(chat.get_by_label("1 of 3").rect().is_positive());
    chat.get_by_role_and_label(egui::Role::Button, "Next match")
        .click();
    chat.run();
    assert!(chat.get_by_label("2 of 3").rect().is_positive());
    chat.get_by_role_and_label(egui::Role::Button, "Previous match")
        .click();
    chat.run();
    assert!(chat.get_by_label("1 of 3").rect().is_positive());
    chat.state_mut().append(" Élan", false);
    chat.run();
    assert!(chat.get_by_label("1 of 4").rect().is_positive());
    assert!(!chat.state().plain_text().contains("Reasoning"));
    chat.key_press(egui::Key::Escape);
    chat.run();
    assert!(chat.query_by_label("Find in conversation").is_none());
}

#[test]
fn long_conversation_find_scrolls_to_offscreen_matches_and_keeps_latest_reachable() {
    const FIRST: &str = "Needle at the beginning of the conversation.";
    const LAST: &str = "Needle at the end of the conversation.";
    for size in [[1180.0, 860.0], [620.0, 640.0]] {
        let mut chat = harness(size, false);
        chat.state_mut()
            .app
            .transcript
            .push(Role::User, FIRST.to_owned());
        for index in 0..30 {
            chat.state_mut().app.transcript.push(
                Role::Assistant,
                format!("Middle passage {index}.\nA detail about a character.\nAnother detail about the setting.\nA final detail about the scene."),
            );
        }
        chat.state_mut()
            .app
            .transcript
            .push(Role::Assistant, LAST.to_owned());
        chat.state_mut().app.transcript.remove_empty_response();
        chat.run();
        assert!(chat.query_by_label(FIRST).is_none());
        assert!(chat.get_by_label(LAST).rect().is_positive());
        assert!(
            chat.query_by_role_and_label(egui::Role::Button, "Latest")
                .is_none()
        );
        chat.key_press_modifiers(egui::Modifiers::CTRL, egui::Key::F);
        chat.run();
        chat.get_by_role_and_label(egui::Role::TextInput, "Find in conversation")
            .type_text("Needle");
        chat.run();
        let controls = chat
            .get_by_role_and_label(egui::Role::Button, "Next match")
            .rect();
        let first = chat.get_by_label(FIRST).rect();
        let composer = chat
            .get_by_role_and_label(egui::Role::MultilineTextInput, "Message")
            .rect();
        assert!(first.top() >= controls.bottom());
        assert!(first.bottom() < composer.top());
        assert!(chat.query_by_label(LAST).is_none());
        assert!(chat.get_by_label("1 of 2").rect().is_positive());

        chat.get_by_role_and_label(egui::Role::Button, "Next match")
            .click();
        chat.run();
        let last = chat.get_by_label(LAST).rect();
        assert!(last.top() >= controls.bottom());
        assert!(last.bottom() < composer.top());
        assert!(chat.query_by_label(FIRST).is_none());
        assert!(chat.get_by_label("2 of 2").rect().is_positive());
        let next = chat
            .get_by_role_and_label(egui::Role::Button, "Next match")
            .rect();
        assert!((next.top() - controls.top()).abs() < 0.5);

        chat.get_by_role_and_label(egui::Role::Button, "Previous match")
            .click();
        chat.run();
        assert!(chat.get_by_label(FIRST).rect().is_positive());
        assert!(chat.query_by_label(LAST).is_none());
        let latest = chat
            .get_by_role_and_label(egui::Role::Button, "Latest")
            .rect();
        assert!((latest.width() - latest.height()).abs() < 0.5);
        assert!((latest.center().x - composer.center().x).abs() < 12.0);
        // Anchor the jump button just above the composer frame's top edge.
        assert!(latest.top() > composer.top() - 100.0);
        assert!(latest.bottom() < composer.top() - 14.0);
        chat.get_by_role_and_label(egui::Role::Button, "Latest")
            .click();
        // Let scrolling and the disappearing button's hover animation settle.
        chat.run_steps(8);
        chat.run();
        assert!(chat.get_by_label(LAST).rect().is_positive());
        assert!(chat.query_by_label(FIRST).is_none());
        assert!(
            chat.query_by_role_and_label(egui::Role::Button, "Latest")
                .is_none()
        );
        chat.state_mut().app.transcript.append(
            "\nNew details arriving in the latest response.\nA second detail.\nA third detail.",
            false,
        );
        chat.run();
        assert!(
            chat.query_by_role_and_label(egui::Role::Button, "Latest")
                .is_none()
        );
        assert!(chat.query_by_label(FIRST).is_none());
        let next = chat
            .get_by_role_and_label(egui::Role::Button, "Next match")
            .rect();
        assert!((next.top() - controls.top()).abs() < 0.5);
    }
}

#[test]
fn real_text_selection_does_not_leak_when_conversation_message_ids_repeat() {
    let mut chat = harness([1180.0, 860.0], true);
    chat.run();
    let original = chat.state().app.active_conversation;
    let answer = chat.get_by_label(ANSWER).rect();
    let start = answer.left_top() + egui::vec2(3.0, 8.0);
    let end = answer.left_top() + egui::vec2(130.0, 8.0);
    chat.hover_at(start);
    chat.drag_at(start);
    chat.run_steps(1);
    chat.hover_at(end);
    chat.run_steps(1);
    chat.drop_at(end);
    chat.run();
    assert!(
        chat.ctx
            .plugin::<egui::text_selection::LabelSelectionState>()
            .lock()
            .has_selection()
    );

    // Switch without a pointer click, which would independently clear selection.
    // Both transcripts assign their first two messages ids 1 and 2.
    chat.state_mut().app.new_chat();
    chat.state_mut()
        .app
        .transcript
        .push(Role::User, "A different question.".to_owned());
    chat.state_mut().app.transcript.push(
        Role::Assistant,
        "An unrelated answer that must not inherit another conversation's text selection."
            .to_owned(),
    );
    chat.state_mut().app.transcript.remove_empty_response();
    chat.run();
    assert!(
        !chat
            .ctx
            .plugin::<egui::text_selection::LabelSelectionState>()
            .lock()
            .has_selection()
    );
    chat.state_mut().app.switch_conversation(original);
    chat.run();
    assert!(chat.get_by_label(ANSWER).rect().is_positive());
    assert!(
        !chat
            .ctx
            .plugin::<egui::text_selection::LabelSelectionState>()
            .lock()
            .has_selection()
    );
}

#[test]
fn audio_file_plus_is_accessible_and_remains_inside_the_composer() {
    for size in [[1180.0, 860.0], [620.0, 640.0], [480.0, 480.0]] {
        let mut chat = harness(size, false);
        let add = chat.get_by_role_and_label(egui::Role::Button, "Add attachment");
        let microphone = chat.get_by_role_and_label(egui::Role::Button, "Microphone");
        assert!(add.rect().is_positive());
        assert!(add.rect().left() >= 0.0 && add.rect().bottom() <= size[1]);
        assert!(add.rect().center().x < microphone.rect().center().x);
        add.click();
        chat.run();
        let bounds = egui::Rect::from_min_size(egui::Pos2::ZERO, size.into());
        let audio = chat.get_by_role_and_label(egui::Role::Button, "Audio files");
        let text = chat.get_by_role_and_label(egui::Role::Button, "Text files");
        let media = chat.get_by_role_and_label(egui::Role::Button, "Images and Videos");
        assert!(audio.accesskit_node().is_disabled());
        assert!(!text.accesskit_node().is_disabled());
        assert!(!media.accesskit_node().is_disabled());
        assert!(chat.get_by_label("ASR unavailable").rect().is_positive());
        assert!(bounds.contains_rect(audio.rect()));
        assert!(bounds.contains_rect(text.rect()));
        assert!(bounds.contains_rect(media.rect()));
        assert!(chat.state().app.microphone.is_none());
        assert!(chat.state().commands.try_recv().is_err());
    }
}

#[test]
fn audio_file_progress_cancel_and_rejection_are_visible_in_wide_and_narrow_windows() {
    for size in [[1180.0, 860.0], [620.0, 640.0], [480.0, 480.0]] {
        let mut chat = harness(size, false);
        let app = &mut chat.state_mut().app;
        app.audio_file_notice = Some("Transcribing audio".to_owned());
        app.transcription_source = Some(crate::audio_stream::InputKind::File);
        app.dictation_requested = true;
        app.dictation_finishing = true;
        app.microphone_generation = Some(7);
        app.audio_file_progress = Some(speech::TranscriptProgress {
            start: Duration::from_secs(30),
            end: Duration::from_secs(60),
            total: Duration::from_secs(3600),
        });
        app.audio_file_transcript = "First segment.".into();
        app.input = "Keep draft".to_owned();
        // The active transcription spinner deliberately keeps requesting frames.
        chat.run_steps(2);
        let status = chat.get_by_label("Transcribing audio").rect();
        assert!(status.is_positive() && status.bottom() <= size[1]);
        // Plus button stays calm and Microphone stays idle/disabled during file transcription.
        assert!(
            chat.query_by_role_and_label(egui::Role::Button, "Cancel audio file transcription")
                .is_none()
        );
        chat.get_by_role_and_label(egui::Role::Button, "Add attachment");
        chat.get_by_role_and_label(egui::Role::Button, "Cancel transcription")
            .click();
        chat.run();
        assert!(!chat.state().app.file_transcription_active());
        assert_eq!(chat.state().app.input, "Keep draft");
        assert!(chat.state().commands.try_recv().is_err());
        let app = &mut chat.state_mut().app;
        app.audio_file_notice = Some("Not enough available memory to decode this audio. Close other apps and try again. Your draft was kept.".to_owned());
        app.audio_file_error = true;
        app.speech_event(speech::Event::Listening(false));
        chat.run();
        let error = chat.get_by_label("Audio transcription failed").rect();
        assert!(error.is_positive() && error.bottom() <= size[1]);
        assert!(chat.get_by_label("Not enough available memory to decode this audio. Close other apps and try again. Your draft was kept.").rect().is_positive());
        // Wrapped failure actions can sit below the bounded notice viewport.
        // Bring the actual pointer target into view before dispatching the click.
        chat.get_by_role_and_label(egui::Role::Button, "Dismiss alert")
            .scroll_to_me();
        chat.run();
        chat.get_by_role_and_label(egui::Role::Button, "Dismiss alert")
            .click();
        chat.run();
        assert!(chat.state().app.audio_file_notice.is_none());
    }
}

#[test]
fn live_microphone_unified_strip_renders_compactly_and_handles_finish_and_cancel() {
    for size in [[1180.0, 860.0], [620.0, 640.0], [480.0, 480.0]] {
        let mut chat = harness(size, false);
        let bounds = egui::Rect::from_min_size(egui::Pos2::ZERO, size.into());
        let (sender, _receiver) = crate::audio_stream::live_channel();
        sender.record_capture(16_000 * 78, 600);
        let app = &mut chat.state_mut().app;
        app.transcription_source = Some(crate::audio_stream::InputKind::Microphone);
        app.transcription_card_active_session = true;
        app.dictation_requested = true;
        app.dictation_finishing = false;
        app.microphone_generation = Some(7);
        app.live_metrics = Some(sender.metrics());
        app.audio_file_notice = Some("Recording voice".to_owned());
        app.audio_file_progress = Some(speech::TranscriptProgress {
            start: Duration::ZERO,
            end: Duration::from_secs(28),
            total: Duration::ZERO,
        });
        app.speech_event(speech::Event::TranscriptPart {
            generation: 7,
            text: "Earlier thirty seconds.".into(),
        });
        chat.run_steps(2);

        let recording = chat.get_by_label("Recording voice").rect();
        let timer = chat.get_by_label("1:18").rect();
        let finish = chat
            .get_by_role_and_label(egui::Role::Button, "Finish recording")
            .rect();
        let cancel = chat
            .get_by_role_and_label(egui::Role::Button, "Cancel transcription")
            .rect();
        let view = chat
            .get_by_role_and_label(egui::Role::Button, "View transcript")
            .rect();
        for rect in [recording, timer, finish, cancel, view] {
            assert!(
                rect.is_positive() && bounds.contains_rect(rect),
                "{size:?}: {rect:?}"
            );
        }
        // Single-row compact layout: left status and right buttons stay on the same strip band.
        assert!((recording.center().y - finish.center().y).abs() < 12.0);

        chat.get_by_role_and_label(egui::Role::Button, "Cancel transcription")
            .click();
        chat.run();
        assert!(!chat.state().app.transcription_active());
        assert!(!chat.state().app.dictation_requested);
        assert_eq!(
            chat.state().app.audio_file_transcript,
            "Earlier thirty seconds."
        );
        assert!(
            chat.query_by_role_and_label(egui::Role::Button, "Copy transcript")
                .is_some()
        );
        chat.get_by_role_and_label(egui::Role::Button, "Dismiss audio status")
            .click();
        chat.run();
        assert!(chat.state().app.audio_file_notice.is_none());
    }
}

#[test]
fn audio_transcript_modal_stays_bounded_as_a_long_recording_arrives() -> io::Result<()> {
    for size in [[480.0, 480.0], [620.0, 640.0], [1180.0, 860.0]] {
        let mut chat = harness(size, false);
        let app = &mut chat.state_mut().app;
        app.audio_file_notice = Some("Recognizing speech in this segment.".into());
        app.transcription_source = Some(crate::audio_stream::InputKind::File);
        app.dictation_requested = true;
        app.dictation_finishing = true;
        app.microphone_generation = Some(7);
        app.show_audio_transcript = true;
        app.input = "Keep draft".into();
        let bounds = egui::Rect::from_min_size(egui::Pos2::ZERO, size.into());
        let mut initial = None;
        // Include long unbroken text as well as paragraphs: neither may expand
        // the viewport or move the action row as recognition appends more text.
        for part in [
            "Let's start with the main idea. A little space between thoughts makes the conversation easier to follow.\n\nWe can review the details together, then decide what comes next.\n".to_owned(),
            "word ".repeat(400),
            "界".repeat(1200),
        ] {
            chat.state_mut().app.audio_file_part(7, &part);
            chat.run_steps(2);
            let (modal, viewport) = chat.ctx.data(|data| {
                (
                    data.get_temp::<egui::Rect>(egui::Id::unique("audio-transcript-bounds")),
                    data.get_temp::<egui::Rect>(egui::Id::unique("audio-transcript-viewport")),
                )
            });
            let modal = modal.ok_or_else(|| io::Error::other("Missing modal bounds"))?;
            let viewport =
                viewport.ok_or_else(|| io::Error::other("Missing transcript viewport"))?;
            assert!(bounds.contains_rect(modal), "{size:?}: {modal:?}");
            assert!(modal.contains_rect(viewport));
            let close = chat
                .get_by_role_and_label(egui::Role::Button, "Close transcript")
                .rect();
            let copy = chat
                .get_by_role_and_label(egui::Role::Button, "Copy full transcript")
                .rect();
            let cancel = chat
                .get_by_role_and_label(egui::Role::Button, "Cancel transcription in viewer")
                .rect();
            assert!(bounds.contains_rect(close) && bounds.contains_rect(copy));
            assert!(bounds.contains_rect(cancel));
            assert!(close.top() >= viewport.bottom());
            if let Some(first) = initial {
                assert_eq!(modal, first, "transcript growth changed the modal bounds");
            } else {
                initial = Some(modal);
                if let Some(value) = std::env::var_os("BONSAI_UI_CAPTURE_DIRECTORY") {
                    let directory = capture_directory(value)?;
                    fs::create_dir_all(&directory)?;
                    chat.render().map_err(io::Error::other)?
                        .save(directory.join(format!("audio-transcript-{}.png", size[0])))
                        .map_err(io::Error::other)?;
                }
            }
        }
        let copy_before = chat
            .get_by_role_and_label(egui::Role::Button, "Copy full transcript")
            .rect();
        let close_before = chat
            .get_by_role_and_label(egui::Role::Button, "Close transcript")
            .rect();
        chat.get_by_role_and_label(egui::Role::Button, "Copy full transcript")
            .click();
        chat.run_steps(2);
        assert_eq!(
            chat.get_by_role_and_label(egui::Role::Button, "Copy full transcript")
                .rect(),
            copy_before
        );
        assert_eq!(
            chat.get_by_role_and_label(egui::Role::Button, "Close transcript")
                .rect(),
            close_before
        );
        let retained = chat.state().app.audio_file_transcript.clone();
        chat.get_by_role_and_label(egui::Role::Button, "Cancel transcription in viewer")
            .click();
        chat.run();
        assert!(!chat.state().app.file_transcription_active());
        assert!(chat.state().app.show_audio_transcript);
        assert_eq!(chat.state().app.audio_file_transcript, retained);
        assert_eq!(chat.state().app.input, "Keep draft");
        assert!(chat.state().commands.try_recv().is_err());
    }
    Ok(())
}

#[test]
fn audio_transcript_modal_owns_shortcuts_and_completion_requires_review() {
    for size in [[480.0, 480.0], [1180.0, 860.0]] {
        let mut chat = harness(size, false);
        chat.get_by_role_and_label(egui::Role::MultilineTextInput, "Message")
            .focus();
        chat.run();
        let app = &mut chat.state_mut().app;
        app.input = "Keep draft".into();
        app.transcription_source = Some(crate::audio_stream::InputKind::File);
        app.dictation_requested = true;
        app.dictation_finishing = true;
        app.microphone_generation = Some(7);
        app.audio_file_transcript = "Recognized speech".into();
        app.show_audio_transcript = true;
        let original = app.active_conversation;
        chat.key_press_modifiers(egui::Modifiers::CTRL, egui::Key::N);
        chat.key_press_modifiers(egui::Modifiers::CTRL, egui::Key::F);
        chat.key_press(egui::Key::Enter);
        chat.run_steps(2);
        assert_eq!(chat.state().app.active_conversation, original);
        assert_eq!(chat.state().app.conversations.len(), 1);
        assert_eq!(chat.state().app.input, "Keep draft");
        assert!(chat.query_by_label("Find in conversation").is_none());
        assert!(chat.state().commands.try_recv().is_err());
        chat.state_mut()
            .app
            .speech_event(speech::Event::TranscriptFinished { generation: 7 });
        // A completion racing the Close/Escape action must also stay a draft.
        chat.key_press(egui::Key::Escape);
        chat.run_steps(2);
        assert!(!chat.state().app.show_audio_transcript);
        let ctx = chat.ctx.clone();
        chat.state_mut().app.flush_voice_transcript(&ctx);
        assert!(!chat.state().app.file_transcription_active());
        assert!(chat.state().app.input.contains("Keep draft"));
        assert!(chat.state().app.input.contains("Recognized speech"));
        assert!(chat.state().commands.try_recv().is_err());
        assert!(chat.state().app.speech_status.contains("Review the draft"));
    }
}

#[test]
fn audio_file_progress_is_generation_bound_and_metadata_never_finishes_import() {
    let mut chat = harness([620.0, 640.0], false);
    let app = &mut chat.state_mut().app;
    app.transcription_source = Some(crate::audio_stream::InputKind::File);
    app.dictation_requested = true;
    app.dictation_finishing = true;
    app.microphone_generation = Some(7);
    let progress = speech::TranscriptProgress {
        start: Duration::from_secs(30),
        end: Duration::from_secs(60),
        total: Duration::from_secs(45),
    };
    app.speech_event(speech::Event::TranscriptProgress {
        generation: 7,
        progress: Some(progress),
    });
    assert_eq!(app.audio_file_progress, Some(progress));
    app.speech_event(speech::Event::TranscriptProgress {
        generation: 7,
        progress: None,
    });
    assert_eq!(app.audio_file_progress, Some(progress));
    assert!(app.file_transcription_active());
    app.cancel_audio_file();
    assert!(app.audio_file_notice.is_none());
    assert!(app.audio_file_progress.is_none());
    app.speech_event(speech::Event::TranscriptProgress {
        generation: 7,
        progress: Some(progress),
    });
    app.speech_event(speech::Event::TranscriptFinished { generation: 7 });
    assert!(app.audio_file_notice.is_none());
    assert!(app.pending_voice_transcript.is_none());
    assert!(chat.state().commands.try_recv().is_err());
    chat.run();
    assert!(chat.query_by_label("Audio transcription").is_none());
    assert!(
        chat.query_by_role_and_label(egui::Role::Button, "Dismiss audio status")
            .is_none()
    );
}

#[test]
fn response_speaker_loading_is_cancellable_and_only_failures_open_alerts() -> io::Result<()> {
    let mut chat = harness([1180.0, 960.0], true);
    let (session, _commands) = speech::Session::fixture()?;
    chat.state_mut().app.speech = Some(session);
    chat.state_mut().app.speech_output = true;
    chat.run();
    assert!(
        chat.query_by_label("Enter to send · Shift+Enter for a new line")
            .is_none()
    );
    assert!(chat.query_by_label("Ready when you are.").is_none());
    chat.get_by_role_and_label(egui::Role::Button, "Read this response aloud")
        .click();
    chat.run_steps(8);
    assert!(chat.state().app.speech_loading);
    assert!(
        chat.query_by_label("Reading the selected response aloud.")
            .is_none()
    );
    assert_eq!(chat.state().app.active_alerts(), []);
    assert!(
        chat.query_by_role_and_label(egui::Role::Button, "Copy error")
            .is_none()
    );
    chat.get_by_role_and_label(egui::Role::Button, "Stop reading this response")
        .click();
    chat.run();
    assert!(!chat.state().app.speech_loading && !chat.state().app.speaking);
    assert_eq!(chat.state().app.active_alerts(), []);
    chat.get_by_role_and_label(egui::Role::Button, "Read this response aloud")
        .click();
    chat.run_steps(8);
    chat.state_mut().app.speech_event(speech::Event::Failed {
        generation: 5,
        message: "Synthesis failed.",
    });
    chat.run();
    assert!(
        chat.get_by_role_and_label(egui::Role::Button, "Copy error")
            .rect()
            .is_positive()
    );
    assert!(!chat.state().app.speech_loading);
    Ok(())
}

#[test]
fn speech_preparation_uses_speaker_progress_without_error_panel() {
    let mut chat = harness([1180.0, 960.0], true);
    chat.state_mut().app.tts_configured = true;
    chat.state_mut().app.canary_configured = true;
    chat.state_mut().app.speech_checked = false;
    chat.run_steps(8);
    assert!(
        chat.get_by_role_and_label(egui::Role::Button, "Read this response aloud")
            .accesskit_node()
            .is_disabled()
    );
    assert!(
        chat.get_by_role_and_label(egui::Role::Button, "Microphone")
            .accesskit_node()
            .is_disabled()
    );
    assert_eq!(chat.state().app.active_alerts(), []);
    assert!(
        chat.query_by_role_and_label(egui::Role::Button, "Copy error")
            .is_none()
    );
    chat.state_mut()
        .app
        .speech_event(speech::Event::Capabilities {
            input: true,
            output: true,
        });
    chat.run();
    assert!(
        !chat
            .get_by_role_and_label(egui::Role::Button, "Microphone")
            .accesskit_node()
            .is_disabled()
    );
}

#[test]
fn conversation_history_ui_updates_recency_on_draft_edit_starter_prompt_and_rename() {
    let mut chat = harness([1180.0, 860.0], false);
    let first = chat.state().app.active_conversation;
    chat.state_mut().app.conversations[0].title = "First chat".into();
    chat.state_mut().app.new_chat();
    let second = chat.state().app.active_conversation;
    chat.state_mut().app.conversations[0].title = "Second chat".into();
    chat.state_mut().app.new_chat();
    let third = chat.state().app.active_conversation;
    chat.state_mut().app.conversations[0].title = "Third chat".into();
    chat.run();

    let order = |chat: &Harness<'_, Fixture>| {
        chat.state()
            .app
            .conversations
            .iter()
            .map(|conversation| conversation.id)
            .collect::<Vec<_>>()
    };
    assert_eq!(order(&chat), vec![third, second, first]);

    // Selecting a conversation to view it does not change recency order.
    chat.get_by_role_and_label(egui::Role::Button, "First chat")
        .click();
    chat.run();
    assert_eq!(chat.state().app.active_conversation, first);
    assert_eq!(order(&chat), vec![third, second, first]);

    // Starter prompt populates the draft and promotes `first`.
    chat.get_by_role_and_label(egui::Role::Button, "Explore an idea")
        .click();
    chat.run();
    assert_eq!(order(&chat), vec![first, third, second]);

    // Viewing `second` leaves order unchanged until typing in the composer.
    chat.get_by_role_and_label(egui::Role::Button, "Second chat")
        .click();
    chat.run();
    assert_eq!(order(&chat), vec![first, third, second]);
    chat.get_by_role_and_label(egui::Role::MultilineTextInput, "Message")
        .type_text("A new note");
    chat.run();
    assert_eq!(order(&chat), vec![second, first, third]);

    // Cancelling a rename leaves order unchanged; confirming promotes `third`.
    chat.state_mut().app.rename_conversation = Some((third, "Renamed third".into()));
    chat.run();
    chat.get_by_role_and_label(egui::Role::Button, "Cancel")
        .click();
    chat.run();
    assert_eq!(order(&chat), vec![second, first, third]);

    chat.state_mut().app.rename_conversation = Some((third, "Renamed third".into()));
    chat.run();
    chat.get_by_role_and_label(egui::Role::Button, "Save name")
        .click();
    chat.run();
    assert_eq!(order(&chat), vec![third, second, first]);
}

fn test_png_payload(rgba: [u8; 4]) -> io::Result<(Arc<[u8]>, Arc<str>)> {
    use base64::{Engine as _, engine::general_purpose::STANDARD};

    let mut png_bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut png_bytes, 2, 2);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().map_err(io::Error::other)?;
        let pixels = [
            rgba[0], rgba[1], rgba[2], rgba[3], rgba[0], rgba[1], rgba[2], rgba[3], rgba[0],
            rgba[1], rgba[2], rgba[3], rgba[0], rgba[1], rgba[2], rgba[3],
        ];
        writer.write_image_data(&pixels).map_err(io::Error::other)?;
        writer.finish().map_err(io::Error::other)?;
    }
    let data_url: Arc<str> = Arc::from(format!(
        "data:image/png;base64,{}",
        STANDARD.encode(&png_bytes)
    ));
    let thumbnail_png: Arc<[u8]> = Arc::from(png_bytes);
    Ok((thumbnail_png, data_url))
}

fn test_image_attachment(
    name: &str,
    rgba: [u8; 4],
) -> io::Result<crate::attachment_import::Attachment> {
    let (thumbnail_png, data_url) = test_png_payload(rgba)?;
    Ok(crate::attachment_import::Attachment::Image {
        name: name.to_owned(),
        width: 2,
        height: 2,
        data_url,
        thumbnail_png: crate::attachment_import::PrehashedPng::from(thumbnail_png),
    })
}

#[test]
fn attachment_popup_disables_audio_with_spinner_until_asr_loads() {
    let mut chat = harness([1180.0, 900.0], false);
    {
        let app = &mut chat.state_mut().app;
        app.preview = false;
        app.canary_configured = true;
        app.speech_checked = false;
        app.audio_file_input = false;
    }
    chat.run_steps(8);

    chat.get_by_role_and_label(egui::Role::Button, "Add attachment")
        .click();
    chat.run_steps(8);

    let audio = chat.get_by_role_and_label(egui::Role::Button, "Audio files");
    assert!(audio.accesskit_node().is_disabled());
    assert!(chat.get_by_label("Loading ASR…").rect().is_positive());
    assert!(
        !chat
            .get_by_role_and_label(egui::Role::Button, "Text files")
            .accesskit_node()
            .is_disabled()
    );
    assert!(
        !chat
            .get_by_role_and_label(egui::Role::Button, "Images and Videos")
            .accesskit_node()
            .is_disabled()
    );

    audio.click();
    chat.run_steps(4);
    assert!(chat.state().app.audio_import.is_none());

    chat.state_mut()
        .app
        .speech_event(speech::Event::Capabilities {
            input: true,
            output: false,
        });
    chat.run();

    assert!(chat.query_by_label("Loading ASR…").is_none());
    assert!(
        !chat
            .get_by_role_and_label(egui::Role::Button, "Audio files")
            .accesskit_node()
            .is_disabled()
    );
}

#[test]
fn draft_attachments_stage_while_model_prepares_without_auto_sending_and_support_removal()
-> io::Result<()> {
    let mut chat = harness([1180.0, 900.0], false);
    chat.state_mut().app.preview = false;
    chat.state_mut().app.model = ModelLifecycle::Preparing;
    chat.run_steps(8);

    chat.get_by_role_and_label(egui::Role::Button, "Add attachment")
        .click();
    chat.run_steps(8);
    assert!(
        !chat
            .get_by_role_and_label(egui::Role::Button, "Text files")
            .accesskit_node()
            .is_disabled()
    );
    assert!(
        !chat
            .get_by_role_and_label(egui::Role::Button, "Images and Videos")
            .accesskit_node()
            .is_disabled()
    );
    chat.key_press(egui::Key::Escape);
    chat.run_steps(4);

    let image = test_image_attachment("shot.png", [220, 40, 40, 255])?;
    let note = crate::attachment_import::Attachment::Text {
        name: "notes.rs".to_owned(),
        text: "fn main() {}\n".to_owned(),
    };
    let rejected = chat
        .state_mut()
        .app
        .append_draft_attachments(vec![note, image]);
    assert_eq!(rejected, None);
    chat.run_steps(8);

    assert!(
        chat.get_by_role_and_label(egui::Role::Button, "Remove notes.rs")
            .rect()
            .is_positive()
    );
    assert!(
        chat.get_by_role_and_label(egui::Role::Button, "Remove shot.png")
            .rect()
            .is_positive()
    );
    assert!(
        chat.get_by_role_and_label(egui::Role::Button, "Send  ↑")
            .accesskit_node()
            .is_disabled()
    );
    chat.state_mut().app.submit();
    assert!(chat.state().commands.try_recv().is_err());

    chat.state_mut()
        .app
        .model_event(Event::VisionAvailable(true));
    chat.state_mut().app.model_event(Event::Ready);
    chat.run();

    // Readiness never auto-sends staged draft attachments.
    assert!(chat.state().commands.try_recv().is_err());
    assert_eq!(chat.state().app.draft_attachments.len(), 2);
    assert!(
        !chat
            .get_by_role_and_label(egui::Role::Button, "Send  ↑")
            .accesskit_node()
            .is_disabled()
    );

    chat.get_by_role_and_label(egui::Role::Button, "Remove shot.png")
        .click();
    chat.run();
    assert!(
        chat.query_by_role_and_label(egui::Role::Button, "Remove shot.png")
            .is_none()
    );
    assert_eq!(chat.state().app.draft_attachments.len(), 1);

    chat.get_by_role_and_label(egui::Role::Button, "Send  ↑")
        .click();
    chat.run_steps(8);

    match chat.state().commands.try_recv() {
        Ok(Command::Send { text, images, .. }) => {
            assert!(text.contains("notes.rs"));
            assert!(text.contains("fn main() {}"));
            assert!(images.is_empty());
        }
        other => {
            return Err(io::Error::other(format!(
                "expected Command::Send, got {:?}",
                other.err()
            )));
        }
    }
    assert!(chat.state().commands.try_recv().is_err());
    Ok(())
}

#[test]
fn media_attachments_require_vision_capability_to_send_and_open_lightbox() -> io::Result<()> {
    let mut chat = harness([1180.0, 900.0], false);
    chat.state_mut().app.model = ModelLifecycle::Ready;
    chat.state_mut().app.vision_available = false;

    let image = test_image_attachment("diagram.png", [40, 180, 90, 255])?;
    let (thumb_video, frame_one) = test_png_payload([20, 90, 200, 255])?;
    let (_, frame_two) = test_png_payload([200, 180, 20, 255])?;
    let video = crate::attachment_import::Attachment::Video {
        name: "clip.mp4".to_owned(),
        width: 2,
        height: 2,
        duration_ms: 2_500,
        frames: Arc::from(vec![
            crate::attachment_import::VideoFrame {
                timestamp_ms: 0,
                data_url: frame_one,
            },
            crate::attachment_import::VideoFrame {
                timestamp_ms: 1_250,
                data_url: frame_two,
            },
        ]),
        thumbnail_png: crate::attachment_import::PrehashedPng::from(thumb_video),
    };

    assert_eq!(
        chat.state_mut()
            .app
            .append_draft_attachments(vec![image, video]),
        None
    );
    chat.run();

    assert!(
        chat.get_by_role_and_label(egui::Role::Button, "Send  ↑")
            .accesskit_node()
            .is_disabled()
    );
    chat.state_mut().app.submit();
    assert!(chat.state().commands.try_recv().is_err());

    // Inspecting a staged video chip opens the media lightbox with frame stepping.
    chat.get_by_role_and_label(egui::Role::Button, "Inspect clip.mp4")
        .click();
    chat.run();
    assert!(chat.get_by_label("Attachment preview").rect().is_positive());
    chat.get_by_role_and_label(egui::Role::Button, "Next frame")
        .click();
    chat.run();
    assert!(
        !chat
            .get_by_role_and_label(egui::Role::Button, "Previous frame")
            .accesskit_node()
            .is_disabled()
    );
    chat.get_by_role_and_label(egui::Role::Button, "Close")
        .click();
    chat.run();
    assert!(
        chat.query_by_role_and_label(egui::Role::Dialog, "Attachment preview")
            .is_none()
    );
    assert!(chat.state().app.lightbox.is_none());

    chat.state_mut().app.vision_available = true;
    chat.run();
    assert!(chat.state().app.vision_available);
    assert_eq!(chat.state().app.model, ModelLifecycle::Ready);
    assert!(
        !chat
            .get_by_role_and_label(egui::Role::Button, "Send  ↑")
            .accesskit_node()
            .is_disabled()
    );

    chat.get_by_role_and_label(egui::Role::Button, "Send  ↑")
        .click();
    chat.run_steps(8);

    match chat.state().commands.try_recv() {
        Ok(Command::Send { images, .. }) => {
            assert_eq!(images.len(), 3);
            assert!(
                images
                    .iter()
                    .all(|url| url.starts_with("data:image/png;base64,"))
            );
        }
        other => {
            return Err(io::Error::other(format!(
                "expected Command::Send, got {:?}",
                other.err()
            )));
        }
    }
    assert!(chat.state().app.draft_attachments.is_empty());

    // Transcript renders attachment preview buttons that open the lightbox too.
    chat.get_by_role_and_label(egui::Role::Button, "Inspect diagram.png")
        .click();
    chat.run();
    assert!(chat.get_by_label("Attachment preview").rect().is_positive());
    Ok(())
}

#[test]
fn audio_file_completion_leaves_editable_prompt_in_composer_before_send() {
    let mut chat = harness([1180.0, 860.0], false);
    {
        let app = &mut chat.state_mut().app;
        app.transcription_source = Some(crate::audio_stream::InputKind::File);
        app.dictation_requested = true;
        app.dictation_finishing = true;
        app.microphone_generation = Some(7);
    }
    // The active transcription spinner deliberately keeps requesting frames.
    chat.run_steps(2);

    let ctx = chat.ctx.clone();
    {
        let app = &mut chat.state_mut().app;
        app.speech_event(speech::Event::TranscriptPart {
            generation: 7,
            text: "Draft from audio".into(),
        });
        app.speech_event(speech::Event::TranscriptFinished { generation: 7 });
        app.flush_voice_transcript(&ctx);
    }
    chat.run();

    assert!(chat.state().commands.try_recv().is_err());
    assert!(!chat.state().app.file_transcription_active());
    assert_eq!(chat.state().app.input, "Draft from audio");

    let composer = chat.get_by_role_and_label(egui::Role::MultilineTextInput, "Message");
    assert!(composer.is_focused());
    composer.type_text(" with edits");
    chat.run();

    assert_eq!(chat.state().app.input, "Draft from audio with edits");
    assert!(chat.state().commands.try_recv().is_err());

    chat.key_press(egui::Key::Enter);
    chat.run_steps(4);

    assert!(matches!(
        chat.state().commands.try_recv(),
        Ok(Command::Send { text, .. }) if text == "Draft from audio with edits"
    ));
}

#[test]
fn queued_messages_strip_edit_remove_clear_sidebar_badge_and_send_next() {
    for size in [[1180.0, 860.0], [480.0, 480.0]] {
        let mut chat = harness(size, false);
        let bounds = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::from(size));
        chat.state_mut().app.input = "First prompt".into();
        chat.state_mut().app.submit();
        assert!(matches!(
            chat.state().commands.try_recv(),
            Ok(Command::Send { .. })
        ));
        chat.run();

        let queue_rect = chat
            .get_by_role_and_label(egui::Role::Button, "Queue  ↑")
            .rect();
        let stop_rect = chat
            .get_by_role_and_label(egui::Role::Button, "Stop")
            .rect();
        assert!(bounds.contains_rect(queue_rect));
        assert!(bounds.contains_rect(stop_rect));

        // Attachment menu keeps Text files and Images and Videos enabled while generating.
        chat.get_by_role_and_label(egui::Role::Button, "Add attachment")
            .click();
        chat.run_steps(4);
        assert!(
            chat.get_by_role_and_label(egui::Role::Button, "Audio files")
                .accesskit_node()
                .is_disabled()
        );
        assert!(
            !chat
                .get_by_role_and_label(egui::Role::Button, "Text files")
                .accesskit_node()
                .is_disabled()
        );
        assert!(
            !chat
                .get_by_role_and_label(egui::Role::Button, "Images and Videos")
                .accesskit_node()
                .is_disabled()
        );
        chat.key_press(egui::Key::Escape);
        chat.run_steps(4);

        let composer = chat.get_by_role_and_label(egui::Role::MultilineTextInput, "Message");
        composer.focus();
        composer.type_text("Queued via Enter");
        chat.run();
        chat.key_press(egui::Key::Enter);
        chat.run();

        let composer = chat.get_by_role_and_label(egui::Role::MultilineTextInput, "Message");
        composer.type_text("Queued via button");
        chat.run();
        chat.get_by_role_and_label(egui::Role::Button, "Queue  ↑")
            .click();
        chat.run();

        assert_eq!(chat.state().app.queued_messages.len(), 2);
        assert!(chat.get_by_label("2 queued messages").rect().is_positive());
        assert!(chat.get_by_label("Up next").rect().is_positive());
        assert!(chat.get_by_label("Queued via Enter").rect().is_positive());
        assert!(chat.get_by_label("Queued via button").rect().is_positive());

        // Edit is disabled while composer has unsent text, and enabled when empty.
        let composer = chat.get_by_role_and_label(egui::Role::MultilineTextInput, "Message");
        composer.type_text("Unsent text");
        chat.run();
        assert!(
            chat.get_by_role_and_label(egui::Role::Button, "Edit queued message 1")
                .accesskit_node()
                .is_disabled()
        );
        chat.state_mut().app.input.clear();
        chat.run();
        assert!(
            !chat
                .get_by_role_and_label(egui::Role::Button, "Edit queued message 1")
                .accesskit_node()
                .is_disabled()
        );
        chat.get_by_role_and_label(egui::Role::Button, "Edit queued message 1")
            .click();
        chat.run();
        assert_eq!(chat.state().app.input, "Queued via Enter");
        assert_eq!(chat.state().app.queued_messages.len(), 1);
        assert!(chat.get_by_label("1 queued message").rect().is_positive());

        // Re-queue edited item, then remove an item and test Clear + Send next.
        chat.get_by_role_and_label(egui::Role::Button, "Queue  ↑")
            .click();
        chat.run();
        assert_eq!(chat.state().app.queued_messages.len(), 2);

        chat.get_by_role_and_label(egui::Role::Button, "Remove queued message 1")
            .click();
        chat.run();
        assert_eq!(chat.state().app.queued_messages.len(), 1);
        assert!(chat.get_by_label("Queued via Enter").rect().is_positive());

        let owner = chat.state().app.active_conversation;
        // Stop generation in owner so it is paused with 1 queued message, then
        // switch to a new conversation and verify the inactive sidebar badge.
        chat.state_mut()
            .app
            .model_event(Event::Text("Partial answer".into()));
        chat.get_by_role_and_label(egui::Role::Button, "Stop")
            .click();
        chat.run();
        assert!(matches!(
            chat.state().commands.try_recv(),
            Ok(Command::Stop)
        ));
        chat.state_mut()
            .app
            .model_event(Event::Stopping("First prompt".into()));
        chat.state_mut().app.model_event(Event::Stopped);
        chat.run();
        assert!(matches!(
            chat.state().commands.try_recv(),
            Ok(Command::RestoreChat(_))
        ));
        open_sidebar(&mut chat, size);
        chat.get_by_role_and_label(egui::Role::Button, "+ New conversation")
            .click();
        chat.run();
        assert!(matches!(
            chat.state().commands.try_recv(),
            Ok(Command::NewChat)
        ));
        open_sidebar(&mut chat, size);
        chat.get_by_role_and_label(egui::Role::Button, "First prompt 1 queued")
            .click();
        chat.run();
        assert!(matches!(
            chat.state().commands.try_recv(),
            Ok(Command::RestoreChat(_))
        ));
        assert_eq!(chat.state().app.active_conversation, owner);
        assert!(chat.get_by_label("1 queued message").rect().is_positive());
        assert!(chat.get_by_label("Paused").rect().is_positive());
        chat.get_by_role_and_label(egui::Role::Button, "Send next queued message")
            .click();
        chat.run();
        assert!(matches!(
            chat.state().commands.try_recv(),
            Ok(Command::Send { text, .. }) if text == "Queued via Enter"
        ));
        assert!(chat.state().app.queued_messages.is_empty());

        // Queue another item and verify Clear removes it.
        let composer = chat.get_by_role_and_label(egui::Role::MultilineTextInput, "Message");
        composer.focus();
        composer.type_text("To be cleared");
        chat.run();
        chat.key_press(egui::Key::Enter);
        chat.run();
        assert_eq!(chat.state().app.queued_messages.len(), 1);
        chat.get_by_role_and_label(egui::Role::Button, "Clear queued messages")
            .click();
        chat.run();
        assert!(chat.state().app.queued_messages.is_empty());
        assert!(chat.query_by_label("1 queued message").is_none());
    }
}

#[test]
fn conversation_wheel_scroll_requests_repaint_until_settled_without_looping() {
    let mut chat = harness([900.0, 760.0], false);
    for index in 0..24 {
        chat.state_mut().app.transcript.push(
            Role::Assistant,
            format!("Scrollable message {index}.\nLine 2.\nLine 3."),
        );
    }
    chat.state_mut().app.transcript.remove_empty_response();
    chat.run();

    let target = chat.get_by_label("Scrollable message 23.\nLine 2.\nLine 3.");
    let before_y = target.rect().min.y;
    let scroll_center = target.rect().center();
    chat.hover_at(scroll_center);
    chat.step();
    chat.input_mut().events.push(egui::Event::MouseWheel {
        unit: egui::MouseWheelUnit::Line,
        delta: egui::vec2(0.0, 2.0),
        phase: egui::TouchPhase::Move,
        source: egui::MouseWheelSource::Wheel,
        modifiers: egui::Modifiers::NONE,
    });
    chat.step();
    assert!(chat.ctx.has_requested_repaint());

    // Running to completion must settle all smoothing frames without an infinite repaint loop.
    chat.run();
    assert!(!chat.ctx.has_requested_repaint());
    assert!(
        chat.query_by_label("Scrollable message 23.\nLine 2.\nLine 3.")
            .is_none_or(|node| node.rect().min.y > before_y)
    );
}

#[test]
fn conversation_wheel_scroll_moves_content_on_the_first_frame() {
    let mut chat = harness([900.0, 760.0], false);
    for index in 0..24 {
        chat.state_mut().app.transcript.push(
            Role::Assistant,
            format!("Scrollable message {index}.\nLine 2.\nLine 3."),
        );
    }
    chat.state_mut().app.transcript.remove_empty_response();
    chat.run();

    let target = chat.get_by_label("Scrollable message 23.\nLine 2.\nLine 3.");
    let before_y = target.rect().min.y;
    chat.hover_at(target.rect().center());
    chat.step();

    chat.input_mut().events.push(egui::Event::MouseWheel {
        unit: egui::MouseWheelUnit::Point,
        delta: egui::vec2(0.0, 6.0),
        phase: egui::TouchPhase::Move,
        source: egui::MouseWheelSource::Trackpad,
        modifiers: egui::Modifiers::NONE,
    });
    chat.step();

    let after_y = chat
        .get_by_label("Scrollable message 23.\nLine 2.\nLine 3.")
        .rect()
        .min
        .y;
    assert!(
        (after_y - (before_y + 6.0)).abs() < 0.5,
        "expected immediate same-frame scroll from {before_y} to {}, got {after_y}",
        before_y + 6.0
    );
}

#[test]
fn composer_balances_bottom_action_padding_and_insets_caret() {
    let mut chat = harness([1180.0, 860.0], false);
    chat.state_mut().app.input.clear();
    chat.run();
    chat.get_by_role_and_label(egui::Role::MultilineTextInput, "Message")
        .focus();
    chat.run();

    let frame = chat
        .ctx
        .data(|data| data.get_temp::<egui::Rect>(egui::Id::unique("composer-frame")));
    let geometry = chat.ctx.data(|data| {
        data.get_temp::<(Option<egui::Rect>, egui::Rect, egui::Vec2)>(egui::Id::unique(
            "composer-viewport",
        ))
    });
    let send = chat
        .get_by_role_and_label(egui::Role::Button, "Send  ↑")
        .rect();

    assert!(
        frame.is_some_and(|frame| (frame.bottom() - send.bottom() - 8.0).abs() < 1.0),
        "expected 8pt bottom padding below Send button, got frame={frame:?} send={send:?}"
    );
    assert!(
        geometry.is_some_and(|(caret, viewport, _)| {
            caret.is_some_and(|caret| {
                caret.left() >= viewport.left() + 3.5
                    && caret.top() >= viewport.top() + 1.5
                    && viewport.contains_rect(caret)
            })
        }),
        "expected focused caret inset right and down inside viewport, got {geometry:?}"
    );
}
