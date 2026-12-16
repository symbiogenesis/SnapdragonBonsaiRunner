//! Native Settings keeps scope, focus and modal ownership explicit.
use super::*;
use egui_kittest::{
    Harness,
    kittest::{NodeT as _, Queryable as _},
};

struct Fixture {
    app: State,
    commands: Receiver<Command>,
    _events: client::EventSender,
}

fn harness(size: [f32; 2], render: bool) -> Harness<'static, Fixture> {
    let (commands, incoming) = mpsc::channel();
    let (events, incoming_events) = client::event_channel();
    let mut app = State::create(commands, incoming_events, None, None);
    app.preview = false;
    app.model = ModelLifecycle::Ready;
    app.input = "Keep my next draft 🌱".into();
    app.transcript.push(Role::User, "A question to find".into());
    app.transcript
        .push(Role::Assistant, "A thoughtful answer to find".into());
    app.transcript.remove_empty_response();
    let builder = Harness::builder()
        .with_size(size)
        .with_context_setup(configure_test_context);
    let builder = if render {
        let mut setup = eframe::egui_wgpu::WgpuSetupCreateNew::without_display_handle();
        setup.instance_descriptor.backends = wgpu::Backends::DX12;
        builder.wgpu_setup(eframe::egui_wgpu::WgpuSetup::CreateNew(setup))
    } else {
        builder
    };
    builder.build_ui_state(
        |ui, fixture: &mut Fixture| {
            fixture.app.handle_input_shortcuts(ui.ctx());
            fixture.app.draw(ui);
            fixture.app.flush_voice_transcript(ui.ctx());
        },
        Fixture {
            app,
            commands: incoming,
            _events: events,
        },
    )
}

fn open_settings(chat: &mut Harness<'_, Fixture>) {
    if chat
        .query_by_role_and_label(egui::Role::Button, "Settings")
        .is_none()
    {
        chat.get_by_role_and_label(egui::Role::Button, "Conversation menu")
            .click();
        chat.run();
    }
    chat.get_by_role_and_label(egui::Role::Button, "Settings")
        .click();
    chat.run();
    assert!(chat.state().app.show_settings);
}

fn select_page(chat: &mut Harness<'_, Fixture>, page: &str) {
    chat.get_by_role_and_label(egui::Role::Button, page).click();
    chat.run();
}

fn expand_advanced_response(chat: &mut Harness<'_, Fixture>) {
    chat.get_by_role_and_label(egui::Role::DisclosureTriangle, "Advanced response controls")
        .scroll_to_me();
    chat.run();
    chat.get_by_role_and_label(egui::Role::DisclosureTriangle, "Advanced response controls")
        .click();
    chat.run();
}

fn open_thinking(chat: &mut Harness<'_, Fixture>) {
    chat.get_by_role_and_label(egui::Role::Button, "Thinking")
        .click();
    chat.run();
    assert!(chat.query_by_label("Thinking options").is_some());
    assert!(!chat.state().app.show_settings);
}

#[test]
fn thinking_popup_has_only_two_controls_inside_minimum_and_wide_windows() {
    for size in [[480.0, 480.0], [620.0, 640.0], [1180.0, 860.0]] {
        let mut chat = harness(size, false);
        open_thinking(&mut chat);
        let bounds = egui::Rect::from_min_size(egui::Pos2::ZERO, size.into());
        let popup = chat.get_by_label("Thinking options");
        assert_eq!(popup.query_all_by_role(egui::Role::CheckBox).count(), 2);
        assert_eq!(popup.query_all_by_role(egui::Role::ComboBox).count(), 0);
        assert_eq!(popup.query_all_by_role(egui::Role::Slider).count(), 0);
        assert!(chat.query_by_label("Reply length").is_none());
        assert!(chat.query_by_label("Adapter strength").is_none());
        for label in ["Thinking", "Extra effort"] {
            let rect = popup
                .get_by_role_and_label(egui::Role::CheckBox, label)
                .rect();
            assert!(rect.height() >= 28.0 && bounds.contains_rect(rect));
        }
        assert_eq!(chat.state().app.input, "Keep my next draft 🌱");
        assert!(chat.state().commands.try_recv().is_err());
    }
}

#[test]
fn thinking_popup_shows_brain_icon_at_top_left_header() {
    for size in [[480.0, 480.0], [620.0, 640.0], [1180.0, 860.0]] {
        let mut chat = harness(size, false);
        open_thinking(&mut chat);
        let popup = chat.get_by_label("Thinking options");
        let bounds = egui::Rect::from_min_size(egui::Pos2::ZERO, size.into());
        let heading = popup
            .get_by_role_and_label(egui::Role::Label, "Thinking")
            .rect();
        let subtitle = popup
            .get_by_role_and_label(egui::Role::Label, "For this conversation")
            .rect();
        assert!(bounds.contains_rect(heading));
        assert!(bounds.contains_rect(subtitle));
        assert!(heading.bottom() <= subtitle.top() + 2.0);
        assert!(
            heading.left() >= subtitle.left() + 20.0,
            "expected top-left brain icon slot before Thinking heading at {size:?}: heading={heading:?}, subtitle={subtitle:?}"
        );
    }
}

#[test]
fn thinking_popup_changes_are_saved_only_for_the_selected_conversation() {
    let mut chat = harness([620.0, 640.0], false);
    let original = chat.state().app.active_conversation;
    let output_budget = chat.state().app.output_budget;
    chat.state_mut().app.recovery_dirty = false;
    open_thinking(&mut chat);
    assert!(!chat.state().app.recovery_dirty);
    for label in ["Thinking", "Extra effort"] {
        chat.get_by_role_and_label(egui::Role::CheckBox, label)
            .click();
        chat.run();
        assert!(chat.query_by_label("Thinking options").is_some());
    }
    assert!(chat.state().app.enable_thinking && chat.state().app.extra_effort);
    assert!(chat.state().app.recovery_dirty);
    assert_eq!(chat.state().app.output_budget, output_budget);
    chat.key_press(egui::Key::Escape);
    chat.run();
    chat.state_mut().app.new_chat();
    assert!(!chat.state().app.enable_thinking && !chat.state().app.extra_effort);
    chat.state_mut().app.switch_conversation(original);
    chat.run();
    assert!(chat.state().app.enable_thinking && chat.state().app.extra_effort);
    assert_eq!(chat.state().app.input, "Keep my next draft 🌱");
    assert!(
        chat.state()
            .commands
            .try_iter()
            .all(|command| !matches!(command, Command::Send { .. }))
    );
}

#[test]
fn thinking_popup_locks_both_choices_during_generation() {
    let mut chat = harness([620.0, 640.0], false);
    chat.state_mut().app.model = ModelLifecycle::Generating;
    chat.state_mut().app.recovery_dirty = false;
    open_thinking(&mut chat);
    for label in ["Thinking", "Extra effort"] {
        assert!(
            chat.get_by_role_and_label(egui::Role::CheckBox, label)
                .accesskit_node()
                .is_disabled()
        );
    }
    assert!(!chat.state().app.enable_thinking && !chat.state().app.extra_effort);
    assert!(!chat.state().app.recovery_dirty);
    assert!(chat.state().commands.try_recv().is_err());
}

#[test]
fn thinking_popup_keyboard_dismissal_keeps_the_draft_and_active_response() {
    let mut chat = harness([620.0, 640.0], false);
    let owner = chat.state().app.active_conversation;
    chat.state_mut().app.model = ModelLifecycle::Generating;
    chat.state_mut().app.request_conversation = Some(owner);
    chat.get_by_role_and_label(egui::Role::Button, "Thinking")
        .focus();
    chat.key_press(egui::Key::Space);
    chat.run();
    assert!(chat.query_by_label("Thinking options").is_some());
    chat.key_press(egui::Key::Enter);
    chat.run();
    assert!(chat.query_by_label("Thinking options").is_some());
    assert!(chat.state().app.model.is_generating());
    assert!(chat.state().commands.try_recv().is_err());
    chat.key_press(egui::Key::Escape);
    chat.run();
    assert!(chat.query_by_label("Thinking options").is_none());
    assert!(chat.state().app.model.is_generating());
    assert_eq!(chat.state().app.input, "Keep my next draft 🌱");
    assert!(chat.state().commands.try_recv().is_err());
    chat.key_press(egui::Key::Escape);
    chat.run();
    assert!(matches!(
        chat.state().commands.try_recv(),
        Ok(Command::Stop)
    ));
}

#[test]
fn thinking_popup_owns_new_chat_shortcut() {
    for generating in [false, true] {
        let mut chat = harness([620.0, 640.0], false);
        let original = chat.state().app.active_conversation;
        if generating {
            chat.state_mut().app.model = ModelLifecycle::Generating;
            chat.state_mut().app.request_conversation = Some(original);
        }
        open_thinking(&mut chat);
        chat.key_press_modifiers(egui::Modifiers::CTRL, egui::Key::N);
        chat.run();
        assert!(chat.query_by_label("Thinking options").is_some());
        assert_eq!(chat.state().app.active_conversation, original);
        assert_eq!(chat.state().app.conversations.len(), 1);
        assert_eq!(chat.state().app.input, "Keep my next draft \u{1f331}");
        assert_eq!(chat.state().app.model.is_generating(), generating);
        assert!(chat.state().commands.try_recv().is_err());

        chat.key_press(egui::Key::Escape);
        chat.run();
        chat.key_press_modifiers(egui::Modifiers::CTRL, egui::Key::N);
        chat.run();
        assert_ne!(chat.state().app.active_conversation, original);
        assert_eq!(chat.state().app.conversations.len(), 2);
        assert_eq!(chat.state().app.input, "");
        chat.state_mut().app.switch_conversation(original);
        assert_eq!(chat.state().app.input, "Keep my next draft \u{1f331}");
        assert!(
            chat.state()
                .commands
                .try_iter()
                .all(|command| { matches!(command, Command::NewChat | Command::RestoreChat(_)) })
        );
    }
}

#[test]
fn thinking_and_context_popups_replace_each_other() {
    let mut chat = harness([620.0, 640.0], false);
    chat.get_by_role_and_label(egui::Role::Button, "Context")
        .click();
    chat.run();
    assert!(chat.query_by_label("Context window").is_some());
    open_thinking(&mut chat);
    assert!(chat.query_by_label("Context window").is_none());
    chat.get_by_role_and_label(egui::Role::Button, "Context")
        .click();
    chat.run();
    assert!(chat.query_by_label("Thinking options").is_none());
    assert!(chat.query_by_label("Context window").is_some());
    assert!(chat.state().commands.try_recv().is_err());
}

#[test]
fn thinking_popup_capture_when_requested() -> io::Result<()> {
    let Some(value) = std::env::var_os("BONSAI_UI_CAPTURE_DIRECTORY") else {
        return Ok(());
    };
    let directory = std::path::PathBuf::from(value);
    bonsai_windows_credentials::validate_external_path(&directory)?;
    std::fs::create_dir_all(&directory)?;
    for (name, size, theme) in [
        (
            "thinking-popup-wide.png",
            [1180.0, 860.0],
            appearance::Theme::Dark,
        ),
        (
            "thinking-popup-minimum.png",
            [480.0, 480.0],
            appearance::Theme::Dark,
        ),
        (
            "thinking-popup-light.png",
            [620.0, 640.0],
            appearance::Theme::Light,
        ),
    ] {
        let mut chat = harness(size, true);
        chat.state_mut().app.appearance.theme = theme;
        chat.state().app.appearance.apply(&chat.ctx);
        chat.state_mut().app.enable_thinking = true;
        chat.run();
        open_thinking(&mut chat);
        chat.render()
            .map_err(io::Error::other)?
            .save(directory.join(name))
            .map_err(io::Error::other)?;
        assert!(chat.state().app.worker.is_none());
        assert!(chat.state().app.speech.is_none());
    }
    Ok(())
}

#[test]
fn settings_modal_keeps_navigation_and_dismissal_inside_small_and_large_windows() {
    for size in [
        [480.0, 480.0],
        [620.0, 640.0],
        [1180.0, 480.0],
        [1180.0, 860.0],
    ] {
        let mut chat = harness(size, false);
        open_settings(&mut chat);
        for page in [
            "Response",
            "Appearance",
            "Memory",
            "Voice",
            "Privacy",
            "Application",
        ] {
            select_page(&mut chat, page);
            let scope = if page == "Response" {
                "This conversation"
            } else {
                "All conversations · This device"
            };
            assert!(chat.get_by_label(scope).rect().is_positive());
            for label in [
                "Response",
                "Appearance",
                "Memory",
                "Voice",
                "Privacy",
                "Application",
                "Close settings",
                "Done",
            ] {
                let rect = chat.get_by_role_and_label(egui::Role::Button, label).rect();
                assert!(
                    rect.is_positive()
                        && rect.left() >= 0.0
                        && rect.top() >= 0.0
                        && rect.right() <= size[0]
                        && rect.bottom() <= size[1],
                    "Settings control {label} on {page} escaped {size:?}: {rect:?}"
                );
            }
            if page == "Response" {
                let done = chat
                    .get_by_role_and_label(egui::Role::Button, "Done")
                    .rect();
                for label in ["Thinking", "Extra effort"] {
                    let rect = chat
                        .get_by_role_and_label(egui::Role::CheckBox, label)
                        .rect();
                    assert!(
                        rect.is_positive() && rect.top() >= 0.0 && rect.bottom() < done.top(),
                        "Response control {label} is not initially visible at {size:?}: {rect:?}"
                    );
                }
            }
        }
        assert_eq!(chat.state().app.input, "Keep my next draft 🌱");
        assert!(chat.state().commands.try_recv().is_err());
        chat.get_by_role_and_label(egui::Role::Button, "Done")
            .click();
        chat.run();
        assert!(!chat.state().app.show_settings);
        assert_eq!(
            chat.ctx.memory(egui::Memory::focused),
            chat.state().app.composer_id
        );
    }
}

#[test]
fn settings_modal_escape_preserves_generation_speech_find_and_the_unsent_draft() {
    for size in [[1180.0, 860.0], [620.0, 640.0]] {
        let mut chat = harness(size, false);
        chat.key_press_modifiers(egui::Modifiers::CTRL, egui::Key::F);
        chat.run();
        chat.get_by_role_and_label(egui::Role::TextInput, "Find in conversation")
            .type_text("find");
        chat.run();
        chat.state_mut().app.model = ModelLifecycle::Generating;
        chat.state_mut().app.speaking = true;
        let original = chat.state().app.active_conversation;
        open_settings(&mut chat);
        chat.key_press_modifiers(egui::Modifiers::CTRL, egui::Key::N);
        chat.key_press_modifiers(egui::Modifiers::CTRL, egui::Key::F);
        chat.key_press(egui::Key::F3);
        chat.key_press(egui::Key::Enter);
        chat.run();
        assert_eq!(chat.state().app.active_conversation, original);
        assert_eq!(chat.state().app.conversations.len(), 1);
        assert!(chat.state().app.show_settings);
        assert!(chat.state().commands.try_recv().is_err());
        chat.key_press(egui::Key::Escape);
        chat.run();
        assert!(!chat.state().app.show_settings);
        assert!(chat.state().app.model.is_generating());
        assert!(chat.state().app.speaking);
        assert!(chat.query_by_label("Find in conversation").is_some());
        assert_eq!(chat.state().app.input, "Keep my next draft 🌱");
        assert!(chat.state().commands.try_recv().is_err());
    }
}

#[test]
fn settings_modal_owns_shortcuts_on_the_first_frame_it_opens() {
    let mut chat = harness([1180.0, 860.0], false);
    chat.get_by_role_and_label(egui::Role::MultilineTextInput, "Message")
        .focus();
    chat.run();
    chat.state_mut().app.show_settings = true;
    chat.key_press_modifiers(egui::Modifiers::CTRL, egui::Key::N);
    chat.key_press_modifiers(egui::Modifiers::CTRL, egui::Key::F);
    chat.key_press(egui::Key::Enter);
    chat.run();
    assert!(chat.state().app.show_settings);
    assert_eq!(chat.state().app.conversations.len(), 1);
    assert_eq!(chat.state().app.input, "Keep my next draft 🌱");
    assert!(chat.query_by_label("Find in conversation").is_none());
    assert!(chat.state().commands.try_recv().is_err());
}

#[test]
fn voice_settings_toggle_speech_edits_independently_without_changing_the_draft() -> io::Result<()> {
    let mut chat = harness([1180.0, 860.0], false);
    let (mut request, directory) = startup_tests::fixture_with_broker(false)?;
    request.asr_edit_preference = Some(true);
    request.tts_edit_preference = Some(true);
    chat.state_mut().app.setup.request = Some(request);
    chat.state_mut().app.setup.broker = Some(directory.join("broker.exe"));
    let draft = chat.state().app.input.clone();
    open_settings(&mut chat);
    select_page(&mut chat, "Voice");
    let asr = "Use smaller transcription model with recovery";
    let tts = "Use VoiceDesign edit for read aloud";
    for (label, original_asr, original_tts) in [
        (asr, true, false),
        (tts, true, true),
        (asr, false, true),
        (tts, false, false),
    ] {
        chat.get_by_role_and_label(egui::Role::CheckBox, label)
            .scroll_to_me();
        chat.run();
        chat.get_by_role_and_label(egui::Role::CheckBox, label)
            .click();
        chat.run();
        let prefs = chat.state().app.appearance;
        assert_eq!(prefs.original_asr, original_asr);
        assert_eq!(prefs.original_tts, original_tts);
        assert_eq!(
            chat.query_by_role_and_label(egui::Role::Button, "Apply speech changes")
                .is_some(),
            original_asr || original_tts
        );
        assert_eq!(chat.state().app.input, draft);
        assert!(chat.state().commands.try_recv().is_err());
    }
    chat.state_mut().app.preview = true;
    chat.run();
    assert!(chat.query_by_label(asr).is_none());
    assert!(chat.query_by_label(tts).is_none());
    std::fs::remove_dir_all(directory)
}

#[test]
fn settings_response_scope_stays_with_its_conversation_and_voice_is_shared() {
    let mut chat = harness([1180.0, 860.0], false);
    let original = chat.state().app.active_conversation;
    chat.state_mut().app.recovery_dirty = false;
    open_settings(&mut chat);
    assert!(!chat.state().app.recovery_dirty);
    chat.get_by_role_and_label(egui::Role::CheckBox, "Thinking")
        .click();
    chat.run();
    assert!(chat.state().app.enable_thinking);
    assert!(chat.state().app.recovery_dirty);
    select_page(&mut chat, "Voice");
    chat.get_by_role_and_label(egui::Role::MultilineTextInput, "Voice profile")
        .focus();
    chat.run();
    chat.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
    chat.run();
    chat.get_by_role_and_label(egui::Role::MultilineTextInput, "Voice profile")
        .type_text("A clear, measured storytelling voice.");
    chat.run();
    let voice = chat.state().app.voice_profile.clone();
    assert_eq!(voice, "A clear, measured storytelling voice.");
    chat.get_by_role_and_label(egui::Role::Button, "Done")
        .click();
    chat.run();
    chat.state_mut().app.new_chat();
    let other = chat.state().app.active_conversation;
    assert_ne!(other, original);
    assert!(!chat.state().app.enable_thinking);
    assert_eq!(chat.state().app.voice_profile, voice);
    chat.state_mut().app.switch_conversation(original);
    assert!(chat.state().app.enable_thinking);
    assert_eq!(chat.state().app.voice_profile, voice);
    assert_eq!(chat.state().app.input, "Keep my next draft 🌱");
}

#[test]
fn settings_response_controls_stay_locked_while_a_response_is_generating() {
    let mut chat = harness([1180.0, 860.0], false);
    chat.state_mut().app.daisyrose_available = true;
    chat.state_mut().app.model = ModelLifecycle::Generating;
    open_settings(&mut chat);
    assert!(
        chat.get_by_role_and_label(egui::Role::CheckBox, "Thinking")
            .accesskit_node()
            .is_disabled()
    );
    expand_advanced_response(&mut chat);
    chat.get_by_role_and_label(egui::Role::ComboBox, "Output cap")
        .scroll_to_me();
    chat.run();
    assert!(
        chat.get_by_role_and_label(egui::Role::ComboBox, "Output cap")
            .accesskit_node()
            .is_disabled()
    );
    assert!(
        chat.get_by_role_and_label(egui::Role::CheckBox, "Auto-continue long responses")
            .accesskit_node()
            .is_disabled()
    );
    for label in ["Disable adapters and steering", "Use loaded defaults"] {
        chat.get_by_role_and_label(egui::Role::Button, label)
            .scroll_to_me();
        chat.run();
        assert!(
            chat.get_by_role_and_label(egui::Role::Button, label)
                .accesskit_node()
                .is_disabled()
        );
    }
    chat.get_by_role_and_label(egui::Role::Slider, "DaisyRose scale")
        .scroll_to_me();
    chat.run();
    assert!(
        chat.get_by_role_and_label(egui::Role::Slider, "DaisyRose scale")
            .accesskit_node()
            .is_disabled()
    );
    assert!(!chat.state().app.enable_thinking);
    assert!(chat.state().commands.try_recv().is_err());
}

#[test]
fn settings_popup_escape_closes_the_combo_before_the_modal() {
    for size in [[1180.0, 860.0], [620.0, 640.0]] {
        let mut chat = harness(size, false);
        open_settings(&mut chat);
        expand_advanced_response(&mut chat);
        chat.get_by_role_and_label(egui::Role::ComboBox, "Output cap")
            .scroll_to_me();
        chat.run();
        chat.get_by_role_and_label(egui::Role::ComboBox, "Output cap")
            .click();
        chat.run();
        assert!(egui::Popup::is_any_open(&chat.ctx));
        chat.key_press(egui::Key::Escape);
        chat.run();
        assert!(!egui::Popup::is_any_open(&chat.ctx));
        assert!(chat.state().app.show_settings);
        chat.key_press(egui::Key::Escape);
        chat.run();
        assert!(!chat.state().app.show_settings);
        assert_eq!(chat.state().app.input, "Keep my next draft 🌱");
        assert!(chat.state().commands.try_recv().is_err());
    }
}

#[test]
fn settings_reply_limit_is_advanced_and_keeps_each_conversations_choice() {
    for size in [[1180.0, 860.0], [620.0, 640.0]] {
        let mut chat = harness(size, false);
        let original = chat.state().app.active_conversation;
        chat.state_mut().app.recovery_dirty = false;
        assert!(
            chat.query_by_role_and_label(egui::Role::ComboBox, "Output cap")
                .is_none()
        );
        open_settings(&mut chat);
        assert!(
            chat.query_by_role_and_label(egui::Role::ComboBox, "Output cap")
                .is_none()
        );
        expand_advanced_response(&mut chat);
        chat.get_by_role_and_label(egui::Role::ComboBox, "Output cap")
            .scroll_to_me();
        chat.run();
        chat.get_by_role_and_label(egui::Role::ComboBox, "Output cap")
            .click();
        chat.run();
        chat.get_by_label("1024 tokens").click();
        chat.run();
        assert_eq!(chat.state().app.output_budget, 1);
        assert!(chat.state().app.auto_continue);
        chat.state_mut().app.recovery_dirty = false;
        chat.get_by_role_and_label(egui::Role::CheckBox, "Auto-continue long responses")
            .click();
        chat.run();
        assert!(!chat.state().app.auto_continue);
        assert!(chat.state().app.recovery_dirty);
        chat.state_mut().app.recovery_dirty = false;
        chat.get_by_role_and_label(egui::Role::CheckBox, "Auto-continue long responses")
            .click();
        chat.run();
        assert!(chat.state().app.auto_continue);
        assert!(chat.state().app.recovery_dirty);
        chat.get_by_role_and_label(egui::Role::CheckBox, "Auto-continue long responses")
            .click();
        chat.run();
        assert!(!chat.state().app.auto_continue);
        assert!(chat.state().commands.try_recv().is_err());
        chat.get_by_role_and_label(egui::Role::Button, "Done")
            .click();
        chat.run();
        if size[0] > 1000.0 {
            chat.state_mut().app.submit();
            assert!(matches!(
                chat.state().commands.try_recv(),
                Ok(Command::Send {
                    auto_continue: false,
                    ..
                })
            ));
            chat.state_mut()
                .app
                .model_event(Event::Stopping("Keep my next draft 🌱".into()));
            chat.state_mut().app.model_event(Event::Stopped);
            chat.state_mut().app.input = "Keep my next draft 🌱".into();
        }
        chat.state_mut().app.new_chat();
        assert_eq!(chat.state().app.output_budget, 3);
        assert!(chat.state().app.auto_continue);
        chat.state_mut().app.switch_conversation(original);
        chat.run();
        assert_eq!(chat.state().app.output_budget, 1);
        assert!(!chat.state().app.auto_continue);
        assert_eq!(chat.state().app.input, "Keep my next draft 🌱");
        assert!(
            chat.state()
                .commands
                .try_iter()
                .all(|command| !matches!(command, Command::Send { .. }))
        );
    }
}

#[test]
fn settings_modal_capture_when_requested() -> io::Result<()> {
    let Some(value) = std::env::var_os("BONSAI_UI_CAPTURE_DIRECTORY") else {
        return Ok(());
    };
    let directory = std::path::PathBuf::from(value);
    bonsai_windows_credentials::validate_external_path(&directory)?;
    std::fs::create_dir_all(&directory)?;
    for (name, size) in [
        ("settings-response-minimum.png", [480.0, 480.0]),
        ("settings-response-wide.png", [1180.0, 860.0]),
        ("settings-response-narrow.png", [620.0, 640.0]),
    ] {
        let mut chat = harness(size, true);
        open_settings(&mut chat);
        chat.render()
            .map_err(io::Error::other)?
            .save(directory.join(name))
            .map_err(io::Error::other)?;
        assert!(chat.state().app.worker.is_none());
        assert!(chat.state().app.speech.is_none());
    }
    Ok(())
}

#[test]
fn memory_settings_and_advanced_cognitive_controls_round_trip() {
    let mut chat = harness([1180.0, 860.0], false);
    chat.state_mut().app.cognitive_controls_available = true;
    open_settings(&mut chat);
    expand_advanced_response(&mut chat);
    for combo_label in [
        "Extra effort strategy",
        "Reasoning effort",
        "Thinking budget",
        "Sampling preset",
    ] {
        assert!(
            chat.query_by_role_and_label(egui::Role::ComboBox, combo_label)
                .is_some(),
            "missing ComboBox {combo_label}"
        );
    }

    select_page(&mut chat, "Memory");
    assert!(!chat.state().app.memory.search_conversations);
    chat.state_mut().app.recovery_dirty = false;
    chat.get_by_role_and_label(
        egui::Role::CheckBox,
        "Let the model search other conversations",
    )
    .click();
    chat.run();
    assert!(chat.state().app.memory.search_conversations);
    assert!(chat.state().app.recovery_dirty);
    chat.get_by_role_and_label(
        egui::Role::CheckBox,
        "Let the model search other conversations",
    )
    .click();
    chat.run();
    assert!(!chat.state().app.memory.search_conversations);
    assert!(chat.query_by_label("Persistent instructions").is_some());
    assert!(
        chat.query_by_role_and_label(egui::Role::Button, "Add card")
            .is_some()
    );
    assert!(
        chat.query_by_role_and_label(egui::Role::DisclosureTriangle, "Active context inspector")
            .is_some()
    );
}

#[test]
fn thinking_button_collapses_to_brain_icon_when_narrow() {
    let mut compact = harness([480.0, 480.0], false);
    compact.run();
    let compact_btn = compact.get_by_role_and_label(egui::Role::Button, "Thinking");
    let compact_rect = compact_btn.rect();
    assert!(compact_rect.width() <= 40.0);
    assert!(compact_rect.height() >= 32.0);
    assert!(compact_btn.accesskit_node().toggled().is_none());
    compact_btn.click();
    compact.run();
    assert!(compact.query_by_label("Thinking options").is_some());

    for size in [[620.0, 640.0], [1180.0, 860.0]] {
        let mut wide = harness(size, false);
        wide.run();
        let wide_rect = wide
            .get_by_role_and_label(egui::Role::Button, "Thinking")
            .rect();
        assert!(wide_rect.width() > 60.0);
    }

    let mut busy_narrow = harness([620.0, 640.0], false);
    let owner = busy_narrow.state().app.active_conversation;
    busy_narrow.state_mut().app.model = ModelLifecycle::Generating;
    busy_narrow.state_mut().app.request_conversation = Some(owner);
    busy_narrow.state_mut().app.speaking = true;
    busy_narrow.run();
    let busy_rect = busy_narrow
        .get_by_role_and_label(egui::Role::Button, "Thinking")
        .rect();
    assert!(busy_rect.width() <= 40.0);
}

#[test]
fn runtime_vision_projector_selector_respects_prism_gate_cli_override_and_reload_visibility() {
    use bonsai_cpu_policy::VisionProjector;

    let mut chat = harness([1180.0, 860.0], false);
    {
        let app = &mut chat.state_mut().app;
        app.zwz2_supported = false;
        app.vision_available = true;
        app.vision_projector = Some(VisionProjector::Bonsai);
    }
    open_settings(&mut chat);
    select_page(&mut chat, "Application");

    assert!(
        chat.query_by_label("Vision projector: Bonsai 2.5 Q8_0")
            .is_some()
    );
    assert!(chat.query_by_label("Requires Prism >= 0.1.55").is_some());
    assert!(
        chat.get_by_role_and_label(egui::Role::Button, "ZwZ2 Q8_0 (Apache-2.0)")
            .accesskit_node()
            .is_disabled()
    );
    assert!(
        chat.query_by_role_and_label(egui::Role::Button, "Reload model to apply")
            .is_none()
    );

    // Enabling Prism >= 0.1.55 unlocks ZwZ2 and surfaces Reload model to apply when selected.
    chat.state_mut().app.zwz2_supported = true;
    chat.run();
    assert!(chat.query_by_label("Requires Prism >= 0.1.55").is_none());
    chat.get_by_role_and_label(egui::Role::Button, "ZwZ2 Q8_0 (Apache-2.0)")
        .scroll_to_me();
    chat.run();
    let zwz2_btn = chat.get_by_role_and_label(egui::Role::Button, "ZwZ2 Q8_0 (Apache-2.0)");
    assert!(!zwz2_btn.accesskit_node().is_disabled());
    zwz2_btn.click();
    chat.run();
    assert_eq!(
        chat.state().app.appearance.vision_projector_preference,
        Some(VisionProjector::Zwz2)
    );
    assert!(
        chat.query_by_role_and_label(egui::Role::Button, "Reload model to apply")
            .is_some()
    );

    // Visibility tracks Ready | Stopped | Retryable and hides during Generating or Preview.
    for (lifecycle, preview, expected_visible) in [
        (ModelLifecycle::Generating, false, false),
        (ModelLifecycle::Stopped, false, true),
        (ModelLifecycle::Retryable, false, true),
        (ModelLifecycle::Ready, true, false),
        (ModelLifecycle::Ready, false, true),
    ] {
        chat.state_mut().app.model = lifecycle;
        chat.state_mut().app.preview = preview;
        chat.run();
        assert_eq!(
            chat.query_by_role_and_label(egui::Role::Button, "Reload model to apply")
                .is_some(),
            expected_visible,
            "lifecycle={lifecycle:?}, preview={preview}"
        );
    }

    // Active CLI override shows precedence note and hides Reload model to apply.
    chat.state_mut().app.vision_projector_cli_override = true;
    chat.run();
    assert!(
        chat.query_by_label(
            "Explicit launch option takes precedence over device preference for this session."
        )
        .is_some()
    );
    assert!(
        chat.query_by_role_and_label(egui::Role::Button, "Reload model to apply")
            .is_none()
    );

    // Clearing CLI override and clicking Reload model to apply triggers StopModel while Ready.
    chat.state_mut().app.vision_projector_cli_override = false;
    chat.run();
    chat.get_by_role_and_label(egui::Role::Button, "Reload model to apply")
        .scroll_to_me();
    chat.run();
    chat.get_by_role_and_label(egui::Role::Button, "Reload model to apply")
        .click();
    chat.run();
    assert_eq!(chat.state().app.model, ModelLifecycle::StoppingModel);
    assert!(matches!(
        chat.state().commands.try_recv(),
        Ok(Command::StopModel)
    ));
}

#[test]
fn reset_response_settings_restores_active_conversation_defaults_and_locks_while_generating() {
    let mut chat = harness([1180.0, 860.0], false);
    let first_id = chat.state().app.active_conversation;
    {
        let app = &mut chat.state_mut().app;
        app.daisyrose_available = true;
        app.daisyrose_default_scale_tenths = 10;
        app.daisyrose_enabled = false;
        app.daisyrose_scale = 1.6;
        app.daisyrose_customized = true;
        app.extra_adapters = vec![client::ExtraAdapterReadiness {
            slot_id: 1,
            max_rank: 16,
            fingerprint: "abcdef0123456789".to_owned(),
        }];
        app.extra_lora_states = vec![client::ExtraLoraSlotState {
            slot_id: 1,
            enabled: false,
            scale: 0.4,
            fingerprint: Some("abcdef0123456789".to_owned()),
        }];
        app.residual_projection.readiness = client::ResidualProjectionReadiness {
            available: true,
            default_enabled: false,
            default_scale_tenths: 10,
            default_norm_preserving: true,
            ..client::ResidualProjectionReadiness::default()
        };
        app.residual_projection.enabled = true;
        app.residual_projection.scale = 1.5;
        app.residual_projection.norm_preserving = false;
        app.residual_projection.layer_min = Some(24);
        app.residual_projection.layer_max = Some(47);
        app.residual_projection.threshold = Some(0.25);
        app.residual_projection.customized = true;
        app.enable_thinking = true;
        app.extra_effort = true;
        app.auto_continue = false;
        app.output_budget = 1;
        app.cognitive = client::CognitiveOptions {
            reasoning_effort: client::ReasoningEffort::Medium,
            thinking_budget: client::ThinkingBudgetMode::Balanced,
            sampling_preset: client::SamplingPreset::Creative,
            extra_effort_strategy: client::ExtraEffortStrategy::SequentialThinking,
        };
    }

    // Create a second conversation with non-default response settings so we verify scoping.
    chat.state_mut().app.new_chat();
    let second_id = chat.state().app.active_conversation;
    assert_ne!(first_id, second_id);
    {
        let app = &mut chat.state_mut().app;
        app.enable_thinking = true;
        app.output_budget = 0;
        app.auto_continue = false;
    }
    chat.state_mut().app.switch_conversation(first_id);
    chat.run();

    // Locked while generating.
    chat.state_mut().app.model = ModelLifecycle::Generating;
    open_settings(&mut chat);
    let reset_btn = chat.get_by_role_and_label(egui::Role::Button, "Reset response settings");
    reset_btn.scroll_to_me();
    chat.run();
    assert!(
        chat.get_by_role_and_label(egui::Role::Button, "Reset response settings")
            .accesskit_node()
            .is_disabled()
    );
    assert!(chat.state().app.enable_thinking);

    // Unlock and click Reset response settings.
    chat.state_mut().app.model = ModelLifecycle::Ready;
    chat.state_mut().app.recovery_dirty = false;
    chat.run();
    chat.get_by_role_and_label(egui::Role::Button, "Reset response settings")
        .scroll_to_me();
    chat.run();
    chat.get_by_role_and_label(egui::Role::Button, "Reset response settings")
        .click();
    chat.run();

    {
        let app = &chat.state().app;
        assert!(!app.enable_thinking);
        assert!(!app.extra_effort);
        assert!(app.auto_continue);
        assert_eq!(app.output_budget, DEFAULT_OUTPUT_BUDGET);
        assert!(app.daisyrose_enabled);
        assert!((app.daisyrose_scale - 1.0).abs() < f32::EPSILON);
        assert!(!app.daisyrose_customized);
        assert_eq!(app.extra_lora_states.len(), 1);
        assert!(app.extra_lora_states[0].enabled);
        assert!((app.extra_lora_states[0].scale - 1.0).abs() < f32::EPSILON);
        assert!(!app.residual_projection.enabled);
        assert!((app.residual_projection.scale - 1.0).abs() < f32::EPSILON);
        assert!(app.residual_projection.norm_preserving);
        assert_eq!(app.residual_projection.layer_min, None);
        assert_eq!(app.residual_projection.layer_max, None);
        assert_eq!(app.residual_projection.threshold, None);
        assert!(!app.residual_projection.customized);
        assert_eq!(app.cognitive, client::CognitiveOptions::default());
        assert!(app.recovery_dirty);
        assert_eq!(app.input, "Keep my next draft 🌱");
        assert_eq!(app.transcript.messages.len(), 2);
    }

    // Inactive conversation retains its response settings.
    chat.state_mut().app.switch_conversation(second_id);
    chat.run();
    assert!(chat.state().app.enable_thinking);
    assert_eq!(chat.state().app.output_budget, 0);
    assert!(!chat.state().app.auto_continue);
}

#[test]
fn reset_voice_settings_restores_default_voice_and_speech_edits_and_locks_while_speaking()
-> io::Result<()> {
    let mut chat = harness([1180.0, 860.0], false);
    let (mut request, directory) = startup_tests::fixture_with_broker(false)?;
    request.asr_edit_preference = Some(true);
    request.tts_edit_preference = Some(true);
    {
        let app = &mut chat.state_mut().app;
        app.setup.request = Some(request);
        app.setup.broker = Some(directory.join("broker.exe"));
        app.voice_profile = "Custom brisk voice".to_owned();
        app.appearance.original_asr = true;
        app.appearance.original_tts = true;
        app.speaking = true;
    }

    open_settings(&mut chat);
    select_page(&mut chat, "Voice");
    chat.get_by_role_and_label(egui::Role::Button, "Reset voice settings")
        .scroll_to_me();
    chat.run();
    assert!(
        chat.get_by_role_and_label(egui::Role::Button, "Reset voice settings")
            .accesskit_node()
            .is_disabled()
    );
    assert_eq!(chat.state().app.voice_profile, "Custom brisk voice");

    chat.state_mut().app.speaking = false;
    chat.state_mut().app.recovery_dirty = false;
    chat.run();
    chat.get_by_role_and_label(egui::Role::Button, "Reset voice settings")
        .scroll_to_me();
    chat.run();
    chat.get_by_role_and_label(egui::Role::Button, "Reset voice settings")
        .click();
    chat.run();

    assert_eq!(chat.state().app.voice_profile, DEFAULT_VOICE);
    assert!(!chat.state().app.appearance.original_asr);
    assert!(!chat.state().app.appearance.original_tts);
    assert!(chat.state().app.recovery_dirty);
    assert_eq!(chat.state().app.input, "Keep my next draft 🌱");
    std::fs::remove_dir_all(directory)
}

#[test]
fn reset_memory_settings_restores_budget_and_search_while_preserving_instructions_and_cards() {
    let mut chat = harness([1180.0, 860.0], false);
    {
        let app = &mut chat.state_mut().app;
        app.memory.persistent_instructions = "Keep answers concise.".to_owned();
        assert!(
            app.memory
                .add_card("Style", "rust", "Use pure helpers.", true)
                .is_ok()
        );
        app.memory.token_budget = 2_048;
        app.memory.search_conversations = true;
        app.recovery_dirty = false;
    }

    open_settings(&mut chat);
    select_page(&mut chat, "Memory");
    chat.get_by_role_and_label(egui::Role::Button, "Reset memory settings")
        .scroll_to_me();
    chat.run();
    chat.get_by_role_and_label(egui::Role::Button, "Reset memory settings")
        .click();
    chat.run();

    let app = &chat.state().app;
    assert_eq!(
        app.memory.token_budget,
        crate::context_cards::DEFAULT_TOKEN_BUDGET
    );
    assert!(!app.memory.search_conversations);
    assert_eq!(app.memory.persistent_instructions, "Keep answers concise.");
    assert_eq!(app.memory.cards.len(), 1);
    assert_eq!(app.memory.cards[0].title, "Style");
    assert!(app.recovery_dirty);
}

#[test]
fn reset_all_settings_confirmation_cancel_and_escape_keep_settings_modal_open() {
    let mut chat = harness([1180.0, 860.0], false);
    chat.state_mut().app.appearance.theme = appearance::Theme::Dark;
    chat.state_mut().app.enable_thinking = true;

    open_settings(&mut chat);
    select_page(&mut chat, "Application");
    chat.get_by_role_and_label(egui::Role::Button, "Reset all settings to defaults")
        .scroll_to_me();
    chat.run();
    chat.get_by_role_and_label(egui::Role::Button, "Reset all settings to defaults")
        .click();
    chat.run();
    assert!(
        chat.query_by_label("Reset all settings to defaults?")
            .is_some()
    );

    // Background shortcuts remain blocked while the confirmation modal is open.
    chat.key_press_modifiers(egui::Modifiers::CTRL, egui::Key::N);
    chat.key_press_modifiers(egui::Modifiers::CTRL, egui::Key::F);
    chat.run();
    assert_eq!(chat.state().app.conversations.len(), 1);
    assert!(chat.query_by_label("Find in conversation").is_none());
    assert!(
        chat.query_by_label("Reset all settings to defaults?")
            .is_some()
    );

    // Escape closes only the confirmation dialog, leaving Settings open and values intact.
    chat.key_press(egui::Key::Escape);
    chat.run();
    assert!(
        chat.query_by_label("Reset all settings to defaults?")
            .is_none()
    );
    assert!(chat.state().app.show_settings);
    assert_eq!(chat.state().app.appearance.theme, appearance::Theme::Dark);
    assert!(chat.state().app.enable_thinking);

    // Re-open confirmation and click Cancel.
    chat.get_by_role_and_label(egui::Role::Button, "Reset all settings to defaults")
        .scroll_to_me();
    chat.run();
    chat.get_by_role_and_label(egui::Role::Button, "Reset all settings to defaults")
        .click();
    chat.run();
    chat.get_by_role_and_label(egui::Role::Button, "Cancel")
        .click();
    chat.run();
    assert!(
        chat.query_by_label("Reset all settings to defaults?")
            .is_none()
    );
    assert!(chat.state().app.show_settings);
    assert_eq!(chat.state().app.appearance.theme, appearance::Theme::Dark);
    assert!(chat.state().app.enable_thinking);
}

#[test]
fn reset_all_settings_confirm_resets_device_and_all_conversations_while_preserving_user_data()
-> io::Result<()> {
    let directory = crate::test_directory("settings-reset-all")?;
    let (appearance_store, _) = appearance::Store::open(&directory)?;
    let profile_opened = profile::Store::open(&directory)?;

    let mut chat = harness([1180.0, 860.0], false);
    let first_id = chat.state().app.active_conversation;
    {
        let app = &mut chat.state_mut().app;
        app.appearance_store = Some(appearance_store);
        app.attach_profile(Ok(profile_opened));
        app.save_conversations = false;
        app.appearance = appearance::Preferences {
            theme: appearance::Theme::Dark,
            text_size: 22,
            reading_width: 960,
            sidebar_width: 300.0,
            sidebar_visible: false,
            vision_projector_preference: Some(bonsai_cpu_policy::VisionProjector::Zwz2),
            original_asr: true,
            original_tts: true,
        };
        app.voice_profile = "Fast energetic narrator".to_owned();
        app.memory.persistent_instructions = "Always verify invariants.".to_owned();
        app.memory
            .add_card("Card 1", "alpha", "Keep alpha concise.", false)
            .map_err(io::Error::other)?;
        app.memory.token_budget = 2_560;
        app.memory.search_conversations = true;
        app.enable_thinking = true;
        app.extra_effort = true;
        app.auto_continue = false;
        app.streaming_read_aloud = true;
        app.output_budget = 0;
        app.cognitive = client::CognitiveOptions {
            reasoning_effort: client::ReasoningEffort::Low,
            thinking_budget: client::ThinkingBudgetMode::Deep,
            sampling_preset: client::SamplingPreset::Precise,
            extra_effort_strategy: client::ExtraEffortStrategy::MultiDraftSynthesis,
        };
    }

    // Create a second conversation with modified settings and prime its JSON cache.
    chat.state_mut().app.new_chat();
    let second_id = chat.state().app.active_conversation;
    chat.state_mut().app.enable_thinking = true;
    chat.state_mut().app.output_budget = 1;
    chat.state_mut().app.auto_continue = false;
    chat.state_mut().app.streaming_read_aloud = true;
    chat.state_mut().app.switch_conversation(first_id);
    // Warm inactive conversation's cached_json via workspace serialization.
    let _ = chat.state().app.workspace_bytes()?;
    let second_cached_before = chat
        .state()
        .app
        .conversations
        .iter()
        .find(|conv| conv.id == second_id)
        .is_some_and(|conv| conv.cached_json.get().is_some());
    assert!(second_cached_before);

    // Disabled when generating or speaking.
    chat.run();
    open_settings(&mut chat);
    select_page(&mut chat, "Application");
    for (generating, speaking) in [(true, false), (false, true)] {
        chat.state_mut().app.model = if generating {
            ModelLifecycle::Generating
        } else {
            ModelLifecycle::Ready
        };
        chat.state_mut().app.speaking = speaking;
        chat.run();
        chat.get_by_role_and_label(egui::Role::Button, "Reset all settings to defaults")
            .scroll_to_me();
        chat.run();
        assert!(
            chat.get_by_role_and_label(egui::Role::Button, "Reset all settings to defaults")
                .accesskit_node()
                .is_disabled(),
            "expected disabled for generating={generating}, speaking={speaking}"
        );
    }

    // Re-enable and confirm reset.
    chat.state_mut().app.model = ModelLifecycle::Ready;
    chat.state_mut().app.speaking = false;
    chat.run();
    chat.get_by_role_and_label(egui::Role::Button, "Reset all settings to defaults")
        .scroll_to_me();
    chat.run();
    chat.get_by_role_and_label(egui::Role::Button, "Reset all settings to defaults")
        .click();
    chat.run();
    chat.get_by_role_and_label(egui::Role::Button, "Reset settings")
        .click();
    chat.run();

    assert!(
        chat.query_by_label("Settings were reset to defaults.")
            .is_some()
    );
    {
        let app = &chat.state().app;
        assert_eq!(app.appearance, appearance::Preferences::default());
        assert_eq!(app.voice_profile, DEFAULT_VOICE);
        assert_eq!(
            app.memory.token_budget,
            crate::context_cards::DEFAULT_TOKEN_BUDGET
        );
        assert!(!app.memory.search_conversations);
        assert_eq!(
            app.memory.persistent_instructions,
            "Always verify invariants."
        );
        assert_eq!(app.memory.cards.len(), 1);
        assert!(!app.save_conversations);
        assert_eq!(app.conversations.len(), 2);
        assert_eq!(app.input, "Keep my next draft 🌱");
        assert!(!app.enable_thinking);
        assert!(!app.extra_effort);
        assert!(app.auto_continue);
        assert!(!app.streaming_read_aloud);
        assert_eq!(app.output_budget, DEFAULT_OUTPUT_BUDGET);
        assert_eq!(app.cognitive, client::CognitiveOptions::default());

        let second = app
            .conversations
            .iter()
            .find(|conv| conv.id == second_id)
            .ok_or_else(|| io::Error::other("missing second conversation"))?;
        assert!(second.cached_json.get().is_none());
        let saved = second
            .saved
            .as_ref()
            .ok_or_else(|| io::Error::other("missing saved snapshot"))?;
        assert!(!saved.enable_thinking);
        assert!(!saved.extra_effort);
        assert!(saved.auto_continue);
        assert!(!saved.streaming_read_aloud);
        assert_eq!(saved.output_budget, DEFAULT_OUTPUT_BUDGET);
        assert_eq!(saved.cognitive, client::CognitiveOptions::default());
    }

    // Drop the harness so coalescing appearance & profile stores flush to disk, then reload.
    drop(chat);
    let (reloaded_appearance_store, reloaded_appearance) = appearance::Store::open(&directory)?;
    assert_eq!(reloaded_appearance, appearance::Preferences::default());
    drop(reloaded_appearance_store);

    let (commands, _incoming) = mpsc::channel();
    let (_events, incoming_events) = client::event_channel();
    let mut reloaded_state = State::create(commands, incoming_events, None, None);
    reloaded_state.attach_profile(profile::Store::open(&directory));
    assert_eq!(reloaded_state.voice_profile, DEFAULT_VOICE);
    drop(reloaded_state);

    std::fs::remove_dir_all(directory)?;
    Ok(())
}
