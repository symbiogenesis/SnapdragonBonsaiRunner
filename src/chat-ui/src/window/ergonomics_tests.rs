//! Model-free interaction coverage for navigation and reading ergonomics.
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
    harness_with_preferences(size, render, appearance::Preferences::default())
}

fn harness_with_preferences(
    size: [f32; 2],
    render: bool,
    preferences: appearance::Preferences,
) -> Harness<'static, Fixture> {
    let (commands, requests) = mpsc::channel();
    let (events, incoming) = client::event_channel();
    let mut app = State::create(commands, incoming, None, None);
    app.appearance = preferences;
    app.preview = false;
    app.model = ModelLifecycle::Ready;
    app.input = "Keep my next thought 🌱".into();
    app.transcript
        .push(Role::User, "Help me make a little room to think.".into());
    app.transcript.push(Role::Assistant, "# A fresh perspective\n\nLeave a little space between ideas.\n\n- Start with what matters.\n- Let the details follow.\n\n`Small steps add up.`".into());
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
            // `build_ui_state` adds an 8-point widget-test outer margin; match
            // `eframe::App::ui`, which draws across the full `content_rect`.
            let content_rect = ui.ctx().content_rect();
            let mut root = ui.new_child(egui::UiBuilder::new().max_rect(content_rect));
            root.set_clip_rect(content_rect);
            fixture.app.handle_input_shortcuts(root.ctx());
            fixture.app.draw(&mut root);
        },
        Fixture {
            app,
            commands: requests,
            _events: events,
        },
    )
}

#[test]
fn conversation_tools_leave_room_for_messages_and_keep_find_and_navigation_accessible() {
    for size in [[1180.0, 860.0], [480.0, 480.0]] {
        let mut chat = harness(size, false);
        chat.state_mut().app.transcript.clear();
        chat.state_mut()
            .app
            .transcript
            .push(Role::User, "Help me make a little room to think.".into());
        chat.state_mut()
            .app
            .transcript
            .push(Role::Assistant, "A little space for ideas.".into());
        chat.run();
        let bounds = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::from(size));
        let navigation = if size[0] < navigation::DOCK_THRESHOLD {
            "Conversation menu"
        } else {
            "Hide conversations"
        };
        let toggle = chat
            .get_by_role_and_label(egui::Role::Button, navigation)
            .rect();
        let composer = chat
            .get_by_role_and_label(egui::Role::MultilineTextInput, "Message")
            .rect();
        assert!(bounds.contains_rect(toggle) && bounds.contains_rect(composer));
        assert!(
            bounds.contains_rect(
                chat.get_by_role_and_label(egui::Role::Button, "Send  ↑")
                    .rect()
            )
        );
        assert!(toggle.right() < composer.left());
        assert!(
            chat.query_by_role_and_label(egui::Role::Button, "Find")
                .is_none()
        );
        let first_action = format!(
            "Actions for message {}",
            chat.state().app.transcript.messages[0].id
        );
        let second_action = format!(
            "Actions for message {}",
            chat.state().app.transcript.messages[1].id
        );
        let first_top = chat
            .get_by_role_and_label(egui::Role::Button, &first_action)
            .rect()
            .top()
            - transcript::MESSAGE_INSET.y;
        let first_bottom = first_top + chat.state().app.transcript.messages[0].height();
        let second_top = chat
            .get_by_role_and_label(egui::Role::Button, &second_action)
            .rect()
            .top()
            - transcript::MESSAGE_INSET.y;
        assert!((first_top - transcript::MESSAGE_GAP).abs() < 0.5);
        assert!((second_top - first_bottom - first_top).abs() < 0.5);
        assert!(
            chat.get_by_label("Help me make a little room to think.")
                .rect()
                .top()
                < 100.0
        );
        assert!(chat.query_by_label("Find in conversation").is_none());
        chat.key_press_modifiers(egui::Modifiers::CTRL, egui::Key::F);
        chat.run();
        let field = chat.get_by_role_and_label(egui::Role::TextInput, "Find in conversation");
        assert!(field.is_focused());
        field.type_text("little");
        chat.run();
        assert!(chat.get_by_label("1 of 2").rect().is_positive());
        chat.key_press(egui::Key::Escape);
        chat.run();
        assert!(chat.query_by_label("Find in conversation").is_none());
        chat.get_by_role_and_label(egui::Role::Button, navigation)
            .click();
        chat.run();
        if size[0] < navigation::DOCK_THRESHOLD {
            assert!(chat.state().app.sidebar_open);
            chat.key_press(egui::Key::Escape);
        } else {
            assert!(!chat.state().app.appearance.sidebar_visible);
            chat.get_by_role_and_label(egui::Role::Button, "Show conversations")
                .click();
        }
        chat.run();
        chat.key_press_modifiers(egui::Modifiers::CTRL, egui::Key::F);
        chat.run();
        assert!(
            chat.get_by_role_and_label(egui::Role::TextInput, "Find in conversation")
                .is_focused()
        );
        chat.get_by_role_and_label(egui::Role::Button, "Close find")
            .click();
        chat.run();
        assert!(chat.query_by_label("Find in conversation").is_none());
        assert!(
            chat.get_by_role_and_label(egui::Role::MultilineTextInput, "Message")
                .is_focused()
        );
        assert_eq!(chat.state().app.input, "Keep my next thought 🌱");
        assert!(chat.state().commands.try_recv().is_err());
    }
}

#[test]
fn ergonomics_sidebar_resizes_collapses_and_reopens_with_the_draft_intact() {
    let mut chat = harness([1180.0, 860.0], false);
    let start = egui::pos2(chat.state().app.appearance.sidebar_width, 260.0);
    let end = start + egui::vec2(48.0, 0.0);
    chat.hover_at(start);
    chat.drag_at(start);
    chat.run_steps(1);
    chat.hover_at(end);
    chat.run_steps(1);
    chat.drop_at(end);
    chat.run();
    assert!(chat.state().app.appearance.sidebar_width > 280.0);
    chat.get_by_role_and_label(egui::Role::Button, "Hide conversations")
        .click();
    chat.run();
    assert!(!chat.state().app.appearance.sidebar_visible);
    assert!(
        chat.query_by_role_and_label(egui::Role::TextInput, "Search conversations")
            .is_none()
    );
    let collapsed_new_chat = chat
        .get_by_role_and_label(egui::Role::Button, "+ New conversation")
        .rect();
    assert!(
        collapsed_new_chat.left() >= 0.0
            && collapsed_new_chat.right() <= navigation::rail_width(false) + 0.5,
        "collapsed + New conversation outside rail: {collapsed_new_chat:?}"
    );
    chat.get_by_role_and_label(egui::Role::Button, "Show conversations")
        .click();
    chat.run();
    assert!(chat.state().app.appearance.sidebar_visible);
    assert_eq!(chat.state().app.input, "Keep my next thought 🌱");
    assert!(chat.state().commands.try_recv().is_err());
}

#[test]
fn ergonomics_sidebar_keeps_manual_shrink_after_release_and_layout_changes() -> io::Result<()> {
    let mut chat = harness([1180.0, 860.0], false);
    chat.state_mut().app.conversations[0].title = "A long conversation title ".repeat(16);
    chat.run();
    let start = egui::pos2(chat.state().app.appearance.sidebar_width, 260.0);
    let end = egui::pos2(216.0, start.y);
    chat.hover_at(start);
    chat.drag_at(start);
    chat.run_steps(1);
    chat.hover_at(end);
    chat.run_steps(1);
    chat.drop_at(end);
    chat.run();
    chat.run_steps(8);
    assert!((chat.state().app.appearance.sidebar_width - 216.0).abs() < 1.0);
    assert!(
        chat.get_by_role_and_label(egui::Role::Button, "+ New conversation")
            .rect()
            .right()
            < 216.0
    );

    chat.state_mut().app.model = ModelLifecycle::Generating;
    chat.state_mut().app.save_conversations = false;
    chat.run();
    chat.get_by_role_and_label(egui::Role::Button, "Hide conversations")
        .click();
    chat.run();
    chat.get_by_role_and_label(egui::Role::Button, "Show conversations")
        .click();
    chat.run();
    chat.set_size(egui::vec2(480.0, 640.0));
    chat.run();
    chat.get_by_role_and_label(egui::Role::Button, "Conversation menu")
        .click();
    chat.run();
    chat.set_size(egui::vec2(1180.0, 860.0));
    chat.run();
    chat.run_steps(8);
    assert!((chat.state().app.appearance.sidebar_width - 216.0).abs() < 1.0);
    assert!(chat.state().app.model.is_generating());
    assert_eq!(chat.state().app.input, "Keep my next thought 🌱");
    assert!(chat.state().commands.try_recv().is_err());

    let saved = serde_json::to_vec(&chat.state().app.appearance).map_err(io::Error::other)?;
    let preferences = serde_json::from_slice(&saved).map_err(io::Error::other)?;
    let mut restored = harness_with_preferences([1180.0, 860.0], false, preferences);
    restored.run();
    assert!((restored.state().app.appearance.sidebar_width - 216.0).abs() < 1.0);
    Ok(())
}

#[test]
fn ergonomics_drawer_escape_preserves_generation_and_returns_to_the_draft() {
    let mut chat = harness([480.0, 480.0], false);
    chat.state_mut().app.model = ModelLifecycle::Generating;
    chat.get_by_role_and_label(egui::Role::Button, "Conversation menu")
        .click();
    chat.run();
    assert!(chat.state().app.sidebar_open);
    let close = chat
        .get_by_role_and_label(egui::Role::Button, "Close conversations")
        .rect();
    assert!(close.right() < 400.0 && close.top() < 50.0);
    chat.key_press(egui::Key::Escape);
    chat.run();
    assert!(!chat.state().app.sidebar_open);
    assert!(chat.state().app.model.is_generating());
    assert_eq!(chat.state().app.input, "Keep my next thought 🌱");
    assert!(chat.state().commands.try_recv().is_err());
    let composer = chat.get_by_role_and_label(egui::Role::MultilineTextInput, "Message");
    assert!(composer.is_focused());
}

#[test]
fn ergonomics_hidden_dock_dismisses_the_drawer_after_resizing_wide() {
    let mut chat = harness([480.0, 640.0], false);
    chat.state_mut().app.appearance.sidebar_visible = false;
    chat.get_by_role_and_label(egui::Role::Button, "Conversation menu")
        .click();
    chat.run();
    assert!(chat.state().app.sidebar_open);
    chat.set_size(egui::vec2(1180.0, 860.0));
    chat.run();
    assert!(!chat.state().app.sidebar_open);
    assert!(!chat.state().app.appearance.sidebar_visible);
    assert!(
        chat.query_by_role_and_label(egui::Role::Button, "Close conversations")
            .is_none()
    );
    chat.state_mut().app.model = ModelLifecycle::Generating;
    chat.key_press(egui::Key::Escape);
    chat.run();
    assert!(matches!(
        chat.state().commands.try_recv(),
        Ok(Command::Stop)
    ));
}

#[test]
fn ergonomics_largest_reader_and_appearance_settings_fit_the_minimum_window() {
    let mut chat = harness([480.0, 480.0], false);
    chat.state_mut().app.appearance.text_size = 24;
    chat.state().app.appearance.apply(&chat.ctx);
    chat.run();
    let bounds = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(480.0, 480.0));
    assert!(
        bounds.contains_rect(
            chat.get_by_role_and_label(egui::Role::Button, "Send  ↑")
                .rect()
        )
    );
    chat.get_by_role_and_label(egui::Role::Button, "Conversation menu")
        .click();
    chat.run();
    chat.get_by_role_and_label(egui::Role::Button, "Settings")
        .click();
    chat.run();
    chat.get_by_role_and_label(egui::Role::Button, "Appearance")
        .click();
    chat.run();
    assert!(
        bounds.contains_rect(
            chat.get_by_role_and_label(egui::Role::Button, "Done")
                .rect()
        )
    );
    chat.key_press(egui::Key::Escape);
    chat.run();
    assert!(!chat.state().app.show_settings);
    assert_eq!(chat.state().app.input, "Keep my next thought 🌱");
    assert!(chat.state().commands.try_recv().is_err());
}

#[test]
fn workspace_halves_side_padding_and_keeps_conversation_scrollbar_at_window_edge() {
    for (size, reading_width, expected_padding) in [
        ([480.0, 480.0], 800_u16, 6.0_f32),
        ([960.0, 640.0], 800_u16, 12.0_f32),
        ([1180.0, 640.0], 1_040_u16, 12.0_f32),
        ([1180.0, 640.0], 800_u16, 12.0_f32),
    ] {
        let mut preferences = appearance::Preferences::default();
        preferences.reading_width = reading_width;
        let mut chat = harness_with_preferences(size, false, preferences);
        chat.state_mut().app.transcript.clear();
        for index in 0..15 {
            let role = if index % 2 == 0 {
                Role::User
            } else {
                Role::Assistant
            };
            chat.state_mut().app.transcript.push(
                role,
                format!("Turn {index} line one\nTurn {index} line two"),
            );
        }
        let anchor_body = "Bottom anchor message for padding check.";
        chat.state_mut()
            .app
            .transcript
            .push(Role::Assistant, anchor_body.into());
        chat.state_mut().app.transcript.remove_empty_response();
        chat.run();
        chat.run_steps(4);

        let nav_right = if size[0] < navigation::DOCK_THRESHOLD {
            navigation::NARROW_RAIL_WIDTH
        } else {
            chat.state().app.appearance.sidebar_width
        };
        let message_input = chat
            .get_by_role_and_label(egui::Role::MultilineTextInput, "Message")
            .rect();
        let send_button = chat
            .get_by_role_and_label(egui::Role::Button, "Send  ↑")
            .rect();
        let composer_left = message_input.left() - 14.0;
        let composer_right = send_button.right() + 14.0;
        let composer_top = message_input.top() - 14.0;
        if size[0] - nav_right - 2.0 * expected_padding <= f32::from(reading_width) {
            assert!(
                (composer_left - nav_right - expected_padding).abs() < 0.5,
                "size={size:?} composer_left={composer_left} nav_right={nav_right}"
            );
            assert!(
                (size[0] - composer_right - expected_padding).abs() < 0.5,
                "size={size:?} composer_right={composer_right}"
            );
        } else {
            let left_gap = composer_left - nav_right;
            let right_gap = size[0] - composer_right;
            assert!((left_gap - right_gap).abs() < 0.5);
            assert!(left_gap > expected_padding);
        }

        let visible_cards: Vec<(egui::Rect, egui::Rect)> = chat
            .state()
            .app
            .transcript
            .messages
            .iter()
            .filter_map(|message| {
                let actions_label = format!("Actions for message {}", message.id);
                let body = chat.query_by_label(message.body.as_str())?;
                let actions = chat.query_by_role_and_label(egui::Role::Button, &actions_label)?;
                Some((body.rect(), actions.rect()))
            })
            .collect();
        let scrollbar = chat.get_by_role(egui::Role::ScrollBar).rect();
        assert!(
            !visible_cards.is_empty(),
            "size={size:?} expected at least one visible message card"
        );
        for (body_rect, actions_rect) in visible_cards {
            let card_left = body_rect.left() - transcript::MESSAGE_INSET.x;
            let card_right = actions_rect.right() + transcript::MESSAGE_INSET.x;
            assert!(
                (card_left - composer_left).abs() < 0.5,
                "size={size:?} card_left={card_left} composer_left={composer_left}"
            );
            assert!(
                (card_right - composer_right).abs() < 0.5,
                "size={size:?} card_right={card_right} composer_right={composer_right}"
            );
            assert!(scrollbar.right() > card_right);
        }

        if let Some(latest) = chat.query_by_role_and_label(egui::Role::Button, "Latest") {
            let latest_center = latest.rect().center().x;
            let composer_center = (composer_left + composer_right) * 0.5;
            assert!(
                (latest_center - composer_center).abs() < 0.5,
                "size={size:?} latest_center={latest_center} composer_center={composer_center}"
            );
        }

        assert!(
            (scrollbar.right() - size[0]).abs() < 0.5,
            "size={size:?} scrollbar={scrollbar:?}"
        );
        let context_button = chat
            .get_by_role_and_label(egui::Role::Button, "Context")
            .rect();
        assert!(scrollbar.bottom() < composer_top);
        assert!(scrollbar.bottom() <= context_button.top());

        chat.key_press_modifiers(egui::Modifiers::CTRL, egui::Key::F);
        chat.run();
        let find_input = chat
            .get_by_role_and_label(egui::Role::TextInput, "Find in conversation")
            .rect();
        assert!(
            (find_input.left() - nav_right - expected_padding).abs() < 1.5,
            "size={size:?} find_left={} nav_right={nav_right}",
            find_input.left()
        );
    }
}

fn assert_rect_stable(before: egui::Rect, after: egui::Rect, label: &str) {
    assert!(
        (before.left() - after.left()).abs() < 0.01
            && (before.right() - after.right()).abs() < 0.01
            && (before.top() - after.top()).abs() < 0.01
            && (before.bottom() - after.bottom()).abs() < 0.01,
        "{label} shifted: before={before:?}, after={after:?}"
    );
}

#[test]
fn ergonomics_hovering_settings_and_sidebar_controls_keeps_row_and_separator_stable() {
    for (theme, size, sidebar_width) in [
        (appearance::Theme::Dark, [1080.0, 780.0], 256.0),
        (appearance::Theme::Light, [1080.0, 780.0], 256.0),
        (appearance::Theme::Dark, [920.0, 640.0], 216.0),
        (appearance::Theme::Light, [920.0, 640.0], 216.0),
    ] {
        let preferences = appearance::Preferences {
            theme,
            sidebar_width,
            ..appearance::Preferences::default()
        };
        let mut chat = harness_with_preferences(size, false, preferences);
        chat.state().app.appearance.apply(&chat.ctx);
        chat.run();
        chat.run_steps(4);

        let settings_before = chat
            .get_by_role_and_label(egui::Role::Button, "Settings")
            .rect();
        let nav_before = chat
            .get_by_role_and_label(egui::Role::Button, "Hide conversations")
            .rect();
        let new_chat_before = chat
            .get_by_role_and_label(egui::Role::Button, "+ New conversation")
            .rect();
        let status_before = chat.get_by_label("Ready").rect();

        assert!(
            (settings_before.top() - nav_before.top()).abs() < 0.5,
            "theme={theme:?} size={size:?} settings={settings_before:?} nav={nav_before:?}"
        );
        assert!(
            (settings_before.bottom() - nav_before.bottom()).abs() < 0.5,
            "theme={theme:?} size={size:?} settings={settings_before:?} nav={nav_before:?}"
        );
        assert!(
            (settings_before.height() - 36.0).abs() < 0.5,
            "theme={theme:?} size={size:?} settings={settings_before:?}"
        );

        chat.hover_at(settings_before.center());
        chat.run();
        chat.run_steps(4);

        assert_rect_stable(
            settings_before,
            chat.get_by_role_and_label(egui::Role::Button, "Settings")
                .rect(),
            "Settings on hover",
        );
        assert_rect_stable(
            nav_before,
            chat.get_by_role_and_label(egui::Role::Button, "Hide conversations")
                .rect(),
            "Hide conversations while hovering Settings",
        );
        assert_rect_stable(
            status_before,
            chat.get_by_label("Ready").rect(),
            "Sidebar status while hovering Settings",
        );

        chat.hover_at(egui::pos2(0.0, 0.0));
        chat.run();
        chat.run_steps(4);

        assert_rect_stable(
            settings_before,
            chat.get_by_role_and_label(egui::Role::Button, "Settings")
                .rect(),
            "Settings after unhover",
        );
        assert_rect_stable(
            status_before,
            chat.get_by_label("Ready").rect(),
            "Sidebar status after unhover",
        );

        chat.hover_at(new_chat_before.center());
        chat.run();
        chat.run_steps(4);

        assert_rect_stable(
            new_chat_before,
            chat.get_by_role_and_label(egui::Role::Button, "+ New conversation")
                .rect(),
            "+ New conversation on hover",
        );
        assert_rect_stable(
            settings_before,
            chat.get_by_role_and_label(egui::Role::Button, "Settings")
                .rect(),
            "Settings while hovering + New conversation",
        );

        chat.hover_at(egui::pos2(0.0, 0.0));
        chat.state_mut().app.transcript.clear();
        chat.run();
        chat.run_steps(4);

        let starter_before = chat
            .get_by_role_and_label(egui::Role::Button, "Find the right words")
            .rect();
        chat.hover_at(starter_before.center());
        chat.run();
        chat.run_steps(4);

        assert_rect_stable(
            starter_before,
            chat.get_by_role_and_label(egui::Role::Button, "Find the right words")
                .rect(),
            "Starter prompt button on hover",
        );
    }
}

#[test]
fn ergonomics_toggling_sidebar_keeps_toggle_button_rect_unchanged() {
    for (theme, size, sidebar_width, text_size) in [
        (appearance::Theme::Dark, [1080.0, 780.0], 256.0, 16_u16),
        (appearance::Theme::Light, [1080.0, 780.0], 256.0, 16_u16),
        (appearance::Theme::Dark, [920.0, 640.0], 216.0, 24_u16),
    ] {
        let preferences = appearance::Preferences {
            theme,
            sidebar_width,
            text_size,
            ..appearance::Preferences::default()
        };
        let mut chat = harness_with_preferences(size, false, preferences);
        chat.state().app.appearance.apply(&chat.ctx);
        chat.run();
        chat.run_steps(4);

        let initial_toggle = chat
            .get_by_role_and_label(egui::Role::Button, "Hide conversations")
            .rect();

        chat.get_by_role_and_label(egui::Role::Button, "Hide conversations")
            .click();
        chat.run_steps(2);
        assert!(!chat.state().app.appearance.sidebar_visible);
        assert_rect_stable(
            initial_toggle,
            chat.get_by_role_and_label(egui::Role::Button, "Show conversations")
                .rect(),
            &format!("Toggle immediately after collapse ({theme:?}, {size:?})"),
        );

        chat.run();
        assert_rect_stable(
            initial_toggle,
            chat.get_by_role_and_label(egui::Role::Button, "Show conversations")
                .rect(),
            &format!("Toggle settled after collapse ({theme:?}, {size:?})"),
        );

        chat.get_by_role_and_label(egui::Role::Button, "Show conversations")
            .click();
        chat.run_steps(2);
        assert!(chat.state().app.appearance.sidebar_visible);
        assert_rect_stable(
            initial_toggle,
            chat.get_by_role_and_label(egui::Role::Button, "Hide conversations")
                .rect(),
            &format!("Toggle immediately after expand ({theme:?}, {size:?})"),
        );

        chat.run();
        assert_rect_stable(
            initial_toggle,
            chat.get_by_role_and_label(egui::Role::Button, "Hide conversations")
                .rect(),
            &format!("Toggle settled after expand ({theme:?}, {size:?})"),
        );
    }
}

#[test]
fn ergonomics_collapsed_sidebar_shows_logo_gear_and_model_status() {
    for (size, toggle_label, sidebar_visible) in [
        ([1080.0, 780.0], "Show conversations", false),
        ([480.0, 480.0], "Conversation menu", true),
    ] {
        let preferences = appearance::Preferences {
            sidebar_visible,
            ..appearance::Preferences::default()
        };
        let mut chat = harness_with_preferences(size, false, preferences);
        chat.state().app.appearance.apply(&chat.ctx);
        chat.run();
        chat.run_steps(4);

        let logo = chat
            .get_by_role_and_label(egui::Role::Image, "Snapdragon Bonsai")
            .rect();
        let new_chat = chat
            .get_by_role_and_label(egui::Role::Button, "+ New conversation")
            .rect();
        let toggle = chat
            .get_by_role_and_label(egui::Role::Button, toggle_label)
            .rect();
        let settings = chat
            .get_by_role_and_label(egui::Role::Button, "Settings")
            .rect();
        let status = chat
            .get_by_role_and_label(egui::Role::Label, "Model ready")
            .rect();

        let rail_width = navigation::rail_width(size[0] < navigation::DOCK_THRESHOLD);
        for (name, rect) in [
            ("logo", logo),
            ("new_chat", new_chat),
            ("toggle", toggle),
            ("settings", settings),
            ("status", status),
        ] {
            assert!(
                rect.left() >= 0.0 && rect.right() <= rail_width + 0.5,
                "{name} outside collapsed rail for {size:?}: {rect:?}"
            );
        }
        assert!(logo.top() < 60.0, "logo not at top for {size:?}: {logo:?}");
        assert!(
            new_chat.top() >= logo.bottom() && new_chat.bottom() < settings.top(),
            "new_chat not below logo and above settings for {size:?}: logo={logo:?} new_chat={new_chat:?} settings={settings:?}"
        );
        assert!(
            settings.top() > size[1] * 0.5 && settings.bottom() < toggle.top(),
            "settings not above toggle at bottom for {size:?}: settings={settings:?} toggle={toggle:?}"
        );
        assert!(
            status.top() >= toggle.bottom(),
            "status not below toggle for {size:?}: status={status:?} toggle={toggle:?}"
        );

        for (lifecycle, expected_label) in [
            (ModelLifecycle::Preparing, "Preparing model"),
            (ModelLifecycle::Generating, "Model responding"),
            (ModelLifecycle::Stopped, "Model paused"),
            (ModelLifecycle::Unavailable, "Model unavailable"),
            (ModelLifecycle::Ready, "Model ready"),
        ] {
            chat.state_mut().app.model = lifecycle;
            chat.run();
            let updated_status = chat
                .get_by_role_and_label(egui::Role::Label, expected_label)
                .rect();
            assert!(
                updated_status.right() <= rail_width + 0.5,
                "status {expected_label} outside rail: {updated_status:?}"
            );
            assert_rect_stable(
                toggle,
                chat.get_by_role_and_label(egui::Role::Button, toggle_label)
                    .rect(),
                &format!("Toggle during status {expected_label} ({size:?})"),
            );
        }

        chat.hover_at(settings.center());
        chat.run();
        chat.run_steps(4);
        assert_rect_stable(
            toggle,
            chat.get_by_role_and_label(egui::Role::Button, toggle_label)
                .rect(),
            &format!("Toggle on Settings hover ({size:?})"),
        );
        assert_rect_stable(
            settings,
            chat.get_by_role_and_label(egui::Role::Button, "Settings")
                .rect(),
            &format!("Settings on hover ({size:?})"),
        );
        assert_rect_stable(
            status,
            chat.get_by_role_and_label(egui::Role::Label, "Model ready")
                .rect(),
            &format!("Status on Settings hover ({size:?})"),
        );

        chat.hover_at(new_chat.center());
        chat.run();
        chat.run_steps(4);
        assert_rect_stable(
            new_chat,
            chat.get_by_role_and_label(egui::Role::Button, "+ New conversation")
                .rect(),
            &format!("+ New conversation on hover ({size:?})"),
        );
        assert_rect_stable(
            toggle,
            chat.get_by_role_and_label(egui::Role::Button, toggle_label)
                .rect(),
            &format!("Toggle on + New conversation hover ({size:?})"),
        );
        assert_rect_stable(
            settings,
            chat.get_by_role_and_label(egui::Role::Button, "Settings")
                .rect(),
            &format!("Settings on + New conversation hover ({size:?})"),
        );
        assert_rect_stable(
            status,
            chat.get_by_role_and_label(egui::Role::Label, "Model ready")
                .rect(),
            &format!("Status on + New conversation hover ({size:?})"),
        );

        chat.state_mut().app.model = ModelLifecycle::StoppingModel;
        chat.run();
        assert!(
            chat.get_by_role_and_label(egui::Role::Button, "+ New conversation")
                .accesskit_node()
                .is_disabled(),
            "+ New conversation should be disabled during StoppingModel ({size:?})"
        );
        chat.state_mut().app.model = ModelLifecycle::Ready;
        chat.run();
        assert!(
            !chat
                .get_by_role_and_label(egui::Role::Button, "+ New conversation")
                .accesskit_node()
                .is_disabled(),
            "+ New conversation should be enabled when Ready ({size:?})"
        );

        let before_conversation = chat.state().app.active_conversation;
        let before_count = chat.state().app.conversations.len();
        chat.get_by_role_and_label(egui::Role::Button, "+ New conversation")
            .click();
        chat.run();
        assert_ne!(chat.state().app.active_conversation, before_conversation);
        assert_eq!(chat.state().app.conversations.len(), before_count + 1);
        if size[0] >= navigation::DOCK_THRESHOLD {
            assert!(!chat.state().app.appearance.sidebar_visible);
        } else {
            assert!(!chat.state().app.sidebar_open);
        }
        assert!(
            chat.get_by_role_and_label(egui::Role::MultilineTextInput, "Message")
                .is_focused()
        );

        chat.get_by_role_and_label(egui::Role::Button, "Settings")
            .click();
        chat.run();
        assert!(chat.state().app.show_settings);
    }
}

#[test]
fn ergonomics_capture_when_requested() -> io::Result<()> {
    let Some(directory) = std::env::var_os("BONSAI_ERGONOMICS_CAPTURE_DIRECTORY") else {
        return Ok(());
    };
    let directory = std::path::PathBuf::from(directory);
    bonsai_windows_credentials::validate_external_path(&directory)?;
    std::fs::create_dir_all(&directory)?;
    for (name, size, theme) in [
        ("light-wide.png", [1080.0, 780.0], appearance::Theme::Light),
        (
            "conversation-minimum.png",
            [480.0, 480.0],
            appearance::Theme::Dark,
        ),
        ("hidden-find.png", [1080.0, 780.0], appearance::Theme::Dark),
        ("dark-drawer.png", [480.0, 640.0], appearance::Theme::Dark),
        (
            "appearance-minimum.png",
            [480.0, 480.0],
            appearance::Theme::Light,
        ),
    ] {
        let mut chat = harness(size, true);
        chat.state_mut().app.appearance.theme = theme;
        chat.state().app.appearance.apply(&chat.ctx);
        if name == "dark-drawer.png" {
            chat.state_mut().app.sidebar_open = true;
        } else if name == "hidden-find.png" {
            chat.state_mut().app.appearance.sidebar_visible = false;
            chat.state_mut()
                .app
                .transcript
                .open_find_with_query("little");
        } else if name == "appearance-minimum.png" {
            chat.state_mut()
                .app
                .open_settings(settings::Page::Appearance);
        }
        chat.run();
        chat.render()
            .map_err(io::Error::other)?
            .save(directory.join(name))
            .map_err(io::Error::other)?;
    }
    Ok(())
}

#[test]
fn ergonomics_empty_state_starter_prompts_align_horizontally_with_heading() {
    fn assert_starter_rows_centered(
        chat: &Harness<'_, Fixture>,
        size: [f32; 2],
        min_rows: usize,
        max_rows: usize,
        context: &str,
    ) {
        let bounds = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::from(size));
        let heading = chat.get_by_label("What’s on your mind?").rect();
        let subtitle = chat
            .get_by_label("Write, explore, or work through an idea together.")
            .rect();
        assert!(
            (heading.center().x - subtitle.center().x).abs() <= 1.0,
            "{context}: heading ({}) and subtitle ({}) centers diverged",
            heading.center().x,
            subtitle.center().x
        );

        let chip_rects: Vec<egui::Rect> =
            ["Find the right words", "Explore an idea", "Make a plan"]
                .into_iter()
                .map(|label| {
                    let rect = chat.get_by_role_and_label(egui::Role::Button, label).rect();
                    assert!(
                        bounds.contains_rect(rect),
                        "{context}: chip `{label}` {rect:?} overflowed window bounds {bounds:?}"
                    );
                    rect
                })
                .collect();

        let mut rows: Vec<Vec<egui::Rect>> = Vec::new();
        for rect in chip_rects {
            if let Some(last_row) = rows.last_mut()
                && (last_row[0].center().y - rect.center().y).abs() <= 1.0
            {
                last_row.push(rect);
            } else {
                rows.push(vec![rect]);
            }
        }

        assert!(
            (min_rows..=max_rows).contains(&rows.len()),
            "{context}: expected between {min_rows} and {max_rows} starter rows, got {}",
            rows.len()
        );

        for (row_index, row) in rows.iter().enumerate() {
            for pair in row.windows(2) {
                assert!(
                    pair[0].right() < pair[1].left(),
                    "{context}: row {row_index} chips overlapped horizontally: {:?} vs {:?}",
                    pair[0],
                    pair[1]
                );
            }
            let row_left = row
                .iter()
                .map(|rect| rect.left())
                .fold(f32::INFINITY, f32::min);
            let row_right = row
                .iter()
                .map(|rect| rect.right())
                .fold(f32::NEG_INFINITY, f32::max);
            let row_center_x = (row_left + row_right) * 0.5;
            assert!(
                (row_center_x - heading.center().x).abs() <= 1.0,
                "{context}: row {row_index} horizontal center {row_center_x} did not match heading center {} (row span {row_left}..{row_right})",
                heading.center().x
            );
            assert!(
                (row_center_x - subtitle.center().x).abs() <= 1.0,
                "{context}: row {row_index} horizontal center {row_center_x} did not match subtitle center {}",
                subtitle.center().x
            );
        }

        for row_pair in rows.windows(2) {
            let prev_bottom = row_pair[0]
                .iter()
                .map(|rect| rect.bottom())
                .fold(f32::NEG_INFINITY, f32::max);
            let next_top = row_pair[1]
                .iter()
                .map(|rect| rect.top())
                .fold(f32::INFINITY, f32::min);
            assert!(
                prev_bottom < next_top,
                "{context}: successive starter rows overlapped vertically: {prev_bottom} >= {next_top}"
            );
        }
    }

    for (theme, size, sidebar_visible, text_size, min_rows, max_rows) in [
        (appearance::Theme::Dark, [1080.0, 780.0], true, 16_u16, 1, 1),
        (
            appearance::Theme::Dark,
            [1080.0, 780.0],
            false,
            16_u16,
            1,
            1,
        ),
        (appearance::Theme::Dark, [480.0, 480.0], false, 16_u16, 1, 3),
        (appearance::Theme::Dark, [340.0, 480.0], false, 16_u16, 2, 3),
        (
            appearance::Theme::Light,
            [1080.0, 780.0],
            true,
            24_u16,
            1,
            1,
        ),
    ] {
        let preferences = appearance::Preferences {
            theme,
            sidebar_visible,
            text_size,
            ..appearance::Preferences::default()
        };
        let mut chat = harness_with_preferences(size, false, preferences);
        chat.state_mut().app.transcript.clear();
        chat.state().app.appearance.apply(&chat.ctx);

        let context = format!(
            "theme={theme:?}, size={size:?}, sidebar_visible={sidebar_visible}, text_size={text_size}"
        );
        chat.run();
        assert_starter_rows_centered(
            &chat,
            size,
            min_rows,
            max_rows,
            &format!("{context} (first frame)"),
        );

        chat.run_steps(2);
        assert_starter_rows_centered(
            &chat,
            size,
            min_rows,
            max_rows,
            &format!("{context} (settled)"),
        );
    }
}
