//! End-to-end egui UI tests for inline generated SVG bubbles, streaming, Find fallback, and Lightbox.
#![forbid(unsafe_code)]

use super::*;
use egui_kittest::{
    Harness,
    kittest::{NodeT as _, Queryable as _},
};

const SVG_DIAGRAM: &str = r##"Before diagram.

```svg
<svg xmlns="http://www.w3.org/2000/svg" width="240" height="160"><rect width="240" height="160" fill="#2a9d8f"/></svg>
```

After diagram."##;

struct Fixture {
    app: State,
    commands: Receiver<Command>,
    _events: client::EventSender,
    copied: Vec<String>,
}

impl Fixture {
    fn new() -> Self {
        let (commands, incoming) = mpsc::channel();
        let (events, incoming_events) = client::event_channel();
        let mut app = State::create(commands, incoming_events, None, None);
        app.preview = false;
        app.model = ModelLifecycle::Ready;
        app.status = "Ready when you are.".to_owned();
        Self {
            app,
            commands: incoming,
            _events: events,
            copied: Vec::new(),
        }
    }
}

fn harness_with_appearance(
    size: [f32; 2],
    theme: appearance::Theme,
    text_size: u16,
    seed: impl FnOnce(&mut State),
) -> Harness<'static, Fixture> {
    let mut fixture = Fixture::new();
    fixture.app.appearance.theme = theme;
    fixture.app.appearance.text_size = text_size;
    seed(&mut fixture.app);
    Harness::builder()
        .with_size(size)
        .with_step_dt(1.0 / 60.0)
        .with_max_steps(8)
        .with_theme(match theme {
            appearance::Theme::Light => egui::Theme::Light,
            appearance::Theme::System | appearance::Theme::Dark => egui::Theme::Dark,
        })
        .with_context_setup(configure_test_context)
        .build_ui_state(
            |ui, fixture: &mut Fixture| {
                fixture.app.appearance.apply(ui.ctx());
                fixture.app.handle_input_shortcuts(ui.ctx());
                fixture.app.draw(ui);
                ui.ctx().output(|output| {
                    for command in &output.commands {
                        if let egui::OutputCommand::CopyText(text) = command {
                            fixture.copied.push(text.clone());
                        }
                    }
                });
            },
            fixture,
        )
}

fn harness(size: [f32; 2], seed: impl FnOnce(&mut State)) -> Harness<'static, Fixture> {
    harness_with_appearance(size, appearance::Theme::Dark, 16, seed)
}

#[test]
fn assistant_svg_renders_inline_card_and_preserves_raw_source() {
    let mut chat = harness([1080.0, 780.0], |app| {
        app.transcript
            .push(Role::User, "Draw a teal rectangle diagram.".to_owned());
        app.transcript.push(Role::Assistant, SVG_DIAGRAM.to_owned());
        app.transcript.remove_empty_response();
        app.last_answer = SVG_DIAGRAM.to_owned();
        app.answer_complete = true;
    });
    chat.run();

    assert!(
        chat.get_by_role_and_label(
            egui::Role::Image,
            "Generated image. Double-click to expand."
        )
        .rect()
        .is_positive()
    );
    assert!(
        chat.get_by_role_and_label(egui::Role::Button, "Expand generated image")
            .rect()
            .is_positive()
    );
    assert!(
        chat.get_by_role_and_label(egui::Role::Button, "Save generated image")
            .rect()
            .is_positive()
    );
    assert!(chat.query_by_label(SVG_DIAGRAM).is_none());
    assert!(chat.get_by_label("Before diagram.").rect().is_positive());
    assert!(chat.get_by_label("After diagram.").rect().is_positive());
    assert_eq!(
        chat.state().app.transcript.messages[1].body.as_str(),
        SVG_DIAGRAM
    );
}

#[test]
fn streaming_open_svg_fence_shows_generating_card_until_closed() {
    let mut chat = harness([1080.0, 780.0], |app| {
        app.model = ModelLifecycle::Generating;
        app.request_conversation = Some(app.active_conversation);
        app.transcript
            .push(Role::User, "Generate an SVG badge.".to_owned());
        app.transcript.push(
            Role::Assistant,
            "Here is the badge:\n\n```svg\n<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"120\" height=\"80\"><circle cx=\"60\""
                .to_owned(),
        );
    });
    chat.run_steps(4);

    assert!(chat.get_by_label("Generating image…").rect().is_positive());
    assert!(
        chat.query_by_role_and_label(
            egui::Role::Image,
            "Generated image. Double-click to expand.",
        )
        .is_none()
    );

    chat.state_mut().app.transcript.append(
        " cy=\"40\" r=\"30\" fill=\"teal\"/></svg>\n```\n\nDone.",
        false,
    );
    chat.state_mut().app.transcript.remove_empty_response();
    chat.state_mut().app.model = ModelLifecycle::Ready;
    chat.run();

    assert!(chat.query_by_label("Generating image…").is_none());
    assert!(
        chat.get_by_role_and_label(
            egui::Role::Image,
            "Generated image. Double-click to expand."
        )
        .rect()
        .is_positive()
    );
}

#[test]
fn double_click_and_expand_open_near_full_window_lightbox_and_escape_preserves_draft() {
    let mut chat = harness([1080.0, 780.0], |app| {
        app.model = ModelLifecycle::Generating;
        app.request_conversation = Some(app.active_conversation);
        app.input = "Keep this unsent draft".to_owned();
        app.transcript
            .push(Role::User, "Create an image.".to_owned());
        app.transcript.push(Role::Assistant, SVG_DIAGRAM.to_owned());
        app.transcript.remove_empty_response();
    });
    chat.run();

    {
        let preview = chat.get_by_role_and_label(
            egui::Role::Image,
            "Generated image. Double-click to expand.",
        );
        preview.click();
    }
    chat.step();
    {
        let preview = chat.get_by_role_and_label(
            egui::Role::Image,
            "Generated image. Double-click to expand.",
        );
        preview.click();
    }
    chat.run();

    let dialog_rect = chat
        .get_by_role_and_label(egui::Role::Dialog, "Expanded generated image")
        .rect();
    assert!(dialog_rect.width() >= 1080.0 * 0.90);
    assert!(dialog_rect.height() >= 780.0 * 0.88);
    assert!(
        chat.get_by_role_and_label(egui::Role::Button, "Save image…")
            .rect()
            .is_positive()
    );

    chat.key_press(egui::Key::Escape);
    chat.run();

    assert!(
        chat.query_by_role_and_label(egui::Role::Dialog, "Expanded generated image")
            .is_none()
    );
    assert_eq!(chat.state().app.input, "Keep this unsent draft");
    assert!(chat.state().commands.try_recv().is_err());

    chat.get_by_role_and_label(egui::Role::Button, "Expand generated image")
        .click();
    chat.run();
    assert!(
        chat.get_by_role_and_label(egui::Role::Dialog, "Expanded generated image")
            .rect()
            .is_positive()
    );

    chat.get_by_role_and_label(egui::Role::Button, "Close")
        .click();
    chat.run();
    assert!(
        chat.query_by_role_and_label(egui::Role::Dialog, "Expanded generated image")
            .is_none()
    );
}

#[test]
fn find_match_inside_svg_falls_back_to_raw_source_and_restores_image_on_close() {
    let mut chat = harness([1080.0, 780.0], |app| {
        app.transcript
            .push(Role::User, "Render the teal rectangle.".to_owned());
        app.transcript.push(Role::Assistant, SVG_DIAGRAM.to_owned());
        app.transcript.remove_empty_response();
    });
    chat.run();
    assert!(
        chat.get_by_role_and_label(
            egui::Role::Image,
            "Generated image. Double-click to expand."
        )
        .rect()
        .is_positive()
    );

    chat.state_mut().app.transcript.focus_find();
    chat.run();
    chat.get_by_role_and_label(egui::Role::TextInput, "Find in conversation")
        .type_text("#2a9d8f");
    chat.run();

    assert!(chat.get_by_label("1 of 1").rect().is_positive());
    assert!(
        chat.query_by_role_and_label(
            egui::Role::Image,
            "Generated image. Double-click to expand.",
        )
        .is_none()
    );

    chat.key_press(egui::Key::Escape);
    chat.run();

    assert!(chat.query_by_label("Find in conversation").is_none());
    assert!(
        chat.get_by_role_and_label(
            egui::Role::Image,
            "Generated image. Double-click to expand."
        )
        .rect()
        .is_positive()
    );
}

#[test]
fn scripted_or_external_url_svg_stays_visible_code_block_without_image_card() {
    let hostile = concat!(
        "Untrusted diagram:\n\n```svg\n",
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"200\" height=\"100\" onload=\"evil()\">",
        "<script>alert(1)</script>",
        "<image href=\"https://evil.test/beacon.png\" width=\"200\" height=\"100\"/>",
        "<rect width=\"200\" height=\"100\" fill=\"#2a9d8f\"/>",
        "</svg>\n```\n\nEnd.",
    );
    let mut chat = harness([1080.0, 780.0], |app| {
        app.transcript
            .push(Role::User, "Draw a diagram.".to_owned());
        app.transcript.push(Role::Assistant, hostile.to_owned());
        app.transcript.remove_empty_response();
        app.last_answer = hostile.to_owned();
        app.answer_complete = true;
    });
    chat.run();

    assert!(
        chat.query_by_role_and_label(
            egui::Role::Image,
            "Generated image. Double-click to expand.",
        )
        .is_none()
    );
    assert!(
        chat.query_by_role_and_label(egui::Role::Button, "Save generated image")
            .is_none()
    );
    assert!(
        chat.query_by_role_and_label(egui::Role::Button, "Expand generated image")
            .is_none()
    );
}

fn collect_image_meshes(shape: &egui::Shape, out: &mut Vec<(egui::TextureId, egui::Rect)>) {
    match shape {
        egui::Shape::Vec(children) => {
            for child in children {
                collect_image_meshes(child, out);
            }
        }
        egui::Shape::Mesh(mesh) if mesh.texture_id != egui::TextureId::default() => {
            let mut iter = mesh.vertices.iter().map(|vertex| vertex.pos);
            if let Some(first) = iter.next() {
                let mut rect = egui::Rect::from_min_max(first, first);
                for pos in iter {
                    rect.extend_with(pos);
                }
                out.push((mesh.texture_id, rect));
            }
        }
        _ => {}
    }
}

fn painted_image_meshes(harness: &Harness<'_, Fixture>) -> Vec<(egui::TextureId, egui::Rect)> {
    let mut meshes = Vec::new();
    for clipped in &harness.output().shapes {
        collect_image_meshes(&clipped.shape, &mut meshes);
    }
    meshes
}

fn assert_rect_within_window(rect: egui::Rect, size: [f32; 2], label: &str) {
    assert!(
        rect.is_positive(),
        "{label} rect must be positive: {rect:?}"
    );
    assert!(
        rect.left() >= 0.0
            && rect.right() <= size[0]
            && rect.top() >= 0.0
            && rect.bottom() <= size[1],
        "{label} rect {rect:?} must fit inside {size:?}"
    );
}

fn click_copy_code_at(chat: &mut Harness<'_, Fixture>, index: usize, size: [f32; 2]) {
    let rects: Vec<egui::Rect> = chat
        .get_all_by_role_and_label(egui::Role::Button, "Copy code")
        .map(|button| button.rect())
        .collect();
    assert!(
        index < rects.len(),
        "missing Copy code button {index} in {rects:?}"
    );
    assert_rect_within_window(rects[index], size, "Copy code");
    let button = chat
        .get_all_by_role_and_label(egui::Role::Button, "Copy code")
        .nth(index);
    assert!(button.is_some());
    if let Some(button) = button {
        button.click();
    }
    chat.run();
}

#[test]
fn inline_card_and_lightbox_reuse_bounded_cache_and_export_action() {
    for size in [[600.0, 520.0], [1080.0, 780.0]] {
        let mut chat = harness(size, |app| {
            app.transcript
                .push(Role::User, "Create an image.".to_owned());
            app.transcript.push(Role::Assistant, SVG_DIAGRAM.to_owned());
            app.transcript.remove_empty_response();
            app.last_answer = SVG_DIAGRAM.to_owned();
            app.answer_complete = true;
        });
        chat.run();

        let initial_meshes = painted_image_meshes(&chat);
        assert_eq!(initial_meshes.len(), 1);
        let inline_tex = initial_meshes[0].0;

        chat.get_by_role_and_label(egui::Role::Button, "Expand generated image")
            .click();
        chat.run();
        assert!(
            chat.get_by_role_and_label(egui::Role::Dialog, "Expanded generated image")
                .rect()
                .is_positive()
        );
        assert!(
            !chat
                .get_by_role_and_label(egui::Role::Button, "Save image…")
                .accesskit_node()
                .is_disabled()
        );

        let opened_meshes = painted_image_meshes(&chat);
        assert_eq!(opened_meshes.len(), 2);
        assert_eq!(opened_meshes[0].0, inline_tex);
        let fit_tex = opened_meshes[1].0;

        for _ in 0..2 {
            chat.get_by_role_and_label(egui::Role::Button, "Zoom in")
                .click();
            chat.run();
        }
        let zoomed_meshes = painted_image_meshes(&chat);
        assert_eq!(zoomed_meshes.len(), 2);
        assert_eq!(zoomed_meshes[0].0, inline_tex);

        chat.get_by_role_and_label(egui::Role::Button, "Fit")
            .click();
        chat.run();
        let fit_again_meshes = painted_image_meshes(&chat);
        assert_eq!(fit_again_meshes.len(), 2);
        assert_eq!(fit_again_meshes[0].0, inline_tex);
        assert_eq!(fit_again_meshes[1].0, fit_tex);

        chat.get_by_role_and_label(egui::Role::Button, "Close")
            .click();
        chat.run();
        let closed_meshes = painted_image_meshes(&chat);
        assert_eq!(closed_meshes.len(), 1);
        assert_eq!(closed_meshes[0].0, inline_tex);
    }
}

#[test]
fn fixed_document_renders_controls_copy_and_find_across_themes_and_reading_sizes() {
    const VALID_SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" width="120" height="60" viewBox="0 0 120 60"><rect width="120" height="60" fill="#204080"/><circle cx="60" cy="30" r="20" fill="#ffaa22"/></svg>"##;
    const SCRIPT_SVG: &str = r#"<svg xmlns="http://www.w3.org/2000/svg" width="64" height="32"><script>alert(1)</script><rect width="64" height="32"/></svg>"#;
    const EXTERNAL_SVG: &str = r#"<svg xmlns="http://www.w3.org/2000/svg" width="64" height="32"><image href="https://evil.test/beacon.png" width="64" height="32"/></svg>"#;

    let source = format!(
        concat!(
            "# Heading One\n\n",
            "## Heading Two\n\n",
            "### Heading Three\n\n",
            "#### Heading Four\n\n",
            "##### Heading Five\n\n",
            "###### Heading Six\n\n",
            "- [x] Done task\n",
            "- [ ] Open task\n",
            "  1. Ordered nested one\n",
            "  2. Ordered nested two\n",
            "     - Unordered deeply nested\n\n",
            "| ColA | ColB |\n",
            "| --- | --- |\n",
            "| Val1 | Val2 |\n\n",
            "Inline $E=mc^2$ math.\n\n",
            "$$\n",
            "\\frac{{a}}{{b}}\n",
            "$$\n\n",
            "```rust\n",
            "fn answer() -> u32 {{ 42 }}\n",
            "```\n\n",
            "```svg\n",
            "{valid_svg}\n",
            "```\n\n",
            "```svg\n",
            "{script_svg}\n",
            "```\n\n",
            "```svg\n",
            "{external_svg}\n",
            "```\n\n",
            "Trailing note."
        ),
        valid_svg = VALID_SVG,
        script_svg = SCRIPT_SVG,
        external_svg = EXTERNAL_SVG,
    );
    let reasoning = "Step one: verify math and SVG safety.\n\nStep two: keep source verbatim.";
    let size = [1180.0, 900.0];

    for theme in [appearance::Theme::Light, appearance::Theme::Dark] {
        let mut message_heights = Vec::new();
        for text_size in [14_u16, 16, 24] {
            let mut chat = harness_with_appearance(size, theme, text_size, |app| {
                let prompt = "Render the fixed document.".to_owned();
                app.transcript.push(Role::User, prompt.clone());
                app.transcript.push(Role::Assistant, source.clone());
                app.transcript.append(reasoning, true);
                app.transcript.remove_empty_response();
                app.committed = vec![
                    client::Message {
                        role: "user",
                        content: prompt.into(),
                        images: std::sync::Arc::default(),
                        reasoning_content: None,
                    },
                    client::Message {
                        role: "assistant",
                        content: source.clone().into(),
                        images: std::sync::Arc::default(),
                        reasoning_content: Some(reasoning.to_owned().into()),
                    },
                ];
                app.transcript.bind_committed(&[], &app.committed);
                app.last_answer = source.clone();
                app.answer_complete = true;
            });
            chat.run();

            assert_eq!(
                chat.ctx.global_style().visuals.dark_mode,
                theme == appearance::Theme::Dark
            );
            let initial_meshes = painted_image_meshes(&chat);
            assert!(
                initial_meshes.len() >= 2,
                "expected inline + display LaTeX meshes on initial render, got {}",
                initial_meshes.len()
            );
            message_heights.push(chat.state().app.transcript.messages[1].height());
            assert_eq!(
                chat.state().app.transcript.messages[1].find_highlight_counts("Val1"),
                (0, 0)
            );

            // Thinking/reasoning toggle and Copy thinking stay reachable and separate from plain_text.
            assert!(
                chat.query_by_label("Step one: verify math and SVG safety.")
                    .is_none()
            );

            let actions_rect = chat
                .get_by_role_and_label(egui::Role::Button, "Actions for message 2")
                .rect();
            assert_rect_within_window(actions_rect, size, "Actions for message 2");
            let assistant_copy_index = chat
                .get_all_by_role_and_label(egui::Role::Button, "Copy")
                .enumerate()
                .find(|(_, button)| {
                    (button.rect().center().y - actions_rect.center().y).abs() < 1.0
                })
                .map(|(idx, button)| {
                    assert_rect_within_window(button.rect(), size, "Assistant Copy");
                    idx
                });
            assert!(assistant_copy_index.is_some());
            if let Some(idx) = assistant_copy_index
                && let Some(button) = chat
                    .get_all_by_role_and_label(egui::Role::Button, "Copy")
                    .nth(idx)
            {
                button.click();
            }
            chat.run();
            assert_eq!(
                chat.state().copied.last().map(String::as_str),
                Some(source.as_str())
            );

            chat.get_by_role_and_label(egui::Role::Button, "Actions for message 2")
                .click();
            chat.run();
            for item in ["Regenerate", "Continue response", "Branch from here"] {
                let menu_item = chat.get_by_role_and_label(egui::Role::Button, item);
                assert!(!menu_item.accesskit_node().is_disabled());
                assert_rect_within_window(menu_item.rect(), size, item);
            }
            chat.key_press(egui::Key::Escape);
            chat.run();
            let show_thinking = chat
                .get_by_role_and_label(egui::Role::Button, "Show thinking")
                .rect();
            let copy_thinking = chat
                .get_by_role_and_label(egui::Role::Button, "Copy thinking")
                .rect();
            assert_rect_within_window(show_thinking, size, "Show thinking");
            assert_rect_within_window(copy_thinking, size, "Copy thinking");
            assert!((copy_thinking.center().y - show_thinking.center().y).abs() < 1.0);
            assert!(copy_thinking.left() >= show_thinking.right());

            chat.get_by_role_and_label(egui::Role::Button, "Copy thinking")
                .click();
            chat.run();
            assert_eq!(
                chat.state().copied.last().map(String::as_str),
                Some(reasoning)
            );

            chat.get_by_role_and_label(egui::Role::Button, "Show thinking")
                .click();
            chat.run();
            assert!(
                chat.get_by_role_and_label(egui::Role::Button, "Hide thinking")
                    .rect()
                    .is_positive()
            );
            assert!(
                chat.get_by_label("Step one: verify math and SVG safety.")
                    .rect()
                    .is_positive()
            );
            assert!(
                chat.get_by_label("Step two: keep source verbatim.")
                    .rect()
                    .is_positive()
            );
            assert!(
                !chat
                    .state()
                    .app
                    .transcript
                    .plain_text()
                    .contains("Step one")
            );
            chat.get_by_role_and_label(egui::Role::Button, "Hide thinking")
                .click();
            chat.run();
            assert!(
                chat.query_by_label("Step one: verify math and SVG safety.")
                    .is_none()
            );

            // Exactly one valid SVG image card is rendered; hostile SVGs stay inert code blocks.
            assert_rect_within_window(
                chat.get_by_role_and_label(
                    egui::Role::Image,
                    "Generated image. Double-click to expand.",
                )
                .rect(),
                size,
                "Generated image",
            );
            assert_rect_within_window(
                chat.get_by_role_and_label(egui::Role::Button, "Expand generated image")
                    .rect(),
                size,
                "Expand generated image",
            );
            assert_rect_within_window(
                chat.get_by_role_and_label(egui::Role::Button, "Save generated image")
                    .rect(),
                size,
                "Save generated image",
            );
            click_copy_code_at(&mut chat, 1, size);
            assert_eq!(
                chat.state().copied.last().map(String::as_str),
                Some(SCRIPT_SVG)
            );
            click_copy_code_at(&mut chat, 2, size);
            assert_eq!(
                chat.state().copied.last().map(String::as_str),
                Some(EXTERNAL_SVG)
            );

            // Visible Find highlight preserves formatted markdown, math equations, and inline SVG card.
            chat.state_mut().app.transcript.open_find_with_query("Val1");
            chat.run();
            assert!(chat.get_by_label("1 of 1").rect().is_positive());
            assert!(
                chat.get_by_role_and_label(
                    egui::Role::Image,
                    "Generated image. Double-click to expand.",
                )
                .rect()
                .is_positive()
            );
            let (val_sections, val_underlines) =
                chat.state().app.transcript.messages[1].find_highlight_counts("Val1");
            assert!(
                val_sections >= 1 && val_underlines >= 1,
                "expected active Find highlight for Val1, got sections={val_sections} underlines={val_underlines}"
            );
            // At least one rendered math/SVG mesh remains painted while Val1 is highlighted.
            assert!(!painted_image_meshes(&chat).is_empty());
            assert!(chat.query_all_by_role(egui::Role::Label).any(|node| {
                node.accesskit_node()
                    .value()
                    .or_else(|| node.accesskit_node().label())
                    .is_some_and(|text| {
                        text.contains("Heading One")
                            && text.contains("Heading Two")
                            && text.contains("Heading Three")
                            && text.contains("Heading Four")
                            && text.contains("Heading Five")
                            && text.contains("Heading Six")
                            && text.contains("• ☑ Done task")
                            && text.contains("• ☐ Open task")
                            && text.contains("Ordered nested one")
                            && text.contains("Unordered deeply nested")
                            && text.contains("ColA")
                            && text.contains("Val1")
                            && text.matches('\u{FFFC}').count() == 2
                            && !text.contains("# Heading One")
                            && !text.contains("$E=mc^2$")
                    })
            }));

            // Visible Find inside Rust code block highlights in place and keeps Copy code verbatim.
            chat.state_mut().app.transcript.sync_find_query("answer");
            chat.run();
            assert!(chat.get_by_label("1 of 1").rect().is_positive());
            let (answer_sections, answer_underlines) =
                chat.state().app.transcript.messages[1].find_highlight_counts("answer");
            assert!(
                answer_sections >= 1 && answer_underlines >= 1,
                "expected active Find highlight for answer, got sections={answer_sections} underlines={answer_underlines}"
            );
            click_copy_code_at(&mut chat, 0, size);
            assert_eq!(
                chat.state().copied.last().map(String::as_str),
                Some("fn answer() -> u32 { 42 }")
            );

            // Hidden-syntax Find inside the valid SVG falls back to verbatim raw markdown source.
            chat.state_mut().app.transcript.sync_find_query("#204080");
            chat.run();
            assert!(chat.get_by_label("1 of 1").rect().is_positive());
            assert!(
                chat.query_by_role_and_label(
                    egui::Role::Image,
                    "Generated image. Double-click to expand.",
                )
                .is_none()
            );
            assert_eq!(chat.query_all_by_label("Copy code").count(), 0);
            assert!(chat.get_by_label(&source).rect().is_positive());
            assert!(painted_image_meshes(&chat).is_empty());

            // Close Find, restore the formatted view, and scroll the transcript to the top
            // via Trackpad MouseWheel so message 2's header (`Actions for message 2` and `Copy`)
            // is cleanly inside the viewport at every reading size (14/16/24 pt).
            chat.key_press(egui::Key::Escape);
            chat.run();
            assert!(chat.query_by_label("Find in conversation").is_none());
            assert_eq!(
                chat.state().app.transcript.messages[1].find_highlight_counts("Val1"),
                (0, 0)
            );
            assert!(chat.query_by_label(&source).is_none());
            assert!(
                chat.get_by_role_and_label(
                    egui::Role::Image,
                    "Generated image. Double-click to expand.",
                )
                .rect()
                .is_positive()
            );

            chat.hover_at(egui::pos2(size[0] * 0.5, size[1] * 0.4));
            chat.step();
            chat.input_mut().events.push(egui::Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: egui::vec2(0.0, 2400.0),
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Trackpad,
                modifiers: egui::Modifiers::NONE,
            });
            chat.run();

            let actions_rect = chat
                .get_by_role_and_label(egui::Role::Button, "Actions for message 2")
                .rect();
            assert_rect_within_window(actions_rect, size, "Actions for message 2");
            let assistant_copy_index = chat
                .get_all_by_role_and_label(egui::Role::Button, "Copy")
                .enumerate()
                .find(|(_, button)| {
                    (button.rect().center().y - actions_rect.center().y).abs() < 1.0
                })
                .map(|(idx, button)| {
                    assert_rect_within_window(button.rect(), size, "Assistant Copy");
                    idx
                });
            assert!(assistant_copy_index.is_some());
            if let Some(idx) = assistant_copy_index
                && let Some(button) = chat
                    .get_all_by_role_and_label(egui::Role::Button, "Copy")
                    .nth(idx)
            {
                button.click();
            }
            chat.run();
            assert_eq!(
                chat.state().copied.last().map(String::as_str),
                Some(source.as_str())
            );

            chat.get_by_role_and_label(egui::Role::Button, "Actions for message 2")
                .click();
            chat.run();
            for item in ["Regenerate", "Continue response", "Branch from here"] {
                let menu_item = chat.get_by_role_and_label(egui::Role::Button, item);
                assert!(!menu_item.accesskit_node().is_disabled());
                assert_rect_within_window(menu_item.rect(), size, item);
            }
            chat.key_press(egui::Key::Escape);
            chat.run();
        }
        assert!(
            message_heights[0] < message_heights[1] && message_heights[1] < message_heights[2],
            "expected monotonic message height growth across 14/16/24 pt for {theme:?}: {message_heights:?}"
        );
    }
}
